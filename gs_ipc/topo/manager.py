"""Rev 10 public topology managers (`TopoManager` and `BatchTopoManager`) for IPC cloth retopology."""

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING

import torch

import genesis as gs
import genesis.utils.geom as gu
from genesis.utils.misc import qd_to_torch

from .transform import (
    TRI,
    VERT,
    CooMatrix,
    EntityTopology,
    TopoChannelRegistry,
    TopoTransform,
    ValidatedTransform,
    _check_dlpack_device,
    _is_identity_coo,
    _require_device_tensor,
    _to_normal_tensor,
    apply_coo_spmv,
    unique_sorted_edges,
    validate_coo_matrix,
    validate_entity_transform,
)

if TYPE_CHECKING:
    from genesis.engine.entities.fem_entity import FEMEntity
    from gs_ipc.coupler.coupler import IPCCoupler


_ALLOWED_INT_DTYPES = (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64)


def _require_device_int_or_float(obj: object, *, name: str, kind: str) -> torch.Tensor:
    """Validate that `obj` is a `torch.Tensor` or same-device DLPack buffer on `gs.device` of int or float kind."""
    if isinstance(obj, torch.Tensor):
        tensor = obj
    else:
        if getattr(obj, "__array_interface__", None) is not None:
            raise TypeError(f"{name} must be a device tensor on {gs.device}, got host array {type(obj).__name__}.")
        dlpack_fn = getattr(obj, "__dlpack__", None)
        dlpack_dev_fn = getattr(obj, "__dlpack_device__", None)
        if not callable(dlpack_fn) or not callable(dlpack_dev_fn):
            raise TypeError(
                f"{name} must be a torch.Tensor or same-device DLPack object on {gs.device}, got {type(obj).__name__}."
            )
        dev_type, dev_id = dlpack_dev_fn()
        _check_dlpack_device(int(dev_type), int(dev_id), gs.device, name)
        tensor = torch.from_dlpack(obj)

    expected_dev = gs.device
    exp_key = ("cpu", 0) if expected_dev.type == "cpu" else (expected_dev.type, int(expected_dev.index or 0))
    got_key = ("cpu", 0) if tensor.device.type == "cpu" else (tensor.device.type, int(tensor.device.index or 0))
    if got_key != exp_key:
        raise TypeError(f"{name} must reside on {expected_dev}, got {tensor.device}.")

    if kind == "int":
        if tensor.dtype not in _ALLOWED_INT_DTYPES:
            raise TypeError(f"{name} must have an integer dtype, got {tensor.dtype}.")
    elif kind == "float":
        if not tensor.is_floating_point() or tensor.is_complex():
            raise TypeError(f"{name} must have a floating-point dtype, got {tensor.dtype}.")
    else:
        raise ValueError(f"Unsupported tensor kind {kind!r}.")
    return tensor


def _is_valid_sequence(obj: object) -> bool:
    """Return True if `obj` is a non-string/bytes/mapping Sequence."""
    return isinstance(obj, Sequence) and not isinstance(obj, (Mapping, str, bytes, bytearray))


class _Topology:
    """Shared base for unbatched `TopoManager` and batched `BatchTopoManager`."""

    def __init__(self, coupler: "IPCCoupler") -> None:
        self._coupler = coupler
        self._channel_registry = TopoChannelRegistry()
        self._immutable_topologies: dict["FEMEntity", EntityTopology] = {}
        registry = coupler._region_registry
        with torch.inference_mode(False), torch.no_grad():
            for entity in coupler._fem_solver.entities:
                if registry is not None and entity in registry.region_by_entity:
                    continue
                tris_src = (
                    entity.elems if isinstance(entity.material, gs.materials.FEM.Cloth) else entity.surface_triangles
                )
                tris_t = torch.as_tensor(tris_src, dtype=gs.tc_int, device=gs.device).contiguous()
                edges_t = unique_sorted_edges(tris_t)
                rest_pos_t = (
                    _to_normal_tensor(entity.init_positions).to(dtype=gs.tc_float, device=gs.device).contiguous()
                )
                self._immutable_topologies[entity] = EntityTopology(
                    n_verts=entity.n_vertices,
                    n_tris=int(tris_t.shape[0]),
                    tris=tris_t,
                    edges=edges_t,
                    rest_pos=rest_pos_t,
                    epoch=0,
                    is_shared=True,
                )

    @property
    def version(self) -> int:
        """Monotonic counter incremented on every committed topology batch or reset of a mutated environment."""
        registry = self._coupler._region_registry
        return 0 if registry is None else registry.version

    def channels(self) -> tuple[str, ...]:
        """Return registered topology channel names."""
        return self._channel_registry.channels()

    def mutable_regions(self) -> tuple[int, ...]:
        """Return the tuple of mutable region IDs `(1, 2, ..., M)`."""
        registry = self._coupler._region_registry
        if registry is None:
            return ()
        return tuple(range(1, registry.n_regions))

    def _validate_fem_entity(self, entity: "FEMEntity") -> "FEMEntity":
        if entity not in self._coupler._fem_solver.entities:
            raise ValueError(f"Entity {entity!r} does not belong to this IPCCoupler's FEM solver.")
        return entity

    def region_of(self, entity: "FEMEntity") -> int:
        """Return `0` for an immutable cloth entity or `1..M` for a mutable cloth entity."""
        self._validate_fem_entity(entity)
        registry = self._coupler._region_registry
        if registry is not None and entity in registry.region_by_entity:
            return int(registry.region_by_entity[entity])
        return 0

    def mutable_index(self, entity: "FEMEntity") -> int:
        """Return the 0-based index of a mutable cloth entity within `mutable_regions()`."""
        region = self.region_of(entity)
        if region == 0:
            raise ValueError("Geometry is immutable")
        return region - 1

    def _validate_env_idx(self, env: int) -> int:
        if isinstance(env, bool) or not isinstance(env, int):
            raise TypeError(f"env must be an int, got {type(env).__name__}.")
        n_envs = self._coupler.n_envs_
        if not (0 <= env < n_envs):
            raise ValueError(f"env {env} is out of range [0, {n_envs}).")
        return env

    def _immutable_region0_slice(self, entity: "FEMEntity") -> slice:
        span = self._coupler._immutable_region0_spans.get(entity)
        if span is None:
            raise ValueError(f"Entity {entity!r} does not belong to immutable Region 0 of this IPCCoupler.")
        return span

    def _get_topology_internal(self, entity: "FEMEntity", env: int) -> EntityTopology:
        registry = self._coupler._region_registry
        if registry is not None and entity in registry.region_by_entity:
            return registry.get_topology(registry.region_by_entity[entity], env)
        topo = self._immutable_topologies.get(entity)
        if topo is None:
            raise ValueError(f"Entity {entity!r} does not belong to this IPCCoupler's FEM solver.")
        return topo

    def _get_topology_for_env(self, entity: "FEMEntity", env: int) -> EntityTopology:
        topo = self._get_topology_internal(entity, env)
        with torch.inference_mode(False), torch.no_grad():
            return EntityTopology(
                n_verts=topo.n_verts,
                n_tris=topo.n_tris,
                tris=topo.tris.clone(),
                edges=topo.edges.clone(),
                rest_pos=topo.rest_pos.clone(),
                epoch=topo.epoch,
                is_shared=topo.is_shared,
            )

    def _get_positions_for_env(self, entity: "FEMEntity", env: int) -> torch.Tensor:
        self._validate_fem_entity(entity)
        registry = self._coupler._region_registry
        fem_cow = self._coupler._fem_cow_state
        with torch.inference_mode(False), torch.no_grad():
            if registry is not None and fem_cow is not None and bool(registry.env_is_mutated[env].item()):
                if entity in registry.region_by_entity:
                    return fem_cow.get_region_positions(registry.region_by_entity[entity], env)
                return fem_cow.get_region_positions(0, env)[self._immutable_region0_slice(entity)].clone()
            pos_all = qd_to_torch(self._coupler._fem_solver.fem_state.vertices.pos, copy=False)
            return pos_all[entity.v_start : entity.v_start + entity.n_vertices, env].clone()

    def _get_velocities_for_env(self, entity: "FEMEntity", env: int) -> torch.Tensor:
        self._validate_fem_entity(entity)
        registry = self._coupler._region_registry
        fem_cow = self._coupler._fem_cow_state
        with torch.inference_mode(False), torch.no_grad():
            if registry is not None and fem_cow is not None and bool(registry.env_is_mutated[env].item()):
                if entity in registry.region_by_entity:
                    return fem_cow.get_region_velocities(registry.region_by_entity[entity], env)
                return fem_cow.get_region_velocities(0, env)[self._immutable_region0_slice(entity)].clone()
            vel_all = qd_to_torch(self._coupler._fem_solver.fem_state.vertices.vel, copy=False)
            return vel_all[entity.v_start : entity.v_start + entity.n_vertices, env].clone()

    def _normalize_pos_tensor(self, tensor: torch.Tensor, n_sel: int, *, name: str) -> torch.Tensor:
        raw = _require_device_int_or_float(tensor, name=name, kind="float")
        with torch.inference_mode(False), torch.no_grad():
            t = _to_normal_tensor(raw).to(dtype=gs.tc_float)
            if t.ndim == 1:
                if t.shape != (3,):
                    raise ValueError(f"{name} must have shape (3,) or ({n_sel}, 3), got {tuple(t.shape)}.")
                return t.unsqueeze(0).expand(n_sel, 3).contiguous()
            if t.shape == (n_sel, 3):
                return t.contiguous()
            raise ValueError(f"{name} must have shape (3,) or ({n_sel}, 3), got {tuple(t.shape)}.")

    def _set_vertex_constraints_for_env(
        self,
        entity: "FEMEntity",
        env: int,
        verts_idx: torch.Tensor,
        target_pos: torch.Tensor,
        *,
        is_soft_constraint: bool = False,
        stiffness: float = 0.0,
        link_idx: int = -1,
        link_local_pos: torch.Tensor | None = None,
    ) -> None:
        self._validate_fem_entity(entity)
        if isinstance(link_idx, bool) or not isinstance(link_idx, int):
            raise TypeError(f"link_idx must be an int, got {type(link_idx).__name__}.")
        if link_idx < -1:
            raise ValueError(f"link_idx must be >= -1, got {link_idx}.")
        if link_idx >= 0:
            rigid_solver = self._coupler._rigid_solver
            if not rigid_solver.is_active or link_idx >= rigid_solver.n_links:
                raise ValueError(f"link_idx {link_idx} is out of range.")

        verts_raw = _require_device_int_or_float(verts_idx, name="verts_idx", kind="int")
        with torch.inference_mode(False), torch.no_grad():
            verts_i64 = _to_normal_tensor(verts_raw).to(dtype=torch.int64).reshape(-1)
        n_sel = int(verts_i64.shape[0])

        # Validate target_pos even if n_sel == 0 so contract violations always fail fast
        targets_t = self._normalize_pos_tensor(target_pos, n_sel, name="target_pos")
        local_pos_t: torch.Tensor | None = None
        if link_local_pos is not None:
            local_pos_t = self._normalize_pos_tensor(link_local_pos, n_sel, name="link_local_pos")

        if n_sel == 0:
            return

        registry = self._coupler._region_registry
        fem_cow = self._coupler._fem_cow_state
        is_mutated = registry is not None and fem_cow is not None and bool(registry.env_is_mutated[env].item())

        if not is_mutated:
            n_entity_verts = entity.n_vertices
            if bool(((verts_i64 < 0) | (verts_i64 >= n_entity_verts)).any().item()):
                raise ValueError(f"verts_idx must lie in [0, {n_entity_verts}) for entity {entity!r} in env {env}.")
            with torch.inference_mode(False), torch.no_grad():
                verts_t = verts_i64.to(dtype=gs.tc_int).contiguous()
            targets_clean = targets_t
            if link_idx >= 0 and local_pos_t is not None:
                rigid_solver = self._coupler._rigid_solver
                links_envs_idx = [env] if self._coupler.n_envs > 0 else None
                with torch.inference_mode(False), torch.no_grad():
                    link_pos0 = rigid_solver.get_links_pos(links_idx=link_idx, envs_idx=links_envs_idx).reshape(-1, 3)[
                        0
                    ]
                    link_quat0 = rigid_solver.get_links_quat(links_idx=link_idx, envs_idx=links_envs_idx).reshape(
                        -1, 4
                    )[0]
                    q0_b = link_quat0.unsqueeze(0).expand(n_sel, 4)
                    targets_clean = link_pos0.unsqueeze(0) + gu.transform_by_quat(local_pos_t, q0_b)
            envs_arg = None if self._coupler.n_envs == 0 else [env]
            self._coupler._fem_solver.set_vertex_constraints(
                verts_t + entity.v_start,
                targets_clean,
                link_idx,
                is_soft_constraint,
                stiffness,
                envs_arg,
            )
            return

        assert registry is not None and fem_cow is not None
        if entity in registry.region_by_entity:
            region = registry.region_by_entity[entity]
            offset = 0
            n_entity_verts = int(registry.n_verts[region, env].item())
        else:
            region = 0
            span = self._immutable_region0_slice(entity)
            offset = span.start
            n_entity_verts = span.stop - span.start

        if bool(((verts_i64 < 0) | (verts_i64 >= n_entity_verts)).any().item()):
            raise ValueError(f"verts_idx must lie in [0, {n_entity_verts}) for entity {entity!r} in env {env}.")
        with torch.inference_mode(False), torch.no_grad():
            verts_t = verts_i64.to(dtype=gs.tc_int).contiguous()

        if link_idx >= 0 and local_pos_t is None:
            rigid_solver = self._coupler._rigid_solver
            links_envs_idx = [env] if self._coupler.n_envs > 0 else None
            with torch.inference_mode(False), torch.no_grad():
                link_pos0 = rigid_solver.get_links_pos(links_idx=link_idx, envs_idx=links_envs_idx).reshape(-1, 3)[0]
                link_quat0 = rigid_solver.get_links_quat(links_idx=link_idx, envs_idx=links_envs_idx).reshape(-1, 4)[0]
                offset_t = targets_t - link_pos0.unsqueeze(0)
                inv_q = gu.inv_quat(link_quat0).unsqueeze(0).expand(n_sel, 4)
                local_pos_t = gu.transform_by_quat(offset_t, inv_q)

        fem_cow.set_vertex_constraints(
            region,
            env,
            verts_t + offset,
            targets_t,
            is_soft_constraint=is_soft_constraint,
            stiffness=stiffness,
            link_idx=link_idx,
            link_local_pos=local_pos_t,
        )

    def _remove_vertex_constraints_for_env(
        self,
        entity: "FEMEntity",
        env: int,
        verts_idx: torch.Tensor | None = None,
    ) -> None:
        self._validate_fem_entity(entity)
        verts_i64: torch.Tensor | None = None
        if verts_idx is not None:
            verts_raw = _require_device_int_or_float(verts_idx, name="verts_idx", kind="int")
            with torch.inference_mode(False), torch.no_grad():
                verts_i64 = _to_normal_tensor(verts_raw).to(dtype=torch.int64).reshape(-1)

        registry = self._coupler._region_registry
        fem_cow = self._coupler._fem_cow_state
        is_mutated = registry is not None and fem_cow is not None and bool(registry.env_is_mutated[env].item())

        if not is_mutated:
            envs_arg = None if self._coupler.n_envs == 0 else [env]
            if verts_i64 is None:
                with torch.inference_mode(False), torch.no_grad():
                    verts_global = torch.arange(
                        entity.v_start, entity.v_start + entity.n_vertices, dtype=gs.tc_int, device=gs.device
                    )
            else:
                if int(verts_i64.numel()) == 0:
                    return
                if bool(((verts_i64 < 0) | (verts_i64 >= entity.n_vertices)).any().item()):
                    raise ValueError(
                        f"verts_idx must lie in [0, {entity.n_vertices}) for entity {entity!r} in env {env}."
                    )
                with torch.inference_mode(False), torch.no_grad():
                    verts_global = verts_i64.to(dtype=gs.tc_int).contiguous() + entity.v_start
            self._coupler._fem_solver.remove_vertex_constraints(verts_global, envs_idx=envs_arg)
            return

        assert registry is not None and fem_cow is not None
        if entity in registry.region_by_entity:
            region = registry.region_by_entity[entity]
            fem_cow.remove_vertex_constraints(region, env, verts_i64)
        else:
            span = self._immutable_region0_slice(entity)
            n_entity_verts = span.stop - span.start
            if verts_i64 is None:
                with torch.inference_mode(False), torch.no_grad():
                    verts_region = torch.arange(span.start, span.stop, dtype=gs.tc_int, device=gs.device)
            else:
                if int(verts_i64.numel()) == 0:
                    return
                if bool(((verts_i64 < 0) | (verts_i64 >= n_entity_verts)).any().item()):
                    raise ValueError(f"verts_idx must lie in [0, {n_entity_verts}) for entity {entity!r} in env {env}.")
                with torch.inference_mode(False), torch.no_grad():
                    verts_region = verts_i64.to(dtype=gs.tc_int).contiguous() + span.start
            fem_cow.remove_vertex_constraints(0, env, verts_region)

    def _split_global_transform(
        self,
        transform: TopoTransform,
        env: int,
        *,
        validate: bool,
    ) -> dict[int, TopoTransform]:
        """Split a global FEM `TopoTransform` (flat entity order) into region-local transforms on `gs.device`."""
        if not isinstance(transform, TopoTransform):
            raise TypeError(f"Expected TopoTransform, got {type(transform).__name__}.")

        for ch in transform.channels():
            self._channel_registry.resolve_channel(ch)
        if not transform.has(VERT) or not transform.has(TRI):
            raise ValueError("Shell topology transform must register both 'vert' and 'tri' channels.")
        for ch in transform.channels():
            if ch not in (VERT, TRI):
                extra_W = transform.matrix(ch)
                extra_nnz, extra_rows = torch.stack((extra_W.nnz, extra_W.n_rows)).tolist()
                if extra_nnz != 0 or extra_rows != 0:
                    raise ValueError(f"Unsupported non-empty topology channel {ch!r} for shell entity.")

        entities = self._coupler._fem_solver.entities
        n_entities = len(entities)
        if n_entities == 0:
            return {}

        old_nv: list[int] = []
        old_nt: list[int] = []
        old_v_starts: list[int] = []
        old_t_starts: list[int] = []
        old_tris_list: list[torch.Tensor] = []
        entity_regions: list[int] = []
        v_cursor = 0
        t_cursor = 0
        for entity in entities:
            region = self.region_of(entity)
            topo = self._get_topology_internal(entity, env)
            old_v_starts.append(v_cursor)
            old_t_starts.append(t_cursor)
            old_nv.append(topo.n_verts)
            old_nt.append(topo.n_tris)
            old_tris_list.append(topo.tris)
            entity_regions.append(region)
            v_cursor += topo.n_verts
            t_cursor += topo.n_tris
        old_total_v = v_cursor
        old_total_t = t_cursor

        wv_row, wv_col, wv_val, new_total_v, _ = validate_coo_matrix(
            transform.matrix(VERT), old_total_v, mode="vertex", validate=validate
        )
        wt_row, wt_col, wt_val, new_total_t, _ = validate_coo_matrix(
            transform.matrix(TRI), old_total_t, mode="element", validate=validate
        )

        conn_tri = transform.connectivity(TRI)
        with torch.inference_mode(False), torch.no_grad():
            if conn_tri is None:
                if new_total_t > 0:
                    raise ValueError("Invalid COO scalar, capacity or empty output row")
                new_tris = torch.empty((0, 3), dtype=gs.tc_int, device=gs.device)
            else:
                if conn_tri.ndim == 2:
                    if conn_tri.shape[1] != 3 or conn_tri.shape[0] < new_total_t:
                        raise ValueError("Invalid COO scalar, capacity or empty output row")
                    raw_tris = conn_tri[:new_total_t]
                else:
                    if conn_tri.shape[0] < 3 * new_total_t:
                        raise ValueError("Invalid COO scalar, capacity or empty output row")
                    raw_tris = conn_tri[: 3 * new_total_t].reshape(new_total_t, 3)
                new_tris = torch.empty((new_total_t, 3), dtype=gs.tc_int, device=gs.device)
                if new_total_t > 0:
                    new_tris.copy_(raw_tris)

            if new_total_t > 0 and bool(((new_tris < 0) | (new_tris >= new_total_v)).any().item()):
                raise ValueError("Invalid vertex index or connectivity crosses geometry ownership")

            old_v_counts = torch.tensor(old_nv, dtype=torch.int64, device=gs.device)
            old_t_counts = torch.tensor(old_nt, dtype=torch.int64, device=gs.device)
            ent_ids = torch.arange(n_entities, dtype=gs.tc_int, device=gs.device)
            old_v_owner = (
                torch.repeat_interleave(ent_ids, old_v_counts, output_size=old_total_v)
                if old_total_v > 0
                else torch.empty((0,), dtype=gs.tc_int, device=gs.device)
            )
            old_t_owner = (
                torch.repeat_interleave(ent_ids, old_t_counts, output_size=old_total_t)
                if old_total_t > 0
                else torch.empty((0,), dtype=gs.tc_int, device=gs.device)
            )

            if new_total_v > 0:
                wv_row_i64 = wv_row.to(torch.int64)
                wv_entry_owner = old_v_owner[wv_col.to(torch.int64)]
                v_min_owner = torch.full((new_total_v,), n_entities, dtype=gs.tc_int, device=gs.device)
                v_max_owner = torch.full((new_total_v,), -1, dtype=gs.tc_int, device=gs.device)
                v_min_owner.scatter_reduce_(0, wv_row_i64, wv_entry_owner, reduce="amin", include_self=False)
                v_max_owner.scatter_reduce_(0, wv_row_i64, wv_entry_owner, reduce="amax", include_self=False)
                if bool((v_min_owner != v_max_owner).any().item()):
                    raise ValueError("Invalid vertex index or connectivity crosses geometry ownership")
                new_v_owner = v_min_owner
            else:
                wv_entry_owner = torch.empty((0,), dtype=gs.tc_int, device=gs.device)
                new_v_owner = torch.empty((0,), dtype=gs.tc_int, device=gs.device)

            if new_total_t > 0:
                wt_row_i64 = wt_row.to(torch.int64)
                wt_entry_owner = old_t_owner[wt_col.to(torch.int64)]
                t_min_owner = torch.full((new_total_t,), n_entities, dtype=gs.tc_int, device=gs.device)
                t_max_owner = torch.full((new_total_t,), -1, dtype=gs.tc_int, device=gs.device)
                t_min_owner.scatter_reduce_(0, wt_row_i64, wt_entry_owner, reduce="amin", include_self=False)
                t_max_owner.scatter_reduce_(0, wt_row_i64, wt_entry_owner, reduce="amax", include_self=False)
                if bool((t_min_owner != t_max_owner).any().item()):
                    raise ValueError("Invalid vertex index or connectivity crosses geometry ownership")
                new_t_owner = t_min_owner

                tv0_owner = new_v_owner[new_tris[:, 0].to(torch.int64)]
                tv1_owner = new_v_owner[new_tris[:, 1].to(torch.int64)]
                tv2_owner = new_v_owner[new_tris[:, 2].to(torch.int64)]
                if bool(
                    ((tv0_owner != new_t_owner) | (tv1_owner != new_t_owner) | (tv2_owner != new_t_owner)).any().item()
                ):
                    raise ValueError("Invalid vertex index or connectivity crosses geometry ownership")
            else:
                wt_entry_owner = torch.empty((0,), dtype=gs.tc_int, device=gs.device)
                new_t_owner = torch.empty((0,), dtype=gs.tc_int, device=gs.device)

            v_global_to_local = torch.empty((new_total_v,), dtype=gs.tc_int, device=gs.device)
            t_global_to_local = torch.empty((new_total_t,), dtype=gs.tc_int, device=gs.device)
            local_transforms: dict[int, TopoTransform] = {}
            changed_regions: dict[int, TopoTransform] = {}

            for i_ent in range(n_entities):
                region = entity_regions[i_ent]
                nv_old = old_nv[i_ent]
                nt_old = old_nt[i_ent]
                v_start_old = old_v_starts[i_ent]
                t_start_old = old_t_starts[i_ent]

                g_verts = torch.nonzero(new_v_owner == i_ent, as_tuple=False).reshape(-1)
                g_tris = torch.nonzero(new_t_owner == i_ent, as_tuple=False).reshape(-1)
                nv_new = int(g_verts.shape[0])
                nt_new = int(g_tris.shape[0])

                if nv_new > 0:
                    v_global_to_local[g_verts] = torch.arange(nv_new, dtype=gs.tc_int, device=gs.device)
                if nt_new > 0:
                    t_global_to_local[g_tris] = torch.arange(nt_new, dtype=gs.tc_int, device=gs.device)

                if nv_new > 0:
                    wv_mask = wv_entry_owner == i_ent
                    loc_wv_row = v_global_to_local[wv_row[wv_mask].to(torch.int64)]
                    loc_wv_col = (wv_col[wv_mask] - v_start_old).to(dtype=gs.tc_int)
                    loc_wv_val = wv_val[wv_mask]
                else:
                    loc_wv_row = torch.empty((0,), dtype=gs.tc_int, device=gs.device)
                    loc_wv_col = torch.empty((0,), dtype=gs.tc_int, device=gs.device)
                    loc_wv_val = torch.empty((0,), dtype=gs.tc_float, device=gs.device)

                if nt_new > 0:
                    wt_mask = wt_entry_owner == i_ent
                    loc_wt_row = t_global_to_local[wt_row[wt_mask].to(torch.int64)]
                    loc_wt_col = (wt_col[wt_mask] - t_start_old).to(dtype=gs.tc_int)
                    loc_wt_val = wt_val[wt_mask]
                    loc_tris = v_global_to_local[new_tris[g_tris].to(torch.int64)]
                else:
                    loc_wt_row = torch.empty((0,), dtype=gs.tc_int, device=gs.device)
                    loc_wt_col = torch.empty((0,), dtype=gs.tc_int, device=gs.device)
                    loc_wt_val = torch.empty((0,), dtype=gs.tc_float, device=gs.device)
                    loc_tris = torch.empty((0, 3), dtype=gs.tc_int, device=gs.device)

                is_local_id = (
                    _is_identity_coo(loc_wv_row, loc_wv_col, loc_wv_val, nv_new, nv_old)
                    and _is_identity_coo(loc_wt_row, loc_wt_col, loc_wt_val, nt_new, nt_old)
                    and bool(torch.equal(loc_tris, old_tris_list[i_ent]))
                )

                if region == 0:
                    v_contig = nv_new == 0 or int((g_verts[-1] - g_verts[0]).item()) == nv_new - 1
                    t_contig = nt_new == 0 or int((g_tris[-1] - g_tris[0]).item()) == nt_new - 1
                    if not (is_local_id and v_contig and t_contig):
                        raise ValueError("Immutable topology block permits only a shift")
                    continue

                W_v_loc = CooMatrix(
                    row=loc_wv_row.contiguous(),
                    col=loc_wv_col.contiguous(),
                    val=loc_wv_val.contiguous(),
                    nnz=torch.tensor(int(loc_wv_row.shape[0]), dtype=gs.tc_int, device=gs.device),
                    n_rows=torch.tensor(nv_new, dtype=gs.tc_int, device=gs.device),
                    n_cols=torch.tensor(nv_old, dtype=gs.tc_int, device=gs.device),
                )
                W_t_loc = CooMatrix(
                    row=loc_wt_row.contiguous(),
                    col=loc_wt_col.contiguous(),
                    val=loc_wt_val.contiguous(),
                    nnz=torch.tensor(int(loc_wt_row.shape[0]), dtype=gs.tc_int, device=gs.device),
                    n_rows=torch.tensor(nt_new, dtype=gs.tc_int, device=gs.device),
                    n_cols=torch.tensor(nt_old, dtype=gs.tc_int, device=gs.device),
                )
                tf_loc = TopoTransform().register(VERT, W_v_loc).register(TRI, W_t_loc, loc_tris.contiguous())
                local_transforms[region] = tf_loc
                if not is_local_id:
                    changed_regions[region] = tf_loc

        return changed_regions if changed_regions else local_transforms

    def _submit_slots(
        self,
        slots_transforms: dict[tuple[int, int], TopoTransform],
        *,
        validate: bool,
        check_intersections: bool | None,
    ) -> None:
        if not slots_transforms:
            return

        coupler = self._coupler
        registry = coupler._region_registry
        fem_cow = coupler._fem_cow_state
        cow_contact = coupler._cow_contact_system
        if registry is None or fem_cow is None or cow_contact is None:
            raise ValueError("This IPCCoupler has no mutable cloth entities (`IPCCloth(mutable_topology=True)`).")

        # Phase 1: Pure device validation against live state (zero state mutation on any failure)
        coupler._sync_pending_geometry_before_commit()

        touched_envs = sorted({env for _, env in slots_transforms})
        newly_mutated_envs = [env for env in touched_envs if not bool(registry.env_is_mutated[env].item())]

        with torch.inference_mode(False), torch.no_grad():
            fem_state = coupler._fem_solver.fem_state
            clean_pos_t = qd_to_torch(fem_state.vertices.pos, copy=False) if newly_mutated_envs else None
            clean_vel_t = qd_to_torch(fem_state.vertices.vel, copy=False) if newly_mutated_envs else None
            clean_v_to_con = (
                qd_to_torch(coupler._fem_solver.vertex_constraints.vertices_constraint_idx, copy=False)
                if newly_mutated_envs
                else None
            )

        validated: dict[tuple[int, int], ValidatedTransform] = {}
        env_region_counts: dict[tuple[int, int], tuple[int, int, int]] = {}
        snapshots: dict[tuple[int, int], EntityTopology] = {}
        staged_live_positions: dict[tuple[int, int], torch.Tensor] = {}

        for (region, env), transform in slots_transforms.items():
            old_topo = registry.get_topology(region, env)
            is_env_mutated = bool(registry.env_is_mutated[env].item())
            with torch.inference_mode(False), torch.no_grad():
                if is_env_mutated:
                    old_is_fixed_t = (
                        fem_cow._has_constraint.read_slice_torch(region, env)
                        | fem_cow._is_fixed.read_slice_torch(region, env)
                    ).to(dtype=gs.tc_bool)
                else:
                    assert clean_v_to_con is not None
                    v_idx = fem_cow._region_clean_v_idx[region]
                    old_is_fixed_t = (clean_v_to_con[v_idx, env] >= 0).to(dtype=gs.tc_bool)

            vt = validate_entity_transform(
                transform,
                old_topo.n_verts,
                old_topo.n_tris,
                old_topo.rest_pos,
                old_topo.tris,
                old_is_fixed=old_is_fixed_t,
                registry=self._channel_registry,
                validate=validate,
            )

            with torch.inference_mode(False), torch.no_grad():
                if vt.n_new_verts == 0:
                    new_pos = torch.empty((0, 3), dtype=gs.tc_float, device=gs.device)
                else:
                    if is_env_mutated:
                        old_pos = fem_cow._pos.read_slice_torch(region, env)
                    else:
                        assert clean_pos_t is not None
                        old_pos = clean_pos_t[fem_cow._region_clean_v_idx[region], env]
                    new_pos = apply_coo_spmv(vt.wv_row, vt.wv_col, vt.wv_val, vt.n_new_verts, old_pos).to(
                        dtype=gs.tc_float
                    )
                    if not bool(torch.isfinite(new_pos).all().item()):
                        raise ValueError(
                            f"Migrated live vertex positions contain NaN or Inf for region {region} in env {env}."
                        )
                    if validate and vt.n_new_tris > 0:
                        e_a = new_pos[vt.new_tris[:, 1].to(torch.int64)] - new_pos[vt.new_tris[:, 0].to(torch.int64)]
                        e_b = new_pos[vt.new_tris[:, 2].to(torch.int64)] - new_pos[vt.new_tris[:, 0].to(torch.int64)]
                        areas = 0.5 * torch.linalg.vector_norm(torch.linalg.cross(e_a, e_b, dim=-1), dim=-1)
                        if not bool((areas > 0.0).all().item()):
                            raise ValueError(
                                f"Migrated live triangles for region {region} in env {env} must have strictly positive area."
                            )

                edges_t = unique_sorted_edges(vt.new_tris)
                n_v = vt.n_new_verts
                n_t = vt.n_new_tris
                n_e = int(edges_t.shape[0])
                env_region_counts[(region, env)] = (n_v, n_t, n_e)
                snapshots[(region, env)] = EntityTopology(
                    n_verts=n_v,
                    n_tris=n_t,
                    tris=vt.new_tris.clone(),
                    edges=edges_t,
                    rest_pos=vt.new_rest_pos.clone(),
                    epoch=int(registry.env_epoch[env].item()) + 1,
                    is_shared=False,
                )
                staged_live_positions[(region, env)] = new_pos

            validated[(region, env)] = vt

        clean_adhesion_slots = None
        clean_adhesion_info = None
        if coupler._contact_model is not None and coupler._contact_model.has_adhesion:
            clean_adhesion_slots = coupler._contact_model.adhesion_slots
            clean_adhesion_info = coupler._contact_model.adhesion_info

        do_check_intersections = (
            coupler.options.intersection_check if check_intersections is None else bool(check_intersections)
        )
        # Pre-step external geometry edits are always intersection-checked before their pending flag can be cleared
        envs_with_pending_edits = [
            env
            for env in newly_mutated_envs
            if bool(coupler._pending_geometry_mask[env].item()) and not bool(coupler._envs_is_started[env].item())
        ]
        envs_to_check = touched_envs if do_check_intersections else envs_with_pending_edits

        rc = coupler._ipc_render_context()
        newly_mask_t: torch.Tensor | None = None
        keep_pending_mask_t: torch.Tensor | None = None
        mutated_mask_t: torch.Tensor | None = None
        active_mask_t: torch.Tensor | None = None

        # Phase 2: Two-phase transactional staging + GPU ET check + render/mask staging
        staged_ok = False
        try:
            registry.begin_batch(env_region_counts, snapshots)
            fem_cow.stage_commit(
                validated,
                current_clean_pos=clean_pos_t,
                current_clean_vel=clean_vel_t,
                clean_constraints_reader=coupler._fem_solver.vertex_constraints,
            )
            cow_contact.stage_commit(
                validated,
                clean_contact_state=coupler._contact_system.contact_state,
                clean_adhesion_slots=clean_adhesion_slots,
                clean_adhesion_info=clean_adhesion_info,
            )
            if envs_to_check:
                hit = cow_contact.find_staged_intersections(
                    envs_to_check,
                    clean_contact_state=coupler._contact_system.contact_state,
                    proxy_clean_start=coupler._n_fem_surface_verts,
                    n_imm_fem_verts=int(registry.template_verts[0].item()),
                    n_proxy_verts=coupler._n_proxy_verts,
                )
                if hit is not None:
                    hit_env, hit_re, hit_e, hit_rt, hit_t = hit
                    gs.raise_exception(
                        f"Topology commit detected an edge-triangle intersection in env {hit_env} "
                        f"(region {hit_re} edge {hit_e} intersects region {hit_rt} triangle {hit_t}); "
                        "commit aborted atomically."
                    )

            with torch.inference_mode(False), torch.no_grad():
                if newly_mutated_envs and coupler._contact_model is not None and coupler._contact_model.has_adhesion:
                    newly_mask_t = torch.zeros((coupler.n_envs_,), dtype=gs.tc_bool, device=gs.device)
                    newly_mask_t[newly_mutated_envs] = True

                unstarted_newly = [env for env in newly_mutated_envs if not bool(coupler._envs_is_started[env].item())]
                if unstarted_newly:
                    keep_pending_mask_t = torch.ones((coupler.n_envs_,), dtype=torch.bool, device=gs.device)
                    keep_pending_mask_t[unstarted_newly] = False

                pending_mutated = registry.pending_env_is_mutated
                assert pending_mutated is not None and registry._pending_env_epoch is not None
                has_pending_mutated = bool(pending_mutated.any().item())
                if has_pending_mutated:
                    mutated_mask_t = pending_mutated.to(dtype=gs.tc_bool, device=gs.device).contiguous()
                    active_mask_t = (~pending_mutated).to(dtype=gs.tc_bool, device=gs.device).contiguous()

            if rc is not None:
                rc.stage_topology_meshes(
                    pending_mutated,
                    registry._pending_env_epoch,
                    snapshots,
                    staged_live_positions,
                )

            if has_pending_mutated:
                with torch.inference_mode(False), torch.no_grad():
                    current_active_mask_t = (
                        (~registry.env_is_mutated).to(dtype=gs.tc_bool, device=gs.device).contiguous()
                    )
                coupler._prepare_fem_render_visibility(current_active_mask_t)
            staged_ok = True
        finally:
            if not staged_ok:
                fem_cow.abort_staged()
                cow_contact.abort_staged()
                if rc is not None:
                    rc.abort_staged_meshes()
                if registry.is_batch_pending:
                    registry.abort_batch()

        # Phase 3: Atomic commit across all staged systems (zero fallible allocations)
        fem_cow.commit_staged()
        cow_contact.commit_staged()
        registry.commit_batch()

        coupler._clear_consumed_precommit_geometry(keep_pending_mask_t)

        if newly_mask_t is not None and coupler._contact_model is not None:
            coupler._contact_model.clear_envs(newly_mask_t)

        coupler._publish_topology_state(
            mutated_mask=mutated_mask_t,
            active_mask=active_mask_t,
            use_precomputed_masks=True,
            use_staged_render=rc is not None,
        )


class TopoManager(_Topology):
    """Unbatched Rev 10 topology manager exposed as `coupler.topo` when `scene.n_envs == 0`."""

    def epoch(self) -> int:
        """Return the number of committed topology changes since the last reset."""
        registry = self._coupler._region_registry
        return 0 if registry is None else int(registry.env_epoch[0].item())

    def is_shared(self, entity: "FEMEntity") -> bool:
        """Return whether cloth `entity` still shares its initial template topology."""
        region = self.region_of(entity)
        registry = self._coupler._region_registry
        if registry is None or region == 0:
            return True
        return bool(registry.region_is_shared[region, 0].item())

    def is_mutated(self) -> bool:
        """Return whether the scene has deviated from its initial template topology since its last reset."""
        registry = self._coupler._region_registry
        return False if registry is None else bool(registry.env_is_mutated[0].item())

    def commit(
        self,
        transform: TopoTransform | None,
        *,
        validate: bool = True,
        check_intersections: bool | None = None,
    ) -> None:
        """Atomically apply a global FEM `TopoTransform` (covering all cloths in flat entity order) or `None`."""
        if transform is None:
            return
        if not isinstance(transform, TopoTransform):
            raise TypeError(f"Expected TopoTransform or None, got {type(transform).__name__}.")
        per_region = self._split_global_transform(transform, env=0, validate=validate)
        if not per_region:
            return
        slots = {(r, 0): tf for r, tf in per_region.items()}
        self._submit_slots(slots, validate=validate, check_intersections=check_intersections)

    def commit_regions(
        self,
        transforms: Sequence[TopoTransform | None],
        *,
        validate: bool = True,
        check_intersections: bool | None = None,
    ) -> None:
        """Atomically apply per-mutable-region `TopoTransform | None` entries (`len == len(mutable_regions())`)."""
        n_mutable = len(self.mutable_regions())
        if not _is_valid_sequence(transforms):
            raise TypeError(f"transforms must be a 1D sequence of length {n_mutable}, got {type(transforms).__name__}.")
        if len(transforms) != n_mutable:
            raise ValueError(f"Expected transforms of length {n_mutable}, got {len(transforms)}.")

        slots: dict[tuple[int, int], TopoTransform] = {}
        for idx, item in enumerate(transforms):
            if item is None:
                continue
            if not isinstance(item, TopoTransform):
                raise TypeError(f"Expected TopoTransform or None at region index {idx}, got {type(item).__name__}.")
            slots[(idx + 1, 0)] = item
        if not slots:
            return
        self._submit_slots(slots, validate=validate, check_intersections=check_intersections)

    def get_topology(self, entity: "FEMEntity") -> EntityTopology:
        """Return a detached copy of the live `EntityTopology` of cloth `entity` on `gs.device`."""
        return self._get_topology_for_env(entity, 0)

    def get_positions(self, entity: "FEMEntity") -> torch.Tensor:
        """Return live vertex positions `(n_verts, 3)` of cloth `entity` on `gs.device`."""
        return self._get_positions_for_env(entity, 0)

    def get_velocities(self, entity: "FEMEntity") -> torch.Tensor:
        """Return live vertex velocities `(n_verts, 3)` of cloth `entity` on `gs.device`."""
        return self._get_velocities_for_env(entity, 0)

    def set_vertex_constraints(
        self,
        entity: "FEMEntity",
        verts_idx: torch.Tensor,
        target_pos: torch.Tensor,
        *,
        is_soft_constraint: bool = False,
        stiffness: float = 0.0,
        link_idx: int = -1,
        link_local_pos: torch.Tensor | None = None,
    ) -> None:
        """Set or overwrite vertex constraints on cloth `entity` using `gs.device` tensors."""
        self._set_vertex_constraints_for_env(
            entity,
            0,
            verts_idx,
            target_pos,
            is_soft_constraint=is_soft_constraint,
            stiffness=stiffness,
            link_idx=link_idx,
            link_local_pos=link_local_pos,
        )

    def remove_vertex_constraints(
        self,
        entity: "FEMEntity",
        verts_idx: torch.Tensor | None = None,
    ) -> None:
        """Remove vertex constraints from `verts_idx` (or all vertices if None) of cloth `entity`."""
        self._remove_vertex_constraints_for_env(entity, 0, verts_idx)


class BatchTopoManager(_Topology):
    """Batched Rev 10 topology manager exposed as `coupler.topo` when `scene.n_envs >= 1`."""

    @property
    def num_envs(self) -> int:
        """Return the number of batched environments."""
        return self._coupler.n_envs

    def _validate_env_indices_tensor(self, env_indices: torch.Tensor) -> list[int]:
        env_t = _require_device_tensor(env_indices, expected_dtype=gs.tc_int, name="env_indices")
        if env_t.ndim != 1:
            raise ValueError(f"env_indices must be 1D, got shape {tuple(env_t.shape)}.")
        k = int(env_t.shape[0])
        if k == 0:
            return []
        with torch.inference_mode(False), torch.no_grad():
            env_n = _to_normal_tensor(env_t)
            oob = bool(((env_n < 0) | (env_n >= self.num_envs)).any().item())
            has_dup = int(torch.unique(env_n).shape[0]) != k
            if oob or has_dup:
                raise ValueError("Invalid or duplicate topology environment")
            return [int(e) for e in env_n.tolist()]

    def epoch(self, env: int) -> int:
        """Return the number of committed topology changes in `env` since its last reset."""
        i_b = self._validate_env_idx(env)
        registry = self._coupler._region_registry
        return 0 if registry is None else int(registry.env_epoch[i_b].item())

    def is_shared(self, entity: "FEMEntity", env: int) -> bool:
        """Return whether cloth `entity` still shares its template topology in `env`."""
        i_b = self._validate_env_idx(env)
        region = self.region_of(entity)
        registry = self._coupler._region_registry
        if registry is None or region == 0:
            return True
        return bool(registry.region_is_shared[region, i_b].item())

    def is_mutated(self, env: int) -> bool:
        """Return whether `env` has deviated from its initial template topology since its last reset."""
        i_b = self._validate_env_idx(env)
        registry = self._coupler._region_registry
        return False if registry is None else bool(registry.env_is_mutated[i_b].item())

    def commit(
        self,
        env_indices: torch.Tensor,
        transforms: Sequence[TopoTransform | None],
        *,
        validate: bool = True,
        check_intersections: bool | None = None,
    ) -> None:
        """Atomically apply global FEM `TopoTransform | None` entries for environments `env_indices`."""
        envs = self._validate_env_indices_tensor(env_indices)
        if not _is_valid_sequence(transforms):
            raise TypeError(f"transforms must be a 1D sequence of length {len(envs)}, got {type(transforms).__name__}.")
        if len(transforms) != len(envs):
            raise ValueError(f"Expected transforms of length {len(envs)}, got {len(transforms)}.")
        if not envs:
            return

        slots: dict[tuple[int, int], TopoTransform] = {}
        for idx, (env, item) in enumerate(zip(envs, transforms)):
            if item is None:
                continue
            if not isinstance(item, TopoTransform):
                raise TypeError(f"Expected TopoTransform or None at transform index {idx}, got {type(item).__name__}.")
            per_region = self._split_global_transform(item, env=env, validate=validate)
            for r, loc_tf in per_region.items():
                slots[(r, env)] = loc_tf
        if not slots:
            return
        self._submit_slots(slots, validate=validate, check_intersections=check_intersections)

    def commit_regions(
        self,
        env_indices: torch.Tensor,
        transforms: Sequence[Sequence[TopoTransform | None]],
        *,
        validate: bool = True,
        check_intersections: bool | None = None,
    ) -> None:
        """Atomically apply 2D per-`(env, mutable_region)` `TopoTransform | None` entries."""
        envs = self._validate_env_indices_tensor(env_indices)
        n_mutable = len(self.mutable_regions())
        if not _is_valid_sequence(transforms):
            raise TypeError(f"transforms must be a 2D sequence of length {len(envs)}, got {type(transforms).__name__}.")
        if len(transforms) != len(envs):
            raise ValueError(f"Expected transforms of length {len(envs)}, got {len(transforms)}.")
        if not envs:
            return

        slots: dict[tuple[int, int], TopoTransform] = {}
        for i_row, (env, row) in enumerate(zip(envs, transforms)):
            if not _is_valid_sequence(row):
                raise TypeError(
                    f"Expected 1D sequence of length {n_mutable} at env index {i_row}, got {type(row).__name__}."
                )
            if len(row) != n_mutable:
                raise ValueError(f"Expected {n_mutable} region transforms at env index {i_row}, got {len(row)}.")
            for idx, item in enumerate(row):
                if item is None:
                    continue
                if not isinstance(item, TopoTransform):
                    raise TypeError(f"Expected TopoTransform or None at ({i_row}, {idx}), got {type(item).__name__}.")
                slots[(idx + 1, env)] = item
        if not slots:
            return
        self._submit_slots(slots, validate=validate, check_intersections=check_intersections)

    def get_topology(self, entity: "FEMEntity", env: int) -> EntityTopology:
        """Return a detached copy of the live `EntityTopology` of cloth `entity` in `env` on `gs.device`."""
        return self._get_topology_for_env(entity, self._validate_env_idx(env))

    def get_positions(self, entity: "FEMEntity", env: int) -> torch.Tensor:
        """Return live vertex positions `(n_verts, 3)` of cloth `entity` in `env` on `gs.device`."""
        return self._get_positions_for_env(entity, self._validate_env_idx(env))

    def get_velocities(self, entity: "FEMEntity", env: int) -> torch.Tensor:
        """Return live vertex velocities `(n_verts, 3)` of cloth `entity` in `env` on `gs.device`."""
        return self._get_velocities_for_env(entity, self._validate_env_idx(env))

    def set_vertex_constraints(
        self,
        entity: "FEMEntity",
        env: int,
        verts_idx: torch.Tensor,
        target_pos: torch.Tensor,
        *,
        is_soft_constraint: bool = False,
        stiffness: float = 0.0,
        link_idx: int = -1,
        link_local_pos: torch.Tensor | None = None,
    ) -> None:
        """Set or overwrite vertex constraints on cloth `entity` in `env` using `gs.device` tensors."""
        self._set_vertex_constraints_for_env(
            entity,
            self._validate_env_idx(env),
            verts_idx,
            target_pos,
            is_soft_constraint=is_soft_constraint,
            stiffness=stiffness,
            link_idx=link_idx,
            link_local_pos=link_local_pos,
        )

    def remove_vertex_constraints(
        self,
        entity: "FEMEntity",
        env: int,
        verts_idx: torch.Tensor | None = None,
    ) -> None:
        """Remove vertex constraints from `verts_idx` (or all vertices if None) of cloth `entity` in `env`."""
        self._remove_vertex_constraints_for_env(entity, self._validate_env_idx(env), verts_idx)
