"""Rev 10 public topology managers (`TopoManager` and `BatchTopoManager`) for IPC cloth retopology."""

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING

import torch

import genesis as gs
import genesis.utils.geom as gu
from genesis.utils.misc import qd_to_torch

from . import transform as tr
from .transform import TRI, VERT, CooMatrix, EntityTopology, TopoChannelRegistry, TopoTransform, ValidatedTransform

if TYPE_CHECKING:
    from genesis.engine.entities.fem_entity import FEMEntity
    from gs_ipc.coupler.coupler import IPCCoupler


_ALLOWED_INT_DTYPES = (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64)


def _require_device_int_or_float(obj: object, *, name: str, kind: str) -> torch.Tensor:
    """Validate that `obj` is a `torch.Tensor` or same-device DLPack buffer on `gs.device` of int or float kind."""
    if isinstance(obj, torch.Tensor):
        t = obj
    else:
        if getattr(obj, "__array_interface__", None) is not None:
            raise TypeError(f"{name} must be a device tensor on {gs.device}, got host array {type(obj).__name__}.")
        dl_fn, dl_dev = getattr(obj, "__dlpack__", None), getattr(obj, "__dlpack_device__", None)
        if not callable(dl_fn) or not callable(dl_dev):
            raise TypeError(f"{name} must be a torch.Tensor or same-device DLPack object on {gs.device}.")
        dev_type, dev_id = dl_dev()
        _check_dlpack_device_fn = tr._check_dlpack_device
        _check_dlpack_device_fn(int(dev_type), int(dev_id), gs.device, name)
        t = torch.from_dlpack(obj)
    if tr._device_key(t.device) != tr._device_key(gs.device):
        raise TypeError(f"{name} must reside on {gs.device}, got {t.device}.")
    ok = t.dtype in _ALLOWED_INT_DTYPES if kind == "int" else (t.is_floating_point() and not t.is_complex())
    if not ok:
        raise TypeError(f"{name} must have a {kind} dtype, got {t.dtype}.")
    return t


def _check_seq(obj: object, expected_len: int, desc: str) -> Sequence:
    if not isinstance(obj, Sequence) or isinstance(obj, (Mapping, str, bytes, bytearray)):
        raise TypeError(f"{desc} must be a sequence of length {expected_len}, got {type(obj).__name__}.")
    if len(obj) != expected_len:
        raise ValueError(f"Expected {desc} of length {expected_len}, got {len(obj)}.")
    return obj


def _collect_region_row(
    row: object, n_m: int, env: int, slots: dict[tuple[int, int], TopoTransform], label: str
) -> None:
    for idx, item in enumerate(_check_seq(row, n_m, label)):
        if item is None:
            continue
        if not isinstance(item, TopoTransform):
            raise TypeError(f"Expected TopoTransform or None at {label}[{idx}], got {type(item).__name__}.")
        slots[(idx + 1, env)] = item


def _unpack_tri_connectivity(conn_tri: torch.Tensor | None, n_tris: int) -> torch.Tensor:
    if conn_tri is None:
        if n_tris > 0:
            raise ValueError("Invalid COO scalar, capacity or empty output row")
        return torch.empty((0, 3), dtype=gs.tc_int, device=gs.device)
    is_2d = conn_tri.ndim == 2
    if (is_2d and (conn_tri.shape[1] != 3 or conn_tri.shape[0] < n_tris)) or (
        not is_2d and conn_tri.shape[0] < 3 * n_tris
    ):
        raise ValueError("Invalid COO scalar, capacity or empty output row")
    raw = conn_tri[:n_tris] if is_2d else conn_tri[: 3 * n_tris].reshape(n_tris, 3)
    out = torch.empty((n_tris, 3), dtype=gs.tc_int, device=gs.device)
    if n_tris > 0:
        out.copy_(raw)
    return out


class _Topology:
    """Shared base for unbatched `TopoManager` and batched `BatchTopoManager`."""

    def __init__(self, coupler: "IPCCoupler") -> None:
        self._coupler = coupler
        self._channel_registry = TopoChannelRegistry()
        self._immutable_topologies: dict["FEMEntity", EntityTopology] = {}
        reg = coupler._region_registry
        with torch.inference_mode(False), torch.no_grad():
            for entity in coupler._fem_solver.entities:
                if reg is not None and entity in reg.region_by_entity:
                    continue
                src = entity.elems if isinstance(entity.material, gs.materials.FEM.Cloth) else entity.surface_triangles
                tris_t = torch.as_tensor(src, dtype=gs.tc_int, device=gs.device).contiguous()
                rest_t = (
                    tr._to_normal_tensor(entity.init_positions).to(dtype=gs.tc_float, device=gs.device).contiguous()
                )
                self._immutable_topologies[entity] = EntityTopology(
                    entity.n_vertices, int(tris_t.shape[0]), tris_t, tr.unique_sorted_edges(tris_t), rest_t, 0, True
                )

    @property
    def version(self) -> int:
        """Monotonic counter incremented on every committed topology batch or reset of a mutated environment."""
        reg = self._coupler._region_registry
        return 0 if reg is None else reg.version

    def channels(self) -> tuple[str, ...]:
        """Return registered topology channel names."""
        return self._channel_registry.channels()

    def mutable_regions(self) -> tuple[int, ...]:
        """Return the tuple of mutable region IDs `(1, 2, ..., M)`."""
        reg = self._coupler._region_registry
        return () if reg is None else tuple(range(1, reg.n_regions))

    def _validate_fem_entity(self, entity: "FEMEntity") -> "FEMEntity":
        if entity not in self._coupler._fem_solver.entities:
            raise ValueError(f"Entity {entity!r} does not belong to this IPCCoupler's FEM solver.")
        return entity

    def region_of(self, entity: "FEMEntity") -> int:
        """Return `0` for an immutable FEM entity or `1..M` for a mutable cloth entity."""
        self._validate_fem_entity(entity)
        reg = self._coupler._region_registry
        return int(reg.region_by_entity[entity]) if (reg is not None and entity in reg.region_by_entity) else 0

    def mutable_index(self, entity: "FEMEntity") -> int:
        """Return the 0-based index of a mutable cloth entity within `mutable_regions()`."""
        region = self.region_of(entity)
        if region == 0:
            raise ValueError("Geometry is immutable")
        return region - 1

    def _validate_env_idx(self, env: int) -> int:
        if isinstance(env, bool) or not isinstance(env, int):
            raise TypeError(f"env must be an int, got {type(env).__name__}.")
        if not (0 <= env < self._coupler.n_envs_):
            raise ValueError(f"env {env} is out of range [0, {self._coupler.n_envs_}).")
        return env

    def _immutable_region0_slice(self, entity: "FEMEntity") -> slice:
        span = self._coupler._immutable_region0_spans.get(entity)
        if span is None:
            raise ValueError(f"Entity {entity!r} does not belong to immutable Region 0 of this IPCCoupler.")
        return span

    def _epoch_for_env(self, env: int) -> int:
        reg = self._coupler._region_registry
        return 0 if reg is None else int(reg.env_epoch[env].item())

    def _is_shared_for_env(self, entity: "FEMEntity", env: int) -> bool:
        region, reg = self.region_of(entity), self._coupler._region_registry
        return True if (reg is None or region == 0) else bool(reg.region_is_shared[region, env].item())

    def _is_mutated_for_env(self, env: int) -> bool:
        reg = self._coupler._region_registry
        return False if reg is None else bool(reg.env_is_mutated[env].item())

    def _get_topology_internal(self, entity: "FEMEntity", env: int) -> EntityTopology:
        reg = self._coupler._region_registry
        if reg is not None and entity in reg.region_by_entity:
            return reg.get_topology(reg.region_by_entity[entity], env)
        topo = self._immutable_topologies.get(entity)
        if topo is None:
            raise ValueError(f"Entity {entity!r} does not belong to this IPCCoupler's FEM solver.")
        return topo

    def _get_topology_for_env(self, entity: "FEMEntity", env: int) -> EntityTopology:
        t = self._get_topology_internal(entity, env)
        with torch.inference_mode(False), torch.no_grad():
            return EntityTopology(
                t.n_verts, t.n_tris, t.tris.clone(), t.edges.clone(), t.rest_pos.clone(), t.epoch, t.is_shared
            )

    def _get_node_state_for_env(self, entity: "FEMEntity", env: int, field: str) -> torch.Tensor:
        self._validate_fem_entity(entity)
        reg, fem_cow = self._coupler._region_registry, self._coupler._fem_cow_state
        with torch.inference_mode(False), torch.no_grad():
            if reg is not None and fem_cow is not None and bool(reg.env_is_mutated[env].item()):
                getter = fem_cow.get_region_positions if field == "pos" else fem_cow.get_region_velocities
                if entity in reg.region_by_entity:
                    return getter(reg.region_by_entity[entity], env)
                return getter(0, env)[self._immutable_region0_slice(entity)].clone()
            src = getattr(self._coupler._fem_solver.fem_state.vertices, field)
            return qd_to_torch(src, copy=False)[entity.v_start : entity.v_start + entity.n_vertices, env].clone()

    def _normalize_pos_tensor(self, tensor: torch.Tensor, n_sel: int, *, name: str) -> torch.Tensor:
        raw = _require_device_int_or_float(tensor, name=name, kind="float")
        with torch.inference_mode(False), torch.no_grad():
            t = tr._to_normal_tensor(raw).to(dtype=gs.tc_float)
            if t.ndim == 1 and t.shape == (3,):
                return t.unsqueeze(0).expand(n_sel, 3).contiguous()
            if t.shape == (n_sel, 3):
                return t.contiguous()
            raise ValueError(f"{name} must have shape (3,) or ({n_sel}, 3), got {tuple(t.shape)}.")

    def _link_pose_for_env(self, link_idx: int, env: int) -> tuple[torch.Tensor, torch.Tensor]:
        rs, envs_arg = self._coupler._rigid_solver, [env] if self._coupler.n_envs > 0 else None
        p = rs.get_links_pos(links_idx=link_idx, envs_idx=envs_arg).reshape(-1, 3)[0]
        q = rs.get_links_quat(links_idx=link_idx, envs_idx=envs_arg).reshape(-1, 4)[0]
        return p, q

    def _check_verts_bounds(self, verts_i64: torch.Tensor, n_verts: int, entity: "FEMEntity", env: int) -> torch.Tensor:
        if bool(((verts_i64 < 0) | (verts_i64 >= n_verts)).any().item()):
            raise ValueError(f"verts_idx must lie in [0, {n_verts}) for entity {entity!r} in env {env}.")
        with torch.inference_mode(False), torch.no_grad():
            return verts_i64.to(dtype=gs.tc_int).contiguous()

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
        rs = self._coupler._rigid_solver
        if link_idx >= 0 and (not rs.is_active or link_idx >= rs.n_links):
            raise ValueError(f"link_idx {link_idx} is out of range.")

        verts_raw = _require_device_int_or_float(verts_idx, name="verts_idx", kind="int")
        with torch.inference_mode(False), torch.no_grad():
            verts_i64 = tr._to_normal_tensor(verts_raw).to(dtype=torch.int64).reshape(-1)
        n_sel = int(verts_i64.shape[0])
        targets_t = self._normalize_pos_tensor(target_pos, n_sel, name="target_pos")
        local_t = (
            None if link_local_pos is None else self._normalize_pos_tensor(link_local_pos, n_sel, name="link_local_pos")
        )
        if n_sel == 0:
            return

        reg, fem_cow = self._coupler._region_registry, self._coupler._fem_cow_state
        if not (reg is not None and fem_cow is not None and bool(reg.env_is_mutated[env].item())):
            verts_t = self._check_verts_bounds(verts_i64, entity.n_vertices, entity, env)
            targets_clean = targets_t
            if link_idx >= 0 and local_t is not None:
                with torch.inference_mode(False), torch.no_grad():
                    lp0, lq0 = self._link_pose_for_env(link_idx, env)
                    targets_clean = lp0.unsqueeze(0) + gu.transform_by_quat(local_t, lq0.unsqueeze(0).expand(n_sel, 4))
            if n_sel > 1:
                with torch.inference_mode(False), torch.no_grad():
                    uniq, inv = torch.unique(verts_i64, return_inverse=True)
                    if int(uniq.shape[0]) < n_sel:
                        order = torch.arange(n_sel, dtype=torch.int64, device=gs.device)
                        last_pos = torch.full((int(uniq.shape[0]),), -1, dtype=torch.int64, device=gs.device)
                        last_pos.scatter_reduce_(0, inv, order, reduce="amax", include_self=False)
                        verts_t = verts_t[last_pos].contiguous()
                        targets_clean = targets_clean[last_pos].contiguous()
            envs_arg = None if self._coupler.n_envs == 0 else [env]
            self._coupler._fem_solver.set_vertex_constraints(
                verts_t + entity.v_start, targets_clean, link_idx, is_soft_constraint, stiffness, envs_arg
            )
            return

        assert reg is not None and fem_cow is not None
        if entity in reg.region_by_entity:
            region = reg.region_by_entity[entity]
            offset, n_v = 0, int(reg.n_verts[region, env].item())
        else:
            span = self._immutable_region0_slice(entity)
            region, offset, n_v = 0, span.start, span.stop - span.start
        verts_t = self._check_verts_bounds(verts_i64, n_v, entity, env)

        if link_idx >= 0 and local_t is None:
            with torch.inference_mode(False), torch.no_grad():
                lp0, lq0 = self._link_pose_for_env(link_idx, env)
                local_t = gu.transform_by_quat(
                    targets_t - lp0.unsqueeze(0), gu.inv_quat(lq0).unsqueeze(0).expand(n_sel, 4)
                )
        fem_cow.set_vertex_constraints(
            region,
            env,
            verts_t + offset,
            targets_t,
            is_soft_constraint=is_soft_constraint,
            stiffness=stiffness,
            link_idx=link_idx,
            link_local_pos=local_t,
        )

    def _remove_vertex_constraints_for_env(
        self, entity: "FEMEntity", env: int, verts_idx: torch.Tensor | None = None
    ) -> None:
        self._validate_fem_entity(entity)
        verts_i64: torch.Tensor | None = None
        if verts_idx is not None:
            raw = _require_device_int_or_float(verts_idx, name="verts_idx", kind="int")
            with torch.inference_mode(False), torch.no_grad():
                verts_i64 = tr._to_normal_tensor(raw).to(dtype=torch.int64).reshape(-1)

        reg, fem_cow = self._coupler._region_registry, self._coupler._fem_cow_state
        if not (reg is not None and fem_cow is not None and bool(reg.env_is_mutated[env].item())):
            if verts_i64 is None:
                with torch.inference_mode(False), torch.no_grad():
                    vg = torch.arange(
                        entity.v_start, entity.v_start + entity.n_vertices, dtype=gs.tc_int, device=gs.device
                    )
            else:
                if int(verts_i64.numel()) == 0:
                    return
                vg = self._check_verts_bounds(verts_i64, entity.n_vertices, entity, env)
                if int(vg.shape[0]) > 1:
                    with torch.inference_mode(False), torch.no_grad():
                        vg = torch.unique(vg).to(dtype=gs.tc_int).contiguous()
                vg = vg + entity.v_start
            envs_arg = None if self._coupler.n_envs == 0 else [env]
            self._coupler._fem_solver.remove_vertex_constraints(vg, envs_idx=envs_arg)
            return

        assert reg is not None and fem_cow is not None
        if entity in reg.region_by_entity:
            fem_cow.remove_vertex_constraints(reg.region_by_entity[entity], env, verts_i64)
            return
        span = self._immutable_region0_slice(entity)
        if verts_i64 is None:
            with torch.inference_mode(False), torch.no_grad():
                vr = torch.arange(span.start, span.stop, dtype=gs.tc_int, device=gs.device)
        else:
            if int(verts_i64.numel()) == 0:
                return
            vr = self._check_verts_bounds(verts_i64, span.stop - span.start, entity, env) + span.start
        fem_cow.remove_vertex_constraints(0, env, vr)

    def _split_global_transform(
        self, transform: TopoTransform, env: int, *, validate: bool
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
                extra = transform.matrix(ch)
                if any(torch.stack((extra.nnz, extra.n_rows)).tolist()):
                    raise ValueError(f"Unsupported non-empty topology channel {ch!r} for shell entity.")

        entities = self._coupler._fem_solver.entities
        n_ent = len(entities)
        if n_ent == 0:
            return {}

        topos = [self._get_topology_internal(e, env) for e in entities]
        old_nv, old_nt = [t.n_verts for t in topos], [t.n_tris for t in topos]
        entity_regions = [self.region_of(e) for e in entities]
        old_v_starts, old_t_starts, v_cur, t_cur = [], [], 0, 0
        for nv, nt in zip(old_nv, old_nt):
            old_v_starts.append(v_cur)
            old_t_starts.append(t_cur)
            v_cur, t_cur = v_cur + nv, t_cur + nt

        wv_r, wv_c, wv_v, new_tv, _ = tr.validate_coo_matrix(
            transform.matrix(VERT), v_cur, mode="vertex", validate=validate
        )
        wt_r, wt_c, wt_v, new_tt, _ = tr.validate_coo_matrix(
            transform.matrix(TRI), t_cur, mode="element", validate=validate
        )

        dev = gs.device
        with torch.inference_mode(False), torch.no_grad():
            new_tris = _unpack_tri_connectivity(transform.connectivity(TRI), new_tt)
            if new_tt > 0 and bool(((new_tris < 0) | (new_tris >= new_tv)).any().item()):
                raise ValueError("Invalid vertex index or connectivity crosses geometry ownership")

            ent_ids = torch.arange(n_ent, dtype=gs.tc_int, device=dev)
            ei = torch.empty((0,), dtype=gs.tc_int, device=dev)
            ef = torch.empty((0,), dtype=gs.tc_float, device=dev)
            old_vo = (
                torch.repeat_interleave(ent_ids, torch.tensor(old_nv, dtype=torch.int64, device=dev), output_size=v_cur)
                if v_cur
                else ei
            )
            old_to = (
                torch.repeat_interleave(ent_ids, torch.tensor(old_nt, dtype=torch.int64, device=dev), output_size=t_cur)
                if t_cur
                else ei
            )

            def _owners(row_t, col_t, old_o, n_new):
                if n_new == 0:
                    return ei, ei
                eo, ri64 = old_o[col_t.to(torch.int64)], row_t.to(torch.int64)
                lo = torch.full((n_new,), n_ent, dtype=gs.tc_int, device=dev)
                hi = torch.full((n_new,), -1, dtype=gs.tc_int, device=dev)
                lo.scatter_reduce_(0, ri64, eo, reduce="amin", include_self=False)
                hi.scatter_reduce_(0, ri64, eo, reduce="amax", include_self=False)
                if bool((lo != hi).any().item()):
                    raise ValueError("Invalid vertex index or connectivity crosses geometry ownership")
                return eo, lo

            wv_eo, new_vo = _owners(wv_r, wv_c, old_vo, new_tv)
            wt_eo, new_to = _owners(wt_r, wt_c, old_to, new_tt)
            if new_tt > 0 and bool((new_vo[new_tris.to(torch.int64)] != new_to[:, None]).any().item()):
                raise ValueError("Invalid vertex index or connectivity crosses geometry ownership")

            v_g2l = torch.empty((new_tv,), dtype=gs.tc_int, device=dev)
            t_g2l = torch.empty((new_tt,), dtype=gs.tc_int, device=dev)
            local_tfs: dict[int, TopoTransform] = {}
            changed: dict[int, TopoTransform] = {}

            def _coo(r, c, v, nr, nc):
                return CooMatrix(
                    r.contiguous(),
                    c.contiguous(),
                    v.contiguous(),
                    torch.tensor(int(r.shape[0]), dtype=gs.tc_int, device=dev),
                    torch.tensor(nr, dtype=gs.tc_int, device=dev),
                    torch.tensor(nc, dtype=gs.tc_int, device=dev),
                )

            for i in range(n_ent):
                region, nv_old, nt_old = entity_regions[i], old_nv[i], old_nt[i]
                gv = torch.nonzero(new_vo == i, as_tuple=False).reshape(-1)
                gt = torch.nonzero(new_to == i, as_tuple=False).reshape(-1)
                nv_new, nt_new = int(gv.shape[0]), int(gt.shape[0])

                if nv_new > 0:
                    v_g2l[gv] = torch.arange(nv_new, dtype=gs.tc_int, device=dev)
                    vm = wv_eo == i
                    lr_v, lc_v, lv_v = (
                        v_g2l[wv_r[vm].to(torch.int64)],
                        (wv_c[vm] - old_v_starts[i]).to(gs.tc_int),
                        wv_v[vm],
                    )
                else:
                    lr_v, lc_v, lv_v = ei, ei, ef

                if nt_new > 0:
                    t_g2l[gt] = torch.arange(nt_new, dtype=gs.tc_int, device=dev)
                    tm = wt_eo == i
                    lr_t, lc_t, lv_t = (
                        t_g2l[wt_r[tm].to(torch.int64)],
                        (wt_c[tm] - old_t_starts[i]).to(gs.tc_int),
                        wt_v[tm],
                    )
                    l_tris = v_g2l[new_tris[gt].to(torch.int64)]
                else:
                    lr_t, lc_t, lv_t, l_tris = ei, ei, ef, torch.empty((0, 3), dtype=gs.tc_int, device=dev)

                is_id = (
                    tr._is_identity_coo(lr_v, lc_v, lv_v, nv_new, nv_old)
                    and tr._is_identity_coo(lr_t, lc_t, lv_t, nt_new, nt_old)
                    and bool(torch.equal(l_tris, topos[i].tris))
                )
                if region == 0:
                    vc = nv_new == 0 or int((gv[-1] - gv[0]).item()) == nv_new - 1
                    tc = nt_new == 0 or int((gt[-1] - gt[0]).item()) == nt_new - 1
                    if not (is_id and vc and tc):
                        raise ValueError("Immutable topology block permits only a shift")
                    continue

                tf_loc = (
                    TopoTransform()
                    .register(VERT, _coo(lr_v, lc_v, lv_v, nv_new, nv_old))
                    .register(TRI, _coo(lr_t, lc_t, lv_t, nt_new, nt_old), l_tris.contiguous())
                )
                local_tfs[region] = tf_loc
                if not is_id:
                    changed[region] = tf_loc

        return changed if changed else local_tfs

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
        reg, fem_cow, cow_c = coupler._region_registry, coupler._fem_cow_state, coupler._cow_contact_system
        if reg is None or fem_cow is None or cow_c is None:
            raise ValueError("This IPCCoupler has no mutable cloth entities (`IPCCloth(mutable_topology=True)`).")

        # Phase 1: Pure device validation against live state (zero state mutation on any failure)
        coupler._sync_pending_geometry_before_commit()
        touched = sorted({env for _, env in slots_transforms})
        newly = [env for env in touched if not bool(reg.env_is_mutated[env].item())]

        with torch.inference_mode(False), torch.no_grad():
            f_st = coupler._fem_solver.fem_state
            clean_pos = qd_to_torch(f_st.vertices.pos, copy=False) if newly else None
            clean_vel = qd_to_torch(f_st.vertices.vel, copy=False) if newly else None
            clean_vc = (
                qd_to_torch(coupler._fem_solver.vertex_constraints.vertices_constraint_idx, copy=False)
                if newly
                else None
            )

        validated: dict[tuple[int, int], ValidatedTransform] = {}
        derived_shells: dict[tuple[int, int], tr.DerivedShellRegion] = {}
        counts: dict[tuple[int, int], tuple[int, int, int]] = {}
        snaps: dict[tuple[int, int], EntityTopology] = {}
        staged_pos: dict[tuple[int, int], torch.Tensor] = {}

        for (r, env), tf in slots_transforms.items():
            old_t, is_mut = reg.get_topology(r, env), bool(reg.env_is_mutated[env].item())
            with torch.inference_mode(False), torch.no_grad():
                if is_mut:
                    hc = fem_cow.column("con_meta").read_slice_torch(r, env)[:, 0] != 0
                    old_fix = (hc | fem_cow.column("is_fixed").read_slice_torch(r, env)).to(gs.tc_bool)
                else:
                    assert clean_vc is not None
                    old_fix = (clean_vc[fem_cow.region_clean_vertex_indices(r), env] >= 0).to(gs.tc_bool)

            vt = tr.validate_entity_transform(
                tf,
                old_t.n_verts,
                old_t.n_tris,
                old_t.rest_pos,
                old_t.tris,
                old_is_fixed=old_fix,
                registry=self._channel_registry,
                validate=validate,
            )

            with torch.inference_mode(False), torch.no_grad():
                if vt.n_new_verts == 0:
                    new_p = torch.empty((0, 3), dtype=gs.tc_float, device=gs.device)
                else:
                    old_p = (
                        fem_cow.get_region_positions(r, env)
                        if is_mut
                        else clean_pos[fem_cow.region_clean_vertex_indices(r), env]
                    )
                    new_p = tr.apply_coo_spmv(vt.wv_row, vt.wv_col, vt.wv_val, vt.n_new_verts, old_p).to(gs.tc_float)
                    if not bool(torch.isfinite(new_p).all().item()):
                        raise ValueError(
                            f"Migrated live vertex positions contain NaN or Inf for region {r} in env {env}."
                        )
                    if validate and vt.n_new_tris > 0:
                        ea = new_p[vt.new_tris[:, 1].to(torch.int64)] - new_p[vt.new_tris[:, 0].to(torch.int64)]
                        eb = new_p[vt.new_tris[:, 2].to(torch.int64)] - new_p[vt.new_tris[:, 0].to(torch.int64)]
                        if not bool(
                            (0.5 * torch.linalg.vector_norm(torch.linalg.cross(ea, eb, dim=-1), dim=-1) > 0.0)
                            .all()
                            .item()
                        ):
                            raise ValueError(
                                f"Migrated live triangles for region {r} in env {env} must have strictly positive area."
                            )

                tmpl = cow_c._region_templates[r]
                d_shell = tr.derive_shell_region(
                    vt.new_rest_pos,
                    vt.new_tris,
                    thickness=tmpl.shell_thickness,
                    rho=tmpl.rho,
                    bending=tmpl.bending,
                    bending_E=tmpl.bending_E,
                )
                edges_t = d_shell.edges_verts_idx.clone()
                counts[(r, env)] = (vt.n_new_verts, vt.n_new_tris, int(edges_t.shape[0]))
                snaps[(r, env)] = EntityTopology(
                    vt.n_new_verts,
                    vt.n_new_tris,
                    vt.new_tris.clone(),
                    edges_t,
                    vt.new_rest_pos.clone(),
                    int(reg.env_epoch[env].item()) + 1,
                    False,
                )
                staged_pos[(r, env)] = new_p
            validated[(r, env)] = vt
            derived_shells[(r, env)] = d_shell

        cm = coupler._contact_model
        clean_as, clean_ai = (
            (cm.adhesion_slots, cm.adhesion_info) if (cm is not None and cm.has_adhesion) else (None, None)
        )
        do_chk = coupler.options.intersection_check if check_intersections is None else bool(check_intersections)
        pend_envs = [
            e
            for e in newly
            if bool(coupler._pending_geometry_mask[e].item()) and not bool(coupler._envs_is_started[e].item())
        ]
        envs_chk = touched if do_chk else pend_envs

        rc = coupler._ipc_render_context()
        newly_m = keep_pend = mut_m = act_m = None

        # Phase 2: Two-phase transactional staging + GPU ET check + render/mask staging
        staged_ok = False
        try:
            reg.begin_batch(counts, snaps)
            fem_cow.stage_commit(
                validated,
                current_clean_pos=clean_pos,
                current_clean_vel=clean_vel,
                clean_constraints_reader=coupler._fem_solver.vertex_constraints,
                derived_shells=derived_shells,
            )
            cow_c.stage_commit(
                validated,
                clean_contact_state=coupler._contact_system.contact_state,
                clean_adhesion_slots=clean_as,
                clean_adhesion_info=clean_ai,
                derived_shells=derived_shells,
            )
            if envs_chk:
                hit = cow_c.find_staged_intersections(
                    envs_chk,
                    clean_contact_state=coupler._contact_system.contact_state,
                    proxy_clean_start=coupler._n_fem_surface_verts,
                    n_imm_fem_verts=int(reg.template_verts[0].item()),
                    n_proxy_verts=coupler._n_proxy_verts,
                )
                if hit is not None:
                    he, hre, hi_e, hrt, hi_t = hit
                    gs.raise_exception(
                        f"Topology commit detected an edge-triangle intersection in env {he} "
                        f"(region {hre} edge {hi_e} intersects region {hrt} triangle {hi_t}); commit aborted atomically."
                    )

            with torch.inference_mode(False), torch.no_grad():
                if newly and cm is not None and cm.has_adhesion:
                    newly_m = torch.zeros((coupler.n_envs_,), dtype=gs.tc_bool, device=gs.device)
                    newly_m[newly] = True
                unstarted_new = [e for e in newly if not bool(coupler._envs_is_started[e].item())]
                if unstarted_new:
                    keep_pend = torch.ones((coupler.n_envs_,), dtype=torch.bool, device=gs.device)
                    keep_pend[unstarted_new] = False
                p_mut = reg.pending_env_is_mutated
                assert p_mut is not None and reg.pending_env_epoch is not None
                has_pm = bool(p_mut.any().item())
                if has_pm:
                    mut_m = p_mut.to(dtype=gs.tc_bool, device=gs.device).contiguous()
                    act_m = (~p_mut).to(dtype=gs.tc_bool, device=gs.device).contiguous()

            if rc is not None:
                rc.stage_topology_meshes(p_mut, reg.pending_env_epoch, snaps, staged_pos)
            if has_pm:
                with torch.inference_mode(False), torch.no_grad():
                    cur_act = (~reg.env_is_mutated).to(dtype=gs.tc_bool, device=gs.device).contiguous()
                coupler._sync_fem_render_visibility(active_mask=cur_act, use_precomputed=True)
            staged_ok = True
        finally:
            if not staged_ok:
                fem_cow.abort_staged()
                cow_c.abort_staged()
                if rc is not None:
                    rc.abort_staged_meshes()
                if reg.is_batch_pending:
                    reg.abort_batch()

        # Phase 3: Atomic commit across all staged systems (zero fallible allocations)
        fem_cow.commit_staged()
        cow_c.commit_staged()
        reg.commit_batch()
        coupler._clear_consumed_precommit_geometry(keep_pend)
        if newly_m is not None and cm is not None:
            cm.clear_envs(newly_m)
        coupler._publish_topology_state(
            mutated_mask=mut_m, active_mask=act_m, use_precomputed_masks=True, use_staged_render=rc is not None
        )


class TopoManager(_Topology):
    """Unbatched Rev 10 topology manager exposed as `coupler.topo` when `scene.n_envs == 0`."""

    def epoch(self) -> int:
        """Return the number of committed topology changes since the last reset."""
        return self._epoch_for_env(0)

    def is_shared(self, entity: "FEMEntity") -> bool:
        """Return whether cloth `entity` still shares its initial template topology."""
        return self._is_shared_for_env(entity, 0)

    def is_mutated(self) -> bool:
        """Return whether the scene has deviated from its initial template topology since its last reset."""
        return self._is_mutated_for_env(0)

    def commit(
        self, transform: TopoTransform | None, *, validate: bool = True, check_intersections: bool | None = None
    ) -> None:
        """Atomically apply a global FEM `TopoTransform` (covering all cloths in flat entity order) or `None`."""
        if transform is None:
            return
        if not isinstance(transform, TopoTransform):
            raise TypeError(f"Expected TopoTransform or None, got {type(transform).__name__}.")
        per_r = self._split_global_transform(transform, env=0, validate=validate)
        if per_r:
            self._submit_slots(
                {(r, 0): tf for r, tf in per_r.items()}, validate=validate, check_intersections=check_intersections
            )

    def commit_regions(
        self,
        transforms: Sequence[TopoTransform | None],
        *,
        validate: bool = True,
        check_intersections: bool | None = None,
    ) -> None:
        """Atomically apply per-mutable-region `TopoTransform | None` entries (`len == len(mutable_regions())`)."""
        slots: dict[tuple[int, int], TopoTransform] = {}
        _collect_region_row(transforms, len(self.mutable_regions()), 0, slots, "transforms")
        if slots:
            self._submit_slots(slots, validate=validate, check_intersections=check_intersections)

    def get_topology(self, entity: "FEMEntity") -> EntityTopology:
        """Return a detached copy of the live `EntityTopology` of cloth `entity` on `gs.device`."""
        return self._get_topology_for_env(entity, 0)

    def get_positions(self, entity: "FEMEntity") -> torch.Tensor:
        """Return live vertex positions `(n_verts, 3)` of cloth `entity` on `gs.device`."""
        return self._get_node_state_for_env(entity, 0, "pos")

    def get_velocities(self, entity: "FEMEntity") -> torch.Tensor:
        """Return live vertex velocities `(n_verts, 3)` of cloth `entity` on `gs.device`."""
        return self._get_node_state_for_env(entity, 0, "vel")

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

    def remove_vertex_constraints(self, entity: "FEMEntity", verts_idx: torch.Tensor | None = None) -> None:
        """Remove vertex constraints from `verts_idx` (or all vertices if None) of cloth `entity`."""
        self._remove_vertex_constraints_for_env(entity, 0, verts_idx)


class BatchTopoManager(_Topology):
    """Batched Rev 10 topology manager exposed as `coupler.topo` when `scene.n_envs >= 1`."""

    @property
    def num_envs(self) -> int:
        """Return the number of batched environments."""
        return self._coupler.n_envs

    def _validate_env_indices_tensor(self, env_indices: torch.Tensor) -> list[int]:
        env_t = tr._require_device_tensor(env_indices, expected_dtype=gs.tc_int, name="env_indices")
        if env_t.ndim != 1:
            raise ValueError(f"env_indices must be 1D, got shape {tuple(env_t.shape)}.")
        k = int(env_t.shape[0])
        if k == 0:
            return []
        with torch.inference_mode(False), torch.no_grad():
            e64 = tr._to_normal_tensor(env_t).to(dtype=torch.int64)
            if bool(((e64 < 0) | (e64 >= self.num_envs)).any().item()) or int(torch.unique(e64).shape[0]) != k:
                raise ValueError("Invalid or duplicate topology environment")
            return [int(e) for e in e64.tolist()]

    def epoch(self, env: int) -> int:
        """Return the number of committed topology changes in `env` since its last reset."""
        return self._epoch_for_env(self._validate_env_idx(env))

    def is_shared(self, entity: "FEMEntity", env: int) -> bool:
        """Return whether cloth `entity` still shares its template topology in `env`."""
        return self._is_shared_for_env(entity, self._validate_env_idx(env))

    def is_mutated(self, env: int) -> bool:
        """Return whether `env` has deviated from its initial template topology since its last reset."""
        return self._is_mutated_for_env(self._validate_env_idx(env))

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
        slots: dict[tuple[int, int], TopoTransform] = {}
        for idx, (env, item) in enumerate(zip(envs, _check_seq(transforms, len(envs), "transforms"))):
            if item is None:
                continue
            if not isinstance(item, TopoTransform):
                raise TypeError(f"Expected TopoTransform or None at transform index {idx}, got {type(item).__name__}.")
            for r, loc_tf in self._split_global_transform(item, env=env, validate=validate).items():
                slots[(r, env)] = loc_tf
        if slots:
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
        envs, n_m = self._validate_env_indices_tensor(env_indices), len(self.mutable_regions())
        slots: dict[tuple[int, int], TopoTransform] = {}
        for i_row, (env, row) in enumerate(zip(envs, _check_seq(transforms, len(envs), "transforms"))):
            _collect_region_row(row, n_m, env, slots, f"transforms[{i_row}]")
        if slots:
            self._submit_slots(slots, validate=validate, check_intersections=check_intersections)

    def get_topology(self, entity: "FEMEntity", env: int) -> EntityTopology:
        """Return a detached copy of the live `EntityTopology` of cloth `entity` in `env` on `gs.device`."""
        return self._get_topology_for_env(entity, self._validate_env_idx(env))

    def get_positions(self, entity: "FEMEntity", env: int) -> torch.Tensor:
        """Return live vertex positions `(n_verts, 3)` of cloth `entity` in `env` on `gs.device`."""
        return self._get_node_state_for_env(entity, self._validate_env_idx(env), "pos")

    def get_velocities(self, entity: "FEMEntity", env: int) -> torch.Tensor:
        """Return live vertex velocities `(n_verts, 3)` of cloth `entity` in `env` on `gs.device`."""
        return self._get_node_state_for_env(entity, self._validate_env_idx(env), "vel")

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

    def remove_vertex_constraints(self, entity: "FEMEntity", env: int, verts_idx: torch.Tensor | None = None) -> None:
        """Remove vertex constraints from `verts_idx` (or all vertices if None) of cloth `entity` in `env`."""
        self._remove_vertex_constraints_for_env(entity, self._validate_env_idx(env), verts_idx)
