"""Scoped render context emitting per-environment `DynamicMesh` shapes for mutated IPC cloth environments."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

import genesis as gs
from genesis.engine.render_context import (
    DynamicMesh,
    MeshKey,
    ScopedRenderContext,
    SegmentationKeys,
    Shape,
    ShapeRoles,
    select_view_shapes,
)
from genesis.engine.state_change import StateChange
from gs_ipc.topo import EntityTopology

from .coupler import IPCCoupler

if TYPE_CHECKING:
    from genesis.engine.entities.fem_entity import FEMEntity


@dataclass
class _CachedMesh:
    epoch: int
    mesh: DynamicMesh


class IPCScopedRenderContext(ScopedRenderContext[IPCCoupler]):
    """Per-environment `DynamicMesh` renderer for environments whose cloth topology mutated on `IPCCoupler`.

    Clean environments stay rendered by `FEMScopedRenderContext`'s shared batched mesh at zero overhead. When an
    environment mutates, `IPCCoupler` hides all cloth entities in that environment on `FEMScopedRenderContext` and this
    context emits one `DynamicMesh` per `(entity, env)` reading live positions from `FEMCowState`.
    """

    def build(self) -> None:
        self._meshes: dict[tuple["FEMEntity", int], _CachedMesh] = {}
        self._envs_tensors: dict[int, torch.Tensor] = {}
        self._staged_meshes: dict[tuple["FEMEntity", int], _CachedMesh] | None = None

    def _env_idx_tensor(self, i_b: int) -> torch.Tensor:
        tensor = self._envs_tensors.get(i_b)
        if tensor is None:
            with torch.inference_mode(False), torch.no_grad():
                tensor = torch.tensor([i_b], dtype=gs.tc_int, device=gs.device)
            self._envs_tensors[i_b] = tensor
        return tensor

    def _get_entity_topology(self, entity: "FEMEntity", i_b: int) -> EntityTopology:
        coupler = self.owner
        if coupler.n_envs == 0:
            return coupler.topo.get_topology(entity)
        return coupler.topo.get_topology(entity, i_b)

    def _get_entity_positions(self, entity: "FEMEntity", i_b: int) -> torch.Tensor:
        coupler = self.owner
        if coupler.n_envs == 0:
            return coupler.topo.get_positions(entity)
        return coupler.topo.get_positions(entity, i_b)

    def _build_dynamic_mesh(
        self, entity: "FEMEntity", i_b: int, tris: torch.Tensor, live_pos: torch.Tensor
    ) -> DynamicMesh:
        if len(entity.vgeoms) > 0:
            surface = entity.vgeoms[0].surface
            seg_keys = entity.vgeoms[0].seg_keys
        else:
            surface = entity.surface
            seg_keys = SegmentationKeys(entity.idx, entity.idx, MeshKey(entity.idx, 0))
        is_pinned = entity.surface.vis_mode is not None
        roles = ShapeRoles.of(entity.idx, is_looks=not is_pinned, is_debug=False)
        with torch.inference_mode(False), torch.no_grad():
            tris_buf = torch.empty(tris.shape, dtype=gs.tc_int, device=gs.device)
            tris_buf.copy_(tris)
            verts_buf = torch.empty((1, len(live_pos), 3), dtype=gs.tc_float, device=gs.device)
            verts_buf[0].copy_(live_pos)
        return DynamicMesh(
            tris_buf,
            surface,
            verts_buf,
            seg_keys=seg_keys,
            envs_idx=self._env_idx_tensor(i_b),
            roles=roles,
            invalidated_by={self.owner._fem_solver: (StateChange.GEOMETRY,)},
        )

    def stage_topology_meshes(
        self,
        pending_env_is_mutated: torch.Tensor,
        pending_env_epoch: torch.Tensor,
        staged_snapshots: Mapping[tuple[int, int], EntityTopology],
        staged_positions: Mapping[tuple[int, int], torch.Tensor],
    ) -> None:
        """Build the next per-(entity, env) `DynamicMesh` map during Phase 2 so Phase 3 is a pure swap."""
        coupler = self.owner
        if not coupler.is_active or not coupler._has_mutable_topology:
            self._staged_meshes = {}
            return
        registry = coupler._region_registry
        fem_cow = coupler._fem_cow_state
        if registry is None or fem_cow is None or not bool(pending_env_is_mutated.any().item()):
            self._staged_meshes = {}
            return

        fem_solver = coupler._fem_solver
        next_meshes: dict[tuple["FEMEntity", int], _CachedMesh] = {}
        for i_b in range(coupler.n_envs_):
            if not bool(pending_env_is_mutated[i_b].item()):
                continue
            epoch = int(pending_env_epoch[i_b].item())
            for entity in fem_solver.entities:
                key = (entity, i_b)
                region = registry.region_by_entity.get(entity)
                if region is not None and (region, i_b) in staged_snapshots:
                    topo = staged_snapshots[(region, i_b)]
                    if topo.n_tris == 0:
                        continue
                    live_pos = staged_positions[(region, i_b)]
                    mesh = self._build_dynamic_mesh(entity, i_b, topo.tris, live_pos)
                    next_meshes[key] = _CachedMesh(epoch=epoch, mesh=mesh)
                    continue

                topo = self._get_entity_topology(entity, i_b)
                if topo.n_tris == 0:
                    continue
                live_pos = self._get_entity_positions(entity, i_b)
                cached = self._meshes.get(key)
                if cached is not None and cached.epoch == epoch and cached.mesh.verts.shape[1] == len(live_pos):
                    next_meshes[key] = cached
                else:
                    mesh = self._build_dynamic_mesh(entity, i_b, topo.tris, live_pos)
                    next_meshes[key] = _CachedMesh(epoch=epoch, mesh=mesh)
        self._staged_meshes = next_meshes

    def commit_staged_meshes(self) -> None:
        """Install staged `DynamicMesh` map in Phase 3 with zero allocations."""
        assert self._staged_meshes is not None
        self._meshes = self._staged_meshes
        self._staged_meshes = None
        self._context.invalidate((self,))

    def abort_staged_meshes(self) -> None:
        """Discard staged `DynamicMesh` map, leaving live render meshes untouched."""
        self._staged_meshes = None

    def notify_topology_changed(self) -> None:
        """Rebuild or prune cached shapes after a selective/full reset and invalidate the context."""
        self._refresh_meshes()
        self._context.invalidate((self,))

    def refresh_positions(self) -> None:
        """Copy live mutated vertex positions into cached `DynamicMesh` buffers after a coupled substep."""
        if not self._meshes:
            return
        for (entity, i_b), cached in self._meshes.items():
            live_pos = self._get_entity_positions(entity, i_b)
            if cached.mesh.verts.shape[1] == len(live_pos):
                cached.mesh.verts[0].copy_(live_pos)

    def _refresh_meshes(self) -> None:
        coupler = self.owner
        if not coupler.is_active or not coupler._has_mutable_topology:
            self._meshes.clear()
            return
        registry = coupler._region_registry
        fem_cow = coupler._fem_cow_state
        if registry is None or fem_cow is None or not bool(registry.env_is_mutated.any().item()):
            self._meshes.clear()
            return

        fem_solver = coupler._fem_solver
        live_keys: set[tuple["FEMEntity", int]] = set()
        for i_b in range(coupler.n_envs_):
            if not bool(registry.env_is_mutated[i_b].item()):
                continue
            epoch = int(registry.env_epoch[i_b].item())
            for entity in fem_solver.entities:
                key = (entity, i_b)
                topo = self._get_entity_topology(entity, i_b)
                if topo.n_tris == 0:
                    self._meshes.pop(key, None)
                    continue
                live_pos = self._get_entity_positions(entity, i_b)
                cached = self._meshes.get(key)
                if cached is not None and cached.epoch == epoch and cached.mesh.verts.shape[1] == len(live_pos):
                    cached.mesh.verts[0].copy_(live_pos)
                else:
                    mesh = self._build_dynamic_mesh(entity, i_b, topo.tris, live_pos)
                    self._meshes[key] = _CachedMesh(epoch=epoch, mesh=mesh)
                live_keys.add(key)

        for stale_key in [k for k in self._meshes if k not in live_keys]:
            del self._meshes[stale_key]

    def update_shapes(self, envs_idx: torch.Tensor | None, view: str) -> tuple[Shape, ...]:
        coupler = self.owner
        if not coupler.is_active or not coupler._has_mutable_topology:
            return ()
        self._refresh_meshes()
        if not self._meshes:
            return ()
        return select_view_shapes([entry.mesh for entry in self._meshes.values()], view)

    def reset(self, envs_idx=None) -> None:
        super().reset(envs_idx)
        reset_envs = set(self._context._sanitize_envs_idx(envs_idx).tolist())
        for key in [k for k in self._meshes if k[1] in reset_envs]:
            del self._meshes[key]
        coupler = self.owner
        if coupler.is_active and coupler._has_mutable_topology:
            coupler._sync_fem_render_visibility()
            self._refresh_meshes()
        self._context.invalidate((self,))
