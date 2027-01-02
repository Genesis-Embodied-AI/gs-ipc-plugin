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
    """Per-environment `DynamicMesh` renderer for environments whose cloth topology mutated on `IPCCoupler`."""

    def build(self) -> None:
        self._meshes: dict[tuple["FEMEntity", int], _CachedMesh] = {}
        self._envs_tensors: dict[int, torch.Tensor] = {}
        self._staged_meshes: dict[tuple["FEMEntity", int], _CachedMesh] | None = None
        self._entity_meta: dict["FEMEntity", tuple] = {}
        if self.owner.is_active:
            for entity in self.owner._fem_solver.entities:
                self._cache_entity_meta(entity)

    def _cache_entity_meta(self, entity: "FEMEntity") -> tuple:
        meta = self._entity_meta.get(entity)
        if meta is None:
            if len(entity.vgeoms) > 0:
                surface, seg_keys = entity.vgeoms[0].surface, entity.vgeoms[0].seg_keys
            else:
                surface, seg_keys = entity.surface, SegmentationKeys(entity.idx, entity.idx, MeshKey(entity.idx, 0))
            roles = ShapeRoles.of(entity.idx, is_looks=entity.surface.vis_mode is None, is_debug=False)
            meta = (surface, seg_keys, roles)
            self._entity_meta[entity] = meta
        return meta

    def _has_cow(self) -> bool:
        c = self.owner
        return (
            c.is_active and c._has_mutable_topology and c._region_registry is not None and c._fem_cow_state is not None
        )

    def _env_idx_tensor(self, i_b: int) -> torch.Tensor:
        t = self._envs_tensors.get(i_b)
        if t is None:
            with torch.inference_mode(False), torch.no_grad():
                t = torch.tensor([i_b], dtype=gs.tc_int, device=gs.device)
            self._envs_tensors[i_b] = t
        return t

    def _get_entity_topology(self, entity: "FEMEntity", i_b: int) -> EntityTopology:
        c = self.owner
        return c.topo.get_topology(entity) if c.n_envs == 0 else c.topo.get_topology(entity, i_b)

    def _get_entity_positions(self, entity: "FEMEntity", i_b: int) -> torch.Tensor:
        c = self.owner
        return c.topo.get_positions(entity) if c.n_envs == 0 else c.topo.get_positions(entity, i_b)

    def _build_dynamic_mesh(
        self, entity: "FEMEntity", i_b: int, tris: torch.Tensor, live_pos: torch.Tensor
    ) -> DynamicMesh:
        surface, seg_keys, roles = self._cache_entity_meta(entity)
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
        if not self._has_cow() or not bool(pending_env_is_mutated.any().item()):
            self._staged_meshes = {}
            return
        coupler, reg = self.owner, self.owner._region_registry
        assert reg is not None
        next_meshes: dict[tuple["FEMEntity", int], _CachedMesh] = {}
        for i_b in range(coupler.n_envs_):
            if not bool(pending_env_is_mutated[i_b].item()):
                continue
            epoch = int(pending_env_epoch[i_b].item())
            for entity in coupler._fem_solver.entities:
                key, region = (entity, i_b), reg.region_by_entity.get(entity)
                if region is not None and (region, i_b) in staged_snapshots:
                    topo = staged_snapshots[(region, i_b)]
                    if topo.n_tris > 0:
                        mesh = self._build_dynamic_mesh(entity, i_b, topo.tris, staged_positions[(region, i_b)])
                        next_meshes[key] = _CachedMesh(epoch, mesh)
                    continue
                topo = self._get_entity_topology(entity, i_b)
                if topo.n_tris == 0:
                    continue
                pos, cached = self._get_entity_positions(entity, i_b), self._meshes.get(key)
                if cached is not None and cached.epoch == epoch and cached.mesh.verts.shape[1] == len(pos):
                    next_meshes[key] = cached
                else:
                    next_meshes[key] = _CachedMesh(epoch, self._build_dynamic_mesh(entity, i_b, topo.tris, pos))
        self._staged_meshes = next_meshes

    def commit_staged_meshes(self) -> None:
        """Install staged `DynamicMesh` map in Phase 3 with zero allocations."""
        assert self._staged_meshes is not None
        self._meshes, self._staged_meshes = self._staged_meshes, None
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
        for (entity, i_b), cached in self._meshes.items():
            pos = self._get_entity_positions(entity, i_b)
            if cached.mesh.verts.shape[1] == len(pos):
                cached.mesh.verts[0].copy_(pos)

    def _refresh_meshes(self) -> None:
        if not self._has_cow():
            self._meshes.clear()
            return
        coupler, reg = self.owner, self.owner._region_registry
        assert reg is not None
        if not bool(reg.env_is_mutated.any().item()):
            self._meshes.clear()
            return
        live_keys: set[tuple["FEMEntity", int]] = set()
        for i_b in range(coupler.n_envs_):
            if not bool(reg.env_is_mutated[i_b].item()):
                continue
            epoch = int(reg.env_epoch[i_b].item())
            for entity in coupler._fem_solver.entities:
                key, topo = (entity, i_b), self._get_entity_topology(entity, i_b)
                if topo.n_tris == 0:
                    self._meshes.pop(key, None)
                    continue
                pos, cached = self._get_entity_positions(entity, i_b), self._meshes.get(key)
                if cached is not None and cached.epoch == epoch and cached.mesh.verts.shape[1] == len(pos):
                    cached.mesh.verts[0].copy_(pos)
                else:
                    self._meshes[key] = _CachedMesh(epoch, self._build_dynamic_mesh(entity, i_b, topo.tris, pos))
                live_keys.add(key)
        for stale_key in [k for k in self._meshes if k not in live_keys]:
            del self._meshes[stale_key]

    def update_shapes(self, envs_idx: torch.Tensor | None, view: str) -> tuple[Shape, ...]:
        if not self.owner.is_active or not self.owner._has_mutable_topology:
            return ()
        self._refresh_meshes()
        return () if not self._meshes else select_view_shapes([e.mesh for e in self._meshes.values()], view)

    def reset(self, envs_idx=None) -> None:
        super().reset(envs_idx)
        reset_envs = set(self._context._sanitize_envs_idx(envs_idx).tolist())
        for key in [k for k in self._meshes if k[1] in reset_envs]:
            del self._meshes[key]
        if self.owner.is_active and self.owner._has_mutable_topology:
            self.owner._sync_fem_render_visibility()
            self._refresh_meshes()
        self._context.invalidate((self,))
