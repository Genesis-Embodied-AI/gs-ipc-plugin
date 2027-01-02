"""Registry of the topology regions of a scene and of the live topology of every region in every environment."""

import dataclasses
from collections.abc import Hashable, Mapping, Sequence

import torch

import quadrants as qd

import genesis as gs
from genesis.utils.data import ENVS, Data, DataKind, field
from genesis.utils.misc import qd_from_torch

from .transform import EntityTopology, _to_normal_tensor


class RegionEnvsState(Data, kind=DataKind.STATE, shape=(ENVS,)):
    """Per-environment mutation flag and topology epoch mirrored on device."""

    is_mutated: qd.Tensor = field(bool, ndarray=True)
    epoch: qd.Tensor = field(int, ndarray=True)


class RegionRegistry:
    """Registry of topology regions (region 0 = fixed prefix, 1.. = mutable entities) and per-env live topologies.

    Live device tensors are replaced, never mutated in place, on every `commit_batch` or `reset_envs`.
    """

    def __init__(
        self,
        n_envs: int,
        fixed_n_verts: int,
        entities: Sequence[Hashable],
        templates: Sequence[EntityTopology],
        *,
        fixed_n_tris: int = 0,
        fixed_n_edges: int = 0,
    ) -> None:
        assert len(entities) == len(templates)
        self.n_envs = n_envs
        self.n_regions = 1 + len(entities)
        self.entities: tuple[Hashable | None, ...] = (None, *entities)
        self.region_by_entity: dict[Hashable, int] = {entity: i_r + 1 for i_r, entity in enumerate(entities)}
        self.templates: tuple[EntityTopology | None, ...] = (
            None,
            *[dataclasses.replace(template, epoch=0, is_shared=True) for template in templates],
        )

        with torch.inference_mode(False), torch.no_grad():
            self._template_counts = torch.tensor(
                [(fixed_n_verts, fixed_n_tris, fixed_n_edges)]
                + [(t.n_verts, t.n_tris, len(t.edges)) for t in templates],
                dtype=gs.tc_int,
                device=gs.device,
            )
            env_epoch = torch.zeros((n_envs,), dtype=gs.tc_int, device=gs.device)
            env_is_mutated = torch.zeros((n_envs,), dtype=gs.tc_bool, device=gs.device)
            region_is_shared = torch.ones((self.n_regions, n_envs), dtype=gs.tc_bool, device=gs.device)
            counts = self._template_counts[:, None, :].expand(self.n_regions, n_envs, 3).clone()

        self.envs_state = RegionEnvsState(sizes={ENVS: n_envs})
        self.version = 0
        self._snapshots: dict[tuple[int, int], EntityTopology] = {}
        self._publish(env_epoch, env_is_mutated, region_is_shared, counts)

        self.pending_counts: torch.Tensor | None = None
        self.pending_vert_offsets: torch.Tensor | None = None
        self.pending_env_is_mutated: torch.Tensor | None = None
        self.pending_env_epoch: torch.Tensor | None = None
        self._pending_snapshots: dict[tuple[int, int], EntityTopology] | None = None
        self._pending_region_is_shared: torch.Tensor | None = None
        self._pending_env_total_verts: torch.Tensor | None = None
        self._pending_has_changes = False

    def _publish(
        self,
        env_epoch: torch.Tensor,
        env_is_mutated: torch.Tensor,
        region_is_shared: torch.Tensor,
        counts: torch.Tensor,
    ) -> None:
        with torch.inference_mode(False), torch.no_grad():
            vert_offsets = torch.cumsum(counts[..., 0], dim=0, dtype=gs.tc_int) - counts[..., 0]
            env_total_verts = counts[..., 0].sum(dim=0, dtype=gs.tc_int)
        self._env_epoch = env_epoch
        self._env_is_mutated = env_is_mutated
        self._region_is_shared = region_is_shared
        self._counts = counts
        self._vert_offsets = vert_offsets
        self._env_total_verts = env_total_verts
        qd_from_torch(self.envs_state.is_mutated, env_is_mutated)
        qd_from_torch(self.envs_state.epoch, env_epoch)

    @property
    def template_verts(self) -> torch.Tensor:
        return self._template_counts[:, 0]

    @property
    def template_tris(self) -> torch.Tensor:
        return self._template_counts[:, 1]

    @property
    def template_edges(self) -> torch.Tensor:
        return self._template_counts[:, 2]

    @property
    def template_rest_pos(self) -> tuple[torch.Tensor | None, ...]:
        return tuple(None if t is None else t.rest_pos for t in self.templates)

    @property
    def template_tris_idx(self) -> tuple[torch.Tensor | None, ...]:
        return tuple(None if t is None else t.tris for t in self.templates)

    @property
    def env_epoch(self) -> torch.Tensor:
        return self._env_epoch

    @property
    def env_is_mutated(self) -> torch.Tensor:
        return self._env_is_mutated

    @property
    def region_is_shared(self) -> torch.Tensor:
        return self._region_is_shared

    @property
    def n_verts(self) -> torch.Tensor:
        return self._counts[..., 0]

    @property
    def n_tris(self) -> torch.Tensor:
        return self._counts[..., 1]

    @property
    def n_edges(self) -> torch.Tensor:
        return self._counts[..., 2]

    @property
    def vert_offsets(self) -> torch.Tensor:
        return self._vert_offsets

    @property
    def env_total_verts(self) -> torch.Tensor:
        return self._env_total_verts

    @property
    def is_batch_pending(self) -> bool:
        return self._pending_snapshots is not None

    def get_topology(self, region: int, env: int) -> EntityTopology:
        """Return the live topology of a mutable region in `env` (shared slots return template tensors without copy)."""
        topology = self._snapshots.get((region, env), self.templates[region])
        assert topology is not None
        return dataclasses.replace(topology, epoch=int(self._env_epoch[env].item()))

    def begin_batch(
        self,
        env_region_counts: Mapping[tuple[int, int], tuple[int, int, int]],
        snapshots: Mapping[tuple[int, int], EntityTopology],
    ) -> None:
        """Stage new topologies for `(region, env)` slots, published atomically by `commit_batch`."""
        assert not self.is_batch_pending
        if env_region_counts.keys() != snapshots.keys():
            raise ValueError("The counts and the topologies of a batch must cover the same slots.")
        for (region, env), counts in env_region_counts.items():
            if not (1 <= region < self.n_regions and 0 <= env < self.n_envs):
                raise ValueError(f"Slot (region {region}, environment {env}) is no mutable region of the scene.")
            snapshot = snapshots[(region, env)]
            if min(counts) < 0 or tuple(counts) != (snapshot.n_verts, snapshot.n_tris, len(snapshot.edges)):
                raise ValueError(f"The counts {counts} of slot ({region}, {env}) disagree with its topology.")
            if len(snapshot.tris) != snapshot.n_tris or len(snapshot.rest_pos) != snapshot.n_verts:
                raise ValueError(f"The topology of slot ({region}, {env}) disagrees with its own counts.")

        with torch.inference_mode(False), torch.no_grad():
            pending_counts = self._counts.clone()
            pending_env_is_mutated = self._env_is_mutated.clone()
            pending_env_epoch = self._env_epoch.clone()
            pending_region_is_shared = self._region_is_shared.clone()
            merged_snapshots = dict(self._snapshots)

            envs_idx = sorted({env for _, env in env_region_counts})
            if envs_idx:
                envs_t = torch.tensor(envs_idx, dtype=torch.int64, device=gs.device)
                pending_env_epoch[envs_t] += 1
                pending_env_is_mutated[envs_t] = True

            if env_region_counts:
                r_t = torch.tensor([r for r, _ in env_region_counts], dtype=torch.int64, device=gs.device)
                b_t = torch.tensor([b for _, b in env_region_counts], dtype=torch.int64, device=gs.device)
                c_t = torch.tensor([list(c) for c in env_region_counts.values()], dtype=gs.tc_int, device=gs.device)
                pending_counts[r_t, b_t] = c_t
                pending_region_is_shared[r_t, b_t] = False
                for (region, env), snapshot in snapshots.items():
                    merged_snapshots[(region, env)] = dataclasses.replace(snapshot, is_shared=False)

            pending_vert_offsets = torch.cumsum(pending_counts[..., 0], dim=0, dtype=gs.tc_int) - pending_counts[..., 0]
            pending_env_total_verts = pending_counts[..., 0].sum(dim=0, dtype=gs.tc_int)

        self.pending_counts = pending_counts
        self.pending_vert_offsets = pending_vert_offsets
        self.pending_env_is_mutated = pending_env_is_mutated
        self.pending_env_epoch = pending_env_epoch
        self._pending_region_is_shared = pending_region_is_shared
        self._pending_env_total_verts = pending_env_total_verts
        self._pending_has_changes = bool(envs_idx)
        self._pending_snapshots = merged_snapshots

    def commit_batch(self) -> None:
        """Publish the staged batch atomically with zero host/device allocations."""
        assert self.is_batch_pending
        assert (
            self.pending_env_epoch is not None
            and self.pending_env_is_mutated is not None
            and self._pending_region_is_shared is not None
            and self.pending_counts is not None
            and self.pending_vert_offsets is not None
            and self._pending_env_total_verts is not None
            and self._pending_snapshots is not None
        )
        self._snapshots = self._pending_snapshots
        if self._pending_has_changes:
            self.version += 1
        self._env_epoch = self.pending_env_epoch
        self._env_is_mutated = self.pending_env_is_mutated
        self._region_is_shared = self._pending_region_is_shared
        self._counts = self.pending_counts
        self._vert_offsets = self.pending_vert_offsets
        self._env_total_verts = self._pending_env_total_verts
        qd_from_torch(self.envs_state.is_mutated, self._env_is_mutated)
        qd_from_torch(self.envs_state.epoch, self._env_epoch)
        self.abort_batch()

    def abort_batch(self) -> None:
        """Discard the staged batch, leaving live state unchanged."""
        self.pending_counts = self.pending_vert_offsets = None
        self.pending_env_is_mutated = self.pending_env_epoch = None
        self._pending_snapshots = None
        self._pending_region_is_shared = self._pending_env_total_verts = None
        self._pending_has_changes = False

    def reset_envs(self, envs_idx: torch.Tensor | Sequence[int]) -> None:
        """Return every region of the selected environments to its template."""
        assert not self.is_batch_pending
        with torch.inference_mode(False), torch.no_grad():
            if isinstance(envs_idx, torch.Tensor):
                if envs_idx.is_floating_point() or envs_idx.is_complex() or envs_idx.dtype == torch.bool:
                    raise TypeError(f"envs_idx must be an integer tensor, got {envs_idx.dtype}.")
                envs_t = _to_normal_tensor(envs_idx).to(device=gs.device, dtype=torch.int64).reshape(-1)
            else:
                envs_t = torch.tensor(list(envs_idx), dtype=torch.int64, device=gs.device).reshape(-1)

            if int(envs_t.numel()) == 0:
                return

            envs_unique = torch.unique(envs_t)
            if bool(((envs_unique < 0) | (envs_unique >= self.n_envs)).any().item()):
                raise ValueError(
                    f"The environments to reset must lie in [0, {self.n_envs}), got {envs_unique.tolist()}."
                )

            if bool(self._env_is_mutated[envs_unique].any().item()):
                self.version += 1

            env_epoch = self._env_epoch.clone()
            env_is_mutated = self._env_is_mutated.clone()
            region_is_shared = self._region_is_shared.clone()
            counts = self._counts.clone()
            env_epoch[envs_unique] = 0
            env_is_mutated[envs_unique] = False
            region_is_shared[:, envs_unique] = True
            counts[:, envs_unique, :] = self._template_counts[:, None, :]

            reset_set = set(envs_unique.tolist())
            for key in [k for k in self._snapshots if k[1] in reset_set]:
                del self._snapshots[key]

        self._publish(env_epoch, env_is_mutated, region_is_shared, counts)
