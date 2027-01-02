"""Copy-on-write (CoW) storage of per-region and per-environment slices, and the work schedule over their items.

Region 0 is the fixed prefix of immutable geometry and regions 1..n_regions-1 are mutable cloth entities. A CowColumn
stores shared region templates first and per-env private slices in a trailing arena, indexed by slot
`i_r * n_envs + i_b`. Changes are staged in Phase 2 (`stage_next`/`write_staged`/`prepare_commit`) without touching
published buffers, then published with zero allocations in Phase 3 (`commit_staged`) or discarded (`abort_staged`).
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import NamedTuple

import torch

import quadrants as qd

import genesis as gs
from genesis.utils.data import Data, DataKind, Size, field, iter_state_arrays
from genesis.utils.misc import qd_destroy_data, qd_from_torch

from .transform import _to_normal_tensor

COW_SLOTS = Size("cow_slots")
COW_SLOTS_PLUS_ONE = Size("cow_slots_plus_one")
COW_ITEMS = Size("cow_items")
COW_WIDTH = Size("cow_width")
COW_ROWS = Size("cow_rows")
COW_COLS = Size("cow_cols")

# Growth factor of a column pool over live items when a staged slice overflows it
COW_GROW_FACTOR = 2.0


class SliceRanges(Data, kind=DataKind.SCRATCH, shape=(COW_SLOTS,)):
    """First item and item count in a column pool for every (region, environment) slot."""

    begin: qd.Tensor = field(int, ndarray=True)
    count: qd.Tensor = field(int, ndarray=True)


class CowPoolFloat(Data, kind=DataKind.SCRATCH, shape=(COW_ITEMS,)):
    """Scalar float item pool."""

    data: qd.Tensor = field(float, ndarray=True)


class CowPoolInt(Data, kind=DataKind.SCRATCH, shape=(COW_ITEMS,)):
    """Scalar integer item pool."""

    data: qd.Tensor = field(int, ndarray=True)


class CowPoolBool(Data, kind=DataKind.SCRATCH, shape=(COW_ITEMS,)):
    """Scalar boolean item pool."""

    data: qd.Tensor = field(bool, ndarray=True)


class CowPoolVecFloat(Data, kind=DataKind.SCRATCH, shape=(COW_ITEMS,)):
    """Float vector item pool."""

    data: qd.Tensor = field((float, COW_WIDTH), ndarray=True)


class CowPoolVecInt(Data, kind=DataKind.SCRATCH, shape=(COW_ITEMS,)):
    """Integer vector item pool."""

    data: qd.Tensor = field((int, COW_WIDTH), ndarray=True)


class CowPoolMatFloat(Data, kind=DataKind.SCRATCH, shape=(COW_ITEMS,)):
    """Float matrix item pool."""

    data: qd.Tensor = field((float, (COW_ROWS, COW_COLS)), ndarray=True)


@dataclass(frozen=True)
class CowColumnDynamic:
    """Published pool and slice ranges of a column, passed as a `qd.RuntimeTyped` kernel argument."""

    pool: Data
    ranges: SliceRanges


@dataclass
class _Staging:
    begin: list[int]
    count: list[int]
    is_leased: list[bool]
    kept_src_t: torch.Tensor | None = None
    kept_dst_t: torch.Tensor | None = None
    begin_t: torch.Tensor | None = None
    count_t: torch.Tensor | None = None
    is_prepared: bool = False

    def invalidate_prepared(self) -> None:
        self.is_prepared = False
        self.kept_src_t = self.kept_dst_t = self.begin_t = self.count_t = None


@qd.func
def func_cow_slot(i_r: int, i_b: int, n_envs: int) -> int:
    """Return the slot of region `i_r` in environment `i_b` in the slice ranges of a column."""
    return i_r * n_envs + i_b


@qd.func
def func_cow_slice(cow_dyn: qd.RuntimeTyped, i_r: int, i_b: int, n_envs: int):
    """Return `(begin, count)` of region `i_r` in environment `i_b` of a column."""
    i_slot = func_cow_slot(i_r, i_b, n_envs)
    return cow_dyn.ranges.begin[i_slot], cow_dyn.ranges.count[i_slot]


@qd.kernel
def _kernel_write_items(
    i_item_start: int, values: qd.types.ndarray(), items: qd.Tensor, n_rows: qd.template(), n_cols: qd.template()
):
    for i_item_ in range(values.shape[0]):
        i_item = i_item_start + i_item_
        if qd.static(n_rows == 0):
            items[i_item] = values[i_item_]
        elif qd.static(n_cols == 0):
            items[i_item] = qd.Vector([values[i_item_, i] for i in qd.static(range(n_rows))])
        else:
            items[i_item] = qd.Matrix(
                [[values[i_item_, i, j] for j in qd.static(range(n_cols))] for i in qd.static(range(n_rows))]
            )


@qd.kernel
def _kernel_read_items(
    i_item_start: int, values: qd.types.ndarray(), items: qd.Tensor, n_rows: qd.template(), n_cols: qd.template()
):
    for i_item_ in range(values.shape[0]):
        item = items[i_item_start + i_item_]
        if qd.static(n_rows == 0):
            values[i_item_] = item
        elif qd.static(n_cols == 0):
            for i in qd.static(range(n_rows)):
                values[i_item_, i] = item[i]
        else:
            for i, j in qd.static(qd.ndrange(n_rows, n_cols)):
                values[i_item_, i, j] = item[i, j]


@qd.kernel
def _kernel_move_items(
    src_items_idx: qd.types.ndarray(), dst_items_idx: qd.types.ndarray(), src_items: qd.Tensor, dst_items: qd.Tensor
):
    for i_move in range(src_items_idx.shape[0]):
        dst_items[dst_items_idx[i_move]] = src_items[src_items_idx[i_move]]


def _ranges_items_idx(begins: Sequence[int], counts: Sequence[int]) -> torch.Tensor:
    """Build a contiguous device index tensor covering consecutive `(begin, count)` ranges in order."""
    with torch.inference_mode(False), torch.no_grad():
        total = sum(counts)
        if total == 0:
            return torch.empty((0,), dtype=gs.tc_int, device=gs.device)
        b_t = torch.tensor(begins, dtype=gs.tc_int, device=gs.device)
        c_t = torch.tensor(counts, dtype=gs.tc_int, device=gs.device)
        starts = torch.cumsum(c_t, dim=0, dtype=gs.tc_int) - c_t
        return torch.repeat_interleave(b_t - starts, c_t) + torch.arange(total, dtype=gs.tc_int, device=gs.device)


class CowColumn:
    """Copy-on-write data column over the `(region, environment)` slots of a scene."""

    def __init__(
        self,
        n_regions: int,
        n_envs: int,
        dtype: type,
        element_shape: tuple[int, ...] = (),
        *,
        templates: Sequence[torch.Tensor | None] | None = None,
        arena_capacity: int = 0,
        grow_factor: float = COW_GROW_FACTOR,
    ) -> None:
        assert grow_factor > 1.0
        self._n_envs = n_envs
        self._element_shape = tuple(element_shape)
        self._element_dims = (*self._element_shape, 0, 0)[:2]
        self._grow_factor = grow_factor
        self._tc_dtype = {float: gs.tc_float, int: gs.tc_int, bool: gs.tc_bool}[dtype]
        if len(self._element_shape) == 0:
            self._pool_cls = {float: CowPoolFloat, int: CowPoolInt, bool: CowPoolBool}[dtype]
            self._pool_sizes: dict[Size, int] = {}
        elif len(self._element_shape) == 1:
            self._pool_cls = {float: CowPoolVecFloat, int: CowPoolVecInt}[dtype]
            self._pool_sizes = {COW_WIDTH: self._element_shape[0]}
        else:
            assert dtype is float
            self._pool_cls = CowPoolMatFloat
            self._pool_sizes = {COW_ROWS: self._element_shape[0], COW_COLS: self._element_shape[1]}
        # FIXME: quadrants#1074 - keep retired Data structs alive with freed arrays until destroy()
        self._retired: list[Data] = []

        self.shared_template = templates is not None
        templates = templates if templates is not None else [None] * n_regions
        assert len(templates) == n_regions
        self._shared_count: list[int] = [0 if items is None else len(items) for items in templates]
        self._shared_begin: list[int] = []
        offset = 0
        for count in self._shared_count:
            self._shared_begin.append(offset)
            offset += count
        self._shared_total = offset
        self._pool = self._alloc_pool(self._shared_total + arena_capacity)
        for i_r, items in enumerate(templates):
            if self._shared_count[i_r] > 0:
                assert items is not None
                self._write_items(self._pool, self._shared_begin[i_r], items)

        self._begin: list[int] = [b for b in self._shared_begin for _ in range(n_envs)]
        self._count: list[int] = [c for c in self._shared_count for _ in range(n_envs)]
        self._arena_end = self._shared_total
        self._ranges = SliceRanges(sizes={COW_SLOTS: n_regions * n_envs})
        with torch.inference_mode(False), torch.no_grad():
            begin_t = torch.tensor(self._begin, dtype=gs.tc_int, device=gs.device)
            count_t = torch.tensor(self._count, dtype=gs.tc_int, device=gs.device)
        qd_from_torch(self._ranges.begin, begin_t)
        qd_from_torch(self._ranges.count, count_t)

        self._staging: _Staging | None = None
        self._stage_end = 0
        self._stage_pool: Data | None = None
        self._standby_pool: Data | None = None
        self._stage_uses_standby = False

    def _alloc_pool(self, capacity: int) -> Data:
        return self._pool_cls(sizes={COW_ITEMS: max(capacity, 1), **self._pool_sizes})

    def _write_items(self, pool: Data, i_item_start: int, items: torch.Tensor) -> None:
        with torch.inference_mode(False), torch.no_grad():
            if isinstance(items, torch.Tensor):
                values = _to_normal_tensor(items).to(dtype=self._tc_dtype, device=gs.device).contiguous()
            else:
                values = torch.as_tensor(items, dtype=self._tc_dtype, device=gs.device).contiguous()
        assert values.shape[1:] == self._element_shape
        _kernel_write_items(i_item_start, values, pool.data, *self._element_dims)

    def _retire(self, struct: Data) -> None:
        for _, array in iter_state_arrays(struct):
            qd_destroy_data(array)
        self._retired.append(struct)

    def _begin_staging(self) -> _Staging:
        if self._staging is None:
            self._staging = _Staging(
                begin=list(self._begin),
                count=list(self._count),
                is_leased=[False] * len(self._begin),
            )
            self._stage_end = self._arena_end
            self._stage_uses_standby = False
        return self._staging

    def _slot(self, region: int, env: int) -> int:
        assert 0 <= region < len(self._shared_count) and 0 <= env < self._n_envs
        return region * self._n_envs + env

    @property
    def dynamic(self) -> CowColumnDynamic:
        """Published pool and slice ranges for kernel launch, replaced by a commit that switches the pool."""
        return CowColumnDynamic(pool=self._pool, ranges=self._ranges)

    def stage_next(self, region: int, env: int, count: int) -> tuple[int, int]:
        """Lease a private slice of `count` items for `(region, env)`, published by the next commit."""
        staging = self._begin_staging()
        slot = self._slot(region, env)
        stage_pool = self._stage_pool if self._stage_pool is not None else self._pool
        if self._stage_end + count > stage_pool.data.shape[0]:
            # Compact surviving private slices after templates. Already-staged slices move now; published slices move
            # at commit so they preserve any kernel writes made before commit.
            private_slots = [
                s
                for s in range(len(staging.begin))
                if s != slot and staging.count[s] > 0 and staging.begin[s] >= self._shared_total
            ]
            begin_grown: list[int] = []
            n_items = self._shared_total
            for s in private_slots:
                begin_grown.append(n_items)
                n_items += staging.count[s]
            needed = n_items + count

            # Reuse standby pool whenever it fits `needed` to bound retired Data wrappers to O(log max_capacity).
            if self._stage_pool is None and not self._stage_uses_standby:
                if self._standby_pool is not None and self._standby_pool.data.shape[0] >= needed:
                    pool_target, uses_standby = self._standby_pool, True
                elif needed <= self._pool.data.shape[0]:
                    new_standby = self._alloc_pool(self._pool.data.shape[0])
                    if self._standby_pool is not None:
                        self._retire(self._standby_pool)
                    self._standby_pool = new_standby
                    pool_target, uses_standby = self._standby_pool, True
                else:
                    capacity = max(math.ceil(needed * self._grow_factor), stage_pool.data.shape[0])
                    pool_target, uses_standby = self._alloc_pool(capacity), False
            else:
                capacity = max(math.ceil(needed * self._grow_factor), stage_pool.data.shape[0])
                pool_target, uses_standby = self._alloc_pool(capacity), False

            moved = [
                (staging.begin[s], bg, staging.count[s])
                for s, bg in zip(private_slots, begin_grown)
                if staging.is_leased[s]
            ]
            if moved:
                src_t = _ranges_items_idx([m[0] for m in moved], [m[2] for m in moved])
                dst_t = _ranges_items_idx([m[1] for m in moved], [m[2] for m in moved])
                _kernel_move_items(src_t, dst_t, stage_pool.data, pool_target.data)
            if self._stage_pool is not None and not self._stage_uses_standby:
                self._retire(self._stage_pool)
            self._stage_pool = pool_target
            self._stage_uses_standby = uses_standby
            for s, bg in zip(private_slots, begin_grown):
                staging.begin[s] = bg
            self._stage_end = n_items

        begin = self._stage_end
        staging.begin[slot] = begin
        staging.count[slot] = count
        staging.is_leased[slot] = True
        staging.invalidate_prepared()
        self._stage_end += count
        return begin, count

    def write_staged(self, region: int, env: int, data: torch.Tensor) -> None:
        """Write the items of the slice staged for `(region, env)`, of shape `(count, *element_shape)`."""
        staging = self._staging
        slot = self._slot(region, env)
        assert staging is not None and staging.is_leased[slot] and len(data) == staging.count[slot]
        if len(data) > 0:
            stage_pool = self._stage_pool if self._stage_pool is not None else self._pool
            self._write_items(stage_pool, staging.begin[slot], data)

    def stage_revert_to_shared(self, region: int, env: int) -> None:
        """Stage the return of `(region, env)` to its region template (or empty without templates)."""
        staging = self._begin_staging()
        slot = self._slot(region, env)
        staging.begin[slot] = self._shared_begin[region]
        staging.count[slot] = self._shared_count[region]
        staging.is_leased[slot] = False
        staging.invalidate_prepared()

    def prepare_commit(self) -> None:
        """Precompute all device upload/migration buffers in Phase 2 so `commit_staged` allocates zero memory."""
        staging = self._staging
        if staging is None:
            return
        with torch.inference_mode(False), torch.no_grad():
            if self._stage_pool is not None:
                kept_slots = [
                    s
                    for s in range(len(staging.begin))
                    if not staging.is_leased[s] and staging.count[s] > 0 and staging.begin[s] >= self._shared_total
                ]
                src_begins = [0] if self._shared_total > 0 else []
                dst_begins = [0] if self._shared_total > 0 else []
                counts = [self._shared_total] if self._shared_total > 0 else []
                for s in kept_slots:
                    src_begins.append(self._begin[s])
                    dst_begins.append(staging.begin[s])
                    counts.append(staging.count[s])
                src_t = _ranges_items_idx(src_begins, counts)
                dst_t = _ranges_items_idx(dst_begins, counts)
                if src_t.numel() > 0:
                    staging.kept_src_t, staging.kept_dst_t = src_t, dst_t
                else:
                    staging.kept_src_t = staging.kept_dst_t = None
            staging.begin_t = torch.tensor(staging.begin, dtype=gs.tc_int, device=gs.device)
            staging.count_t = torch.tensor(staging.count, dtype=gs.tc_int, device=gs.device)
        staging.is_prepared = True

    def commit_staged(self) -> bool:
        """Publish staged slices with zero allocations (when prepared) and return whether the pool switched."""
        staging = self._staging
        if staging is None:
            return False
        if not staging.is_prepared:
            self.prepare_commit()
        is_switched = self._stage_pool is not None
        if is_switched:
            if staging.kept_src_t is not None:
                assert staging.kept_dst_t is not None
                _kernel_move_items(staging.kept_src_t, staging.kept_dst_t, self._pool.data, self._stage_pool.data)
            if self._stage_uses_standby:
                if self._stage_pool.data.shape[0] == self._pool.data.shape[0]:
                    # Ping-pong swap between live and standby pools of equal capacity (zero allocation, zero retire)
                    self._pool, self._standby_pool = self._stage_pool, self._pool
                else:
                    # Standby pool is strictly larger than live pool (retained from an earlier aborted growth)
                    self._retire(self._pool)
                    self._pool = self._stage_pool
                    self._standby_pool = None
            else:
                self._retire(self._pool)
                if self._standby_pool is not None:
                    self._retire(self._standby_pool)
                    self._standby_pool = None
                self._pool = self._stage_pool
        self._begin, self._count, self._arena_end = staging.begin, staging.count, self._stage_end
        assert staging.begin_t is not None and staging.count_t is not None
        qd_from_torch(self._ranges.begin, staging.begin_t)
        qd_from_torch(self._ranges.count, staging.count_t)
        self._staging, self._stage_pool, self._stage_uses_standby = None, None, False
        return is_switched

    def abort_staged(self) -> None:
        """Discard staged slices, retaining any freshly grown pool as standby to avoid repeated retires."""
        if self._stage_pool is not None and not self._stage_uses_standby:
            if self._standby_pool is None or self._stage_pool.data.shape[0] >= self._standby_pool.data.shape[0]:
                if self._standby_pool is not None:
                    self._retire(self._standby_pool)
                self._standby_pool = self._stage_pool
            else:
                self._retire(self._stage_pool)
        self._staging, self._stage_pool, self._stage_uses_standby = None, None, False

    def revert_to_shared(self, region: int, env: int) -> None:
        """Return `(region, env)` to its region template immediately, outside any open transaction."""
        assert self._staging is None
        self.stage_revert_to_shared(region, env)
        self.commit_staged()

    def read_slice_torch(self, region: int, env: int) -> torch.Tensor:
        """Return a copy of the published items of `(region, env)` on `gs.device`."""
        slot = self._slot(region, env)
        with torch.inference_mode(False), torch.no_grad():
            values = torch.empty((self._count[slot], *self._element_shape), dtype=self._tc_dtype, device=gs.device)
            if len(values) > 0:
                _kernel_read_items(self._begin[slot], values, self._pool.data, *self._element_dims)
            return values

    def read_slice(self, region: int, env: int) -> torch.Tensor:
        """Alias for `read_slice_torch`."""
        return self.read_slice_torch(region, env)

    def destroy(self) -> None:
        """Free pools and slice ranges of the column and clear retired struct references."""
        seen: set[int] = set()
        for struct in (self._pool, self._standby_pool, self._stage_pool, self._ranges):
            if struct is not None and id(struct) not in seen:
                seen.add(id(struct))
                self._retire(struct)
        self._standby_pool = self._stage_pool = None
        self._stage_uses_standby = False
        self._retired.clear()


class RangeWorkScheduleState(Data, kind=DataKind.SCRATCH):
    """Active `(region, environment)` slots of a CoW domain and their prefix sums in region-major order."""

    slot_prefix: qd.Tensor = field(int, shape=(COW_SLOTS_PLUS_ONE,), ndarray=True)
    slot_region: qd.Tensor = field(int, shape=(COW_SLOTS,), ndarray=True)
    slot_env: qd.Tensor = field(int, shape=(COW_SLOTS,), ndarray=True)
    n_active_slots: qd.Tensor = field(int, shape=(), ndarray=True)
    total_items: qd.Tensor = field(int, shape=(), ndarray=True)


class _StagedSchedule(NamedTuple):
    slot_prefix: torch.Tensor
    slot_region: torch.Tensor
    slot_env: torch.Tensor
    n_active_slots: int
    total_items: int
    n_active_slots_t: torch.Tensor
    total_items_t: torch.Tensor


class RangeWorkSchedule:
    """Fixed-address device work schedule over `(region, environment)` slots, updated via transactions."""

    def __init__(self, n_regions: int, n_envs: int) -> None:
        self._n_regions, self._n_envs = n_regions, n_envs
        n_slots = n_regions * n_envs
        self.state = RangeWorkScheduleState(sizes={COW_SLOTS: n_slots, COW_SLOTS_PLUS_ONE: n_slots + 1})
        self.n_active_slots = 0
        self.total_items = 0
        self._staged: _StagedSchedule | None = None
        with torch.inference_mode(False), torch.no_grad():
            self.stage(torch.zeros((n_regions, n_envs), dtype=gs.tc_int, device=gs.device))
        self.commit()

    def stage(self, counts: torch.Tensor) -> None:
        """Stage per-slot item counts, given as a device integer tensor of shape `(n_regions, n_envs)`."""
        assert isinstance(counts, torch.Tensor) and counts.shape == (self._n_regions, self._n_envs)
        assert not counts.is_floating_point() and not counts.is_complex() and counts.dtype != torch.bool
        with torch.inference_mode(False), torch.no_grad():
            counts_i64 = _to_normal_tensor(counts).to(device=gs.device, dtype=torch.int64)
            assert not bool((counts_i64 < 0).any().item())
            total_items = int(counts_i64.sum().item())
            assert total_items <= 0x7FFFFFFF
            slots_n_items = counts_i64.to(dtype=gs.tc_int).reshape(-1)
            n_slots = self._n_regions * self._n_envs
            active_slots_idx = torch.nonzero(slots_n_items > 0, as_tuple=False).reshape(-1)
            n_active_slots = int(active_slots_idx.shape[0])

            slot_prefix = torch.full((n_slots + 1,), total_items, dtype=gs.tc_int, device=gs.device)
            slot_prefix[0] = 0
            slot_region = torch.full((n_slots,), -1, dtype=gs.tc_int, device=gs.device)
            slot_env = torch.full((n_slots,), -1, dtype=gs.tc_int, device=gs.device)
            if n_active_slots > 0:
                slot_prefix[1 : n_active_slots + 1] = torch.cumsum(
                    slots_n_items[active_slots_idx], dim=0, dtype=gs.tc_int
                )
                active_i32 = active_slots_idx.to(dtype=gs.tc_int)
                slot_region[:n_active_slots] = torch.div(active_i32, self._n_envs, rounding_mode="trunc")
                slot_env[:n_active_slots] = active_i32 % self._n_envs
            n_active_slots_t = torch.tensor(n_active_slots, dtype=gs.tc_int, device=gs.device)
            total_items_t = torch.tensor(total_items, dtype=gs.tc_int, device=gs.device)

        self._staged = _StagedSchedule(
            slot_prefix=slot_prefix,
            slot_region=slot_region,
            slot_env=slot_env,
            n_active_slots=n_active_slots,
            total_items=total_items,
            n_active_slots_t=n_active_slots_t,
            total_items_t=total_items_t,
        )

    def commit(self) -> None:
        """Publish the staged schedule into the device arrays in place with zero allocations."""
        assert self._staged is not None
        qd_from_torch(self.state.slot_prefix, self._staged.slot_prefix)
        qd_from_torch(self.state.slot_region, self._staged.slot_region)
        qd_from_torch(self.state.slot_env, self._staged.slot_env)
        qd_from_torch(self.state.n_active_slots, self._staged.n_active_slots_t)
        qd_from_torch(self.state.total_items, self._staged.total_items_t)
        self.n_active_slots, self.total_items = self._staged.n_active_slots, self._staged.total_items
        self._staged = None

    def abort(self) -> None:
        """Discard the staged schedule, leaving the published one unchanged."""
        self._staged = None


@qd.func
def func_resolve_work_item(i_item: int, schedule: RangeWorkScheduleState):
    """Resolve global work item `i_item` to `(i_r, i_b, i_item_local)`, or `(-1, -1, -1)` if out of range."""
    # Fixed 31-step bisection keeps kernels differentiable and covers all 31-bit slot counts.
    N_STEPS = qd.static(31)
    i_r, i_b, i_item_local = -1, -1, -1
    total_items = schedule.total_items[()]
    if i_item >= 0 and i_item < total_items:
        i_slot_lo = 0
        i_slot_hi = schedule.n_active_slots[()]
        for _ in range(N_STEPS):
            if i_slot_hi - i_slot_lo > 1:
                i_slot_mid = (i_slot_lo + i_slot_hi) // 2
                if schedule.slot_prefix[i_slot_mid] <= i_item:
                    i_slot_lo = i_slot_mid
                else:
                    i_slot_hi = i_slot_mid
        i_r = schedule.slot_region[i_slot_lo]
        i_b = schedule.slot_env[i_slot_lo]
        i_item_local = i_item - schedule.slot_prefix[i_slot_lo]
    return i_r, i_b, i_item_local
