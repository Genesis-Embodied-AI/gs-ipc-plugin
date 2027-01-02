"""Linear bounding volume hierarchies (LBVH) over 14-sided discrete oriented polytopes (14-DOP): build and box queries
that append their hits.

A 14-DOP bounds a set by its extent along 7 axes: the 3 coordinate axes and the 4 diagonals (1, 1, 1), (1, 1, -1),
(1, -1, 1) and (1, -1, -1), whose projections are kept unnormalized (a diagonal is sqrt(3) long). Its bounds are 32-bit
floats rounded outward from the coordinates of the points they cover, so a bound never excludes a point it was built
from. Two bounds overlap within a gap unless they lie apart by at least the gap along one axis, the gap scaling by
sqrt(3) along the diagonals.

A set holds one tree per batch over the same number of leaves. The caller writes the bound and the tag of each leaf,
builds the set (Karras 2012, "Maximizing Parallelism in the Construction of BVHs, Octrees, and k-d Trees"), and queries
it with one bound per query: every leaf a query meets is appended to a list of hits (batch, query, leaf), its count
growing past the capacity of the list on overflow, the hits beyond it dropped. A node carries the tag its leaves share,
-1 when they differ, and a query skips the subtrees whose leaves all carry its own tag.

A query runs on one thread, walking the tree depth first, or on the 32 lanes of a block, which pop up to 32 nodes of a
frontier shared by the block at a time. Both schedules append the same hits, in different orders, unless the frontier
of a block fills its shared memory, which the hit list counts (see DOPBVHHits).

Arrays of a batch take the batch as their last index.
"""

import math
from dataclasses import dataclass
from enum import IntEnum
from typing import NamedTuple

import torch

import quadrants as qd
from quadrants.algorithms import sort as radix_sort, sort_scratch_slots

import genesis as gs
from genesis.utils.data import Config, Data, DataKind, Size, field, iter_state_arrays
from genesis.utils.misc import get_gpu_core_count, qd_destroy_data, qd_from_torch, qd_to_torch
from genesis.utils.simt import qd_block_ballot, qd_block_shuffle
from gs_ipc.numerics.dynamic_radix_sort import (
    DynamicRadixSortScratch,
    dynamic_radix_sort_sizes,
    func_dynamic_radix_sort,
)

# The axes of a 14-DOP, the coordinate axes first. The funcs declare the same count as a local.
DOP_AXES = 7

DOP_TREES = Size("dop_trees")
DOP_LEAVES = Size("dop_leaves")
# The nodes of each tree, 2 * n_leaves - 1, its internal nodes first and then its leaves
DOP_NODES = Size("dop_nodes")
DOP_QUERIES = Size("dop_queries")
DOP_HITS = Size("dop_hits")
SORT_SLOTS = Size("dop_sort_slots")
SORT_CHUNKS = Size("dop_sort_chunks")
EXTENT_LANES = Size("dop_extent_lanes")
# The scratch of each sort and fit (see DOP_SORT_KIND and DOP_FIT_KIND)
DEVICE_RADIX_SORT = "device_radix_sort"
PER_TREE_RADIX_SORT = "per_tree_radix_sort"
BLOCK_SWEEP_FIT = "block_sweep_fit"

# Bits of a morton code: three interleaved 10-bit coordinates
MORTON_BITS = 30
# The rank sort, quadratic per tree, beats the radix sort up to a leaf count. On the CPU the trees sort serially, so the
# bound holds at every tree count. On the GPU the passes of every tree run together and the crossover sits near one leaf
# per core for one tree, shrinking with the cube root of the tree count.
RANK_SORT_MAX_LEAVES_CPU = 256
RANK_SORT_LEAVES_PER_CORE = 0.75
# Most chunks of the leaves of one tree the host radix sort counts and scatters in parallel
SORT_MAX_CHUNKS = 64
# Lanes reducing the extent of one tree, each over a strided slice of its leaves, folded by one thread per tree
TREE_EXTENT_LANES = 64


class DOP_SORT_KIND(IntEnum):
    """The sort ordering the leaf keys of a set of trees."""

    # The device-wide radix sort of quadrants over every key of the set (GPU, large trees)
    DEVICE_RADIX = 0
    # The rank of each leaf among the keys of its tree (small trees)
    RANK = 1
    # A radix sort per tree, its chunks in parallel (CPU, large trees)
    PER_TREE_RADIX = 2


class DOP_FIT_KIND(IntEnum):
    """The bottom-up fit of the node bounds of a set of trees."""

    # One thread per leaf walking to the root, the arrival counters sequentially consistent (CPU)
    LEAF_WALK = 0
    # The leaf walk with a device fence on each side of the relaxed arrival atomic (GPU)
    FENCED_LEAF_WALK = 1
    # One block per tree sweeping the nodes level by level, every barrier uniform (Metal, see quadrants#925)
    BLOCK_SWEEP = 2


class DOPBVHConfig(Config):
    """The compile-time shape of a set of 14-DOP trees and of its queries.

    A leaf key packs the tree, the morton code and the leaf index in that order, so one flat sort orders every tree.
    """

    # The bits a sort must order, a multiple of 16 up to 64
    end_bit: int
    # Scan depth of the device-wide radix sort (see quadrants.algorithms.sort), 1 to 8
    log256_max_n: int
    # DOP_SORT_KIND
    sort_kind: int
    # DOP_FIT_KIND
    fit_kind: int
    # Whether a query runs on the 32 lanes of a block rather than on one thread
    is_block_query: bool


class DOPBVHLeaves(Data, kind=DataKind.SCRATCH, shape=(DOP_LEAVES, DOP_TREES)):
    """Bounds and tags of the leaves of a set of trees, written before a build, leaf i_a of tree i_t at [i_a, i_t]."""

    lower: qd.Tensor = field((qd.f32, DOP_AXES))
    upper: qd.Tensor = field((qd.f32, DOP_AXES))
    tag: qd.Tensor = field(int)


class DOPBVHTree(Data, kind=DataKind.SCRATCH, shape=(DOP_NODES, DOP_TREES)):
    """
    What a query reads of a set of trees.

    A tree roots at node 0, its internal nodes first and then its leaves, the leaf node n_leaves - 1 + i_leaf holding
    the leaf leaves_idx[i_leaf]. A leaf node holds -1 in nodes_left_idx. The tag of a node is the tag of its leaves,
    -1 when they differ.
    """

    nodes_left_idx: qd.Tensor = field(int)
    nodes_right_idx: qd.Tensor = field(int)
    nodes_lower: qd.Tensor = field((qd.f32, DOP_AXES))
    nodes_upper: qd.Tensor = field((qd.f32, DOP_AXES))
    nodes_tag: qd.Tensor = field(int)
    leaves_idx: qd.Tensor = field(int, shape=(DOP_LEAVES, DOP_TREES))


class DOPBVHState(Data, kind=DataKind.SCRATCH):
    """A set of trees and the scratch of its build (see func_build_dop_bvh)."""

    tree: DOPBVHTree
    leaves: DOPBVHLeaves
    leaves_keys: qd.Tensor = field(qd.u64, shape=(DOP_TREES * DOP_LEAVES,))
    keys_scratch: qd.Tensor = field(qd.u64, shape=(DOP_TREES * DOP_LEAVES,))
    sort_scratch: qd.Tensor = field(qd.u32, shape=(SORT_SLOTS,), labels=DEVICE_RADIX_SORT)
    sort_hist: qd.Tensor = field(int, shape=(SORT_CHUNKS, 256), labels=PER_TREE_RADIX_SORT)
    n_keys: qd.Tensor = field(int, shape=())
    nodes_parent_idx: qd.Tensor = field(int, shape=(DOP_NODES, DOP_TREES))
    nodes_n_arrived: qd.Tensor = field(int, shape=(DOP_LEAVES - 1, DOP_TREES))
    fit_frontier_idx: qd.Tensor = field(int, shape=(2, DOP_LEAVES - 1, DOP_TREES), labels=BLOCK_SWEEP_FIT)
    # The extent of the leaf bounds of each tree along the coordinate axes, which scales its morton codes, folded from
    # the extents of strided slices of its leaves
    lanes_lower: qd.Tensor = field((qd.f32, 3), shape=(EXTENT_LANES, DOP_TREES))
    lanes_upper: qd.Tensor = field((qd.f32, 3), shape=(EXTENT_LANES, DOP_TREES))
    trees_lower: qd.Tensor = field((qd.f32, 3), shape=(DOP_TREES,))
    trees_upper: qd.Tensor = field((qd.f32, 3), shape=(DOP_TREES,))


class DOPBVHQueries(Data, kind=DataKind.SCRATCH, shape=(DOP_QUERIES, DOP_TREES)):
    """
    The queries of a set of trees: query i_q of tree i_t at [i_q, i_t], its bound, its gap and its tag (see the module
    docstring), and the queries that run.

    `active_idx` lists the queries that run as flat indices i_t * n_queries + i_q, its first `n_active` entries alone,
    so that a caller drops the queries it knows to meet nothing.
    """

    lower: qd.Tensor = field((qd.f32, DOP_AXES))
    upper: qd.Tensor = field((qd.f32, DOP_AXES))
    gap: qd.Tensor = field(float)
    tag: qd.Tensor = field(int)
    active_idx: qd.Tensor = field(int, shape=(DOP_TREES * DOP_QUERIES,))
    n_active: qd.Tensor = field(int, shape=())


class DOPBVHHits(Data, kind=DataKind.SCRATCH):
    """
    The hits (tree, query, leaf) a query of a set of trees appends, their count, and the count of truncated queries.

    The count grows past the capacity on overflow, the hits beyond it dropped, so that a caller reading it knows the
    capacity a complete query needs. A query on the lanes of a block stops short when its frontier fills the shared
    memory of its block (see func_dop_bvh_query_block): it counts in `n_truncated`, and the caller reruns the queries
    on one thread each, which is complete.
    """

    hits_idx: qd.Tensor = field((int, 3), shape=(DOP_HITS,))
    n_hits: qd.Tensor = field(int, shape=())
    n_truncated: qd.Tensor = field(int, shape=())


class DOPBVHData(NamedTuple):
    """A set of 14-DOP trees: its state and the static config of its kernels."""

    state: DOPBVHState
    config: DOPBVHConfig


def get_dop_bvh_config(n_trees: int, n_leaves: int, is_block_query: bool | None = None) -> DOPBVHConfig:
    """
    Return the static config of a set of n_trees 14-DOP trees over n_leaves leaves each.

    `is_block_query` selects the schedule of a query, on the 32 lanes of a block or on one thread. By default the
    queries run on the lanes of a block where the lanes vote (CUDA, AMDGPU). The thread schedule is the one that never
    stops short (see DOPBVHHits).
    """
    if is_block_query is None:
        is_block_query = gs.backend in (gs.cuda, gs.amdgpu)
    elif is_block_query and gs.backend not in (gs.cuda, gs.amdgpu):
        gs.raise_exception("The block schedule of a 14-DOP query runs on the backends whose lanes vote (CUDA, AMDGPU).")
    n_keys = n_trees * n_leaves
    leaf_bits = max(1, (n_leaves - 1).bit_length())
    key_bits = (n_trees - 1).bit_length() + MORTON_BITS + leaf_bits
    if key_bits > 64:
        gs.raise_exception(f"A set of {n_trees} trees over {n_leaves} leaves needs {key_bits} key bits, above 64.")
    log256_max_n = 1
    while 256**log256_max_n < n_keys:
        log256_max_n += 1
    if gs.backend == gs.cpu:
        is_rank = n_leaves <= RANK_SORT_MAX_LEAVES_CPU
    else:
        is_rank = n_trees * n_leaves**3 <= (RANK_SORT_LEAVES_PER_CORE * get_gpu_core_count()) ** 3
    if is_rank:
        sort_kind = DOP_SORT_KIND.RANK
    elif gs.backend == gs.cpu:
        sort_kind = DOP_SORT_KIND.PER_TREE_RADIX
    else:
        sort_kind = DOP_SORT_KIND.DEVICE_RADIX
    # FIXME: quadrants#925 - Metal lowers a fence to a control barrier, so the leaf walk, whose fences sit in divergent
    # flow, reads stale bounds there. One block per tree sweeps the nodes level by level instead, every barrier uniform.
    if gs.backend == gs.cpu:
        fit_kind = DOP_FIT_KIND.LEAF_WALK
    elif gs.backend == gs.metal:
        fit_kind = DOP_FIT_KIND.BLOCK_SWEEP
    else:
        fit_kind = DOP_FIT_KIND.FENCED_LEAF_WALK
    return DOPBVHConfig(
        end_bit=min(64, 16 * math.ceil(key_bits / 16)),
        log256_max_n=log256_max_n,
        sort_kind=sort_kind,
        fit_kind=fit_kind,
        is_block_query=is_block_query,
    )


def get_dop_bvh_data(n_trees: int, n_leaves: int) -> DOPBVHData:
    """Return a set of 14-DOP trees (one per batch, equal leaf counts) and the config of its kernels."""
    if n_leaves < 1:
        gs.raise_exception(f"A set of 14-DOP trees needs at least one leaf per tree, got {n_leaves}.")
    config = get_dop_bvh_config(n_trees, n_leaves)
    n_sort_scratch = 0
    if config.sort_kind == DOP_SORT_KIND.DEVICE_RADIX:
        n_sort_scratch = sort_scratch_slots(n_trees * n_leaves, config.log256_max_n)
    sort_max_chunks = min(SORT_MAX_CHUNKS, qd.cfg.cpu_max_num_threads)
    state = DOPBVHState(
        sizes={
            DOP_TREES: n_trees,
            DOP_LEAVES: n_leaves,
            DOP_NODES: 2 * n_leaves - 1,
            SORT_SLOTS: n_sort_scratch,
            SORT_CHUNKS: n_trees * max(1, sort_max_chunks // n_trees),
            EXTENT_LANES: TREE_EXTENT_LANES,
        },
        unused={
            DEVICE_RADIX_SORT: config.sort_kind != DOP_SORT_KIND.DEVICE_RADIX,
            PER_TREE_RADIX_SORT: config.sort_kind != DOP_SORT_KIND.PER_TREE_RADIX,
            BLOCK_SWEEP_FIT: config.fit_kind != DOP_FIT_KIND.BLOCK_SWEEP,
        },
    )
    return DOPBVHData(state, config)


# ------------------------------------------------------------------------------------
# ------------------------------------- bounds ---------------------------------------
# ------------------------------------------------------------------------------------


@qd.func
def _func_next_f32(value: qd.f32, is_up: qd.template()) -> qd.f32:
    """Return the 32-bit float next to a value, above it or below it."""
    bits = qd.bit_cast(value, qd.i32)
    # Away from zero the magnitude grows by one unit, toward zero it shrinks by one
    is_away = value > 0.0
    if qd.static(not is_up):
        is_away = value < 0.0
    result = value
    if (bits & qd.i32(0x7FFFFFFF)) == 0:
        result = qd.bit_cast(qd.i32(1), qd.f32)
        if qd.static(not is_up):
            result = -result
    elif is_away:
        result = qd.bit_cast(bits + 1, qd.f32)
    else:
        result = qd.bit_cast(bits - 1, qd.f32)
    return result


@qd.func
def func_round_f32(value: float, is_up: qd.template()) -> qd.f32:
    """Round a float to the 32-bit float at or above it, or at or below it."""
    result = qd.cast(value, qd.f32)
    if qd.static(is_up):
        if qd.cast(result, gs.qd_float) < value:
            result = _func_next_f32(result, is_up=True)
    elif qd.cast(result, gs.qd_float) > value:
        result = _func_next_f32(result, is_up=False)
    return result


@qd.func
def func_dop_empty():
    """Return the bounds of the empty 14-DOP, which meets nothing and leaves unchanged a 14-DOP merged with it."""
    N_AXES = qd.static(7)
    return qd.Vector([3e38] * N_AXES, dt=qd.f32), qd.Vector([-3e38] * N_AXES, dt=qd.f32)


@qd.func
def func_dop_add_point(lower: qd.types.vector(7, qd.f32), upper: qd.types.vector(7, qd.f32), point: qd.types.vector(3)):
    """Return the bounds of a 14-DOP grown to cover a point, its projections rounded outward."""
    N_AXES = qd.static(7)
    DOP_MAT = qd.Matrix(
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 1.0, 1.0],
            [1.0, 1.0, -1.0],
            [1.0, -1.0, 1.0],
            [1.0, -1.0, -1.0],
        ],
        dt=gs.qd_float,
    )
    projections = DOP_MAT @ point
    for k in qd.static(range(N_AXES)):
        low = func_round_f32(projections[k], is_up=False)
        high = func_round_f32(projections[k], is_up=True)
        # In 32-bit precision a diagonal projection rounds twice, each time by half a unit of a partial sum, which
        # exceeds a unit of the projection under cancellation: 2^-22 of the sum of the magnitudes covers both roundings
        if qd.static(k >= 3 and qd.lang.impl.get_runtime().default_fp == qd.f32):
            slack = 2.4e-7 * qd.abs(point).sum()
            low = _func_next_f32(low - slack, is_up=False)
            high = _func_next_f32(high + slack, is_up=True)
        lower[k] = qd.min(lower[k], low)
        upper[k] = qd.max(upper[k], high)
    return lower, upper


@qd.func
def func_dop_merge(
    lower_a: qd.types.vector(7, qd.f32),
    upper_a: qd.types.vector(7, qd.f32),
    lower_b: qd.types.vector(7, qd.f32),
    upper_b: qd.types.vector(7, qd.f32),
):
    """Return the bounds of the smallest 14-DOP covering two others."""
    return qd.min(lower_a, lower_b), qd.max(upper_a, upper_b)


@qd.func
def func_dop_gaps(gap: float):
    """Return a Euclidean gap along the coordinate axes and along the diagonals, rounded up."""
    SQRT3 = qd.static(math.sqrt(3.0))
    return func_round_f32(gap, is_up=True), func_round_f32(gap * SQRT3, is_up=True)


@qd.func
def func_dop_expand(lower: qd.types.vector(7, qd.f32), upper: qd.types.vector(7, qd.f32), radius: float):
    """Return the bounds of a 14-DOP grown by a Euclidean radius, sqrt(3) times as much along the diagonals."""
    gap_axis, gap_diag = func_dop_gaps(radius)
    gaps = qd.Vector([gap_axis, gap_axis, gap_axis, gap_diag, gap_diag, gap_diag, gap_diag], dt=qd.f32)
    return lower - gaps, upper + gaps


@qd.func
def func_is_dop_overlapping(
    lower_a: qd.types.vector(7, qd.f32),
    upper_a: qd.types.vector(7, qd.f32),
    lower_b: qd.types.vector(7, qd.f32),
    upper_b: qd.types.vector(7, qd.f32),
    gap_axis: qd.f32,
    gap_diag: qd.f32,
) -> bool:
    """Return whether two 14-DOP lie within a gap of each other along every axis (see func_dop_gaps)."""
    gaps = qd.Vector([gap_axis, gap_axis, gap_axis, gap_diag, gap_diag, gap_diag, gap_diag], dt=qd.f32)
    return not ((lower_b - upper_a >= gaps).any() or (lower_a - upper_b >= gaps).any())


# ------------------------------------------------------------------------------------
# -------------------------------------- build ---------------------------------------
# ------------------------------------------------------------------------------------


@qd.func
def _func_expand_bits(v: qd.u32) -> qd.u32:
    """Spread the low 10 bits of a value two bits apart."""
    v = (v * qd.u32(0x00010001)) & qd.u32(0xFF0000FF)
    v = (v | ((v & qd.u32(0x00FFFFFF)) << 8)) & qd.u32(0x0F00F00F)
    v = (v * qd.u32(0x00000011)) & qd.u32(0xC30C30C3)
    v = (v * qd.u32(0x00000005)) & qd.u32(0x49249249)
    return v


@qd.func
def _func_morton_code(lo, hi, tree_lo, tree_hi) -> qd.u32:
    """Return the 30-bit Morton code of a leaf center scaled into the coordinate extent of its tree."""
    TINY = qd.static(1e-37 if qd.lang.impl.get_runtime().default_fp == qd.f32 else 1e-300)
    t_lo = qd.cast(tree_lo, gs.qd_float)
    center = 0.5 * (qd.cast(lo, gs.qd_float) + qd.cast(hi, gs.qd_float))
    cell = qd.min(qd.max(((center - t_lo) / qd.max(qd.cast(tree_hi, gs.qd_float) - t_lo, TINY)) * 1024.0, 0.0), 1023.0)
    code = qd.u32(0)
    for k in qd.static(range(3)):
        code = code | (_func_expand_bits(qd.u32(cell[k])) << qd.u32(2 - k))
    return code


@qd.func
def _func_merge_tag(tag_a: int, tag_b: int) -> int:
    return qd.select(tag_a == tag_b, tag_a, -1)


@qd.func
def _func_karras_delta(keys: qd.Tensor, base: int, n_l: int, i: int, j: int, tie_break: qd.template()) -> int:
    delta = -1
    if j >= 0 and j < n_l:
        ki, kj = keys[base + i], keys[base + j]
        delta = qd.cast(qd.math.clz(ki ^ kj), qd.i32)
        if qd.static(tie_break):
            if ki == kj:
                delta = 64 + qd.cast(qd.math.clz(qd.u32(i ^ j)), qd.i32)
    return delta


@qd.func
def _func_karras_split(keys: qd.Tensor, base: int, n_l: int, i_n: int, tie_break: qd.template()):
    """Return the tree-local `(i_left, i_right)` children of internal node `i_n` (Karras 2012)."""
    MAX_STEPS = qd.static(96 if tie_break else 64)
    dn = _func_karras_delta(keys, base, n_l, i_n, i_n + 1, tie_break)
    d = 1 if dn > _func_karras_delta(keys, base, n_l, i_n, i_n - 1, tie_break) else -1
    d_min = _func_karras_delta(keys, base, n_l, i_n, i_n - d, tie_break)
    l_max = 2
    for _ in range(MAX_STEPS):
        if _func_karras_delta(keys, base, n_l, i_n, i_n + l_max * d, tie_break) <= d_min:
            break
        l_max *= 2
    length, step = 0, l_max // 2
    for _ in range(MAX_STEPS):
        if step == 0:
            break
        if _func_karras_delta(keys, base, n_l, i_n, i_n + (length + step) * d, tie_break) > d_min:
            length += step
        step //= 2
    j_leaf = i_n + length * d
    d_node = _func_karras_delta(keys, base, n_l, i_n, j_leaf, tie_break)
    split, step = 0, (length + 1) // 2
    for _ in range(MAX_STEPS):
        if step == 0:
            break
        if _func_karras_delta(keys, base, n_l, i_n, i_n + (split + step) * d, tie_break) > d_node:
            split += step
        step = (step + 1) // 2 if step > 1 else 0
    gamma = i_n + split * d + qd.min(d, 0)
    i_left = gamma + n_l - 1 if qd.min(i_n, j_leaf) == gamma else gamma
    i_right = gamma + n_l if qd.max(i_n, j_leaf) == gamma + 1 else gamma + 1
    return i_left, i_right


@qd.func
def _func_fit_node(i_t: int, i_n: int, state: DOPBVHState):
    """Fit the bounds and the tag of an internal node to those of its two children."""
    il, ir = state.tree.nodes_left_idx[i_n, i_t], state.tree.nodes_right_idx[i_n, i_t]
    lo, hi = func_dop_merge(
        state.tree.nodes_lower[il, i_t],
        state.tree.nodes_upper[il, i_t],
        state.tree.nodes_lower[ir, i_t],
        state.tree.nodes_upper[ir, i_t],
    )
    state.tree.nodes_lower[i_n, i_t], state.tree.nodes_upper[i_n, i_t] = lo, hi
    state.tree.nodes_tag[i_n, i_t] = _func_merge_tag(state.tree.nodes_tag[il, i_t], state.tree.nodes_tag[ir, i_t])


@qd.func
def _func_set_leaf_node(i_t: int, i_leaf: int, state: DOPBVHState):
    """Copy the bounds and the tag of a sorted leaf into its leaf node."""
    n_leaves = state.leaves.lower.shape[0]
    i_n = n_leaves - 1 + i_leaf
    i_a = state.tree.leaves_idx[i_leaf, i_t]
    state.tree.nodes_lower[i_n, i_t] = state.leaves.lower[i_a, i_t]
    state.tree.nodes_upper[i_n, i_t] = state.leaves.upper[i_a, i_t]
    state.tree.nodes_tag[i_n, i_t] = state.leaves.tag[i_a, i_t]


@qd.func
def _func_fit_ancestors(i_t: int, i_leaf: int, state: DOPBVHState, config: qd.template()):
    """Walk from a sorted leaf to the root, fitting each node whose two children are fitted.

    The leaves of a tree walk at once. The second child to arrive at a node fits it and goes on, the first one stops, so
    every node is fitted once after both children.
    """
    n_leaves = state.leaves.lower.shape[0]
    i_n = n_leaves - 1 + i_leaf
    _func_set_leaf_node(i_t, i_leaf, state)
    for _ in range(n_leaves):
        i_parent = state.nodes_parent_idx[i_n, i_t]
        if i_parent < 0:
            break
        # The bounds of this node must be visible to the sibling's thread before the arrival it may win: a device fence
        # on each side of the relaxed atomic of the GPU, the sequentially consistent atomic alone on the CPU
        if qd.static(config.fit_kind == DOP_FIT_KIND.FENCED_LEAF_WALK):
            qd.simt.grid.mem_fence()
        n_arrived = qd.atomic_add(state.nodes_n_arrived[i_parent, i_t], 1)
        if qd.static(config.fit_kind == DOP_FIT_KIND.FENCED_LEAF_WALK):
            qd.simt.grid.mem_fence()
        if n_arrived == 0:
            break
        _func_fit_node(i_t, i_parent, state)
        i_n = i_parent


@qd.func
def _func_push_fit_parent(i_t: int, i_n: int, i_next: int, sh_n_frontier, state: DOPBVHState, is_active: bool):
    """Count the arrival of a node at its parent, and push the parent into the next frontier on the second arrival.

    An inactive lane takes part with a zero increment, so that every lane of the block runs the same atomics.
    """
    # FIXME: quadrants#925 - an atomic carries a memory barrier that Metal lowers to a control barrier, so the atomics
    # stay in uniform control flow: an inactive lane adds 0 to a valid slot instead of skipping the call.
    i_parent = -1
    if is_active:
        i_parent = state.nodes_parent_idx[i_n, i_t]
    n_arrival = qd.i32(i_parent >= 0)
    n_arrived = qd.atomic_add(state.nodes_n_arrived[qd.max(i_parent, 0), i_t], n_arrival)
    n_push = qd.i32(n_arrival == 1 and n_arrived == 1)
    i_slot = qd.atomic_add(sh_n_frontier[i_next], n_push)
    if n_push == 1:
        state.fit_frontier_idx[i_next, i_slot, i_t] = i_parent


@qd.func
def _func_fit_tree_block(i_t: int, i_lane: int, state: DOPBVHState, block_dim: int):
    """Fit the node bounds of a tree by one block of threads, sweeping a frontier of ready nodes up the tree.

    A round fits nodes whose children were fitted by earlier rounds and pushes their parents, on their second child,
    into the frontier of the next round. The block synchronizes between rounds, so every bound a round reads was
    written before a barrier and the sweep depends on no memory ordering across threads.
    """
    # The block barrier of the SPIR-V backends orders shared memory alone, so a device-scope fence precedes each one to
    # publish the bounds, the arrival counters and the frontier, which live in device memory
    n_leaves = state.leaves.lower.shape[0]
    sh_n_frontier = qd.simt.block.SharedArray((2,), gs.qd_int)
    if i_lane == 0:
        sh_n_frontier[0] = 0
        sh_n_frontier[1] = 0
    qd.simt.block.sync()
    for i_chunk_ in range((n_leaves + block_dim - 1) // block_dim):
        i_leaf = i_chunk_ * block_dim + i_lane
        is_active = i_leaf < n_leaves
        if is_active:
            _func_set_leaf_node(i_t, i_leaf, state)
        _func_push_fit_parent(i_t, n_leaves - 1 + i_leaf, 0, sh_n_frontier, state, is_active=is_active)
    qd.simt.grid.mem_fence()
    qd.simt.block.sync()
    for i_round in range(n_leaves):
        i_cur = i_round % 2
        n_frontier = sh_n_frontier[i_cur]
        if n_frontier == 0:
            break
        for i_chunk_ in range((n_frontier + block_dim - 1) // block_dim):
            i_slot = i_chunk_ * block_dim + i_lane
            is_active = i_slot < n_frontier
            i_n = state.fit_frontier_idx[i_cur, qd.min(i_slot, n_frontier - 1), i_t]
            if is_active:
                _func_fit_node(i_t, i_n, state)
            _func_push_fit_parent(i_t, i_n, 1 - i_cur, sh_n_frontier, state, is_active=is_active)
        qd.simt.grid.mem_fence()
        qd.simt.block.sync()
        # The list swept this round takes the pushes of the next one, so its count is cleared behind a barrier
        if i_lane == 0:
            sh_n_frontier[i_cur] = 0
        qd.simt.block.sync()


@qd.func(requires_top_level=True)
def func_build_dop_bvh(state: DOPBVHState, config: qd.template()):
    """Build every tree of the set from the bounds and tags of its leaves, at the top level of a kernel.

    The passes run in order: tree extents, leaf morton keys, key sort, leaf indices per sorted slot, radix tree, and
    node bounds and tags.
    """
    MORTON_BITS_LOCAL = qd.static(30)
    n_leaves = state.leaves.lower.shape[0]
    n_trees = state.leaves.lower.shape[1]
    # The device-wide radix sort reads its key count on the device
    for _ in range(1):
        state.n_keys[()] = n_trees * n_leaves

    # Extent of each tree over its leaf bounds along coordinate axes: each lane folds a strided slice of the leaves,
    # then one thread per tree folds the lanes, so the reduction needs no floating-point atomic
    n_lanes = state.lanes_lower.shape[0]
    for i_lane, i_t in qd.ndrange(n_lanes, n_trees):
        lane_lower = qd.Vector([3e38] * 3, dt=qd.f32)
        lane_upper = qd.Vector([-3e38] * 3, dt=qd.f32)
        for i_chunk_ in range((n_leaves + n_lanes - 1) // n_lanes):
            i_a = i_chunk_ * n_lanes + i_lane
            if i_a < n_leaves:
                leaf_lower = state.leaves.lower[i_a, i_t]
                leaf_upper = state.leaves.upper[i_a, i_t]
                lane_lower = qd.min(lane_lower, leaf_lower[0:3])
                lane_upper = qd.max(lane_upper, leaf_upper[0:3])
        state.lanes_lower[i_lane, i_t] = lane_lower
        state.lanes_upper[i_lane, i_t] = lane_upper
    for i_t in range(n_trees):
        tree_lower = state.lanes_lower[0, i_t]
        tree_upper = state.lanes_upper[0, i_t]
        for i_lane in range(1, n_lanes):
            tree_lower = qd.min(tree_lower, state.lanes_lower[i_lane, i_t])
            tree_upper = qd.max(tree_upper, state.lanes_upper[i_lane, i_t])
        state.trees_lower[i_t] = tree_lower
        state.trees_upper[i_t] = tree_upper

    # Key of each leaf: the tree, then the morton code of the leaf center in the extent of its tree scaled to the unit
    # cube, then the leaf index
    for i_a, i_t in qd.ndrange(n_leaves, n_trees):
        code = _func_morton_code(
            state.leaves.lower[i_a, i_t][0:3],
            state.leaves.upper[i_a, i_t][0:3],
            state.trees_lower[i_t],
            state.trees_upper[i_t],
        )
        # The bits a leaf index takes, at least one
        leaf_bits = qd.max(1, 32 - qd.math.clz(qd.u32(n_leaves - 1)))
        key = (qd.u64(code) << leaf_bits) | qd.u64(i_a)
        state.leaves_keys[i_t * n_leaves + i_a] = (qd.u64(i_t) << (MORTON_BITS_LOCAL + leaf_bits)) | key

    # Sort of the keys, every key unique through its leaf bits so the order is total
    if qd.static(config.sort_kind == DOP_SORT_KIND.DEVICE_RADIX):
        radix_sort(
            state.leaves_keys,
            state.keys_scratch,
            state.leaves_keys,
            state.keys_scratch,
            state.sort_scratch,
            state.n_keys,
            key_dtype=qd.u64,
            has_values=False,
            end_bit=qd.static(config.end_bit),
            log256_max_n=qd.static(config.log256_max_n),
        )
    elif qd.static(config.sort_kind == DOP_SORT_KIND.RANK):
        # Each leaf ranks itself among the keys of its tree
        for i_t, i_a in qd.ndrange(n_trees, n_leaves):
            key = state.leaves_keys[i_t * n_leaves + i_a]
            rank = 0
            for j_a in range(n_leaves):
                if state.leaves_keys[i_t * n_leaves + j_a] < key:
                    rank += 1
            state.keys_scratch[i_t * n_leaves + rank] = key
        for i_k in range(n_trees * n_leaves):
            state.leaves_keys[i_k] = state.keys_scratch[i_k]
    else:
        # A least-significant-digit radix sort of eight bits per pass on the host backend, the leaves of each tree split
        # over chunks: the chunks count their digits and scatter their keys in parallel, one thread per tree turning the
        # counts into offsets in between. The passes ping-pong between the keys and the scratch and end in the keys. The
        # passes unroll statically: a loop of the kernel is parallel at its top level alone, so a runtime loop over the
        # passes would serialize the chunks.
        n_sort_chunks = qd.max(1, state.sort_hist.shape[0] // n_trees)
        for i_pass in qd.static(range(qd.static(config.end_bit) // 8)):
            shift = 8 * i_pass
            for i_t, i_chunk_ in qd.ndrange(n_trees, n_sort_chunks):
                i_h = i_t * n_sort_chunks + i_chunk_
                for i_d in range(256):
                    state.sort_hist[i_h, i_d] = 0
                for i_a in range(i_chunk_ * n_leaves // n_sort_chunks, (i_chunk_ + 1) * n_leaves // n_sort_chunks):
                    key = qd.u64(0)
                    if qd.static(i_pass % 2 == 0):
                        key = state.leaves_keys[i_t * n_leaves + i_a]
                    else:
                        key = state.keys_scratch[i_t * n_leaves + i_a]
                    i_digit = qd.i32((key >> shift) & qd.u64(0xFF))
                    state.sort_hist[i_h, i_digit] = state.sort_hist[i_h, i_digit] + 1
            for i_t in range(n_trees):
                total = 0
                for i_d in range(256):
                    for i_chunk_ in range(n_sort_chunks):
                        i_h = i_t * n_sort_chunks + i_chunk_
                        n_digit = state.sort_hist[i_h, i_d]
                        state.sort_hist[i_h, i_d] = total
                        total += n_digit
            for i_t, i_chunk_ in qd.ndrange(n_trees, n_sort_chunks):
                i_h = i_t * n_sort_chunks + i_chunk_
                for i_a in range(i_chunk_ * n_leaves // n_sort_chunks, (i_chunk_ + 1) * n_leaves // n_sort_chunks):
                    key = qd.u64(0)
                    if qd.static(i_pass % 2 == 0):
                        key = state.leaves_keys[i_t * n_leaves + i_a]
                    else:
                        key = state.keys_scratch[i_t * n_leaves + i_a]
                    i_digit = qd.i32((key >> shift) & qd.u64(0xFF))
                    i_slot = state.sort_hist[i_h, i_digit]
                    state.sort_hist[i_h, i_digit] = i_slot + 1
                    if qd.static(i_pass % 2 == 0):
                        state.keys_scratch[i_t * n_leaves + i_slot] = key
                    else:
                        state.leaves_keys[i_t * n_leaves + i_slot] = key

    # Leaf of each sorted slot, the links of the leaf nodes and the root, and the arrival counters of the fit
    for i_leaf, i_t in qd.ndrange(n_leaves, n_trees):
        leaf_bits = qd.max(1, 32 - qd.math.clz(qd.u32(n_leaves - 1)))
        leaf_mask = (qd.u64(1) << leaf_bits) - qd.u64(1)
        state.tree.leaves_idx[i_leaf, i_t] = qd.i32(state.leaves_keys[i_t * n_leaves + i_leaf] & leaf_mask)
        state.tree.nodes_left_idx[n_leaves - 1 + i_leaf, i_t] = -1
        state.tree.nodes_right_idx[n_leaves - 1 + i_leaf, i_t] = -1
    for i_n, i_t in qd.ndrange(state.nodes_n_arrived.shape[0], n_trees):
        state.nodes_n_arrived[i_n, i_t] = 0
    for i_t in range(n_trees):
        state.nodes_parent_idx[0, i_t] = -1

    # Radix tree: internal node i_n owns a range of sorted leaves that starts at leaf i_n and extends toward the longer
    # key prefix, split where the prefix shared by the whole range stops (Karras 2012)
    for i_n, i_t in qd.ndrange(n_leaves - 1, n_trees):
        i_left, i_right = _func_karras_split(state.leaves_keys, i_t * n_leaves, n_leaves, i_n, False)
        state.tree.nodes_left_idx[i_n, i_t] = i_left
        state.tree.nodes_right_idx[i_n, i_t] = i_right
        state.nodes_parent_idx[i_left, i_t] = i_n
        state.nodes_parent_idx[i_right, i_t] = i_n

    # Node bounds and tags, bottom-up from the leaves (see DOP_FIT_KIND for the regimes)
    if qd.static(config.fit_kind == DOP_FIT_KIND.BLOCK_SWEEP):
        FIT_BLOCK_DIM = qd.static(128)
        qd.loop_config(block_dim=FIT_BLOCK_DIM)
        for i_t, i_lane in qd.ndrange(n_trees, FIT_BLOCK_DIM):
            _func_fit_tree_block(i_t, i_lane, state, FIT_BLOCK_DIM)
    else:
        for i_leaf, i_t in qd.ndrange(n_leaves, n_trees):
            _func_fit_ancestors(i_t, i_leaf, state, config)


# ------------------------------------------------------------------------------------
# ------------------------------------- query ----------------------------------------
# ------------------------------------------------------------------------------------


@qd.func
def _func_is_node_met(
    i_t: int,
    i_n: int,
    lower: qd.types.vector(7, qd.f32),
    upper: qd.types.vector(7, qd.f32),
    gap_axis: qd.f32,
    gap_diag: qd.f32,
    tag: int,
    tree: DOPBVHTree,
) -> bool:
    """Return whether a query of bound (lower, upper), gaps and tag descends into a node (see the module docstring)."""
    node_tag = tree.nodes_tag[i_n, i_t]
    is_met = not (node_tag >= 0 and node_tag == tag)
    if is_met:
        is_met = func_is_dop_overlapping(
            lower, upper, tree.nodes_lower[i_n, i_t], tree.nodes_upper[i_n, i_t], gap_axis, gap_diag
        )
    return is_met


@qd.func
def _func_append_hit(i_t: int, i_q: int, i_a: int, hits: DOPBVHHits):
    """Append a hit to the list, counting it whatever the capacity."""
    i_h = qd.atomic_add(hits.n_hits[()], 1)
    if i_h < hits.hits_idx.shape[0]:
        hits.hits_idx[i_h] = qd.Vector([i_t, i_q, i_a], dt=gs.qd_int)


@qd.func
def func_dop_bvh_query_thread(i_t: int, i_q: int, queries: DOPBVHQueries, tree: DOPBVHTree, hits: DOPBVHHits):
    """Append the leaves of tree i_t that query i_q meets, walking the tree depth first on one thread."""
    # One pending sibling per level of each tree: a tree splits one key bit per level below the shared prefix bits,
    # so its depth is at most the morton bits plus the leaf bits, well under 64
    MAX_STACK = qd.static(64)
    n_leaves = tree.leaves_idx.shape[0]
    lower = queries.lower[i_q, i_t]
    upper = queries.upper[i_q, i_t]
    gap_axis, gap_diag = func_dop_gaps(queries.gap[i_q, i_t])
    tag = queries.tag[i_q, i_t]
    stack = qd.Vector.zero(gs.qd_int, MAX_STACK)
    n_stack = 0
    if _func_is_node_met(i_t, 0, lower, upper, gap_axis, gap_diag, tag, tree):
        stack[0] = 0
        n_stack = 1
    for _ in range(2 * n_leaves):
        if n_stack == 0:
            break
        n_stack -= 1
        i_n = stack[n_stack]
        i_left = tree.nodes_left_idx[i_n, i_t]
        if i_left < 0:
            i_a = tree.leaves_idx[i_n - (n_leaves - 1), i_t]
            _func_append_hit(i_t, i_q, i_a, hits)
        else:
            i_right = tree.nodes_right_idx[i_n, i_t]
            if _func_is_node_met(i_t, i_right, lower, upper, gap_axis, gap_diag, tag, tree):
                stack[n_stack] = i_right
                n_stack += 1
            if _func_is_node_met(i_t, i_left, lower, upper, gap_axis, gap_diag, tag, tree):
                stack[n_stack] = i_left
                n_stack += 1


@qd.func
def func_dop_bvh_query_block(
    i_t: int,
    i_q: int,
    i_warp: int,
    i_lane: int,
    sh_stack,
    queries: DOPBVHQueries,
    tree: DOPBVHTree,
    hits: DOPBVHHits,
):
    """Append the leaves of tree i_t that query i_q meets, on the 32 lanes of a block sharing a frontier of nodes.

    Every lane of the block calls it with the same query, row i_warp of the shared array `sh_stack` being the frontier
    of the block. Each round pops up to 32 nodes, one per lane, tests their two children, pushes the internal ones the
    query meets (their slots taken by a ballot of the lanes) and appends the leaves it meets, one atomic per block and
    round. A query whose frontier fills `sh_stack` stops short and counts in `hits.n_truncated`.
    """
    WARP_SIZE = qd.static(32)
    n_leaves = tree.leaves_idx.shape[0]
    max_stack = sh_stack.shape[1]
    lower = queries.lower[i_q, i_t]
    upper = queries.upper[i_q, i_t]
    gap_axis, gap_diag = func_dop_gaps(queries.gap[i_q, i_t])
    tag = queries.tag[i_q, i_t]
    lanes_below = (qd.u32(1) << qd.u32(i_lane)) - qd.u32(1)
    # The root as the frontier of the first round, or as the lone leaf of a tree of one leaf
    n_top = 0
    if n_leaves == 1:
        is_hit = i_lane == 0 and _func_is_node_met(i_t, 0, lower, upper, gap_axis, gap_diag, tag, tree)
        if is_hit:
            i_a = tree.leaves_idx[0, i_t]
            _func_append_hit(i_t, i_q, i_a, hits)
    else:
        if i_lane == 0:
            sh_stack[i_warp, 0] = 0
        n_top = 1
    qd.simt.subgroup.sync()
    for _ in range(2 * n_leaves):
        # A round pops at most as many nodes as the frontier has free slots, since each one may push two children
        n_pop = qd.min(qd.min(n_top, WARP_SIZE), max_stack - n_top)
        if n_pop == 0:
            break
        is_active = i_lane < n_pop
        i_n = 0
        if is_active:
            i_n = sh_stack[i_warp, n_top - 1 - i_lane]
        qd.simt.subgroup.sync()
        n_top -= n_pop
        i_left = 0
        i_right = 0
        if is_active:
            i_left = tree.nodes_left_idx[i_n, i_t]
            i_right = tree.nodes_right_idx[i_n, i_t]
        children = (i_left, i_right)
        for i_child_ in qd.static(range(2)):
            i_child = children[i_child_]
            is_met = is_active and _func_is_node_met(i_t, i_child, lower, upper, gap_axis, gap_diag, tag, tree)
            is_leaf = is_met and tree.nodes_left_idx[i_child, i_t] < 0
            is_push = is_met and not is_leaf
            pushes = qd_block_ballot(is_push)
            if is_push:
                sh_stack[i_warp, n_top + qd.cast(qd.math.popcnt(pushes & lanes_below), gs.qd_int)] = i_child
            n_top += qd.cast(qd.math.popcnt(pushes), gs.qd_int)
            # The leaves the lanes meet, appended at slots one atomic of the first lane reserves
            leaves = qd_block_ballot(is_leaf)
            i_base = 0
            if i_lane == 0 and leaves != 0:
                i_base = qd.atomic_add(hits.n_hits[()], qd.cast(qd.math.popcnt(leaves), gs.qd_int))
            i_base = qd_block_shuffle(i_base, 0)
            if is_leaf:
                i_h = i_base + qd.cast(qd.math.popcnt(leaves & lanes_below), gs.qd_int)
                if i_h < hits.hits_idx.shape[0]:
                    i_a = tree.leaves_idx[i_child - (n_leaves - 1), i_t]
                    hits.hits_idx[i_h] = qd.Vector([i_t, i_q, i_a], dt=gs.qd_int)
            qd.simt.subgroup.sync()
    # A full frontier leaves nodes unvisited
    if n_top > 0 and i_lane == 0:
        qd.atomic_add(hits.n_truncated[()], 1)


@qd.func(requires_top_level=True)
def func_query_dop_bvh(queries: DOPBVHQueries, tree: DOPBVHTree, hits: DOPBVHHits, config: qd.template()):
    """Append the leaves every active query meets in the tree of its batch, at the top level of a kernel (see
    DOPBVHQueries and DOPBVHHits)."""
    # A block of 8 warps, each one holding a frontier of 1024 nodes
    BLOCK_DIM = qd.static(256)
    WARP_SIZE = qd.static(32)
    WARPS_PER_BLOCK = qd.static(BLOCK_DIM // WARP_SIZE)
    MAX_STACK = qd.static(1024)
    n_queries = queries.lower.shape[0]
    for _ in range(1):
        hits.n_hits[()] = 0
        hits.n_truncated[()] = 0
    if qd.static(config.is_block_query):
        qd.loop_config(block_dim=BLOCK_DIM)
        for i_block, tid in qd.ndrange((queries.n_active[()] + WARPS_PER_BLOCK - 1) // WARPS_PER_BLOCK, BLOCK_DIM):
            sh_stack = qd.simt.block.SharedArray((WARPS_PER_BLOCK, MAX_STACK), gs.qd_int)
            i_warp = tid // WARP_SIZE
            i_lane = tid % WARP_SIZE
            i_active = i_block * WARPS_PER_BLOCK + i_warp
            if i_active < queries.n_active[()]:
                i_flat_query = queries.active_idx[i_active]
                func_dop_bvh_query_block(
                    i_flat_query // n_queries,
                    i_flat_query % n_queries,
                    i_warp,
                    i_lane,
                    sh_stack,
                    queries,
                    tree,
                    hits,
                )
    else:
        for i_active in range(queries.n_active[()]):
            i_flat_query = queries.active_idx[i_active]
            func_dop_bvh_query_thread(i_flat_query // n_queries, i_flat_query % n_queries, queries, tree, hits)


# ------------------------------------------------------------------------------------
# --------------------------- variable-leaf region 14-DOP BVH ------------------------
# ------------------------------------------------------------------------------------

REGION_TREES, REGION_LEAVES, REGION_NODES = Size("region_trees"), Size("region_leaves"), Size("region_nodes")
REGION_ROOT_PAIRS, REGION_HITS, REGION_FRONTIER = (
    Size("region_root_pairs"),
    Size("region_hits"),
    Size("region_frontier"),
)
REGION_GROW_FACTOR, MAX_TREE_BITS, REGION_STACK_SIZE = 1.5, 64 - MORTON_BITS, 64
_ALLOWED_INT_DTYPES = (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64)
_F_BUF, _F_EXPAND, _F_DESCEND, _F_MAX, _F_MIN_DESCEND, _F_ROUNDS = 0, 1, 2, 3, 4, 5


class REGION_GAP_COMBINE(IntEnum):
    """How two leaf gaps (or subtree max gaps) combine in dual-tree overlap tests."""

    SUM = 0
    MAX = 1


class RegionBVHConfig(Config):
    fit_kind: int
    gap_combine: int
    stack_size: int


class RegionBVHSpans(Data, kind=DataKind.SCRATCH, shape=(REGION_TREES,)):
    leaf_begin: qd.Tensor = field(int, ndarray=True)
    leaf_count: qd.Tensor = field(int, ndarray=True)
    node_begin: qd.Tensor = field(int, ndarray=True)
    root: qd.Tensor = field(int, ndarray=True)


class RegionBVHLeaves(Data, kind=DataKind.SCRATCH, shape=(REGION_LEAVES,)):
    lower: qd.Tensor = field((qd.f32, DOP_AXES), ndarray=True)
    upper: qd.Tensor = field((qd.f32, DOP_AXES), ndarray=True)
    gap: qd.Tensor = field(float, ndarray=True)
    tag: qd.Tensor = field(int, ndarray=True)
    tree_idx: qd.Tensor = field(int, ndarray=True)


class RegionBVHTree(Data, kind=DataKind.SCRATCH, shape=(REGION_NODES,)):
    nodes_left_idx: qd.Tensor = field(int, ndarray=True)
    nodes_right_idx: qd.Tensor = field(int, ndarray=True)
    nodes_parent_idx: qd.Tensor = field(int, ndarray=True)
    nodes_lower: qd.Tensor = field((qd.f32, DOP_AXES), ndarray=True)
    nodes_upper: qd.Tensor = field((qd.f32, DOP_AXES), ndarray=True)
    nodes_max_gap: qd.Tensor = field(float, ndarray=True)
    nodes_tag: qd.Tensor = field(int, ndarray=True)
    leaves_idx: qd.Tensor = field(int, shape=(REGION_LEAVES,), ndarray=True)


class RegionBVHScratch(Data, kind=DataKind.SCRATCH):
    nodes_n_arrived: qd.Tensor = field(int, shape=(REGION_NODES,), ndarray=True)
    trees_lower: qd.Tensor = field((qd.f32, 3), shape=(REGION_TREES,), ndarray=True)
    trees_upper: qd.Tensor = field((qd.f32, 3), shape=(REGION_TREES,), ndarray=True)
    tree_is_active: qd.Tensor = field(int, shape=(REGION_TREES,), ndarray=True)
    keys: qd.Tensor = field(qd.u64, shape=(REGION_LEAVES,), ndarray=True)
    keys_buffer: qd.Tensor = field(qd.u64, shape=(REGION_LEAVES,), ndarray=True)
    permutation: qd.Tensor = field(int, shape=(REGION_LEAVES,), ndarray=True)
    permutation_buffer: qd.Tensor = field(int, shape=(REGION_LEAVES,), ndarray=True)
    n_keys: qd.Tensor = field(int, shape=(), ndarray=True)
    sorter: DynamicRadixSortScratch
    frontier_pairs: qd.Tensor = field((int, 3), shape=(2, REGION_FRONTIER), ndarray=True)
    frontier_n_pairs: qd.Tensor = field(int, shape=(2,), ndarray=True)
    frontier_is_running: qd.Tensor = field(int, shape=(), ndarray=True)
    frontier_state: qd.Tensor = field(int, shape=(6,), ndarray=True)


class RegionBVHRootPairs(Data, kind=DataKind.SCRATCH):
    pairs: qd.Tensor = field((int, 3), shape=(REGION_ROOT_PAIRS,), ndarray=True)
    n_pairs: qd.Tensor = field(int, shape=(), ndarray=True)


class RegionBVHHits(Data, kind=DataKind.SCRATCH):
    hits_idx: qd.Tensor = field((int, 5), shape=(REGION_HITS,), ndarray=True)
    n_hits: qd.Tensor = field(int, shape=(), ndarray=True)
    n_frontier_overflow: qd.Tensor = field(int, shape=(), ndarray=True)


@dataclass(frozen=True)
class RegionBVHDynamic:
    spans: RegionBVHSpans
    leaves: RegionBVHLeaves
    tree: RegionBVHTree
    scratch: RegionBVHScratch
    root_pairs: RegionBVHRootPairs
    hits: RegionBVHHits
    n_trees: int
    n_leaves: int


def get_region_bvh_config(gap_combine=REGION_GAP_COMBINE.SUM, stack_size=REGION_STACK_SIZE) -> RegionBVHConfig:
    """Return the static config for `RegionBVH` kernels on the current backend."""
    # FIXME: quadrants#925 - Metal lowers fences to control barriers, breaking divergent leaf walks.
    if gs.backend == gs.metal or stack_size < 1:
        gs.raise_exception("RegionBVH requires a non-Metal backend and stack_size >= 1.")
    fit_kind = DOP_FIT_KIND.LEAF_WALK if gs.backend == gs.cpu else DOP_FIT_KIND.FENCED_LEAF_WALK
    return RegionBVHConfig(fit_kind=fit_kind, gap_combine=gap_combine, stack_size=stack_size)


@qd.func(requires_top_level=True)
def _func_mark_active_trees(dyn: qd.RuntimeTyped, active_trees: qd.template(), n_active_trees: int):
    for i_t in range(dyn.n_trees):
        dyn.scratch.tree_is_active[i_t] = 0
    for i_a in range(n_active_trees):
        if i_a >= 0 and i_a < active_trees.shape[0]:
            i_t = active_trees[i_a]
            if i_t >= 0 and i_t < dyn.n_trees:
                dyn.scratch.tree_is_active[i_t] = 1


@qd.func(requires_top_level=True)
def func_refit_region_bvh(
    dyn: qd.RuntimeTyped,
    config: qd.template(),
    active_trees: qd.template() = None,
    n_active_trees: int = 0,
    refit_all: qd.template() = True,
    is_marked: qd.template() = False,
):
    """Refit bounds, max gaps, and tags over existing tree topology at the top level of a kernel."""
    sp, lv, tr, sc = qd.static((dyn.spans, dyn.leaves, dyn.tree, dyn.scratch))
    if qd.static(not refit_all and not is_marked):
        _func_mark_active_trees(dyn, active_trees, n_active_trees)
    for i_leaf in range(sc.n_keys[()]):
        i_t = lv.tree_idx[i_leaf]
        if qd.static(refit_all) or sc.tree_is_active[i_t] != 0:
            i_node_ = i_leaf - sp.leaf_begin[i_t]
            if i_node_ < sp.leaf_count[i_t] - 1:
                sc.nodes_n_arrived[sp.node_begin[i_t] + i_node_] = 0
    for i_leaf in range(sc.n_keys[()]):
        i_t = lv.tree_idx[i_leaf]
        if qd.static(refit_all) or sc.tree_is_active[i_t] != 0:
            l_beg, n_l, n_beg = sp.leaf_begin[i_t], sp.leaf_count[i_t], sp.node_begin[i_t]
            i_node_ = n_l - 1 + i_leaf - l_beg
            i_node, i_prim = n_beg + i_node_, l_beg + tr.leaves_idx[i_leaf]
            tr.nodes_lower[i_node], tr.nodes_upper[i_node] = lv.lower[i_prim], lv.upper[i_prim]
            tr.nodes_max_gap[i_node], tr.nodes_tag[i_node] = lv.gap[i_prim], lv.tag[i_prim]
            for _ in range(n_l):
                i_par_ = tr.nodes_parent_idx[n_beg + i_node_]
                if i_par_ < 0:
                    break
                if qd.static(config.fit_kind == DOP_FIT_KIND.FENCED_LEAF_WALK):
                    qd.simt.grid.mem_fence()
                n_arr = qd.atomic_add(sc.nodes_n_arrived[n_beg + i_par_], 1)
                if qd.static(config.fit_kind == DOP_FIT_KIND.FENCED_LEAF_WALK):
                    qd.simt.grid.mem_fence()
                if n_arr == 0:
                    break
                i_p = n_beg + i_par_
                i_l, i_r = n_beg + tr.nodes_left_idx[i_p], n_beg + tr.nodes_right_idx[i_p]
                lo_a, hi_a = qd.static((tr.nodes_lower, tr.nodes_upper))
                lo_a[i_p], hi_a[i_p] = func_dop_merge(lo_a[i_l], hi_a[i_l], lo_a[i_r], hi_a[i_r])
                tr.nodes_max_gap[i_p] = qd.max(tr.nodes_max_gap[i_l], tr.nodes_max_gap[i_r])
                tr.nodes_tag[i_p] = _func_merge_tag(tr.nodes_tag[i_l], tr.nodes_tag[i_r])
                i_node_ = i_par_


@qd.func(requires_top_level=True)
def func_build_region_bvh(
    dyn: qd.RuntimeTyped,
    config: qd.template(),
    active_trees: qd.template() = None,
    n_active_trees: int = 0,
    build_all: qd.template() = False,
):
    """Build selected (or all when `build_all=True`) variable-leaf 14-DOP trees in a `graph=True` kernel."""
    MORTON_BITS_LOCAL = qd.static(30)
    sp, lv, tr, sc = qd.static((dyn.spans, dyn.leaves, dyn.tree, dyn.scratch))
    if qd.static(not build_all):
        _func_mark_active_trees(dyn, active_trees, n_active_trees)
    for i_t in range(dyn.n_trees):
        if qd.static(build_all) or sc.tree_is_active[i_t] != 0:
            sc.trees_lower[i_t] = qd.Vector([3e38] * 3, dt=qd.f32)
            sc.trees_upper[i_t] = qd.Vector([-3e38] * 3, dt=qd.f32)
    for i_leaf in range(sc.n_keys[()]):
        i_t = lv.tree_idx[i_leaf]
        if qd.static(build_all) or sc.tree_is_active[i_t] != 0:
            qd.atomic_min(sc.trees_lower[i_t], lv.lower[i_leaf][0:3])
            qd.atomic_max(sc.trees_upper[i_t], lv.upper[i_leaf][0:3])
    for i_leaf in range(sc.n_keys[()]):
        i_t, code = lv.tree_idx[i_leaf], qd.u32(0)
        if qd.static(build_all) or sc.tree_is_active[i_t] != 0:
            lo3, hi3 = lv.lower[i_leaf][0:3], lv.upper[i_leaf][0:3]
            code = _func_morton_code(lo3, hi3, sc.trees_lower[i_t], sc.trees_upper[i_t])
        sc.keys[i_leaf], sc.permutation[i_leaf] = (qd.u64(i_t) << MORTON_BITS_LOCAL) | qd.u64(code), i_leaf
    func_dynamic_radix_sort(sc.keys, sc.keys_buffer, sc.permutation, sc.permutation_buffer, sc.n_keys, sc.sorter, 64)
    for i_leaf in range(sc.n_keys[()]):
        i_t = lv.tree_idx[i_leaf]
        if qd.static(build_all) or sc.tree_is_active[i_t] != 0:
            l_beg, n_l, n_beg = sp.leaf_begin[i_t], sp.leaf_count[i_t], sp.node_begin[i_t]
            i_local, i_prim = i_leaf - l_beg, sc.permutation[i_leaf] - l_beg
            i_ln = n_beg + n_l - 1 + i_local
            tr.leaves_idx[i_leaf], tr.nodes_left_idx[i_ln], tr.nodes_right_idx[i_ln] = i_prim, -1, i_prim
            if i_local == 0:
                tr.nodes_parent_idx[n_beg] = -1
            if i_local < n_l - 1:
                i_l, i_r = _func_karras_split(sc.keys, l_beg, n_l, i_local, True)
                tr.nodes_left_idx[n_beg + i_local], tr.nodes_right_idx[n_beg + i_local] = i_l, i_r
                tr.nodes_parent_idx[n_beg + i_l], tr.nodes_parent_idx[n_beg + i_r] = i_local, i_local
    func_refit_region_bvh(dyn, config, active_trees, n_active_trees, build_all, is_marked=True)


@qd.func
def _func_check_region_pair(i_p: int, a_: int, b_: int, dyn: qd.RuntimeTyped, sym: qd.template(), cfg: qd.template()):
    sp, tr, hits = qd.static((dyn.spans, dyn.tree, dyn.hits))
    rp = dyn.root_pairs.pairs[i_p]
    i_b, ta, tb = rp[0], rp[1], rp[2]
    ia, ib = sp.node_begin[ta] + a_, sp.node_begin[tb] + b_
    tag_a, is_desc = tr.nodes_tag[ia], False
    if not (tag_a > 0 and tag_a == tr.nodes_tag[ib]):
        gap = gs.qd_float(0.0)
        if qd.static(cfg.gap_combine == REGION_GAP_COMBINE.SUM):
            gap = tr.nodes_max_gap[ia] + tr.nodes_max_gap[ib]
        else:
            gap = qd.max(tr.nodes_max_gap[ia], tr.nodes_max_gap[ib])
        ga, gd = func_dop_gaps(gap)
        lo_a, hi_a = qd.static((tr.nodes_lower, tr.nodes_upper))
        if func_is_dop_overlapping(lo_a[ia], hi_a[ia], lo_a[ib], hi_a[ib], ga, gd):
            if tr.nodes_left_idx[ia] < 0 and tr.nodes_left_idx[ib] < 0:
                pa, pb = tr.nodes_right_idx[ia], tr.nodes_right_idx[ib]
                if qd.static(sym) and ta == tb:
                    plo = qd.min(pa, pb)
                    pb, pa = qd.max(pa, pb), plo
                i_hit = qd.atomic_add(hits.n_hits[()], 1)
                if i_hit < hits.hits_idx.shape[0]:
                    hits.hits_idx[i_hit] = qd.Vector([i_b, ta, pa, tb, pb], dt=gs.qd_int)
            else:
                is_desc = True
    return is_desc


@qd.func
def _func_push_frontier(i_buf: int, i_p: int, a_: int, b_: int, dyn: qd.RuntimeTyped):
    i_e = qd.atomic_add(dyn.scratch.frontier_n_pairs[i_buf], 1)
    if i_e < dyn.scratch.frontier_pairs.shape[1]:
        dyn.scratch.frontier_pairs[i_buf, i_e] = qd.Vector([i_p, a_, b_], dt=gs.qd_int)
    else:
        qd.atomic_add(dyn.hits.n_frontier_overflow[()], 1)


@qd.func
def _func_traverse(ie: int, ib: int, dyn: qd.RuntimeTyped, sym: qd.template(), cfg: qd.template(), exp: qd.template()):
    STACK_SIZE = qd.static(1 if exp else cfg.stack_size)
    sp, tr, sc = qd.static((dyn.spans, dyn.tree, dyn.scratch))
    entry = sc.frontier_pairs[ib, ie]
    i_p = entry[0]
    rp = dyn.root_pairs.pairs[i_p]
    sa0, sb0 = sp.node_begin[rp[1]], sp.node_begin[rp[2]]
    is_sym = qd.static(sym) and (rp[1] == rp[2])
    stk_a, stk_b = qd.Vector.zero(gs.qd_int, STACK_SIZE), qd.Vector.zero(gs.qd_int, STACK_SIZE)
    stk_a[0], stk_b[0], n_stk = entry[1], entry[2], 1
    while n_stk > 0:
        n_stk -= 1
        a_, b_ = stk_a[n_stk], stk_b[n_stk]
        is_self = is_sym and a_ == b_
        ia, ib_n = sa0 + a_, sb0 + b_
        sa, sb = tr.nodes_left_idx[ia] >= 0, tr.nodes_left_idx[ib_n] >= 0
        if qd.static(not exp):
            if not is_self and sa and sb:
                ea = (tr.nodes_upper[ia][0:3] - tr.nodes_lower[ia][0:3]).sum()
                eb = (tr.nodes_upper[ib_n][0:3] - tr.nodes_lower[ib_n][0:3]).sum()
                if ea >= eb:
                    sb = False
                else:
                    sa = False
        ca, cb = qd.Vector([a_, a_], dt=gs.qd_int), qd.Vector([b_, b_], dt=gs.qd_int)
        if sa:
            ca = qd.Vector([tr.nodes_left_idx[ia], tr.nodes_right_idx[ia]], dt=gs.qd_int)
        if sb:
            cb = qd.Vector([tr.nodes_left_idx[ib_n], tr.nodes_right_idx[ib_n]], dt=gs.qd_int)
        n_a, n_b = qd.select(sa, 2, 1), qd.select(sb, 2, 1)
        for k, j in qd.static(qd.ndrange(2, 2)):
            kept = k < n_a and j < n_b
            if qd.static(k > j):
                kept = kept and not is_self
            if kept:
                if _func_check_region_pair(i_p, ca[k], cb[j], dyn, sym, cfg):
                    if qd.static(exp):
                        _func_push_frontier(1 - ib, i_p, ca[k], cb[j], dyn)
                    elif n_stk < STACK_SIZE:
                        stk_a[n_stk], stk_b[n_stk], n_stk = ca[k], cb[j], n_stk + 1
                    else:
                        _func_push_frontier(1 - ib, i_p, ca[k], cb[j], dyn)


@qd.func
def _func_plan_region_round(i_buf: int, dyn: qd.RuntimeTyped):
    sc, fs = qd.static((dyn.scratch, dyn.scratch.frontier_state))
    n_p = sc.frontier_n_pairs[i_buf]
    fs[_F_MAX] = qd.max(fs[_F_MAX], n_p)
    n_e = qd.min(n_p, sc.frontier_pairs.shape[1])
    if fs[_F_ROUNDS] >= qd.static(1 << 16):
        qd.atomic_add(dyn.hits.n_frontier_overflow[()], n_e)
        n_e = 0
    exp = n_e < fs[_F_MIN_DESCEND]
    fs[_F_EXPAND], fs[_F_DESCEND] = qd.select(exp, n_e, 0), qd.select(exp, 0, n_e)
    sc.frontier_is_running[()] = qd.select(n_e > 0, 1, 0)


@qd.func(requires_top_level=True)
def func_query_region_bvh(dyn: qd.RuntimeTyped, config: qd.template(), is_symmetric: qd.template()):
    """Run dual-tree broad-phase queries over `dyn.root_pairs` into `dyn.hits` in a `graph=True` kernel."""
    sc, hits = qd.static((dyn.scratch, dyn.hits))
    for _ in range(1):
        hits.n_hits[()], hits.n_frontier_overflow[()] = 0, 0
        sc.frontier_n_pairs[0], sc.frontier_n_pairs[1] = 0, 0
        sc.frontier_state[_F_BUF], sc.frontier_state[_F_MAX], sc.frontier_state[_F_ROUNDS] = 0, 0, 0
    for i_p in range(dyn.root_pairs.n_pairs[()]):
        rp = dyn.root_pairs.pairs[i_p]
        if rp[1] >= 0 and rp[1] < dyn.n_trees and rp[2] >= 0 and rp[2] < dyn.n_trees:
            ra, rb = dyn.spans.root[rp[1]], dyn.spans.root[rp[2]]
            if ra >= 0 and rb >= 0:
                if _func_check_region_pair(i_p, ra, rb, dyn, is_symmetric, config):
                    _func_push_frontier(0, i_p, ra, rb, dyn)
    for _ in range(1):
        _func_plan_region_round(0, dyn)
    while qd.graph.do_while(sc.frontier_is_running):
        for i_e in range(sc.frontier_state[_F_EXPAND]):
            _func_traverse(i_e, sc.frontier_state[_F_BUF], dyn, is_symmetric, config, True)
        for i_e in range(sc.frontier_state[_F_DESCEND]):
            _func_traverse(i_e, sc.frontier_state[_F_BUF], dyn, is_symmetric, config, False)
        for _ in range(1):
            i_buf = sc.frontier_state[_F_BUF]
            sc.frontier_n_pairs[i_buf], sc.frontier_state[_F_BUF] = 0, 1 - i_buf
            sc.frontier_state[_F_ROUNDS] = sc.frontier_state[_F_ROUNDS] + 1
            _func_plan_region_round(1 - i_buf, dyn)


@qd.kernel(graph=True)
def _k_build_region(dyn: qd.RuntimeTyped, cfg: qd.template(), act: qd.Tensor, n_act: int, all_t: qd.template()):
    func_build_region_bvh(dyn, cfg, act, n_act, all_t)


@qd.kernel(graph=True)
def _k_refit_region(dyn: qd.RuntimeTyped, cfg: qd.template(), act: qd.Tensor, n_act: int, all_t: qd.template()):
    func_refit_region_bvh(dyn, cfg, act, n_act, all_t)


def _resolve_active_trees(dyn: RegionBVHDynamic, active_trees, n_active_trees):
    if active_trees is None:
        if n_active_trees is not None:
            raise ValueError("`n_active_trees` cannot be set when `active_trees` is None.")
        return dyn.spans.root, 0, True
    if len(active_trees.shape) != 1:
        raise ValueError(f"`active_trees` must be 1D, got shape {tuple(active_trees.shape)}.")
    n_cap = active_trees.shape[0]
    n_act = n_cap if n_active_trees is None else n_active_trees
    if not isinstance(n_act, int) or isinstance(n_act, bool) or n_act < 0 or n_act > n_cap:
        raise ValueError(f"`n_active_trees` ({n_act!r}) must be an int in [0, {n_cap}].")
    return active_trees, n_act, False


def kernel_build_region_bvh(dyn: RegionBVHDynamic, config: RegionBVHConfig, active_trees=None, n_active_trees=None):
    """Build all trees (`active_trees is None`) or the listed active trees of a `RegionBVH` pool."""
    act, n_act, all_t = _resolve_active_trees(dyn, active_trees, n_active_trees)
    _k_build_region(dyn, config, act, n_act, all_t)


def kernel_refit_region_bvh(dyn: RegionBVHDynamic, config: RegionBVHConfig, active_trees=None, n_active_trees=None):
    """Refit all trees (`active_trees is None`) or the listed active trees of a `RegionBVH` pool."""
    act, n_act, all_t = _resolve_active_trees(dyn, active_trees, n_active_trees)
    _k_refit_region(dyn, config, act, n_act, all_t)


@qd.kernel(graph=True)
def kernel_query_region_bvh(dyn: qd.RuntimeTyped, config: qd.template(), is_symmetric: qd.template()):
    """Run dual-tree broad-phase queries over `dyn.root_pairs` into `dyn.hits`."""
    func_query_region_bvh(dyn, config, is_symmetric)


def _grow_cap(count: int, cap: int) -> int:
    return max(count, math.ceil(cap * REGION_GROW_FACTOR)) if count > cap else cap


def _validate_int_tensor(t: torch.Tensor, name: str, *, ndim: int = 1, last_dim: int | None = None, non_neg=False):
    if not isinstance(t, torch.Tensor) or t.device != gs.device:
        gs.raise_exception(f"`{name}` must be a torch.Tensor on {gs.device}.")
    if t.ndim != ndim or (last_dim is not None and t.shape[-1] != last_dim) or t.dtype not in _ALLOWED_INT_DTYPES:
        gs.raise_exception(f"`{name}` has invalid shape {tuple(t.shape)} or dtype {t.dtype}.")
    with torch.inference_mode(False), torch.no_grad():
        wide = t.to(dtype=torch.int64)
        lo = 0 if non_neg else -0x80000000
        if wide.numel() > 0 and bool(((wide < lo) | (wide > 0x7FFFFFFF)).any().item()):
            gs.raise_exception(f"`{name}` contains out-of-range integers.")
    return wide


def _validate_root_pairs(pairs: torch.Tensor, name: str, n_trees: int) -> torch.Tensor:
    wide = _validate_int_tensor(pairs, name, ndim=2, last_dim=3)
    with torch.inference_mode(False), torch.no_grad():
        if wide.shape[0] > 0 and bool(((wide < 0).any() | (wide[:, 1:3] >= n_trees).any()).item()):
            raise ValueError(f"`{name}` must have non-negative env and tree IDs in [0, {n_trees}).")
    return wide


class RegionBVH:
    """Host controller for variable-leaf 14-DOP BVH pools, dual-tree queries, and zero-alloc staged swaps."""

    def __init__(
        self,
        max_trees=1,
        max_leaves=1,
        max_hits=1,
        *,
        max_root_pairs=1,
        gap_combine=REGION_GAP_COMBINE.SUM,
        min_pairs_descend=None,
        max_frontier_pairs=None,
        stack_size=REGION_STACK_SIZE,
        retire=None,
    ) -> None:
        # FIXME: quadrants#1074 - keep retired Data structs alive with freed arrays until destroy().
        self._retired: list[Data] = []
        self._retire = self._retire_own if retire is None else retire
        self.config = get_region_bvh_config(gap_combine, stack_size)
        if min_pairs_descend is None:
            min_pairs_descend = 8 * qd.cfg.cpu_max_num_threads if gs.backend == gs.cpu else 2 * get_gpu_core_count()
        self._min_pairs_descend = max(int(min_pairs_descend), 1)
        self._frontier_cap = max(4 * self._min_pairs_descend if max_frontier_pairs is None else max_frontier_pairs, 1)
        self._n_trees, self._n_leaves = 0, 0
        self.spans, self.leaves, self.tree, self.scratch = self._make_pools(max(max_trees, 1), max(max_leaves, 1))
        self.hits = RegionBVHHits(sizes={REGION_HITS: max(max_hits, 1)})
        self.root_pairs = RegionBVHRootPairs(sizes={REGION_ROOT_PAIRS: max(max_root_pairs, 1)})
        self.root_pairs.n_pairs.fill(0)
        self._standby_pools, self._standby_rp, self._staged = None, None, None

    @property
    def dynamic(self) -> RegionBVHDynamic:
        return RegionBVHDynamic(
            self.spans, self.leaves, self.tree, self.scratch, self.root_pairs, self.hits, self._n_trees, self._n_leaves
        )

    @property
    def max_trees(self) -> int:
        return self.spans.leaf_count.shape[0]

    @property
    def max_leaves(self) -> int:
        return self.leaves.tree_idx.shape[0]

    def _retire_own(self, struct: Data) -> None:
        for _, arr in iter_state_arrays(struct):
            qd_destroy_data(arr)
        self._retired.append(struct)

    def _make_scratch(self, max_t: int, max_l: int, f_cap: int, n_keys: int = 0) -> RegionBVHScratch:
        sizes = {REGION_TREES: max_t, REGION_LEAVES: max_l, REGION_NODES: 2 * max_l, REGION_FRONTIER: f_cap}
        sizes[RegionBVHScratch.sorter] = dynamic_radix_sort_sizes(64, max_l)
        sc = RegionBVHScratch(sizes=sizes)
        sc.n_keys.fill(n_keys)
        sc.frontier_state.fill(0)
        with torch.inference_mode(False), torch.no_grad():
            qd_to_torch(sc.frontier_state, copy=False)[_F_MIN_DESCEND] = self._min_pairs_descend
        return sc

    def _make_pools(self, max_t: int, max_l: int):
        if (max_t - 1).bit_length() > MAX_TREE_BITS:
            gs.raise_exception(f"Pool of {max_t} trees exceeds {MAX_TREE_BITS} key bits.")
        alloc, ok = [], False
        try:
            alloc.append(sp := RegionBVHSpans(sizes={REGION_TREES: max_t}))
            alloc.append(lv := RegionBVHLeaves(sizes={REGION_LEAVES: max_l}))
            alloc.append(tr := RegionBVHTree(sizes={REGION_NODES: 2 * max_l, REGION_LEAVES: max_l}))
            alloc.append(sc := self._make_scratch(max_t, max_l, self._frontier_cap))
            sp.leaf_begin.fill(0)
            sp.leaf_count.fill(0)
            sp.node_begin.fill(0)
            sp.root.fill(-1)
            lv.tree_idx.fill(-1)
            ok = True
            return sp, lv, tr, sc
        finally:
            if not ok:
                for s in alloc:
                    self._retire(s)

    def _cache_standby(self, pools, rp) -> None:
        if pools is not None and (self._standby_pools is None or pools is not self._standby_pools[0]):
            sb_p, st, sl, sf = self._standby_pools or ((), 0, 0, 0)
            pt, pl, pf = pools[0].leaf_begin.shape[0], pools[1].tree_idx.shape[0], pools[3].frontier_pairs.shape[1]
            fits = pt >= st and pl >= sl and pf >= sf
            for s in sb_p if fits else pools:
                self._retire(s)
            if fits:
                self._standby_pools = (pools, pt, pl, pf)
        if rp is not None and rp is not self._standby_rp:
            sb_rp = self._standby_rp
            fits = sb_rp is None or rp.pairs.shape[0] >= sb_rp.pairs.shape[0]
            for s in (sb_rp,) if (fits and sb_rp) else (() if fits else (rp,)):
                self._retire(s)
            self._standby_rp = rp if fits else sb_rp

    @staticmethod
    def _upload_spans(sp, lv, sc, padded, n_l: int) -> None:
        with torch.inference_mode(False), torch.no_grad():
            for dst, src in zip((sp.leaf_begin, sp.leaf_count, sp.node_begin, sp.root, lv.tree_idx), padded):
                qd_from_torch(dst, src)
        sc.n_keys.fill(n_l)

    @staticmethod
    def _upload_rp(rp: RegionBVHRootPairs, padded: torch.Tensor, n_p: int) -> None:
        with torch.inference_mode(False), torch.no_grad():
            qd_from_torch(rp.pairs, padded)
        rp.n_pairs.fill(n_p)

    def set_tree_spans(self, leaf_counts: torch.Tensor):
        """Lay out trees with the given per-tree leaf counts on `gs.device`, growing pools if needed."""
        self.stage_layout(leaf_counts)
        return self.commit_staged()

    def set_root_pairs(self, pairs: torch.Tensor) -> None:
        """Write `(M, 3)` `(env, tree_a, tree_b)` root pairs on `gs.device`, growing capacity if needed."""
        p = _validate_root_pairs(pairs, "pairs", self._n_trees)
        if (n_p := p.shape[0]) > (cap := self.root_pairs.pairs.shape[0]):
            new_rp = RegionBVHRootPairs(sizes={REGION_ROOT_PAIRS: _grow_cap(n_p, cap)})
            self._retire(self.root_pairs)
            self.root_pairs = new_rp
        with torch.inference_mode(False), torch.no_grad():
            pad = torch.zeros((self.root_pairs.pairs.shape[0], 3), dtype=gs.tc_int, device=gs.device)
            pad[:n_p] = p
        self._upload_rp(self.root_pairs, pad, n_p)

    def stage_layout(self, leaf_counts: torch.Tensor, root_pairs: torch.Tensor | None = None):
        """Stage tree spans and optional root pairs (reusing standby pools) without mutating live buffers."""
        counts = _validate_int_tensor(leaf_counts, "leaf_counts", non_neg=True)
        n_t, n_l = counts.shape[0], (int(counts.sum().item()) if counts.numel() > 0 else 0)
        pairs = None if root_pairs is None else _validate_root_pairs(root_pairs, "root_pairs", n_t)
        self.abort_staged()
        tt, tl = _grow_cap(n_t, self.max_trees), _grow_cap(n_l, self.max_leaves)
        n_rp, rp_cap = (None if pairs is None else pairs.shape[0]), self.root_pairs.pairs.shape[0]
        t_rp = rp_cap if n_rp is None else _grow_cap(n_rp, rp_cap)
        new_pools, new_rp, ok = None, None, False
        try:
            if tt > self.max_trees or tl > self.max_leaves:
                sb_p, st, sl, sf = self._standby_pools or (None, 0, 0, 0)
                if sb_p is not None and st >= tt and sl >= tl and sf >= self._frontier_cap:
                    new_pools, tt, tl = sb_p, st, sl
                else:
                    new_pools = self._make_pools(tt := max(tt, st), tl := max(tl, sl))
            if n_rp is not None and t_rp > rp_cap:
                sb_rp = self._standby_rp
                if sb_rp and sb_rp.pairs.shape[0] >= t_rp:
                    new_rp, t_rp = sb_rp, sb_rp.pairs.shape[0]
                else:
                    new_rp = RegionBVHRootPairs(sizes={REGION_ROOT_PAIRS: t_rp})
            with torch.inference_mode(False), torch.no_grad():
                lc = torch.zeros(tt, dtype=gs.tc_int, device=gs.device)
                lc[:n_t] = counts
                nn = torch.clamp(2 * lc - 1, min=0)
                lb = (lc.cumsum(0, dtype=torch.int64) - lc).to(gs.tc_int)
                nb = (nn.cumsum(0, dtype=torch.int64) - nn).to(gs.tc_int)
                rt = torch.where(lc > 0, 0, -1).to(gs.tc_int)
                ti = torch.full((tl,), -1, dtype=gs.tc_int, device=gs.device)
                if n_l > 0:
                    ar = torch.arange(tt, dtype=gs.tc_int, device=gs.device)
                    ti[:n_l] = torch.repeat_interleave(ar, lc.to(torch.int64), output_size=n_l)
                span_out, pad_rp = (lb[:n_t], lc[:n_t], nb[:n_t], rt[:n_t]), None
                if pairs is not None and n_rp is not None:
                    pad_rp = torch.zeros((t_rp, 3), dtype=gs.tc_int, device=gs.device)
                    pad_rp[:n_rp] = pairs
            pad_sp: tuple | None = (lb, lc, nb, rt, ti)
            if new_pools is not None:
                self._upload_spans(new_pools[0], new_pools[1], new_pools[3], pad_sp, n_l)
                pad_sp = None
            if new_rp is not None and pad_rp is not None and n_rp is not None:
                self._upload_rp(new_rp, pad_rp, n_rp)
                pad_rp = None
            self._staged = (n_t, n_l, span_out, new_pools, pad_sp, n_rp, new_rp, pad_rp)
            ok = True
            return span_out
        finally:
            if not ok:
                self._cache_standby(new_pools, new_rp)

    def commit_staged(self):
        """Install staged pools and upload staged spans/root pairs with zero allocations."""
        if self._staged is None:
            gs.raise_exception("No staged RegionBVH layout to commit.")
        n_t, n_l, span_out, new_pools, pad_sp, n_rp, new_rp, pad_rp = self._staged
        self._staged = None
        if new_pools is not None:
            if self._standby_pools is not None and new_pools is self._standby_pools[0]:
                self._standby_pools = None
            for s in (self.spans, self.leaves, self.tree, self.scratch):
                self._retire(s)
            self.spans, self.leaves, self.tree, self.scratch = new_pools
        elif pad_sp is not None:
            self._upload_spans(self.spans, self.leaves, self.scratch, pad_sp, n_l)
        prev_n_trees = self._n_trees
        self._n_trees, self._n_leaves = n_t, n_l
        if new_rp is not None:
            if new_rp is self._standby_rp:
                self._standby_rp = None
            self._retire(self.root_pairs)
            self.root_pairs = new_rp
        elif pad_rp is not None and n_rp is not None:
            self._upload_rp(self.root_pairs, pad_rp, n_rp)
        elif n_t < prev_n_trees:
            self.root_pairs.n_pairs.fill(0)
        return span_out

    def abort_staged(self) -> None:
        """Discard any staged layout, retaining newly allocated pools as standby with zero allocations."""
        if self._staged is not None:
            st, self._staged = self._staged, None
            self._cache_standby(st[3], st[6])

    def read_query_counts(self) -> tuple[int, int, int]:
        """Return `(n_hits, n_frontier_overflow, n_pairs_max)` from the last query."""
        with torch.inference_mode(False), torch.no_grad():
            nh = int(qd_to_torch(self.hits.n_hits, copy=False).item())
            no = int(qd_to_torch(self.hits.n_frontier_overflow, copy=False).item())
            return nh, no, int(qd_to_torch(self.scratch.frontier_state, copy=False)[_F_MAX].item())

    def grow_after_query(self) -> bool:
        """Grow hit/frontier buffers after an overflowing query and return whether to replay."""
        n_hits, n_ovf, n_max = self.read_query_counts()
        grew = False
        if n_hits > self.hits.hits_idx.shape[0]:
            new_hits = RegionBVHHits(sizes={REGION_HITS: _grow_cap(n_hits, self.hits.hits_idx.shape[0])})
            self._retire(self.hits)
            self.hits, grew = new_hits, True
        if n_ovf > 0:
            new_cap = _grow_cap(max(n_max, self._frontier_cap + 1), self._frontier_cap)
            new_sc = self._make_scratch(self.max_trees, self.max_leaves, new_cap, self._n_leaves)
            self._retire(self.scratch)
            self._frontier_cap, self.scratch, grew = new_cap, new_sc, True
        return grew

    def destroy(self) -> None:
        """Free all live, staged, standby, and retired buffers."""
        self.abort_staged()
        sb_p = self._standby_pools[0] if self._standby_pools is not None else ()
        extra = [*sb_p, *([self._standby_rp] if self._standby_rp is not None else ())]
        for s in dict.fromkeys((self.spans, self.leaves, self.tree, self.scratch, self.root_pairs, self.hits, *extra)):
            self._retire(s)
        self._standby_pools, self._standby_rp = None, None
        self._retired.clear()
