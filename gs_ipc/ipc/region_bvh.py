"""
Packed pools of 14-sided discrete oriented polytope (14-DOP) trees over varying leaf counts: build, refit, and dual-tree
queries between pairs of trees.

Every tree of a pool (one per region and environment, or one shared by several environments) owns a span of the flat
leaf pool and a span of the flat node pool (see RegionBVHSpans), so that trees of 0, 1 or many leaves sit side by side
and the pools grow without recompiling the kernels reading them. A tree of n >= 1 leaves roots at its node 0, its n - 1
internal nodes first and then its n sorted leaves, a singleton being its own root. An empty tree has root -1. Node indices
are local to the span of their tree, and a leaf node holds the tree-local index of its primitive.

The bounds, tags and gaps of the leaves are the 14-DOP of the primitives (see gs_ipc/ipc/dop_bvh.py for the axes and the
outward rounding), the positive tags excluding the pairs that share them and the gaps widening their overlap test. A
build sorts the leaves of the selected trees along a morton curve and links them into a binary radix tree (Karras 2012,
"Maximizing Parallelism in the Construction of BVHs, Octrees, and k-d Trees"). A refit recomputes the node bounds, gaps
and tags over the same topology after the leaves move.

A query takes root pairs (environment, tree a, tree b) and appends every pair of leaves whose bounds come within the
combined gap of the two leaves (see REGION_GAP_COMBINE) and that share no positive tag. A pair of nodes whose bounds lie
apart, or whose leaves all share one positive tag, is pruned. A root pair of a tree with itself yields each unordered
pair of leaves once, diagonal included, under the symmetric query, and each ordered pair otherwise. The traversal
expands the overlapping node pairs level by level on a frontier shared by every thread while it is small, then hands one
node pair to each thread, which descends it depth first on a bounded stack and spills what its stack cannot hold back to
the frontier. The hit list and the frontier count their demand past their capacity, so that the caller grows them and
replays the query (see RegionBVH.grow_after_query).
"""

import math
from collections.abc import Callable
from dataclasses import dataclass
from enum import IntEnum
from typing import NamedTuple

import torch

import quadrants as qd

import genesis as gs
from genesis.utils.data import Config, Data, DataKind, Size, field, iter_state_arrays
from genesis.utils.misc import get_gpu_core_count, qd_destroy_data, qd_from_torch, qd_to_torch
from gs_ipc.numerics.dynamic_radix_sort import (
    DynamicRadixSortScratch,
    dynamic_radix_sort_sizes,
    func_dynamic_radix_sort,
)

from .dop_bvh import (
    DOP_AXES,
    DOP_FIT_KIND,
    MORTON_BITS,
    _func_expand_bits,
    func_dop_gaps,
    func_is_dop_overlapping,
)

REGION_TREES = Size("region_trees")
REGION_LEAVES = Size("region_leaves")
# The nodes of every tree, 2 * n_leaves - 1 each, at most twice the leaves of the pool
REGION_NODES = Size("region_nodes")
REGION_ROOT_PAIRS = Size("region_root_pairs")
REGION_HITS = Size("region_hits")
REGION_FRONTIER = Size("region_frontier")

# The factor a pool or a list grows by past the count that overflowed it
REGION_GROW_FACTOR = 1.5
# A leaf key packs the tree above its morton code, so the tree index takes the bits left by the code
MAX_TREE_BITS = 64 - MORTON_BITS
# Node pairs a thread descends on its own stack before spilling to the frontier
REGION_STACK_SIZE = 64


class REGION_GAP_COMBINE(IntEnum):
    """How the gaps of two leaves, and the largest gaps of two subtrees, combine into the gap of their overlap test.

    Both are symmetric and nondecreasing in each gap, so that the test of two nodes passes whenever the test of two of
    their leaves does and the pruning drops no pair.
    """

    # The sum of the two gaps, for leaves carrying each half of a band or one side carrying it whole
    SUM = 0
    # The larger of the two gaps, for leaves carrying each the whole band of their pairs
    MAX = 1


class RegionBVHConfig(Config):
    """The compile-time switches of the build, refit and query of a pool of trees."""

    # DOP_FIT_KIND, LEAF_WALK or FENCED_LEAF_WALK
    fit_kind: int
    # REGION_GAP_COMBINE
    gap_combine: int
    # Node pairs a thread descends on its own stack before spilling to the frontier
    stack_size: int


class RegionBVHSpans(Data, kind=DataKind.SCRATCH, shape=(REGION_TREES,)):
    """
    The spans of the trees of a pool in the leaf and node pools, written by the host (see RegionBVH.set_tree_spans).

    Tree i_t owns the leaves [leaf_begin, leaf_begin + leaf_count) and the nodes [node_begin, node_begin +
    max(2 * leaf_count - 1, 0)). Its root is -1 when empty, its local node 0 otherwise.
    """

    leaf_begin: qd.Tensor = field(int, ndarray=True)
    leaf_count: qd.Tensor = field(int, ndarray=True)
    node_begin: qd.Tensor = field(int, ndarray=True)
    root: qd.Tensor = field(int, ndarray=True)


class RegionBVHLeaves(Data, kind=DataKind.SCRATCH, shape=(REGION_LEAVES,)):
    """
    The bounds, gaps and tags of the leaves of a pool, primitive i_prim of tree i_t at slot leaf_begin[i_t] + i_prim,
    written by the caller before a build or a refit, and the tree owning each slot, written by the host.

    A positive tag excludes the pairs of leaves carrying it both, 0 and -1 excluding none.
    """

    lower: qd.Tensor = field((qd.f32, DOP_AXES), ndarray=True)
    upper: qd.Tensor = field((qd.f32, DOP_AXES), ndarray=True)
    gap: qd.Tensor = field(float, ndarray=True)
    tag: qd.Tensor = field(int, ndarray=True)
    tree_idx: qd.Tensor = field(int, ndarray=True)


class RegionBVHNodes(Data, kind=DataKind.SCRATCH, shape=(REGION_NODES,)):
    """
    The nodes of the trees of a pool, local node i_node_ of tree i_t at node_begin[i_t] + i_node_ (see the module
    docstring).

    Child and parent indices are local to the tree. A leaf node holds -1 in `left_idx` and the tree-local index of its
    primitive in `right_idx`, and the root holds -1 in `parent_idx`. A node carries the largest gap of its leaves and the
    tag they share, -1 when they differ.
    """

    left_idx: qd.Tensor = field(int, ndarray=True)
    right_idx: qd.Tensor = field(int, ndarray=True)
    parent_idx: qd.Tensor = field(int, ndarray=True)
    lower: qd.Tensor = field((qd.f32, DOP_AXES), ndarray=True)
    upper: qd.Tensor = field((qd.f32, DOP_AXES), ndarray=True)
    max_gap: qd.Tensor = field(float, ndarray=True)
    tag: qd.Tensor = field(int, ndarray=True)
    n_arrived: qd.Tensor = field(int, ndarray=True)


class RegionBVHBuildScratch(Data, kind=DataKind.SCRATCH):
    """The scratch of a build: the extents of the trees, the keys of the leaves and their sort (see func_build_region_bvh).

    `n_keys` holds the count of leaves in use in the pool, written by the host.
    """

    trees_lower: qd.Tensor = field((qd.f32, 3), shape=(REGION_TREES,), ndarray=True)
    trees_upper: qd.Tensor = field((qd.f32, 3), shape=(REGION_TREES,), ndarray=True)
    keys: qd.Tensor = field(qd.u64, shape=(REGION_LEAVES,), ndarray=True)
    keys_buffer: qd.Tensor = field(qd.u64, shape=(REGION_LEAVES,), ndarray=True)
    permutation: qd.Tensor = field(int, shape=(REGION_LEAVES,), ndarray=True)
    permutation_buffer: qd.Tensor = field(int, shape=(REGION_LEAVES,), ndarray=True)
    n_keys: qd.Tensor = field(int, shape=(), ndarray=True)
    sorter: DynamicRadixSortScratch


class RegionBVHDualPairs(Data, kind=DataKind.SCRATCH, shape=(REGION_ROOT_PAIRS,)):
    """
    The root pairs of a query: environment, tree a and tree b of each, whether it pairs a tree with itself, and their
    count.

    `pair_same_tree` selects the symmetric traversal of a tree with itself (see func_query_dual_tree), and takes effect
    when both trees of the pair are one.
    """

    pair_env: qd.Tensor = field(int, ndarray=True)
    pair_tree_a: qd.Tensor = field(int, ndarray=True)
    pair_tree_b: qd.Tensor = field(int, ndarray=True)
    pair_same_tree: qd.Tensor = field(bool, ndarray=True)
    n_root_pairs: qd.Tensor = field(int, shape=(), ndarray=True)


class RegionBVHHits(Data, kind=DataKind.SCRATCH):
    """
    The leaf pairs a query appends, (environment, tree a, primitive a, tree b, primitive b) with tree-local primitives,
    their count, and the count of node pairs it dropped.

    The count of hits grows past the capacity on overflow, the hits beyond it dropped. `n_truncated` counts the node
    pairs the frontier could not hold (see RegionBVHFrontier), whose leaf pairs are missing. Either one calls for growing
    the lists and replaying the query.
    """

    hits_idx: qd.Tensor = field((int, 5), shape=(REGION_HITS,), ndarray=True)
    n_hits: qd.Tensor = field(int, shape=(), ndarray=True)
    n_truncated: qd.Tensor = field(int, shape=(), ndarray=True)


class RegionBVHFrontier(Data, kind=DataKind.SCRATCH):
    """
    The two frontiers of node pairs (root pair, local node a, local node b) a query alternates between, and the state of
    its rounds.

    A round reads the frontier `buffer_idx` and appends to the other one. It expands every node pair by one level while
    the frontier holds fewer than `min_pairs_descend` pairs, and descends each one on a thread otherwise. `n_pairs_max`
    is the largest count a frontier reached, its capacity included, which the caller grows the frontiers to.
    """

    pairs_idx: qd.Tensor = field((int, 3), shape=(2, REGION_FRONTIER), ndarray=True)
    n_pairs: qd.Tensor = field(int, shape=(2,), ndarray=True)
    buffer_idx: qd.Tensor = field(int, shape=(), ndarray=True)
    n_pairs_expanded: qd.Tensor = field(int, shape=(), ndarray=True)
    n_pairs_descended: qd.Tensor = field(int, shape=(), ndarray=True)
    is_running: qd.Tensor = field(int, shape=(), ndarray=True)
    n_pairs_max: qd.Tensor = field(int, shape=(), ndarray=True)
    min_pairs_descend: qd.Tensor = field(int, shape=(), ndarray=True)
    n_rounds: qd.Tensor = field(int, shape=(), ndarray=True)


@dataclass(frozen=True)
class RegionBVHDynamic:
    """The grown pools and lists of a pool of trees, passed to a kernel as one `qd.RuntimeTyped` argument."""

    spans: RegionBVHSpans
    leaves: RegionBVHLeaves
    nodes: RegionBVHNodes
    build: RegionBVHBuildScratch
    frontier: RegionBVHFrontier
    root_pairs: RegionBVHDualPairs
    hits: RegionBVHHits


class RegionBVHSpanArrays(NamedTuple):
    """The spans of the trees of a pool on `gs.device` (see RegionBVHSpans), one entry per tree."""

    leaf_begin: torch.Tensor
    leaf_count: torch.Tensor
    node_begin: torch.Tensor
    root: torch.Tensor


class PreparedTreeSpans(NamedTuple):
    """Precomputed, padded device span tensors ready for zero-allocation upload by `RegionBVH.apply_prepared_spans`."""

    n_trees: int
    n_leaves: int
    leaf_begin: torch.Tensor
    leaf_count: torch.Tensor
    node_begin: torch.Tensor
    root: torch.Tensor
    leaves_tree_idx: torch.Tensor
    leaf_counts_raw: torch.Tensor


class PreparedRootPairs(NamedTuple):
    """Precomputed, padded device dual-tree root-pair tensors ready for zero-allocation upload."""

    n_root_pairs: int
    pair_env: torch.Tensor
    pair_tree_a: torch.Tensor
    pair_tree_b: torch.Tensor
    pair_same_tree: torch.Tensor


class StagedBVHLayout(NamedTuple):
    """Self-contained staged BVH pools and padded upload arrays; never touches live BVH until commit."""

    target_max_trees: int
    target_max_leaves: int
    new_pools: tuple[RegionBVHSpans, RegionBVHLeaves, RegionBVHNodes, RegionBVHBuildScratch] | None
    pools_from_standby: bool
    new_root_pairs: RegionBVHDualPairs | None
    rp_from_standby: bool
    spans: PreparedTreeSpans
    root_pairs: PreparedRootPairs


def get_region_bvh_config(
    gap_combine: REGION_GAP_COMBINE = REGION_GAP_COMBINE.SUM, stack_size: int = REGION_STACK_SIZE
) -> RegionBVHConfig:
    """
    Return the static config of the kernels of a pool of trees on the current backend.

    Parameters
    ----------
    gap_combine : REGION_GAP_COMBINE, optional
        How the gaps of two leaves combine in their overlap test. Defaults to REGION_GAP_COMBINE.SUM.
    stack_size : int, optional
        Node pairs a thread of a query descends on its own stack before spilling to the frontier. Defaults to
        REGION_STACK_SIZE.
    """
    # FIXME: quadrants#925 - Metal lowers a fence to a control barrier, so the leaf walk reads stale bounds there
    if gs.backend == gs.metal:
        gs.raise_exception("The region 14-DOP trees fit their nodes by a leaf walk, which Metal does not order.")
    if stack_size < 1:
        gs.raise_exception(f"A query descends node pairs on a stack of at least one entry, got {stack_size}.")
    fit_kind = DOP_FIT_KIND.LEAF_WALK if gs.backend == gs.cpu else DOP_FIT_KIND.FENCED_LEAF_WALK
    return RegionBVHConfig(fit_kind=fit_kind, gap_combine=gap_combine, stack_size=stack_size)


# ------------------------------------------------------------------------------------
# -------------------------------------- build ---------------------------------------
# ------------------------------------------------------------------------------------


@qd.func
def _func_delta(i_leaf_start: int, n_leaves: int, i_leaf_: int, j_leaf_: int, keys: qd.Tensor) -> int:
    """Return the common prefix length of the keys of two sorted leaves of a tree, their local indices extending equal
    keys, -1 when the second one lies outside the tree."""
    delta = -1
    if j_leaf_ >= 0 and j_leaf_ < n_leaves:
        key_i = keys[i_leaf_start + i_leaf_]
        key_j = keys[i_leaf_start + j_leaf_]
        if key_i == key_j:
            delta = 64 + qd.cast(qd.math.clz(qd.u32(i_leaf_ ^ j_leaf_)), qd.i32)
        else:
            delta = qd.cast(qd.math.clz(key_i ^ key_j), qd.i32)
    return delta


@qd.func
def _func_fit_node(i_node_start: int, i_node_: int, nodes: RegionBVHNodes):
    """Fit the bounds, the largest gap and the tag of an internal node to those of its two children."""
    i_node = i_node_start + i_node_
    i_node_left = i_node_start + nodes.left_idx[i_node]
    i_node_right = i_node_start + nodes.right_idx[i_node]
    nodes.lower[i_node] = qd.min(nodes.lower[i_node_left], nodes.lower[i_node_right])
    nodes.upper[i_node] = qd.max(nodes.upper[i_node_left], nodes.upper[i_node_right])
    nodes.max_gap[i_node] = qd.max(nodes.max_gap[i_node_left], nodes.max_gap[i_node_right])
    tag_left = nodes.tag[i_node_left]
    tag_right = nodes.tag[i_node_right]
    nodes.tag[i_node] = qd.select(tag_left == tag_right, tag_left, -1)


@qd.func
def _func_fit_ancestors(
    i_leaf: int, spans: RegionBVHSpans, leaves: RegionBVHLeaves, nodes: RegionBVHNodes, config: qd.template()
):
    """Copy a sorted leaf into its leaf node, then walk to the root, fitting each node whose two children are fitted.

    The leaves of a tree walk at once. The second child to arrive at a node fits it and goes on, the first one stops, so
    every node is fitted once after both children.
    """
    i_t = leaves.tree_idx[i_leaf]
    i_leaf_start = spans.leaf_begin[i_t]
    n_leaves = spans.leaf_count[i_t]
    i_node_start = spans.node_begin[i_t]
    i_node_ = n_leaves - 1 + i_leaf - i_leaf_start
    i_node = i_node_start + i_node_
    i_leaf_prim = i_leaf_start + nodes.right_idx[i_node]
    nodes.lower[i_node] = leaves.lower[i_leaf_prim]
    nodes.upper[i_node] = leaves.upper[i_leaf_prim]
    nodes.max_gap[i_node] = leaves.gap[i_leaf_prim]
    nodes.tag[i_node] = leaves.tag[i_leaf_prim]
    for _ in range(n_leaves):
        i_node_parent_ = nodes.parent_idx[i_node_start + i_node_]
        if i_node_parent_ < 0:
            break
        # The bounds of this node must be visible to the sibling's thread before the arrival it may win: a device fence
        # on each side of the relaxed atomic of the GPU, the sequentially consistent atomic alone on the CPU
        if qd.static(config.fit_kind == DOP_FIT_KIND.FENCED_LEAF_WALK):
            qd.simt.grid.mem_fence()
        n_arrived = qd.atomic_add(nodes.n_arrived[i_node_start + i_node_parent_], 1)
        if qd.static(config.fit_kind == DOP_FIT_KIND.FENCED_LEAF_WALK):
            qd.simt.grid.mem_fence()
        if n_arrived == 0:
            break
        _func_fit_node(i_node_start, i_node_parent_, nodes)
        i_node_ = i_node_parent_


@qd.func(requires_top_level=True)
def _func_fit_trees(
    spans: RegionBVHSpans,
    leaves: RegionBVHLeaves,
    nodes: RegionBVHNodes,
    n_keys: qd.Tensor,
    active_trees_mask: qd.Tensor,
    config: qd.template(),
):
    """Fit the node bounds, largest gaps and tags of the selected trees bottom-up from their leaves."""
    for i_leaf in range(n_keys[()]):
        i_t = leaves.tree_idx[i_leaf]
        if active_trees_mask[i_t]:
            i_node_ = i_leaf - spans.leaf_begin[i_t]
            if i_node_ < spans.leaf_count[i_t] - 1:
                nodes.n_arrived[spans.node_begin[i_t] + i_node_] = 0
    for i_leaf in range(n_keys[()]):
        i_t = leaves.tree_idx[i_leaf]
        if active_trees_mask[i_t]:
            _func_fit_ancestors(i_leaf, spans, leaves, nodes, config)


@qd.func(requires_top_level=True)
def _func_build_trees(
    spans: RegionBVHSpans,
    leaves: RegionBVHLeaves,
    nodes: RegionBVHNodes,
    build: RegionBVHBuildScratch,
    active_trees_mask: qd.Tensor,
    config: qd.template(),
):
    MORTON_BITS_LOCAL = qd.static(30)
    TINY = qd.static(1e-37 if qd.lang.impl.get_runtime().default_fp == qd.f32 else 1e-300)
    n_trees = spans.leaf_count.shape[0]

    # Extent of each selected tree over the bounds of its leaves along the coordinate axes, which scales its morton codes
    for i_t in range(n_trees):
        if active_trees_mask[i_t]:
            build.trees_lower[i_t] = qd.Vector([3e38] * 3, dt=qd.f32)
            build.trees_upper[i_t] = qd.Vector([-3e38] * 3, dt=qd.f32)
    for i_leaf in range(build.n_keys[()]):
        i_t = leaves.tree_idx[i_leaf]
        if active_trees_mask[i_t]:
            qd.atomic_min(build.trees_lower[i_t], leaves.lower[i_leaf][0:3])
            qd.atomic_max(build.trees_upper[i_t], leaves.upper[i_leaf][0:3])

    # Key of each leaf: its tree, then the morton code of its center in the extent of its tree scaled to the unit cube.
    # The stable sort keeps the leaves of a tree within its span, ordered by their codes then by their slots, and the
    # leaves of the other trees in place.
    for i_leaf in range(build.n_keys[()]):
        i_t = leaves.tree_idx[i_leaf]
        code = qd.u32(0)
        if active_trees_mask[i_t]:
            tree_lower = qd.cast(build.trees_lower[i_t], gs.qd_float)
            extent = qd.cast(build.trees_upper[i_t], gs.qd_float) - tree_lower
            leaf_lower = qd.cast(leaves.lower[i_leaf][0:3], gs.qd_float)
            leaf_upper = qd.cast(leaves.upper[i_leaf][0:3], gs.qd_float)
            center = 0.5 * (leaf_lower + leaf_upper)
            scaled = (center - tree_lower) / qd.max(extent, TINY)
            cell = qd.min(qd.max(scaled * 1024.0, 0.0), 1023.0)
            for k in qd.static(range(3)):
                code = code | (_func_expand_bits(qd.u32(cell[k])) << qd.u32(2 - k))
        build.keys[i_leaf] = (qd.u64(i_t) << MORTON_BITS_LOCAL) | qd.u64(code)
        build.permutation[i_leaf] = i_leaf
    func_dynamic_radix_sort(
        build.keys,
        build.keys_buffer,
        build.permutation,
        build.permutation_buffer,
        build.n_keys,
        build.sorter,
        key_bits=64,
    )

    # Primitive of each leaf node, and the root without parent
    for i_leaf in range(build.n_keys[()]):
        i_t = leaves.tree_idx[i_leaf]
        if active_trees_mask[i_t]:
            i_leaf_start = spans.leaf_begin[i_t]
            i_node_start = spans.node_begin[i_t]
            i_leaf_prim = build.permutation[i_leaf]
            i_node = i_node_start + spans.leaf_count[i_t] - 1 + i_leaf - i_leaf_start
            nodes.left_idx[i_node] = -1
            nodes.right_idx[i_node] = i_leaf_prim - i_leaf_start
            if i_leaf == i_leaf_start:
                nodes.parent_idx[i_node_start] = -1

    # Radix tree: internal node i_node_ owns a range of sorted leaves that starts at leaf i_node_ and extends toward the
    # longer key prefix, split where the prefix shared by the whole range stops (Karras 2012)
    for i_leaf in range(build.n_keys[()]):
        i_t = leaves.tree_idx[i_leaf]
        if active_trees_mask[i_t]:
            i_leaf_start = spans.leaf_begin[i_t]
            n_leaves = spans.leaf_count[i_t]
            i_node_ = i_leaf - i_leaf_start
            if i_node_ < n_leaves - 1:
                i_node_start = spans.node_begin[i_t]
                delta_next = _func_delta(i_leaf_start, n_leaves, i_node_, i_node_ + 1, build.keys)
                delta_prev = _func_delta(i_leaf_start, n_leaves, i_node_, i_node_ - 1, build.keys)
                direction = 1 if delta_next > delta_prev else -1
                delta_min = _func_delta(i_leaf_start, n_leaves, i_node_, i_node_ - direction, build.keys)
                # The range of the node, by a doubling then a binary search over the leaves sharing more than
                # delta_min, each bounded by the 96 bits of a key extended by a local index
                length_max = 2
                for _ in range(96):
                    if _func_delta(i_leaf_start, n_leaves, i_node_, i_node_ + length_max * direction, build.keys) <= (
                        delta_min
                    ):
                        break
                    length_max *= 2
                length = 0
                step = length_max // 2
                for _ in range(96):
                    if step == 0:
                        break
                    j_leaf_ = i_node_ + (length + step) * direction
                    if _func_delta(i_leaf_start, n_leaves, i_node_, j_leaf_, build.keys) > delta_min:
                        length += step
                    step //= 2
                j_leaf_end_ = i_node_ + length * direction
                delta_node = _func_delta(i_leaf_start, n_leaves, i_node_, j_leaf_end_, build.keys)
                split = 0
                step = (length + 1) // 2
                for _ in range(96):
                    if step == 0:
                        break
                    j_leaf_ = i_node_ + (split + step) * direction
                    if _func_delta(i_leaf_start, n_leaves, i_node_, j_leaf_, build.keys) > delta_node:
                        split += step
                    step = (step + 1) // 2 if step > 1 else 0
                gamma = i_node_ + split * direction + qd.min(direction, 0)
                i_node_left_ = gamma + n_leaves - 1 if qd.min(i_node_, j_leaf_end_) == gamma else gamma
                i_node_right_ = gamma + n_leaves if qd.max(i_node_, j_leaf_end_) == gamma + 1 else gamma + 1
                nodes.left_idx[i_node_start + i_node_] = i_node_left_
                nodes.right_idx[i_node_start + i_node_] = i_node_right_
                nodes.parent_idx[i_node_start + i_node_left_] = i_node_
                nodes.parent_idx[i_node_start + i_node_right_] = i_node_

    _func_fit_trees(spans, leaves, nodes, build.n_keys, active_trees_mask, config)


@qd.func(requires_top_level=True)
def func_build_region_bvh(bvh_dyn: qd.RuntimeTyped, active_trees_mask: qd.Tensor, config: qd.template()):
    """Build the trees selected by `active_trees_mask` from the bounds, gaps and tags of their leaves, at the top level
    of a kernel declared with `graph=True`.

    `bvh_dyn` is a RegionBVHDynamic, and `active_trees_mask` holds one flag per tree of the span pool. The other trees
    keep their topology and their bounds.
    """
    _func_build_trees(bvh_dyn.spans, bvh_dyn.leaves, bvh_dyn.nodes, bvh_dyn.build, active_trees_mask, config)


@qd.func(requires_top_level=True)
def func_refit_region_bvh(bvh_dyn: qd.RuntimeTyped, active_trees_mask: qd.Tensor, config: qd.template()):
    """Refit the bounds, largest gaps and tags of the trees selected by `active_trees_mask` to the current state of their
    leaves over their built topology, at the top level of a kernel.

    The leaf slots of a tree keep their primitives since its build (see RegionBVHLeaves).
    """
    _func_fit_trees(bvh_dyn.spans, bvh_dyn.leaves, bvh_dyn.nodes, bvh_dyn.build.n_keys, active_trees_mask, config)


# ------------------------------------------------------------------------------------
# ------------------------------------- query ----------------------------------------
# ------------------------------------------------------------------------------------


@qd.func
def _func_check_node_pair(
    i_b: int,
    i_t_a: int,
    i_t_b: int,
    i_node_start_a: int,
    i_node_start_b: int,
    i_node_a_: int,
    i_node_b_: int,
    is_symmetric: bool,
    nodes: RegionBVHNodes,
    hits: RegionBVHHits,
    config: qd.template(),
) -> bool:
    """Return whether a node pair is to be descended: its subtrees share no positive tag, its bounds come within the
    combined gap, and one node is internal. A pair of leaves meeting these tests is appended as a hit instead, its
    primitives in increasing order when `is_symmetric`."""
    i_node_a = i_node_start_a + i_node_a_
    i_node_b = i_node_start_b + i_node_b_
    tag_a = nodes.tag[i_node_a]
    is_descended = False
    if not (tag_a > 0 and tag_a == nodes.tag[i_node_b]):
        gap = gs.qd_float(0.0)
        if qd.static(config.gap_combine == REGION_GAP_COMBINE.SUM):
            gap = nodes.max_gap[i_node_a] + nodes.max_gap[i_node_b]
        else:
            gap = qd.max(nodes.max_gap[i_node_a], nodes.max_gap[i_node_b])
        gap_axis, gap_diag = func_dop_gaps(gap)
        is_met = func_is_dop_overlapping(
            nodes.lower[i_node_a],
            nodes.upper[i_node_a],
            nodes.lower[i_node_b],
            nodes.upper[i_node_b],
            gap_axis,
            gap_diag,
        )
        if is_met:
            if nodes.left_idx[i_node_a] < 0 and nodes.left_idx[i_node_b] < 0:
                i_prim_a = nodes.right_idx[i_node_a]
                i_prim_b = nodes.right_idx[i_node_b]
                if is_symmetric:
                    i_prim_lo = qd.min(i_prim_a, i_prim_b)
                    i_prim_b = qd.max(i_prim_a, i_prim_b)
                    i_prim_a = i_prim_lo
                i_hit = qd.atomic_add(hits.n_hits[()], 1)
                if i_hit < hits.hits_idx.shape[0]:
                    hits.hits_idx[i_hit] = qd.Vector([i_b, i_t_a, i_prim_a, i_t_b, i_prim_b], dt=gs.qd_int)
            else:
                is_descended = True
    return is_descended


@qd.func
def _func_split_node_pair(
    i_node_start_a: int,
    i_node_start_b: int,
    i_node_a_: int,
    i_node_b_: int,
    is_self: bool,
    is_split_both: qd.template(),
    nodes: RegionBVHNodes,
):
    """Return the nodes each side of a node pair contributes to its child pairs, the two children of a split side or the
    node itself, and their counts.

    A node paired with itself splits on both sides. Otherwise an internal node splits, both with `is_split_both`, and
    only the larger of two internal nodes by the extents of their bounds along the coordinate axes without it.
    """
    i_node_a = i_node_start_a + i_node_a_
    i_node_b = i_node_start_b + i_node_b_
    is_split_a = nodes.left_idx[i_node_a] >= 0
    is_split_b = nodes.left_idx[i_node_b] >= 0
    if qd.static(not is_split_both):
        if not is_self and is_split_a and is_split_b:
            extent_a = (nodes.upper[i_node_a][0:3] - nodes.lower[i_node_a][0:3]).sum()
            extent_b = (nodes.upper[i_node_b][0:3] - nodes.lower[i_node_b][0:3]).sum()
            if extent_a >= extent_b:
                is_split_b = False
            else:
                is_split_a = False
    children_a = qd.Vector([i_node_a_, i_node_a_], dt=gs.qd_int)
    children_b = qd.Vector([i_node_b_, i_node_b_], dt=gs.qd_int)
    if is_split_a:
        children_a = qd.Vector([nodes.left_idx[i_node_a], nodes.right_idx[i_node_a]], dt=gs.qd_int)
    if is_split_b:
        children_b = qd.Vector([nodes.left_idx[i_node_b], nodes.right_idx[i_node_b]], dt=gs.qd_int)
    return children_a, qd.select(is_split_a, 2, 1), children_b, qd.select(is_split_b, 2, 1)


@qd.func
def _func_is_symmetric_pair(i_pair: int, root_pairs: RegionBVHDualPairs, symmetric_same_tree: qd.template()) -> bool:
    """Return whether a root pair is traversed symmetrically: a tree with itself under the symmetric query."""
    is_symmetric = False
    if qd.static(symmetric_same_tree):
        if root_pairs.pair_same_tree[i_pair]:
            is_symmetric = root_pairs.pair_tree_a[i_pair] == root_pairs.pair_tree_b[i_pair]
    return is_symmetric


@qd.func
def _func_push_frontier(
    i_buffer: int,
    i_pair: int,
    i_node_a_: int,
    i_node_b_: int,
    frontier: RegionBVHFrontier,
    hits: RegionBVHHits,
):
    """Append a node pair to a frontier, counting it whatever the capacity, and as truncated past it."""
    i_entry = qd.atomic_add(frontier.n_pairs[i_buffer], 1)
    if i_entry < frontier.pairs_idx.shape[1]:
        frontier.pairs_idx[i_buffer, i_entry] = qd.Vector([i_pair, i_node_a_, i_node_b_], dt=gs.qd_int)
    else:
        qd.atomic_add(hits.n_truncated[()], 1)


@qd.func
def _func_expand_node_pair(
    i_entry: int,
    i_buffer: int,
    spans: RegionBVHSpans,
    nodes: RegionBVHNodes,
    frontier: RegionBVHFrontier,
    root_pairs: RegionBVHDualPairs,
    hits: RegionBVHHits,
    symmetric_same_tree: qd.template(),
    config: qd.template(),
):
    """Split a node pair of a frontier on both sides, appending its child pairs of leaves as hits and the others to the
    next frontier."""
    entry = frontier.pairs_idx[i_buffer, i_entry]
    i_pair = entry[0]
    i_node_a_ = entry[1]
    i_node_b_ = entry[2]
    i_b = root_pairs.pair_env[i_pair]
    i_t_a = root_pairs.pair_tree_a[i_pair]
    i_t_b = root_pairs.pair_tree_b[i_pair]
    i_node_start_a = spans.node_begin[i_t_a]
    i_node_start_b = spans.node_begin[i_t_b]
    is_symmetric = _func_is_symmetric_pair(i_pair, root_pairs, symmetric_same_tree)
    is_self = is_symmetric and i_node_a_ == i_node_b_
    children_a, n_children_a, children_b, n_children_b = _func_split_node_pair(
        i_node_start_a, i_node_start_b, i_node_a_, i_node_b_, is_self, True, nodes
    )
    for k, j in qd.static(qd.ndrange(2, 2)):
        is_kept = k < n_children_a and j < n_children_b
        # A node paired with itself pairs its children in order alone, so that each unordered pair comes once
        if qd.static(k > j):
            is_kept = is_kept and not is_self
        if is_kept:
            i_child_a_ = children_a[k]
            i_child_b_ = children_b[j]
            is_descended = _func_check_node_pair(
                i_b,
                i_t_a,
                i_t_b,
                i_node_start_a,
                i_node_start_b,
                i_child_a_,
                i_child_b_,
                is_symmetric,
                nodes,
                hits,
                config,
            )
            if is_descended:
                _func_push_frontier(1 - i_buffer, i_pair, i_child_a_, i_child_b_, frontier, hits)


@qd.func
def _func_descend_node_pair(
    i_entry: int,
    i_buffer: int,
    spans: RegionBVHSpans,
    nodes: RegionBVHNodes,
    frontier: RegionBVHFrontier,
    root_pairs: RegionBVHDualPairs,
    hits: RegionBVHHits,
    symmetric_same_tree: qd.template(),
    config: qd.template(),
):
    """Descend a node pair of a frontier depth first on one thread, appending its pairs of leaves as hits and spilling
    the node pairs its stack cannot hold to the next frontier."""
    STACK_SIZE = qd.static(config.stack_size)
    entry = frontier.pairs_idx[i_buffer, i_entry]
    i_pair = entry[0]
    i_b = root_pairs.pair_env[i_pair]
    i_t_a = root_pairs.pair_tree_a[i_pair]
    i_t_b = root_pairs.pair_tree_b[i_pair]
    i_node_start_a = spans.node_begin[i_t_a]
    i_node_start_b = spans.node_begin[i_t_b]
    is_symmetric = _func_is_symmetric_pair(i_pair, root_pairs, symmetric_same_tree)
    stack_a = qd.Vector.zero(gs.qd_int, STACK_SIZE)
    stack_b = qd.Vector.zero(gs.qd_int, STACK_SIZE)
    stack_a[0] = entry[1]
    stack_b[0] = entry[2]
    n_stack = 1
    while n_stack > 0:
        n_stack -= 1
        i_node_a_ = stack_a[n_stack]
        i_node_b_ = stack_b[n_stack]
        is_self = is_symmetric and i_node_a_ == i_node_b_
        children_a, n_children_a, children_b, n_children_b = _func_split_node_pair(
            i_node_start_a, i_node_start_b, i_node_a_, i_node_b_, is_self, False, nodes
        )
        for k, j in qd.static(qd.ndrange(2, 2)):
            is_kept = k < n_children_a and j < n_children_b
            if qd.static(k > j):
                is_kept = is_kept and not is_self
            if is_kept:
                i_child_a_ = children_a[k]
                i_child_b_ = children_b[j]
                is_descended = _func_check_node_pair(
                    i_b,
                    i_t_a,
                    i_t_b,
                    i_node_start_a,
                    i_node_start_b,
                    i_child_a_,
                    i_child_b_,
                    is_symmetric,
                    nodes,
                    hits,
                    config,
                )
                if is_descended:
                    if n_stack < STACK_SIZE:
                        stack_a[n_stack] = i_child_a_
                        stack_b[n_stack] = i_child_b_
                        n_stack += 1
                    else:
                        _func_push_frontier(1 - i_buffer, i_pair, i_child_a_, i_child_b_, frontier, hits)


@qd.func
def _func_plan_round(i_buffer: int, frontier: RegionBVHFrontier, hits: RegionBVHHits):
    """Set up the round reading a frontier: expand its node pairs while it is small, descend them otherwise, and stop
    when it is empty or after a bounded number of rounds, counting the node pairs left as truncated."""
    MAX_ROUNDS = qd.static(1 << 16)
    n_pairs = frontier.n_pairs[i_buffer]
    frontier.n_pairs_max[()] = qd.max(frontier.n_pairs_max[()], n_pairs)
    n_entries = qd.min(n_pairs, frontier.pairs_idx.shape[1])
    if frontier.n_rounds[()] >= MAX_ROUNDS:
        qd.atomic_add(hits.n_truncated[()], n_entries)
        n_entries = 0
    is_expanding = n_entries < frontier.min_pairs_descend[()]
    frontier.n_pairs_expanded[()] = qd.select(is_expanding, n_entries, 0)
    frontier.n_pairs_descended[()] = qd.select(is_expanding, 0, n_entries)
    frontier.is_running[()] = qd.select(n_entries > 0, 1, 0)


@qd.func(requires_top_level=True)
def _func_query_trees(
    spans: RegionBVHSpans,
    nodes: RegionBVHNodes,
    frontier: RegionBVHFrontier,
    root_pairs: RegionBVHDualPairs,
    hits: RegionBVHHits,
    symmetric_same_tree: qd.template(),
    config: qd.template(),
):
    for _ in range(1):
        hits.n_hits[()] = 0
        hits.n_truncated[()] = 0
        frontier.n_pairs[0] = 0
        frontier.n_pairs[1] = 0
        frontier.n_pairs_max[()] = 0
        frontier.n_rounds[()] = 0
        frontier.buffer_idx[()] = 0

    # The root pairs of two nonempty trees meeting the tests of their roots seed the first frontier
    for i_pair in range(root_pairs.n_root_pairs[()]):
        i_t_a = root_pairs.pair_tree_a[i_pair]
        i_t_b = root_pairs.pair_tree_b[i_pair]
        i_root_a_ = spans.root[i_t_a]
        i_root_b_ = spans.root[i_t_b]
        if i_root_a_ >= 0 and i_root_b_ >= 0:
            is_descended = _func_check_node_pair(
                root_pairs.pair_env[i_pair],
                i_t_a,
                i_t_b,
                spans.node_begin[i_t_a],
                spans.node_begin[i_t_b],
                i_root_a_,
                i_root_b_,
                _func_is_symmetric_pair(i_pair, root_pairs, symmetric_same_tree),
                nodes,
                hits,
                config,
            )
            if is_descended:
                _func_push_frontier(0, i_pair, i_root_a_, i_root_b_, frontier, hits)
    for _ in range(1):
        _func_plan_round(0, frontier, hits)

    while qd.graph.do_while(frontier.is_running):
        for i_entry in range(frontier.n_pairs_expanded[()]):
            _func_expand_node_pair(
                i_entry,
                frontier.buffer_idx[()],
                spans,
                nodes,
                frontier,
                root_pairs,
                hits,
                symmetric_same_tree,
                config,
            )
        for i_entry in range(frontier.n_pairs_descended[()]):
            _func_descend_node_pair(
                i_entry,
                frontier.buffer_idx[()],
                spans,
                nodes,
                frontier,
                root_pairs,
                hits,
                symmetric_same_tree,
                config,
            )
        # The frontier read this round takes the pairs of the next one
        for _ in range(1):
            i_buffer = frontier.buffer_idx[()]
            frontier.n_pairs[i_buffer] = 0
            frontier.buffer_idx[()] = 1 - i_buffer
            frontier.n_rounds[()] = frontier.n_rounds[()] + 1
            _func_plan_round(1 - i_buffer, frontier, hits)


@qd.func(requires_top_level=True)
def func_query_dual_tree(
    bvh_dyn: qd.RuntimeTyped,
    root_pairs: RegionBVHDualPairs,
    hits: RegionBVHHits,
    symmetric_same_tree: qd.template(),
    config: qd.template(),
):
    """Append the leaf pairs of every root pair whose bounds come within their combined gap and that share no positive
    tag, at the top level of a kernel declared with `graph=True` (see the module docstring).

    `bvh_dyn` is a RegionBVHDynamic whose frontier the traversal uses. With `symmetric_same_tree`, a root pair flagged
    `pair_same_tree` yields each unordered pair of leaves of its tree once, its primitives in increasing order, a leaf
    paired with itself included. Every other root pair yields ordered pairs (primitive of tree a, primitive of tree b).
    The counts of `hits` tell whether the lists overflowed (see RegionBVHHits).
    """
    _func_query_trees(bvh_dyn.spans, bvh_dyn.nodes, bvh_dyn.frontier, root_pairs, hits, symmetric_same_tree, config)


@qd.kernel(graph=True)
def kernel_build_region_bvh(bvh_dyn: qd.RuntimeTyped, active_trees_mask: qd.Tensor, config: qd.template()):
    """Build the trees of a pool selected by `active_trees_mask` (see func_build_region_bvh)."""
    func_build_region_bvh(bvh_dyn, active_trees_mask, config)


@qd.kernel(graph=True)
def kernel_refit_region_bvh(bvh_dyn: qd.RuntimeTyped, active_trees_mask: qd.Tensor, config: qd.template()):
    """Refit the trees of a pool selected by `active_trees_mask` (see func_refit_region_bvh)."""
    func_refit_region_bvh(bvh_dyn, active_trees_mask, config)


@qd.kernel(graph=True)
def kernel_query_region_bvh(bvh_dyn: qd.RuntimeTyped, symmetric_same_tree: qd.template(), config: qd.template()):
    """Query the root pairs of a pool into its hit list (see func_query_dual_tree)."""
    func_query_dual_tree(bvh_dyn, bvh_dyn.root_pairs, bvh_dyn.hits, symmetric_same_tree, config)


# ------------------------------------------------------------------------------------
# -------------------------------------- host ----------------------------------------
# ------------------------------------------------------------------------------------


def _get_grown_capacity(count: int, capacity: int) -> int:
    return max(count, math.ceil(capacity * REGION_GROW_FACTOR)) if count > capacity else capacity


def _validate_int_tensor(tensor: torch.Tensor, name: str, *, non_negative: bool = False) -> torch.Tensor:
    if not isinstance(tensor, torch.Tensor):
        gs.raise_exception(f"`{name}` must be a torch.Tensor on {gs.device}, got {type(tensor).__name__}.")
    if tensor.device != gs.device:
        gs.raise_exception(f"`{name}` must reside on {gs.device}, got {tensor.device}.")
    if tensor.ndim != 1:
        gs.raise_exception(f"`{name}` must be a 1D tensor, got shape {tuple(tensor.shape)}.")
    if tensor.is_floating_point() or tensor.is_complex() or tensor.dtype == torch.bool:
        gs.raise_exception(f"`{name}` must be an integer tensor, got dtype {tensor.dtype}.")
    if non_negative and tensor.numel() > 0 and bool((tensor < 0).any().item()):
        gs.raise_exception(f"`{name}` must contain non-negative integers.")
    return tensor


def _validate_bool_tensor(tensor: torch.Tensor, name: str) -> torch.Tensor:
    if not isinstance(tensor, torch.Tensor):
        gs.raise_exception(f"`{name}` must be a torch.Tensor on {gs.device}, got {type(tensor).__name__}.")
    if tensor.device != gs.device:
        gs.raise_exception(f"`{name}` must reside on {gs.device}, got {tensor.device}.")
    if tensor.ndim != 1:
        gs.raise_exception(f"`{name}` must be a 1D tensor, got shape {tuple(tensor.shape)}.")
    if tensor.dtype != gs.tc_bool and tensor.dtype != torch.bool:
        gs.raise_exception(f"`{name}` must be a boolean tensor ({gs.tc_bool}), got dtype {tensor.dtype}.")
    return tensor


def _validate_root_pair_tensors(
    pair_env: torch.Tensor,
    pair_tree_a: torch.Tensor,
    pair_tree_b: torch.Tensor,
    pair_same_tree: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]:
    pair_env = _validate_int_tensor(pair_env, "pair_env")
    pair_tree_a = _validate_int_tensor(pair_tree_a, "pair_tree_a")
    pair_tree_b = _validate_int_tensor(pair_tree_b, "pair_tree_b")
    pair_same_tree = _validate_bool_tensor(pair_same_tree, "pair_same_tree")
    n_root_pairs = pair_env.shape[0]
    if (
        pair_tree_a.shape[0] != n_root_pairs
        or pair_tree_b.shape[0] != n_root_pairs
        or pair_same_tree.shape[0] != n_root_pairs
    ):
        gs.raise_exception(
            "Root-pair tensors must share the same length, got "
            f"{(n_root_pairs, pair_tree_a.shape[0], pair_tree_b.shape[0], pair_same_tree.shape[0])}."
        )
    return pair_env, pair_tree_a, pair_tree_b, pair_same_tree, n_root_pairs


class RegionBVH:
    """
    The host controller of a pool of variable-leaf 14-DOP trees: its pools, query lists and their growth.

    The caller sets the leaf count of every tree with `set_tree_spans`, writes the leaves of each tree at its span of
    `dynamic.leaves`, then builds and queries them in its kernels with `dynamic` and `config` (see func_build_region_bvh,
    func_refit_region_bvh and func_query_dual_tree). A struct replaced by a growth goes through `retire`, which frees its
    arrays, so that no kernel reads the old one. After a query, `grow_after_query` grows the lists that fell short and
    tells whether to replay it.

    Parameters
    ----------
    max_trees : int
        Initial capacity of trees.
    max_leaves : int
        Initial capacity of leaves over every tree.
    max_hits : int
        Initial capacity of hits of a query.
    max_root_pairs : int, optional
        Initial capacity of root pairs of a query. Defaults to 1.
    gap_combine : REGION_GAP_COMBINE, optional
        How the gaps of two leaves combine in their overlap test. Defaults to REGION_GAP_COMBINE.SUM.
    min_pairs_descend : int | None, optional
        Frontier size from which a query descends the node pairs on one thread each rather than expanding them. None
        picks twice the GPU cores, or 8 node pairs per CPU thread. Defaults to None.
    max_frontier_pairs : int | None, optional
        Initial capacity of node pairs of each frontier. None picks four times `min_pairs_descend`, so that an expansion
        round fits. Defaults to None.
    stack_size : int, optional
        Node pairs a thread of a query descends on its own stack (see get_region_bvh_config). Defaults to
        REGION_STACK_SIZE.
    retire : Callable[[Data], None] | None, optional
        Called with each struct a growth replaces. None frees its arrays and keeps the struct alive until `destroy`.
        Defaults to None.
    """

    def __init__(
        self,
        max_trees: int,
        max_leaves: int,
        max_hits: int,
        *,
        max_root_pairs: int = 1,
        gap_combine: REGION_GAP_COMBINE = REGION_GAP_COMBINE.SUM,
        min_pairs_descend: int | None = None,
        max_frontier_pairs: int | None = None,
        stack_size: int = REGION_STACK_SIZE,
        retire: Callable[[Data], None] | None = None,
    ) -> None:
        # FIXME: quadrants#1074 - keep retired Data structs alive with freed arrays until destroy()
        self._retired: list[Data] = []
        self._retire = self._retire_own if retire is None else retire
        self.config = get_region_bvh_config(gap_combine, stack_size)
        if min_pairs_descend is None:
            if gs.backend == gs.cpu:
                min_pairs_descend = 8 * qd.cfg.cpu_max_num_threads
            else:
                min_pairs_descend = 2 * get_gpu_core_count()
        self._min_pairs_descend = max(int(min_pairs_descend), 1)
        if max_frontier_pairs is None:
            max_frontier_pairs = 4 * self._min_pairs_descend
        self._alloc_pools(max(max_trees, 1), max(max_leaves, 1))
        self.hits = RegionBVHHits(sizes={REGION_HITS: max(max_hits, 1)})
        self.root_pairs = RegionBVHDualPairs(sizes={REGION_ROOT_PAIRS: max(max_root_pairs, 1)})
        self.root_pairs.n_root_pairs.fill(0)
        self._alloc_frontier(max(max_frontier_pairs, 1))
        self._standby_pools: tuple[RegionBVHSpans, RegionBVHLeaves, RegionBVHNodes, RegionBVHBuildScratch] | None = None
        self._standby_root_pairs: RegionBVHDualPairs | None = None

    @property
    def dynamic(self) -> RegionBVHDynamic:
        """The current pools and lists, for kernel launch."""
        return RegionBVHDynamic(
            spans=self.spans,
            leaves=self.leaves,
            nodes=self.nodes,
            build=self.build,
            frontier=self.frontier,
            root_pairs=self.root_pairs,
            hits=self.hits,
        )

    @property
    def max_trees(self) -> int:
        """The capacity of trees, the length of the masks selecting them."""
        return self.spans.leaf_count.shape[0]

    @property
    def max_leaves(self) -> int:
        """The capacity of leaves over every tree."""
        return self.leaves.tree_idx.shape[0]

    def _retire_own(self, struct: Data) -> None:
        for _, array in iter_state_arrays(struct):
            qd_destroy_data(array)
        self._retired.append(struct)

    def _make_pools(
        self, max_trees: int, max_leaves: int
    ) -> tuple[RegionBVHSpans, RegionBVHLeaves, RegionBVHNodes, RegionBVHBuildScratch]:
        if (max_trees - 1).bit_length() > MAX_TREE_BITS:
            gs.raise_exception(
                f"A pool of {max_trees} trees needs more than the {MAX_TREE_BITS} bits of its leaf keys."
            )
        allocated: list[Data] = []
        ok = False
        try:
            spans = RegionBVHSpans(sizes={REGION_TREES: max_trees})
            allocated.append(spans)
            leaves = RegionBVHLeaves(sizes={REGION_LEAVES: max_leaves})
            allocated.append(leaves)
            nodes = RegionBVHNodes(sizes={REGION_NODES: 2 * max_leaves})
            allocated.append(nodes)
            build = RegionBVHBuildScratch(
                sizes={
                    REGION_TREES: max_trees,
                    REGION_LEAVES: max_leaves,
                    RegionBVHBuildScratch.sorter: dynamic_radix_sort_sizes(64, max_leaves),
                }
            )
            allocated.append(build)
            spans.leaf_begin.fill(0)
            spans.leaf_count.fill(0)
            spans.node_begin.fill(0)
            spans.root.fill(-1)
            leaves.tree_idx.fill(-1)
            build.n_keys.fill(0)
            ok = True
            return spans, leaves, nodes, build
        finally:
            if not ok:
                for struct in allocated:
                    self._retire(struct)

    def _alloc_pools(self, max_trees: int, max_leaves: int) -> None:
        self.spans, self.leaves, self.nodes, self.build = self._make_pools(max_trees, max_leaves)

    def _alloc_frontier(self, max_frontier_pairs: int) -> None:
        self.frontier = RegionBVHFrontier(sizes={REGION_FRONTIER: max_frontier_pairs})
        self.frontier.min_pairs_descend.fill(self._min_pairs_descend)

    def ensure_capacity(self, n_trees: int, n_leaves: int, max_hits: int) -> None:
        """
        Grow the pools to hold a number of trees and of leaves, and the hit list to a capacity.

        Allocates all replacement buffers before retiring any live buffers so allocation failures leave the live BVH
        untouched. A successful growth of the pools discards the spans, the leaves and the trees, which the caller
        sets, writes and builds again.

        Parameters
        ----------
        n_trees : int
            Number of trees the pools must hold.
        n_leaves : int
            Number of leaves over every tree the pools must hold.
        max_hits : int
            Capacity of hits the hit list must reach.
        """
        max_trees = _get_grown_capacity(n_trees, self.max_trees)
        max_leaves = _get_grown_capacity(n_leaves, self.max_leaves)
        need_pools = max_trees > self.max_trees or max_leaves > self.max_leaves
        hits_cap = self.hits.hits_idx.shape[0]
        need_hits = max_hits > hits_cap

        new_pools: tuple[RegionBVHSpans, RegionBVHLeaves, RegionBVHNodes, RegionBVHBuildScratch] | None = None
        new_hits: RegionBVHHits | None = None
        committed = False
        try:
            if need_pools:
                new_pools = self._make_pools(max_trees, max_leaves)
            if need_hits:
                new_hits = RegionBVHHits(sizes={REGION_HITS: _get_grown_capacity(max_hits, hits_cap)})
            committed = True
        finally:
            if not committed:
                if new_pools is not None:
                    for struct in new_pools:
                        self._retire(struct)
                if new_hits is not None:
                    self._retire(new_hits)

        if new_pools is not None:
            for struct in (self.spans, self.leaves, self.nodes, self.build):
                self._retire(struct)
            self.spans, self.leaves, self.nodes, self.build = new_pools
        if new_hits is not None:
            self._retire(self.hits)
            self.hits = new_hits

    def ensure_root_pairs_capacity(self, n_root_pairs: int) -> None:
        """Ensure the root-pairs buffer can hold at least `n_root_pairs` entries without retiring on failure."""
        capacity = self.root_pairs.pair_env.shape[0]
        if n_root_pairs <= capacity:
            return
        new_rp = RegionBVHDualPairs(sizes={REGION_ROOT_PAIRS: _get_grown_capacity(n_root_pairs, capacity)})
        new_rp.n_root_pairs.fill(0)
        self._retire(self.root_pairs)
        self.root_pairs = new_rp

    def _prepare_tree_spans_validated(
        self,
        leaf_counts: torch.Tensor,
        n_trees: int,
        n_leaves: int,
        target_max_trees: int,
        target_max_leaves: int,
    ) -> PreparedTreeSpans:
        if target_max_trees < n_trees or target_max_leaves < n_leaves:
            gs.raise_exception(
                f"Target BVH capacity ({target_max_trees}, {target_max_leaves}) is smaller than ({n_trees}, {n_leaves})."
            )
        with torch.inference_mode(False), torch.no_grad():
            trees_n_leaves = torch.zeros(target_max_trees, dtype=gs.tc_int, device=gs.device)
            if n_trees > 0:
                trees_n_leaves[:n_trees].copy_(leaf_counts)
            trees_n_nodes = torch.clamp(2 * trees_n_leaves - 1, min=0)
            leaf_begin = (torch.cumsum(trees_n_leaves, dim=0, dtype=torch.int64) - trees_n_leaves).to(gs.tc_int)
            node_begin = (torch.cumsum(trees_n_nodes, dim=0, dtype=torch.int64) - trees_n_nodes).to(gs.tc_int)
            root = torch.where(trees_n_leaves > 0, 0, -1).to(gs.tc_int)
            leaves_tree_idx = torch.full((target_max_leaves,), -1, dtype=gs.tc_int, device=gs.device)
            if n_leaves > 0:
                leaves_tree_idx[:n_leaves] = torch.repeat_interleave(
                    torch.arange(target_max_trees, dtype=gs.tc_int, device=gs.device),
                    trees_n_leaves.to(torch.int64),
                    output_size=n_leaves,
                )
            leaf_counts_raw = trees_n_leaves[:n_trees]
        return PreparedTreeSpans(
            n_trees=n_trees,
            n_leaves=n_leaves,
            leaf_begin=leaf_begin,
            leaf_count=trees_n_leaves,
            node_begin=node_begin,
            root=root,
            leaves_tree_idx=leaves_tree_idx,
            leaf_counts_raw=leaf_counts_raw,
        )

    def prepare_tree_spans(
        self,
        leaf_counts: torch.Tensor,
        *,
        max_trees: int | None = None,
        max_leaves: int | None = None,
    ) -> PreparedTreeSpans:
        """Validate `leaf_counts` and precompute padded device span tensors without uploading.

        When `max_trees` and `max_leaves` are omitted, grows live pools if needed; when provided (pure staging),
        does not mutate live pools.
        """
        leaf_counts = _validate_int_tensor(leaf_counts, "leaf_counts", non_negative=True)
        n_trees = leaf_counts.shape[0]
        n_leaves = int(leaf_counts.sum().item()) if n_trees > 0 else 0
        if max_trees is None or max_leaves is None:
            if n_trees > self.max_trees or n_leaves > self.max_leaves:
                self.ensure_capacity(n_trees, n_leaves, self.hits.hits_idx.shape[0])
            target_max_trees = self.max_trees
            target_max_leaves = self.max_leaves
        else:
            target_max_trees = max_trees
            target_max_leaves = max_leaves
        return self._prepare_tree_spans_validated(leaf_counts, n_trees, n_leaves, target_max_trees, target_max_leaves)

    def apply_prepared_spans(self, prepared: PreparedTreeSpans) -> RegionBVHSpanArrays:
        """Upload precomputed tree spans into already-sized device buffers with zero allocations."""
        with torch.inference_mode(False), torch.no_grad():
            qd_from_torch(self.spans.leaf_begin, prepared.leaf_begin)
            qd_from_torch(self.spans.leaf_count, prepared.leaf_count)
            qd_from_torch(self.spans.node_begin, prepared.node_begin)
            qd_from_torch(self.spans.root, prepared.root)
            qd_from_torch(self.leaves.tree_idx, prepared.leaves_tree_idx)
        self.build.n_keys.fill(prepared.n_leaves)
        return RegionBVHSpanArrays(
            prepared.leaf_begin[: prepared.n_trees],
            prepared.leaf_counts_raw,
            prepared.node_begin[: prepared.n_trees],
            prepared.root[: prepared.n_trees],
        )

    def set_tree_spans(self, leaf_counts: torch.Tensor) -> RegionBVHSpanArrays:
        """
        Lay out trees of the given leaf counts in the pools, growing them as needed, and return their spans.

        The trees past the given ones up to the capacity are empty. The leaves of every tree are to be written at its
        span of `dynamic.leaves` and the trees built before any query.

        Parameters
        ----------
        leaf_counts : torch.Tensor
            1D integer tensor on `gs.device` holding the leaf count of every tree, 0 for an empty one.

        Returns
        -------
        RegionBVHSpanArrays
            The spans of the given trees in the pools on `gs.device`.
        """
        return self.apply_prepared_spans(self.prepare_tree_spans(leaf_counts))

    def _prepare_root_pairs_validated(
        self,
        pair_env: torch.Tensor,
        pair_tree_a: torch.Tensor,
        pair_tree_b: torch.Tensor,
        pair_same_tree: torch.Tensor,
        n_root_pairs: int,
        target_cap: int,
    ) -> PreparedRootPairs:
        if target_cap < n_root_pairs:
            gs.raise_exception(f"Target root-pair capacity {target_cap} is smaller than {n_root_pairs} root pairs.")
        with torch.inference_mode(False), torch.no_grad():
            padded_env = torch.zeros(target_cap, dtype=gs.tc_int, device=gs.device)
            padded_a = torch.zeros(target_cap, dtype=gs.tc_int, device=gs.device)
            padded_b = torch.zeros(target_cap, dtype=gs.tc_int, device=gs.device)
            padded_same = torch.zeros(target_cap, dtype=gs.tc_bool, device=gs.device)
            if n_root_pairs > 0:
                padded_env[:n_root_pairs].copy_(pair_env)
                padded_a[:n_root_pairs].copy_(pair_tree_a)
                padded_b[:n_root_pairs].copy_(pair_tree_b)
                padded_same[:n_root_pairs].copy_(pair_same_tree)
        return PreparedRootPairs(
            n_root_pairs=n_root_pairs,
            pair_env=padded_env,
            pair_tree_a=padded_a,
            pair_tree_b=padded_b,
            pair_same_tree=padded_same,
        )

    def prepare_root_pairs(
        self,
        pair_env: torch.Tensor,
        pair_tree_a: torch.Tensor,
        pair_tree_b: torch.Tensor,
        pair_same_tree: torch.Tensor,
        *,
        capacity: int | None = None,
    ) -> PreparedRootPairs:
        """Precompute padded device root-pair upload tensors without modifying live buffers.

        When `capacity` is omitted, grows `self.root_pairs` if needed; when provided (pure staging), leaves live
        `self.root_pairs` untouched.
        """
        pair_env, pair_tree_a, pair_tree_b, pair_same_tree, n_root_pairs = _validate_root_pair_tensors(
            pair_env, pair_tree_a, pair_tree_b, pair_same_tree
        )
        if capacity is None:
            self.ensure_root_pairs_capacity(n_root_pairs)
            target_cap = self.root_pairs.pair_env.shape[0]
        else:
            target_cap = capacity
        return self._prepare_root_pairs_validated(
            pair_env, pair_tree_a, pair_tree_b, pair_same_tree, n_root_pairs, target_cap
        )

    def apply_prepared_root_pairs(self, prepared: PreparedRootPairs) -> None:
        """Upload precomputed root-pair tensors into already-sized device buffers with zero allocations."""
        with torch.inference_mode(False), torch.no_grad():
            qd_from_torch(self.root_pairs.pair_env, prepared.pair_env)
            qd_from_torch(self.root_pairs.pair_tree_a, prepared.pair_tree_a)
            qd_from_torch(self.root_pairs.pair_tree_b, prepared.pair_tree_b)
            qd_from_torch(self.root_pairs.pair_same_tree, prepared.pair_same_tree)
        self.root_pairs.n_root_pairs.fill(prepared.n_root_pairs)

    def _cache_standby_pools(
        self, pools: tuple[RegionBVHSpans, RegionBVHLeaves, RegionBVHNodes, RegionBVHBuildScratch]
    ) -> None:
        if self._standby_pools is None:
            self._standby_pools = pools
            return
        old_trees = self._standby_pools[0].leaf_begin.shape[0]
        old_leaves = self._standby_pools[1].tree_idx.shape[0]
        new_trees = pools[0].leaf_begin.shape[0]
        new_leaves = pools[1].tree_idx.shape[0]
        if new_trees >= old_trees and new_leaves >= old_leaves:
            for struct in self._standby_pools:
                self._retire(struct)
            self._standby_pools = pools
        else:
            for struct in pools:
                self._retire(struct)

    def _cache_standby_root_pairs(self, rp: RegionBVHDualPairs) -> None:
        if self._standby_root_pairs is None:
            self._standby_root_pairs = rp
            return
        if rp.pair_env.shape[0] >= self._standby_root_pairs.pair_env.shape[0]:
            self._retire(self._standby_root_pairs)
            self._standby_root_pairs = rp
        else:
            self._retire(rp)

    def stage_layout(
        self,
        leaf_counts: torch.Tensor,
        pair_env: torch.Tensor,
        pair_tree_a: torch.Tensor,
        pair_tree_b: torch.Tensor,
        pair_same_tree: torch.Tensor,
    ) -> StagedBVHLayout:
        """Stage any needed BVH pool/root-pair growth and padded upload tensors without mutating live buffers."""
        leaf_counts = _validate_int_tensor(leaf_counts, "leaf_counts", non_negative=True)
        pair_env, pair_tree_a, pair_tree_b, pair_same_tree, n_root_pairs = _validate_root_pair_tensors(
            pair_env, pair_tree_a, pair_tree_b, pair_same_tree
        )
        n_trees = leaf_counts.shape[0]
        n_leaves = int(leaf_counts.sum().item()) if n_trees > 0 else 0

        target_max_trees = _get_grown_capacity(n_trees, self.max_trees)
        target_max_leaves = _get_grown_capacity(n_leaves, self.max_leaves)
        need_pools = target_max_trees > self.max_trees or target_max_leaves > self.max_leaves

        cur_rp_cap = self.root_pairs.pair_env.shape[0]
        target_rp_cap = _get_grown_capacity(n_root_pairs, cur_rp_cap)
        need_rp = target_rp_cap > cur_rp_cap

        new_pools: tuple[RegionBVHSpans, RegionBVHLeaves, RegionBVHNodes, RegionBVHBuildScratch] | None = None
        pools_from_standby = False
        new_rp: RegionBVHDualPairs | None = None
        rp_from_standby = False
        staged_ok = False
        try:
            if need_pools:
                if (
                    self._standby_pools is not None
                    and self._standby_pools[0].leaf_begin.shape[0] >= target_max_trees
                    and self._standby_pools[1].tree_idx.shape[0] >= target_max_leaves
                ):
                    new_pools = self._standby_pools
                    pools_from_standby = True
                    target_max_trees = new_pools[0].leaf_begin.shape[0]
                    target_max_leaves = new_pools[1].tree_idx.shape[0]
                else:
                    if self._standby_pools is not None:
                        target_max_trees = max(target_max_trees, self._standby_pools[0].leaf_begin.shape[0])
                        target_max_leaves = max(target_max_leaves, self._standby_pools[1].tree_idx.shape[0])
                    new_pools = self._make_pools(target_max_trees, target_max_leaves)
            if need_rp:
                if self._standby_root_pairs is not None and self._standby_root_pairs.pair_env.shape[0] >= target_rp_cap:
                    new_rp = self._standby_root_pairs
                    rp_from_standby = True
                    target_rp_cap = new_rp.pair_env.shape[0]
                else:
                    new_rp = RegionBVHDualPairs(sizes={REGION_ROOT_PAIRS: target_rp_cap})
                    new_rp.n_root_pairs.fill(0)
            prepared_spans = self._prepare_tree_spans_validated(
                leaf_counts, n_trees, n_leaves, target_max_trees, target_max_leaves
            )
            prepared_rp = self._prepare_root_pairs_validated(
                pair_env, pair_tree_a, pair_tree_b, pair_same_tree, n_root_pairs, target_rp_cap
            )
            staged = StagedBVHLayout(
                target_max_trees=target_max_trees,
                target_max_leaves=target_max_leaves,
                new_pools=new_pools,
                pools_from_standby=pools_from_standby,
                new_root_pairs=new_rp,
                rp_from_standby=rp_from_standby,
                spans=prepared_spans,
                root_pairs=prepared_rp,
            )
            staged_ok = True
            return staged
        finally:
            if not staged_ok:
                if new_pools is not None and not pools_from_standby:
                    self._cache_standby_pools(new_pools)
                if new_rp is not None and not rp_from_standby:
                    self._cache_standby_root_pairs(new_rp)

    def commit_staged_layout(self, staged: StagedBVHLayout) -> None:
        """Install staged BVH pools and upload precomputed spans/root pairs with zero allocations."""
        if staged.new_pools is not None:
            if staged.pools_from_standby:
                self._standby_pools = None
            for struct in (self.spans, self.leaves, self.nodes, self.build):
                self._retire(struct)
            self.spans, self.leaves, self.nodes, self.build = staged.new_pools
        if staged.new_root_pairs is not None:
            if staged.rp_from_standby:
                self._standby_root_pairs = None
            self._retire(self.root_pairs)
            self.root_pairs = staged.new_root_pairs
        self.apply_prepared_spans(staged.spans)
        self.apply_prepared_root_pairs(staged.root_pairs)

    def abort_staged_layout(self, staged: StagedBVHLayout) -> None:
        """Retain unused staged BVH buffers as standby with zero allocations, leaving live BVH untouched."""
        if staged.new_pools is not None and not staged.pools_from_standby:
            self._cache_standby_pools(staged.new_pools)
        if staged.new_root_pairs is not None and not staged.rp_from_standby:
            self._cache_standby_root_pairs(staged.new_root_pairs)

    def set_root_pairs(
        self,
        pair_env: torch.Tensor,
        pair_tree_a: torch.Tensor,
        pair_tree_b: torch.Tensor,
        pair_same_tree: torch.Tensor,
    ) -> None:
        """
        Write the root pairs of the next queries, growing their list as needed.

        Parameters
        ----------
        pair_env : torch.Tensor
            1D integer tensor on `gs.device` holding the environment of every root pair, echoed in its hits.
        pair_tree_a : torch.Tensor
            1D integer tensor on `gs.device` holding the first tree of every root pair.
        pair_tree_b : torch.Tensor
            1D integer tensor on `gs.device` holding the second tree of every root pair.
        pair_same_tree : torch.Tensor
            1D boolean tensor on `gs.device` holding whether every root pair pairs a tree with itself for the symmetric
            query (see func_query_dual_tree).
        """
        self.apply_prepared_root_pairs(self.prepare_root_pairs(pair_env, pair_tree_a, pair_tree_b, pair_same_tree))

    def grow_hits(self, n_hits: int) -> bool:
        """Grow the hit list past a count of hits if it falls short of it, and return whether it did."""
        capacity = self.hits.hits_idx.shape[0]
        if n_hits <= capacity:
            return False
        new_hits = RegionBVHHits(sizes={REGION_HITS: _get_grown_capacity(n_hits, capacity)})
        self._retire(self.hits)
        self.hits = new_hits
        return True

    def grow_frontier(self, n_pairs: int) -> bool:
        """Grow the frontiers past a count of node pairs if they fall short of it, and return whether they did."""
        capacity = self.frontier.pairs_idx.shape[1]
        if n_pairs <= capacity:
            return False
        new_frontier = RegionBVHFrontier(sizes={REGION_FRONTIER: _get_grown_capacity(n_pairs, capacity)})
        new_frontier.min_pairs_descend.fill(self._min_pairs_descend)
        self._retire(self.frontier)
        self.frontier = new_frontier
        return True

    def read_query_counts(self) -> tuple[int, int, int]:
        """Return the counts of the last query: its hits, its truncated node pairs and the largest frontier it reached."""
        with torch.inference_mode(False), torch.no_grad():
            return (
                int(qd_to_torch(self.hits.n_hits, copy=False).item()),
                int(qd_to_torch(self.hits.n_truncated, copy=False).item()),
                int(qd_to_torch(self.frontier.n_pairs_max, copy=False).item()),
            )

    def grow_after_query(self) -> bool:
        """Grow the hit list and the frontiers after a query that overflowed them, and return whether to replay it."""
        n_hits, n_truncated, n_pairs_max = self.read_query_counts()
        is_hits_grown = self.grow_hits(n_hits)
        is_frontier_grown = n_truncated > 0 and self.grow_frontier(n_pairs_max)
        return is_hits_grown or n_truncated > 0 or is_frontier_grown

    def destroy(self) -> None:
        """Free the arrays of every live, standby, and retired pool and list."""
        seen: set[int] = set()
        structs: list[Data] = [
            self.spans,
            self.leaves,
            self.nodes,
            self.build,
            self.frontier,
            self.root_pairs,
            self.hits,
        ]
        if self._standby_pools is not None:
            structs.extend(self._standby_pools)
        if self._standby_root_pairs is not None:
            structs.append(self._standby_root_pairs)
        for struct in structs:
            if id(struct) not in seen:
                seen.add(id(struct))
                self._retire(struct)
        self._standby_pools = None
        self._standby_root_pairs = None
        self._retired.clear()
