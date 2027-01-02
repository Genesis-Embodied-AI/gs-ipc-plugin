import inspect
import math
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

import quadrants as qd

import genesis as gs
from genesis.utils.misc import qd_to_numpy, qd_to_torch
from gs_ipc.ipc import region_bvh as region_bvh_module
from gs_ipc.ipc.region_bvh import (
    REGION_GAP_COMBINE,
    RegionBVH,
    kernel_build_region_bvh,
    kernel_query_region_bvh,
    kernel_refit_region_bvh,
)

from .utils.assertions import assert_equal

# The axes of a 14-DOP, the coordinate axes first, and their lengths
DOP_DIRECTIONS = np.array(
    [
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [1.0, 1.0, 1.0],
        [1.0, 1.0, -1.0],
        [1.0, -1.0, 1.0],
        [1.0, -1.0, -1.0],
    ],
)
DOP_NORMS = np.linalg.norm(DOP_DIRECTIONS, axis=-1)
MIXED_LEAF_COUNTS = (0, 1, 2, 7, 64, 512)


def make_leaves(rng, n_leaves, radius_range=(0.03, 0.08), gap_max=0.01):
    """Return the 14-DOP bounds, gaps and tags of spheres at random in the unit cube."""
    centers = rng.uniform(0.0, 1.0, (n_leaves, 3))
    radii = rng.uniform(*radius_range, n_leaves)
    projections = centers @ DOP_DIRECTIONS.T
    half_widths = radii[:, None] * DOP_NORMS
    lower = (projections - half_widths).astype(np.float32)
    upper = (projections + half_widths).astype(np.float32)
    gaps = rng.uniform(0.0, gap_max, n_leaves).astype(gs.np_float)
    tags = rng.choice([-1, 0, 0, 1, 2, 3], n_leaves).astype(gs.np_int)
    return lower, upper, gaps, tags


def write_leaves(bvh, trees_leaves):
    """Lay out the trees in the pools of `bvh` and write their leaves."""
    leaf_counts = torch.tensor([len(leaves[0]) for leaves in trees_leaves], dtype=gs.tc_int, device=gs.device)
    spans = bvh.set_tree_spans(leaf_counts)
    assert isinstance(spans.leaf_begin, torch.Tensor) and spans.leaf_begin.device == gs.device
    lower = np.zeros((bvh.max_leaves, 7), dtype=np.float32)
    upper = np.zeros((bvh.max_leaves, 7), dtype=np.float32)
    gaps = np.zeros(bvh.max_leaves, dtype=gs.np_float)
    tags = np.zeros(bvh.max_leaves, dtype=gs.np_int)
    for i_t, (leaves_lower, leaves_upper, leaves_gap, leaves_tag) in enumerate(trees_leaves):
        i_leaf_start = int(spans.leaf_begin[i_t].item())
        i_leaf_end = i_leaf_start + len(leaves_gap)
        lower[i_leaf_start:i_leaf_end] = leaves_lower
        upper[i_leaf_start:i_leaf_end] = leaves_upper
        gaps[i_leaf_start:i_leaf_end] = leaves_gap
        tags[i_leaf_start:i_leaf_end] = leaves_tag
    bvh.leaves.lower.from_numpy(lower)
    bvh.leaves.upper.from_numpy(upper)
    bvh.leaves.gap.from_numpy(gaps)
    bvh.leaves.tag.from_numpy(tags)
    return spans


def make_trees_mask(bvh, trees_is_active=None):
    """Return a mask over the tree capacity of `bvh`, selecting every tree by default."""
    mask = qd.tensor(gs.qd_bool, shape=(bvh.max_trees,), backend=qd.Backend.NDARRAY)
    values = np.ones(bvh.max_trees, dtype=gs.np_bool)
    if trees_is_active is not None:
        values[:] = False
        values[: len(trees_is_active)] = trees_is_active
    mask.from_numpy(values)
    return mask


def round_up_f32(value):
    """Round 64-bit floats to the 32-bit floats at or above them."""
    rounded = value.astype(np.float32)
    return np.where(rounded.astype(np.float64) < value, np.nextafter(rounded, np.float32(np.inf)), rounded)


def brute_force_pairs(leaves_a, leaves_b, gap_combine):
    """Return every pair of leaves (i_a, i_b) within their combined gap and sharing no positive tag."""
    lower_a, upper_a, gap_a, tag_a = leaves_a
    lower_b, upper_b, gap_b, tag_b = leaves_b
    if gap_combine == REGION_GAP_COMBINE.SUM:
        gap = gap_a[:, None] + gap_b[None, :]
    else:
        gap = np.maximum(gap_a[:, None], gap_b[None, :])
    gap_axis = round_up_f32(gap)[..., None]
    gap_diag = round_up_f32(gap * math.sqrt(3.0))[..., None]
    gaps = np.concatenate([np.repeat(gap_axis, 3, axis=-1), np.repeat(gap_diag, 4, axis=-1)], axis=-1)
    is_apart = ((lower_b[None] - upper_a[:, None]) >= gaps).any(axis=-1)
    is_apart |= ((lower_a[:, None] - upper_b[None]) >= gaps).any(axis=-1)
    is_excluded = (tag_a[:, None] > 0) & (tag_a[:, None] == tag_b[None, :])
    return np.argwhere(~is_apart & ~is_excluded)


def get_expected_hits(trees_leaves, root_pairs, is_symmetric, gap_combine):
    """Return the multiset of hits (environment, tree a, primitive a, tree b, primitive b) of root pairs by brute force."""
    hits = Counter()
    for i_b, i_t_a, i_t_b, is_same_tree in root_pairs:
        pairs = brute_force_pairs(trees_leaves[i_t_a], trees_leaves[i_t_b], gap_combine)
        if is_symmetric and is_same_tree and i_t_a == i_t_b:
            pairs = pairs[pairs[:, 0] <= pairs[:, 1]]
        hits.update((i_b, i_t_a, i_prim_a, i_t_b, i_prim_b) for i_prim_a, i_prim_b in pairs.tolist())
    return hits


def set_root_pairs(bvh, root_pairs):
    if len(root_pairs) == 0:
        empty_int = torch.empty((0,), dtype=gs.tc_int, device=gs.device)
        empty_bool = torch.empty((0,), dtype=gs.tc_bool, device=gs.device)
        bvh.set_root_pairs(empty_int, empty_int, empty_int, empty_bool)
        return
    rp = torch.tensor(root_pairs, dtype=torch.int64, device=gs.device)
    bvh.set_root_pairs(
        rp[:, 0].to(gs.tc_int),
        rp[:, 1].to(gs.tc_int),
        rp[:, 2].to(gs.tc_int),
        rp[:, 3].to(gs.tc_bool),
    )


def query_complete(bvh, is_symmetric, max_replays=32):
    """Query the root pairs of `bvh` until no list overflows, and return the multiset of hits and the replay count."""
    n_replays = 0
    kernel_query_region_bvh(bvh.dynamic, is_symmetric, bvh.config)
    while bvh.grow_after_query():
        n_replays += 1
        assert n_replays < max_replays
        kernel_query_region_bvh(bvh.dynamic, is_symmetric, bvh.config)
    n_hits, n_truncated, _ = bvh.read_query_counts()
    assert n_truncated == 0
    hits_idx = qd_to_numpy(bvh.hits.hits_idx)[:n_hits]
    return Counter(map(tuple, hits_idx.tolist())), n_replays


def get_mixed_root_pairs(n_trees):
    """Return every ordered pair of distinct trees and every tree with itself, over three environments."""
    root_pairs = []
    for i_t_a in range(n_trees):
        for i_t_b in range(n_trees):
            root_pairs.append((len(root_pairs) % 3, i_t_a, i_t_b, int(i_t_a == i_t_b)))
    return root_pairs


def check_trees(bvh, trees_leaves):
    """Check the layout, links, bounds, largest gaps and tags of the trees of `bvh` against their leaves."""
    leaf_begin = qd_to_numpy(bvh.spans.leaf_begin)
    node_begin = qd_to_numpy(bvh.spans.node_begin)
    roots = qd_to_numpy(bvh.spans.root)
    left_idx = qd_to_numpy(bvh.nodes.left_idx)
    right_idx = qd_to_numpy(bvh.nodes.right_idx)
    parent_idx = qd_to_numpy(bvh.nodes.parent_idx)
    nodes_lower = qd_to_numpy(bvh.nodes.lower)
    nodes_upper = qd_to_numpy(bvh.nodes.upper)
    nodes_max_gap = qd_to_numpy(bvh.nodes.max_gap)
    nodes_tag = qd_to_numpy(bvh.nodes.tag)
    for i_t, (leaves_lower, leaves_upper, leaves_gap, leaves_tag) in enumerate(trees_leaves):
        n_leaves = len(leaves_gap)
        assert roots[i_t] == (0 if n_leaves > 0 else -1)
        if n_leaves == 0:
            continue
        i_node_start = node_begin[i_t]
        assert leaf_begin[i_t] == sum(len(leaves[2]) for leaves in trees_leaves[:i_t])
        # Walk the tree from its root, collecting the primitives below every node
        prims_below = {}
        pending = [(0, -1)]
        order = []
        while pending:
            i_node_, i_node_parent_ = pending.pop()
            i_node = i_node_start + i_node_
            assert parent_idx[i_node] == i_node_parent_
            order.append(i_node_)
            if left_idx[i_node] < 0:
                assert i_node_ >= n_leaves - 1
            else:
                assert i_node_ < n_leaves - 1
                pending.append((left_idx[i_node], i_node_))
                pending.append((right_idx[i_node], i_node_))
        assert sorted(order) == list(range(2 * n_leaves - 1))
        for i_node_ in reversed(order):
            i_node = i_node_start + i_node_
            if left_idx[i_node] < 0:
                prims_below[i_node_] = [right_idx[i_node]]
            else:
                prims_below[i_node_] = prims_below[left_idx[i_node]] + prims_below[right_idx[i_node]]
        assert sorted(prims_below[0]) == list(range(n_leaves))
        for i_node_, prims in prims_below.items():
            i_node = i_node_start + i_node_
            prims = np.array(prims)
            tags = leaves_tag[prims]
            assert (nodes_lower[i_node] <= leaves_lower[prims].min(axis=0)).all()
            assert (nodes_upper[i_node] >= leaves_upper[prims].max(axis=0)).all()
            assert nodes_max_gap[i_node] == leaves_gap[prims].max()
            assert nodes_tag[i_node] == (tags[0] if (tags == tags[0]).all() else -1)
            if len(prims) == 1:
                assert_equal(nodes_lower[i_node], leaves_lower[prims[0]])
                assert_equal(nodes_upper[i_node], leaves_upper[prims[0]])


def get_topology(bvh):
    return tuple(qd_to_numpy(array) for array in (bvh.nodes.left_idx, bvh.nodes.right_idx, bvh.nodes.parent_idx))


def test_build_mixed_leaf_counts():
    rng = np.random.default_rng(0)
    leaf_counts = (*MIXED_LEAF_COUNTS, 3, 0)
    trees_leaves = [make_leaves(rng, n_leaves) for n_leaves in leaf_counts]
    # The pools start below the trees, so that laying them out grows them
    bvh = RegionBVH(max_trees=2, max_leaves=4, max_hits=16)
    write_leaves(bvh, trees_leaves)
    assert bvh.max_trees >= len(leaf_counts) and bvh.max_leaves >= sum(leaf_counts)
    kernel_build_region_bvh(bvh.dynamic, make_trees_mask(bvh), bvh.config)
    check_trees(bvh, trees_leaves)

    # A build selecting one tree rebuilds it over its moved leaves and leaves the other trees as they are
    i_t_moved = leaf_counts.index(64)
    nodes_lower_orig = qd_to_numpy(bvh.nodes.lower)
    trees_leaves[i_t_moved] = make_leaves(rng, 64)
    spans = write_leaves(bvh, trees_leaves)
    trees_is_active = np.arange(len(leaf_counts)) == i_t_moved
    kernel_build_region_bvh(bvh.dynamic, make_trees_mask(bvh, trees_is_active), bvh.config)
    check_trees(bvh, trees_leaves)
    nodes_lower = qd_to_numpy(bvh.nodes.lower)
    i_node_start = int(spans.node_begin[i_t_moved].item())
    i_node_end = i_node_start + 2 * 64 - 1
    assert_equal(nodes_lower[:i_node_start], nodes_lower_orig[:i_node_start])
    assert_equal(nodes_lower[i_node_end:], nodes_lower_orig[i_node_end:])
    bvh.destroy()


@pytest.mark.parametrize("gap_combine", [REGION_GAP_COMBINE.SUM, REGION_GAP_COMBINE.MAX])
@pytest.mark.parametrize("is_symmetric", [True, False])
def test_query_brute_force_parity(gap_combine, is_symmetric):
    rng = np.random.default_rng(1)
    trees_leaves = [make_leaves(rng, n_leaves) for n_leaves in MIXED_LEAF_COUNTS]
    bvh = RegionBVH(
        max_trees=len(trees_leaves), max_leaves=sum(MIXED_LEAF_COUNTS), max_hits=1 << 16, gap_combine=gap_combine
    )
    write_leaves(bvh, trees_leaves)
    kernel_build_region_bvh(bvh.dynamic, make_trees_mask(bvh), bvh.config)
    root_pairs = get_mixed_root_pairs(len(trees_leaves))
    set_root_pairs(bvh, root_pairs)
    hits, _ = query_complete(bvh, is_symmetric)
    expected_hits = get_expected_hits(trees_leaves, root_pairs, is_symmetric, gap_combine)
    # The scene is dense enough for the parity to cover pruning and tag exclusion
    assert sum(expected_hits.values()) > 1000
    assert max(hits.values()) == 1
    assert hits == expected_hits
    bvh.destroy()


@pytest.mark.parametrize("is_symmetric", [True, False])
def test_query_stack_spill(is_symmetric):
    rng = np.random.default_rng(2)
    leaf_counts = (1, 7, 64, 200)
    trees_leaves = [make_leaves(rng, n_leaves, radius_range=(0.05, 0.1)) for n_leaves in leaf_counts]
    # Every round descends, on a stack of one node pair, so that the traversal goes through its spills
    bvh = RegionBVH(
        max_trees=4,
        max_leaves=sum(leaf_counts),
        max_hits=1 << 16,
        min_pairs_descend=1,
        max_frontier_pairs=1 << 14,
        stack_size=1,
    )
    write_leaves(bvh, trees_leaves)
    kernel_build_region_bvh(bvh.dynamic, make_trees_mask(bvh), bvh.config)
    root_pairs = get_mixed_root_pairs(len(trees_leaves))
    set_root_pairs(bvh, root_pairs)
    hits, _ = query_complete(bvh, is_symmetric)
    assert hits == get_expected_hits(trees_leaves, root_pairs, is_symmetric, REGION_GAP_COMBINE.SUM)
    bvh.destroy()


def test_refit_brute_force_parity():
    rng = np.random.default_rng(3)
    trees_leaves = [make_leaves(rng, n_leaves) for n_leaves in MIXED_LEAF_COUNTS]
    bvh = RegionBVH(max_trees=len(trees_leaves), max_leaves=sum(MIXED_LEAF_COUNTS), max_hits=1 << 16)
    write_leaves(bvh, trees_leaves)
    mask = make_trees_mask(bvh)
    kernel_build_region_bvh(bvh.dynamic, mask, bvh.config)
    topology_orig = get_topology(bvh)

    # The leaves move by up to ten times their size and change their gaps and tags, over the same topology
    trees_leaves_moved = []
    for leaves_lower, leaves_upper, _, _ in trees_leaves:
        n_leaves = len(leaves_lower)
        offsets = (rng.uniform(-0.2, 0.2, (n_leaves, 3)) @ DOP_DIRECTIONS.T).astype(np.float32)
        gaps = rng.uniform(0.0, 0.02, n_leaves).astype(gs.np_float)
        tags = rng.choice([-1, 0, 1, 2], n_leaves).astype(gs.np_int)
        trees_leaves_moved.append((leaves_lower + offsets, leaves_upper + offsets, gaps, tags))
    write_leaves(bvh, trees_leaves_moved)
    kernel_refit_region_bvh(bvh.dynamic, mask, bvh.config)
    for array, array_orig in zip(get_topology(bvh), topology_orig):
        assert_equal(array, array_orig)
    check_trees(bvh, trees_leaves_moved)

    root_pairs = get_mixed_root_pairs(len(trees_leaves))
    set_root_pairs(bvh, root_pairs)
    hits, _ = query_complete(bvh, is_symmetric=True)
    assert hits == get_expected_hits(trees_leaves_moved, root_pairs, True, REGION_GAP_COMBINE.SUM)
    bvh.destroy()


def test_hits_overflow_replay():
    rng = np.random.default_rng(4)
    trees_leaves = [make_leaves(rng, n_leaves) for n_leaves in (64, 512)]
    bvh = RegionBVH(max_trees=2, max_leaves=576, max_hits=4)
    write_leaves(bvh, trees_leaves)
    kernel_build_region_bvh(bvh.dynamic, make_trees_mask(bvh), bvh.config)
    root_pairs = [(0, 0, 1, 0), (1, 1, 1, 1), (2, 0, 0, 1)]
    set_root_pairs(bvh, root_pairs)
    expected_hits = get_expected_hits(trees_leaves, root_pairs, True, REGION_GAP_COMBINE.SUM)

    kernel_query_region_bvh(bvh.dynamic, True, bvh.config)
    n_hits, n_truncated, _ = bvh.read_query_counts()
    assert n_hits == sum(expected_hits.values()) and n_truncated == 0
    hits_orig = bvh.hits
    assert bvh.grow_hits(n_hits)
    assert bvh.hits is not hits_orig and bvh.hits.hits_idx.shape[0] >= n_hits
    hits, n_replays = query_complete(bvh, is_symmetric=True)
    assert n_replays == 0
    assert hits == expected_hits
    bvh.destroy()


def test_dense_cluster_frontier_replay():
    n_leaves = 200
    # Two trees of co-located leaves, every pair of them overlapping
    leaves_lower = np.tile(np.full(7, -0.01, dtype=np.float32), (n_leaves, 1))
    leaves_upper = np.tile(np.full(7, 0.01, dtype=np.float32), (n_leaves, 1))
    leaves = (leaves_lower, leaves_upper, np.zeros(n_leaves, dtype=gs.np_float), np.zeros(n_leaves, dtype=gs.np_int))
    trees_leaves = [leaves, leaves]
    # Frontiers of 8 node pairs overflow on the expansion of the first levels
    bvh = RegionBVH(max_trees=2, max_leaves=2 * n_leaves, max_hits=1 << 17, min_pairs_descend=8, max_frontier_pairs=8)
    write_leaves(bvh, trees_leaves)
    kernel_build_region_bvh(bvh.dynamic, make_trees_mask(bvh), bvh.config)
    root_pairs = [(0, 0, 0, 1), (0, 0, 1, 0), (0, 1, 1, 1)]
    set_root_pairs(bvh, root_pairs)

    kernel_query_region_bvh(bvh.dynamic, True, bvh.config)
    _, n_truncated, n_pairs_max = bvh.read_query_counts()
    assert n_truncated > 0 and n_pairs_max > 8
    hits, _ = query_complete(bvh, is_symmetric=True)
    assert sum(hits.values()) == 2 * n_leaves * (n_leaves + 1) // 2 + n_leaves**2
    assert hits == get_expected_hits(trees_leaves, root_pairs, True, REGION_GAP_COMBINE.SUM)
    bvh.destroy()


def test_region_bvh_aborted_growth_reuses_standby_pools():
    """R4-2: repeated growing stage_layout + abort_staged_layout cycles reuse standby pools with 0 retires."""
    bvh = RegionBVH(max_trees=2, max_leaves=1, max_hits=16, max_root_pairs=1)
    try:
        leaf_counts = torch.tensor([0, 16], dtype=gs.tc_int, device=gs.device)
        pair_env = torch.tensor([0, 0], dtype=gs.tc_int, device=gs.device)
        pair_a = torch.tensor([0, 1], dtype=gs.tc_int, device=gs.device)
        pair_b = torch.tensor([1, 1], dtype=gs.tc_int, device=gs.device)
        pair_same = torch.tensor([False, True], dtype=gs.tc_bool, device=gs.device)

        for _ in range(12):
            staged = bvh.stage_layout(leaf_counts, pair_env, pair_a, pair_b, pair_same)
            bvh.abort_staged_layout(staged)
            assert bvh.max_leaves == 1
            assert len(bvh._retired) == 0

        staged = bvh.stage_layout(leaf_counts, pair_env, pair_a, pair_b, pair_same)
        assert staged.pools_from_standby and staged.rp_from_standby
        bvh.commit_staged_layout(staged)
        assert bvh.max_leaves >= 16
        assert bvh._standby_pools is None and bvh._standby_root_pairs is None
        assert len(bvh._retired) == 5  # 4 old live pool structs + 1 old live root_pairs
    finally:
        bvh.destroy()


def test_region_bvh_alternating_standby_dims_bounded_retires():
    """R5-2: alternating incompatible (trees, leaves) standby growth promotes componentwise max with bounded retires."""
    bvh = RegionBVH(max_trees=1, max_leaves=1, max_hits=16, max_root_pairs=1)
    try:
        wide_trees = torch.zeros(16, dtype=gs.tc_int, device=gs.device)
        wide_trees[0] = 4
        deep_leaves = torch.tensor([4, 4, 4, 4], dtype=gs.tc_int, device=gs.device)
        pair_env = torch.tensor([0], dtype=gs.tc_int, device=gs.device)
        pair_a = torch.tensor([0], dtype=gs.tc_int, device=gs.device)
        pair_b = torch.tensor([0], dtype=gs.tc_int, device=gs.device)
        pair_same = torch.tensor([True], dtype=gs.tc_bool, device=gs.device)

        retires_after_two = None
        for step in range(20):
            counts = wide_trees if (step % 2 == 0) else deep_leaves
            staged = bvh.stage_layout(counts, pair_env, pair_a, pair_b, pair_same)
            if step >= 2:
                assert staged.pools_from_standby
            bvh.abort_staged_layout(staged)
            assert bvh.max_trees == 1 and bvh.max_leaves == 1
            if step == 1:
                retires_after_two = len(bvh._retired)

        assert retires_after_two is not None and retires_after_two <= 4
        assert len(bvh._retired) == retires_after_two
    finally:
        bvh.destroy()


def test_region_bvh_zero_numpy_static_gate():
    """Rev 10 static gate: gs_ipc/ipc/region_bvh.py must have zero NumPy references or imports."""
    src_path = Path(inspect.getsourcefile(region_bvh_module))
    source = src_path.read_text(encoding="utf-8")
    forbidden_patterns = (
        r"\bnumpy\b",
        r"\bnp\.",
        r"\bqd_to_numpy\b",
        r"\bfrom_numpy\b",
        r"\btensor_to_array\b",
        r"\bhasattr\b",
        r"\bexcept\s+Exception\b",
    )
    for pattern in forbidden_patterns:
        matches = re.findall(pattern, source, flags=re.IGNORECASE if "numpy" in pattern else 0)
        assert not matches, f"Forbidden pattern {pattern!r} matched in {src_path}: {matches}"
    assert "np" not in vars(region_bvh_module)
    assert "numpy" not in vars(region_bvh_module)


def test_region_bvh_inference_mode_stage_and_commit():
    """Rev 10 inference-mode safety: stage_layout + commit_staged_layout inside inference_mode never leave inference tensors."""
    bvh = RegionBVH(max_trees=2, max_leaves=1, max_hits=16, max_root_pairs=1)
    try:
        with torch.inference_mode():
            leaf_counts = torch.tensor([0, 4, 3], dtype=gs.tc_int, device=gs.device)
            pair_env = torch.tensor([0, 1], dtype=gs.tc_int, device=gs.device)
            pair_a = torch.tensor([1, 2], dtype=gs.tc_int, device=gs.device)
            pair_b = torch.tensor([1, 2], dtype=gs.tc_int, device=gs.device)
            pair_same = torch.tensor([True, True], dtype=gs.tc_bool, device=gs.device)
            assert leaf_counts.is_inference()

            staged = bvh.stage_layout(leaf_counts, pair_env, pair_a, pair_b, pair_same)
            for tensor in (
                staged.spans.leaf_begin,
                staged.spans.leaf_count,
                staged.spans.node_begin,
                staged.spans.root,
                staged.spans.leaves_tree_idx,
                staged.spans.leaf_counts_raw,
                staged.root_pairs.pair_env,
                staged.root_pairs.pair_tree_a,
                staged.root_pairs.pair_tree_b,
                staged.root_pairs.pair_same_tree,
            ):
                assert tensor.device == gs.device
                assert not tensor.is_inference()

            bvh.commit_staged_layout(staged)
            assert bvh.read_query_counts() == (0, 0, 0)

        # Subsequent normal-mode updates must not raise RuntimeError on cached Quadrants torch views
        normal_counts = torch.tensor([2, 1, 5], dtype=gs.tc_int, device=gs.device)
        spans = bvh.set_tree_spans(normal_counts)
        for tensor in spans:
            assert tensor.device == gs.device
            assert not tensor.is_inference()
        assert spans.leaf_begin.tolist() == [0, 2, 3]
        assert spans.leaf_count.tolist() == [2, 1, 5]
        assert spans.node_begin.tolist() == [0, 3, 4]
        assert spans.root.tolist() == [0, 0, 0]

        normal_env = torch.tensor([0], dtype=gs.tc_int, device=gs.device)
        normal_a = torch.tensor([0], dtype=gs.tc_int, device=gs.device)
        normal_b = torch.tensor([2], dtype=gs.tc_int, device=gs.device)
        normal_same = torch.tensor([False], dtype=gs.tc_bool, device=gs.device)
        staged2 = bvh.stage_layout(normal_counts, normal_env, normal_a, normal_b, normal_same)
        bvh.commit_staged_layout(staged2)
        assert int(qd_to_torch(bvh.root_pairs.n_root_pairs, copy=False).item()) == 1
        assert int(qd_to_torch(bvh.build.n_keys, copy=False).item()) == 8
        assert bvh.read_query_counts() == (0, 0, 0)
    finally:
        bvh.destroy()


def test_region_bvh_validation_oom_rollback_and_zero_alloc_commit():
    """Rev 10 device validation, persistent-OOM rollback on stage_layout, and zero-alloc commit_staged_layout."""
    bvh = RegionBVH(max_trees=2, max_leaves=4, max_hits=16, max_root_pairs=2)
    try:
        # Reject non-tensors, bad dims, negative counts, non-int/non-bool dtypes, mismatched lengths, wrong device
        with pytest.raises(gs.GenesisException):
            bvh.prepare_tree_spans([1, 2])
        with pytest.raises(gs.GenesisException):
            bvh.prepare_tree_spans(np.array([1, 2], dtype=gs.np_int))
        with pytest.raises(gs.GenesisException):
            bvh.prepare_tree_spans(torch.tensor([[1, 2]], dtype=gs.tc_int, device=gs.device))
        with pytest.raises(gs.GenesisException):
            bvh.prepare_tree_spans(torch.tensor([1, -1], dtype=gs.tc_int, device=gs.device))
        with pytest.raises(gs.GenesisException):
            bvh.prepare_tree_spans(torch.tensor([1.0, 2.0], dtype=gs.tc_float, device=gs.device))
        with pytest.raises(gs.GenesisException):
            bvh.prepare_tree_spans(torch.tensor([True, False], dtype=gs.tc_bool, device=gs.device))
        if gs.device.type != "cpu":
            with pytest.raises(gs.GenesisException):
                bvh.prepare_tree_spans(torch.tensor([1, 2], dtype=gs.tc_int, device="cpu"))

        good_i = torch.tensor([0, 1], dtype=gs.tc_int, device=gs.device)
        good_b = torch.tensor([False, True], dtype=gs.tc_bool, device=gs.device)
        with pytest.raises(gs.GenesisException):
            bvh.prepare_root_pairs(good_i, good_i[:1], good_i, good_b)
        with pytest.raises(gs.GenesisException):
            bvh.prepare_root_pairs(good_i, good_i, good_i, good_i)

        # Accept int64 device tensors and empty (0-tree / 0-pair) inputs
        spans_empty = bvh.set_tree_spans(torch.empty((0,), dtype=gs.tc_int, device=gs.device))
        assert spans_empty.leaf_begin.shape == (0,) and spans_empty.leaf_begin.device == gs.device
        set_root_pairs(bvh, [])
        assert int(qd_to_torch(bvh.root_pairs.n_root_pairs, copy=False).item()) == 0

        # Establish known live state with int64 inputs
        bvh.set_tree_spans(torch.tensor([1, 3], dtype=torch.int64, device=gs.device))
        bvh.set_root_pairs(
            torch.tensor([0], dtype=torch.int64, device=gs.device),
            torch.tensor([0], dtype=torch.int64, device=gs.device),
            torch.tensor([1], dtype=torch.int64, device=gs.device),
            torch.tensor([False], dtype=gs.tc_bool, device=gs.device),
        )
        assert bvh.max_trees == 2 and bvh.max_leaves == 4

        # Simulate OOM during padded tensor staging inside stage_layout -> live BVH untouched, pools cached as standby
        class FailOnFull(TorchDispatchMode):
            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                if func is torch.ops.aten.full.default:
                    raise MemoryError("simulated staging OOM")
                return func(*args, **(kwargs or {}))

        grow_counts = torch.tensor([2, 8, 6], dtype=gs.tc_int, device=gs.device)
        grow_env = torch.tensor([0, 0, 1], dtype=gs.tc_int, device=gs.device)
        grow_a = torch.tensor([0, 1, 2], dtype=gs.tc_int, device=gs.device)
        grow_b = torch.tensor([1, 2, 2], dtype=gs.tc_int, device=gs.device)
        grow_same = torch.tensor([False, False, True], dtype=gs.tc_bool, device=gs.device)

        with pytest.raises(MemoryError):
            with FailOnFull():
                bvh.stage_layout(grow_counts, grow_env, grow_a, grow_b, grow_same)

        assert bvh.max_trees == 2 and bvh.max_leaves == 4
        assert qd_to_torch(bvh.spans.leaf_count, copy=False).tolist() == [1, 3]
        assert int(qd_to_torch(bvh.root_pairs.n_root_pairs, copy=False).item()) == 1
        assert bvh._standby_pools is not None and bvh._standby_root_pairs is not None

        # Retry succeeds, adopts standby buffers, and commits with zero allocating torch ops
        staged = bvh.stage_layout(grow_counts, grow_env, grow_a, grow_b, grow_same)
        assert staged.pools_from_standby and staged.rp_from_standby

        commit_ops = []

        class RecordOps(TorchDispatchMode):
            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                commit_ops.append(str(func))
                return func(*args, **(kwargs or {}))

        with RecordOps():
            bvh.commit_staged_layout(staged)

        assert all(op in ("aten.copy_.default", "aten.slice.Tensor") for op in commit_ops), (
            f"Unexpected torch ops during commit_staged_layout: {commit_ops}"
        )
        assert bvh.max_trees >= 3 and bvh.max_leaves >= 16
        assert qd_to_torch(bvh.spans.leaf_count, copy=False)[:3].tolist() == [2, 8, 6]
        assert int(qd_to_torch(bvh.root_pairs.n_root_pairs, copy=False).item()) == 3
    finally:
        bvh.destroy()
