import inspect
import math
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

import genesis as gs
from genesis.utils.misc import qd_from_torch, qd_to_numpy, qd_to_torch
from gs_ipc.ipc import dop_bvh as dop_bvh_module
from gs_ipc.ipc.dop_bvh import (
    REGION_GAP_COMBINE,
    RegionBVH,
    kernel_build_region_bvh,
    kernel_query_region_bvh,
    kernel_refit_region_bvh,
)

from .utils.assertions import assert_equal

DOP_DIRS = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1], [1, 1, -1], [1, -1, 1], [1, -1, -1]], dtype=np.float64)
DOP_NORMS = np.linalg.norm(DOP_DIRS, axis=-1)
MIXED_COUNTS = (0, 1, 2, 7, 64, 300)


def ti(vals, dtype=None):
    return torch.tensor(vals, dtype=gs.tc_int if dtype is None else dtype, device=gs.device)


def make_leaves(rng, n_leaves, radius_range=(0.03, 0.08), gap_max=0.01):
    proj = rng.uniform(0.0, 1.0, (n_leaves, 3)) @ DOP_DIRS.T
    hw = rng.uniform(*radius_range, n_leaves)[:, None] * DOP_NORMS
    gaps = rng.uniform(0.0, gap_max, n_leaves).astype(gs.np_float)
    tags = rng.choice([-1, 0, 0, 1, 2, 3], n_leaves).astype(gs.np_int)
    return (proj - hw).astype(np.float32), (proj + hw).astype(np.float32), gaps, tags


def write_leaves(bvh, trees_leaves):
    spans = bvh.set_tree_spans(ti([len(lv[0]) for lv in trees_leaves]))
    assert all(isinstance(t, torch.Tensor) and t.device == gs.device for t in spans)
    n, d = bvh.max_leaves, gs.device
    bufs = [
        torch.zeros(s, dtype=dt, device=d)
        for s, dt in (((n, 7), torch.float32), ((n, 7), torch.float32), (n, gs.tc_float), (n, gs.tc_int))
    ]
    for i_t, lv in enumerate(trees_leaves):
        beg, cnt = int(spans[0][i_t].item()), len(lv[2])
        if cnt > 0:
            for buf, arr in zip(bufs, lv):
                buf[beg : beg + cnt] = torch.as_tensor(arr, dtype=buf.dtype, device=d)
    for dst, src in zip((bvh.leaves.lower, bvh.leaves.upper, bvh.leaves.gap, bvh.leaves.tag), bufs):
        qd_from_torch(dst, src)
    return spans


def round_up_f32(val):
    r = val.astype(np.float32)
    return np.where(r.astype(np.float64) < val, np.nextafter(r, np.float32(np.inf)), r)


def brute_force_hits(trees_leaves, root_pairs, is_symmetric, gap_combine):
    hits = Counter()
    for env, ta, tb in root_pairs:
        lo_a, hi_a, ga, tag_a = trees_leaves[ta]
        lo_b, hi_b, gb, tag_b = trees_leaves[tb]
        gap = (
            ga[:, None] + gb[None, :] if gap_combine == REGION_GAP_COMBINE.SUM else np.maximum(ga[:, None], gb[None, :])
        )
        g_ax, g_dg = round_up_f32(gap)[..., None], round_up_f32(gap * math.sqrt(3.0))[..., None]
        gaps = np.concatenate([np.repeat(g_ax, 3, axis=-1), np.repeat(g_dg, 4, axis=-1)], axis=-1)
        apart = ((lo_b[None] - hi_a[:, None]) >= gaps).any(-1) | ((lo_a[:, None] - hi_b[None]) >= gaps).any(-1)
        pairs = np.argwhere(~apart & ~((tag_a[:, None] > 0) & (tag_a[:, None] == tag_b[None, :])))
        if is_symmetric and ta == tb:
            pairs = pairs[pairs[:, 0] <= pairs[:, 1]]
        hits.update((env, ta, pa, tb, pb) for pa, pb in pairs.tolist())
    return hits


def query_complete(bvh, is_symmetric, max_replays=32):
    replays = 0
    kernel_query_region_bvh(bvh.dynamic, bvh.config, is_symmetric)
    while bvh.grow_after_query():
        replays += 1
        assert replays < max_replays
        kernel_query_region_bvh(bvh.dynamic, bvh.config, is_symmetric)
    n_hits, n_ovf, _ = bvh.read_query_counts()
    assert n_ovf == 0
    return Counter(map(tuple, qd_to_numpy(bvh.hits.hits_idx)[:n_hits].tolist())), replays


def mixed_root_pairs(n_trees):
    return [(k % 3, ta, tb) for k, (ta, tb) in enumerate((a, b) for a in range(n_trees) for b in range(n_trees))]


def check_trees(bvh, trees_leaves):
    tr = bvh.tree
    lb, nb, roots = (qd_to_numpy(a) for a in (bvh.spans.leaf_begin, bvh.spans.node_begin, bvh.spans.root))
    left, right, parent = (qd_to_numpy(a) for a in (tr.nodes_left_idx, tr.nodes_right_idx, tr.nodes_parent_idx))
    n_lo, n_hi, n_gap, n_tag = (
        qd_to_numpy(a) for a in (tr.nodes_lower, tr.nodes_upper, tr.nodes_max_gap, tr.nodes_tag)
    )
    for i_t, (l_lo, l_hi, l_gap, l_tag) in enumerate(trees_leaves):
        n_l = len(l_gap)
        assert roots[i_t] == (0 if n_l > 0 else -1)
        if n_l == 0:
            continue
        assert lb[i_t] == sum(len(x[2]) for x in trees_leaves[:i_t])
        n0, pending, order, below = nb[i_t], [(0, -1)], [], {}
        while pending:
            u, p = pending.pop()
            assert parent[n0 + u] == p
            order.append(u)
            if left[n0 + u] < 0:
                assert u >= n_l - 1
            else:
                assert u < n_l - 1
                pending.extend(((left[n0 + u], u), (right[n0 + u], u)))
        assert sorted(order) == list(range(2 * n_l - 1))
        for u in reversed(order):
            below[u] = [right[n0 + u]] if left[n0 + u] < 0 else below[left[n0 + u]] + below[right[n0 + u]]
        assert sorted(below[0]) == list(range(n_l))
        for u, prims in below.items():
            idx = np.array(prims)
            tags = l_tag[idx]
            assert (n_lo[n0 + u] <= l_lo[idx].min(0)).all() and (n_hi[n0 + u] >= l_hi[idx].max(0)).all()
            assert n_gap[n0 + u] == l_gap[idx].max() and n_tag[n0 + u] == (tags[0] if (tags == tags[0]).all() else -1)


def test_build_mixed_partial_and_empty():
    rng = np.random.default_rng(0)
    counts = (*MIXED_COUNTS, 3, 0)
    trees_leaves = [make_leaves(rng, n) for n in counts]
    bvh = RegionBVH(max_trees=2, max_leaves=4, max_hits=16)
    try:
        e0 = torch.empty((0,), dtype=gs.tc_int, device=gs.device)
        e3 = torch.empty((0, 3), dtype=gs.tc_int, device=gs.device)
        for empty_c, empty_rp in ((e0, e3), (ti([0, 0, 0]), ti([[0, 0, 1], [0, 2, 2]]))):
            bvh.set_tree_spans(empty_c)
            bvh.set_root_pairs(empty_rp)
            kernel_build_region_bvh(bvh.dynamic, bvh.config)
            kernel_query_region_bvh(bvh.dynamic, bvh.config, True)
            assert bvh.read_query_counts()[:2] == (0, 0)

        write_leaves(bvh, trees_leaves)
        kernel_build_region_bvh(bvh.dynamic, bvh.config)
        check_trees(bvh, trees_leaves)

        i_moved = counts.index(64)
        lo_orig = qd_to_numpy(bvh.tree.nodes_lower)
        trees_leaves[i_moved] = make_leaves(rng, 64)
        spans = write_leaves(bvh, trees_leaves)
        kernel_build_region_bvh(bvh.dynamic, bvh.config, ti([i_moved]), 1)
        check_trees(bvh, trees_leaves)
        lo_new, n0 = qd_to_numpy(bvh.tree.nodes_lower), int(spans[2][i_moved].item())
        assert_equal(lo_new[:n0], lo_orig[:n0])
        assert_equal(lo_new[n0 + 2 * 64 - 1 :], lo_orig[n0 + 2 * 64 - 1 :])
    finally:
        bvh.destroy()


@pytest.mark.parametrize("gap_combine", [REGION_GAP_COMBINE.SUM, REGION_GAP_COMBINE.MAX])
@pytest.mark.parametrize("is_symmetric", [True, False])
def test_query_brute_force_parity_and_tag_culling(gap_combine, is_symmetric):
    rng = np.random.default_rng(1)
    trees_leaves = [make_leaves(rng, n) for n in MIXED_COUNTS]
    bvh = RegionBVH(len(trees_leaves), sum(MIXED_COUNTS), 1 << 16, gap_combine=gap_combine)
    try:
        write_leaves(bvh, trees_leaves)
        kernel_build_region_bvh(bvh.dynamic, bvh.config)
        rp = mixed_root_pairs(len(trees_leaves))
        bvh.set_root_pairs(ti(rp))
        hits, _ = query_complete(bvh, is_symmetric)
        expected = brute_force_hits(trees_leaves, rp, is_symmetric, gap_combine)
        assert sum(expected.values()) > 500 and max(hits.values()) == 1 and hits == expected
    finally:
        bvh.destroy()


@pytest.mark.parametrize("is_symmetric", [True, False])
def test_query_stack_spill(is_symmetric):
    rng = np.random.default_rng(2)
    counts = (1, 7, 64, 150)
    trees_leaves = [make_leaves(rng, n, radius_range=(0.05, 0.1)) for n in counts]
    bvh = RegionBVH(4, sum(counts), 1 << 16, min_pairs_descend=1, max_frontier_pairs=1 << 14, stack_size=1)
    try:
        write_leaves(bvh, trees_leaves)
        kernel_build_region_bvh(bvh.dynamic, bvh.config)
        rp = mixed_root_pairs(len(trees_leaves))
        bvh.set_root_pairs(ti(rp))
        hits, _ = query_complete(bvh, is_symmetric)
        assert hits == brute_force_hits(trees_leaves, rp, is_symmetric, REGION_GAP_COMBINE.SUM)
    finally:
        bvh.destroy()


def test_refit_preserves_topology_and_parity():
    rng = np.random.default_rng(3)
    trees_leaves = [make_leaves(rng, n) for n in MIXED_COUNTS]
    bvh = RegionBVH(len(trees_leaves), sum(MIXED_COUNTS), 1 << 16)
    try:
        write_leaves(bvh, trees_leaves)
        kernel_build_region_bvh(bvh.dynamic, bvh.config)
        topo_arrs = (bvh.tree.nodes_left_idx, bvh.tree.nodes_right_idx, bvh.tree.nodes_parent_idx, bvh.tree.leaves_idx)
        topo = tuple(qd_to_numpy(a) for a in topo_arrs)
        moved = []
        for lo, hi, _, _ in trees_leaves:
            n = len(lo)
            off = (rng.uniform(-0.2, 0.2, (n, 3)) @ DOP_DIRS.T).astype(np.float32)
            g, t = rng.uniform(0.0, 0.02, n).astype(gs.np_float), rng.choice([-1, 0, 1, 2], n).astype(gs.np_int)
            moved.append((lo + off, hi + off, g, t))
        write_leaves(bvh, moved)
        kernel_refit_region_bvh(bvh.dynamic, bvh.config)
        for cur, orig in zip(topo_arrs, topo):
            assert_equal(qd_to_numpy(cur), orig)
        check_trees(bvh, moved)
        rp = mixed_root_pairs(len(trees_leaves))
        bvh.set_root_pairs(ti(rp))
        hits, _ = query_complete(bvh, True)
        assert hits == brute_force_hits(moved, rp, True, REGION_GAP_COMBINE.SUM)
    finally:
        bvh.destroy()


def test_hits_and_frontier_overflow_growth_replay():
    n = 120
    lo, hi = np.full((n, 7), -0.01, dtype=np.float32), np.full((n, 7), 0.01, dtype=np.float32)
    lv = (lo, hi, np.zeros(n, dtype=gs.np_float), np.zeros(n, dtype=gs.np_int))
    bvh = RegionBVH(2, 2 * n, max_hits=4, min_pairs_descend=8, max_frontier_pairs=8)
    try:
        write_leaves(bvh, [lv, lv])
        kernel_build_region_bvh(bvh.dynamic, bvh.config)
        rp = [(0, 0, 0), (0, 0, 1), (0, 1, 1)]
        bvh.set_root_pairs(ti(rp))
        kernel_query_region_bvh(bvh.dynamic, bvh.config, True)
        _, n_ovf, n_max = bvh.read_query_counts()
        assert n_ovf > 0 and n_max > 8
        hits, replays = query_complete(bvh, True)
        assert replays >= 1 and sum(hits.values()) == 2 * n * (n + 1) // 2 + n * n
        assert hits == brute_force_hits([lv, lv], rp, True, REGION_GAP_COMBINE.SUM)
    finally:
        bvh.destroy()


def test_stage_commit_zero_alloc_abort_standby_and_inference_mode():
    bvh = RegionBVH(max_trees=2, max_leaves=2, max_hits=16, max_root_pairs=1)
    try:
        wide = torch.zeros(12, dtype=gs.tc_int, device=gs.device)
        wide[0] = 4
        deep, rp_grow = ti([4, 4, 4, 4]), ti([[0, 0, 1], [0, 1, 1]])
        for _ in range(8):
            bvh.stage_layout(deep, rp_grow)
            bvh.abort_staged()
            assert bvh.max_leaves == 2 and len(bvh._retired) == 0
        for step in range(10):
            bvh.stage_layout(wide if step % 2 == 0 else deep, rp_grow)
            bvh.abort_staged()
        assert len(bvh._retired) <= 4

        bvh.set_tree_spans(ti([1, 1], torch.int64))
        bvh.set_root_pairs(ti([[0, 0, 1]], torch.int64))

        class HookMode(TorchDispatchMode):
            def __init__(self, fail_op=None):
                self.fail_op, self.ops = fail_op, []

            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                if func is self.fail_op:
                    raise MemoryError("oom")
                self.ops.append(str(func))
                return func(*args, **(kwargs or {}))

        with pytest.raises(MemoryError), HookMode(torch.ops.aten.full.default):
            bvh.stage_layout(deep, rp_grow)
        assert bvh.max_leaves == 2 and qd_to_torch(bvh.spans.leaf_count, copy=False).tolist() == [1, 1]

        bvh.stage_layout(deep, rp_grow)
        with (rec := HookMode()):
            spans = bvh.commit_staged()
        assert rec.ops == [] and bvh.max_leaves >= 16 and spans[1].tolist() == [4, 4, 4, 4]

        bvh.stage_layout(ti([2, 3, 1, 2]), rp_grow)
        with (rec2 := HookMode()):
            bvh.commit_staged()
        assert all(op == "aten.copy_.default" for op in rec2.ops)

        with torch.inference_mode():
            inf_c, inf_rp = ti([1, 2], torch.uint8), ti([[0, 0, 1]], torch.int16)
            bvh.stage_layout(inf_c, inf_rp)
            out = bvh.commit_staged()
            assert inf_c.is_inference() and all(not t.is_inference() and t.device == gs.device for t in out)
            assert bvh.read_query_counts() == (0, 0, 0)
        bvh.set_tree_spans(ti([2, 1], torch.int8))
        bad_inputs = ([1, 2], np.array([1, 2], dtype=gs.np_int), ti([-1]), ti([1 << 32], torch.int64))
        bad_dtypes = (ti([1.0], gs.tc_float), ti([True], torch.bool), ti([1 + 2j], torch.complex64))
        for bad in (*bad_inputs, *bad_dtypes):
            with pytest.raises(gs.GenesisException):
                bvh.set_tree_spans(bad)
    finally:
        bvh.destroy()


def test_oob_root_pairs_and_active_tree_count_validation():
    bvh = RegionBVH()
    try:
        bvh.set_tree_spans(ti([1]))
        bad_rps = (ti([[0, 0, 1234567]]), ti([[0, 1, 0]]), ti([[0, -1, 0]]), ti([[0, 0, 1]], torch.int64))
        for inf in (False, True):
            with torch.inference_mode(inf):
                for bad_rp in bad_rps:
                    with pytest.raises(ValueError):
                        bvh.set_root_pairs(bad_rp)
                    with pytest.raises(ValueError):
                        bvh.stage_layout(ti([1]), bad_rp)

        bvh.set_tree_spans(ti([1, 1]))
        bvh.set_root_pairs(ti([[0, 0, 1]]))
        bvh.set_tree_spans(ti([1]))
        kernel_build_region_bvh(bvh.dynamic, bvh.config)
        kernel_query_region_bvh(bvh.dynamic, bvh.config, True)
        assert qd_to_torch(bvh.root_pairs.n_pairs, copy=False).item() == 0 and bvh.read_query_counts()[:2] == (0, 0)

        act1 = ti([0])
        for fn in (kernel_build_region_bvh, kernel_refit_region_bvh):
            for bad_args in ((act1, 2), (act1, -1), (act1, True), (act1, 1.0), (None, 1)):
                with pytest.raises(ValueError):
                    fn(bvh.dynamic, bvh.config, *bad_args)
    finally:
        bvh.destroy()


def test_dop_bvh_hygiene_and_no_shadow_file():
    src_path = Path(inspect.getsourcefile(dop_bvh_module))
    assert not (src_path.parent / "region_bvh.py").exists()
    src = src_path.read_text(encoding="utf-8")
    assert src.isascii()
    pat = r"\b(?:numpy|qd_to_numpy|from_numpy|tensor_to_array|hasattr)\b|\bnp\.|\bexcept\s+Exception\b"
    assert not re.findall(pat, src), f"Forbidden pattern found in {src_path}"
