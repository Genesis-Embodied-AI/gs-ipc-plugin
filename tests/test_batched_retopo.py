import ast
import pathlib
import re
import sys
from collections.abc import Sequence

import numpy as np
import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

import trimesh

import genesis as gs
from genesis.utils.misc import qd_to_torch
import gs_ipc
from gs_ipc import TRI, VERT, Adhesion, BatchTopoManager, ContactTabular, CooMatrix, EntityTopology, IPCCloth
from gs_ipc import IPCCouplerOptions, IPCElastic, IPCRigid, TopoManager, TopoTransform
from gs_ipc.coupler import IPCScopedRenderContext

from .utils.assertions import assert_allclose


def _i32(d, dev=None) -> torch.Tensor:
    return torch.tensor(d, dtype=gs.tc_int, device=gs.device if dev is None else dev)


def _f(d, dev=None) -> torch.Tensor:
    return torch.tensor(d, dtype=gs.tc_float, device=gs.device if dev is None else dev)


def _ar(n: int) -> torch.Tensor:
    return torch.arange(n, dtype=gs.tc_int, device=gs.device)


class _DLPackWrap:
    def __init__(self, t: torch.Tensor, ov: tuple[int, int] | None = None) -> None:
        self._t, self._ov = t, ov

    def __dlpack__(self, stream=None):
        return self._t.__dlpack__(stream=stream)

    def __dlpack_device__(self):
        return self._t.__dlpack_device__() if self._ov is None else self._ov


class _DispatchHook(TorchDispatchMode):
    def __init__(self, on_op):
        self._on_op = on_op

    def __torch_dispatch__(self, fn, types, args=(), kwargs=None):
        self._on_op(fn)
        return fn(*args, **(kwargs or {}))


def _coo(r, c, v, nr: int, nc: int, cap: int | None = None) -> CooMatrix:
    k = len(r)
    n = k if cap is None else cap
    rb = torch.full((n,), -1, dtype=gs.tc_int, device=gs.device)
    cb = torch.full((n,), -1, dtype=gs.tc_int, device=gs.device)
    vb = torch.full((n,), -99.0, dtype=gs.tc_float, device=gs.device)
    if k > 0:
        rb[:k], cb[:k], vb[:k] = _i32(r), _i32(c), _f(v)
    return CooMatrix(rb, cb, vb, _i32(k), _i32(nr), _i32(nc))


def _coo_t(r: torch.Tensor, c: torch.Tensor, v: torch.Tensor, nr: int, nc: int) -> CooMatrix:
    return CooMatrix(r.contiguous(), c.contiguous(), v.contiguous(), _i32(len(r)), _i32(nr), _i32(nc))


def _tf(wv: CooMatrix, wt: CooMatrix, tris: torch.Tensor) -> TopoTransform:
    return TopoTransform().register(VERT, wv).register(TRI, wt, tris)


def _id_coo(n: int) -> CooMatrix:
    return _coo(list(range(n)), list(range(n)), [1.0] * n, n, n)


def _id_tf(t: EntityTopology) -> TopoTransform:
    return _tf(_id_coo(t.n_verts), _id_coo(t.n_tris), t.tris.clone())


def _del_tf(t: EntityTopology, keep: torch.Tensor) -> TopoTransform:
    ki = torch.nonzero(keep.to(gs.device, dtype=torch.bool), as_tuple=False).reshape(-1).to(gs.tc_int)
    nt = int(ki.shape[0])
    if nt == 0:
        et = torch.empty((0, 3), dtype=gs.tc_int, device=gs.device)
        return _tf(_coo([], [], [], 0, t.n_verts), _coo([], [], [], 0, t.n_tris), et)
    kept = t.tris.to(gs.device, dtype=gs.tc_int)[ki.to(torch.int64)]
    used = torch.unique(kept, sorted=True).to(gs.tc_int)
    nv = int(used.shape[0])
    rm = torch.full((t.n_verts,), -1, dtype=gs.tc_int, device=gs.device)
    rm[used.to(torch.int64)] = _ar(nv)
    o = lambda n: torch.ones((n,), dtype=gs.tc_float, device=gs.device)  # noqa: E731
    wv, wt = _coo_t(_ar(nv), used, o(nv), nv, t.n_verts), _coo_t(_ar(nt), ki, o(nt), nt, t.n_tris)
    return _tf(wv, wt, rm[kept.to(torch.int64)].contiguous())


def _split_tf(t: EntityTopology, idx: int = 0) -> TopoTransform:
    nv, nt = t.n_verts, t.n_tris
    v0, v1, v2 = (int(v) for v in t.tris[idx].tolist())
    wv = _coo(list(range(nv)) + [nv] * 3, list(range(nv)) + sorted([v0, v1, v2]), [1.0] * nv + [1 / 3] * 3, nv + 1, nv)
    oth, old = [k for k in range(nt) if k != idx], t.tris.tolist()
    ntris = [old[k] for k in oth] + [[v0, v1, nv], [v1, v2, nv], [v2, v0, nv]]
    wt = _coo(list(range(len(ntris))), oth + [idx] * 3, [1.0] * len(oth) + [1 / 3] * 3, len(ntris), nt)
    return _tf(wv, wt, _i32(ntris))


def _concat_tf(tfs: Sequence[TopoTransform]) -> TopoTransform:
    vr, vc, vv, tr_, tc, tv, tp = [], [], [], [], [], [], []
    vro = vco = tro = tco = 0
    for tf in tfs:
        wv, wt = tf.matrix(VERT), tf.matrix(TRI)
        vnnz, vnr, vnc = torch.stack((wv.nnz, wv.n_rows, wv.n_cols)).tolist()
        tnnz, tnr, tnc = torch.stack((wt.nnz, wt.n_rows, wt.n_cols)).tolist()
        if vnnz:
            vr.append(wv.row[:vnnz] + vro)
            vc.append(wv.col[:vnnz] + vco)
            vv.append(wv.val[:vnnz])
        if tnnz:
            tr_.append(wt.row[:tnnz] + tro)
            tc.append(wt.col[:tnnz] + tco)
            tv.append(wt.val[:tnnz])
        if tnr:
            c = tf.connectivity(TRI)
            assert c is not None
            tp.append((c[:tnr] if c.ndim == 2 else c[: 3 * tnr].reshape(tnr, 3)) + vro)
        vro, vco, tro, tco = vro + vnr, vco + vnc, tro + tnr, tco + tnc
    cat = lambda xs, dt: torch.cat(xs) if xs else torch.empty((0,), dtype=dt, device=gs.device)  # noqa: E731
    gt = torch.cat(tp, 0) if tp else torch.empty((0, 3), dtype=gs.tc_int, device=gs.device)
    g_wv = _coo_t(cat(vr, gs.tc_int), cat(vc, gs.tc_int), cat(vv, gs.tc_float), vro, vco)
    g_wt = _coo_t(cat(tr_, gs.tc_int), cat(tc, gs.tc_int), cat(tv, gs.tc_float), tro, tco)
    return _tf(g_wv, g_wt, gt.contiguous())


def _grid(path, nx: int, ny: int, sx: float, sy: float, *, hole: bool = False) -> str:
    xs, ys = np.linspace(-0.5 * sx, 0.5 * sx, nx), np.linspace(-0.5 * sy, 0.5 * sy, ny)
    verts = np.array([[x, y, 0.0] for y in ys for x in xs], dtype=np.float64)
    quads = [(j * nx + i) for j in range(ny - 1) for i in range(nx - 1) if not (hole and i == 1 and j == 1)]
    faces = [[v, v + 1, v + nx + 1] for v in quads] + [[v, v + nx + 1, v + nx] for v in quads]
    trimesh.Trimesh(vertices=verts, faces=np.array(faces, dtype=np.int64)).export(str(path))
    return str(path)


def _scene(vis: bool, *, kappa: float | None = 1e4, d_hat: float = 1e-3, ic: bool = True, tab=None, plane: bool = True):
    kw = {"d_hat": d_hat, "intersection_check": ic}
    if tab is not None:
        kw["contact_tabular"] = tab
    elif kappa is not None:
        kw["kappa"] = kappa
    sc = gs.Scene(
        sim_options=gs.options.SimOptions(dt=1e-2, gravity=(0.0, 0.0, -9.81)),
        coupler_options=IPCCouplerOptions(**kw),
        show_viewer=vis,
    )
    if plane:
        sc.add_entity(morph=gs.morphs.Plane())
    return sc


def _cloth(sc, mesh: str, pos=(0.0, 0.0, 0.25), euler=(0.0, 0.0, 0.0), **mat_kw):
    mat_kw.setdefault("mutable_topology", True)
    return sc.add_entity(morph=gs.morphs.Mesh(pos=pos, euler=euler, file=mesh), material=IPCCloth(**mat_kw))


def _box(sc, pos, size, *, fixed: bool = False, mat=None):
    return sc.add_entity(morph=gs.morphs.Box(pos=pos, size=size, fixed=fixed), material=mat)


def _in_stack(name: str) -> bool:
    f = sys._getframe(1)
    while f is not None:
        if f.f_code.co_name == name:
            return True
        f = f.f_back
    return False


def _expect(exc, fn, match: str | None = None) -> None:
    with pytest.raises(exc, match=match):
        fn()


@pytest.mark.no_init
def test_workspace_static_zero_numpy_shadow_and_hygiene_gates():
    root = pathlib.Path(__file__).resolve().parents[1]
    np_pat = re.compile(r"\bnumpy\b|\bnp\.|\bqd_to_numpy\b|\bfrom_numpy\b|\btensor_to_array\b")
    bad_pat = re.compile(r"\bhasattr\b|\bexcept\b[^\n:]*\b(?:Base)?Exception\b")

    shadows = "gs_ipc/ipc/region_bvh.py gs_ipc/coupler/fem_cow.py gs_ipc/coupler/contact_cow.py gs_ipc/coupler/adhesion_cow.py"
    for s in shadows.split():
        assert not (root / s).exists(), f"Shadow file must not exist: {s}"

    zero_np = (
        "gs_ipc/topo/__init__.py gs_ipc/topo/transform.py gs_ipc/topo/storage.py gs_ipc/topo/registry.py "
        "gs_ipc/topo/manager.py gs_ipc/ipc/dop_bvh.py gs_ipc/coupler/fem_topo_state.py "
        "gs_ipc/coupler/contact_topo_state.py gs_ipc/coupler/render_context.py"
    ).split()
    for rel in zero_np:
        src = (root / rel).read_text(encoding="utf-8")
        assert np_pat.search(src) is None, f"NumPy in {rel}"
        for n in ast.walk(ast.parse(src, filename=rel)):
            assert not (isinstance(n, ast.Import) and any(a.name == "numpy" for a in n.names))
            assert not (isinstance(n, ast.ImportFrom) and n.module == "numpy")

    c_src = (root / "gs_ipc/coupler/coupler.py").read_text(encoding="utf-8")
    c_lines = c_src.splitlines()
    rt = set(
        "_absorb_external_geometry_mask _sync_fem_render_visibility _sync_fem_skip_post_coupling "
        "_sync_pending_geometry_before_commit _clear_consumed_precommit_geometry _publish_topology_state "
        "_find_clean_intersections find_intersections _check_intersections preprocess couple reset".split()
    )
    found: set[str] = set()
    for n in ast.walk(ast.parse(c_src)):
        if isinstance(n, ast.ClassDef) and n.name == "IPCCoupler":
            for it in n.body:
                if isinstance(it, ast.FunctionDef) and it.name in rt:
                    found.add(it.name)
                    assert np_pat.search("\n".join(c_lines[it.lineno - 1 : it.end_lineno])) is None, it.name
    assert found == rt

    for p in (root / "gs_ipc").rglob("*.py"):
        src = p.read_text(encoding="utf-8")
        assert bad_pat.search(src) is None and all(ord(c) < 128 for c in src), str(p)

    gen = {"gs", "genesis", "scene", "sim", "fem_rc", "fem_solver", "rigid_solver"}
    for tp in (root / "tests").rglob("*.py"):
        for n in ast.walk(ast.parse(tp.read_text(encoding="utf-8"), filename=str(tp))):
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "setattr" and n.args:
                r = n.args[0]
                while isinstance(r, ast.Attribute):
                    r = r.value
                assert not (isinstance(r, ast.Name) and r.id in gen), f"{tp}:{n.lineno}"
                a0 = n.args[0]
                assert not (
                    isinstance(a0, ast.Constant) and isinstance(a0.value, str) and a0.value.startswith("genesis.")
                )

    exp = set(
        "VERT EDGE TRI TET CooMatrix TopoChannelRegistry TopoTransform EntityTopology TopoManager BatchTopoManager".split()
    )
    assert exp.issubset(set(gs_ipc.__all__))
    assert "TopologyManager" not in gs_ipc.__all__ and "TopologyManager" not in gs_ipc.topo.__all__
    assert "apply_csr_dense" not in gs_ipc.topo.__all__
    assert all(ord(c) < 128 for c in pathlib.Path(__file__).read_text(encoding="utf-8"))


def test_unbatched_topo_manager_and_multi_region_contract(show_viewer, tmp_path):
    mesh = _grid(tmp_path / "c3.obj", 3, 3, 0.20, 0.20)
    sc = _scene(show_viewer, plane=False)
    plane = sc.add_entity(morph=gs.morphs.Plane())
    cm1, cimm, cm2 = (
        _cloth(sc, mesh, (0.0, 0.0, 0.25)),
        _cloth(sc, mesh, (0.5, 0.0, 0.25), mutable_topology=False),
        _cloth(sc, mesh, (1.0, 0.0, 0.25)),
    )
    sc.build(n_envs=0)

    topo = sc.sim.coupler.topo
    assert isinstance(topo, TopoManager) and topo.channels() == (gs_ipc.VERT, gs_ipc.EDGE, gs_ipc.TRI, gs_ipc.TET)
    assert topo.mutable_regions() == (1, 2) and (topo.region_of(cm1), topo.region_of(cimm), topo.region_of(cm2)) == (
        1,
        0,
        2,
    )
    assert (topo.mutable_index(cm1), topo.mutable_index(cm2)) == (0, 1)
    _expect(ValueError, lambda: topo.mutable_index(cimm), "Geometry is immutable")
    _expect(ValueError, lambda: topo.region_of(plane))
    for fn in (lambda: topo.epoch(0), lambda: topo.is_mutated(0), lambda: topo.is_shared(cm1, 0)):
        _expect(TypeError, fn)

    topo.commit(None)
    topo.commit_regions([None, None])
    assert topo.version == 0 and topo.epoch() == 0 and not topo.is_mutated()

    t1, ti, t2 = topo.get_topology(cm1), topo.get_topology(cimm), topo.get_topology(cm2)
    s1, idi, id2 = _split_tf(t1), _id_tf(ti), _id_tf(t2)
    for bad in ({0: s1}, [s1], (s1,), (_i32([0]), [s1])):
        _expect(TypeError, lambda b=bad: topo.commit(b))
    for bad_r in ({0: s1}, [[s1], [None]], "ab", s1):
        _expect(TypeError, lambda b=bad_r: topo.commit_regions(b))
    _expect(ValueError, lambda: topo.commit_regions([s1]))

    topo.commit(_concat_tf([s1, idi, id2]))
    assert topo.version == 1 and topo.epoch() == 1 and topo.is_mutated()
    assert not topo.is_shared(cm1) and topo.is_shared(cimm) and topo.is_shared(cm2)
    assert (topo.get_topology(cm1).n_verts, topo.get_topology(cimm).n_verts, topo.get_topology(cm2).n_verts) == (
        10,
        9,
        9,
    )

    id1_now = _id_tf(topo.get_topology(cm1))
    _expect(
        ValueError,
        lambda: topo.commit(_concat_tf([id1_now, _split_tf(ti), id2])),
        "Immutable topology block permits only a shift",
    )
    gb = _concat_tf([id1_now, idi, id2])
    bt = gb.connectivity(TRI).clone()
    bt[0, 2] = 10
    _expect(ValueError, lambda: topo.commit(_tf(gb.matrix(VERT), gb.matrix(TRI), bt)), "crosses geometry ownership")
    nv_g = int(gb.matrix(VERT).n_rows.item())
    wvc = _coo(
        [0, 0] + list(range(1, nv_g)), [0, 10] + list(range(1, nv_g)), [0.5, 0.5] + [1.0] * (nv_g - 1), nv_g, nv_g
    )
    _expect(
        ValueError, lambda: topo.commit(_tf(wvc, gb.matrix(TRI), gb.connectivity(TRI))), "crosses geometry ownership"
    )

    p2, t2c = topo.get_positions(cm2), topo.get_topology(cm2)
    _expect(TypeError, lambda: topo.set_vertex_constraints(cm2, [0], p2[:1]))
    keep = (t2c.tris != 0).all(1)
    ki = torch.nonzero(keep, as_tuple=False).reshape(-1).to(gs.tc_int)
    wt0 = _coo_t(_ar(len(ki)), ki, torch.ones((len(ki),), dtype=gs.tc_float, device=gs.device), len(ki), t2c.n_tris)
    stranded = _tf(_id_coo(t2c.n_verts), wt0, t2c.tris[ki.to(torch.int64)])
    _expect(ValueError, lambda: topo.commit_regions([None, stranded]), "Stranded non-fixed vertex")
    topo.set_vertex_constraints(cm2, _i32([0]), p2[:1])
    _expect(ValueError, lambda: topo.commit_regions([None, stranded]), "belong to a triangle")
    topo.remove_vertex_constraints(cm2, _i32([0]))
    topo.commit_regions([None, _del_tf(t2c, keep)])
    assert topo.epoch() == 2 and topo.get_topology(cm2).n_tris == len(ki)
    sc.step()


def test_batched_topo_manager_contract_dlpack_and_slack_reuse(show_viewer, tmp_path):
    mesh = _grid(tmp_path / "c3b.obj", 3, 3, 0.20, 0.20)
    s1 = _scene(show_viewer)
    c1 = _cloth(s1, mesh)
    s1.build(n_envs=1)
    t1 = s1.sim.coupler.topo
    assert isinstance(t1, BatchTopoManager) and t1.num_envs == 1
    _expect(TypeError, lambda: t1.epoch())
    t1.commit(_i32([0]), [_split_tf(t1.get_topology(c1, 0))])
    assert t1.epoch(0) == 1 and t1.get_topology(c1, 0).n_verts == 10
    s1.step()

    sc = _scene(show_viewer)
    ca, cb = _cloth(sc, mesh, (0.0, 0.0, 0.25)), _cloth(sc, mesh, (0.5, 0.0, 0.25))
    sc.build(n_envs=2)
    topo = sc.sim.coupler.topo
    assert isinstance(topo, BatchTopoManager) and topo.num_envs == 2 and topo.mutable_regions() == (1, 2)
    topo.commit(_i32([]), [])
    topo.commit_regions(_i32([0]), [[None, None]])
    assert topo.version == 0

    tfa = _split_tf(topo.get_topology(ca, 0))
    bad_e = [
        [0],
        np.array([0], np.int32),
        torch.tensor([0], dtype=torch.int64, device=gs.device),
        _DLPackWrap(_i32([0]), (1, 0) if gs.device.type == "cuda" else (2, 0)),
    ]
    if gs.device.type == "cuda":
        bad_e.append(torch.tensor([0], dtype=gs.tc_int, device="cpu"))
    for be in bad_e:
        _expect(TypeError, lambda b=be: topo.commit_regions(b, [[tfa, None]]))
    for bv in (_i32([-1]), _i32([2]), _i32([0, 0])):
        _expect(
            ValueError,
            lambda b=bv: topo.commit_regions(b, [[None, None]] * len(b)),
            "Invalid or duplicate topology environment",
        )

    topo.commit_regions(_DLPackWrap(_i32([1])), [[tfa, None]])
    assert topo.epoch(1) == 1 and not topo.is_shared(ca, 1) and topo.is_shared(cb, 1)

    wv, wt = _coo([], [], [], 0, 0, cap=64), _coo([], [], [], 0, 0, cap=64)
    tbuf = torch.full((64, 3), -1, dtype=gs.tc_int, device=gs.device)
    tf_r = _tf(wv, wt, tbuf)

    def load(src: TopoTransform) -> None:
        for dst, s in ((wv, src.matrix(VERT)), (wt, src.matrix(TRI))):
            k = int(s.nnz.item())
            for f in ("row", "col", "val"):
                getattr(dst, f)[:k].copy_(getattr(s, f)[:k])
            for f in ("nnz", "n_rows", "n_cols"):
                getattr(dst, f).copy_(getattr(s, f))
        nr = int(src.matrix(TRI).n_rows.item())
        tbuf[:nr].copy_(src.connectivity(TRI)[:nr])

    load(_split_tf(topo.get_topology(ca, 0), 0))
    topo.commit_regions(_i32([0]), [[tf_r, None]])
    sn1 = topo.get_topology(ca, 0)
    load(_split_tf(sn1, 1))
    topo.commit_regions(_i32([0]), [[tf_r, None]])
    assert (sn1.n_verts, topo.get_topology(ca, 0).n_verts, topo.epoch(0)) == (10, 11, 2)
    sc.step()


def test_mixed_clean_mutated_parity_kappa_and_resets(show_viewer, tmp_path):
    mesh5 = _grid(tmp_path / "c5.obj", 5, 5, 0.24, 0.24)

    def build_pair(n_envs: int, *, mut: bool = True):
        sc = _scene(show_viewer)
        ca = _cloth(sc, mesh5, (0.0, 0.0, 0.25), bending="quadratic", mutable_topology=mut)
        cb = _cloth(sc, mesh5, (0.5, 0.0, 0.25), bending="hinge", mutable_topology=mut)
        sc.build(n_envs=n_envs)
        for c in (ca, cb):
            c.set_vertex_constraints(verts_idx_local=[20, 24], target_poss=c.get_verts_pos()[:, [20, 24], :].clone())
        return sc, ca, cb

    sc, ca, cb = build_pair(4)
    topo = sc.sim.coupler.topo
    for _ in range(3):
        sc.step()

    ta1, tb2 = topo.get_topology(ca, 1), topo.get_topology(cb, 2)
    cut_a = _del_tf(ta1, torch.abs(ta1.rest_pos[ta1.tris.to(torch.int64), 0].mean(1)) > 0.05)
    split_a = _split_tf(topo.get_topology(ca, 2))
    cut_b = _del_tf(tb2, torch.abs(tb2.rest_pos[tb2.tris.to(torch.int64), 0].mean(1) - 0.5) > 0.05)
    topo.commit_regions(_i32([1, 2]), [[cut_a, None], [split_a, cut_b]])
    assert [topo.is_mutated(i) for i in range(4)] == [False, True, True, False]
    for _ in range(5):
        sc.step()

    assert_allclose(topo.get_positions(ca, 0), topo.get_positions(ca, 3), atol=1e-12)
    assert_allclose(topo.get_positions(cb, 0), topo.get_positions(cb, 3), atol=1e-12)
    stat_sc, stat_a, stat_b = build_pair(1, mut=False)
    for _ in range(8):
        stat_sc.step()
    assert_allclose(topo.get_positions(ca, 0), stat_sc.sim.coupler.topo.get_positions(stat_a, 0), atol=1e-10)
    assert_allclose(topo.get_positions(cb, 0), stat_sc.sim.coupler.topo.get_positions(stat_b, 0), atol=1e-10)

    pa1, pb1, pa2, pb2 = (topo.get_positions(c, e).clone() for e in (1, 2) for c in (ca, cb))
    ref_sc, ref_a, ref_b = build_pair(1)
    for tfs, ea, eb in (([cut_a, None], pa1, pb1), ([split_a, cut_b], pa2, pb2)):
        ref_sc.reset()
        for _ in range(3):
            ref_sc.step()
        ref_sc.sim.coupler.topo.commit_regions(_i32([0]), [tfs])
        for _ in range(5):
            ref_sc.step()
        assert_allclose(ea, ref_sc.sim.coupler.topo.get_positions(ref_a, 0), atol=1e-8)
        assert_allclose(eb, ref_sc.sim.coupler.topo.get_positions(ref_b, 0), atol=1e-8)

    sc.reset(envs_idx=[1])
    assert not topo.is_mutated(1) and topo.is_shared(ca, 1) and topo.is_mutated(2) and topo.epoch(2) == 1
    skip = qd_to_torch(sc.sim.fem_solver.fem_state.envs_skip_post_coupling, copy=False).tolist()
    assert skip == [False, False, True, False]
    for _ in range(3):
        sc.step()
    c_ = sc.sim.coupler
    assert len(c_.find_intersections()) == 0 and len(c_._cow_contact_system.find_intersections_mutated()) == 0

    ksc = _scene(show_viewer, d_hat=5e-3)
    kc = _cloth(ksc, _grid(tmp_path / "c3k.obj", 3, 3, 0.20, 0.20), (0.0, 0.0, 0.001005), thickness=1e-3)
    ksc.build(n_envs=2)
    ksc.step()
    kt, kcs, kcc = ksc.sim.coupler.topo, ksc.sim.coupler._contact_system, ksc.sim.coupler._cow_contact_system
    fg0 = qd_to_torch(kcs.contact_state.vertices_kappa.frame_min_gap, copy=False)[:9, 0].clone()
    ig0 = qd_to_torch(kcs.contact_state.vertices_kappa.iter_min_gap, copy=False)[:9, 0].clone()
    assert bool((fg0 < 1e10).any().item())
    idk = _id_tf(kt.get_topology(kc, 1))
    kt.commit(_i32([1]), [idk])
    assert_allclose(kcc.cols["kappa"].read_slice_torch(1, 1)[:, 1], fg0, atol=0.0)
    assert_allclose(kcc.cols["kappa"].read_slice_torch(1, 1)[:, 2], ig0, atol=0.0)
    ksc.step()
    assert_allclose(kt.get_positions(kc, 1), kt.get_positions(kc, 0), atol=1e-10)
    kt.commit(_i32([1]), [idk])
    ksc.step()
    assert_allclose(kt.get_positions(kc, 1), kt.get_positions(kc, 0), atol=1e-10)
    ksc.reset()
    assert bool((qd_to_torch(kcc.pairs.n_pairs, copy=False) == 0).all().item())
    assert bool((qd_to_torch(kcc.lagged_pairs.n_pairs, copy=False) == 0).all().item())


def test_moving_rigid_lazy_fk_and_articulated_robot_coupling(show_viewer, tmp_path):
    sc = _scene(show_viewer)
    cl = _cloth(sc, _grid(tmp_path / "t9.obj", 9, 9, 0.40, 0.40), (0.0, 0.0, 0.38), bending="hinge", bending_E=1e6)
    box = _box(sc, (0.0, 0.0, 0.46), (0.08, 0.08, 0.08), mat=IPCRigid(rho=500.0))
    sc.build(n_envs=3)
    assert sc.sim.coupler.has_moving_rigid_coupling
    cl.set_vertex_constraints(
        verts_idx_local=[0, 8, 72, 80], target_poss=cl.get_verts_pos()[:, [0, 8, 72, 80], :].clone()
    )
    sc.step()

    topo = sc.sim.coupler.topo
    t2 = topo.get_topology(cl, 2)
    tc = t2.rest_pos[t2.tris.to(torch.int64)].mean(1)
    topo.commit(
        _i32([1, 2]),
        [_split_tf(topo.get_topology(cl, 1)), _del_tf(t2, (torch.abs(tc[:, 0]) > 0.10) | (torch.abs(tc[:, 1]) > 0.10))],
    )
    for _ in range(30):
        sc.step()

    bz = box.get_pos()[:, 2].tolist()
    assert bz[0] > 0.20 and bz[1] > 0.20 and abs(bz[1] - bz[0]) < 0.02 and bz[2] < 0.12
    assert (
        len(sc.sim.coupler.find_intersections()) == 0
        and len(sc.sim.coupler._cow_contact_system.find_intersections_mutated()) == 0
    )

    cs, nf, bz1 = sc.sim.coupler._contact_system, sc.sim.fem_solver.n_vertices, float(box.get_pos()[1, 2].item())
    sc.reset(envs_idx=[0])
    assert abs(float(qd_to_torch(cs.contact_state.vertices.pos, copy=False)[nf:, 0, 2].mean().item()) - 0.46) < 1e-12
    assert abs(float(box.get_pos()[1, 2].item()) - bz1) < 1e-10
    sc.reset()
    assert abs(float(qd_to_torch(cs.contact_state.vertices.pos, copy=False)[nf:, 1, 2].mean().item()) - 0.46) < 1e-12

    xml_p = tmp_path / "grip.xml"
    xml_p.write_text(
        '<mujoco model="g"><worldbody><body name="b" pos="0 0 0.25">'
        '<body name="l" pos="-0.10 0 0"><joint name="ls" type="slide" axis="1 0 0" limited="true" range="-0.2 0.2" damping="1"/>'
        '<geom type="box" size="0.02 0.14 0.04" mass="1"/></body>'
        '<body name="r" pos="0.10 0 0"><joint name="rs" type="slide" axis="1 0 0" limited="true" range="-0.2 0.2" damping="1"/>'
        '<geom type="box" size="0.02 0.14 0.04" mass="1"/></body></body></worldbody></mujoco>',
        encoding="utf-8",
    )

    gsc = _scene(show_viewer)
    grip = gsc.add_entity(gs.morphs.MJCF(file=str(xml_p)))
    gcl = _cloth(
        gsc,
        _grid(tmp_path / "h5.obj", 5, 5, 0.24, 0.24),
        (0.0, 0.0, 0.35),
        (0.0, 90.0, 0.0),
        bending="hinge",
        bending_E=1e6,
    )
    gsc.build(n_envs=2)
    p0 = gcl.get_verts_pos(envs_idx=[0])[0]
    top = torch.nonzero(p0[:, 2] > p0[:, 2].max() - 1e-4, as_tuple=False)[:, 0].tolist()
    gcl.set_vertex_constraints(verts_idx_local=top, target_poss=gcl.get_verts_pos()[:, top, :].clone())
    gt = gsc.sim.coupler.topo
    gt.commit(_i32([1]), [_split_tf(gt.get_topology(gcl, 1))])
    grip.set_dofs_kp([200.0, 200.0])
    grip.set_dofs_kv([20.0, 20.0])
    grip.control_dofs_position([[0.15, 0.08], [-0.08, -0.15]])
    for _ in range(20):
        gsc.step()
    assert float(gt.get_positions(gcl, 0)[:, 0].mean()) > 0.01 and float(gt.get_positions(gcl, 1)[:, 0].mean()) < -0.01
    assert (
        len(gsc.sim.coupler.find_intersections()) == 0
        and len(gsc.sim.coupler._cow_contact_system.find_intersections_mutated()) == 0
    )


def test_rcc_adhesion_beta_migration_and_peel_with_cut(show_viewer, tmp_path):
    BOT, TH, DH = 0.30, 1e-3, 1e-3
    tab = ContactTabular()
    te, ce = tab.create("tape"), tab.create("ceiling")
    tab.insert(
        te,
        ce,
        friction_rate=0.1,
        resistance=1e4,
        adhesion=Adhesion(Cn=0.5, Ct=0.5, W=1.0, eta=100.0, bonding_rate=1.0, beta0=1.0),
    )

    sc = _scene(show_viewer, d_hat=DH, tab=tab)
    _box(sc, (0.0, 0.0, BOT + 0.025), (0.14, 0.04, 0.05), fixed=True, mat=IPCRigid(contact_element=ce))
    tape = _cloth(
        sc,
        _grid(tmp_path / "strip.obj", 11, 3, 0.10, 0.02),
        (0.0, 0.0, BOT - TH - 0.5 * DH),
        thickness=TH,
        contact_element=te,
    )
    sc.build(n_envs=2)
    for _ in range(5):
        sc.step()

    topo, t1 = sc.sim.coupler.topo, sc.sim.coupler.topo.get_topology(tape, 1)
    topo.commit(_i32([1]), [_del_tf(t1, torch.abs(t1.rest_pos[t1.tris.to(torch.int64), 0].mean(1)) > 0.01)])
    adh = sc.sim.coupler._cow_contact_system.adhesion_state
    assert adh is not None
    keys, betas, _ = adh.read_live_entries()
    assert len(keys) > 0 and bool((betas > 0.0).any().item())

    p1 = topo.get_positions(tape, 1)
    tip = torch.nonzero(p1[:, 0] > p1[:, 0].max() - 1e-4, as_tuple=False)[:, 0]
    tgt = p1[tip].clone()
    tgt[:, 2] -= 0.05
    topo.set_vertex_constraints(tape, 1, tip, tgt, is_soft_constraint=True, stiffness=50.0)
    for _ in range(18):
        sc.step()

    g0, p1e = BOT - topo.get_positions(tape, 0)[:, 2], topo.get_positions(tape, 1)
    g1l = BOT - p1e[p1e[:, 0] < 0.0, 2]
    assert ((g0 > TH) & (g0 < TH + DH)).all() and ((g1l > TH) & (g1l < TH + DH)).all()
    assert float(p1e[tip, 2].mean().item()) < BOT - 0.025


def test_atomic_rollback_et_oom_zero_alloc_and_inference_mode(show_viewer, tmp_path, monkeypatch):
    rsc = _scene(show_viewer, ic=True)
    _box(rsc, (0.0, 0.0, 0.25), (0.04, 0.04, 0.24), fixed=True)
    rcl = _cloth(rsc, _grid(tmp_path / "ring.obj", 4, 4, 0.30, 0.30, hole=True))
    rsc.build(n_envs=2)
    rsc.step()
    rt = rsc.sim.coupler.topo
    p0b, p1b, t1 = rt.get_positions(rcl, 0).clone(), rt.get_positions(rcl, 1).clone(), rt.get_topology(rcl, 1)
    sp0 = _split_tf(rt.get_topology(rcl, 0))
    bad_wv = _coo(list(range(t1.n_verts)), list(range(t1.n_verts)), [0.5] * t1.n_verts, t1.n_verts, t1.n_verts)
    _expect(ValueError, lambda: rt.commit(_i32([0, 1]), [sp0, _tf(bad_wv, _id_coo(t1.n_tris), t1.tris.clone())]))
    br = t1.tris.tolist() + [[5, 6, 10], [5, 10, 9]]
    wt_b = _coo(
        list(range(len(br))),
        list(range(t1.n_tris)) + [0, 1],
        [0.5, 0.5] + [1.0] * (t1.n_tris - 2) + [0.5, 0.5],
        len(br),
        t1.n_tris,
    )
    _expect(
        gs.GenesisException,
        lambda: rt.commit(_i32([0, 1]), [sp0, _tf(_id_coo(t1.n_verts), wt_b, _i32(br))], check_intersections=True),
        "intersection",
    )
    assert rt.version == 0 and not rt.is_mutated(0) and not rt.is_mutated(1)
    assert_allclose(rt.get_positions(rcl, 0), p0b, atol=0.0)
    assert_allclose(rt.get_positions(rcl, 1), p1b, atol=0.0)
    rt.commit(_i32([0]), [sp0], check_intersections=True)
    assert rt.version == 1 and rt.is_mutated(0) and not rt.is_mutated(1)
    assert len(rsc.sim.coupler.find_intersections()) == 0
    rt.commit(_i32([1]), [_tf(_id_coo(t1.n_verts), wt_b, _i32(br))], check_intersections=False)
    rhits = rsc.sim.coupler.find_intersections()
    assert isinstance(rhits, torch.Tensor) and rhits.device == gs.device and rhits.ndim == 2 and rhits.shape[1] == 3
    assert len(rhits) > 0 and bool((rhits[:, 0] == 1).any().item()) and not bool((rhits[:, 0] == 0).any().item())

    mesh3 = _grid(tmp_path / "c3a.obj", 3, 3, 0.20, 0.20)
    sc = _scene(show_viewer, ic=False)
    cimm, cmut = _cloth(sc, mesh3, (0.5, 0.0, 0.25), mutable_topology=False), _cloth(sc, mesh3, (0.0, 0.0, 0.25))
    box = _box(sc, (0.0, 0.0, 0.35), (0.08, 0.08, 0.08), fixed=True)
    sc.build(n_envs=2)
    coupler, topo, reg = sc.sim.coupler, sc.sim.coupler.topo, sc.sim.coupler._region_registry
    fc, cc, rc = coupler._fem_cow_state, coupler._cow_contact_system, coupler._ipc_render_context()
    assert fc is not None and cc is not None and rc is not None

    with torch.inference_mode():
        topo.commit_regions(_i32([1]), [[_split_tf(topo.get_topology(cmut, 1))]])
    assert not rc._meshes[(cmut, 1)].mesh.verts.is_inference() and not topo.get_topology(cmut, 1).tris.is_inference()
    sc.reset()

    at = torch.ops.aten
    alloc_ops = frozenset(
        {
            at.empty.memory_format,
            at.empty_strided.default,
            at.zeros.default,
            at.ones.default,
            at.full.default,
            at.clone.default,
            at.lift_fresh.default,
            at._to_copy.default,
        }
    )
    g0 = _concat_tf([_id_tf(topo.get_topology(cimm, 0)), _split_tf(topo.get_topology(cmut, 0))])
    box.set_pos(_f([[0.0, 0.0, 0.36]]), envs_idx=[0])
    p3_allocs, in_p3, er = [], [False], [0]
    o_as, o_fc, o_pub = torch.as_tensor, fc.commit_staged, coupler._publish_topology_state
    with monkeypatch.context() as mp:
        mp.setattr(
            torch, "as_tensor", lambda d, *a, **kw: (er.__setitem__(0, er[0] + (d is cimm.elems)), o_as(d, *a, **kw))[1]
        )
        mp.setattr(fc, "commit_staged", lambda *a, **kw: (in_p3.__setitem__(0, True), o_fc(*a, **kw))[1])
        mp.setattr(
            coupler, "_publish_topology_state", lambda *a, **kw: (o_pub(*a, **kw), in_p3.__setitem__(0, False))[0]
        )
        with _DispatchHook(lambda fn: p3_allocs.append(str(fn)) if in_p3[0] and fn in alloc_ops else None):
            topo.commit(_i32([0]), [g0])
    assert er[0] == 0 and p3_allocs == [] and topo.is_mutated(0) and not bool(coupler._pending_geometry_mask[0].item())

    box.set_pos(_f([[0.0, 0.0, 0.25]]), envs_idx=[1])
    fail1 = [True]

    def _oom_abs(fn):
        if fail1[0] and fn is at.zeros.default and _in_stack("_absorb_external_geometry_mask"):
            fail1[0] = False
            raise torch.OutOfMemoryError("mid-absorb OOM")

    id1 = _id_tf(topo.get_topology(cmut, 1))
    with _DispatchHook(_oom_abs):
        _expect(torch.OutOfMemoryError, lambda: topo.commit_regions(_i32([1]), [[id1]]), "mid-absorb OOM")
    assert len(coupler._unabsorbed_geom_records) == 1
    _expect(gs.GenesisException, lambda: topo.commit_regions(_i32([1]), [[id1]]), "intersection")
    assert not topo.is_mutated(1) and coupler._pending_geometry_mask.tolist() == [False, True]

    ret0 = len(cc._retired)
    for _ in range(12):
        _expect(gs.GenesisException, lambda: topo.commit_regions(_i32([1]), [[id1]]), "intersection")
    assert len(cc._retired) == ret0
    box.set_pos(_f([[0.0, 0.0, 0.36]]), envs_idx=[1])

    sp1, vb = _split_tf(topo.get_topology(cmut, 1)), topo.version
    for obj, attr in ((cc.mutated_tris_schedule, "stage"), (cc._bvh, "_make_pools"), (rc, "_build_dynamic_mesh")):
        with monkeypatch.context() as mp:
            mp.setattr(obj, attr, lambda *_a, **_kw: (_ for _ in ()).throw(MemoryError(f"OOM {attr}")))
            _expect(MemoryError, lambda: topo.commit_regions(_i32([1]), [[sp1]]), f"OOM {attr}")
        assert topo.version == vb and not topo.is_mutated(1) and not reg.is_batch_pending and cc._staged_meta is None

    id0 = _id_tf(topo.get_topology(cmut, 0))
    for _ in range(2):
        topo.commit_regions(_i32([0]), [[id0]])
    fr0, cr0 = len(fc.column("pos")._retired), len(cc.cols["pos"]._retired)
    for _ in range(12):
        topo.commit_regions(_i32([0]), [[id0]])
    assert len(fc.column("pos")._retired) == fr0 and len(cc.cols["pos"]._retired) == cr0

    # M1 & M3: warm topology recommit calls derive_shell_region once per slot and makes 0 NumPy calls from gs_ipc
    sp0_warm = _split_tf(topo.get_topology(cmut, 0))
    derive_calls, np_from_ipc = [0], []

    def _trace_warm(frame, ev, _arg):
        if ev != "call":
            return
        if frame.f_code.co_name == "derive_shell_region":
            derive_calls[0] += 1
        elif (frame.f_globals.get("__name__") or "").split(".")[0] == "numpy":
            cur = frame.f_back
            while cur is not None:
                fn = cur.f_code.co_filename.replace("\\", "/")
                if "/quadrants/" in fn or "/torch/" in fn:
                    break
                if "/gs_ipc/" in fn:
                    np_from_ipc.append((fn, cur.f_code.co_name, frame.f_code.co_name))
                    break
                cur = cur.f_back

    prev = sys.getprofile()
    sys.setprofile(_trace_warm)
    try:
        topo.commit_regions(_i32([0]), [[sp0_warm]])
    finally:
        sys.setprofile(prev)
    assert derive_calls[0] == 1, f"Expected 1 derive_shell_region call, got {derive_calls[0]}"
    assert np_from_ipc == [], f"Unexpected NumPy calls during warm commit: {np_from_ipc}"

    sc.sim.set_gravity(torch.zeros((2, 3), dtype=gs.tc_float))
    np_calls: list[str] = []
    prev = sys.getprofile()
    sys.setprofile(
        lambda f, ev, _a: (
            np_calls.append(f.f_back.f_code.co_name) if ev == "call" and f.f_code.co_name == "qd_to_numpy" else None
        )
    )
    try:
        sc.step()
        hits = coupler.find_intersections()
        assert isinstance(hits, torch.Tensor) and hits.device == gs.device and len(hits) == 0
    finally:
        sys.setprofile(prev)
    assert np_calls == [], f"Unexpected qd_to_numpy calls: {np_calls}"
    assert_allclose(
        topo.get_positions(cmut, 0)[:, 2],
        torch.full((topo.get_topology(cmut, 0).n_verts,), 0.25, dtype=gs.tc_float),
        atol=1e-12,
    )

    sc.reset()

    def _vis_oom(fn):
        if fn is at.clone.default and _in_stack("set_entity_envs_active"):
            raise torch.OutOfMemoryError("vis clone OOM")

    with _DispatchHook(_vis_oom):
        _expect(
            torch.OutOfMemoryError,
            lambda: topo.commit_regions(_i32([1]), [[_split_tf(topo.get_topology(cmut, 1))]]),
            "vis clone OOM",
        )
    assert not topo.is_mutated(1) and len(rc._meshes) == 0 and not reg.is_batch_pending

    t1c = topo.get_topology(cmut, 1)
    nc = _coo(list(range(t1c.n_verts)), list(range(t1c.n_verts)), [0.9] * t1c.n_verts, t1c.n_verts, t1c.n_verts)
    topo.commit_regions(_i32([1]), [[_tf(nc, _id_coo(t1c.n_tris), t1c.tris.clone())]], validate=False)
    cmut.set_verts_pos(cmut.get_verts_pos(envs_idx=[1]) + _f([0.0, 0.0, 0.1]), envs_idx=[1])
    _expect(gs.GenesisException, sc.step, "mutated topology")


def test_ipc_scoped_render_context_dynamic_mesh_and_partial_reset(show_viewer, tmp_path):
    sc = _scene(show_viewer, plane=False)
    cl = _cloth(sc, _grid(tmp_path / "r5.obj", 5, 5, 0.30, 0.30), (0.0, 0.0, 0.50), (90.0, 0.0, 0.0))
    cam = sc.add_camera(res=(64, 64), pos=(0.0, -1.0, 0.50), lookat=(0.0, 0.0, 0.50), fov=40)
    sc.build(n_envs=3)
    assert isinstance(sc.sim.coupler.render_context, IPCScopedRenderContext)
    cl.set_vertex_constraints(verts_idx_local=[20], target_poss=cl.get_verts_pos()[:, [20], :].clone())

    seg = lambda: cam.render(rgb=False, segmentation=True)[2] > 0  # noqa: E731
    m0 = seg()
    px0 = int(m0[0].sum())
    assert m0[0].any() and (m0 == m0[0]).all()

    topo, t1 = sc.sim.coupler.topo, sc.sim.coupler.topo.get_topology(cl, 1)
    topo.commit(
        _i32([1, 2]),
        [_del_tf(t1, t1.rest_pos[t1.tris.to(torch.int64), 0].mean(1) < 0.0), _split_tf(topo.get_topology(cl, 2))],
    )
    fem_rc = sc.sim.fem_solver.render_context
    assert fem_rc is not None and fem_rc._entities_is_active[cl].tolist() == [True, False, False]

    m1 = seg()
    assert (
        (m1[0] == m0[0]).all()
        and 0.25 * px0 < int(m1[1].sum()) < 0.70 * px0
        and abs(int(m1[2].sum()) - px0) <= 0.15 * px0
    )
    for _ in range(10):
        sc.step()
    ms = seg()
    assert float(ms[2].nonzero()[0].mean()) > float(m1[2].nonzero()[0].mean()) + 2.0

    sc.reset(envs_idx=[1])
    assert fem_rc._entities_is_active[cl].tolist() == [True, True, False]
    mp = seg()
    assert (mp[1] == m0[0]).all() and (mp[2] == ms[2]).all()
    sc.reset()
    assert (seg() == m0[0]).all()


def test_narrow_int64_bounds_validation_on_256_vert_cloth(show_viewer, tmp_path):
    sc = _scene(show_viewer)
    _box(sc, (0.0, 0.0, 0.45), (0.05, 0.05, 0.05), fixed=True)
    cl = _cloth(sc, _grid(tmp_path / "c16.obj", 16, 16, 0.40, 0.40))
    sc.build(n_envs=2)
    assert cl.n_vertices == 256 and sc.sim.rigid_solver.n_links == 2

    topo, fc = sc.sim.coupler.topo, sc.sim.coupler._fem_cow_state
    assert fc is not None
    topo.commit(_i32([1]), [_id_tf(topo.get_topology(cl, 1))])
    p0, p1 = topo.get_positions(cl, 0)[:1], topo.get_positions(cl, 1)[:1]
    zl = torch.zeros((1, 3), dtype=gs.tc_float, device=gs.device)

    t_of = lambda v, dt: torch.tensor([v], dtype=dt, device=gs.device)  # noqa: E731
    for dt in (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64):
        idx0 = t_of(0, dt)
        for env, p in ((0, p0), (1, p1)):
            topo.set_vertex_constraints(cl, env, idx0, p)
            topo.remove_vertex_constraints(cl, env, idx0)
        for vl in (0, 1):
            fc.set_vertex_constraints(1, 1, idx0, p1, link_idx=t_of(vl, dt), link_local_pos=zl)
            assert int(fc.column("con_meta").read_slice_torch(1, 1)[0, 3].item()) == vl
            fc.remove_vertex_constraints(1, 1, idx0)
        _expect(
            ValueError,
            lambda d=dt, i=idx0: fc.set_vertex_constraints(1, 1, i, p1, link_idx=t_of(2, d), link_local_pos=zl),
        )

    for dt in (torch.int8, torch.int16, torch.int32, torch.int64):
        _expect(
            ValueError,
            lambda d=dt: fc.set_vertex_constraints(1, 1, _i32([0]), p1, link_idx=t_of(-2, d), link_local_pos=zl),
        )
        _expect(ValueError, lambda d=dt: topo.set_vertex_constraints(cl, 1, t_of(-1, d), p1))
    wrap = t_of(1 << 32, torch.int64)
    for env, p in ((0, p0), (1, p1)):
        _expect(ValueError, lambda e=env, pos=p: topo.set_vertex_constraints(cl, e, wrap, pos))
        _expect(ValueError, lambda e=env: topo.remove_vertex_constraints(cl, e, wrap))
        _expect(
            ValueError,
            lambda e=env, pos=p: topo.set_vertex_constraints(cl, e, _i32([0]), pos, link_idx=999, link_local_pos=zl),
            "out of range",
        )
    bad_dts = [d for d in (torch.bool, torch.float32, torch.complex64, getattr(torch, "uint16", None)) if d is not None]
    for bdt in bad_dts:
        bt = torch.zeros((1,), dtype=bdt, device=gs.device)
        _expect(TypeError, lambda t=bt: topo.set_vertex_constraints(cl, 1, t, p1))
        _expect(TypeError, lambda t=bt: topo.remove_vertex_constraints(cl, 1, t))

    # C1: deterministic last-write-wins for 4096 duplicate verts_idx on both clean env 0 and mutated env 1
    dup_v = torch.zeros((4096,), dtype=gs.tc_int, device=gs.device)
    dup_p = torch.arange(4096, dtype=gs.tc_float, device=gs.device)[:, None].expand(4096, 3).contiguous()
    exp_last = _f([4095.0, 4095.0, 4095.0])
    vc_clean = sc.sim.fem_solver.vertex_constraints
    for _ in range(25):
        topo.set_vertex_constraints(cl, 0, dup_v, dup_p)
        topo.set_vertex_constraints(cl, 1, dup_v, dup_p)
        s0 = int(qd_to_torch(vc_clean.vertices_constraint_idx, copy=False)[cl.v_start, 0].item())
        assert_allclose(qd_to_torch(vc_clean.target_pos, copy=False)[s0, 0], exp_last, atol=0.0)
        assert_allclose(fc.get_region_constraints(1, 1).target_pos[0], exp_last, atol=0.0)
    topo.remove_vertex_constraints(cl, 0, dup_v)
    topo.remove_vertex_constraints(cl, 1, dup_v)
    assert not bool((fc.column("con_meta").read_slice_torch(1, 1)[:, 0] != 0).any().item())


def test_mutable_cloth_rejects_volumetric_elastic_and_immutable_coexists(tmp_path):
    mesh = _grid(tmp_path / "re.obj", 3, 3, 0.3, 0.3)
    bad = _scene(False, plane=False, kappa=None)
    _cloth(bad, mesh, E=1e4, rho=200.0, thickness=0.002, mutable_topology=True)
    _box(bad, (0.4, 0.0, 0.15), (0.08, 0.08, 0.08), mat=IPCElastic(E=5e4, nu=0.35, rho=1000.0))
    _expect(gs.GenesisException, bad.build, r"mutable_topology.*FEM\.Elastic")

    ok = gs.Scene(
        sim_options=gs.options.SimOptions(dt=1e-2, substeps=2), coupler_options=IPCCouplerOptions(), show_viewer=False
    )
    ok.add_entity(gs.morphs.Plane())
    cl = _cloth(ok, mesh, E=1e4, rho=200.0, thickness=0.002, mutable_topology=False)
    el = _box(ok, (0.4, 0.0, 0.15), (0.08, 0.08, 0.08), mat=IPCElastic(E=5e4, nu=0.35, rho=1000.0))
    ok.build(n_envs=0)
    topo = ok.sim.coupler.topo
    assert isinstance(topo, TopoManager) and topo.region_of(cl) == 0 and topo.region_of(el) == 0
    _expect(ValueError, lambda: topo.mutable_index(el), "Geometry is immutable")
    et = topo.get_topology(el)
    assert et.n_verts == el.n_vertices and et.n_tris == len(el.surface_triangles)
    for _ in range(2):
        ok.step()
    assert torch.isfinite(cl.get_verts_pos()).all() and torch.isfinite(el.get_verts_pos()).all()
