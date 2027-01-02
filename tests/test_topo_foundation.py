import ast
import math
import pathlib
import random

import numpy as np
import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

import quadrants as qd

import genesis as gs
from genesis.utils.mesh import create_grid

import gs_ipc.topo as T
from gs_ipc.coupler.contact_system import surface_area_weights
from gs_ipc.coupler.fem_system import FEMShell, build_fem_shell_rest
from gs_ipc.ipc.broad_phase import get_ef_topology

from .utils.assertions import assert_allclose, assert_equal


def _i32(x, dev=None) -> torch.Tensor:
    return torch.tensor(x, dtype=gs.tc_int, device=gs.device if dev is None else dev)


def _f(x, dev=None) -> torch.Tensor:
    return torch.tensor(x, dtype=gs.tc_float, device=gs.device if dev is None else dev)


def _coo(r, c, v, nr: int, nc: int, cap: int | None = None) -> T.CooMatrix:
    nnz, cap = len(r), len(r) if cap is None else cap
    rb = torch.full((cap,), -1, dtype=gs.tc_int, device=gs.device)
    cb = rb.clone()
    vb = torch.full((cap,), -99.0, dtype=gs.tc_float, device=gs.device)
    if nnz:
        rb[:nnz], cb[:nnz], vb[:nnz] = _i32(r), _i32(c), _f(v)
    return T.CooMatrix(rb, cb, vb, _i32(nnz), _i32(nr), _i32(nc))


def _tf(wv: T.CooMatrix, wt: T.CooMatrix, tris: torch.Tensor | None) -> T.TopoTransform:
    return T.TopoTransform().register(T.VERT, wv).register(T.TRI, wt, tris)


def _sw(col: T.CowColumn, r: int, b: int, data: torch.Tensor) -> None:
    col.stage_next(r, b, len(data))
    col.write_staged(r, b, data)


class _DLPack:
    def __init__(self, t: torch.Tensor, dev: tuple[int, int] | None = None) -> None:
        self._t, self._dev = t, dev

    def __dlpack__(self, stream=None):
        return self._t.__dlpack__(stream=stream)

    def __dlpack_device__(self):
        return self._t.__dlpack_device__() if self._dev is None else self._dev


class _ZeroAlloc(TorchDispatchMode):
    def __init__(self) -> None:
        super().__init__()
        a = torch.ops.aten
        self._pkts = {a.empty, a.empty_strided, a.zeros, a.ones, a.full, a.clone, a._to_copy, a.lift_fresh}
        self.ops: list[str] = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func.overloadpacket in self._pkts:
            self.ops.append(str(func))
        return func(*args, **({} if kwargs is None else kwargs))

    def __exit__(self, *exc):
        super().__exit__(*exc)
        assert self.ops == [], f"Unexpected Phase 3 allocs: {self.ops}"


def _commit_za(col: T.CowColumn) -> bool:
    col.prepare_commit()
    with _ZeroAlloc():
        return col.commit_staged()


def test_channel_registry_and_exports():
    assert all(getattr(T, sym) is not None for sym in T.__all__)
    reg, builtins = T.TopoChannelRegistry(), (T.VERT, T.EDGE, T.TRI, T.TET)
    assert reg.channels() == builtins and [reg.resolve_channel(c) for c in builtins] == [0, 1, 2, 3]
    assert [reg.arity_of(c) for c in builtins] == [0, 2, 3, 4] and reg.register_channel("quad", 4) == 4
    assert reg.arity_of("quad") == 4
    for name in builtins:
        h = 0xCBF29CE484222325
        for b in name.encode("utf-8"):
            h = ((h ^ b) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
        assert reg.uid_of(name) == h
    for fn, args in (
        *((reg.register_channel, a) for a in (("quad", 4), ("", 2), ("neg", -1))),
        *((m, ("unknown",)) for m in (reg.resolve_channel, reg.uid_of, reg.arity_of)),
    ):
        with pytest.raises(ValueError):
            fn(*args)


def test_coo_matrix_and_topo_transform_contract():
    W = _coo([0, 1], [0, 1], [1.0, 1.0], 2, 2, cap=8)
    assert W.capacity == 8 and tuple(int(s.item()) for s in W.shape) == (2, 2)
    W_dl = T.CooMatrix(*(_DLPack(t) for t in (_i32([0, 1]), _i32([0, 1]), _f([1.0, 1.0]), _i32(2), _i32(2), _i32(2))))
    assert isinstance(W_dl.row, torch.Tensor) and W_dl.row.device == gs.device

    z0, i64 = _i32([0]), torch.tensor([0], dtype=torch.int64, device=gs.device)
    base = dict(row=z0, col=z0, val=_f([1.0]), nnz=_i32(1), n_rows=_i32(1), n_cols=_i32(1))
    wf = torch.float32 if gs.tc_float == torch.float64 else torch.float64
    wdev = (1, 0) if gs.device.type == "cuda" else (2, 0)
    bad_t = [("row", x) for x in (np.array([0], dtype=np.int32), [0], i64, _DLPack(z0, wdev))]
    bad_t += [("nnz", x) for x in (np.array(1, dtype=np.int32), 1, i64[0])]
    bad_t.append(("val", torch.tensor([1.0], dtype=wf, device=gs.device)))
    if gs.device.type == "cuda":
        bad_t.append(("row", _i32([0], "cpu")))
    for k, v in bad_t:
        with pytest.raises(TypeError):
            T.CooMatrix(**{**base, k: v})
    for k, v in (("row", _i32([[0]])), ("col", _i32([0, 1])), ("nnz", _i32([1]))):
        with pytest.raises(ValueError):
            T.CooMatrix(**{**base, k: v})

    tris_2d = _i32([[0, 1, 2]])
    tf = _tf(W, W, tris_2d)
    assert tf.channels() == (T.VERT, T.TRI) and tf.has(T.VERT) and tf.has(T.TRI) and not tf.has(T.EDGE)
    assert tf.matrix(T.VERT) is W and tf.connectivity(T.VERT) is None and tf.connectivity(T.TRI) is tris_2d
    assert T.TopoTransform().register(T.TRI, W, _DLPack(_i32([0, 1, 2]))).connectivity(T.TRI).shape == (3,)
    for exc, ch, mat, conn in (
        (ValueError, "", W, None),
        (TypeError, T.VERT, "bad", None),
        (ValueError, T.VERT, W, _i32([0, 1])),
        (ValueError, T.TRI, W, _i32([[0, 1]])),
        (ValueError, T.TRI, W, _i32([0, 1, 2, 3])),
        (ValueError, T.EDGE, W, tris_2d),
        (ValueError, T.TET, W, tris_2d),
        (ValueError, T.TRI, W, tris_2d.unsqueeze(0)),
        (TypeError, T.TRI, W, np.array([[0, 1, 2]], dtype=np.int32)),
        (TypeError, T.TRI, W, i64.repeat(3).reshape(1, 3)),
    ):
        with pytest.raises(exc):
            T.TopoTransform().register(ch, mat, conn)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        T.TopoTransform().register(T.VERT, W).register(T.VERT, W)


def test_validate_coo_and_entity_transform(tol):
    mesh = create_grid(size=(1.0, 1.0), n_cells=(2, 1))
    pos, tris = _f(mesh.vertices), _i32(mesh.faces)
    nv, nt = len(pos), len(tris)
    id_v, id_t = _coo(range(nv), range(nv), [1.0] * nv, nv, nv), _coo(range(nt), range(nt), [1.0] * nt, nt, nt)
    ve = lambda tf, **kw: T.validate_entity_transform(tf, nv, nt, pos, tris, **kw)  # noqa: E731

    vt = ve(_tf(id_v, id_t, tris))
    assert (
        vt.is_identity_topology and vt.n_new_verts == nv and vt.n_new_tris == nt and torch.equal(vt.new_rest_pos, pos)
    )
    assert_equal(vt.dominant_v_parent, list(range(nv)))
    assert_equal(vt.dominant_t_parent, list(range(nt)))
    wv = _coo([0, 1, 2, 3, 4, 5, 6, 6, 6], [0, 1, 2, 3, 4, 5, 0, 1, 3], [1.0] * 6 + [1 / 3] * 3, 7, nv, 16)
    wt = _coo([0, 1, 2, 3, 4, 5], [0, 1, 1, 1, 2, 3], [1.0, 1 / 3, 1 / 3, 1 / 3, 1.0, 1.0], 6, nt, 16)
    tbuf = torch.full((10, 3), -1, dtype=gs.tc_int, device=gs.device)
    tbuf[:6] = _i32([[0, 2, 3], [0, 3, 6], [3, 1, 6], [1, 0, 6], [2, 4, 5], [2, 5, 3]])
    split_tf = _tf(wv, wt, tbuf)
    vt_s = ve(split_tf)
    assert not vt_s.is_identity_topology and vt_s.n_new_verts == 7 and vt_s.n_new_tris == 6
    assert_allclose(vt_s.new_rest_pos[6], pos[_i32([0, 3, 1]).long()].mean(dim=0), tol=tol)
    assert_equal(vt_s.dominant_v_parent, [0, 1, 2, 3, 4, 5, 0])
    assert_equal(vt_s.dominant_t_parent, [0, 1, 1, 1, 2, 3])
    vel = _f(np.random.default_rng(0).standard_normal((nv, 3)))
    vel_s = T.apply_coo_spmv(vt_s.wv_row, vt_s.wv_col, vt_s.wv_val, 7, vel)
    assert_allclose(vel_s[:6], vel, tol=tol)
    assert_allclose(vel_s[6], vel[_i32([0, 3, 1]).long()].mean(dim=0), tol=tol)
    s_out = T.apply_coo_spmv(vt_s.wv_row, vt_s.wv_col, vt_s.wv_val, 7, _f([10, 20, 30, 40, 50, 60]))
    assert_allclose(s_out[6], 70.0 / 3.0, tol=tol)
    saved_t, saved_v = vt_s.new_tris.clone(), vt_s.wv_val.clone()
    wv.row[:6], wv.col[:6], wv.val[:6] = _i32(range(6)), _i32(range(6)), _f([1.0] * 6)
    wv.nnz.fill_(6), wv.n_rows.fill_(6)
    wt.row[:4], wt.col[:4], wt.val[:4] = _i32(range(4)), _i32(range(4)), _f([0.5, 0.5, 1.0, 1.0])
    wt.nnz.fill_(4), wt.n_rows.fill_(4)
    tbuf[:4] = tris
    assert not ve(split_tf).is_identity_topology and torch.equal(vt_s.new_tris, saved_t)
    assert torch.equal(vt_s.wv_val, saved_v)
    wv_cut = _coo([0, 1, 2, 3, 4, 5, 6, 6], [0, 1, 2, 3, 4, 5, 0, 2], [1.0] * 6 + [0.5, 0.5], 7, nv)
    wt_cut = _coo([0, 1, 2, 3, 4], [0, 0, 1, 2, 3], [0.5, 0.5, 1.0, 1.0, 1.0], 5, nt)
    assert ve(_tf(wv_cut, wt_cut, _i32([[0, 6, 3], [6, 2, 3], [0, 3, 1], [2, 4, 5], [2, 5, 3]]))).n_new_tris == 5
    empty_t = torch.empty((0, 3), dtype=gs.tc_int, device=gs.device)
    vt_e = ve(_tf(_coo([], [], [], 0, nv), _coo([], [], [], 0, nt), empty_t))
    assert vt_e.n_new_verts == 0 and vt_e.n_new_tris == 0 and not vt_e.is_identity_topology
    assert T.apply_coo_spmv(vt_e.wv_row, vt_e.wv_col, vt_e.wv_val, 0, vel).shape == (0, 3)
    tf_str = _tf(_coo(range(7), [0, 1, 2, 3, 4, 5, 0], [1.0] * 7, 7, nv), id_t, tris)
    old_fixed = torch.tensor([True, False, False, False, False, False], dtype=gs.tc_bool, device=gs.device)
    assert ve(tf_str, old_is_fixed=old_fixed).n_new_verts == 7
    wv_mix = _coo([0, 1, 2, 3, 4, 5, 6, 6], [0, 1, 2, 3, 4, 5, 0, 1], [1.0] * 6 + [0.5, 0.5], 7, nv)
    for bad_tf, kw in ((tf_str, {}), (_tf(wv_mix, id_t, tris), {"old_is_fixed": old_fixed})):
        with pytest.raises(ValueError, match="Stranded non-fixed vertex"):
            ve(bad_tf, **kw)

    # Structural COO rejections (fail even when validate=False)
    z0, f1 = _i32([0]), _f([1.0])
    bad_ws = [T.CooMatrix(z0, z0, f1, _i32(n), _i32(r), _i32(nv)) for n, r in ((2, 1), (-1, 0))]
    bad_ws += [
        _coo([0], [c], [v], nr, nc)
        for c, v, nr, nc in (
            (0, 1.0, 1, nv + 1),
            (0, 1.0, 2, nv),
            (nv, 1.0, 1, nv),
            (-1, 1.0, 1, nv),
            (0, float("nan"), 1, nv),
            (0, -0.5, 1, nv),
        )
    ]
    bad_ws += [
        _coo(r, c, v, nr, nv)
        for r, c, v, nr in (
            ([0, 0, 2], [0, 1, 2], [0.5, 0.5, 1.0], 3),
            ([1, 0], [1, 0], [1.0, 1.0], 2),
            ([0, 0], [2, 1], [0.5, 0.5], 1),
            ([0, 0], [1, 1], [0.5, 0.5], 1),
        )
    ]
    for bad_w in bad_ws:
        with pytest.raises(ValueError):
            T.validate_coo_matrix(bad_w, nv, mode="vertex", validate=False)

    # Mathematical rejections (fail validate=True, pass validate=False) + always-rejected connectivity/channel errors
    wt_over = _coo([0, 1, 2, 3], [0, 0, 2, 3], [0.6, 0.6, 1.0, 1.0], nt, nt)
    wt_col = _coo([0, 1, 2, 3, 4], [0, 1, 2, 3, 0], [0.5, 1.0, 1.0, 1.0, 0.5], 5, nt)
    for bad_tf, pat in (
        (_tf(_coo(range(nv), range(nv), [0.9] * nv, nv, nv), id_t, tris), "convex"),
        (_tf(id_v, wt_over, tris), "column sums"),
        (_tf(wv_cut, wt_col, torch.cat((tris, _i32([[0, 6, 2]])), dim=0)), "rest geometry"),
    ):
        with pytest.raises(ValueError, match=pat):
            ve(bad_tf, validate=True)
        ve(bad_tf, validate=False)
    with pytest.raises(ValueError):
        T.validate_coo_matrix(_coo([0, 1, 2, 3], [0, 1, 2, 3], [0.0, 1.0, 1.0, 1.0], nt, nt), nt, mode="element")
    for bad_tris, pat in (
        (_i32([[0, 0, 3], [0, 3, 1], [2, 4, 5], [2, 5, 3]]), "Degenerate"),
        (_i32([[0, 2, 3], [3, 2, 0], [2, 4, 5], [2, 5, 3]]), "Duplicate"),
        (_i32([[0, 2, nv], [0, 3, 1], [2, 4, 5], [2, 5, 3]]), "Invalid COO"),
        (_i32([[0, 2, 3], [0, 3, 1]]), "capacity"),
    ):
        with pytest.raises(ValueError, match=pat):
            ve(_tf(id_v, id_t, bad_tris), validate=False)
    for bad_tf, pat in (
        (T.TopoTransform().register(T.VERT, id_v), "both 'vert' and 'tri'"),
        (_tf(id_v, id_t, tris).register("mystery", _coo([], [], [], 0, 0)), "Unknown topology channel"),
        (_tf(id_v, id_t, tris).register(T.TET, _coo([0], [0], [1.0], 1, 1), _i32([[0, 1, 2, 3]])), "Unsupported"),
    ):
        with pytest.raises(ValueError, match=pat):
            ve(bad_tf)


@pytest.mark.parametrize("mesh_shape", ["flat", "curved", "inverted_z", "single_tri"])
@pytest.mark.parametrize("bending", ["quadratic", "hinge", None])
def test_shell_region_derivation_parity(mesh_shape, bending):
    V_START = 7
    if mesh_shape == "single_tri":
        pos_np = np.array([[0.0, 0.0, 0.0], [0.2, 0.0, 0.0], [0.0, 0.3, 0.0]], dtype=gs.np_float)
        tris_np = np.array([[0, 1, 2]], dtype=gs.np_int)
    else:
        mesh = create_grid(size=(0.4, 0.3), n_cells=(4, 3))
        pos_np, tris_np = mesh.vertices.astype(gs.np_float), mesh.faces.astype(gs.np_int)
        if mesh_shape == "curved":
            a = pos_np[:, 0] / 0.2
            pos_np = np.stack((0.2 * np.sin(a), pos_np[:, 1], 0.2 * (1.0 - np.cos(a))), axis=-1)
        elif mesh_shape == "inverted_z":
            tris_np = tris_np[:, [0, 2, 1]].copy()

    pos_t, tris_t = _f(pos_np), _i32(tris_np)
    reg = T.derive_shell_region(pos_t, tris_t, thickness=1e-3, rho=200.0, bending=bending, bending_E=2e4)
    assert all(fv.device == gs.device and not fv.is_inference() for fv in reg if isinstance(fv, torch.Tensor))
    assert torch.equal(reg.source_rest_pos, pos_t) and reg.thickness == 1e-3 and reg.rho == 200.0
    assert reg.bending == bending and reg.bending_E == 2e4
    ref = build_fem_shell_rest(
        [FEMShell(pos_np, tris_np, V_START, 1e-3, 200.0, 1e4, 5e3, bending, 2e4, 100.0, 1e-3, 0)]
    )
    f_names = (
        "vertices_mass triangles_rest_inv triangles_volume quadratic_hinges_bending_form"
        " quadratic_hinges_stiffness dihedral_hinges_rest_angle dihedral_hinges_weight dihedral_hinges_stiffness"
    )
    for name in f_names.split():
        assert_allclose(getattr(reg, name), getattr(ref, name), atol=1e-12)
    for name in ("triangles_verts_idx", "quadratic_hinges_verts_idx", "dihedral_hinges_verts_idx"):
        assert_equal(getattr(reg, name) + V_START, getattr(ref, name))
    areas, edges, e_aw, e_len2, v_aw = surface_area_weights(pos_np, tris_np)
    assert_allclose(reg.triangles_area_weight, areas, atol=1e-12)
    assert_allclose(reg.edges_area_weight, e_aw, atol=1e-12)
    assert_allclose(reg.edges_rest_length_sq, e_len2, atol=1e-12)
    assert_allclose(reg.vertices_area_weight, v_aw, atol=1e-12)
    g = np.zeros(len(pos_np), dtype=gs.np_int)
    topo, _ = get_ef_topology(edges, tris_np, g, g)
    assert_equal(reg.edges_verts_idx, edges)
    assert_equal(T.unique_sorted_edges(tris_t), edges)
    assert_equal(reg.edges_owned_verts_idx, topo.edges_owned_verts_idx)
    assert_equal(reg.triangles_owned_edges_idx, topo.triangles_owned_edges_idx)


def test_shell_region_derivation_edge_cases():
    pos = _f([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    d = T.derive_shell_region(
        pos, _i32([[0, 1, 2], [1, 0, 3]]), thickness=1e-3, rho=100.0, bending="hinge", bending_E=1.2e4
    )
    assert_allclose(abs(float(d.dihedral_hinges_rest_angle[0].item())), 0.5 * math.pi, atol=1e-12)
    assert_allclose(d.dihedral_hinges_weight, [1.0], atol=1e-12)
    assert_allclose(d.dihedral_hinges_stiffness, [0.5 * 1.2e4 * (2e-3) ** 3 / 12.0], atol=1e-12)
    ep = torch.empty((0, 3), dtype=gs.tc_float, device=gs.device)
    et = torch.empty((0, 3), dtype=gs.tc_int, device=gs.device)
    er = T.derive_shell_region(ep, et, thickness=1e-3, rho=200.0, bending="quadratic", bending_E=1e4)
    assert er.vertices_mass.shape == (0,) and er.triangles_rest_inv.shape == (0, 2, 2)
    assert T.unique_sorted_edges(et).shape == (0, 2)
    for p_bad, t_bad in ((pos[:1], et), (pos, _i32([[0, 1, 2]]))):
        with pytest.raises(ValueError, match="belong to a triangle"):
            T.derive_shell_region(p_bad, t_bad, thickness=1e-3, rho=200.0, bending=None, bending_E=0.0)


def test_validate_derived_shell_region_provenance():
    pos = _f([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]])
    tris = _i32([[0, 1, 2], [0, 2, 3]])
    id_v, id_t = _coo(range(4), range(4), [1.0] * 4, 4, 4), _coo(range(2), range(2), [1.0, 1.0], 2, 2)
    vt = T.validate_entity_transform(_tf(id_v, id_t, tris), 4, 2, pos, tris)
    kw = dict(thickness=1e-3, rho=200.0, bending="quadratic", bending_E=1e4)
    der = T.derive_shell_region(pos, tris, **kw)
    assert T.validate_derived_shell_region(der, vt, **kw, check_bending=True) is der
    assert (
        T.validate_derived_shell_region(
            der, vt, thickness=1e-3, rho=200.0, bending=None, bending_E=0.0, check_bending=False
        )
        is der
    )

    # Scaled-quad rest_pos with identical connectivity, wrong params, wrong dtype/device/shape, non-DerivedShellRegion
    der_scaled = T.derive_shell_region(0.5 * pos, tris, **kw)
    bad_cases = [
        (der_scaled, kw),
        (der, {**kw, "thickness": 2e-3}),
        (der, {**kw, "rho": 100.0}),
        (der, {**kw, "bending": "hinge"}),
        (der, {**kw, "bending_E": 2e4}),
        (der._replace(vertices_mass=der.vertices_mass.to(torch.float32)), kw),
        (der._replace(vertices_mass=der.vertices_mass.reshape(4, 1)), kw),
        (der._replace(triangles_verts_idx=der.triangles_verts_idx.to(torch.int64)), kw),
        ("not_a_derived_region", kw),
    ]
    if gs.device.type == "cuda":
        bad_cases.append((der._replace(vertices_mass=der.vertices_mass.cpu()), kw))
    for bad_der, call_kw in bad_cases:
        with pytest.raises(ValueError):
            T.validate_derived_shell_region(bad_der, vt, **call_kw)


def test_cow_column_staging_zero_alloc_and_inference_mode():
    N_R, N_B = 3, 3

    @qd.kernel
    def scale_items(cow_dyn: qd.RuntimeTyped, n_envs: int, factor: float):
        for s in range(cow_dyn.ranges.begin.shape[0]):
            b0, cnt = T.func_cow_slice(cow_dyn, s // n_envs, s % n_envs, n_envs)
            for k in range(cnt):
                cow_dyn.pool.data[b0 + k] = factor * cow_dyn.pool.data[b0 + k]

    t1 = torch.arange(12, dtype=gs.tc_float, device=gs.device).reshape(4, 3)
    t2 = -torch.arange(1, 7, dtype=gs.tc_float, device=gs.device).reshape(2, 3)
    tmpls, eye2 = [None, t1, t2], torch.eye(2, dtype=gs.tc_float, device=gs.device).unsqueeze(0)
    col, kappa = T.CowColumn(N_R, N_B, float, (3,), templates=tmpls), T.CowColumn(N_R, N_B, float, arena_capacity=3)
    tris_col = T.CowColumn(N_R, N_B, int, (3,), templates=[None, _i32([[0, 1, 2]]), None])
    mat_col = T.CowColumn(N_R, N_B, float, (2, 2), templates=[None, eye2, None])
    ping, inf_col = T.CowColumn(2, 2, float, (3,), arena_capacity=16), T.CowColumn(1, 2, float, (3,), arena_capacity=1)
    try:
        pa, pb, pc = (_f(np.random.default_rng(s).standard_normal((n, 3))) for s, n in enumerate((6, 5, 40)))
        _sw(col, 1, 1, pa)
        assert torch.equal(col.read_slice(1, 1), t1)
        col.abort_staged()
        for r, b, arr in ((1, 1, pa), (2, 2, pb), (1, 0, pc)):
            _sw(col, r, b, arr)
        assert _commit_za(col)
        col.revert_to_shared(1, 1)
        _sw(col, 2, 0, pb[:3])
        assert not _commit_za(col)
        for (r, b), e in (((1, 0), pc), ((1, 1), t1), ((2, 0), pb[:3]), ((2, 2), pb)):
            assert torch.equal(col.read_slice(r, b), e)
        _sw(kappa, 1, 0, _f([1.0, 2.0, 3.0]))
        assert not _commit_za(kappa)
        scale_items(kappa.dynamic, N_B, 2.0)
        n_comp = len(scale_items._primal._materialized_kernels)
        _sw(kappa, 2, 1, _f([10.0, 11.0, 12.0, 13.0, 14.0]))
        scale_items(kappa.dynamic, N_B, 2.0)
        assert _commit_za(kappa)
        scale_items(kappa.dynamic, N_B, 1.0)
        assert len(scale_items._primal._materialized_kernels) == n_comp
        assert_equal(kappa.read_slice(1, 0), [4.0, 8.0, 12.0])
        assert_equal(kappa.read_slice(2, 1), [10.0, 11.0, 12.0, 13.0, 14.0])
        m_val = torch.arange(8, dtype=gs.tc_float, device=gs.device).reshape(2, 2, 2)
        _sw(tris_col, 1, 2, _i32([[0, 1, 3], [1, 2, 3]]))
        _sw(mat_col, 1, 2, m_val)
        assert _commit_za(tris_col) and _commit_za(mat_col) and torch.equal(mat_col.read_slice(1, 2), m_val)
        assert_equal(tris_col.read_slice(1, 2), [[0, 1, 3], [1, 2, 3]])
        vals = torch.arange(27, dtype=gs.tc_float, device=gs.device).reshape(9, 3)
        for i in range(8):
            _sw(ping, 1, 1, vals + float(i))
            _commit_za(ping)
            _sw(inf_col, 0, 0, vals + float(i))
            inf_col.abort_staged()
        assert len(ping._retired) == 0 and len(inf_col._retired) == 0 and torch.equal(ping.read_slice(1, 1), vals + 7.0)
        with torch.inference_mode():
            _sw(inf_col, 0, 0, vals.clone())
            _commit_za(inf_col)
        out0, vals1 = inf_col.read_slice(0, 0), torch.arange(36, dtype=gs.tc_float, device=gs.device).reshape(12, 3)
        _sw(inf_col, 0, 1, vals1)
        _commit_za(inf_col)
        assert not out0.is_inference() and torch.equal(out0, vals) and torch.equal(inf_col.read_slice(0, 0), vals)
        assert torch.equal(inf_col.read_slice(0, 1), vals1)
        rng, state = random.Random(42), {(r, b): col.read_slice(r, b) for r in range(N_R) for b in range(N_B)}
        for tx in range(25):
            staged = dict(state)
            for r, b in rng.sample([(r, b) for r in range(1, N_R) for b in range(N_B)], rng.randint(1, 3)):
                op = rng.choice(["write", "write", "revert", "empty"])
                if op == "revert":
                    col.stage_revert_to_shared(r, b)
                    staged[(r, b)] = tmpls[r].clone()
                else:
                    cnt = 0 if op == "empty" else rng.randint(1, 16)
                    v = torch.arange(cnt * 3, dtype=gs.tc_float, device=gs.device).reshape(cnt, 3) + float(tx * 10 + r)
                    _sw(col, r, b, v)
                    staged[(r, b)] = v
            if rng.random() < 0.25:
                col.abort_staged()
            else:
                _commit_za(col)
                state = staged
            assert all(torch.equal(col.read_slice(r, b), exp) for (r, b), exp in state.items())
        assert len(col._retired) <= 12
    finally:
        for c in (col, kappa, tris_col, mat_col, ping, inf_col):
            c.destroy()


def test_range_work_schedule_resolution():
    N_R, N_B, N_PROBES = 3, 4, 24

    @qd.kernel
    def resolve(
        r_o: qd.types.ndarray(), b_o: qd.types.ndarray(), l_o: qd.types.ndarray(), st: T.RangeWorkScheduleState
    ):
        for i in range(r_o.shape[0]):
            r_o[i], b_o[i], l_o[i] = T.func_resolve_work_item(i, st)

    sched, out = T.RangeWorkSchedule(N_R, N_B), torch.zeros((3, N_PROBES), dtype=gs.tc_int, device=gs.device)
    resolve(*out, sched.state)
    assert sched.total_items == 0 and torch.equal(out, torch.full_like(out, -1))
    n_comp, c_single = (
        len(resolve._primal._materialized_kernels),
        torch.zeros((N_R, N_B), dtype=gs.tc_int, device=gs.device),
    )
    c_single[2, 3], exp = 5, None
    for counts in (c_single, _i32([[3, 0, 0, 1], [0, 0, 0, 0], [0, 2, 0, 4]])):
        sched.stage(counts)
        with _ZeroAlloc():
            sched.commit()
        flat = counts.cpu().numpy().reshape(-1)
        act, n_items = np.flatnonzero(flat), int(flat.sum())
        exp = np.full((3, N_PROBES), -1, dtype=gs.np_int)
        exp[0, :n_items], exp[1, :n_items] = np.repeat(act // N_B, flat[act]), np.repeat(act % N_B, flat[act])
        exp[2, :n_items] = np.concatenate([np.arange(n) for n in flat[act]])
        resolve(*out, sched.state)
        assert sched.total_items == n_items
        assert_equal(out, exp)
    sched.stage(torch.ones((N_R, N_B), dtype=gs.tc_int, device=gs.device))
    sched.abort()
    resolve(*out, sched.state)
    assert_equal(out, exp)
    assert len(resolve._primal._materialized_kernels) == n_comp
    with torch.inference_mode():
        sched.stage(_i32([[1, 0, 0, 0], [0, 2, 0, 0], [0, 0, 0, 0]]))
        sched.commit()
    assert sched.total_items == 3


def test_region_registry_batch_abort_and_reset():
    N_ENVS, FIXED_V = 3, 5
    m0, m1 = create_grid(size=(1.0, 1.0), n_cells=(2, 1)), create_grid(size=(1.0, 1.0), n_cells=(1, 1))
    mk = lambda p, t, s=True: T.EntityTopology(len(p), len(t), t, T.unique_sorted_edges(t), p, 0, s)  # noqa: E731
    topos = [mk(_f(m.vertices), _i32(m.faces)) for m in (m0, m1)]
    reg = T.RegionRegistry(N_ENVS, FIXED_V, ["cloth_a", "cloth_b"], topos)
    assert reg.region_by_entity == {"cloth_a": 1, "cloth_b": 2} and reg.n_regions == 3
    assert_equal(reg.vert_offsets, [[0, 0, 0], [5, 5, 5], [11, 11, 11]])
    assert_equal(reg.env_total_verts, [15, 15, 15])
    m0_v, m1_v = _f(m0.vertices), _f(m1.vertices)
    split_v = torch.cat((m0_v, m0_v[_i32([0, 3, 1]).long()].mean(dim=0, keepdim=True)), dim=0)
    split_t, del_t = _i32([[0, 2, 3], [0, 3, 6], [3, 1, 6], [1, 0, 6], [2, 4, 5], [2, 5, 3]]), _i32([[0, 1, 2]])
    snaps = {(1, 1): mk(split_v, split_t, False), (2, 2): mk(m1_v[:3], del_t, False)}
    counts = {(1, 1): (7, 6, 12), (2, 2): (3, 1, 3)}
    reg.begin_batch(counts, snaps)
    assert_equal(reg.pending_vert_offsets, [[0, 0, 0], [5, 5, 5], [11, 12, 11]])
    assert_equal(reg.pending_env_is_mutated, [False, True, True])
    assert_equal(reg.pending_env_epoch, [0, 1, 1])
    assert_equal(reg.env_is_mutated, False)
    reg.abort_batch()
    assert not reg.is_batch_pending and reg.pending_env_epoch is None
    for c_bad, s_bad, pat in (
        ({(0, 1): (5, 0, 0)}, {(0, 1): snaps[(1, 1)]}, "no mutable region"),
        ({(1, N_ENVS): (7, 6, 12)}, {(1, N_ENVS): snaps[(1, 1)]}, "no mutable region"),
        ({(1, 1): (7, 6, 11)}, {(1, 1): snaps[(1, 1)]}, "disagree"),
        (counts, {(1, 1): snaps[(1, 1)]}, "same slots"),
    ):
        with pytest.raises(ValueError, match=pat):
            reg.begin_batch(c_bad, s_bad)
    with torch.inference_mode():
        reg.begin_batch(counts, snaps)
        with _ZeroAlloc():
            reg.commit_batch()
    assert reg.version == 1 and not reg.env_epoch.is_inference()
    assert reg.get_topology(2, 1).is_shared and reg.get_topology(2, 1).tris is topos[1].tris
    assert not reg.get_topology(1, 1).is_shared and torch.equal(reg.get_topology(1, 1).tris, split_t)
    assert torch.equal(reg.env_epoch, _i32([0, 1, 1])) and torch.equal(reg.env_total_verts, _i32([15, 16, 14]))
    assert_equal(reg.env_is_mutated, [False, True, True])
    assert_equal(reg.region_is_shared, [[True, True, True], [True, False, True], [True, True, False]])
    assert_equal(reg.envs_state.is_mutated, [False, True, True])
    assert_equal(reg.envs_state.epoch, [0, 1, 1])
    reg.reset_envs(_i32([1]))
    assert (
        reg.version == 2
        and reg.get_topology(1, 1).tris is topos[0].tris
        and torch.equal(reg.get_topology(2, 2).tris, del_t)
    )
    assert (
        torch.equal(reg.env_epoch, _i32([0, 0, 1])) and not bool(reg.env_is_mutated[1]) and bool(reg.env_is_mutated[2])
    )
    reg.reset_envs([0])
    assert reg.version == 2
    with pytest.raises(ValueError, match="must lie in"):
        reg.reset_envs([N_ENVS])
    with pytest.raises(TypeError):
        reg.reset_envs(torch.tensor([0], dtype=torch.complex64, device=gs.device))


@pytest.mark.no_init
def test_topo_hygiene_and_zero_numpy():
    for path in sorted(pathlib.Path(T.__file__).parent.glob("*.py")):
        src = path.read_text(encoding="utf-8")
        assert src.isascii(), f"Non-ASCII in {path.name}"
        for tok in ("qd_to_numpy", "from_numpy", "tensor_to_array", "hasattr", "except Exception"):
            assert tok not in src, f"Forbidden token {tok!r} in {path.name}"
        for node in ast.walk(ast.parse(src, filename=str(path))):
            if isinstance(node, ast.Import):
                assert all(a.name.split(".")[0] != "numpy" for a in node.names), path.name
            elif isinstance(node, ast.ImportFrom):
                assert (node.module or "").split(".")[0] != "numpy", path.name
