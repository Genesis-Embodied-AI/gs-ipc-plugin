"""PR 4 tests for unified ContactModel/ContactSystem shared physics and lean zero-NumPy ContactTopoState."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

import quadrants as qd

import genesis as gs
from genesis.utils.data import ENVS
from genesis.utils.misc import qd_from_torch, qd_to_torch
from gs_ipc.contact import Adhesion, ContactPair
from gs_ipc.coupler import contact_model as cm, contact_system as cs, contact_topo_state as ct
from gs_ipc.numerics.newton import NewtonEnvsState, NewtonStages
from gs_ipc.numerics.newton_rows import NewtonRowsState, grow_newton_rows
from gs_ipc.options import IPCCouplerOptions
from gs_ipc.topo import transform as cow_t


def _dev_t(data, dtype=None) -> torch.Tensor:
    return torch.as_tensor(data, dtype=gs.tc_float if dtype is None else dtype, device=gs.device).contiguous()


def _write_live(col, r: int, env: int, data: torch.Tensor) -> None:
    col._write_items(col._pool, col._begin[r * col._n_envs + env], _dev_t(data, data.dtype))


def _make_surface(pos, tris, *, th=0.0, d_hat=0.02, el=0, body=0, tag=0, part=ct.FEM_PARTITION_IDX):
    rp, tr = _dev_t(pos), _dev_t(tris, gs.tc_int)
    d = cow_t.derive_shell_region(rp, tr, thickness=0.001, rho=1000.0, bending=None, bending_E=0.0)
    nv, nt, nf, ni = rp.shape[0], tr.shape[0], gs.np_float, gs.np_int
    a = lambda t, dt: t.detach().cpu().numpy().astype(dt, copy=False)  # noqa: E731
    v_args = (np.full(nv, th, nf), np.full(nv, d_hat, nf), a(d.vertices_area_weight, nf))
    i_args = (np.full(nv, el, ni), np.full(nv, body, ni), np.full(nv, tag, ni))
    e_args = (a(d.edges_verts_idx, ni), a(d.edges_area_weight, nf), a(d.edges_rest_length_sq, nf))
    t_args = (a(d.triangles_verts_idx, ni), a(d.triangles_area_weight, nf), np.full(nt, True, bool))
    surf = cs.SurfacePrimitives(*v_args, *i_args, *e_args, *t_args)
    kw = dict(shell_thickness=0.001, contact_thickness=th, d_hat=d_hat, rho=1000.0, element_idx=el, body_idx=body)
    pt, eo, to = _dev_t([part] * nv, gs.tc_int), d.edges_owned_verts_idx, d.triangles_owned_edges_idx
    return ct.RegionSurfaceTemplate(surf, pt, eo, to, tag=tag, rest_pos=rp, **kw), surf, rp, tr


def _concat_surfaces(surfs):
    vo, es, ts = 0, [], []
    for s in surfs:
        es.append(s.edges_verts_idx + vo)
        ts.append(s.triangles_verts_idx + vo)
        vo += len(s.vertices_body_idx)
    cat = lambda k: np.concatenate([getattr(s, k) for s in surfs], 0)  # noqa: E731
    vk = ("vertices_thickness", "vertices_d_hat", "vertices_area_weight", "vertices_element_idx", "vertices_body_idx")
    ek, tk = ("edges_area_weight", "edges_rest_length_sq"), ("triangles_area_weight", "triangles_is_shell")
    return cs.SurfacePrimitives(
        *(cat(k) for k in (*vk, "vertices_tag")),
        np.concatenate(es, 0),
        *(cat(k) for k in ek),
        np.concatenate(ts, 0),
        *(cat(k) for k in tk),
    )


def _coo(row, col, val, nr: int, nc: int) -> cow_t.CooMatrix:
    r, c, v = _dev_t(row, gs.tc_int), _dev_t(col, gs.tc_int), _dev_t(val)
    return cow_t.CooMatrix(r, c, v, _dev_t(r.shape[0], gs.tc_int), _dev_t(nr, gs.tc_int), _dev_t(nc, gs.tc_int))


def _id_vt(rp, tris):
    nv, nt = rp.shape[0], tris.shape[0]
    iv, it = torch.arange(nv, dtype=gs.tc_int, device=gs.device), torch.arange(nt, dtype=gs.tc_int, device=gs.device)
    ov, ot = torch.ones(nv, dtype=gs.tc_float, device=gs.device), torch.ones(nt, dtype=gs.tc_float, device=gs.device)
    tt = cow_t.TopoTransform()
    tt.register(cow_t.VERT, _coo(iv, iv, ov, nv, nv))
    tt.register(cow_t.TRI, _coo(it, it, ot, nt, nt), tris.to(gs.tc_int))
    return cow_t.validate_entity_transform(tt, nv, nt, rp, tris.to(gs.tc_int))


def _split_quad_vt(rp, tris):
    tt = cow_t.TopoTransform()
    vr, vc = [0, 1, 2, 3, 4, 4, 4, 4], [0, 1, 2, 3, 0, 1, 2, 3]
    tt.register(cow_t.VERT, _coo(vr, vc, [1, 1, 1, 1, 0.25, 0.25, 0.25, 0.25], 5, 4))
    nt = _dev_t([[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]], gs.tc_int)
    tt.register(cow_t.TRI, _coo([0, 1, 2, 3], [0, 0, 1, 1], [0.5] * 4, 4, 2), nt)
    return cow_t.validate_entity_transform(tt, 4, 2, rp, tris.to(gs.tc_int))


def _quad_mesh(z: float, dx: float = 0.0, size: float = 0.2):
    return [[dx, 0.0, z], [dx + size, 0.0, z], [dx + size, size, z], [dx, size, z]], [[0, 1, 2], [0, 2, 3]]


def _hp_nd(z: float, n_envs: int = 1):
    hp_p = qd.Vector.ndarray(3, gs.qd_float, shape=(1, n_envs))
    hp_n = qd.Vector.ndarray(3, gs.qd_float, shape=(1, n_envs))
    qd_from_torch(hp_p, _dev_t([[[0.0, 0.0, z]] * n_envs]))
    qd_from_torch(hp_n, _dev_t([[[0.0, 0.0, 1.0]] * n_envs]))
    return hp_p, hp_n


@qd.kernel
def _k_cow_init_eval_asm(
    d: qd.RuntimeTyped,
    hp: qd.types.ndarray(),
    hn: qd.types.ndarray(),
    err: qd.types.ndarray(),
    en: qd.types.ndarray(),
    m: qd.types.ndarray(),
    rows: NewtonRowsState,
    t: qd.template(),
):
    t.func_init_solve(d, hp, hn, err)
    t.func_eval_energy(d, hp, hn, en, m)
    t.func_assemble_to_rows(0, rows, d, hp, hn)


@qd.kernel
def _k_cow_eval(
    d: qd.RuntimeTyped,
    hp: qd.types.ndarray(),
    hn: qd.types.ndarray(),
    en: qd.types.ndarray(),
    m: qd.types.ndarray(),
    t: qd.template(),
):
    t.func_eval_energy(d, hp, hn, en, m)


@qd.kernel
def _k_cow_filter(
    d: qd.RuntimeTyped,
    hp: qd.types.ndarray(),
    hn: qd.types.ndarray(),
    m: qd.types.ndarray(),
    a: qd.types.ndarray(),
    t: qd.template(),
):
    t.func_filter_step(d, hp, hn, m, a)


@qd.kernel
def _k_cow_adapt(d: qd.RuntimeTyped, envs: NewtonEnvsState, t: qd.template()):
    t.func_adapt_parameters(d, envs)


@qd.kernel
def _k_static_search(d: qd.RuntimeTyped, st: qd.types.ndarray(), c: qd.template(), sw: qd.template()):
    c.func_search(d, st, c.broad_phase.tree_config, c.broad_phase.groups_tree_config, sw)


@qd.kernel(graph=True)
def _k_static_eval_asm(
    d: qd.RuntimeTyped,
    err: qd.types.ndarray(),
    en: qd.types.ndarray(),
    m: qd.types.ndarray(),
    rows: NewtonRowsState,
    envs: NewtonEnvsState,
    c: qd.template(),
):
    c.func_init_solve(d, err)
    c.func_eval_energy(en, m, d)
    c.func_assemble(rows, envs, d)


@qd.kernel
def _k_static_filter(d: qd.RuntimeTyped, m: qd.types.ndarray(), a: qd.types.ndarray(), c: qd.template()):
    c.func_filter_step(m, a, d)


@qd.kernel
def _k_static_evolve(d: qd.RuntimeTyped, envs: NewtonEnvsState, err: qd.types.ndarray(), c: qd.template()):
    c.func_evolve(envs, d, err)


@dataclass(frozen=True)
class _DummyFemDyn:
    env_is_mutated: qd.Tensor
    n_clean_envs: qd.Tensor


@dataclass(frozen=True)
class _DummyCowDyn:
    contact: cs.ContactDynamic
    fem: _DummyFemDyn


def _search_static(csys, is_swept: bool, cow_fem=None):
    st = _dev_t(0, gs.tc_int)
    while True:
        _k_static_search(_DummyCowDyn(csys.dynamic, cow_fem) if cow_fem else csys.dynamic, st, csys, is_swept)
        if not int(st.item()):
            return
        csys.grow_search()
        st.zero_()


def _search_cow(topo, is_swept: bool) -> int:
    st, n_grows = _dev_t(0, gs.tc_int), 0
    while True:
        ct.kernel_cow_contact_search(topo.dynamic, st, topo, is_swept)
        if not int(st.item()):
            return n_grows
        assert topo.grow_search()
        n_grows += 1
        st.zero_()


def _make_dummy_hp_dyn(n_envs: int, z: float):
    gp = qd.Vector.field(3, gs.qd_float, shape=(1, n_envs))
    gq = qd.Vector.field(4, gs.qd_float, shape=(1, n_envs))
    gd = qd.Vector.field(4, gs.qd_float, shape=(1,))
    gp.from_numpy(np.tile(np.array([0.0, 0.0, z], gs.np_float), (1, n_envs, 1)))
    gq.from_numpy(np.tile(np.array([1.0, 0.0, 0.0, 0.0], gs.np_float), (1, n_envs, 1)))
    gd.from_numpy(np.array([[0.0, 0.0, 1.0, 0.0]], gs.np_float))

    class _W:
        def __init__(self, **kw):
            self.__dict__.update(kw)

    return _W(geoms=_W(pos=gp, quat=gq)), _W(geoms=_W(data=gd))


def _build_static_cs(n_envs, dt, surfs, mu, res, parts, screws, *, hp=None, adh_pairs=None, has_cow=False):
    full = _concat_surfaces(surfs)
    nv, nt = len(full.vertices_body_idx), len(full.triangles_verts_idx)
    model = cm.RCCAdhesiveContactModel(n_envs, nv, nt, adh_pairs) if adh_pairs else cm.IPCContactModel()
    hg, he, ds, di = ([0], [0], *_make_dummy_hp_dyn(n_envs, hp)) if hp is not None else ([], [], None, None)
    args = (n_envs, dt, parts[0] if hp is not None else 0, full, mu, res, hg, he, ds, di, model, IPCCouplerOptions())
    csys = cs.ContactSystem(*args, has_cow_topology=has_cow)
    for cnt, sc in zip(parts, screws):
        csys.add_vertex_partition(cnt, is_screw_path=sc)
    csys.build(NewtonStages())
    return csys, full, model


def _dense_hess(rows: NewtonRowsState, n_t: int, n_dofs: int) -> torch.Tensor:
    H = torch.zeros((n_dofs, n_dofs), dtype=gs.tc_float, device=gs.device)
    if n_t == 0:
        return H
    r = qd_to_torch(rows.matrix.triplets_row_idx, copy=False)[:n_t].to(torch.int64)
    c = qd_to_torch(rows.matrix.triplets_col_idx, copy=False)[:n_t].to(torch.int64)
    v = qd_to_torch(rows.matrix.triplets_value, copy=False)[: n_t * 9].reshape(n_t, 3, 3)
    for k in range(n_t):
        ri, ci, blk = int(r[k].item()), int(c[k].item()), v[k]
        H[ri : ri + 3, ci : ci + 3] += blk
        if ri != ci:
            H[ci : ci + 3, ri : ri + 3] += blk.T
    return H


@pytest.mark.no_init
def test_zero_numpy_hygiene_and_no_shadow_files():
    root = Path(__file__).resolve().parents[1] / "gs_ipc"
    assert not (root / "coupler" / "contact_cow.py").exists() and not (root / "coupler" / "adhesion_cow.py").exists()
    cts_src = (root / "coupler" / "contact_topo_state.py").read_text(encoding="utf-8")
    for bad in ("import numpy", "qd_to_numpy", "from_numpy", "tensor_to_array"):
        assert bad not in cts_src
    files = (
        "coupler/contact_topo_state.py",
        "coupler/contact_model.py",
        "coupler/contact_system.py",
        "ipc/broad_phase.py",
    )
    for rel in files:
        txt = (root / rel).read_text(encoding="utf-8")
        assert (
            txt.isascii()
            and "hasattr(" not in txt
            and "except Exception" not in txt
            and "except BaseException" not in txt
        )


def test_broad_phase_parity_and_refit():
    r0, s0, rp0, _ = _make_surface(*_quad_mesh(0.0), d_hat=0.05, body=0, tag=7, part=ct.PROXY_PARTITION_IDX)
    r1, s1, rp1, tr1 = _make_surface(*_quad_mesh(0.02, dx=0.05), d_hat=0.05, body=1, tag=0)
    r2, s2, rp2, _ = _make_surface(*_quad_mesh(0.04, dx=0.02), d_hat=0.05, body=2, tag=0)
    mu, res = np.zeros((1, 1), gs.np_float), np.full((1, 1), 1e5, gs.np_float)
    kw = dict(init_pair_capacity=1, init_bvh_hits_capacity=1)
    topo, csys = ct.ContactTopoState(2, 0.01, (r0, r1, r2), _dev_t(mu), _dev_t(res), **kw), None
    try:
        topo.stage_commit({(1, 1): _id_vt(rp1, tr1)})
        topo.commit_staged()
        assert _search_cow(topo, False) >= 1 and bool(qd_to_torch(topo._bvh_active.tree_is_built, copy=False)[1].item())
        assert _search_cow(topo, False) == 0 and bool(
            qd_to_torch(topo._bvh_active.tree_is_refit_only, copy=False)[1].item()
        )

        csys, _, _ = _build_static_cs(2, 0.01, (s0, s1, s2), mu, res, (4, 4, 4), (False, False, False), has_cow=True)
        all_p = torch.cat((rp0, rp1, rp2), 0)[:, None, :].expand(-1, 2, 3).contiguous()
        qd_from_torch(csys.contact_state.vertices.pos, all_p)
        qd_from_torch(csys.contact_state.vertices.pos_lagged, all_p)
        _search_static(csys, False, _DummyFemDyn(_dev_t([False, True], gs.tc_bool), _dev_t(1, gs.tc_int)))
        n_pt_s, n_ee_s = [int(x) for x in qd_to_torch(csys.pairs.n_pairs, copy=False).tolist()]
        pt_s = qd_to_torch(csys.pairs.pt_idx, copy=False)[:n_pt_s].tolist()
        ee_s = qd_to_torch(csys.pairs.ee_idx, copy=False)[:n_ee_s].tolist()
        assert all(p[0] == 0 for p in pt_s) and all(p[0] == 0 for p in ee_s)

        v_off = [0, 4, 8]
        e_off = [0, len(s0.edges_verts_idx), len(s0.edges_verts_idx) + len(s1.edges_verts_idx)]
        t_off = [0, len(s0.triangles_verts_idx), len(s0.triangles_verts_idx) + len(s1.triangles_verts_idx)]
        n_pt_c, n_ee_c = [int(x) for x in qd_to_torch(topo.pairs.n_pairs, copy=False).tolist()]
        pt_l = qd_to_torch(topo.pairs.pt_idx, copy=False)[:n_pt_c].tolist()
        ee_l = qd_to_torch(topo.pairs.ee_idx, copy=False)[:n_ee_c].tolist()
        pt_c = {(v_off[ra] + pa, t_off[rb] + pb) for _, ra, pa, rb, pb in pt_l}
        ee_c = {tuple(sorted((e_off[ra] + pa, e_off[rb] + pb))) for _, ra, pa, rb, pb in ee_l}
        assert pt_c == {(pa, pb) for _, pa, pb in pt_s} and len(pt_c) > 0
        assert ee_c == {tuple(sorted((pa, pb))) for _, pa, pb in ee_s} and len(ee_c) > 0
    finally:
        topo.destroy()
        if csys is not None:
            csys.destroy()


def test_energy_grad_hess_fd_and_static_parity():
    r0, s0, rp0, _ = _make_surface(*_quad_mesh(0.05), th=0.002, d_hat=0.04, body=0, tag=5, part=ct.PROXY_PARTITION_IDX)
    r1, s1, rp1, tr1 = _make_surface(*_quad_mesh(0.075, dx=0.04), th=0.002, d_hat=0.04, body=1, tag=0)
    mu, res, dt = np.array([[0.3]], gs.np_float), np.array([[2e5]], gs.np_float), 0.01
    adh = Adhesion(Cn=50.0, Ct=20.0, W=0.2, eta=1.0, bonding_rate=2.0, beta0=0.4, rest_gap_ratio=0.5)
    ap = ((ContactPair(0.3, 2e5, adh),),)
    kw = dict(halfplanes_element_idx=(0,), adhesion_element_pairs=ap, init_proxy_blocks_capacity=1)
    topo, csys = ct.ContactTopoState(1, dt, (r0, r1), _dev_t(mu), _dev_t(res), **kw), None
    try:
        pl0, pl1 = rp0.clone(), rp1.clone()
        pos0, pos1 = rp0 + _dev_t([[0.001, -0.0005, 0.001]] * 4), rp1 + _dev_t([[-0.002, 0.001, -0.004]] * 4)
        cmap = {(0, 0): {"pos": pos0, "pos_lagged": pl0}, (1, 0): {"pos": pos1, "pos_lagged": pl1}}
        topo.stage_commit({(1, 0): _id_vt(rp1, tr1)}, clean_contact_state=cmap)
        topo.commit_staged()
        _write_live(topo.cols["dof_idx"], 1, 0, _dev_t([0, 3, 6, 9], gs.tc_int))
        _search_cow(topo, False)
        topo.ensure_lagged_capacity()

        hp_p, hp_n = _hp_nd(0.05)
        err, en, mask = _dev_t([0], gs.tc_int), _dev_t([0.0]), _dev_t([True], gs.tc_bool)
        rows = grow_newton_rows(12, 256, 1, 0, None, [])
        rows.gradient.fill(0.0)
        _k_cow_init_eval_asm(topo.dynamic, hp_p, hp_n, err, en, mask, rows, topo)
        assert int(err[0].item()) == 0 and topo.grow_proxy_blocks()
        rows.gradient.fill(0.0)
        en.zero_()
        _k_cow_init_eval_asm(topo.dynamic, hp_p, hp_n, err, en, mask, rows, topo)
        e_cow, g_fem_cow = float(en[0].item()), qd_to_torch(rows.gradient, copy=False)[:12].clone()
        g_r0_cow = topo.cols["gradient"].read_slice_torch(0, 0).clone()
        g_r1_cow = topo.cols["gradient"].read_slice_torch(1, 0).clone()
        nt_f = int(qd_to_torch(topo.proxy_blocks.n_fem_triplets, copy=False).item())
        H_fem_cow = _dense_hess(rows, nt_f, 12)
        assert torch.allclose(g_fem_cow, g_r1_cow.reshape(-1), atol=1e-12, rtol=1e-12)
        n_pb = int(qd_to_torch(topo.proxy_blocks.n_blocks, copy=False).item())
        assert n_pb > 0
        for _, ra, va, rb, vb in qd_to_torch(topo.proxy_blocks.entry_idx, copy=False)[:n_pb].tolist():
            assert not (ra == 0 and rb == 1) and not (ra == 0 and rb == 0 and va > vb)

        csys, _, _ = _build_static_cs(1, dt, (s1, s0), mu, res, (4, 4), (False, False), hp=0.05, adh_pairs=ap)
        qd_from_torch(csys.contact_state.vertices.pos, torch.cat((pos1, pos0), 0)[:, None, :].contiguous())
        qd_from_torch(csys.contact_state.vertices.pos_lagged, torch.cat((pl1, pl0), 0)[:, None, :].contiguous())
        _search_static(csys, False)
        csys.ensure_lagged_capacity()
        csys._alloc_blocks(512)
        err_s, en_s, envs_s = _dev_t([0], gs.tc_int), _dev_t([0.0]), NewtonEnvsState(sizes={ENVS: 1})
        envs_s.is_active.fill(True)
        _k_static_eval_asm(csys.dynamic, err_s, en_s, mask, rows, envs_s, csys)
        assert int(err_s[0].item()) == 0 and abs(e_cow - float(en_s[0].item())) < 1e-10
        g_st = qd_to_torch(csys.contact_state.vertices.gradient, copy=False)[:, 0, :]
        assert torch.max(torch.abs(g_r1_cow - g_st[:4])).item() < 1e-10
        assert torch.max(torch.abs(g_r0_cow - g_st[4:])).item() < 1e-10

        eps, g_fd = 1e-6, torch.zeros(12, dtype=gs.tc_float, device=gs.device)
        for d_i in range(12):
            for sgn in (1.0, -1.0):
                p_p = pos1.clone()
                p_p[d_i // 3, d_i % 3] += sgn * eps
                _write_live(topo.cols["pos"], 1, 0, p_p)
                en.zero_()
                _k_cow_eval(topo.dynamic, hp_p, hp_n, en, mask, topo)
                g_fd[d_i] += sgn * en[0] / (2.0 * eps)
        _write_live(topo.cols["pos"], 1, 0, pos1)
        assert torch.max(torch.abs(g_fem_cow - g_fd)).item() / max(float(g_fem_cow.abs().max().item()), 1.0) < 1e-6
        assert torch.allclose(H_fem_cow, H_fem_cow.T, atol=1e-12)
        assert float(torch.linalg.eigvalsh(H_fem_cow).min().item()) >= -1e-9

        envs_s.is_energy_dirty.fill(False)
        kap = topo.cols["kappa"].read_slice_torch(1, 0).clone()
        kap[:, 2] = 1e-4
        _write_live(topo.cols["kappa"], 1, 0, kap)
        _k_cow_adapt(topo.dynamic, envs_s, topo)
        assert bool(qd_to_torch(envs_s.is_energy_dirty, copy=False)[0].item())
        assert float(topo.cols["kappa"].read_slice_torch(1, 0)[0, 0].item()) > 1.0
    finally:
        topo.destroy()
        if csys is not None:
            csys.destroy()


def test_ccd_and_screw_path_parity():
    r0, s0, rp0, _ = _make_surface(*_quad_mesh(0.0), th=0.002, d_hat=0.06, body=0, tag=5, part=ct.PROXY_PARTITION_IDX)
    r1, s1, rp1, tr1 = _make_surface(*_quad_mesh(0.05, dx=0.02), th=0.002, d_hat=0.06, body=1, tag=0)
    mu, res = np.zeros((1, 1), gs.np_float), np.full((1, 1), 1e5, gs.np_float)
    kw = dict(halfplanes_element_idx=(0,), has_screw_paths=True)
    topo, csys = ct.ContactTopoState(1, 0.01, (r0, r1), _dev_t(mu), _dev_t(res), **kw), None
    try:
        topo.stage_commit({(1, 0): _id_vt(rp1, tr1)})
        topo.commit_staged()
        disp0, disp1 = _dev_t([[0.0, 0.0, 0.03]] * 4), _dev_t([[0.0, 0.0, -0.06]] * 4)
        sp0 = _dev_t([[[0.1, 0.1, 0.0], [0.0, 0.0, 0.03], [0.3, 0.1, 0.0]]] * 4)
        _write_live(topo.cols["displacement"], 0, 0, disp0)
        _write_live(topo.cols["displacement"], 1, 0, disp1)
        _write_live(topo.cols["screw_paths"], 0, 0, sp0)
        _search_cow(topo, False)
        _search_cow(topo, True)
        hp_p, hp_n = _hp_nd(-0.05)
        mask, alpha_c = _dev_t([True], gs.tc_bool), _dev_t([1.0])
        _k_cow_filter(topo.dynamic, hp_p, hp_n, mask, alpha_c, topo)
        toi_c = float(alpha_c[0].item())
        assert 0.0 < toi_c < 1.0

        csys, _, _ = _build_static_cs(1, 0.01, (s1, s0), mu, res, (4, 4), (False, True), hp=-0.05)
        qd_from_torch(csys.contact_state.vertices.pos, torch.cat((rp1, rp0), 0)[:, None, :].contiguous())
        qd_from_torch(csys.contact_state.vertices.displacement, torch.cat((disp1, disp0), 0)[:, None, :].contiguous())
        qd_from_torch(csys.contact_state.halfplanes.pos, _dev_t([[[0.0, 0.0, -0.05]]]))
        qd_from_torch(csys.contact_state.halfplanes.normal, _dev_t([[[0.0, 0.0, 1.0]]]))
        sc_full = torch.zeros((8, 1, 3, 3), dtype=gs.tc_float, device=gs.device)
        sc_full[4:, 0] = sp0
        qd_from_torch(csys.screw_paths.pivot, sc_full[:, :, 0, :].contiguous())
        qd_from_torch(csys.screw_paths.pivot_displacement, sc_full[:, :, 1, :].contiguous())
        qd_from_torch(csys.screw_paths.rotation, sc_full[:, :, 2, :].contiguous())
        _search_static(csys, True)
        alpha_s = _dev_t([1.0])
        _k_static_filter(csys.dynamic, mask, alpha_s, csys)
        assert abs(toi_c - float(alpha_s[0].item())) < 1e-10
    finally:
        topo.destroy()
        if csys is not None:
            csys.destroy()


def test_staged_and_live_et_intersections(monkeypatch):
    r0, _, rp0, _ = _make_surface(*_quad_mesh(0.0), body=0, tag=5, part=ct.PROXY_PARTITION_IDX)
    r1, _, rp1, tr1 = _make_surface(*_quad_mesh(0.1), body=1, tag=0)
    r2, _, rp2, _ = _make_surface(*_quad_mesh(0.25), body=2, tag=0)
    topo = ct.ContactTopoState(1, 0.01, (r0, r1, r2), _dev_t([[0.0]]), _dev_t([[1e5]]))
    try:
        topo.stage_commit({(1, 0): _split_quad_vt(rp1, tr1)})
        assert topo.find_staged_intersections([0]) is None
        topo.abort_staged()
        assert not bool(topo.env_is_mutated[0].item())

        pierce_pos1 = rp1.clone()
        pierce_pos1[2, 2] = 0.35
        cmap = {(0, 0): {"pos": rp0}, (1, 0): {"pos": pierce_pos1}, (2, 0): {"pos": rp2}}
        topo.stage_commit({(1, 0): _id_vt(rp1, tr1)}, clean_contact_state=cmap)
        hit = topo.find_staged_intersections([0], clean_contact_state=cmap)
        assert hit is not None and hit[0] == 0 and {hit[1], hit[3]} == {1, 2}
        topo.abort_staged()
        assert not bool(topo.env_is_mutated[0].item())

        proxy_p = _dev_t([[0.05, 0.05, 0.0], [0.15, 0.05, 0.2], [0.15, 0.15, 0.2], [0.05, 0.15, 0.0]])
        topo.stage_commit({(1, 0): _id_vt(rp1, tr1)})
        kw = dict(clean_contact_state={(0, 0): {"proxy_pos": proxy_p}}, n_imm_fem_verts=0, n_proxy_verts=4)
        hit_p = topo.find_staged_intersections([0], **kw)
        assert hit_p is not None and {hit_p[1], hit_p[3]} == {0, 1}
        topo.commit_staged()
        assert topo.find_intersections_mutated().shape[0] == 0
        # m1: repeated queries after warmup reuse persistent _query_hits without growing _retired
        n_ret = len(topo._retired)
        for _ in range(10):
            assert topo.find_intersections_mutated().shape[0] == 0
        assert len(topo._retired) == n_ret
        _write_live(topo.cols["pos"], 1, 0, pierce_pos1)
        hits_ref = topo.find_intersections_mutated()
        assert hits_ref.shape[0] > 1
        # R2-1: OOM while growing _query_hits leaves _query_hits as None and recovers cleanly
        old_qh, topo._query_hits = topo._query_hits, None
        ct._retire_into([], old_qh)
        topo._query_hits = ct.dbvh.RegionBVHHits(sizes={ct.dbvh.REGION_HITS: 1})
        orig_hits_cls = ct.dbvh.RegionBVHHits

        def _oom_hits(*a, **kw):
            raise torch.OutOfMemoryError("injected OOM")

        monkeypatch.setattr(ct.dbvh, "RegionBVHHits", _oom_hits)
        with pytest.raises(torch.OutOfMemoryError):
            topo.find_intersections_mutated()
        assert topo._query_hits is None
        monkeypatch.setattr(ct.dbvh, "RegionBVHHits", orig_hits_cls)
        hits_rec = topo.find_intersections_mutated()
        assert topo._query_hits is not None and hits_rec.shape[0] == hits_ref.shape[0]
    finally:
        topo.destroy()


def test_adhesion_migration_evolution_parity_and_reset():
    r0, s0, rp0, _ = _make_surface(*_quad_mesh(0.0), d_hat=0.05, body=0, tag=5, part=ct.PROXY_PARTITION_IDX)
    r1, s1, rp1, tr1 = _make_surface(*_quad_mesh(0.02, dx=0.02), d_hat=0.05, body=1, tag=0)
    mu, res = np.array([[0.2]], gs.np_float), np.array([[1e5]], gs.np_float)
    akw = dict(Cn=80.0, Ct=30.0, W=0.05, eta=0.5, bonding_rate=3.0, p0=0.0, beta0=0.5, rest_gap_ratio=0.5)
    ap = ((ContactPair(0.2, 1e5, Adhesion(**akw, sticky=(1, 1, 1, 0))),),)
    csys, _, model = _build_static_cs(2, 0.01, (s0, s1), mu, res, (4, 4), (False, False), adh_pairs=ap)
    topo = ct.ContactTopoState(2, 0.01, (r0, r1), _dev_t(mu), _dev_t(res), adhesion_element_pairs=ap)
    try:
        all_pl = torch.cat((rp0, rp1), 0)[:, None, :].expand(-1, 2, 3).contiguous()
        all_p = all_pl.clone()
        all_p[4:, :, 2] += 0.008
        qd_from_torch(csys.contact_state.vertices.pos, all_p)
        qd_from_torch(csys.contact_state.vertices.pos_lagged, all_pl)
        _search_static(csys, False)
        csys.ensure_lagged_capacity()
        csys._alloc_blocks(256)
        rows = grow_newton_rows(24, 256, 1, 0, None, [])
        err_s, en_s, mask2 = _dev_t([0, 0], gs.tc_int), _dev_t([0.0, 0.0]), _dev_t([True, True], gs.tc_bool)
        envs_st = NewtonEnvsState(sizes={ENVS: 2})
        envs_st.is_active.fill(True)
        _k_static_eval_asm(csys.dynamic, err_s, en_s, mask2, rows, envs_st, csys)
        _k_static_evolve(csys.dynamic, envs_st, err_s, csys)
        assert int(err_s.sum().item()) == 0

        topo.stage_commit({(1, 0): _id_vt(rp1, tr1), (1, 1): _id_vt(rp1, tr1)}, clean_contact_state=csys.contact_state)
        topo.commit_staged()
        for e in (0, 1):
            _write_live(topo.cols["dof_idx"], 1, e, _dev_t([12 * e + 3 * k for k in range(4)], gs.tc_int))
        _search_cow(topo, False)
        topo.ensure_lagged_capacity()
        err_c, en_c = _dev_t([0, 0], gs.tc_int), _dev_t([0.0, 0.0])
        hp, hn = topo.dummy_halfplanes_pos, topo.dummy_halfplanes_normal
        _k_cow_init_eval_asm(topo.dynamic, hp, hn, err_c, en_c, mask2, rows, topo)
        ct.kernel_cow_evolve(topo.dynamic, envs_st, err_c, topo)
        assert int(err_c.sum().item()) == 0
        k_c, b_c, _ = topo.adhesion_state.read_live_entries()
        live_s = qd_to_torch(model.adhesion_slots.key, copy=False) >= 0
        b_s = qd_to_torch(model.adhesion_slots.beta, copy=False)[live_s]
        assert int(k_c.shape[0]) == int(live_s.sum().item()) and k_c.shape[0] > 0
        assert torch.allclose(torch.sort(b_c).values, torch.sort(b_s).values, atol=1e-12)

        before_k, before_b, _ = topo.adhesion_state.read_live_entries()
        topo.stage_commit({(1, 0): _split_quad_vt(rp1, tr1)})
        topo.abort_staged()
        ak, ab, _ = topo.adhesion_state.read_live_entries()
        assert torch.equal(torch.sort(before_k).values, torch.sort(ak).values)
        assert torch.allclose(torch.sort(before_b).values, torch.sort(ab).values)

        topo.stage_commit({(1, 0): _split_quad_vt(rp1, tr1)})
        topo.commit_staged()
        mk, _, _ = topo.adhesion_state.read_live_entries()
        e_m, _, _, _, _ = ct.unpack_cow_adhesion_key(mk)
        assert int((e_m == 0).sum().item()) >= int((ct.unpack_cow_adhesion_key(before_k)[0] == 0).sum().item())

        ast = ct.CowAdhesionState(1, ap, init_capacity=8)
        try:
            k0 = ct.pack_cow_adhesion_key([0, 0], [1, 1], [0, 1], [0, 0], [0, 0])
            ast._publish(*ast._build_table(8, k0, _dev_t([0.3, 0.85]), _dev_t([10, 40], gs.tc_int)))
            tt_c, empty_t = cow_t.TopoTransform(), _dev_t([], gs.tc_int).reshape(0, 3)
            tt_c.register(cow_t.VERT, _coo([0, 0], [0, 1], [0.3, 0.7], 1, 2))
            tt_c.register(cow_t.TRI, _coo([], [], [], 0, 0), empty_t)
            old_p, fx = _dev_t([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]), _dev_t([True, True], gs.tc_bool)
            vt_col = cow_t.validate_entity_transform(tt_c, 2, 0, old_p, empty_t, old_is_fixed=fx)
            ast.stage_commit_migration({(1, 0): vt_col})
            ast.commit_migration()
            ck, cb, ct_l = ast.read_live_entries()
            assert ck.shape[0] == 1 and abs(float(cb[0].item()) - 0.85) < 1e-12 and int(ct_l[0].item()) == 40
        finally:
            ast.destroy()

        topo.reset_envs([0])
        assert not bool(topo.env_is_mutated[0].item()) and bool(topo.env_is_mutated[1].item())
        rk, _, _ = topo.adhesion_state.read_live_entries()
        re_e, _, _, _, _ = ct.unpack_cow_adhesion_key(rk)
        assert int((re_e == 0).sum().item()) == 0 and int((re_e == 1).sum().item()) > 0
    finally:
        topo.destroy()
        csys.destroy()


def test_zero_alloc_commit_inference_mode_and_validation():
    class _AllocGuard(TorchDispatchMode):
        def __init__(self):
            self.allocs = []

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            name = getattr(func, "__name__", str(func))
            if any(k in name for k in ("empty", "zeros", "ones", "full", "clone", "cat", "new_", "arange")):
                self.allocs.append(name)
            return func(*args, **(kwargs or {}))

    r0, _, rp0, _ = _make_surface(*_quad_mesh(0.0), body=0, tag=5, part=ct.PROXY_PARTITION_IDX)
    r1, _, rp1, tr1 = _make_surface(*_quad_mesh(0.1), body=1, tag=0)
    with torch.inference_mode():
        topo = ct.ContactTopoState(2, 0.01, (r0, r1), _dev_t([[0.1]]), _dev_t([[1e5]]))
        try:
            vt, id_vt = _split_quad_vt(rp1, tr1), _id_vt(rp1, tr1)
            ds_kw = dict(thickness=0.001, rho=1000.0, bending=None, bending_E=0.0)
            ds = cow_t.derive_shell_region(vt.new_rest_pos, vt.new_tris, **ds_kw)
            ds_id = cow_t.derive_shell_region(id_vt.new_rest_pos, id_vt.new_tris, **ds_kw)
            ds_scaled = cow_t.derive_shell_region(0.5 * vt.new_rest_pos, vt.new_tris, **ds_kw)
            # R2-2 / R3-1: mismatched, scaled, wrong-dtype/device/shape, or non-DerivedShellRegion raises ValueError
            bad_ds_cases = [
                (id_vt, ds),
                (vt, "bad"),
                (vt, ds_scaled),
                (vt, ds._replace(vertices_mass=ds.vertices_mass.to(torch.float32))),
                (id_vt, ds_id._replace(vertices_mass=ds_id.vertices_mass.reshape(4, 1))),
            ]
            if gs.device.type != "cpu":
                bad_ds_cases.append((vt, ds._replace(vertices_mass=ds.vertices_mass.cpu())))
            for bad_vt, bad_ds in bad_ds_cases:
                with pytest.raises(ValueError):
                    topo.stage_commit({(1, 0): bad_vt}, derived_shells={(1, 0): bad_ds})
            assert topo._staged_meta is None and not bool(topo.env_is_mutated[0].item())
            assert int(topo.n_verts[1, 0].item()) == 4
            topo.stage_commit({(1, 0): vt}, derived_shells={(1, 0): ds})
            assert topo.find_staged_intersections([0]) is None
            guard = _AllocGuard()
            with guard:
                topo.commit_staged()
            assert guard.allocs == [], f"commit_staged allocated tensors: {guard.allocs}"
            assert bool(topo.env_is_mutated[0].item()) and not bool(topo.env_is_mutated[1].item())
            topo.reset_envs(torch.tensor([0], dtype=torch.int8, device=gs.device))
            assert not bool(topo.env_is_mutated[0].item())
            for bad in (
                np.array([0.9]),
                [True],
                [-0.2],
                torch.tensor([0.0], dtype=torch.float32, device=gs.device),
                torch.tensor([True], dtype=torch.bool, device=gs.device),
                torch.tensor([0], dtype=torch.uint16, device=gs.device),
            ):
                with pytest.raises(TypeError):
                    topo.reset_envs(bad)
            if gs.device.type != "cpu":
                with pytest.raises(TypeError):
                    topo.reset_envs(torch.tensor([0], dtype=torch.int64, device="cpu"))
            with pytest.raises(ValueError):
                topo.reset_envs([2])
            with pytest.raises(ValueError):
                topo.stage_commit({(0, 0): _id_vt(rp0, tr1)})
            for bad_k in (
                True,
                0.5,
                np.array([0]),
                torch.tensor([0], dtype=torch.complex64, device=gs.device),
                torch.tensor([0], dtype=torch.uint16, device=gs.device),
            ):
                with pytest.raises(TypeError):
                    ct.pack_cow_adhesion_key(bad_k, 0, 0, 0, 0)
            if gs.device.type != "cpu":
                with pytest.raises(TypeError):
                    ct.pack_cow_adhesion_key(torch.tensor([0], dtype=torch.int64, device="cpu"), 0, 0, 0, 0)
            with pytest.raises(ValueError):
                ct.pack_cow_adhesion_key(-1, 0, 0, 0, 0)
            with pytest.raises(ValueError):
                ct.pack_cow_adhesion_key(ct.MAX_ADHESION_ENVS, 0, 0, 0, 0)
        finally:
            topo.destroy()
