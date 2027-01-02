"""Tests for shared `fem_terms` constitutive kernels and lean zero-NumPy `FEMTopoState`."""

from pathlib import Path
import re

import numpy as np
import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

import quadrants as qd

import genesis as gs
from genesis.engine.solvers.fem_solver import FEMState
from genesis.utils.data import ENVS
from genesis.utils.misc import qd_to_numpy, qd_to_torch, tensor_to_array
from gs_ipc.coupler import fem_system as fs_mod
from gs_ipc.coupler import fem_terms as ft
from gs_ipc.coupler import fem_topo_state as fts
from gs_ipc.materials import IPCCloth
from gs_ipc.numerics import newton as nw
from gs_ipc.numerics import newton_rows as nr
from gs_ipc.options import IPCCouplerOptions
import gs_ipc.topo as topo


@qd.kernel(graph=True)
def _k_predict(loops: qd.RuntimeTyped, fem_sys: qd.template(), cow_h: qd.template(), dyn: qd.RuntimeTyped):
    if qd.static(cow_h is not None):
        cow_h.func_predict(dyn)
    fem_sys.func_predict()


@qd.kernel
def _k_sync(fem_state: FEMState, env_mut: qd.types.ndarray(), use_mask: qd.template()):
    for i_v, i_b in fem_state.vertices.pos:
        if qd.static(not use_mask) or not env_mut[i_b]:
            fem_state.vertices.pos[i_v, i_b] = fem_state.vertices.pos_next[i_v, i_b]
            fem_state.vertices.vel[i_v, i_b] = fem_state.vertices.vel_next[i_v, i_b]


@qd.kernel
def _k_set_env(fem_state: FEMState, env: int, pos: qd.types.ndarray(), vel: qd.types.ndarray()):
    for i_v in range(pos.shape[0]):
        for c in qd.static(range(3)):
            fem_state.vertices.pos[i_v, env][c], fem_state.vertices.vel[i_v, env][c] = pos[i_v, c], vel[i_v, c]


def _dt(x, dt):
    return torch.as_tensor(x, dtype=dt, device=gs.device)


def _coo(r, c, v, nr: int, nc: int) -> topo.CooMatrix:
    rt, ct, vt = _dt(r, gs.tc_int), _dt(c, gs.tc_int), _dt(v, gs.tc_float)
    return topo.CooMatrix(rt, ct, vt, _dt(len(rt), gs.tc_int), _dt(nr, gs.tc_int), _dt(nc, gs.tc_int))


def _make_grid(nx: int, ny: int, sx: float = 0.4, sy: float = 0.3):
    xs, ys = np.linspace(0.0, sx, nx), np.linspace(0.0, sy, ny)
    verts = np.array([[x, y, 0.0] for y in ys for x in xs], dtype=np.float64)
    tris = []
    for iy in range(ny - 1):
        for ix in range(nx - 1):
            a = iy * nx + ix
            tris += [(a, a + 1, a + nx + 1), (a, a + nx + 1, a + nx)]
    return verts, np.array(tris, dtype=np.int32)


def _export_obj(tmp_path: Path, name: str, verts: np.ndarray, tris: np.ndarray) -> str:
    tmp_path.mkdir(parents=True, exist_ok=True)
    p = tmp_path / f"{name}.obj"
    lines = [f"v {x:.12g} {y:.12g} {z:.12g}" for x, y, z in verts]
    lines += [f"f {a + 1} {b + 1} {c + 1}" for a, b, c in tris]
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return str(p)


def _tr_split(verts: np.ndarray, tris: np.ndarray, split_ids: list[int]) -> topo.TopoTransform:
    nv, nt, s_set = len(verts), len(tris), set(split_ids)
    vr, vc, vv, new_t, tc, tv, nid = list(range(nv)), list(range(nv)), [1.0] * nv, [], [], [], nv
    for ti, (a, b, c) in enumerate(tris.tolist()):
        if ti in s_set:
            vr, vc, vv = vr + [nid] * 3, vc + sorted((a, b, c)), vv + [1.0 / 3.0] * 3
            new_t, tc, tv = new_t + [(a, b, nid), (b, c, nid), (c, a, nid)], tc + [ti] * 3, tv + [1.0 / 3.0] * 3
            nid += 1
        else:
            new_t.append((a, b, c))
            tc.append(ti)
            tv.append(1.0)
    wv, wf = _coo(vr, vc, vv, nid, nv), _coo(range(len(new_t)), tc, tv, len(new_t), nt)
    return topo.TopoTransform().register(topo.VERT, wv).register(topo.TRI, wf, _dt(new_t, gs.tc_int))


def _tr_cut(verts: np.ndarray, tris: np.ndarray, nx: int, ny: int) -> topo.TopoTransform:
    nv, nt, sx = len(verts), len(tris), nx // 2
    seam = {iy * nx + sx: nv + iy for iy in range(ny)}
    vr, vc = list(range(nv)) + [nv + iy for iy in range(ny)], list(range(nv)) + [iy * nx + sx for iy in range(ny)]
    new_t = [[seam.get(v, v) for v in tri] if all(v % nx >= sx for v in tri) else list(tri) for tri in tris.tolist()]
    wv, wf = _coo(vr, vc, [1.0] * len(vr), nv + ny, nv), _coo(range(nt), range(nt), [1.0] * nt, nt, nt)
    return topo.TopoTransform().register(topo.VERT, wv).register(topo.TRI, wf, _dt(new_t, gs.tc_int))


def _tr_empty(nv: int, nt: int) -> topo.TopoTransform:
    zt = torch.zeros((0, 3), dtype=gs.tc_int, device=gs.device)
    t = topo.TopoTransform().register(topo.VERT, _coo([], [], [], 0, nv))
    return t.register(topo.TRI, _coo([], [], [], 0, nt), zt)


def _make_shell(e, pos: np.ndarray | None = None, tris: np.ndarray | None = None) -> fs_mod.FEMShell:
    m: IPCCloth = e.material
    sm, be = m.E / 2.0 if m.shear_modulus is None else m.shear_modulus, m.E if m.bending_E is None else m.bending_E
    ct = m.thickness if m.contact_thickness is None else m.contact_thickness
    p = tensor_to_array(e.init_positions, dtype=gs.np_float) if pos is None else pos.astype(gs.np_float, copy=False)
    t = e.elems.astype(gs.np_int) if tris is None else tris.astype(gs.np_int, copy=False)
    return fs_mod.FEMShell(
        p, t, e.v_start, m.thickness, m.rho, m.E, sm, m.bending, be, m.strain_limit_multiplier, ct, 0
    )


class _Harness:
    """Minimal Newton-PCG-LineSearch harness driving static `FEMSystem` + optional `FEMTopoState`."""

    def __init__(
        self, scene: gs.Scene, entities: list, *, is_mutable: list[bool] | None = None, shells: list | None = None
    ) -> None:
        self.fem_solver, self.n_envs, self.dt = scene.sim.fem_solver, scene.n_envs, scene.sim.substep_dt
        opts, shells = IPCCouplerOptions(), ([_make_shell(e) for e in entities] if shells is None else shells)
        rest = fs_mod.build_fem_shell_rest(shells)
        links, surf = scene.sim.rigid_solver.dyn_state.links, np.arange(self.fem_solver.n_vertices, dtype=gs.np_int)
        self.fem_sys = fs_mod.FEMSystem(
            self.n_envs, self.dt, self.fem_solver, rest.vertices_mass, surf, links, None, opts
        )
        self.stages = nw.NewtonStages()
        seg = nw.DofSegmentConfig(segment_idx=self.stages.dofs.add(self.fem_sys))
        self.fem_sys.segment_config = seg
        fs, nodes = self.fem_solver.fem_state, (self.fem_sys.nodes_state, self.fem_sys.nodes_info)
        ft.FEMInertia(seg, fs, *nodes).build(self.stages)
        for cls, arr in (
            (ft.BaraffWitkinMembrane, rest.triangles_verts_idx),
            (ft.QuadraticBending, rest.quadratic_hinges_verts_idx),
            (ft.DihedralBending, rest.dihedral_hinges_verts_idx),
        ):
            if len(arr) > 0:
                cls(seg, rest, fs, *nodes).build(self.stages, rest)
        self.registry, self.cow, self.cow_h = None, None, None
        if is_mutable is not None:
            imm = [s for s, m in zip(shells, is_mutable) if not m]
            m_e, m_t = [e for e, m in zip(entities, is_mutable) if m], []
            for s, m in zip(shells, is_mutable):
                if m:
                    p, t = _dt(s.pos, gs.tc_float).contiguous(), _dt(s.tris, gs.tc_int).contiguous()
                    d = topo.derive_shell_region(
                        p, t, thickness=s.thickness, rho=s.rho, bending=s.bending, bending_E=s.bending_E
                    )
                    m_t.append(
                        topo.EntityTopology(len(p), len(t), d.triangles_verts_idx, d.edges_verts_idx, p, 0, True)
                    )
            fv, fn = sum(len(s.pos) for s in imm), sum(len(s.tris) for s in imm)
            self.registry = topo.RegionRegistry(self.n_envs, fv, m_e, m_t, fixed_n_tris=fn)
            pin_d, g = float(qd_to_numpy(self.fem_sys.nodes_info.constraint_pin_dist)), self.fem_solver.fem_info.gravity
            self.cow = fts.FEMTopoState.from_shells(
                self.registry, shells, is_mutable, substep_dt=self.dt, gravity=g, constraint_pin_dist=pin_d
            )
            self.cow_h = fts.FEMCowHandlers(self.cow, fem_segment_config=seg, links_state=links)
            self.cow_h.build(self.stages)
        n_seg, plan = len(self.stages.dofs.items), nr.build_static_bin_plan(self.stages.assembles.static_patterns)
        self.stages.assembles.static_patterns.clear()
        self.n_sb = len(plan.blocks_idx)
        sz = {ENVS: self.n_envs, nw.NEWTON_SEGMENTS: max(n_seg, 1), nr.STATIC_POSITIONS: len(plan.plan_positions)}
        sz.update({nr.STATIC_BLOCKS: self.n_sb, nr.STATIC_BLOCKS_PLUS_ONE: self.n_sb + 1})
        info = {"max_iterations": opts.max_iterations, "line_search_max_iterations": 12, "line_search_shrink": 0.5}
        info.update({"displacement_tol": opts.velocity_tol * self.dt, "pcg_max_iterations": opts.pcg_max_iterations})
        info["pcg_tol"] = opts.pcg_tol
        self.ns, self.retired = nw.NewtonState(sizes=sz, values={"info": info}), []
        sb = self.ns.static_bin
        for arr, val in zip((sb.blocks_segment_idx, sb.blocks_idx, sb.plan_offsets, sb.plan_positions), plan):
            arr.from_numpy(val)
        n_d0 = max(3 * self.n_envs * self.fem_solver.n_vertices, 3)
        self.rows = nr.grow_newton_rows(n_d0, 0, n_seg, self.n_envs * self.n_sb, None, self.retired)
        self.errno = qd.field(dtype=gs.qd_int, shape=(self.n_envs,))
        self._dummy_mask = torch.zeros((self.n_envs,), dtype=gs.tc_bool, device=gs.device)

    @property
    def dyn(self):
        return self.cow.dynamic if self.cow is not None else self.ns.loops

    def step(self) -> None:
        self.errno.fill(0)
        st, d, ns, er = self.stages, self.dyn, self.ns, self.errno
        sa, en, ls, kb = st.sorted_assembles, st.energies, st.line_search, st.krylov_blocks
        _k_predict(ns.loops, self.fem_sys, self.cow_h, d)
        nw.kernel_init_newton_solve(self.rows, ns, d, st.dofs, sa, en, st.terms, er)
        status = int(qd_to_numpy(ns.loops.status))
        while status & (nw.NEWTON_STATUS.RUNNING | nw.NEWTON_STATUS.ROWS_OVERFLOW):
            if status & nw.NEWTON_STATUS.ROWS_OVERFLOW:
                n_r, n_t = int(qd_to_numpy(ns.loops.n_rows_needed)), int(qd_to_numpy(ns.loops.n_triplets_needed))
                self.rows = nr.grow_newton_rows(
                    n_r, n_t, len(st.dofs.items), self.n_envs * self.n_sb, self.rows, self.retired
                )
                nw.kernel_clear_newton_status(int(nw.NEWTON_STATUS.ROWS_OVERFLOW), ns.loops)
            if not (status & nw.NEWTON_STATUS.RUNNING):
                break
            r = self.rows
            nw.kernel_compute_newton_direction(r, ns, d, st.dofs, st.assembles, sa, en, st.terms, st.kkt, kb, ls, er)
            nw.kernel_line_search(r, ns, d, st.dofs, sa, en, st.step_filters, ls, er)
            status = int(qd_to_numpy(ns.loops.status))
        nw.kernel_commit_newton_solve(ns, d, st.dofs, st.state_evolutions, er)
        mask = self.cow.dynamic.env_is_mutated if self.cow is not None else self._dummy_mask
        _k_sync(self.fem_solver.fem_state, mask, self.cow is not None)
        assert (qd_to_numpy(er) == 0).all()

    def commit(self, transforms: dict[tuple[int, int], topo.TopoTransform]) -> dict[tuple[int, int], object]:
        assert self.registry is not None and self.cow is not None
        vals, cnts, snaps, derived_map = {}, {}, {}, {}
        for (r, e), tr in transforms.items():
            tp = self.registry.get_topology(r, e)
            v = topo.validate_entity_transform(tr, tp.n_verts, tp.n_tris, tp.rest_pos, tp.tris)
            s = self.cow._region_shells[r]
            assert s is not None
            d = topo.derive_shell_region(
                v.new_rest_pos, v.new_tris, thickness=s.thickness, rho=s.rho, bending=s.bending, bending_E=s.bending_E
            )
            et, ed, ep = d.triangles_verts_idx, d.edges_verts_idx, int(self.registry.env_epoch[e].item()) + 1
            snap = topo.EntityTopology(v.n_new_verts, v.n_new_tris, et, ed, v.new_rest_pos, ep, False)
            vals[(r, e)], cnts[(r, e)], snaps[(r, e)], derived_map[(r, e)] = (
                v,
                (snap.n_verts, snap.n_tris, len(ed)),
                snap,
                d,
            )
        with torch.inference_mode(False), torch.no_grad():
            cp = qd_to_torch(self.fem_solver.fem_state.vertices.pos, copy=False)
            cv = qd_to_torch(self.fem_solver.fem_state.vertices.vel, copy=False)
        self.registry.begin_batch(cnts, snaps)
        vc = self.fem_solver.vertex_constraints
        self.cow.stage_commit(
            vals, current_clean_pos=cp, current_clean_vel=cv, clean_constraints_reader=vc, derived_shells=derived_map
        )
        self.registry.commit_batch()
        self.cow.commit_staged()
        return vals

    def destroy(self) -> None:
        nr.destroy_newton_rows(self.rows, self.retired)
        if self.cow is not None:
            self.cow.destroy()


def _two_cloth_scene(tmp_path: Path, n_envs: int, nx: int = 4, ny: int = 3, *, add_box: bool = False):
    mesh = _export_obj(tmp_path, f"g_{nx}x{ny}", *_make_grid(nx, ny))
    sim_opt = gs.options.SimOptions(dt=0.01, substeps=1, gravity=(0.0, 0.0, -9.81))
    scene = gs.Scene(sim_options=sim_opt, show_viewer=False)
    ca = scene.add_entity(gs.morphs.Mesh(file=mesh, pos=(0.0, 0.0, 0.5)), material=IPCCloth(E=2e4, bending="quadratic"))
    cb = scene.add_entity(gs.morphs.Mesh(file=mesh, pos=(0.8, 0.0, 0.5)), material=IPCCloth(E=1.5e4, bending="hinge"))
    box = scene.add_entity(gs.morphs.Box(size=(0.1, 0.1, 0.1), pos=(0.0, 0.0, 0.8), fixed=True)) if add_box else None
    scene.build(n_envs=n_envs)
    return scene, ca, cb, box


def _run_static_ref(tmp_path: Path, specs: list[tuple], n_steps: int) -> list[np.ndarray]:
    scene, ents = (
        gs.Scene(sim_options=gs.options.SimOptions(dt=0.01, substeps=1, gravity=(0.0, 0.0, -9.81)), show_viewer=False),
        [],
    )
    for i, s in enumerate(specs):
        # Distinct dummy vertices prevent trimesh float32 truncation and seam-vertex welding during Mesh load
        nv = len(s[0])
        dv = np.stack((np.arange(nv, dtype=np.float64), np.sin(np.arange(nv, dtype=np.float64)), np.zeros(nv)), -1)
        dt = np.array([[0, k, k + 1] for k in range(1, nv - 1)], dtype=np.int32)
        ents.append(scene.add_entity(gs.morphs.Mesh(file=_export_obj(tmp_path, f"r_{i}", dv, dt)), material=s[2]))
    scene.build(n_envs=1)
    p_all = np.concatenate([s[3] for s in specs]).astype(gs.np_float)
    v_all = np.concatenate([s[4] for s in specs]).astype(gs.np_float)
    _k_set_env(scene.sim.fem_solver.fem_state, 0, p_all, v_all)
    for e, s in zip(ents, specs):
        for vi, tgt, soft, k in s[5]:
            vi_a, tg_a = np.array([vi], gs.np_int), np.array([tgt], gs.np_float)
            e.set_vertex_constraints(vi_a, tg_a, is_soft_constraint=soft, stiffness=k)
    h = _Harness(scene, ents, shells=[_make_shell(e, s[0], s[1]) for e, s in zip(ents, specs)])
    try:
        for _ in range(n_steps):
            h.step()
        p_out = qd_to_numpy(scene.sim.fem_solver.fem_state.vertices.pos)[:, 0, :]
        return [p_out[e.v_start : e.v_start + e.n_vertices].copy() for e in ents]
    finally:
        h.destroy()


def test_mixed_parity_constraints_and_all_mutated(tmp_path):
    """Parity <1e-10 vs static FEMSystem (membrane+quadratic+dihedral+hard/soft), mixed clean/mutated, empty region."""
    nx, ny = 4, 3
    scene, ca, cb, _ = _two_cloth_scene(tmp_path, 4, nx=nx, ny=ny)
    ref_scene, ra, rb, _ = _two_cloth_scene(tmp_path, 4, nx=nx, ny=ny)
    pins = np.array([0, nx - 1], dtype=gs.np_int)
    for e in (ca, ra):
        e.set_vertex_constraints(pins, tensor_to_array(e.init_positions)[pins], is_soft_constraint=False)
    for e in (cb, rb):
        e.set_vertex_constraints(pins, tensor_to_array(e.init_positions)[pins], is_soft_constraint=True, stiffness=5e3)
    h, href = _Harness(scene, [ca, cb], is_mutable=[True, True]), _Harness(ref_scene, [ra, rb])
    cow = h.cow
    try:
        for _ in range(2):
            h.step()
            href.step()
        ra_np, ta_np = tensor_to_array(ca.init_positions, dtype=np.float64), ca.elems.astype(np.int32)
        rb_np, tb_np = tensor_to_array(cb.init_positions, dtype=np.float64), cb.elems.astype(np.int32)
        v_map = h.commit({(1, 1): _tr_split(ra_np, ta_np, [0, 3]), (2, 2): _tr_cut(rb_np, tb_np, nx, ny)})
        assert cow.region_geometry_is_shared(2, 1) and not cow.region_geometry_is_shared(1, 1)
        assert cow.region_geometry_is_shared(1, 2) and not cow.region_geometry_is_shared(2, 2)
        c1, c2 = cow.get_region_constraints(1, 1), cow.get_region_constraints(2, 2)
        assert bool(c1.has_constraint[0].item()) and not bool(c1.has_constraint[len(ra_np)].item())
        assert bool(c2.has_constraint[0].item()) and bool(c2.is_soft_constraint[0].item())

        def _snap(env: int):
            out = []
            for r, mat in ((1, IPCCloth(E=2e4, bending="quadratic")), (2, IPCCloth(E=1.5e4, bending="hinge"))):
                tp, cr = h.registry.get_topology(r, env), cow.get_region_constraints(r, env)
                pr = cow.get_region_positions(r, env).cpu().numpy()
                vr = cow.get_region_velocities(r, env).cpu().numpy()
                hc, sc = cr.has_constraint.cpu().numpy(), cr.is_soft_constraint.cpu().numpy()
                kc, tc = cr.constraint_stiffness.cpu().numpy(), cr.target_pos.cpu().numpy()
                cons = [(i, tc[i], bool(sc[i]), float(kc[i])) for i in range(len(pr)) if hc[i]]
                out.append((tp.rest_pos.cpu().numpy(), tp.tris.cpu().numpy(), mat, pr, vr, cons))
            return out

        s1, s2 = _snap(1), _snap(2)
        for _ in range(3):
            h.step()
            href.step()
        cp_np = qd_to_numpy(scene.sim.fem_solver.fem_state.vertices.pos)
        rp_np = qd_to_numpy(ref_scene.sim.fem_solver.fem_state.vertices.pos)
        for env in (0, 3):
            np.testing.assert_allclose(cp_np[:, env], rp_np[:, env], atol=1e-12, rtol=0.0)
        for env, sp in ((1, s1), (2, s2)):
            for r, exp in zip((1, 2), _run_static_ref(tmp_path / f"ref_e{env}", sp, 3)):
                np.testing.assert_allclose(cow.get_region_positions(r, env).cpu().numpy(), exp, atol=1e-10, rtol=0.0)
        v0, tgt = _dt([0], gs.tc_int), _dt([[0.1, 0.2, 0.6]], gs.tc_float)
        cow.set_vertex_constraints(1, 1, v0, tgt, is_soft_constraint=True, stiffness=250.0)
        cr = cow.get_region_constraints(1, 1)
        assert bool(cr.has_constraint[0].item()) and bool(cr.is_soft_constraint[0].item())
        assert float(cr.constraint_stiffness[0].item()) == pytest.approx(250.0)
        cow.remove_vertex_constraints(1, 1, v0)
        assert not bool(cow.get_region_constraints(1, 1).has_constraint[0].item())
        h.commit({(1, 0): _tr_empty(len(ra_np), len(ta_np)), (1, 3): _tr_split(ra_np, ta_np, [0])})
        assert int(cow.dynamic.n_clean_envs[()]) == 0 and len(cow.get_region_positions(1, 0)) == 0
        h.step()
        assert np.isfinite(cow.get_region_positions(2, 0).cpu().numpy()).all()
        assert v_map[(1, 1)].n_new_verts == len(ra_np) + 2
    finally:
        h.destroy()
        href.destroy()


def test_region0_link_constraint_and_partial_reset(tmp_path):
    """Region 0 immutable sharing, rigid link constraint tracking, atomic abort, and partial/full reset_envs."""
    scene, ca, cb, box = _two_cloth_scene(tmp_path, 3, nx=3, ny=3, add_box=True)
    h = _Harness(scene, [ca, cb], is_mutable=[False, True])
    cow = h.cow
    try:
        rb, tb = tensor_to_array(cb.init_positions, dtype=np.float64), cb.elems.astype(np.int32)
        h.commit({(1, 0): _tr_split(rb, tb, [0]), (1, 1): _tr_split(rb, tb, [0, 1])})
        assert cow.region_geometry_is_shared(0, 0) and not cow.region_geometry_is_shared(1, 0)
        v0, z13 = _dt([0], gs.tc_int), _dt([[0.0, 0.0, 0.0]], gs.tc_float)
        cow.set_vertex_constraints(0, 0, v0, z13, link_idx=0, link_local_pos=_dt([[0.05, 0.0, 0.0]], gs.tc_float))
        h.step()
        exp_tgt = box.get_pos()[0].cpu().numpy() + np.array([0.05, 0.0, 0.0])
        np.testing.assert_allclose(cow.get_region_constraints(0, 0).target_pos[0].cpu().numpy(), exp_tgt, atol=1e-6)
        tp1 = h.registry.get_topology(1, 1)
        tr_ab = _tr_split(tp1.rest_pos.cpu().numpy(), tp1.tris.cpu().numpy(), [0])
        n0 = len(cow.get_region_positions(1, 1))
        val_ab = topo.validate_entity_transform(tr_ab, tp1.n_verts, tp1.n_tris, tp1.rest_pos, tp1.tris)
        cow.stage_commit({(1, 1): val_ab})
        assert cow.is_staged
        cow.abort_staged()
        assert not cow.is_staged and len(cow.get_region_positions(1, 1)) == n0
        cow.reset_envs([0])
        assert cow.env_is_mutated.cpu().tolist() == [False, True, False]
        assert cow.region_geometry_is_shared(1, 0) and not cow.region_geometry_is_shared(1, 1)
        h.step()
        cow.reset_envs()
        assert cow.env_is_mutated.cpu().tolist() == [False, False, False]
    finally:
        h.destroy()


def test_zero_alloc_commit_validation_narrow_int_and_inference(tmp_path):
    """Zero-alloc commit_staged, OOM rollback, narrow-int64 widening on 256-vert mesh, rejections, inference_mode."""
    scene, ca, cb, box = _two_cloth_scene(tmp_path, 2, nx=16, ny=16, add_box=True)
    h = _Harness(scene, [ca, cb], is_mutable=[True, True])
    cow = h.cow
    try:
        ra, ta = tensor_to_array(ca.init_positions, dtype=np.float64), ca.elems.astype(np.int32)
        tp = h.registry.get_topology(1, 1)
        v1 = topo.validate_entity_transform(_tr_split(ra, ta, [0, 2]), tp.n_verts, tp.n_tris, tp.rest_pos, tp.tris)
        cp = qd_to_torch(scene.sim.fem_solver.fem_state.vertices.pos, copy=False)
        cv = qd_to_torch(scene.sim.fem_solver.fem_state.vertices.vel, copy=False)
        cp_np = qd_to_numpy(scene.sim.fem_solver.fem_state.vertices.pos)
        with pytest.raises(TypeError):
            cow.stage_commit({(1, 1): v1}, current_clean_pos=cp_np, current_clean_vel=cv)
        if gs.device.type != "cpu":
            with pytest.raises(TypeError):
                cow.stage_commit({(1, 1): v1}, current_clean_pos=cp.cpu(), current_clean_vel=cv)
        ops: list[str] = []

        class _Hook(TorchDispatchMode):
            def __init__(self, fail: bool = False):
                self.fail = fail

            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                if self.fail and func is torch.ops.aten.full.default:
                    raise MemoryError("oom")
                ops.append(str(func))
                return func(*args, **(kwargs or {}))

        with pytest.raises(MemoryError), _Hook(fail=True):
            cow.stage_commit({(1, 1): v1}, current_clean_pos=cp, current_clean_vel=cv)
        assert not cow.is_staged and cow.env_is_mutated.cpu().tolist() == [False, False]
        v_id = topo.validate_entity_transform(_tr_split(ra, ta, []), tp.n_verts, tp.n_tris, tp.rest_pos, tp.tris)
        s1 = cow._region_shells[1]
        ds_kw = dict(thickness=s1.thickness, rho=s1.rho, bending=s1.bending, bending_E=s1.bending_E)
        ds_split = topo.derive_shell_region(v1.new_rest_pos, v1.new_tris, **ds_kw)
        ds_ok = topo.derive_shell_region(v_id.new_rest_pos, v_id.new_tris, **ds_kw)
        ds_scaled = topo.derive_shell_region(v_id.new_rest_pos * 0.5, v_id.new_tris, **ds_kw)
        bad_derived = (
            ds_split,
            ds_scaled,
            ds_ok._replace(vertices_mass=ds_ok.vertices_mass.to(torch.float32)),
            ds_ok._replace(triangles_verts_idx=ds_ok.triangles_verts_idx.to(torch.int64)),
            "not_a_derived_shell",
        )
        for bad_ds in bad_derived:
            with pytest.raises(ValueError):
                cow.stage_commit(
                    {(1, 1): v_id}, current_clean_pos=cp, current_clean_vel=cv, derived_shells={(1, 1): bad_ds}
                )
            assert not cow.is_staged and cow.env_is_mutated.cpu().tolist() == [False, False]
        ok_ops = ("aten.copy_.default", "aten.slice.Tensor")
        tr2 = _tr_split(v1.new_rest_pos.cpu().numpy(), v1.new_tris.cpu().numpy(), list(range(20)))
        v2 = topo.validate_entity_transform(tr2, v1.n_new_verts, v1.n_new_tris, v1.new_rest_pos, v1.new_tris)
        for v_arg, kw in ((v1, {"current_clean_pos": cp, "current_clean_vel": cv}), (v2, {})):
            cow.stage_commit({(1, 1): v_arg}, **kw)
            ops.clear()
            with _Hook():
                cow.commit_staged()
            assert not cow.is_staged and all(o in ok_ops for o in ops), ops
        gp = torch.zeros((1, 3), dtype=gs.tc_float, device=gs.device)
        for dt, idx in (
            (torch.uint8, 255),
            (torch.int8, 127),
            (torch.int16, 255),
            (torch.int32, 255),
            (torch.int64, 255),
        ):
            vi, li = _dt([idx], dt), _dt([0], dt)
            cow.set_vertex_constraints(1, 1, vi, gp, link_idx=li, link_local_pos=gp)
            assert bool(cow.get_region_constraints(1, 1).has_constraint[idx].item())
            cow.remove_vertex_constraints(1, 1, vi)
            cow.reset_envs(_dt([0], dt))
        gv, wrap, cplx = _dt([0], gs.tc_int), _dt([1 << 32], torch.int64), _dt([1 + 2j], torch.complex64)
        cplx3 = torch.zeros((1, 3), dtype=torch.complex64, device=gs.device)
        for bad_v in (wrap, _dt([-1], gs.tc_int)):
            with pytest.raises(ValueError):
                cow.set_vertex_constraints(1, 1, bad_v, gp)
        for bad_l in (-2, wrap, box.n_links):
            with pytest.raises(ValueError):
                cow.set_vertex_constraints(1, 1, gv, gp, link_idx=bad_l)
        for bad_t in (cplx, _dt([True], torch.bool), _dt([0.0], gs.tc_float), np.array([0], gs.np_int)):
            with pytest.raises(TypeError):
                cow.set_vertex_constraints(1, 1, bad_t, gp)
        for fn in (lambda: cow.set_vertex_constraints(1, 1, gv, cplx3), lambda: cow.reset_envs(cplx)):
            with pytest.raises(TypeError):
                fn()
        with pytest.raises(ValueError):
            cow.remove_vertex_constraints(1, 1, wrap)
        if gs.device.type != "cpu":
            with pytest.raises(TypeError):
                cow.set_vertex_constraints(1, 1, gv.cpu(), gp)
        dup_v = torch.zeros((4096,), dtype=gs.tc_int, device=gs.device)
        dup_t = torch.arange(4096, dtype=gs.tc_float, device=gs.device)[:, None].expand(4096, 3).contiguous()
        for _ in range(25):
            cow.set_vertex_constraints(1, 1, dup_v, dup_t)
            np.testing.assert_array_equal(
                cow.get_region_constraints(1, 1).target_pos[0].cpu().numpy(), np.array([4095.0, 4095.0, 4095.0])
            )
        mix_v = _dt([2, 0, 2, 1, 0], gs.tc_int)
        mix_t = _dt([[1, 0, 0], [2, 0, 0], [3, 0, 0], [4, 0, 0], [5, 0, 0]], gs.tc_float)
        cow.set_vertex_constraints(
            1,
            1,
            mix_v,
            mix_t,
            is_soft_constraint=_dt([False, False, True, False, True], torch.bool),
            stiffness=_dt([1, 2, 30, 4, 50], gs.tc_float),
        )
        mc = cow.get_region_constraints(1, 1)
        np.testing.assert_array_equal(
            mc.target_pos[:3].cpu().numpy(), np.array([[5, 0, 0], [4, 0, 0], [3, 0, 0]], dtype=gs.np_float)
        )
        assert mc.is_soft_constraint[:3].cpu().tolist() == [True, False, True]
        assert mc.constraint_stiffness[:3].cpu().tolist() == [50.0, 4.0, 30.0]
        cow.remove_vertex_constraints(1, 1, mix_v)
        assert not bool(cow.get_region_constraints(1, 1).has_constraint[:3].any().item())
        with torch.inference_mode():
            tr_inf = _tr_split(ra, ta, [0])
            assert tr_inf.matrix(topo.VERT).row.is_inference()
            h.commit({(1, 0): tr_inf})
            ts = (cow.env_is_mutated, cow.env_fem_n_verts, cow.env_fem_dof_start, cow.region_vert_offsets)
            assert not any(t.is_inference() for t in ts)
            vi_i, gp_i = _dt([0], gs.tc_int), torch.zeros((1, 3), dtype=gs.tc_float, device=gs.device)
            cow.set_vertex_constraints(1, 0, vi_i, gp_i)
            cow.remove_vertex_constraints(1, 0, vi_i)
        h.step()
    finally:
        h.destroy()


@pytest.mark.no_init
def test_zero_numpy_and_hygiene_static_gate():
    """Verify zero NumPy in fem_topo_state.py, zero hasattr/except Exception/BaseException, and pure ASCII."""
    root, src = Path(fts.__file__).resolve().parents[2], Path(fts.__file__).read_text(encoding="utf-8")
    for pat in (r"\bimport\s+numpy\b", r"\bfrom\s+numpy\b", r"\bnp\.", r"\bqd_to_numpy\b", r"\bfrom_numpy\b"):
        assert re.search(pat, src) is None, f"Forbidden NumPy pattern {pat}"
    assert re.search(r"\btensor_to_array\b", src) is None and "np" not in vars(fts) and "numpy" not in vars(fts)
    rels = ("fem_topo_state.py", "fem_terms.py", "fem_system.py")
    for rel in (*(f"gs_ipc/coupler/{f}" for f in rels), "gs_ipc/numerics/newton.py", "gs_ipc/numerics/newton_rows.py"):
        txt = (root / rel).read_text(encoding="utf-8")
        assert all(ord(ch) < 128 for ch in txt), f"Non-ASCII in {rel}"
        assert re.search(r"\bhasattr\s*\(", txt) is None
        assert re.search(r"\bexcept\s+(Exception|BaseException)\b", txt) is None
