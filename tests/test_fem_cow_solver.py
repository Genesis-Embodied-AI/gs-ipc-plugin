"""Tests for PerEnvCoW FEM cloth solver, elastic terms, constraints, and NewtonRows integration (Rev 10 device COO)."""

import inspect
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

import quadrants as qd

import genesis as gs
from genesis.engine.solvers.fem_solver import FEMState
from genesis.utils.data import ENVS, Data, DataKind, field
from genesis.utils.misc import qd_to_numpy, qd_to_torch, tensor_to_array
from gs_ipc import IPCCloth, IPCCouplerOptions
import gs_ipc.coupler.fem_cow as fem_cow_module
from gs_ipc.coupler.fem_cow import (
    FEMCowHandlers,
    FEMCowState,
)
from gs_ipc.coupler.fem_system import FEMShell, FEMSystem, build_fem_shell_rest
from gs_ipc.coupler.fem_terms import BaraffWitkinMembrane, DihedralBending, FEMInertia, QuadraticBending
from gs_ipc.numerics.newton import (
    NEWTON_SEGMENTS,
    NEWTON_STATUS,
    NewtonLoopsState,
    NewtonStages,
    NewtonState,
    kernel_clear_newton_status,
    kernel_commit_newton_solve,
    kernel_compute_newton_direction,
    kernel_init_newton_solve,
    kernel_line_search,
)
from gs_ipc.numerics.newton_rows import (
    STATIC_BLOCKS,
    STATIC_BLOCKS_PLUS_ONE,
    STATIC_POSITIONS,
    NewtonRowsState,
    build_static_bin_plan,
    destroy_newton_rows,
    grow_newton_rows,
)
from gs_ipc.topo import (
    TRI,
    VERT,
    CooMatrix,
    EntityTopology,
    RegionRegistry,
    TopoTransform,
    apply_coo_spmv,
    derive_shell_region,
    validate_entity_transform,
)

from .utils.assertions import assert_allclose, assert_equal

DT = 1e-2
GRAVITY = (0.0, 0.0, -9.81)


class _DummyDynamicData(Data, kind=DataKind.SCRATCH, shape=()):
    """Empty dynamic placeholder for pure-static reference runs (`has_mutated_envs=False`)."""

    tag: qd.Tensor = field(int, ndarray=True)


@dataclass(frozen=True)
class _StaticDummyDynamic:
    dummy: _DummyDynamicData


@qd.kernel(graph=True)
def _kernel_predict_step(
    newton_loops: NewtonLoopsState,
    fem_system: qd.template(),
    cow_handlers: qd.template(),
    dynamic: qd.RuntimeTyped,
):
    for _ in range(1):
        newton_loops.status[()] = newton_loops.status[()] & (
            ~int(
                NEWTON_STATUS.RUNNING
                | NEWTON_STATUS.ROWS_OVERFLOW
                | NEWTON_STATUS.SEARCH_OVERFLOW
                | NEWTON_STATUS.TRUNCATED
                | NEWTON_STATUS.FAILED_ITERATIONS
            )
        )
    fem_system.func_predict()
    if qd.static(hasattr(cow_handlers, "func_predict")):
        cow_handlers.func_predict(dynamic)


@qd.kernel
def _kernel_copy_clean_next_to_state(fem_state: FEMState, env_is_mutated: qd.types.ndarray()):
    for i_v, i_b in qd.ndrange(*fem_state.vertices.pos.shape):
        if not env_is_mutated[i_b]:
            fem_state.vertices.pos[i_v, i_b] = fem_state.vertices.pos_next[i_v, i_b]
            fem_state.vertices.vel[i_v, i_b] = fem_state.vertices.vel_next[i_v, i_b]


@qd.kernel
def _kernel_copy_all_next_to_state(fem_state: FEMState):
    for i_v, i_b in qd.ndrange(*fem_state.vertices.pos.shape):
        fem_state.vertices.pos[i_v, i_b] = fem_state.vertices.pos_next[i_v, i_b]
        fem_state.vertices.vel[i_v, i_b] = fem_state.vertices.vel_next[i_v, i_b]


@qd.kernel
def _kernel_set_fem_env_state(
    env: int,
    v_start: int,
    pos: qd.types.ndarray(),
    vel: qd.types.ndarray(),
    fem_state: FEMState,
):
    for i_v in range(pos.shape[0]):
        fem_state.vertices.pos[v_start + i_v, env] = qd.Vector([pos[i_v, 0], pos[i_v, 1], pos[i_v, 2]])
        fem_state.vertices.vel[v_start + i_v, env] = qd.Vector([vel[i_v, 0], vel[i_v, 1], vel[i_v, 2]])


def _make_grid_mesh(n_x: int, n_y: int, size_x: float = 0.4, size_y: float = 0.4):
    xs = np.linspace(-0.5 * size_x, 0.5 * size_x, n_x)
    ys = np.linspace(-0.5 * size_y, 0.5 * size_y, n_y)
    verts = np.array([[x, y, 0.0] for y in ys for x in xs], dtype=np.float64)
    faces = []
    for j in range(n_y - 1):
        for i in range(n_x - 1):
            v00 = j * n_x + i
            v10 = v00 + 1
            v01 = v00 + n_x
            v11 = v01 + 1
            faces.append([v00, v10, v11])
            faces.append([v00, v11, v01])
    return verts, np.array(faces, dtype=np.int32)


def _export_obj(tmp_path, name: str, verts: np.ndarray, faces: np.ndarray) -> str:
    """Write a triangle mesh as OBJ preserving full IEEE-754 float64 precision."""
    path = tmp_path / f"{name}.obj"
    lines = [f"v {v[0]:.17g} {v[1]:.17g} {v[2]:.17g}\n" for v in verts]
    lines.extend(f"f {int(f[0]) + 1} {int(f[1]) + 1} {int(f[2]) + 1}\n" for f in faces)
    path.write_text("".join(lines), encoding="ascii")
    return str(path)


def _make_coo(row, col, val, n_rows: int, n_cols: int) -> CooMatrix:
    """Build a row-sorted Rev 10 `CooMatrix` on `gs.device`."""
    row_t = torch.as_tensor(row, dtype=gs.tc_int, device=gs.device).reshape(-1).contiguous()
    col_t = torch.as_tensor(col, dtype=gs.tc_int, device=gs.device).reshape(-1).contiguous()
    val_t = torch.as_tensor(val, dtype=gs.tc_float, device=gs.device).reshape(-1).contiguous()
    return CooMatrix(
        row=row_t,
        col=col_t,
        val=val_t,
        nnz=torch.tensor(int(row_t.shape[0]), dtype=gs.tc_int, device=gs.device),
        n_rows=torch.tensor(int(n_rows), dtype=gs.tc_int, device=gs.device),
        n_cols=torch.tensor(int(n_cols), dtype=gs.tc_int, device=gs.device),
    )


def _build_delete_last_column_transform(verts: np.ndarray, tris: np.ndarray, n_x: int, n_y: int) -> TopoTransform:
    """Delete the rightmost column of cells (vertices with col == n_x - 1)."""
    n_old_v = len(verts)
    n_old_t = len(tris)
    keep_mask = np.array([(i % n_x) < (n_x - 1) for i in range(n_old_v)], dtype=bool)
    keep_v = np.flatnonzero(keep_mask).astype(np.int32)
    old_to_new = np.full(n_old_v, -1, dtype=np.int32)
    old_to_new[keep_v] = np.arange(len(keep_v), dtype=np.int32)

    tri_keep = keep_mask[tris].all(axis=-1)
    keep_t = np.flatnonzero(tri_keep).astype(np.int32)
    new_tris = old_to_new[tris[keep_t]]

    wv = _make_coo(np.arange(len(keep_v), dtype=np.int32), keep_v, np.ones(len(keep_v)), len(keep_v), n_old_v)
    wt = _make_coo(np.arange(len(keep_t), dtype=np.int32), keep_t, np.ones(len(keep_t)), len(keep_t), n_old_t)
    new_tris_t = torch.as_tensor(new_tris, dtype=gs.tc_int, device=gs.device).contiguous()
    return TopoTransform().register(VERT, wv).register(TRI, wt, new_tris_t)


def _build_split_triangles_transform(
    verts: np.ndarray, tris: np.ndarray, split_tri_indices: list[int]
) -> TopoTransform:
    """Split each listed triangle into 3 sub-triangles by inserting a vertex at its centroid."""
    n_v = len(verts)
    n_t = len(tris)
    split_set = set(split_tri_indices)

    wv_row = []
    wv_col = []
    wv_val = []
    for i in range(n_v):
        wv_row.append(i)
        wv_col.append(i)
        wv_val.append(1.0)

    wt_row = []
    wt_col = []
    wt_val = []
    new_tris = []
    next_v = n_v
    for t_idx, (a, b, c) in enumerate(tris):
        if t_idx in split_set:
            v_mid = next_v
            next_v += 1
            for parent in sorted((int(a), int(b), int(c))):
                wv_row.append(v_mid)
                wv_col.append(parent)
                wv_val.append(1.0 / 3.0)
            for sub in ([a, b, v_mid], [b, c, v_mid], [c, a, v_mid]):
                out_t = len(new_tris)
                new_tris.append(sub)
                wt_row.append(out_t)
                wt_col.append(t_idx)
                wt_val.append(1.0 / 3.0)
        else:
            out_t = len(new_tris)
            new_tris.append([a, b, c])
            wt_row.append(out_t)
            wt_col.append(t_idx)
            wt_val.append(1.0)

    wv = _make_coo(wv_row, wv_col, wv_val, next_v, n_v)
    wt = _make_coo(wt_row, wt_col, wt_val, len(new_tris), n_t)
    new_tris_t = torch.as_tensor(new_tris, dtype=gs.tc_int, device=gs.device).contiguous()
    return TopoTransform().register(VERT, wv).register(TRI, wt, new_tris_t)


def _build_vertical_cut_transform(verts: np.ndarray, tris: np.ndarray, n_x: int, n_y: int) -> TopoTransform:
    """Cut the grid along the vertical seam at column `cut_col = n_x // 2`, leaving the top row connected."""
    cut_col = n_x // 2
    # Duplicate vertices on the seam for rows 0 .. n_y - 2 (leaving top row j == n_y - 1 intact)
    seam_verts = [j * n_x + cut_col for j in range(n_y - 1)]
    n_v = len(verts)
    n_t = len(tris)
    dup_map = {v: n_v + idx for idx, v in enumerate(seam_verts)}

    parents = list(range(n_v)) + seam_verts
    wv = _make_coo(np.arange(len(parents), dtype=np.int32), parents, np.ones(len(parents)), len(parents), n_v)
    wt = _make_coo(np.arange(n_t, dtype=np.int32), np.arange(n_t, dtype=np.int32), np.ones(n_t), n_t, n_t)

    new_tris = tris.copy()
    for t_idx in range(n_t):
        # A triangle strictly to the right of the seam has max col > cut_col
        cols = [int(v) % n_x for v in tris[t_idx]]
        if max(cols) > cut_col:
            for k in range(3):
                v = int(new_tris[t_idx, k])
                if v in dup_map:
                    new_tris[t_idx, k] = dup_map[v]
    new_tris_t = torch.as_tensor(new_tris, dtype=gs.tc_int, device=gs.device).contiguous()
    return TopoTransform().register(VERT, wv).register(TRI, wt, new_tris_t)


def _build_empty_transform(n_old_verts: int, n_old_tris: int) -> TopoTransform:
    wv = _make_coo([], [], [], 0, n_old_verts)
    wt = _make_coo([], [], [], 0, n_old_tris)
    empty_tris = torch.empty((0, 3), dtype=gs.tc_int, device=gs.device)
    return TopoTransform().register(VERT, wv).register(TRI, wt, empty_tris)


def _make_shell(entity, material: IPCCloth) -> FEMShell:
    shear_modulus = material.E / 2.0 if material.shear_modulus is None else material.shear_modulus
    bending_E = material.E if material.bending_E is None else material.bending_E
    contact_thickness = material.thickness if material.contact_thickness is None else material.contact_thickness
    return FEMShell(
        pos=tensor_to_array(entity.init_positions, dtype=gs.np_float),
        tris=entity.elems,
        v_start=entity.v_start,
        thickness=material.thickness,
        rho=material.rho,
        E=material.E,
        shear_modulus=shear_modulus,
        bending=material.bending,
        bending_E=bending_E,
        strain_limit_multiplier=material.strain_limit_multiplier,
        contact_thickness=contact_thickness,
        element_idx=0,
    )


def _make_entity_topology(shell: FEMShell) -> EntityTopology:
    pos_t = torch.as_tensor(shell.pos, dtype=gs.tc_float, device=gs.device).contiguous()
    tris_t = torch.as_tensor(shell.tris, dtype=gs.tc_int, device=gs.device).contiguous()
    derived = derive_shell_region(
        pos_t,
        tris_t,
        thickness=shell.thickness,
        rho=shell.rho,
        bending=shell.bending,
        bending_E=shell.bending_E,
    )
    return EntityTopology(
        n_verts=int(pos_t.shape[0]),
        n_tris=int(tris_t.shape[0]),
        tris=derived.triangles_verts_idx,
        edges=derived.edges_verts_idx,
        rest_pos=pos_t,
        epoch=0,
        is_shared=True,
    )


class _FEMNewtonHarness:
    """Standalone Newton-PCG-LineSearch harness running clean `FEMSystem` + optional `FEMCowState`/`FEMCowHandlers`."""

    def __init__(
        self,
        scene: gs.Scene,
        entities: list,
        *,
        enable_cow: bool,
        options: IPCCouplerOptions | None = None,
        shells_override: list[FEMShell] | None = None,
    ) -> None:
        self.scene = scene
        self.entities = entities
        self.enable_cow = enable_cow
        self.options = options or IPCCouplerOptions()
        self.fem_solver = scene.sim.fem_solver
        self.n_envs = scene.n_envs
        self.substep_dt = scene.sim.substep_dt

        self.shells = shells_override if shells_override is not None else [_make_shell(e, e.material) for e in entities]
        self.is_mutable = [bool(getattr(e.material, "mutable_topology", False)) for e in entities]
        self.rest = build_fem_shell_rest(self.shells)

        self.fem_system = FEMSystem(
            n_envs=self.n_envs,
            substep_dt=self.substep_dt,
            fem_solver=self.fem_solver,
            nodes_mass=self.rest.vertices_mass,
            surface_node_idx=np.arange(self.fem_solver.n_vertices, dtype=gs.np_int),
            links_state=scene.sim.rigid_solver.dyn_state.links,
            contact_state=None,
            options=self.options,
        )
        self.stages = NewtonStages()
        from gs_ipc.numerics.newton import DofSegmentConfig

        self.fem_system.segment_config = DofSegmentConfig(segment_idx=self.stages.dofs.add(self.fem_system))
        fem_state = self.fem_solver.fem_state
        nodes = (self.fem_system.nodes_state, self.fem_system.nodes_info)
        self.fem_inertia = FEMInertia(self.fem_system.segment_config, fem_state, *nodes)
        self.fem_inertia.build(self.stages)
        self.fem_terms = []
        for term_cls, n_elems in (
            (BaraffWitkinMembrane, len(self.rest.triangles_verts_idx)),
            (QuadraticBending, len(self.rest.quadratic_hinges_verts_idx)),
            (DihedralBending, len(self.rest.dihedral_hinges_verts_idx)),
        ):
            if n_elems > 0:
                term = term_cls(self.fem_system.segment_config, self.rest, fem_state, *nodes)
                term.build(self.stages, self.rest)
                self.fem_terms.append(term)

        self.registry: RegionRegistry | None = None
        self.cow_state: FEMCowState | None = None
        self.cow_handlers: FEMCowHandlers | None = None
        self._dummy_data: _DummyDynamicData | None = None
        self._dummy_dyn: _StaticDummyDynamic | None = None

        if enable_cow:
            immutable_shells = [s for s, m in zip(self.shells, self.is_mutable) if not m]
            mutable_entities = [e for e, m in zip(entities, self.is_mutable) if m]
            mutable_shells = [s for s, m in zip(self.shells, self.is_mutable) if m]
            fixed_n_verts = sum(len(s.pos) for s in immutable_shells)
            fixed_n_tris = sum(len(s.tris) for s in immutable_shells)
            templates = [_make_entity_topology(s) for s in mutable_shells]
            self.registry = RegionRegistry(
                n_envs=self.n_envs,
                fixed_n_verts=fixed_n_verts,
                entities=mutable_entities,
                templates=templates,
                fixed_n_tris=fixed_n_tris,
            )
            self.cow_state = FEMCowState.from_shells(
                self.registry,
                self.shells,
                self.is_mutable,
                substep_dt=self.substep_dt,
                gravity=self.fem_solver.fem_info.gravity,
                constraint_pin_dist=float(qd_to_numpy(self.fem_system.nodes_info.constraint_pin_dist)),
            )
            self.cow_handlers = FEMCowHandlers(
                self.cow_state,
                fem_segment_config=self.fem_system.segment_config,
                links_state=scene.sim.rigid_solver.dyn_state.links,
            )
            self.cow_handlers.build(self.stages)
        else:
            self._dummy_data = _DummyDynamicData()
            self._dummy_dyn = _StaticDummyDynamic(dummy=self._dummy_data)

        n_segments = len(self.stages.dofs.items)
        static_plan = build_static_bin_plan(self.stages.assembles.static_patterns)
        self.stages.assembles.static_patterns.clear()
        self.n_static_blocks = len(static_plan.blocks_idx)

        self.newton_state = NewtonState(
            sizes={
                ENVS: self.n_envs,
                NEWTON_SEGMENTS: max(n_segments, 1),
                STATIC_POSITIONS: len(static_plan.plan_positions),
                STATIC_BLOCKS: self.n_static_blocks,
                STATIC_BLOCKS_PLUS_ONE: self.n_static_blocks + 1,
            },
            values={
                "info": {
                    "max_iterations": self.options.max_iterations,
                    "line_search_max_iterations": 12,
                    "line_search_shrink": 0.5,
                    "displacement_tol": self.options.velocity_tol * self.substep_dt,
                    "pcg_max_iterations": self.options.pcg_max_iterations,
                    "pcg_tol": self.options.pcg_tol,
                }
            },
        )
        sb = self.newton_state.static_bin
        for arr, vals in zip(
            (sb.blocks_segment_idx, sb.blocks_idx, sb.plan_offsets, sb.plan_positions),
            static_plan,
        ):
            arr.from_numpy(vals)

        self.newton_rows_retired: list[NewtonRowsState] = []
        self.newton_rows = grow_newton_rows(
            n_dofs=max(3 * self.n_envs * self.fem_solver.n_vertices, 3),
            n_triplets=0,
            n_segments=n_segments,
            n_static_entries=self.n_envs * self.n_static_blocks,
            newton_rows=None,
            newton_rows_replaced=self.newton_rows_retired,
        )
        self.errno = qd.field(dtype=gs.qd_int, shape=(self.n_envs,))
        self.errno.fill(0)

    @property
    def dynamic(self):
        return self.cow_state.dynamic if self.cow_state is not None else self._dummy_dyn

    def _ensure_rows_capacity(self) -> None:
        n_rows_needed = int(qd_to_numpy(self.newton_state.loops.n_rows_needed))
        n_triplets_needed = int(qd_to_numpy(self.newton_state.loops.n_triplets_needed))
        self.newton_rows = grow_newton_rows(
            n_rows_needed,
            n_triplets_needed,
            len(self.stages.dofs.items),
            self.n_envs * self.n_static_blocks,
            self.newton_rows,
            self.newton_rows_retired,
        )
        kernel_clear_newton_status(int(NEWTON_STATUS.ROWS_OVERFLOW), self.newton_state.loops)

    def step(self) -> None:
        self.errno.fill(0)
        dyn = self.dynamic
        loops = self.newton_state.loops
        stages = self.stages

        _kernel_predict_step(loops, self.fem_system, self.cow_handlers, dyn)
        kernel_init_newton_solve(
            self.newton_rows,
            self.newton_state,
            dyn,
            stages.dofs,
            stages.sorted_assembles,
            stages.energies,
            stages.terms,
            self.errno,
        )
        status = int(qd_to_numpy(loops.status))
        if status & NEWTON_STATUS.ROWS_OVERFLOW:
            self._ensure_rows_capacity()

        while status & NEWTON_STATUS.RUNNING:
            kernel_compute_newton_direction(
                self.newton_rows,
                self.newton_state,
                dyn,
                stages.dofs,
                stages.assembles,
                stages.sorted_assembles,
                stages.energies,
                stages.terms,
                stages.kkt,
                stages.krylov_blocks,
                stages.line_search,
                self.errno,
            )
            kernel_line_search(
                self.newton_rows,
                self.newton_state,
                dyn,
                stages.dofs,
                stages.sorted_assembles,
                stages.energies,
                stages.step_filters,
                stages.line_search,
                self.errno,
            )
            status = int(qd_to_numpy(loops.status))
            if status & NEWTON_STATUS.RUNNING and status & NEWTON_STATUS.ROWS_OVERFLOW:
                self._ensure_rows_capacity()

        kernel_commit_newton_solve(self.newton_state, dyn, stages.dofs, stages.state_evolutions, self.errno)
        if self.cow_state is not None:
            _kernel_copy_clean_next_to_state(self.fem_solver.fem_state, self.cow_state.dynamic.env_is_mutated)
        else:
            _kernel_copy_all_next_to_state(self.fem_solver.fem_state)

        errno_np = qd_to_numpy(self.errno)
        assert (errno_np == 0).all(), f"Non-zero Newton errno: {errno_np}"

    def commit_transforms(self, transforms: dict[tuple[int, int], TopoTransform]) -> dict[tuple[int, int], object]:
        assert self.registry is not None and self.cow_state is not None
        validated = {}
        env_region_counts = {}
        snapshots = {}
        for (region, env), transform in transforms.items():
            topo = self.registry.get_topology(region, env)
            val = validate_entity_transform(transform, topo.n_verts, topo.n_tris, topo.rest_pos, topo.tris)
            validated[(region, env)] = val

            # Derive edge count for registry snapshot purely on gs.device
            mat = self.cow_state._region_materials[region]
            derived = derive_shell_region(
                val.new_rest_pos,
                val.new_tris,
                thickness=mat.thickness,
                rho=mat.rho,
                bending=mat.bending,
                bending_E=mat.bending_E,
            )
            snap = EntityTopology(
                n_verts=val.n_new_verts,
                n_tris=val.n_new_tris,
                tris=derived.triangles_verts_idx,
                edges=derived.edges_verts_idx,
                rest_pos=val.new_rest_pos,
                epoch=int(self.registry.env_epoch[env].item()) + 1,
                is_shared=False,
            )
            env_region_counts[(region, env)] = (snap.n_verts, snap.n_tris, int(snap.edges.shape[0]))
            snapshots[(region, env)] = snap

        with torch.inference_mode(False), torch.no_grad():
            clean_pos_t = qd_to_torch(self.fem_solver.fem_state.vertices.pos, copy=False)
            clean_vel_t = qd_to_torch(self.fem_solver.fem_state.vertices.vel, copy=False)
        self.registry.begin_batch(env_region_counts, snapshots)
        self.cow_state.stage_commit(
            validated,
            current_clean_pos=clean_pos_t,
            current_clean_vel=clean_vel_t,
            clean_constraints_reader=self.fem_solver.vertex_constraints,
        )
        self.registry.commit_batch()
        self.cow_state.commit_staged()
        return validated

    def destroy(self) -> None:
        destroy_newton_rows(self.newton_rows, self.newton_rows_retired)
        if self.cow_state is not None:
            self.cow_state.destroy()


def _create_two_cloth_scene(tmp_path, n_envs: int, *, mutable: bool, n_x: int = 5, n_y: int = 4):
    verts, tris = _make_grid_mesh(n_x, n_y, size_x=0.4, size_y=0.3)
    mesh_path = _export_obj(tmp_path, f"grid_{n_x}x{n_y}", verts, tris)

    scene = gs.Scene(
        sim_options=gs.options.SimOptions(dt=DT, substeps=1, gravity=GRAVITY),
        show_viewer=False,
    )
    cloth_a = scene.add_entity(
        morph=gs.morphs.Mesh(pos=(-0.3, 0.0, 0.5), file=mesh_path),
        material=IPCCloth(E=2e4, bending="quadratic", bending_E=5e4, mutable_topology=mutable),
    )
    cloth_b = scene.add_entity(
        morph=gs.morphs.Mesh(pos=(0.3, 0.0, 0.5), file=mesh_path),
        material=IPCCloth(E=2e4, bending="hinge", bending_E=5e4, mutable_topology=mutable),
    )
    scene.build(n_envs=n_envs)

    # Pin the two top corners (row n_y - 1: indices (n_y - 1)*n_x and n_y*n_x - 1) on both cloths
    top_corners = [(n_y - 1) * n_x, n_y * n_x - 1]
    for cloth in (cloth_a, cloth_b):
        pos0 = cloth.get_verts_pos()
        cloth.set_vertex_constraints(verts_idx_local=top_corners, target_poss=pos0[:, top_corners, :].clone())

    return scene, cloth_a, cloth_b, top_corners


def _run_standalone_single_env_reference(
    tmp_path,
    tag: str,
    specs: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, str, list[int], np.ndarray]],
    n_steps: int,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Build a standalone 1-env static scene from exact post-commit meshes, (pos, vel), and pinned constraints.

    Uses distinct dummy vertex coordinates when loading through `gs.morphs.Mesh` so Genesis's mesh loader does not weld
    coincident seam vertices of a cut cloth, then supplies the exact `(rest_pos, tris)` via `shells_override` to the
    untouched static `FEMSystem` / `FEMTerms` / `NewtonStaticBin` path.
    """
    scene = gs.Scene(
        sim_options=gs.options.SimOptions(dt=DT, substeps=1, gravity=GRAVITY),
        show_viewer=False,
    )
    entities = []
    materials = []
    for idx, (rest_pos, tris, _cur_pos, _cur_vel, bending, _pin_idx, _pin_targets) in enumerate(specs):
        # Jitter vertex positions uniquely in the temporary OBJ purely to prevent vertex welding during Mesh load
        n_v = len(rest_pos)
        dummy_verts = np.stack(
            (np.arange(n_v, dtype=np.float64), np.sin(np.arange(n_v, dtype=np.float64)), np.zeros(n_v)), axis=-1
        )
        dummy_tris = np.array([[0, i, i + 1] for i in range(1, n_v - 1)], dtype=np.int32)
        path = _export_obj(tmp_path, f"ref_{tag}_{idx}", dummy_verts, dummy_tris)
        mat = IPCCloth(E=2e4, bending=bending, bending_E=5e4, mutable_topology=False)
        entity = scene.add_entity(morph=gs.morphs.Mesh(file=path), material=mat)
        entities.append(entity)
        materials.append(mat)
    scene.build(n_envs=1)

    ref_shells = []
    for entity, mat, (rest_pos, tris, cur_pos, cur_vel, _bending, pin_idx, pin_targets) in zip(
        entities, materials, specs
    ):
        assert entity.n_vertices == len(rest_pos)
        pos_t = torch.as_tensor(cur_pos, dtype=gs.tc_float, device=gs.device).contiguous()
        vel_t = torch.as_tensor(cur_vel, dtype=gs.tc_float, device=gs.device).contiguous()
        _kernel_set_fem_env_state(0, entity.v_start, pos_t, vel_t, scene.sim.fem_solver.fem_state)
        if len(pin_idx) > 0:
            targets_t = torch.as_tensor(pin_targets, dtype=gs.tc_float, device=gs.device).unsqueeze(0)
            entity.set_vertex_constraints(verts_idx_local=pin_idx, target_poss=targets_t)
        shear_modulus = mat.E / 2.0 if mat.shear_modulus is None else mat.shear_modulus
        bending_E = mat.E if mat.bending_E is None else mat.bending_E
        contact_thickness = mat.thickness if mat.contact_thickness is None else mat.contact_thickness
        ref_shells.append(
            FEMShell(
                pos=rest_pos.astype(gs.np_float, copy=False),
                tris=tris.astype(gs.np_int, copy=False),
                v_start=entity.v_start,
                thickness=mat.thickness,
                rho=mat.rho,
                E=mat.E,
                shear_modulus=shear_modulus,
                bending=mat.bending,
                bending_E=bending_E,
                strain_limit_multiplier=mat.strain_limit_multiplier,
                contact_thickness=contact_thickness,
                element_idx=0,
            )
        )

    harness = _FEMNewtonHarness(scene, entities, enable_cow=False, shells_override=ref_shells)
    for _ in range(n_steps):
        harness.step()

    pos_all = qd_to_numpy(scene.sim.fem_solver.fem_state.vertices.pos)
    vel_all = qd_to_numpy(scene.sim.fem_solver.fem_state.vertices.vel)
    results = []
    for entity in entities:
        s, e = entity.v_start, entity.v_start + entity.n_vertices
        results.append((pos_all[s:e, 0].copy(), vel_all[s:e, 0].copy()))
    harness.destroy()
    return results


# ------------------------------------------------------------------------------------
# -------------------------------------- tests ---------------------------------------
# ------------------------------------------------------------------------------------


def test_mixed_clean_and_mutated_single_env_parity(tmp_path):
    """Verify mixed clean+mutated batch matches all-clean reference on clean envs and single-env references on mutated envs."""
    N_ENVS = 4
    N_X, N_Y = 5, 4
    PRE_STEPS = 5
    POST_STEPS = 10

    # 1. Mixed scene with mutable cloth_a (quadratic) and cloth_b (hinge)
    scene_mix, cloth_a, cloth_b, top_corners = _create_two_cloth_scene(tmp_path, N_ENVS, mutable=True, n_x=N_X, n_y=N_Y)
    harness_mix = _FEMNewtonHarness(scene_mix, [cloth_a, cloth_b], enable_cow=True)

    # 2. All-clean static reference batch (has_mutated_envs=False)
    scene_clean, cloth_a_ref, cloth_b_ref, _ = _create_two_cloth_scene(
        tmp_path, N_ENVS, mutable=False, n_x=N_X, n_y=N_Y
    )
    harness_clean = _FEMNewtonHarness(scene_clean, [cloth_a_ref, cloth_b_ref], enable_cow=False)

    for _ in range(PRE_STEPS):
        harness_mix.step()
        harness_clean.step()

    # Before any commit, all 4 envs must match the static batch
    assert_allclose(
        qd_to_numpy(scene_mix.sim.fem_solver.fem_state.vertices.pos),
        qd_to_numpy(scene_clean.sim.fem_solver.fem_state.vertices.pos),
        tol=1e-12,
    )

    # Snapshot pre-commit clean state for constructing exact single-env references
    pre_pos = qd_to_numpy(scene_mix.sim.fem_solver.fem_state.vertices.pos).copy()
    pre_vel = qd_to_numpy(scene_mix.sim.fem_solver.fem_state.vertices.vel).copy()
    rest_a = tensor_to_array(cloth_a.init_positions, dtype=np.float64)
    tris_a = cloth_a.elems.astype(np.int32)
    rest_b = tensor_to_array(cloth_b.init_positions, dtype=np.float64)
    tris_b = cloth_b.elems.astype(np.int32)

    # Build topology transforms:
    # - (env=1, cloth_a / region=1): delete rightmost column (shrink)
    # - (env=2, cloth_a / region=1): split 4 interior triangles at centroids (grow)
    # - (env=2, cloth_b / region=2): cut along vertical seam (duplicate vertices, dihedral hinges)
    t_env1_a = _build_delete_last_column_transform(rest_a, tris_a, N_X, N_Y)
    t_env2_a = _build_split_triangles_transform(rest_a, tris_a, [0, 3, 6, 9])
    t_env2_b = _build_vertical_cut_transform(rest_b, tris_b, N_X, N_Y)

    validated = harness_mix.commit_transforms(
        {
            (1, 1): t_env1_a,
            (1, 2): t_env2_a,
            (2, 2): t_env2_b,
        }
    )

    # Verify CoW sharing invariants:
    # - env 0, 3 remain clean
    # - env 1, 2 are mutated
    # - (region=2, env=1) (cloth_b in env 1) MUST stay shared (zero-copy template geometry!)
    cow = harness_mix.cow_state
    assert cow.env_is_mutated.device == gs.device
    assert_equal(cow.env_is_mutated, [False, True, True, False])
    assert not cow.region_geometry_is_shared(1, 1)
    assert cow.region_geometry_is_shared(2, 1)
    assert not cow.region_geometry_is_shared(1, 2)
    assert not cow.region_geometry_is_shared(2, 2)
    # Verify underlying CowColumn slice range for (region=2, env=1) points into the shared template prefix
    slot_2_1 = 2 * N_ENVS + 1
    assert (
        int(qd_to_torch(cow.dynamic.node_mass.ranges.begin, copy=False)[slot_2_1].item()) < cow._node_mass._shared_total
    )
    assert (
        int(qd_to_torch(cow.dynamic.dhinge_verts_idx.ranges.begin, copy=False)[slot_2_1].item())
        < cow._dhinge_verts_idx._shared_total
    )

    # Step 10 more steps on both batches
    for _ in range(POST_STEPS):
        harness_mix.step()
        harness_clean.step()

    # Check clean envs (0 and 3) match all-clean reference batch (< 1e-12; bit-exact on CPU)
    mix_clean_pos = qd_to_numpy(scene_mix.sim.fem_solver.fem_state.vertices.pos)
    ref_clean_pos = qd_to_numpy(scene_clean.sim.fem_solver.fem_state.vertices.pos)
    for clean_env in (0, 3):
        if gs.backend == gs.cpu:
            assert_equal(mix_clean_pos[:, clean_env], ref_clean_pos[:, clean_env])
        else:
            assert_allclose(mix_clean_pos[:, clean_env], ref_clean_pos[:, clean_env], tol=1e-12)

    # Verify dof_idx contact-surface bridge populated non-overlapping DOF indices for mutated envs
    for env in (1, 2):
        for r in (1, 2):
            dofs_r = cow._dof_idx.read_slice(r, env)
            n_v_r = int(dofs_r.shape[0])
            expected_start = int(cow.env_fem_dof_start[env].item()) + 3 * int(cow.region_vert_offsets[r, env].item())
            assert_equal(dofs_r, expected_start + 3 * np.arange(n_v_r, dtype=gs.np_int))

    # Build standalone single-env reference for env=1: cloth_a deleted column (only left top corner survives), cloth_b unchanged
    va1 = validated[(1, 1)]
    sa, ea = cloth_a.v_start, cloth_a.v_start + cloth_a.n_vertices
    sb, eb = cloth_b.v_start, cloth_b.v_start + cloth_b.n_vertices
    pre_pos_t = torch.as_tensor(pre_pos, dtype=gs.tc_float, device=gs.device)
    pre_vel_t = torch.as_tensor(pre_vel, dtype=gs.tc_float, device=gs.device)
    pos_env1_a_init = tensor_to_array(
        apply_coo_spmv(va1.wv_row, va1.wv_col, va1.wv_val, va1.n_new_verts, pre_pos_t[sa:ea, 1])
    )
    vel_env1_a_init = tensor_to_array(
        apply_coo_spmv(va1.wv_row, va1.wv_col, va1.wv_val, va1.n_new_verts, pre_vel_t[sa:ea, 1])
    )
    # Surviving constrained vertex in env 1 cloth_a: top-left corner (n_y - 1) * n_x mapped to new index (n_y - 1) * (n_x - 1)
    env1_a_pin = [(N_Y - 1) * (N_X - 1)]
    env1_a_pin_target = rest_a[[top_corners[0]]]
    env1_ref = _run_standalone_single_env_reference(
        tmp_path,
        "env1",
        [
            (
                tensor_to_array(va1.new_rest_pos, dtype=np.float64),
                tensor_to_array(va1.new_tris, dtype=np.int32),
                pos_env1_a_init,
                vel_env1_a_init,
                "quadratic",
                env1_a_pin,
                env1_a_pin_target,
            ),
            (rest_b, tris_b, pre_pos[sb:eb, 1], pre_vel[sb:eb, 1], "hinge", top_corners, rest_b[top_corners]),
        ],
        POST_STEPS,
    )
    assert_allclose(cow.get_region_positions(1, 1), env1_ref[0][0], tol=1e-10)
    assert_allclose(cow.get_region_velocities(1, 1), env1_ref[0][1], tol=1e-10)
    assert_allclose(cow.get_region_positions(2, 1), env1_ref[1][0], tol=1e-10)
    assert_allclose(cow.get_region_velocities(2, 1), env1_ref[1][1], tol=1e-10)

    # Build standalone single-env reference for env=2: cloth_a split, cloth_b cut
    va2 = validated[(1, 2)]
    vb2 = validated[(2, 2)]
    pos_env2_a_init = tensor_to_array(
        apply_coo_spmv(va2.wv_row, va2.wv_col, va2.wv_val, va2.n_new_verts, pre_pos_t[sa:ea, 2])
    )
    vel_env2_a_init = tensor_to_array(
        apply_coo_spmv(va2.wv_row, va2.wv_col, va2.wv_val, va2.n_new_verts, pre_vel_t[sa:ea, 2])
    )
    pos_env2_b_init = tensor_to_array(
        apply_coo_spmv(vb2.wv_row, vb2.wv_col, vb2.wv_val, vb2.n_new_verts, pre_pos_t[sb:eb, 2])
    )
    vel_env2_b_init = tensor_to_array(
        apply_coo_spmv(vb2.wv_row, vb2.wv_col, vb2.wv_val, vb2.n_new_verts, pre_vel_t[sb:eb, 2])
    )
    env2_ref = _run_standalone_single_env_reference(
        tmp_path,
        "env2",
        [
            (
                tensor_to_array(va2.new_rest_pos, dtype=np.float64),
                tensor_to_array(va2.new_tris, dtype=np.int32),
                pos_env2_a_init,
                vel_env2_a_init,
                "quadratic",
                top_corners,
                rest_a[top_corners],
            ),
            (
                tensor_to_array(vb2.new_rest_pos, dtype=np.float64),
                tensor_to_array(vb2.new_tris, dtype=np.int32),
                pos_env2_b_init,
                vel_env2_b_init,
                "hinge",
                top_corners,
                rest_b[top_corners],
            ),
        ],
        POST_STEPS,
    )
    assert_allclose(cow.get_region_positions(1, 2), env2_ref[0][0], tol=1e-10)
    assert_allclose(cow.get_region_velocities(1, 2), env2_ref[0][1], tol=1e-10)
    assert_allclose(cow.get_region_positions(2, 2), env2_ref[1][0], tol=1e-10)
    assert_allclose(cow.get_region_velocities(2, 2), env2_ref[1][1], tol=1e-10)

    harness_mix.destroy()
    harness_clean.destroy()


def test_constraint_migration_and_runtime_edits(tmp_path):
    """Verify hard/soft constraint migration across split/cut and runtime set/remove_vertex_constraints."""
    N_X, N_Y = 3, 3
    verts, tris = _make_grid_mesh(N_X, N_Y, size_x=0.3, size_y=0.3)
    mesh_path = _export_obj(tmp_path, "grid_3x3", verts, tris)

    scene = gs.Scene(
        sim_options=gs.options.SimOptions(dt=DT, substeps=1, gravity=GRAVITY),
        show_viewer=False,
    )
    cloth = scene.add_entity(
        morph=gs.morphs.Mesh(pos=(0.0, 0.0, 0.5), file=mesh_path),
        material=IPCCloth(E=2e4, bending="quadratic", bending_E=5e4, mutable_topology=True),
    )
    scene.build(n_envs=2)

    # Pin the ENTIRE top edge (vertices 6, 7, 8) hard, and bottom-left vertex 0 soft
    top_edge = [6, 7, 8]
    init_pos = cloth.get_verts_pos()
    cloth.set_vertex_constraints(verts_idx_local=top_edge, target_poss=init_pos[:, top_edge, :].clone())
    soft_target = init_pos[:, [0], :].clone()
    soft_target[..., 2] += 0.05
    cloth.set_vertex_constraints(verts_idx_local=[0], target_poss=soft_target, is_soft_constraint=True, stiffness=5e3)

    harness = _FEMNewtonHarness(scene, [cloth], enable_cow=True)
    for _ in range(3):
        harness.step()

    # In env 1: split triangle (4, 8, 7) (vertices 7 & 8 constrained, 4 free -> centroid must be FREE)
    # AND split top edge (6, 7) at its midpoint (BOTH parents 6 & 7 hard-constrained -> midpoint must be HARD-CONSTRAINED!)
    rest_pos = tensor_to_array(cloth.init_positions, dtype=np.float64)
    old_tris = cloth.elems.astype(np.int32)
    # Identify the triangle containing edge (6, 7): in grid 3x3, cell (0,1) has v00=3, v10=4, v01=6, v11=7 -> tris [3,4,7] and [3,7,6]
    # And cell (1,1) has v00=4, v10=5, v01=7, v11=8 -> tris [4,5,8] and [4,8,7]
    idx_376 = int(np.flatnonzero((old_tris == [3, 7, 6]).all(axis=1))[0])
    idx_487 = int(np.flatnonzero((old_tris == [4, 8, 7]).all(axis=1))[0])

    # New vertex 9 = 0.5*v6 + 0.5*v7 (both hard-constrained -> inherits hard constraint)
    # New vertex 10 = (v4 + v7 + v8)/3 (mixed free/constrained -> released, unconstrained; cols sorted per row!)
    wv_row = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 10, 10, 10]
    wv_col = [0, 1, 2, 3, 4, 5, 6, 7, 8, 6, 7, 4, 7, 8]
    wv_val = [1.0] * 9 + [0.5, 0.5, 1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0]

    new_tris = []
    wt_row = []
    wt_col = []
    wt_val = []
    for t_i, tri in enumerate(old_tris):
        if t_i == idx_376:
            for sub in ([3, 7, 9], [3, 9, 6]):
                wt_row.append(len(new_tris))
                wt_col.append(t_i)
                wt_val.append(0.5)
                new_tris.append(sub)
        elif t_i == idx_487:
            for sub in ([4, 8, 10], [8, 7, 10], [7, 4, 10]):
                wt_row.append(len(new_tris))
                wt_col.append(t_i)
                wt_val.append(1.0 / 3.0)
                new_tris.append(sub)
        else:
            wt_row.append(len(new_tris))
            wt_col.append(t_i)
            wt_val.append(1.0)
            new_tris.append(tri.tolist())

    wv = _make_coo(wv_row, wv_col, wv_val, 11, len(rest_pos))
    wt = _make_coo(wt_row, wt_col, wt_val, len(new_tris), len(old_tris))
    new_tris_t = torch.as_tensor(new_tris, dtype=gs.tc_int, device=gs.device).contiguous()
    transform = TopoTransform().register(VERT, wv).register(TRI, wt, new_tris_t)

    harness.commit_transforms({(1, 1): transform})
    cow = harness.cow_state

    # Verify migrated constraints directly on gs.device
    con_has = cow._has_constraint.read_slice(1, 1)
    con_soft = cow._is_soft_constraint.read_slice(1, 1)
    assert bool(con_has[6].item()) and bool(con_has[7].item()) and bool(con_has[8].item())
    assert bool(con_has[9].item()) and not bool(con_soft[9].item())  # midpoint of two hard-constrained parents
    assert not bool(con_has[10].item())  # centroid with a free parent must be released
    assert bool(con_has[0].item()) and bool(con_soft[0].item())  # surviving soft constraint preserved

    v10_z_before = float(cow.get_region_positions(1, 1)[10, 2].item())
    expected_v9_target = 0.5 * (rest_pos[6] + rest_pos[7])
    for _ in range(10):
        harness.step()

    pos_after = tensor_to_array(cow.get_region_positions(1, 1))
    # Hard constrained parents + interpolated midpoint remain pinned to target
    assert_allclose(pos_after[top_edge], rest_pos[top_edge], tol=1e-10)
    assert_allclose(pos_after[9], expected_v9_target, tol=1e-10)
    # Released interior vertex 10 sagged physically under gravity
    assert pos_after[10, 2] < v10_z_before - 1e-3

    # Runtime constraint edit: pull vertex 2 (bottom-right, currently free) upward with a hard target on gs.device
    pull_target = pos_after[2].copy()
    pull_target[2] += 0.15
    cow.set_vertex_constraints(
        1,
        1,
        torch.tensor([2], dtype=gs.tc_int, device=gs.device),
        torch.as_tensor(pull_target[None, :], dtype=gs.tc_float, device=gs.device),
    )
    for _ in range(5):
        harness.step()
    pos_pulled = tensor_to_array(cow.get_region_positions(1, 1))
    assert_allclose(pos_pulled[2], pull_target, tol=1e-4)

    # Remove a single constraint via device tensor, then remove all remaining constraints (verts_idx=None)
    cow.remove_vertex_constraints(1, 1, torch.tensor([2], dtype=gs.tc_int, device=gs.device))
    assert not bool(cow._has_constraint.read_slice(1, 1)[2].item())
    assert bool(cow._has_constraint.read_slice(1, 1)[6].item())

    z6_before_release = float(pos_pulled[6, 2])
    cow.remove_vertex_constraints(1, 1)
    assert not bool(cow._has_constraint.read_slice(1, 1).any().item())
    for _ in range(10):
        harness.step()
    pos_released = tensor_to_array(cow.get_region_positions(1, 1))
    assert pos_released[6, 2] < z6_before_release - 1e-3

    harness.destroy()


def test_all_mutated_and_whole_region_deletion(tmp_path):
    """Verify `n_clean == 0` (all envs mutated) and whole-region deletion (`n_verts == 0, n_tris == 0`)."""
    N_ENVS = 3
    N_X, N_Y = 4, 3
    scene, cloth_a, cloth_b, _ = _create_two_cloth_scene(tmp_path, N_ENVS, mutable=True, n_x=N_X, n_y=N_Y)
    harness = _FEMNewtonHarness(scene, [cloth_a, cloth_b], enable_cow=True)

    for _ in range(2):
        harness.step()

    rest_a = tensor_to_array(cloth_a.init_positions, dtype=np.float64)
    tris_a = cloth_a.elems.astype(np.int32)
    rest_b = tensor_to_array(cloth_b.init_positions, dtype=np.float64)
    tris_b = cloth_b.elems.astype(np.int32)

    # Mutate ALL 3 envs so n_clean == 0:
    # - env 0: cloth_a completely deleted (0 verts, 0 tris), cloth_b shared!
    # - env 1: cloth_a AND cloth_b BOTH completely deleted (0 total verts in env 1!)
    # - env 2: cloth_a split, cloth_b cut
    harness.commit_transforms(
        {
            (1, 0): _build_empty_transform(len(rest_a), len(tris_a)),
            (1, 1): _build_empty_transform(len(rest_a), len(tris_a)),
            (2, 1): _build_empty_transform(len(rest_b), len(tris_b)),
            (1, 2): _build_split_triangles_transform(rest_a, tris_a, [0, 2]),
            (2, 2): _build_vertical_cut_transform(rest_b, tris_b, N_X, N_Y),
        }
    )

    cow = harness.cow_state
    assert int(qd_to_torch(cow.dynamic.n_clean_envs, copy=False).item()) == 0
    assert_equal(cow.env_is_mutated, [True, True, True])
    assert int(cow.env_fem_n_verts[0].item()) == len(rest_b)
    assert int(cow.env_fem_n_verts[1].item()) == 0
    assert cow.get_region_positions(1, 0).shape == (0, 3)
    assert cow.get_region_positions(1, 1).shape == (0, 3)
    assert cow.get_region_positions(2, 1).shape == (0, 3)

    for _ in range(8):
        harness.step()

    # Finite positions everywhere; surviving cloths moved physically under gravity
    pos_0_b = cow.get_region_positions(2, 0)
    pos_2_a = cow.get_region_positions(1, 2)
    pos_2_b = cow.get_region_positions(2, 2)
    assert torch.isfinite(pos_0_b).all()
    assert torch.isfinite(pos_2_a).all()
    assert torch.isfinite(pos_2_b).all()
    assert float(pos_0_b[:, 2].min().item()) < 0.495
    assert float(pos_2_a[:, 2].min().item()) < 0.495
    assert float(pos_2_b[:, 2].min().item()) < 0.495

    # Now delete ALL remaining regions in env 0 and env 2 so total_fem_dofs == 0 across entire batch!
    topo_2_0 = harness.registry.get_topology(2, 0)
    topo_1_2 = harness.registry.get_topology(1, 2)
    topo_2_2 = harness.registry.get_topology(2, 2)
    harness.commit_transforms(
        {
            (2, 0): _build_empty_transform(topo_2_0.n_verts, topo_2_0.n_tris),
            (1, 2): _build_empty_transform(topo_1_2.n_verts, topo_1_2.n_tris),
            (2, 2): _build_empty_transform(topo_2_2.n_verts, topo_2_2.n_tris),
        }
    )
    assert int(qd_to_torch(cow.dynamic.total_fem_dofs, copy=False).item()) == 0
    for _ in range(3):
        harness.step()

    harness.destroy()


def test_selective_reset_and_atomic_abort(tmp_path):
    """Verify `reset_envs([1])` restores env 1 to clean while env 2 continues, and `abort_staged()` is bit-exact."""
    N_ENVS = 3
    N_X, N_Y = 4, 3
    scene, cloth_a, cloth_b, _ = _create_two_cloth_scene(tmp_path, N_ENVS, mutable=True, n_x=N_X, n_y=N_Y)
    harness = _FEMNewtonHarness(scene, [cloth_a, cloth_b], enable_cow=True)

    # Save initial clean positions/velocities of env 1 for reset
    init_clean_pos = qd_to_numpy(scene.sim.fem_solver.fem_state.vertices.pos)[:, 1].copy()
    init_clean_vel = qd_to_numpy(scene.sim.fem_solver.fem_state.vertices.vel)[:, 1].copy()

    for _ in range(3):
        harness.step()

    rest_a = tensor_to_array(cloth_a.init_positions, dtype=np.float64)
    tris_a = cloth_a.elems.astype(np.int32)
    rest_b = tensor_to_array(cloth_b.init_positions, dtype=np.float64)
    tris_b = cloth_b.elems.astype(np.int32)

    # Mutate env 1 and env 2
    harness.commit_transforms(
        {
            (1, 1): _build_delete_last_column_transform(rest_a, tris_a, N_X, N_Y),
            (1, 2): _build_split_triangles_transform(rest_a, tris_a, [0, 1, 2]),
            (2, 2): _build_vertical_cut_transform(rest_b, tris_b, N_X, N_Y),
        }
    )

    for _ in range(4):
        harness.step()

    cow = harness.cow_state

    # Test atomic abort: stage a big split on env 2 (forcing pool growth), then abort_staged()
    env2_a_before_abort = cow.get_region_positions(1, 2).clone()
    env2_b_before_abort = cow.get_region_positions(2, 2).clone()
    env2_vel_before_abort = cow.get_region_velocities(1, 2).clone()
    topo_2_1 = harness.registry.get_topology(1, 2)
    big_split = _build_split_triangles_transform(
        tensor_to_array(topo_2_1.rest_pos, dtype=np.float64),
        tensor_to_array(topo_2_1.tris, dtype=np.int32),
        list(range(topo_2_1.n_tris)),
    )
    val_big = validate_entity_transform(
        big_split,
        topo_2_1.n_verts,
        topo_2_1.n_tris,
        topo_2_1.rest_pos,
        topo_2_1.tris,
    )
    cow.stage_commit(
        {(1, 2): val_big},
        current_clean_pos=qd_to_torch(scene.sim.fem_solver.fem_state.vertices.pos, copy=False),
        current_clean_vel=qd_to_torch(scene.sim.fem_solver.fem_state.vertices.vel, copy=False),
        clean_constraints_reader=scene.sim.fem_solver.vertex_constraints,
    )
    assert cow.is_staged
    cow.abort_staged()
    assert not cow.is_staged
    assert_equal(cow.get_region_positions(1, 2), env2_a_before_abort)
    assert_equal(cow.get_region_positions(2, 2), env2_b_before_abort)
    assert_equal(cow.get_region_velocities(1, 2), env2_vel_before_abort)

    # Snapshot env 2 state before selective reset of env 1 to verify env 2 continues identically
    env2_a_pre_reset = cow.get_region_positions(1, 2).clone()
    env2_b_pre_reset = cow.get_region_positions(2, 2).clone()

    # Selective reset of env 1 via device tensor
    reset_t = torch.tensor([1], dtype=gs.tc_int, device=gs.device)
    harness.registry.reset_envs(reset_t)
    cow.reset_envs(reset_t)
    _kernel_set_fem_env_state(
        1,
        0,
        torch.as_tensor(init_clean_pos, dtype=gs.tc_float, device=gs.device),
        torch.as_tensor(init_clean_vel, dtype=gs.tc_float, device=gs.device),
        scene.sim.fem_solver.fem_state,
    )

    assert_equal(cow.env_is_mutated, [False, False, True])
    assert cow.region_geometry_is_shared(1, 1)
    assert cow.region_geometry_is_shared(2, 1)
    assert not cow.region_geometry_is_shared(1, 2)
    assert_equal(cow.get_region_positions(1, 2), env2_a_pre_reset)
    assert_equal(cow.get_region_positions(2, 2), env2_b_pre_reset)

    # Step 6 steps after reset and verify env 1 matches a fresh clean 1-env trajectory
    POST_RESET_STEPS = 6
    for _ in range(POST_RESET_STEPS):
        harness.step()

    pos_env1_after = qd_to_numpy(scene.sim.fem_solver.fem_state.vertices.pos)[:, 1]
    assert np.isfinite(pos_env1_after).all()
    assert torch.isfinite(cow.get_region_positions(1, 2)).all()
    assert torch.isfinite(cow.get_region_positions(2, 2)).all()

    scene_ref, ca_ref, cb_ref, _ = _create_two_cloth_scene(tmp_path, 1, mutable=False, n_x=N_X, n_y=N_Y)
    harness_ref = _FEMNewtonHarness(scene_ref, [ca_ref, cb_ref], enable_cow=False)
    for _ in range(POST_RESET_STEPS):
        harness_ref.step()
    ref_pos_1 = qd_to_numpy(scene_ref.sim.fem_solver.fem_state.vertices.pos)[:, 0]
    assert_allclose(pos_env1_after, ref_pos_1, tol=1e-12)

    # Full reset via envs_idx=None clears env 2 as well
    cow.reset_envs(None)
    assert_equal(cow.env_is_mutated, [False, False, False])
    assert cow.region_geometry_is_shared(1, 2)
    assert cow.region_geometry_is_shared(2, 2)

    harness.destroy()
    harness_ref.destroy()


def test_immutable_region0_and_link_attached_constraint(tmp_path):
    """Verify Region 0 (immutable cloth) forks state while sharing templates, and link-attached constraints track rigid links."""
    N_X, N_Y = 4, 3
    verts, tris = _make_grid_mesh(N_X, N_Y, size_x=0.3, size_y=0.3)
    mesh_path = _export_obj(tmp_path, "grid_r0", verts, tris)

    scene = gs.Scene(
        sim_options=gs.options.SimOptions(dt=DT, substeps=1, gravity=GRAVITY),
        show_viewer=False,
    )
    box = scene.add_entity(
        morph=gs.morphs.Box(pos=(0.3, 0.15, 0.6), size=(0.05, 0.05, 0.05), fixed=True, batch_fixed_verts=True),
    )
    cloth_imm = scene.add_entity(
        morph=gs.morphs.Mesh(pos=(-0.3, 0.0, 0.5), file=mesh_path),
        material=IPCCloth(E=2e4, bending="quadratic", bending_E=5e4, mutable_topology=False),
    )
    cloth_mut = scene.add_entity(
        morph=gs.morphs.Mesh(pos=(0.3, 0.0, 0.5), file=mesh_path),
        material=IPCCloth(E=2e4, bending="hinge", bending_E=5e4, mutable_topology=True),
    )
    scene.build(n_envs=2)

    top_corners = [(N_Y - 1) * N_X, N_Y * N_X - 1]
    imm_pos = cloth_imm.get_verts_pos()
    cloth_imm.set_vertex_constraints(verts_idx_local=top_corners, target_poss=imm_pos[:, top_corners, :].clone())

    # Attach top corners of cloth_mut to the rigid box link!
    link = box.links[0]
    mut_pos = cloth_mut.get_verts_pos()
    cloth_mut.set_vertex_constraints(
        verts_idx_local=top_corners,
        target_poss=mut_pos[:, top_corners, :].clone(),
        link=link,
    )

    # Use tight Newton/PCG tolerances so Region 0 in env 1 converges cleanly alongside the +0.10m jump on cloth_mut
    harness = _FEMNewtonHarness(
        scene,
        [cloth_imm, cloth_mut],
        enable_cow=True,
        options=IPCCouplerOptions(pcg_tol=1e-10, velocity_tol=1e-8),
    )
    for _ in range(3):
        harness.step()

    rest_mut = tensor_to_array(cloth_mut.init_positions, dtype=np.float64)
    tris_mut = cloth_mut.elems.astype(np.int32)
    harness.commit_transforms({(1, 1): _build_split_triangles_transform(rest_mut, tris_mut, [0, 2])})

    cow = harness.cow_state
    # Region 0 (immutable cloth) in mutated env 1 MUST share template geometry
    assert cow.region_geometry_is_shared(0, 1)
    assert not cow.region_geometry_is_shared(1, 1)
    # Verify link_idx migrated properly on top corners of cloth_mut in env 1
    link_ids = cow._link_idx.read_slice(1, 1)
    assert int(link_ids[top_corners[0]].item()) == link.idx
    assert int(link_ids[top_corners[1]].item()) == link.idx

    # Move the rigid box in env 1 upward by +0.10m, flush lazy rigid FK (as Simulator does before coupling), and step!
    box.set_pos(torch.tensor([[0.3, 0.15, 0.70]], dtype=gs.tc_float, device=gs.device), envs_idx=[1])
    _ = box.get_pos()
    for _ in range(5):
        harness.step()

    # The link-attached corners in env 1 must follow the moved box (+0.10m in z)!
    pos_mut_env1 = tensor_to_array(cow.get_region_positions(1, 1))
    expected_corners = rest_mut[top_corners] + np.array([0.0, 0.0, 0.10])
    assert_allclose(pos_mut_env1[top_corners], expected_corners, tol=1e-4)

    # Region 0 in env 1 must stay finite and match env 0 (both had identical Region 0 geometry & constraints!)
    pos_imm_env1 = tensor_to_array(cow.get_region_positions(0, 1))
    pos_imm_env0 = qd_to_numpy(scene.sim.fem_solver.fem_state.vertices.pos)[
        cloth_imm.v_start : cloth_imm.v_start + cloth_imm.n_vertices, 0
    ]
    assert_allclose(pos_imm_env1, pos_imm_env0, tol=1e-10)

    harness.destroy()


def test_fem_cow_zero_numpy_static_gate():
    """Rev 10 static gate: gs_ipc/coupler/fem_cow.py must have zero NumPy, hasattr, except Exception, or non-ASCII."""
    src_path = Path(inspect.getsourcefile(fem_cow_module))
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
    assert "np" not in vars(fem_cow_module)
    assert "numpy" not in vars(fem_cow_module)
    non_ascii = [ch for ch in source if ord(ch) >= 128]
    assert not non_ascii, f"Non-ASCII characters found in {src_path}: {non_ascii[:10]}"


def test_fem_cow_zero_alloc_commit_and_validation(tmp_path):
    """Rev 10 zero-alloc Phase 3 commit_staged() (including pool growth), OOM rollback, and strict tensor checks."""
    N_X, N_Y = 3, 3
    scene, cloth_a, cloth_b, _ = _create_two_cloth_scene(tmp_path, 2, mutable=True, n_x=N_X, n_y=N_Y)
    harness = _FEMNewtonHarness(scene, [cloth_a, cloth_b], enable_cow=True)
    cow = harness.cow_state
    assert cow is not None

    try:
        rest_a = tensor_to_array(cloth_a.init_positions, dtype=np.float64)
        tris_a = cloth_a.elems.astype(np.int32)
        topo_a = harness.registry.get_topology(1, 1)
        val_1 = validate_entity_transform(
            _build_split_triangles_transform(rest_a, tris_a, [0, 2]),
            topo_a.n_verts,
            topo_a.n_tris,
            topo_a.rest_pos,
            topo_a.tris,
        )

        # Reject NumPy / wrong-device clean pos/vel in stage_commit
        clean_pos_t = qd_to_torch(scene.sim.fem_solver.fem_state.vertices.pos, copy=False)
        clean_vel_t = qd_to_torch(scene.sim.fem_solver.fem_state.vertices.vel, copy=False)
        with pytest.raises(TypeError):
            cow.stage_commit(
                {(1, 1): val_1},
                current_clean_pos=qd_to_numpy(scene.sim.fem_solver.fem_state.vertices.pos),
                current_clean_vel=clean_vel_t,
            )
        if gs.device.type != "cpu":
            with pytest.raises(TypeError):
                cow.stage_commit(
                    {(1, 1): val_1},
                    current_clean_pos=clean_pos_t.cpu(),
                    current_clean_vel=clean_vel_t,
                )

        # Simulate OOM during Phase 2 stage_commit -> atomic rollback leaves live state untouched
        class FailOnFull(TorchDispatchMode):
            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                if func is torch.ops.aten.full.default:
                    raise MemoryError("simulated Phase 2 OOM")
                return func(*args, **(kwargs or {}))

        with pytest.raises(MemoryError):
            with FailOnFull():
                cow.stage_commit(
                    {(1, 1): val_1},
                    current_clean_pos=clean_pos_t,
                    current_clean_vel=clean_vel_t,
                    clean_constraints_reader=scene.sim.fem_solver.vertex_constraints,
                )
        assert not cow.is_staged
        assert_equal(cow.env_is_mutated, [False, False])

        # Stage Clean -> Mutated commit (grows CowColumn pools), then verify commit_staged() performs ZERO alloc ops
        cow.stage_commit(
            {(1, 1): val_1},
            current_clean_pos=clean_pos_t,
            current_clean_vel=clean_vel_t,
            clean_constraints_reader=scene.sim.fem_solver.vertex_constraints,
        )
        assert cow.is_staged

        commit_ops: list[str] = []

        class RecordOps(TorchDispatchMode):
            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                commit_ops.append(str(func))
                return func(*args, **(kwargs or {}))

        with RecordOps():
            cow.commit_staged()

        assert not cow.is_staged
        assert all(op in ("aten.copy_.default", "aten.slice.Tensor") for op in commit_ops), (
            f"Unexpected allocating torch ops during first commit_staged(): {commit_ops}"
        )
        assert_equal(cow.env_is_mutated, [False, True])

        # Stage a second growing Mutated -> Mutated split commit (triggers _kernel_move_items) and re-check zero alloc
        val_2 = validate_entity_transform(
            _build_split_triangles_transform(
                tensor_to_array(val_1.new_rest_pos, dtype=np.float64),
                tensor_to_array(val_1.new_tris, dtype=np.int32),
                list(range(val_1.n_new_tris)),
            ),
            val_1.n_new_verts,
            val_1.n_new_tris,
            val_1.new_rest_pos,
            val_1.new_tris,
        )
        cow.stage_commit({(1, 1): val_2})
        commit_ops.clear()
        with RecordOps():
            cow.commit_staged()
        assert all(op in ("aten.copy_.default", "aten.slice.Tensor") for op in commit_ops), (
            f"Unexpected allocating torch ops during growing commit_staged(): {commit_ops}"
        )

        # Strict validation on set_vertex_constraints & remove_vertex_constraints
        good_v = torch.tensor([0], dtype=gs.tc_int, device=gs.device)
        good_p = torch.zeros((1, 3), dtype=gs.tc_float, device=gs.device)
        with pytest.raises(TypeError):
            cow.set_vertex_constraints(1, 1, [0], good_p)
        with pytest.raises(TypeError):
            cow.set_vertex_constraints(1, 1, np.array([0], dtype=gs.np_int), good_p)
        with pytest.raises(TypeError):
            cow.set_vertex_constraints(1, 1, good_v, np.zeros((1, 3), dtype=gs.np_float))
        with pytest.raises(TypeError):
            cow.remove_vertex_constraints(1, 1, [0])
        with pytest.raises(TypeError):
            cow.remove_vertex_constraints(1, 1, torch.tensor([0.0], dtype=gs.tc_float, device=gs.device))
        with pytest.raises(ValueError):
            cow.set_vertex_constraints(
                1, 1, torch.tensor([val_2.n_new_verts], dtype=gs.tc_int, device=gs.device), good_p
            )
        with pytest.raises(ValueError):
            cow.remove_vertex_constraints(1, 1, torch.tensor([-1], dtype=gs.tc_int, device=gs.device))
        # F3/F4: reject int64 wraparound (2**32), complex dtypes, and out-of-range link_idx on FEMCowState directly
        wrap_i64 = torch.tensor([1 << 32], dtype=torch.int64, device=gs.device)
        complex_t = torch.tensor([1 + 2j], dtype=torch.complex64, device=gs.device)
        with pytest.raises(ValueError):
            cow.set_vertex_constraints(1, 1, wrap_i64, good_p)
        with pytest.raises(ValueError):
            cow.remove_vertex_constraints(1, 1, wrap_i64)
        with pytest.raises(TypeError):
            cow.set_vertex_constraints(1, 1, complex_t, good_p)
        with pytest.raises(TypeError):
            cow.remove_vertex_constraints(1, 1, complex_t)
        with pytest.raises(TypeError):
            cow.set_vertex_constraints(1, 1, good_v, torch.zeros((1, 3), dtype=torch.complex64, device=gs.device))
        with pytest.raises(TypeError):
            cow.reset_envs(complex_t)
        with pytest.raises(ValueError):
            cow.set_vertex_constraints(1, 1, good_v, good_p, link_idx=-2)
        with pytest.raises(ValueError):
            cow.set_vertex_constraints(1, 1, good_v, good_p, link_idx=wrap_i64)
        if cow._links_state is not None:
            with pytest.raises(ValueError):
                cow.set_vertex_constraints(
                    1, 1, good_v, good_p, link_idx=cow._links_state.pos.shape[0], link_local_pos=good_p
                )
        # R2-1: narrow integer dtypes (uint8, int8, int16) work without scalar-bound wraparound
        for narrow_dt in (torch.uint8, torch.int8, torch.int16):
            narrow_v = torch.tensor([0], dtype=narrow_dt, device=gs.device)
            narrow_link = torch.tensor([0], dtype=narrow_dt, device=gs.device)
            cow.set_vertex_constraints(1, 1, narrow_v, good_p)
            cow.remove_vertex_constraints(1, 1, narrow_v)
            if cow._links_state is not None and cow._links_state.pos.shape[0] > 0:
                cow.set_vertex_constraints(1, 1, narrow_v, good_p, link_idx=narrow_link, link_local_pos=good_p)
                cow.remove_vertex_constraints(1, 1, narrow_v)
            elif cow._links_state is None:
                cow.set_vertex_constraints(1, 1, narrow_v, good_p, link_idx=narrow_link, link_local_pos=good_p)
                cow.remove_vertex_constraints(1, 1, narrow_v)
            cow.reset_envs(torch.tensor([0], dtype=narrow_dt, device=gs.device))
        if gs.device.type != "cpu":
            with pytest.raises(TypeError):
                cow.set_vertex_constraints(1, 1, good_v.cpu(), good_p)
            with pytest.raises(TypeError):
                cow.set_vertex_constraints(1, 1, good_v, good_p.cpu())
            with pytest.raises(TypeError):
                cow.remove_vertex_constraints(1, 1, good_v.cpu())
    finally:
        harness.destroy()


def test_fem_cow_inference_mode_safety(tmp_path):
    """Rev 10 inference-mode safety: first commit & constraint edits inside torch.inference_mode never poison normal mode."""
    N_X, N_Y = 3, 3
    scene, cloth_a, cloth_b, _ = _create_two_cloth_scene(tmp_path, 2, mutable=True, n_x=N_X, n_y=N_Y)
    harness = _FEMNewtonHarness(scene, [cloth_a, cloth_b], enable_cow=True)
    cow = harness.cow_state
    assert cow is not None

    try:
        rest_a = tensor_to_array(cloth_a.init_positions, dtype=np.float64)
        tris_a = cloth_a.elems.astype(np.int32)

        with torch.inference_mode():
            t1 = _build_split_triangles_transform(rest_a, tris_a, [0, 1])
            assert t1.matrix(VERT).row.is_inference()
            harness.commit_transforms({(1, 1): t1})

            for tensor in (
                cow.env_is_mutated,
                cow.env_fem_n_verts,
                cow.env_fem_dof_start,
                cow.region_vert_offsets,
                cow._env_is_mutated,
                cow._geom_is_shared,
                cow._n_nodes,
                cow.get_region_positions(1, 1),
                cow.get_region_velocities(1, 1),
            ):
                assert tensor.device == gs.device
                assert not tensor.is_inference()

            inf_verts = torch.tensor([0], dtype=gs.tc_int, device=gs.device)
            inf_target = cow.get_region_positions(1, 1)[[0]] + 0.01
            assert inf_verts.is_inference() and inf_target.is_inference()
            cow.set_vertex_constraints(1, 1, inf_verts, inf_target)
            cow.remove_vertex_constraints(1, 1, inf_verts)

        # Subsequent normal-mode step, second commit, constraint edit, step, and reset_envs must all succeed cleanly
        harness.step()
        topo_1 = harness.registry.get_topology(1, 1)
        t2 = _build_split_triangles_transform(
            tensor_to_array(topo_1.rest_pos, dtype=np.float64),
            tensor_to_array(topo_1.tris, dtype=np.int32),
            [0, 2],
        )
        harness.commit_transforms({(1, 1): t2})

        live_pos = cow.get_region_positions(1, 1)
        assert not live_pos.is_inference()
        cow.set_vertex_constraints(
            1,
            1,
            torch.tensor([1], dtype=gs.tc_int, device=gs.device),
            live_pos[[1]].clone(),
        )
        harness.step()
        cow.remove_vertex_constraints(1, 1)

        reset_t = torch.tensor([1], dtype=gs.tc_int, device=gs.device)
        harness.registry.reset_envs(reset_t)
        cow.reset_envs(reset_t)
        assert_equal(cow.env_is_mutated, [False, False])
        harness.step()
    finally:
        harness.destroy()
