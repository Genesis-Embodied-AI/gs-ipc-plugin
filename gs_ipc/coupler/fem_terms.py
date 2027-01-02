"""Energy terms of the finite element method (FEM) nodes: inertia, membrane, bending, and volumetric elasticity."""

from collections.abc import Iterator

import numpy as np

import quadrants as qd

import genesis as gs
from gs_ipc.materials import (
    func_baraff_witkin_energy,
    func_baraff_witkin_gradient_hessian,
    func_dihedral_angle,
    func_dihedral_bending_energy,
    func_dihedral_bending_gradient_hessian,
    func_isotropic_frame_block,
    func_quadratic_bending_energy,
    func_quadratic_bending_gradient_hessian,
    func_stable_neohookean_energy,
    func_stable_neohookean_hessian_frame,
    func_stable_neohookean_pk1,
    func_tet_deformation_gradient,
    func_triangle_deformation_gradient,
    func_triangle_gradient_hessian,
)
from gs_ipc.numerics.bcoo import func_add_by_key, func_write_triplet
from gs_ipc.numerics.newton import FEM_DYNAMIC_MODE, DofSegmentConfig, NewtonEnvsState, NewtonStages
from gs_ipc.numerics.newton_rows import (
    NewtonRowsState,
    NewtonStaticBin,
    func_add_vec3,
    func_write_static_block,
)
from genesis.engine.solvers.fem_solver import FEMState
from genesis.utils.data import ConfigItem, Data, DataItem, DataKind, Size, field, iter_data

from .fem_system import (
    FEMNodesInfo,
    FEMNodesState,
    FEMShellRest,
    FEMTetRest,
    func_clean_fem_env_dof_start,
    func_is_clean_fem_env,
)

MEMBRANE_TRIANGLES = Size("membrane_triangles")
QUADRATIC_HINGES = Size("quadratic_hinges")
DIHEDRAL_HINGES = Size("dihedral_hinges")
TETRAHEDRA = Size("tetrahedra")


class MembraneTrianglesInfo(Data, kind=DataKind.CONSTANT, shape=(MEMBRANE_TRIANGLES,)):
    """Rest geometry and membrane material parameters of shell triangles."""

    verts_idx: qd.Tensor = field((int, 3))
    rest_inv: qd.Tensor = field((float, (2, 2)))
    volume: qd.Tensor = field(float)
    stretch_stiffness: qd.Tensor = field(float)
    shear_stiffness: qd.Tensor = field(float)
    strain_limit_multiplier: qd.Tensor = field(float)


class QuadraticHingesInfo(Data, kind=DataKind.CONSTANT, shape=(QUADRATIC_HINGES,)):
    """Interior hinges for quadratic bending, vertices ordered `(edge0, edge1, wing0, wing1)`."""

    verts_idx: qd.Tensor = field((int, 4))
    bending_form: qd.Tensor = field((float, (4, 4)))
    stiffness: qd.Tensor = field(float)


class DihedralHingesInfo(Data, kind=DataKind.CONSTANT, shape=(DIHEDRAL_HINGES,)):
    """Interior hinges for dihedral bending, vertices ordered `(wing0, edge0, edge1, wing1)`."""

    verts_idx: qd.Tensor = field((int, 4))
    rest_angle: qd.Tensor = field(float)
    weight: qd.Tensor = field(float)
    stiffness: qd.Tensor = field(float)


class TetrahedraInfo(Data, kind=DataKind.CONSTANT):
    """Rest geometry, Stable Neo-Hookean Lame parameters, and PSD projection constants of volumetric tetrahedra."""

    verts_idx: qd.Tensor = field((int, 4), shape=(TETRAHEDRA,))
    rest_inv: qd.Tensor = field((float, (3, 3)), shape=(TETRAHEDRA,))
    volume: qd.Tensor = field(float, shape=(TETRAHEDRA,))
    mu: qd.Tensor = field(float, shape=(TETRAHEDRA,))
    lam: qd.Tensor = field(float, shape=(TETRAHEDRA,))
    projection_eigen_tolerance: qd.Tensor = field(float, shape=())
    projection_max_sweeps: qd.Tensor = field(int, shape=())


def _upload(uploads) -> None:
    for array, values in uploads:
        array.from_numpy(values.astype(gs.np_float if array.dtype == gs.qd_float else gs.np_int, copy=False))


def _stencil_static_blocks(verts_idx: np.ndarray) -> np.ndarray:
    """Return the node pairs of the upper-triangular blocks of every stencil, stencil by stencil, in writing order."""
    n_stencil = verts_idx.shape[-1]
    i, j = np.triu_indices(n_stencil)
    return np.stack((verts_idx[:, i], verts_idx[:, j]), axis=-1).reshape((-1, 2))


@qd.func
def func_fem_inertia_grad_hess(
    mass: float,
    is_kinematic: bool,
    constraint_mass: float,
    x: qd.types.vector(3),
    pos_tilde: qd.types.vector(3),
    target_pos: qd.types.vector(3),
):
    """Compute local inertia and vertex-constraint pull gradient and 3x3 diagonal Hessian for a free node."""
    eff_mass = qd.select(is_kinematic, gs.qd_float(0.0), mass)
    gradient = eff_mass * (x - pos_tilde) + constraint_mass * (x - target_pos)
    hessian = (eff_mass + constraint_mass) * qd.Matrix.identity(gs.qd_float, 3)
    return gradient, hessian


@qd.func
def func_fem_inertia_energy(
    mass: float,
    is_kinematic: bool,
    constraint_mass: float,
    x: qd.types.vector(3),
    pos_tilde: qd.types.vector(3),
    target_pos: qd.types.vector(3),
) -> float:
    """Compute local inertia and vertex-constraint pull energy for a free node."""
    eff_mass = qd.select(is_kinematic, gs.qd_float(0.0), mass)
    return 0.5 * eff_mass * (x - pos_tilde).norm_sqr() + 0.5 * constraint_mass * (x - target_pos).norm_sqr()


@qd.func
def func_fem_membrane_grad_hess(
    x0: qd.types.vector(3),
    x1: qd.types.vector(3),
    x2: qd.types.vector(3),
    rest_inv: qd.types.matrix(2, 2),
    volume: float,
    k_stretch: float,
    k_shear: float,
    strain_lim: float,
    dt: float,
):
    """Compute dt^2*volume-scaled Baraff-Witkin membrane gradient (9,) and PSD Hessian (9, 9)."""
    F = func_triangle_deformation_gradient(x0, x1, x2, rest_inv)
    grad_F, hess_F = func_baraff_witkin_gradient_hessian(F, k_stretch, k_shear, strain_lim)
    gradient, hessian = func_triangle_gradient_hessian(rest_inv, grad_F, hess_F)
    scale = dt * dt * volume
    return scale * gradient, scale * hessian


@qd.func
def func_fem_membrane_energy(
    x0: qd.types.vector(3),
    x1: qd.types.vector(3),
    x2: qd.types.vector(3),
    rest_inv: qd.types.matrix(2, 2),
    volume: float,
    k_stretch: float,
    k_shear: float,
    strain_lim: float,
    dt: float,
) -> float:
    """Compute dt^2*volume-scaled Baraff-Witkin membrane energy."""
    F = func_triangle_deformation_gradient(x0, x1, x2, rest_inv)
    return (dt * dt * volume) * func_baraff_witkin_energy(F, k_stretch, k_shear, strain_lim)


@qd.func
def func_fem_quadratic_grad_hess(
    positions: qd.types.matrix(4, 3),
    bending_form: qd.types.matrix(4, 4),
    stiffness: float,
    dt: float,
):
    """Compute dt^2-scaled quadratic hinge bending gradient (12,) and PSD Hessian (12, 12)."""
    gradient, hessian = func_quadratic_bending_gradient_hessian(positions, bending_form, stiffness)
    scale = dt * dt
    return scale * gradient, scale * hessian


@qd.func
def func_fem_quadratic_energy(
    positions: qd.types.matrix(4, 3),
    bending_form: qd.types.matrix(4, 4),
    stiffness: float,
    dt: float,
) -> float:
    """Compute dt^2-scaled quadratic hinge bending energy."""
    return (dt * dt) * func_quadratic_bending_energy(positions, bending_form, stiffness)


@qd.func
def func_fem_dihedral_grad_hess(
    positions: qd.types.matrix(4, 3),
    rest_angle: float,
    weight: float,
    stiffness: float,
    dt: float,
):
    """Compute dt^2-scaled dihedral hinge bending gradient (12,) and PSD Hessian (12, 12)."""
    gradient, hessian = func_dihedral_bending_gradient_hessian(positions, rest_angle, weight, stiffness)
    scale = dt * dt
    return scale * gradient, scale * hessian


@qd.func
def func_fem_dihedral_energy(
    positions: qd.types.matrix(4, 3),
    rest_angle: float,
    weight: float,
    stiffness: float,
    dt: float,
) -> float:
    """Compute dt^2-scaled dihedral hinge bending energy."""
    angle = func_dihedral_angle(positions[0, :], positions[1, :], positions[2, :], positions[3, :])
    return (dt * dt) * func_dihedral_bending_energy(angle, rest_angle, weight, stiffness)


@qd.func
def func_scatter_stencil_triplets(
    triplet_start: int,
    rows,
    is_fixed,
    gradient,
    hessian,
    newton_rows: NewtonRowsState,
):
    """Add gradient entries and write upper-triangular 3x3 Hessian triplets for a stencil of size 3 or 4."""
    n_stencil = qd.static(rows.n)
    for k in qd.static(range(n_stencil)):
        if is_fixed[k] == 0:
            func_add_vec3(newton_rows.gradient, rows[k], gradient[3 * k : 3 * k + 3])
    i_pair = 0
    for i in qd.static(range(n_stencil)):
        for j in qd.static(range(i, n_stencil)):
            block = hessian[3 * i : 3 * i + 3, 3 * j : 3 * j + 3]
            if is_fixed[i] != 0 or is_fixed[j] != 0:
                block = qd.Matrix.zero(gs.qd_float, 3, 3)
            func_write_triplet(triplet_start + i_pair, rows[i], rows[j], block, newton_rows.matrix, is_symmetric=True)
            i_pair += 1


@qd.func
def func_add_fem_stencil_terms(
    i_b: int,
    position_start: int,
    dof_start: int,
    env_dof_start: int,
    verts_idx,
    gradient,
    hessian,
    newton_rows: NewtonRowsState,
    static_bin: NewtonStaticBin,
    nodes_state: FEMNodesState,
):
    """Add the gradient and write the upper-triangular 3x3 Hessian blocks of a shell triangle or hinge."""
    n_stencil = qd.static(verts_idx.n)
    is_fixed = qd.Vector.zero(gs.qd_int, n_stencil)
    dofs = qd.Vector.zero(gs.qd_int, n_stencil)
    for k in qd.static(range(n_stencil)):
        i_v = verts_idx[k]
        is_fixed[k] = gs.qd_int(nodes_state.is_fixed[i_v, i_b])
        dofs[k] = dof_start + env_dof_start + 3 * i_v
    for k in qd.static(range(n_stencil)):
        if is_fixed[k] == 0:
            i_dof = dofs[k]
            func_add_vec3(newton_rows.gradient, i_dof, gradient[3 * k : 3 * k + 3])
    i_pair = 0
    for i in qd.static(range(n_stencil)):
        for j in qd.static(range(i, n_stencil)):
            block = hessian[3 * i : 3 * i + 3, 3 * j : 3 * j + 3]
            if is_fixed[i] != 0 or is_fixed[j] != 0:
                block = qd.Matrix.zero(gs.qd_float, 3, 3)
            i_v = verts_idx[i]
            j_v = verts_idx[j]
            func_write_static_block(position_start + i_pair, i_b, i_v, j_v, block, static_bin)
            i_pair += 1


@qd.data_oriented
class FEMInertia:
    """Inertia and vertex-constraint pull of the FEM nodes."""

    def __init__(
        self,
        segment_config: DofSegmentConfig,
        fem_state: FEMState,
        nodes_state: FEMNodesState,
        nodes_info: FEMNodesInfo,
    ) -> None:
        self._segment_config = segment_config
        self._fem_state = fem_state
        self._nodes_state = nodes_state
        self._nodes_info = nodes_info
        self.fem_dynamic_mode: int = FEM_DYNAMIC_MODE.STATIC

    def build(self, stages: NewtonStages) -> None:
        """Register the inertia assembly and energy into the Newton stages."""
        nodes_idx = np.arange(self._fem_state.vertices.pos.shape[0])
        block_pairs = np.stack((nodes_idx, nodes_idx), axis=-1)
        stages.assembles.add(self, self._segment_config.segment_idx, block_pairs)
        stages.energies.add(self)

    @qd.func
    def func_count_positions(self) -> int:
        """Return the number of static positions of the inertia diagonal per environment."""
        return self._fem_state.vertices.pos.shape[0]

    @qd.func(requires_top_level=True)
    def func_assemble(
        self,
        position_start: int,
        newton_rows: NewtonRowsState,
        static_bin: NewtonStaticBin,
        envs: NewtonEnvsState,
        dynamic: qd.RuntimeTyped,
    ):
        """Assemble the inertia and vertex-constraint gradients and diagonal Hessian blocks."""
        n_vertices = self._fem_state.vertices.pos.shape[0]
        n_envs = self._fem_state.vertices.pos.shape[1]
        for i_v, i_b in qd.ndrange(n_vertices, n_envs):
            if func_is_clean_fem_env(i_b, dynamic, self.fem_dynamic_mode):
                env_dof_start = func_clean_fem_env_dof_start(i_b, n_vertices, dynamic, self.fem_dynamic_mode)
                dof_start = newton_rows.segments_start[qd.static(self._segment_config.segment_idx)]
                i_dof = dof_start + env_dof_start + 3 * i_v
                hessian = qd.Matrix.identity(gs.qd_float, 3)
                if not self._nodes_state.is_fixed[i_v, i_b]:
                    gradient, hessian = func_fem_inertia_grad_hess(
                        self._nodes_info.mass[i_v],
                        self._nodes_state.is_kinematic[i_v, i_b],
                        self._nodes_state.constraint_mass[i_v, i_b],
                        self._fem_state.vertices.pos_next[i_v, i_b],
                        self._nodes_state.pos_tilde[i_v, i_b],
                        self._nodes_state.target_pos[i_v, i_b],
                    )
                    func_add_vec3(newton_rows.gradient, i_dof, gradient)
                func_write_static_block(position_start + i_v, i_b, i_v, i_v, hessian, static_bin)

    @qd.func(requires_top_level=True)
    def func_eval_energy(self, energies: qd.Tensor, envs_mask: qd.Tensor, dynamic: qd.RuntimeTyped):
        """Accumulate per-environment inertia and vertex-constraint energies into `energies`."""
        BLOCK_DIM = qd.static(256)
        n_vertices = self._fem_state.vertices.pos.shape[0]
        n_envs = self._fem_state.vertices.pos.shape[1]
        n_total = n_envs * n_vertices
        qd.loop_config(block_dim=BLOCK_DIM)
        for i_blk, tid in qd.ndrange((n_total + BLOCK_DIM - 1) // BLOCK_DIM, BLOCK_DIM):
            i_th = i_blk * BLOCK_DIM + tid
            i_b_key = gs.qd_int(-1)
            energy = gs.qd_float(0.0)
            if i_th < n_total:
                i_b = i_th // n_vertices
                i_v = i_th % n_vertices
                if (
                    func_is_clean_fem_env(i_b, dynamic, self.fem_dynamic_mode)
                    and envs_mask[i_b]
                    and not self._nodes_state.is_fixed[i_v, i_b]
                ):
                    i_b_key = i_b
                    energy = func_fem_inertia_energy(
                        self._nodes_info.mass[i_v],
                        self._nodes_state.is_kinematic[i_v, i_b],
                        self._nodes_state.constraint_mass[i_v, i_b],
                        self._fem_state.vertices.pos_next[i_v, i_b],
                        self._nodes_state.pos_tilde[i_v, i_b],
                        self._nodes_state.target_pos[i_v, i_b],
                    )
            func_add_by_key(i_b_key, energy, energies)


@qd.data_oriented
class BaraffWitkinMembrane:
    """Baraff-Witkin stretch and shear energy of the shell triangles."""

    def __init__(
        self,
        segment_config: DofSegmentConfig,
        rest: FEMShellRest,
        fem_state: FEMState,
        nodes_state: FEMNodesState,
        nodes_info: FEMNodesInfo,
    ) -> None:
        self._segment_config = segment_config
        self._fem_state = fem_state
        self._nodes_state = nodes_state
        self._nodes_info = nodes_info
        self.fem_dynamic_mode: int = FEM_DYNAMIC_MODE.STATIC
        self.triangles_info = MembraneTrianglesInfo(sizes={MEMBRANE_TRIANGLES: len(rest.triangles_verts_idx)})
        _upload(
            [
                (self.triangles_info.verts_idx, rest.triangles_verts_idx),
                (self.triangles_info.rest_inv, rest.triangles_rest_inv),
                (self.triangles_info.volume, rest.triangles_volume),
                (self.triangles_info.stretch_stiffness, rest.triangles_stretch_stiffness),
                (self.triangles_info.shear_stiffness, rest.triangles_shear_stiffness),
                (self.triangles_info.strain_limit_multiplier, rest.triangles_strain_limit_multiplier),
            ]
        )

    def build(self, stages: NewtonStages, rest: FEMShellRest) -> None:
        """Register the membrane assembly and energy into the Newton stages."""
        block_pairs = _stencil_static_blocks(rest.triangles_verts_idx)
        stages.assembles.add(self, self._segment_config.segment_idx, block_pairs)
        stages.energies.add(self)

    def iter_fixed_data(self) -> Iterator[DataItem | ConfigItem]:
        """Yield fixed-size Data structs owned by the term (freed by Simulator.destroy)."""
        yield from iter_data(self, "triangles_info")

    @qd.func
    def func_count_positions(self) -> int:
        """Return the number of static positions of the membrane triangles per environment (6 per triangle)."""
        TRIANGLE_PAIRS = qd.static(6)
        return TRIANGLE_PAIRS * self.triangles_info.verts_idx.shape[0]

    @qd.func(requires_top_level=True)
    def func_assemble(
        self,
        position_start: int,
        newton_rows: NewtonRowsState,
        static_bin: NewtonStaticBin,
        envs: NewtonEnvsState,
        dynamic: qd.RuntimeTyped,
    ):
        """Assemble Baraff-Witkin membrane stretch and shear gradients and PSD Hessians."""
        TRIANGLE_PAIRS = qd.static(6)
        n_vertices = self._fem_state.vertices.pos.shape[0]
        n_triangles = self.triangles_info.verts_idx.shape[0]
        n_envs = self._fem_state.vertices.pos.shape[1]
        for i_t, i_b in qd.ndrange(n_triangles, n_envs):
            if func_is_clean_fem_env(i_b, dynamic, self.fem_dynamic_mode):
                env_dof_start = func_clean_fem_env_dof_start(i_b, n_vertices, dynamic, self.fem_dynamic_mode)
                dt = self._nodes_info.substep_dt[None]
                dof_start = newton_rows.segments_start[qd.static(self._segment_config.segment_idx)]
                verts_idx = self.triangles_info.verts_idx[i_t]
                i_v1, i_v2, i_v3 = verts_idx[0], verts_idx[1], verts_idx[2]
                gradient, hessian = func_fem_membrane_grad_hess(
                    self._fem_state.vertices.pos_next[i_v1, i_b],
                    self._fem_state.vertices.pos_next[i_v2, i_b],
                    self._fem_state.vertices.pos_next[i_v3, i_b],
                    self.triangles_info.rest_inv[i_t],
                    self.triangles_info.volume[i_t],
                    self.triangles_info.stretch_stiffness[i_t],
                    self.triangles_info.shear_stiffness[i_t],
                    self.triangles_info.strain_limit_multiplier[i_t],
                    dt,
                )
                func_add_fem_stencil_terms(
                    i_b,
                    position_start + TRIANGLE_PAIRS * i_t,
                    dof_start,
                    env_dof_start,
                    verts_idx,
                    gradient,
                    hessian,
                    newton_rows,
                    static_bin,
                    self._nodes_state,
                )

    @qd.func(requires_top_level=True)
    def func_eval_energy(self, energies: qd.Tensor, envs_mask: qd.Tensor, dynamic: qd.RuntimeTyped):
        """Accumulate per-environment Baraff-Witkin membrane energies into `energies`."""
        BLOCK_DIM = qd.static(256)
        n_triangles = self.triangles_info.verts_idx.shape[0]
        n_envs = self._fem_state.vertices.pos.shape[1]
        n_total = n_envs * n_triangles
        qd.loop_config(block_dim=BLOCK_DIM)
        for i_blk, tid in qd.ndrange((n_total + BLOCK_DIM - 1) // BLOCK_DIM, BLOCK_DIM):
            i_th = i_blk * BLOCK_DIM + tid
            i_b_key = gs.qd_int(-1)
            energy = gs.qd_float(0.0)
            if i_th < n_total:
                i_b = i_th // n_triangles
                i_t = i_th % n_triangles
                if func_is_clean_fem_env(i_b, dynamic, self.fem_dynamic_mode) and envs_mask[i_b]:
                    i_b_key = i_b
                    verts_idx = self.triangles_info.verts_idx[i_t]
                    i_v1, i_v2, i_v3 = verts_idx[0], verts_idx[1], verts_idx[2]
                    energy = func_fem_membrane_energy(
                        self._fem_state.vertices.pos_next[i_v1, i_b],
                        self._fem_state.vertices.pos_next[i_v2, i_b],
                        self._fem_state.vertices.pos_next[i_v3, i_b],
                        self.triangles_info.rest_inv[i_t],
                        self.triangles_info.volume[i_t],
                        self.triangles_info.stretch_stiffness[i_t],
                        self.triangles_info.shear_stiffness[i_t],
                        self.triangles_info.strain_limit_multiplier[i_t],
                        self._nodes_info.substep_dt[None],
                    )
            func_add_by_key(i_b_key, energy, energies)


@qd.data_oriented
class QuadraticBending:
    """Quadratic (isometric) bending energy of the interior shell hinges."""

    def __init__(
        self,
        segment_config: DofSegmentConfig,
        rest: FEMShellRest,
        fem_state: FEMState,
        nodes_state: FEMNodesState,
        nodes_info: FEMNodesInfo,
    ) -> None:
        self._segment_config = segment_config
        self._fem_state = fem_state
        self._nodes_state = nodes_state
        self._nodes_info = nodes_info
        self.fem_dynamic_mode: int = FEM_DYNAMIC_MODE.STATIC
        self.hinges_info = QuadraticHingesInfo(sizes={QUADRATIC_HINGES: len(rest.quadratic_hinges_verts_idx)})
        _upload(
            [
                (self.hinges_info.verts_idx, rest.quadratic_hinges_verts_idx),
                (self.hinges_info.bending_form, rest.quadratic_hinges_bending_form),
                (self.hinges_info.stiffness, rest.quadratic_hinges_stiffness),
            ]
        )

    def build(self, stages: NewtonStages, rest: FEMShellRest) -> None:
        """Register the quadratic bending assembly and energy into the Newton stages."""
        block_pairs = _stencil_static_blocks(rest.quadratic_hinges_verts_idx)
        stages.assembles.add(self, self._segment_config.segment_idx, block_pairs)
        stages.energies.add(self)

    def iter_fixed_data(self) -> Iterator[DataItem | ConfigItem]:
        """Yield fixed-size Data structs owned by the term (freed by Simulator.destroy)."""
        yield from iter_data(self, "hinges_info")

    @qd.func
    def func_count_positions(self) -> int:
        """Return the number of static positions of the hinges per environment (10 per hinge)."""
        HINGE_PAIRS = qd.static(10)
        return HINGE_PAIRS * self.hinges_info.verts_idx.shape[0]

    @qd.func(requires_top_level=True)
    def func_assemble(
        self,
        position_start: int,
        newton_rows: NewtonRowsState,
        static_bin: NewtonStaticBin,
        envs: NewtonEnvsState,
        dynamic: qd.RuntimeTyped,
    ):
        """Assemble quadratic hinge bending gradients and PSD Hessians."""
        HINGE_PAIRS = qd.static(10)
        n_vertices = self._fem_state.vertices.pos.shape[0]
        n_envs = self._fem_state.vertices.pos.shape[1]
        n_hinges = self.hinges_info.verts_idx.shape[0]
        for i_h, i_b in qd.ndrange(n_hinges, n_envs):
            if func_is_clean_fem_env(i_b, dynamic, self.fem_dynamic_mode):
                env_dof_start = func_clean_fem_env_dof_start(i_b, n_vertices, dynamic, self.fem_dynamic_mode)
                dt = self._nodes_info.substep_dt[None]
                dof_start = newton_rows.segments_start[qd.static(self._segment_config.segment_idx)]
                verts_idx = self.hinges_info.verts_idx[i_h]
                positions = qd.Matrix.zero(gs.qd_float, 4, 3)
                for k in qd.static(range(4)):
                    i_v = verts_idx[k]
                    positions[k, :] = self._fem_state.vertices.pos_next[i_v, i_b]
                gradient, hessian = func_fem_quadratic_grad_hess(
                    positions, self.hinges_info.bending_form[i_h], self.hinges_info.stiffness[i_h], dt
                )
                func_add_fem_stencil_terms(
                    i_b,
                    position_start + HINGE_PAIRS * i_h,
                    dof_start,
                    env_dof_start,
                    verts_idx,
                    gradient,
                    hessian,
                    newton_rows,
                    static_bin,
                    self._nodes_state,
                )

    @qd.func(requires_top_level=True)
    def func_eval_energy(self, energies: qd.Tensor, envs_mask: qd.Tensor, dynamic: qd.RuntimeTyped):
        """Accumulate per-environment quadratic hinge bending energies into `energies`."""
        BLOCK_DIM = qd.static(256)
        n_envs = self._fem_state.vertices.pos.shape[1]
        n_hinges = self.hinges_info.verts_idx.shape[0]
        n_total = n_envs * n_hinges
        qd.loop_config(block_dim=BLOCK_DIM)
        for i_blk, tid in qd.ndrange((n_total + BLOCK_DIM - 1) // BLOCK_DIM, BLOCK_DIM):
            i_th = i_blk * BLOCK_DIM + tid
            i_b_key = gs.qd_int(-1)
            energy = gs.qd_float(0.0)
            if i_th < n_total:
                i_b = i_th // n_hinges
                i_h = i_th % n_hinges
                if func_is_clean_fem_env(i_b, dynamic, self.fem_dynamic_mode) and envs_mask[i_b]:
                    i_b_key = i_b
                    verts_idx = self.hinges_info.verts_idx[i_h]
                    positions = qd.Matrix.zero(gs.qd_float, 4, 3)
                    for k in qd.static(range(4)):
                        i_v = verts_idx[k]
                        positions[k, :] = self._fem_state.vertices.pos_next[i_v, i_b]
                    energy = func_fem_quadratic_energy(
                        positions,
                        self.hinges_info.bending_form[i_h],
                        self.hinges_info.stiffness[i_h],
                        self._nodes_info.substep_dt[None],
                    )
            func_add_by_key(i_b_key, energy, energies)


@qd.data_oriented
class DihedralBending:
    """Dihedral angle bending energy of the interior shell hinges."""

    def __init__(
        self,
        segment_config: DofSegmentConfig,
        rest: FEMShellRest,
        fem_state: FEMState,
        nodes_state: FEMNodesState,
        nodes_info: FEMNodesInfo,
    ) -> None:
        self._segment_config = segment_config
        self._fem_state = fem_state
        self._nodes_state = nodes_state
        self._nodes_info = nodes_info
        self.fem_dynamic_mode: int = FEM_DYNAMIC_MODE.STATIC
        self.hinges_info = DihedralHingesInfo(sizes={DIHEDRAL_HINGES: len(rest.dihedral_hinges_verts_idx)})
        _upload(
            [
                (self.hinges_info.verts_idx, rest.dihedral_hinges_verts_idx),
                (self.hinges_info.rest_angle, rest.dihedral_hinges_rest_angle),
                (self.hinges_info.weight, rest.dihedral_hinges_weight),
                (self.hinges_info.stiffness, rest.dihedral_hinges_stiffness),
            ]
        )

    def build(self, stages: NewtonStages, rest: FEMShellRest) -> None:
        """Register the dihedral bending assembly and energy into the Newton stages."""
        block_pairs = _stencil_static_blocks(rest.dihedral_hinges_verts_idx)
        stages.assembles.add(self, self._segment_config.segment_idx, block_pairs)
        stages.energies.add(self)

    def iter_fixed_data(self) -> Iterator[DataItem | ConfigItem]:
        """Yield fixed-size Data structs owned by the term (freed by Simulator.destroy)."""
        yield from iter_data(self, "hinges_info")

    @qd.func
    def func_count_positions(self) -> int:
        """Return the number of static positions of the hinges per environment (10 per hinge)."""
        HINGE_PAIRS = qd.static(10)
        return HINGE_PAIRS * self.hinges_info.verts_idx.shape[0]

    @qd.func(requires_top_level=True)
    def func_assemble(
        self,
        position_start: int,
        newton_rows: NewtonRowsState,
        static_bin: NewtonStaticBin,
        envs: NewtonEnvsState,
        dynamic: qd.RuntimeTyped,
    ):
        """Assemble dihedral hinge bending gradients and PSD Hessians."""
        HINGE_PAIRS = qd.static(10)
        n_vertices = self._fem_state.vertices.pos.shape[0]
        n_envs = self._fem_state.vertices.pos.shape[1]
        n_hinges = self.hinges_info.verts_idx.shape[0]
        for i_h, i_b in qd.ndrange(n_hinges, n_envs):
            if func_is_clean_fem_env(i_b, dynamic, self.fem_dynamic_mode):
                env_dof_start = func_clean_fem_env_dof_start(i_b, n_vertices, dynamic, self.fem_dynamic_mode)
                dt = self._nodes_info.substep_dt[None]
                dof_start = newton_rows.segments_start[qd.static(self._segment_config.segment_idx)]
                verts_idx = self.hinges_info.verts_idx[i_h]
                positions = qd.Matrix.zero(gs.qd_float, 4, 3)
                for k in qd.static(range(4)):
                    i_v = verts_idx[k]
                    positions[k, :] = self._fem_state.vertices.pos_next[i_v, i_b]
                gradient, hessian = func_fem_dihedral_grad_hess(
                    positions,
                    self.hinges_info.rest_angle[i_h],
                    self.hinges_info.weight[i_h],
                    self.hinges_info.stiffness[i_h],
                    dt,
                )
                func_add_fem_stencil_terms(
                    i_b,
                    position_start + HINGE_PAIRS * i_h,
                    dof_start,
                    env_dof_start,
                    verts_idx,
                    gradient,
                    hessian,
                    newton_rows,
                    static_bin,
                    self._nodes_state,
                )

    @qd.func(requires_top_level=True)
    def func_eval_energy(self, energies: qd.Tensor, envs_mask: qd.Tensor, dynamic: qd.RuntimeTyped):
        """Accumulate per-environment dihedral hinge bending energies into `energies`."""
        BLOCK_DIM = qd.static(256)
        n_envs = self._fem_state.vertices.pos.shape[1]
        n_hinges = self.hinges_info.verts_idx.shape[0]
        n_total = n_envs * n_hinges
        qd.loop_config(block_dim=BLOCK_DIM)
        for i_blk, tid in qd.ndrange((n_total + BLOCK_DIM - 1) // BLOCK_DIM, BLOCK_DIM):
            i_th = i_blk * BLOCK_DIM + tid
            i_b_key = gs.qd_int(-1)
            energy = gs.qd_float(0.0)
            if i_th < n_total:
                i_b = i_th // n_hinges
                i_h = i_th % n_hinges
                if func_is_clean_fem_env(i_b, dynamic, self.fem_dynamic_mode) and envs_mask[i_b]:
                    i_b_key = i_b
                    verts_idx = self.hinges_info.verts_idx[i_h]
                    positions = qd.Matrix.zero(gs.qd_float, 4, 3)
                    for k in qd.static(range(4)):
                        i_v = verts_idx[k]
                        positions[k, :] = self._fem_state.vertices.pos_next[i_v, i_b]
                    energy = func_fem_dihedral_energy(
                        positions,
                        self.hinges_info.rest_angle[i_h],
                        self.hinges_info.weight[i_h],
                        self.hinges_info.stiffness[i_h],
                        self._nodes_info.substep_dt[None],
                    )
            func_add_by_key(i_b_key, energy, energies)


@qd.data_oriented
class StableNeoHookean3D:
    """Stable Neo-Hookean volumetric elastic energy of tetrahedral elements."""

    def __init__(
        self,
        segment_config: DofSegmentConfig,
        rest: FEMTetRest,
        fem_state: FEMState,
        nodes_state: FEMNodesState,
        nodes_info: FEMNodesInfo,
    ) -> None:
        self._segment_config = segment_config
        self._fem_state = fem_state
        self._nodes_state = nodes_state
        self._nodes_info = nodes_info
        self.fem_dynamic_mode: int = FEM_DYNAMIC_MODE.STATIC
        self.tets_info = TetrahedraInfo(
            sizes={TETRAHEDRA: len(rest.tets_verts_idx)},
            values={
                "projection_eigen_tolerance": 1e-15,
                "projection_max_sweeps": 12,
            },
        )
        _upload(
            [
                (self.tets_info.verts_idx, rest.tets_verts_idx),
                (self.tets_info.rest_inv, rest.tets_rest_inv),
                (self.tets_info.volume, rest.tets_volume),
                (self.tets_info.mu, rest.tets_mu),
                (self.tets_info.lam, rest.tets_lam),
            ]
        )

    def build(self, stages: NewtonStages, rest: FEMTetRest) -> None:
        """Register the volumetric elasticity assembly and energy into the Newton stages."""
        block_pairs = _stencil_static_blocks(rest.tets_verts_idx)
        stages.assembles.add(self, self._segment_config.segment_idx, block_pairs)
        stages.energies.add(self)

    def iter_fixed_data(self) -> Iterator[DataItem | ConfigItem]:
        """Yield fixed-size Data structs owned by the term (freed by Simulator.destroy)."""
        yield from iter_data(self, "tets_info")

    @qd.func
    def func_count_positions(self) -> int:
        """Return the number of static positions of the tetrahedra per environment (10 per tetrahedron)."""
        TET_PAIRS = qd.static(10)
        return TET_PAIRS * self.tets_info.verts_idx.shape[0]

    @qd.func(requires_top_level=True)
    def func_assemble(
        self,
        position_start: int,
        newton_rows: NewtonRowsState,
        static_bin: NewtonStaticBin,
        envs: NewtonEnvsState,
        dynamic: qd.RuntimeTyped,
    ):
        """Assemble Stable Neo-Hookean tetrahedral gradients and factored PSD Hessian blocks."""
        TET_PAIRS = qd.static(10)
        n_tets = self.tets_info.verts_idx.shape[0]
        n_envs = self._fem_state.vertices.pos.shape[1]
        n_vertices = self._nodes_state.is_fixed.shape[0]
        for i_t, i_b in qd.ndrange(n_tets, n_envs):
            if func_is_clean_fem_env(i_b, dynamic, self.fem_dynamic_mode):
                env_dof_start = func_clean_fem_env_dof_start(i_b, n_vertices, dynamic, self.fem_dynamic_mode)
                dt = self._nodes_info.substep_dt[None]
                dof_start = newton_rows.segments_start[qd.static(self._segment_config.segment_idx)]
                verts_idx = self.tets_info.verts_idx[i_t]
                i_v0, i_v1, i_v2, i_v3 = verts_idx[0], verts_idx[1], verts_idx[2], verts_idx[3]
                rest_inv = self.tets_info.rest_inv[i_t]
                F = func_tet_deformation_gradient(
                    self._fem_state.vertices.pos_next[i_v0, i_b],
                    self._fem_state.vertices.pos_next[i_v1, i_b],
                    self._fem_state.vertices.pos_next[i_v2, i_b],
                    self._fem_state.vertices.pos_next[i_v3, i_b],
                    rest_inv,
                )
                mu = self.tets_info.mu[i_t]
                lam = self.tets_info.lam[i_t]
                P = func_stable_neohookean_pk1(F, mu, lam)
                U, V, Sp, cs, cd = func_stable_neohookean_hessian_frame(
                    F,
                    mu,
                    lam,
                    self.tets_info.projection_eigen_tolerance[None],
                    self.tets_info.projection_max_sweeps[None],
                )
                scale = dt * dt * self.tets_info.volume[i_t]
                D1, D2, D3 = rest_inv[0, :], rest_inv[1, :], rest_inv[2, :]
                D0 = -(D1 + D2 + D3)
                D_mat = qd.Matrix.cols([D0, D1, D2, D3])
                Y_mat = V.transpose() @ D_mat
                is_fixed = qd.Vector.zero(gs.qd_int, 4)
                for k in qd.static(range(4)):
                    i_v = verts_idx[k]
                    is_fixed[k] = gs.qd_int(self._nodes_state.is_fixed[i_v, i_b])
                    if is_fixed[k] == 0:
                        i_dof = dof_start + env_dof_start + 3 * i_v
                        func_add_vec3(newton_rows.gradient, i_dof, scale * (P @ D_mat[:, k]))
                i_pair = 0
                for i in qd.static(range(4)):
                    for j in qd.static(range(i, 4)):
                        block = qd.Matrix.zero(gs.qd_float, 3, 3)
                        if is_fixed[i] == 0 and is_fixed[j] == 0:
                            K_hat = func_isotropic_frame_block(Sp, cs, cd, Y_mat[:, i], Y_mat[:, j])
                            block = scale * (U @ K_hat @ U.transpose())
                        i_v = verts_idx[i]
                        j_v = verts_idx[j]
                        func_write_static_block(
                            position_start + TET_PAIRS * i_t + i_pair, i_b, i_v, j_v, block, static_bin
                        )
                        i_pair += 1

    @qd.func(requires_top_level=True)
    def func_eval_energy(self, energies: qd.Tensor, envs_mask: qd.Tensor, dynamic: qd.RuntimeTyped):
        """Accumulate per-environment Stable Neo-Hookean tetrahedral energies into `energies`."""
        BLOCK_DIM = qd.static(256)
        n_tets = self.tets_info.verts_idx.shape[0]
        n_envs = self._fem_state.vertices.pos.shape[1]
        n_total = n_envs * n_tets
        qd.loop_config(block_dim=BLOCK_DIM)
        for i_blk, tid in qd.ndrange((n_total + BLOCK_DIM - 1) // BLOCK_DIM, BLOCK_DIM):
            i_th = i_blk * BLOCK_DIM + tid
            i_b_key = gs.qd_int(-1)
            energy = gs.qd_float(0.0)
            if i_th < n_total:
                i_b = i_th // n_tets
                i_t = i_th % n_tets
                if func_is_clean_fem_env(i_b, dynamic, self.fem_dynamic_mode) and envs_mask[i_b]:
                    dt = self._nodes_info.substep_dt[None]
                    i_b_key = i_b
                    verts_idx = self.tets_info.verts_idx[i_t]
                    i_v0, i_v1, i_v2, i_v3 = verts_idx[0], verts_idx[1], verts_idx[2], verts_idx[3]
                    F = func_tet_deformation_gradient(
                        self._fem_state.vertices.pos_next[i_v0, i_b],
                        self._fem_state.vertices.pos_next[i_v1, i_b],
                        self._fem_state.vertices.pos_next[i_v2, i_b],
                        self._fem_state.vertices.pos_next[i_v3, i_b],
                        self.tets_info.rest_inv[i_t],
                    )
                    energy = (dt * dt * self.tets_info.volume[i_t]) * func_stable_neohookean_energy(
                        F,
                        self.tets_info.mu[i_t],
                        self.tets_info.lam[i_t],
                    )
            func_add_by_key(i_b_key, energy, energies)
