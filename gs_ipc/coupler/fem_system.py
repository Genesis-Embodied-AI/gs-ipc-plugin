"""Finite element method (FEM) node system owning the shell and volumetric node DOFs of the IPC coupler."""

from collections.abc import Iterator
from typing import NamedTuple

import numpy as np

import quadrants as qd

import genesis as gs
import genesis.utils.geom as gu
from gs_ipc.numerics.newton import FEM_DYNAMIC_MODE, NEWTON_ERROR_CODE, DofSegmentConfig, NewtonEnvsState, NewtonStages
from gs_ipc.numerics.bcoo import func_write_triplet
from gs_ipc.numerics.newton_rows import NewtonRowsState, func_add_vec3, func_read_vec3
from genesis.engine.solvers.fem_solver import FEM_ERROR_CODE, FEMSolver, FEMState, func_constraint_target
from genesis.engine.solvers.rigid.data import LinksState
from gs_ipc.options import IPCCouplerOptions
from genesis.utils.data import ENVS, ConfigItem, Data, DataItem, DataKind, Size, field, iter_data
from gs_ipc.utils import HandlerGroup
from genesis.utils.misc import qd_isfinite

from .contact_system import (
    BlockRouteConfig,
    ContactBlocks,
    ContactInfo,
    ContactState,
    ContactSystem,
    GradientRouteConfig,
    SurfacePrimitives,
    func_read_block,
    surface_area_weights,
)

FEM_NODES = Size("fem_nodes")
FEM_SURFACE_VERTICES = Size("fem_surface_vertices")

# Internal hard-constraint pull ratio and pin tolerance fraction
VERTEX_CONSTRAINT_STRENGTH_RATIO = 1e4
VERTEX_CONSTRAINT_FIX_TOL = 0.2


class FEMShell(NamedTuple):
    """Rest geometry and resolved material parameters of one FEM shell entity."""

    pos: np.ndarray
    tris: np.ndarray
    v_start: int
    thickness: float
    rho: float
    E: float
    shear_modulus: float
    bending: str
    bending_E: float
    strain_limit_multiplier: float
    contact_thickness: float
    element_idx: int


class FEMTet(NamedTuple):
    """Rest geometry and resolved material parameters of one volumetric tetrahedral FEM entity."""

    pos: np.ndarray
    tets: np.ndarray
    surface_tris: np.ndarray
    v_start: int
    rho: float
    E: float
    nu: float
    contact_thickness: float
    element_idx: int


class FEMTetRest(NamedTuple):
    """Host-built volumetric tetrahedral rest arrays and lumped node masses."""

    tets_verts_idx: np.ndarray
    tets_rest_inv: np.ndarray
    tets_volume: np.ndarray
    tets_mu: np.ndarray
    tets_lam: np.ndarray
    vertices_mass: np.ndarray


class FEMShellRest(NamedTuple):
    """Host-built shell rest arrays of the FEM nodes and of the elements of every FEM energy term."""

    triangles_verts_idx: np.ndarray
    triangles_rest_inv: np.ndarray
    triangles_volume: np.ndarray
    triangles_stretch_stiffness: np.ndarray
    triangles_shear_stiffness: np.ndarray
    triangles_strain_limit_multiplier: np.ndarray
    quadratic_hinges_verts_idx: np.ndarray
    quadratic_hinges_bending_form: np.ndarray
    quadratic_hinges_stiffness: np.ndarray
    dihedral_hinges_verts_idx: np.ndarray
    dihedral_hinges_rest_angle: np.ndarray
    dihedral_hinges_weight: np.ndarray
    dihedral_hinges_stiffness: np.ndarray
    vertices_mass: np.ndarray


def build_fem_shell_rest(shells: list[FEMShell]) -> FEMShellRest:
    """Compute shell triangle rest inverses, lumped node masses, and bending hinges of the FEM shells."""
    shells_rest = []
    for shell in shells:
        pos = shell.pos
        tris = shell.tris
        n_tris = len(tris)
        edge_a, edge_b = pos[tris[:, 1]] - pos[tris[:, 0]], pos[tris[:, 2]] - pos[tris[:, 0]]
        normals = np.cross(edge_a, edge_b)
        areas = 0.5 * np.linalg.norm(normals, axis=-1)
        if not (areas > 0.0).all():
            gs.raise_exception("FEM shell triangles must have a positive area. Check the input mesh.")
        unit_normals = normals / (2.0 * areas[:, None])
        rotations = gu.z_to_R(unit_normals).swapaxes(-1, -2)
        rotations[unit_normals[:, 2] + 1.0 < 1e-12] = np.diag([-1.0, -1.0, 1.0])
        rest_edges = np.stack((rotations @ edge_a[..., None], rotations @ edge_b[..., None]), axis=-1)[:, :2, 0]
        thickness = shell.thickness
        vertices_mass = np.zeros(len(pos), dtype=gs.np_float)
        np.add.at(vertices_mass, tris, (2.0 * thickness * shell.rho / 3.0 * areas)[:, None])

        corners = tris[:, ((0, 1, 2), (1, 2, 0), (2, 0, 1))].reshape((-1, 3))
        edges = np.sort(corners[:, :2], axis=-1)
        order = np.lexsort((edges[:, 1], edges[:, 0]))
        _, edges_start, edges_count = np.unique(edges[order], axis=0, return_index=True, return_counts=True)
        first, second = order[edges_start[edges_count == 2]], order[edges_start[edges_count == 2] + 1]
        edge0, edge1, wing0, wing1 = edges[first, 0], edges[first, 1], corners[first, 2], corners[second, 2]

        rigidity = shell.bending_E * (2.0 * thickness) ** 3 / 12.0
        is_bending = shell.bending_E > 0.0
        x_i, x_j, x_k, x_l = pos[edge0], pos[edge1], pos[wing0], pos[wing1]
        cotangents = []
        for u, v in (
            (x_j - x_i, x_k - x_i),
            (x_j - x_i, x_l - x_i),
            (x_i - x_j, x_k - x_j),
            (x_i - x_j, x_l - x_j),
        ):
            cross_norm = np.linalg.norm(np.cross(u, v), axis=-1)
            cotangents.append(np.where(cross_norm > 1e-30, (u * v).sum(axis=-1) / np.maximum(cross_norm, 1e-30), 0.0))
        c01, c02, c03, c04 = cotangents
        K0 = np.stack((c03 + c04, c01 + c02, -c01 - c03, -c02 - c04), axis=-1)
        area_sum_q = 0.5 * (
            np.linalg.norm(np.cross(x_j - x_i, x_k - x_i), axis=-1)
            + np.linalg.norm(np.cross(x_j - x_i, x_l - x_i), axis=-1)
        )
        bending_form = np.where(
            (area_sum_q > 1e-30)[:, None, None],
            K0[:, :, None] * K0[:, None, :] / np.maximum(area_sum_q, 1e-30)[:, None, None],
            0.0,
        )
        is_quadratic = (shell.bending == "quadratic" and is_bending) & bending_form.any(axis=(-1, -2))

        normal0, normal1 = np.cross(x_i - x_k, x_j - x_k), np.cross(x_j - x_l, x_i - x_l)
        edge = x_j - x_i
        area_sum_d = 0.5 * (np.linalg.norm(normal0, axis=-1) + np.linalg.norm(normal1, axis=-1))
        weight = np.where(area_sum_d > 1e-30, (edge * edge).sum(axis=-1) / np.maximum(area_sum_d, 1e-30), 0.0)
        rest_angle = np.arctan2(
            (np.cross(normal0, normal1) * edge).sum(axis=-1) / np.linalg.norm(edge, axis=-1),
            (normal0 * normal1).sum(axis=-1),
        )
        is_dihedral = (shell.bending == "hinge" and is_bending) & (weight > 0.0)

        shells_rest.append(
            FEMShellRest(
                triangles_verts_idx=tris + shell.v_start,
                triangles_rest_inv=np.linalg.inv(rest_edges),
                triangles_volume=2.0 * areas * thickness,
                triangles_stretch_stiffness=np.full(n_tris, shell.E / 2.0, dtype=gs.np_float),
                triangles_shear_stiffness=np.full(n_tris, shell.shear_modulus / 2.0, dtype=gs.np_float),
                triangles_strain_limit_multiplier=np.full(n_tris, shell.strain_limit_multiplier, dtype=gs.np_float),
                quadratic_hinges_verts_idx=np.stack((edge0, edge1, wing0, wing1), axis=-1)[is_quadratic]
                + shell.v_start,
                quadratic_hinges_bending_form=bending_form[is_quadratic],
                quadratic_hinges_stiffness=np.full(int(is_quadratic.sum()), rigidity, dtype=gs.np_float),
                dihedral_hinges_verts_idx=np.stack((wing0, edge0, edge1, wing1), axis=-1)[is_dihedral] + shell.v_start,
                dihedral_hinges_rest_angle=rest_angle[is_dihedral],
                dihedral_hinges_weight=weight[is_dihedral],
                dihedral_hinges_stiffness=np.full(int(is_dihedral.sum()), 0.5 * rigidity, dtype=gs.np_float),
                vertices_mass=vertices_mass,
            )
        )
    return FEMShellRest(*[np.concatenate(arrays) for arrays in zip(*shells_rest)])


def build_fem_tet_rest(tets_entities: list[FEMTet]) -> FEMTetRest:
    """Compute positively oriented tetrahedron rest inverses, SNH Lame parameters, and lumped node masses."""
    entities_rest = []
    for entity in tets_entities:
        pos = entity.pos
        tets = entity.tets
        n_tets = len(tets)
        Dm = np.stack(
            (pos[tets[:, 1]] - pos[tets[:, 0]], pos[tets[:, 2]] - pos[tets[:, 0]], pos[tets[:, 3]] - pos[tets[:, 0]]),
            axis=-1,
        )
        dets = np.linalg.det(Dm)
        if not (np.abs(dets) > 0.0).all():
            gs.raise_exception("FEM tetrahedra must have a positive volume. Check the input mesh.")
        flipped = dets < 0.0
        if flipped.any():
            tets = tets.copy()
            tets[flipped] = tets[flipped][:, (0, 2, 1, 3)]
            Dm[flipped] = Dm[flipped][:, :, (0, 2, 1)]
            dets = np.abs(dets)
        volumes = dets / 6.0
        rest_inv = np.linalg.inv(Dm)

        # Smith et al. (2018) Lame parameter adjustment for exact small-strain linear elasticity
        mu0 = entity.E / (2.0 * (1.0 + entity.nu))
        lam0 = entity.E * entity.nu / ((1.0 + entity.nu) * (1.0 - 2.0 * entity.nu))
        mu = (4.0 / 3.0) * mu0
        lam = lam0 + (5.0 / 6.0) * mu0

        vertices_mass = np.zeros(len(pos), dtype=gs.np_float)
        np.add.at(vertices_mass, tets, (entity.rho * volumes / 4.0)[:, None])
        entities_rest.append(
            FEMTetRest(
                tets_verts_idx=tets + entity.v_start,
                tets_rest_inv=rest_inv,
                tets_volume=volumes,
                tets_mu=np.full(n_tets, mu, dtype=gs.np_float),
                tets_lam=np.full(n_tets, lam, dtype=gs.np_float),
                vertices_mass=vertices_mass,
            )
        )
    return FEMTetRest(*[np.concatenate(arrays) for arrays in zip(*entities_rest)])


def build_fem_contact_surface(
    shells: list[FEMShell], tets: list[FEMTet], options: IPCCouplerOptions
) -> tuple[SurfacePrimitives, np.ndarray]:
    """Build compact contact surface primitives and surface-to-node index map for FEM shells and solids."""
    d_hat = options.d_hat
    primitives = []
    node_indices = []
    contact_v_offset = 0
    body_idx = 0
    for shell in shells:
        n_vertices = len(shell.pos)
        areas, edges_verts_idx, edges_area_weight, edges_rest_length_sq, vertices_area_weight = surface_area_weights(
            shell.pos, shell.tris
        )
        tag = 0 if options.enable_self_collision else (2 + body_idx)
        primitives.append(
            SurfacePrimitives(
                vertices_thickness=np.full(n_vertices, shell.contact_thickness, dtype=gs.np_float),
                vertices_d_hat=np.full(n_vertices, d_hat, dtype=gs.np_float),
                vertices_area_weight=vertices_area_weight,
                vertices_element_idx=np.full(n_vertices, shell.element_idx, dtype=gs.np_int),
                vertices_body_idx=np.full(n_vertices, body_idx, dtype=gs.np_int),
                vertices_tag=np.full(n_vertices, tag, dtype=gs.np_int),
                edges_verts_idx=edges_verts_idx + contact_v_offset,
                edges_area_weight=edges_area_weight,
                edges_rest_length_sq=edges_rest_length_sq,
                triangles_verts_idx=shell.tris + contact_v_offset,
                triangles_area_weight=areas,
                triangles_is_shell=np.ones(len(shell.tris), dtype=bool),
            )
        )
        node_indices.append(shell.v_start + np.arange(n_vertices, dtype=gs.np_int))
        contact_v_offset += n_vertices
        body_idx += 1

    for tet in tets:
        surf_tris = tet.surface_tris
        unique_verts, inv = np.unique(surf_tris, return_inverse=True)
        local_tris = inv.reshape((-1, 3))
        surf_pos = tet.pos[unique_verts]
        areas, edges_verts_idx, edges_area_weight, edges_rest_length_sq, vertices_area_weight = surface_area_weights(
            surf_pos, local_tris
        )
        if not (areas > 0.0).all():
            gs.raise_exception("FEM surface triangles must have a positive area. Check the input mesh.")
        n_surf_verts = len(unique_verts)
        tag = 0 if options.enable_self_collision else (2 + body_idx)
        primitives.append(
            SurfacePrimitives(
                vertices_thickness=np.full(n_surf_verts, tet.contact_thickness, dtype=gs.np_float),
                vertices_d_hat=np.full(n_surf_verts, d_hat, dtype=gs.np_float),
                vertices_area_weight=vertices_area_weight,
                vertices_element_idx=np.full(n_surf_verts, tet.element_idx, dtype=gs.np_int),
                vertices_body_idx=np.full(n_surf_verts, body_idx, dtype=gs.np_int),
                vertices_tag=np.full(n_surf_verts, tag, dtype=gs.np_int),
                edges_verts_idx=edges_verts_idx + contact_v_offset,
                edges_area_weight=edges_area_weight,
                edges_rest_length_sq=edges_rest_length_sq,
                triangles_verts_idx=local_tris + contact_v_offset,
                triangles_area_weight=areas,
                triangles_is_shell=np.zeros(len(local_tris), dtype=bool),
            )
        )
        node_indices.append(tet.v_start + unique_verts.astype(gs.np_int))
        contact_v_offset += n_surf_verts
        body_idx += 1

    return (
        SurfacePrimitives(*[np.concatenate(arrays) for arrays in zip(*primitives)]),
        np.concatenate(node_indices),
    )


class FEMNodesInfo(Data, kind=DataKind.CONSTANT):
    """Lumped node masses, contact surface node map, and scalar constants of the FEM nodes."""

    mass: qd.Tensor = field(float, shape=(FEM_NODES,))
    surface_node_idx: qd.Tensor = field(int, shape=(FEM_SURFACE_VERTICES,))
    substep_dt: qd.Tensor = field(float, shape=())
    constraint_strength_ratio: qd.Tensor = field(float, shape=())
    constraint_pin_dist: qd.Tensor = field(float, shape=())


class FEMNodesState(Data, kind=DataKind.SCRATCH, shape=(FEM_NODES, ENVS)):
    """Per-environment FEM node prediction, vertex-constraint snapshot, and line-search scratch."""

    pos_tilde: qd.Tensor = field((float, 3))
    is_fixed: qd.Tensor = field(bool)
    pos_start: qd.Tensor = field((float, 3))
    displacement: qd.Tensor = field((float, 3))
    is_kinematic: qd.Tensor = field(bool)
    target_pos: qd.Tensor = field((float, 3))
    constraint_mass: qd.Tensor = field(float)


@qd.func
def func_predict_fem_vertex_constraint(
    dt: float,
    mass: float,
    x_cur: qd.types.vector(3),
    is_con: bool,
    is_soft: bool,
    stiff: float,
    tgt_in: qd.types.vector(3),
    link_idx: int,
    link_lpos: qd.types.vector(3),
    i_b: int,
    links_state: qd.template(),
    has_links: qd.template(),
    strength_ratio: float,
    pin_dist_tol: float,
):
    """Evaluate per-vertex constraint target, pin state, and effective constraint mass for one FEM node."""
    is_kinematic = False
    is_fixed = False
    target_pos = x_cur
    constraint_mass = gs.qd_float(0.0)
    if is_con:
        target_pos = tgt_in
        if qd.static(has_links):
            if link_idx >= 0:
                target_pos = links_state.pos[link_idx, i_b] + gu.qd_transform_by_quat(
                    link_lpos, links_state.quat[link_idx, i_b]
                )
        if is_soft:
            constraint_mass = dt * dt * stiff
        else:
            is_kinematic = True
            constraint_mass = strength_ratio * mass
            is_fixed = (x_cur - target_pos).norm_sqr() < pin_dist_tol * pin_dist_tol
    return target_pos, is_fixed, is_kinematic, constraint_mass, x_cur


@qd.func
def func_is_clean_fem_env(
    i_b: int, dynamic: qd.RuntimeTyped, fem_dynamic_mode: qd.template() = FEM_DYNAMIC_MODE.STATIC
) -> bool:
    """Return whether environment `i_b` executes the static clean FEM path."""
    is_clean = True
    if qd.static(fem_dynamic_mode == FEM_DYNAMIC_MODE.COMBINED_COW):
        is_clean = not dynamic.fem.env_is_mutated[i_b]
    elif qd.static(fem_dynamic_mode == FEM_DYNAMIC_MODE.STANDALONE_COW):
        is_clean = not dynamic.env_is_mutated[i_b]
    return is_clean


@qd.func
def func_clean_fem_env_dof_start(
    i_b: int, n_vertices: int, dynamic: qd.RuntimeTyped, fem_dynamic_mode: qd.template() = FEM_DYNAMIC_MODE.STATIC
) -> int:
    """Return the scalar DOF offset within the FEM segment of clean environment `i_b`."""
    env_dof_start = 3 * i_b * n_vertices
    if qd.static(fem_dynamic_mode == FEM_DYNAMIC_MODE.COMBINED_COW):
        env_dof_start = dynamic.fem.env_fem_dof_start[i_b]
    elif qd.static(fem_dynamic_mode == FEM_DYNAMIC_MODE.STANDALONE_COW):
        env_dof_start = dynamic.env_fem_dof_start[i_b]
    return env_dof_start


@qd.func
def _func_fem_publish_vertex(
    i_sv: int,
    i_b: int,
    fem_state: FEMState,
    nodes_state: FEMNodesState,
    nodes_info: FEMNodesInfo,
    contact_state: ContactState,
):
    """Publish one FEM contact surface vertex position into the contact surface."""
    i_v = nodes_info.surface_node_idx[i_sv]
    x = fem_state.vertices.pos[i_v, i_b]
    contact_state.vertices.pos[i_sv, i_b] = x
    contact_state.vertices.pos_lagged[i_sv, i_b] = x
    contact_state.vertices.displacement[i_sv, i_b] = qd.Vector.zero(gs.qd_float, 3)
    contact_state.vertices.is_fixed[i_sv, i_b] = nodes_state.is_fixed[i_v, i_b]


@qd.data_oriented
class FEMGradientRoute:
    """Route adding the contact gradient of every FEM contact vertex to the rows of its node."""

    TRIPLETS_PER_VERTEX = 0

    def __init__(self, route_config: GradientRouteConfig) -> None:
        self.route_config = route_config

    @qd.func(requires_top_level=True)
    def func_distribute(
        self,
        vertex_start: int,
        vertex_end: int,
        triplet_start: int,
        newton_rows: NewtonRowsState,
        contact_state: ContactState,
        contact_info: ContactInfo,
    ):
        for i_v_, i_b in qd.ndrange(vertex_end - vertex_start, contact_state.vertices.pos.shape[1]):
            i_v = vertex_start + i_v_
            if not contact_state.vertices.is_fixed[i_v, i_b]:
                i_dof = contact_state.vertices.dof_idx[i_v, i_b]
                func_add_vec3(newton_rows.gradient, i_dof, contact_state.vertices.gradient[i_v, i_b])


@qd.data_oriented
class FEMBlockRoute:
    """Route writing every contact Hessian block between two FEM contact vertices on the rows of their nodes."""

    TRIPLETS_PER_BLOCK = 1

    def __init__(self, route_config: BlockRouteConfig) -> None:
        self.route_config = route_config

    @qd.func(requires_top_level=True)
    def func_distribute(
        self,
        entry_start: int,
        entry_end: int,
        triplet_start: int,
        newton_rows: NewtonRowsState,
        contact_blocks: ContactBlocks,
        contact_state: ContactState,
        contact_info: ContactInfo,
    ):
        for i_entry in range(entry_start, entry_end):
            i_b, i_v, j_v, block = func_read_block(i_entry, contact_blocks, contact_state)
            if contact_state.vertices.is_fixed[i_v, i_b] or contact_state.vertices.is_fixed[j_v, i_b]:
                block = qd.Matrix.zero(gs.qd_float, 3, 3)
            i_dof = contact_state.vertices.dof_idx[i_v, i_b]
            j_dof = contact_state.vertices.dof_idx[j_v, i_b]
            i_t = triplet_start + i_entry - entry_start
            func_write_triplet(i_t, i_dof, j_dof, block, newton_rows.matrix, is_symmetric=True)


@qd.data_oriented
class FEMSystem:
    """DOF owner of the FEM nodes (3 DOFs per node and environment) solved in the unified Newton loop."""

    def __init__(
        self,
        n_envs: int,
        substep_dt: float,
        fem_solver: FEMSolver,
        nodes_mass: np.ndarray,
        surface_node_idx: np.ndarray,
        links_state: LinksState,
        contact_state: ContactState | None,
        options: IPCCouplerOptions,
    ) -> None:
        self._fem_state = fem_solver.fem_state
        self._fem_gravity = fem_solver.fem_info.gravity
        self._vertex_constraints = fem_solver.vertex_constraints
        self._links_state = links_state
        self._contact_state = contact_state
        self._has_contact_state = contact_state is not None
        self._fem_errno = fem_solver._errno
        self.segment_config: DofSegmentConfig | None = None
        self.partition_idx = -1
        self.fem_dynamic_mode: int = FEM_DYNAMIC_MODE.STATIC

        self.nodes_info = FEMNodesInfo(
            sizes={FEM_NODES: fem_solver.n_vertices, FEM_SURFACE_VERTICES: len(surface_node_idx)},
            values={
                "substep_dt": substep_dt,
                "constraint_strength_ratio": VERTEX_CONSTRAINT_STRENGTH_RATIO,
                "constraint_pin_dist": VERTEX_CONSTRAINT_FIX_TOL * options.velocity_tol * substep_dt,
            },
        )
        self.nodes_state = FEMNodesState(sizes={FEM_NODES: fem_solver.n_vertices, ENVS: n_envs})
        self.nodes_info.mass.from_numpy(nodes_mass.astype(gs.np_float, copy=False))
        self.nodes_info.surface_node_idx.from_numpy(surface_node_idx.astype(gs.np_int, copy=False))

    def build(
        self,
        stages: NewtonStages,
        *,
        predict_handlers: HandlerGroup,
        kinematic_map_handlers: HandlerGroup,
        contact_system: ContactSystem,
    ) -> None:
        """Register node prediction, contact surface publishing, DOFs, and contact routes into the coupler stages."""
        predict_handlers.add(self)
        kinematic_map_handlers.add(self)
        self.segment_config = DofSegmentConfig(segment_idx=stages.dofs.add(self))
        n_surface_vertices = self.nodes_info.surface_node_idx.shape[0]
        self.partition_idx = contact_system.add_vertex_partition(n_surface_vertices, is_screw_path=False)
        contact_system.add_gradient_route(FEMGradientRoute(GradientRouteConfig(partition_idx=self.partition_idx)))
        block_route_config = BlockRouteConfig(partition_a_idx=self.partition_idx, partition_b_idx=self.partition_idx)
        contact_system.add_block_route(FEMBlockRoute(block_route_config))

    def iter_fixed_data(self) -> Iterator[DataItem | ConfigItem]:
        """Yield fixed-size Data structs owned by the FEM system (freed by Simulator.destroy)."""
        yield from iter_data(self, "nodes_info")
        yield from iter_data(self, "nodes_state")

    # ---------------------- Coupler stage handlers (@qd.func) ----------------------------

    @qd.func(requires_top_level=True)
    def func_predict(self):
        """Predict free node positions and snapshot vertex constraints for the substep."""
        for i_v, i_b in qd.ndrange(*self._fem_state.vertices.pos.shape):
            dt = self.nodes_info.substep_dt[None]
            pos = self._fem_state.vertices.pos[i_v, i_b]
            self.nodes_state.pos_tilde[i_v, i_b] = (
                pos + dt * self._fem_state.vertices.vel[i_v, i_b] + dt * dt * self._fem_gravity[i_b]
            )
            i_con = -1
            if self._vertex_constraints.n_constraints[i_b] > 0:
                i_con = self._vertex_constraints.vertices_constraint_idx[i_v, i_b]
            is_con = i_con >= 0
            is_soft = False
            stiff = gs.qd_float(0.0)
            tgt_in = pos
            if is_con:
                tgt_in = func_constraint_target(i_con, i_b, self._links_state, self._vertex_constraints)
                is_soft = self._vertex_constraints.is_soft_constraint[i_con, i_b] != 0
                stiff = self._vertex_constraints.stiffness[i_con, i_b]
            target_pos, is_fixed, is_kinematic, constraint_mass, pos_next = func_predict_fem_vertex_constraint(
                dt,
                self.nodes_info.mass[i_v],
                pos,
                is_con,
                is_soft,
                stiff,
                tgt_in,
                -1,
                qd.Vector.zero(gs.qd_float, 3),
                i_b,
                self._links_state,
                False,
                self.nodes_info.constraint_strength_ratio[None],
                self.nodes_info.constraint_pin_dist[None],
            )
            self.nodes_state.is_kinematic[i_v, i_b] = is_kinematic
            self.nodes_state.is_fixed[i_v, i_b] = is_fixed
            self.nodes_state.target_pos[i_v, i_b] = target_pos
            self.nodes_state.constraint_mass[i_v, i_b] = constraint_mass
            self._fem_state.vertices.pos_next[i_v, i_b] = pos_next

    @qd.func(requires_top_level=True)
    def func_forward_vertices(self):
        """Publish current surface node positions to `contact_state.vertices`."""
        n_surface_vertices = self.nodes_info.surface_node_idx.shape[0]
        n_envs = self._fem_state.vertices.pos.shape[1]
        for i_sv, i_b in qd.ndrange(n_surface_vertices, n_envs):
            _func_fem_publish_vertex(
                i_sv,
                i_b,
                self._fem_state,
                self.nodes_state,
                self.nodes_info,
                self._contact_state,
            )

    @qd.func(requires_top_level=True)
    def func_reset_and_forward_vertices(self, envs_mask: qd.Tensor):
        """Publish current surface node positions after an external geometry write or reset."""
        n_surface_vertices = self.nodes_info.surface_node_idx.shape[0]
        n_envs = self._fem_state.vertices.pos.shape[1]
        for i_sv, i_b in qd.ndrange(n_surface_vertices, n_envs):
            if envs_mask[i_b]:
                _func_fem_publish_vertex(
                    i_sv,
                    i_b,
                    self._fem_state,
                    self.nodes_state,
                    self.nodes_info,
                    self._contact_state,
                )

    # ---------------------- Newton DOF system protocol (@qd.func) ------------------------

    @qd.func
    def func_count_rows(self, dynamic: qd.RuntimeTyped) -> int:
        """Return the number of scalar DOFs owned by the FEM segment."""
        n_rows = 3 * self._fem_state.vertices.pos.shape[1] * self._fem_state.vertices.pos.shape[0]
        if qd.static(self.fem_dynamic_mode == FEM_DYNAMIC_MODE.COMBINED_COW):
            n_rows = dynamic.fem.total_fem_dofs[()]
        elif qd.static(self.fem_dynamic_mode == FEM_DYNAMIC_MODE.STANDALONE_COW):
            n_rows = dynamic.total_fem_dofs[()]
        return n_rows

    @qd.func(requires_top_level=True)
    def func_init_solve(self, envs: NewtonEnvsState, dynamic: qd.RuntimeTyped):
        """Publish start-of-solve surface node positions into the contact surface."""
        if qd.static(self._has_contact_state):
            n_surface_vertices = self.nodes_info.surface_node_idx.shape[0]
            n_envs = self._fem_state.vertices.pos.shape[1]
            for i_sv, i_b in qd.ndrange(n_surface_vertices, n_envs):
                if func_is_clean_fem_env(i_b, dynamic, self.fem_dynamic_mode):
                    i_v = self.nodes_info.surface_node_idx[i_sv]
                    self._contact_state.vertices.pos[i_sv, i_b] = self._fem_state.vertices.pos_next[i_v, i_b]
                    self._contact_state.vertices.pos_lagged[i_sv, i_b] = self._fem_state.vertices.pos[i_v, i_b]
                    self._contact_state.vertices.is_fixed[i_sv, i_b] = self.nodes_state.is_fixed[i_v, i_b]

    @qd.func(requires_top_level=True)
    def func_derive_solve_scope(self, newton_rows: NewtonRowsState, envs: NewtonEnvsState, dynamic: qd.RuntimeTyped):
        """Pin the kinematic nodes that reached their target and publish the rows of every clean node."""
        n_vertices = self._fem_state.vertices.pos.shape[0]
        n_surface_vertices = self.nodes_info.surface_node_idx.shape[0]
        n_envs = self._fem_state.vertices.pos.shape[1]
        for i_v, i_b in qd.ndrange(n_vertices, n_envs):
            if func_is_clean_fem_env(i_b, dynamic, self.fem_dynamic_mode):
                env_dof_start = func_clean_fem_env_dof_start(i_b, n_vertices, dynamic, self.fem_dynamic_mode)
                dof_start = newton_rows.segments_start[qd.static(self.segment_config.segment_idx)]
                pin_dist = self.nodes_info.constraint_pin_dist[None]
                if self.nodes_state.is_kinematic[i_v, i_b] and not self.nodes_state.is_fixed[i_v, i_b]:
                    pos_error = self._fem_state.vertices.pos_next[i_v, i_b] - self.nodes_state.target_pos[i_v, i_b]
                    if pos_error.norm_sqr() < pin_dist * pin_dist:
                        self.nodes_state.is_fixed[i_v, i_b] = True
                i_dof = dof_start + env_dof_start + 3 * i_v
                for k in qd.static(range(3)):
                    newton_rows.dofs_env_idx[i_dof + k] = i_b
        if qd.static(self._has_contact_state):
            for i_sv, i_b in qd.ndrange(n_surface_vertices, n_envs):
                if func_is_clean_fem_env(i_b, dynamic, self.fem_dynamic_mode):
                    env_dof_start = func_clean_fem_env_dof_start(i_b, n_vertices, dynamic, self.fem_dynamic_mode)
                    dof_start = newton_rows.segments_start[qd.static(self.segment_config.segment_idx)]
                    i_v = self.nodes_info.surface_node_idx[i_sv]
                    self._contact_state.vertices.is_fixed[i_sv, i_b] = self.nodes_state.is_fixed[i_v, i_b]
                    self._contact_state.vertices.dof_idx[i_sv, i_b] = dof_start + env_dof_start + 3 * i_v

    @qd.func(requires_top_level=True)
    def func_retrieve_solution(self, newton_rows: NewtonRowsState, envs: NewtonEnvsState, dynamic: qd.RuntimeTyped):
        """Record node Newton directions from `newton_rows.solution` and update `max_displacement`."""
        n_vertices = self._fem_state.vertices.pos.shape[0]
        n_surface_vertices = self.nodes_info.surface_node_idx.shape[0]
        n_envs = self._fem_state.vertices.pos.shape[1]
        for i_v, i_b in qd.ndrange(n_vertices, n_envs):
            if func_is_clean_fem_env(i_b, dynamic, self.fem_dynamic_mode) and envs.is_active[i_b]:
                env_dof_start = func_clean_fem_env_dof_start(i_b, n_vertices, dynamic, self.fem_dynamic_mode)
                dof_start = newton_rows.segments_start[qd.static(self.segment_config.segment_idx)]
                displacement = qd.Vector.zero(gs.qd_float, 3)
                if not self.nodes_state.is_fixed[i_v, i_b]:
                    i_dof = dof_start + env_dof_start + 3 * i_v
                    displacement = -func_read_vec3(newton_rows.solution, i_dof)
                x = self._fem_state.vertices.pos_next[i_v, i_b]
                self.nodes_state.pos_start[i_v, i_b] = x
                self.nodes_state.displacement[i_v, i_b] = displacement
                qd.atomic_max(envs.max_displacement[i_b], qd.max(qd.abs(displacement).max(), 0.0))
        if qd.static(self._has_contact_state):
            for i_sv, i_b in qd.ndrange(n_surface_vertices, n_envs):
                if func_is_clean_fem_env(i_b, dynamic, self.fem_dynamic_mode) and envs.is_active[i_b]:
                    i_v = self.nodes_info.surface_node_idx[i_sv]
                    self._contact_state.vertices.displacement[i_sv, i_b] = self.nodes_state.displacement[i_v, i_b]

    @qd.func(requires_top_level=True)
    def func_scale_direction(self, envs_mask: qd.Tensor, scale: qd.Tensor, dynamic: qd.RuntimeTyped):
        """Scale node Newton directions and contact sweeps by per-env `scale`."""
        n_surface_vertices = self.nodes_info.surface_node_idx.shape[0]
        n_envs = self._fem_state.vertices.pos.shape[1]
        for i_v, i_b in qd.ndrange(*self._fem_state.vertices.pos.shape):
            if func_is_clean_fem_env(i_b, dynamic, self.fem_dynamic_mode) and envs_mask[i_b]:
                self.nodes_state.displacement[i_v, i_b] = scale[i_b] * self.nodes_state.displacement[i_v, i_b]
        if qd.static(self._has_contact_state):
            for i_sv, i_b in qd.ndrange(n_surface_vertices, n_envs):
                if func_is_clean_fem_env(i_b, dynamic, self.fem_dynamic_mode) and envs_mask[i_b]:
                    i_v = self.nodes_info.surface_node_idx[i_sv]
                    self._contact_state.vertices.displacement[i_sv, i_b] = self.nodes_state.displacement[i_v, i_b]

    @qd.func(requires_top_level=True)
    def func_step_forward(self, envs_mask: qd.Tensor, alpha: qd.Tensor, errno: qd.Tensor, dynamic: qd.RuntimeTyped):
        """Advance node trial positions by `alpha[i_b]` along the Newton direction."""
        n_surface_vertices = self.nodes_info.surface_node_idx.shape[0]
        n_envs = self._fem_state.vertices.pos.shape[1]
        for i_v, i_b in qd.ndrange(*self._fem_state.vertices.pos.shape):
            if func_is_clean_fem_env(i_b, dynamic, self.fem_dynamic_mode) and envs_mask[i_b]:
                self._fem_state.vertices.pos_next[i_v, i_b] = (
                    self.nodes_state.pos_start[i_v, i_b] + alpha[i_b] * self.nodes_state.displacement[i_v, i_b]
                )
        if qd.static(self._has_contact_state):
            for i_sv, i_b in qd.ndrange(n_surface_vertices, n_envs):
                if func_is_clean_fem_env(i_b, dynamic, self.fem_dynamic_mode) and envs_mask[i_b]:
                    i_v = self.nodes_info.surface_node_idx[i_sv]
                    self._contact_state.vertices.pos[i_sv, i_b] = self._fem_state.vertices.pos_next[i_v, i_b]

    @qd.func(requires_top_level=True)
    def func_commit_solve(self, envs: NewtonEnvsState, errno: qd.Tensor, dynamic: qd.RuntimeTyped):
        """Write end-of-solve node velocities to `fem_state.vertices.vel_next`."""
        for i_v, i_b in qd.ndrange(*self._fem_state.vertices.pos.shape):
            if func_is_clean_fem_env(i_b, dynamic, self.fem_dynamic_mode):
                dt = self.nodes_info.substep_dt[None]
                pos = self._fem_state.vertices.pos[i_v, i_b]
                if errno[i_b] != 0:
                    self._fem_state.vertices.pos_next[i_v, i_b] = pos
                    self._fem_state.vertices.vel_next[i_v, i_b] = self._fem_state.vertices.vel[i_v, i_b]
                else:
                    pos_next = self._fem_state.vertices.pos_next[i_v, i_b]
                    self._fem_state.vertices.vel_next[i_v, i_b] = (pos_next - pos) / dt
                    if not qd_isfinite(pos_next):
                        qd.atomic_or(errno[i_b], int(NEWTON_ERROR_CODE.INVALID_SOLVE_NAN))
                        qd.atomic_or(self._fem_errno[i_b], int(FEM_ERROR_CODE.INVALID_VERTEX_NAN))
