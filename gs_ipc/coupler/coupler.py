"""Incremental Potential Contact (IPC) coupler between FEM shells/solids and rigid bodies."""

from collections.abc import Iterator
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import torch

import quadrants as qd

import genesis as gs
import genesis.utils.geom as gu
from genesis.engine.couplers import Coupler
from genesis.engine.solvers import FEM_STAGE, RIGID_STAGE, FEMSolver, RigidSolver
from genesis.engine.state_change import StateChange, Tracker
from genesis.utils.data import ENVS, ConfigItem, Data, DataItem, DataKind, field, iter_data
from genesis.utils.misc import (
    assign_indexed_tensor,
    indices_to_mask,
    qd_to_torch,
    tensor_to_array,
)
from gs_ipc.contact import ContactRow, ContactTabular
from gs_ipc.ipc.dop_bvh import DOP_HITS, DOPBVHHits
from gs_ipc.materials import IPCCloth, IPCElastic, IPCRigid
from gs_ipc.numerics.bcoo import func_write_triplet
from gs_ipc.numerics.newton import (
    NEWTON_ERROR_CODE,
    NEWTON_SEGMENTS,
    NEWTON_STATUS,
    NewtonEnvsState,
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
    func_add_vec3,
    grow_newton_rows,
)
from gs_ipc.options import IPCCouplerOptions
from gs_ipc.topo import (
    BatchTopoManager,
    EntityTopology,
    RegionRegistry,
    TopoManager,
    func_cow_slice,
    func_resolve_work_item,
)
from gs_ipc.utils import HandlerGroup

from .contact_cow import (
    FEM_PARTITION_IDX,
    PROXY_PARTITION_IDX,
    CowContactDynamic,
    CowContactSystem,
    RegionSurfaceTemplate,
    kernel_cow_contact_search,
    kernel_cow_evolve,
)
from .contact_model import IPCContactModel, RCCAdhesiveContactModel
from .contact_system import ContactDynamic, ContactState, ContactSystem, ScrewPaths, SurfacePrimitives
from .fem_cow import FEMCowDynamic, FEMCowHandlers, FEMCowState
from .fem_system import (
    FEMShell,
    FEMSystem,
    FEMTet,
    build_fem_contact_surface,
    build_fem_shell_rest,
    build_fem_tet_rest,
)
from .fem_terms import BaraffWitkinMembrane, DihedralBending, FEMInertia, QuadraticBending, StableNeoHookean3D
from .rigid_contact_proxy_system import RigidContactProxySystem, build_contact_proxies
from .rigid_solver_adapter import RigidSolverAdapter, validate_rigid_options

if TYPE_CHECKING:
    from genesis.engine.simulator import Simulator

# Internal line-search parameters hidden from IPCCouplerOptions
LINE_SEARCH_MAX_ITERATIONS = 12
LINE_SEARCH_SHRINK = 0.5


class CouplerErrno(Data, kind=DataKind.STATE, shape=(ENVS,)):
    """Sticky per-environment error flags of the IPC coupler."""

    errno: qd.Tensor = field(int)


def _empty_surface_primitives() -> SurfacePrimitives:
    """Return an empty `SurfacePrimitives` bundle with 0 vertices, 0 edges, and 0 triangles."""
    return SurfacePrimitives(
        vertices_thickness=np.zeros(0, dtype=gs.np_float),
        vertices_d_hat=np.zeros(0, dtype=gs.np_float),
        vertices_area_weight=np.zeros(0, dtype=gs.np_float),
        vertices_element_idx=np.zeros(0, dtype=gs.np_int),
        vertices_body_idx=np.zeros(0, dtype=gs.np_int),
        vertices_tag=np.zeros(0, dtype=gs.np_int),
        edges_verts_idx=np.zeros((0, 2), dtype=gs.np_int),
        edges_area_weight=np.zeros(0, dtype=gs.np_float),
        edges_rest_length_sq=np.zeros(0, dtype=gs.np_float),
        triangles_verts_idx=np.zeros((0, 3), dtype=gs.np_int),
        triangles_area_weight=np.zeros(0, dtype=gs.np_float),
        triangles_is_shell=np.zeros(0, dtype=bool),
    )


def _concat_surface_primitives(a: SurfacePrimitives, b: SurfacePrimitives) -> SurfacePrimitives:
    """Concatenate two contact surface primitive bundles, offsetting vertex indices of `b`."""
    n_verts_a = len(a.vertices_body_idx)
    index_fields = {"edges_verts_idx", "triangles_verts_idx"}
    return SurfacePrimitives(
        *(
            np.concatenate((vals_a, vals_b + n_verts_a if name in index_fields else vals_b))
            for name, vals_a, vals_b in zip(SurfacePrimitives._fields, a, b)
        )
    )


@dataclass(frozen=True)
class CouplerDynamic:
    """Combined dynamic buffers passed as a single `qd.RuntimeTyped` argument when mutable cloths exist."""

    contact: ContactDynamic
    fem: FEMCowDynamic
    contact_cow: CowContactDynamic


@qd.data_oriented
class CowContactBridge:
    """Bridges `FEMCowState`, `RigidContactProxySystem`, and `CowContactSystem` inside `NewtonStages`.

    Registered into `NewtonStages` only when the scene has at least one `IPCCloth(mutable_topology=True)`.
    Synchronizes mutated FEM node state and Region 0 rigid proxy poses/sweeps into `CowContactDynamic`, delegates
    mutated-env contact initialization/adaptation/energy/CCD/adhesion evolution to `CowContactSystem`, and projects
    Region 0 moving rigid proxy gradients and `proxy_blocks` through SE(3) Jacobians into `newton_rows`.
    """

    def __init__(
        self,
        cow_contact: CowContactSystem,
        contact_state: ContactState,
        screw_paths: ScrewPaths,
        *,
        n_envs: int,
        n_fem_verts_clean: int,
        r0_proxy_vert_start: int,
        n_proxy_verts: int,
        has_moving_proxies: bool,
        has_halfplanes: bool,
        has_adhesion: bool,
    ) -> None:
        self._cow_contact = cow_contact
        self._contact_state = contact_state
        self._screw_paths = screw_paths
        self._n_envs = n_envs
        self._n_fem_verts_clean = n_fem_verts_clean
        self._r0_proxy_vert_start = r0_proxy_vert_start
        self._n_proxy_verts = n_proxy_verts
        self._has_moving_proxies = has_moving_proxies
        self._has_halfplanes = has_halfplanes
        self._has_adhesion = has_adhesion
        self._halfplanes_pos = contact_state.halfplanes.pos if has_halfplanes else cow_contact.dummy_halfplanes_pos
        self._halfplanes_normal = (
            contact_state.halfplanes.normal if has_halfplanes else cow_contact.dummy_halfplanes_normal
        )

    def build(self, stages: NewtonStages) -> None:
        """Register bridge hooks into DOF, term, sorted-assembly, energy, step-filter, and evolution stages."""
        stages.dofs.add(self)
        stages.terms.add(_CowContactTermAdapter(self))
        stages.sorted_assembles.add(self)
        stages.energies.add(self)
        stages.step_filters.add(self)
        if self._has_adhesion:
            stages.state_evolutions.add(self)

    @qd.func(requires_top_level=True)
    def func_forward_vertices(self, dynamic: qd.RuntimeTyped):
        """Publish mutated FEM nodes and Region 0 rigid proxies into `dynamic.contact_cow`."""
        self._func_forward_vertices_impl(dynamic.fem, dynamic.contact_cow)

    @qd.func(requires_top_level=True)
    def _func_forward_vertices_impl(self, fem_dyn: qd.RuntimeTyped, cc: qd.RuntimeTyped):
        n_envs = qd.static(self._n_envs)
        for i_item in range(fem_dyn.nodes_sched.total_items[()]):
            i_r, i_b, i_v = func_resolve_work_item(i_item, fem_dyn.nodes_sched)
            if i_r >= 0:
                f_pos_b, _ = func_cow_slice(fem_dyn.pos, i_r, i_b, n_envs)
                f_fix_b, _ = func_cow_slice(fem_dyn.is_fixed, i_r, i_b, n_envs)
                f_dof_b, _ = func_cow_slice(fem_dyn.dof_idx, i_r, i_b, n_envs)
                c_pos_b, _ = func_cow_slice(cc.pos, i_r, i_b, n_envs)
                c_pl_b, _ = func_cow_slice(cc.pos_lagged, i_r, i_b, n_envs)
                c_disp_b, _ = func_cow_slice(cc.displacement, i_r, i_b, n_envs)
                c_fix_b, _ = func_cow_slice(cc.is_fixed, i_r, i_b, n_envs)
                c_dof_b, _ = func_cow_slice(cc.dof_idx, i_r, i_b, n_envs)
                x = fem_dyn.pos.pool.data[f_pos_b + i_v]
                cc.pos.pool.data[c_pos_b + i_v] = x
                cc.pos_lagged.pool.data[c_pl_b + i_v] = x
                cc.displacement.pool.data[c_disp_b + i_v] = qd.Vector.zero(gs.qd_float, 3)
                cc.is_fixed.pool.data[c_fix_b + i_v] = fem_dyn.is_fixed.pool.data[f_fix_b + i_v]
                cc.dof_idx.pool.data[c_dof_b + i_v] = fem_dyn.dof_idx.pool.data[f_dof_b + i_v]

        if qd.static(self._n_proxy_verts > 0):
            for i_pv, i_b in qd.ndrange(self._n_proxy_verts, n_envs):
                if fem_dyn.env_is_mutated[i_b]:
                    i_v_clean = self._n_fem_verts_clean + i_pv
                    i_v_cow = self._r0_proxy_vert_start + i_pv
                    c_pos_b, _ = func_cow_slice(cc.pos, 0, i_b, n_envs)
                    c_pl_b, _ = func_cow_slice(cc.pos_lagged, 0, i_b, n_envs)
                    c_disp_b, _ = func_cow_slice(cc.displacement, 0, i_b, n_envs)
                    c_fix_b, _ = func_cow_slice(cc.is_fixed, 0, i_b, n_envs)
                    c_dof_b, _ = func_cow_slice(cc.dof_idx, 0, i_b, n_envs)
                    cc.pos.pool.data[c_pos_b + i_v_cow] = self._contact_state.vertices.pos[i_v_clean, i_b]
                    cc.pos_lagged.pool.data[c_pl_b + i_v_cow] = self._contact_state.vertices.pos_lagged[i_v_clean, i_b]
                    cc.displacement.pool.data[c_disp_b + i_v_cow] = self._contact_state.vertices.displacement[
                        i_v_clean, i_b
                    ]
                    cc.is_fixed.pool.data[c_fix_b + i_v_cow] = self._contact_state.vertices.is_fixed[i_v_clean, i_b]
                    cc.dof_idx.pool.data[c_dof_b + i_v_cow] = self._contact_state.vertices.dof_idx[i_v_clean, i_b]
                    if qd.static(self._has_moving_proxies):
                        c_piv_b, _ = func_cow_slice(cc.screw_pivot, 0, i_b, n_envs)
                        c_pd_b, _ = func_cow_slice(cc.screw_pivot_disp, 0, i_b, n_envs)
                        c_rot_b, _ = func_cow_slice(cc.screw_rotation, 0, i_b, n_envs)
                        cc.screw_pivot.pool.data[c_piv_b + i_v_cow] = self._screw_paths.pivot[i_v_clean, i_b]
                        cc.screw_pivot_disp.pool.data[c_pd_b + i_v_cow] = self._screw_paths.pivot_displacement[
                            i_v_clean, i_b
                        ]
                        cc.screw_rotation.pool.data[c_rot_b + i_v_cow] = self._screw_paths.rotation[i_v_clean, i_b]

        # Keep clean FEM vertices fixed in mutated envs so FEMGradientRoute skips stale clean dof_idx
        for i_v, i_b in qd.ndrange(self._n_fem_verts_clean, n_envs):
            if fem_dyn.env_is_mutated[i_b]:
                self._contact_state.vertices.is_fixed[i_v, i_b] = True

    @qd.func(requires_top_level=True)
    def func_sync_proxy_sweeps(self, dynamic: qd.RuntimeTyped):
        """Copy proxy vertex sweeps and screw paths into `dynamic.contact_cow` before swept broad phase & CCD."""
        self._func_sync_proxy_sweeps_impl(dynamic.fem, dynamic.contact_cow)

    @qd.func(requires_top_level=True)
    def _func_sync_proxy_sweeps_impl(self, fem_dyn: qd.RuntimeTyped, cc: qd.RuntimeTyped):
        if qd.static(self._n_proxy_verts > 0):
            n_envs = qd.static(self._n_envs)
            for i_pv, i_b in qd.ndrange(self._n_proxy_verts, n_envs):
                if fem_dyn.env_is_mutated[i_b]:
                    i_v_clean = self._n_fem_verts_clean + i_pv
                    i_v_cow = self._r0_proxy_vert_start + i_pv
                    c_disp_b, _ = func_cow_slice(cc.displacement, 0, i_b, n_envs)
                    cc.displacement.pool.data[c_disp_b + i_v_cow] = self._contact_state.vertices.displacement[
                        i_v_clean, i_b
                    ]
                    if qd.static(self._has_moving_proxies):
                        c_piv_b, _ = func_cow_slice(cc.screw_pivot, 0, i_b, n_envs)
                        c_pd_b, _ = func_cow_slice(cc.screw_pivot_disp, 0, i_b, n_envs)
                        c_rot_b, _ = func_cow_slice(cc.screw_rotation, 0, i_b, n_envs)
                        cc.screw_pivot.pool.data[c_piv_b + i_v_cow] = self._screw_paths.pivot[i_v_clean, i_b]
                        cc.screw_pivot_disp.pool.data[c_pd_b + i_v_cow] = self._screw_paths.pivot_displacement[
                            i_v_clean, i_b
                        ]
                        cc.screw_rotation.pool.data[c_rot_b + i_v_cow] = self._screw_paths.rotation[i_v_clean, i_b]

    # ---------------------- DofHandlers protocol (@qd.func) ------------------------------

    @qd.func
    def func_count_rows(self, dynamic: qd.RuntimeTyped) -> int:
        return gs.qd_int(0)

    @qd.func(requires_top_level=True)
    def func_init_solve(self, envs: NewtonEnvsState, dynamic: qd.RuntimeTyped):
        pass

    @qd.func(requires_top_level=True)
    def func_derive_solve_scope(self, newton_rows: NewtonRowsState, envs: NewtonEnvsState, dynamic: qd.RuntimeTyped):
        """Mirror freshly derived FEM and Region 0 proxy `is_fixed` and `dof_idx` into `dynamic.contact_cow`."""
        self._func_derive_solve_scope_impl(dynamic.fem, dynamic.contact_cow)

    @qd.func(requires_top_level=True)
    def _func_derive_solve_scope_impl(self, fem_dyn: qd.RuntimeTyped, cc: qd.RuntimeTyped):
        n_envs = qd.static(self._n_envs)
        for i_item in range(fem_dyn.nodes_sched.total_items[()]):
            i_r, i_b, i_v = func_resolve_work_item(i_item, fem_dyn.nodes_sched)
            if i_r >= 0:
                f_fix_b, _ = func_cow_slice(fem_dyn.is_fixed, i_r, i_b, n_envs)
                f_dof_b, _ = func_cow_slice(fem_dyn.dof_idx, i_r, i_b, n_envs)
                c_fix_b, _ = func_cow_slice(cc.is_fixed, i_r, i_b, n_envs)
                c_dof_b, _ = func_cow_slice(cc.dof_idx, i_r, i_b, n_envs)
                cc.is_fixed.pool.data[c_fix_b + i_v] = fem_dyn.is_fixed.pool.data[f_fix_b + i_v]
                cc.dof_idx.pool.data[c_dof_b + i_v] = fem_dyn.dof_idx.pool.data[f_dof_b + i_v]

        if qd.static(self._n_proxy_verts > 0):
            for i_pv, i_b in qd.ndrange(self._n_proxy_verts, n_envs):
                if fem_dyn.env_is_mutated[i_b]:
                    i_v_clean = self._n_fem_verts_clean + i_pv
                    i_v_cow = self._r0_proxy_vert_start + i_pv
                    c_fix_b, _ = func_cow_slice(cc.is_fixed, 0, i_b, n_envs)
                    c_dof_b, _ = func_cow_slice(cc.dof_idx, 0, i_b, n_envs)
                    cc.is_fixed.pool.data[c_fix_b + i_v_cow] = self._contact_state.vertices.is_fixed[i_v_clean, i_b]
                    cc.dof_idx.pool.data[c_dof_b + i_v_cow] = self._contact_state.vertices.dof_idx[i_v_clean, i_b]

        for i_v, i_b in qd.ndrange(self._n_fem_verts_clean, n_envs):
            if fem_dyn.env_is_mutated[i_b]:
                self._contact_state.vertices.is_fixed[i_v, i_b] = True

    @qd.func(requires_top_level=True)
    def func_retrieve_solution(self, newton_rows: NewtonRowsState, envs: NewtonEnvsState, dynamic: qd.RuntimeTyped):
        """Copy mutated FEM search directions into `dynamic.contact_cow.displacement`."""
        self._func_retrieve_solution_impl(envs, dynamic.fem, dynamic.contact_cow)

    @qd.func(requires_top_level=True)
    def _func_retrieve_solution_impl(self, envs: NewtonEnvsState, fem_dyn: qd.RuntimeTyped, cc: qd.RuntimeTyped):
        n_envs = qd.static(self._n_envs)
        for i_item in range(fem_dyn.nodes_sched.total_items[()]):
            i_r, i_b, i_v = func_resolve_work_item(i_item, fem_dyn.nodes_sched)
            if i_r >= 0 and envs.is_active[i_b]:
                f_disp_b, _ = func_cow_slice(fem_dyn.displacement, i_r, i_b, n_envs)
                c_disp_b, _ = func_cow_slice(cc.displacement, i_r, i_b, n_envs)
                cc.displacement.pool.data[c_disp_b + i_v] = fem_dyn.displacement.pool.data[f_disp_b + i_v]

    @qd.func(requires_top_level=True)
    def func_scale_direction(self, envs_mask: qd.Tensor, scale: qd.Tensor, dynamic: qd.RuntimeTyped):
        """Mirror scaled mutated FEM search directions into `dynamic.contact_cow.displacement`."""
        self._func_scale_direction_impl(envs_mask, dynamic.fem, dynamic.contact_cow)

    @qd.func(requires_top_level=True)
    def _func_scale_direction_impl(self, envs_mask: qd.Tensor, fem_dyn: qd.RuntimeTyped, cc: qd.RuntimeTyped):
        n_envs = qd.static(self._n_envs)
        for i_item in range(fem_dyn.nodes_sched.total_items[()]):
            i_r, i_b, i_v = func_resolve_work_item(i_item, fem_dyn.nodes_sched)
            if i_r >= 0 and envs_mask[i_b]:
                f_disp_b, _ = func_cow_slice(fem_dyn.displacement, i_r, i_b, n_envs)
                c_disp_b, _ = func_cow_slice(cc.displacement, i_r, i_b, n_envs)
                cc.displacement.pool.data[c_disp_b + i_v] = fem_dyn.displacement.pool.data[f_disp_b + i_v]

    @qd.func(requires_top_level=True)
    def func_step_forward(self, envs_mask: qd.Tensor, alpha: qd.Tensor, errno: qd.Tensor, dynamic: qd.RuntimeTyped):
        """Sync mutated FEM `pos_next` and Region 0 moving proxy poses into `dynamic.contact_cow.pos`."""
        self._func_step_forward_impl(envs_mask, dynamic.fem, dynamic.contact_cow)

    @qd.func(requires_top_level=True)
    def _func_step_forward_impl(self, envs_mask: qd.Tensor, fem_dyn: qd.RuntimeTyped, cc: qd.RuntimeTyped):
        n_envs = qd.static(self._n_envs)
        for i_item in range(fem_dyn.nodes_sched.total_items[()]):
            i_r, i_b, i_v = func_resolve_work_item(i_item, fem_dyn.nodes_sched)
            if i_r >= 0 and envs_mask[i_b]:
                f_pn_b, _ = func_cow_slice(fem_dyn.pos_next, i_r, i_b, n_envs)
                c_pos_b, _ = func_cow_slice(cc.pos, i_r, i_b, n_envs)
                cc.pos.pool.data[c_pos_b + i_v] = fem_dyn.pos_next.pool.data[f_pn_b + i_v]

        if qd.static(self._has_moving_proxies):
            for i_pv, i_b in qd.ndrange(self._n_proxy_verts, n_envs):
                if fem_dyn.env_is_mutated[i_b] and envs_mask[i_b]:
                    i_v_clean = self._n_fem_verts_clean + i_pv
                    i_v_cow = self._r0_proxy_vert_start + i_pv
                    c_pos_b, _ = func_cow_slice(cc.pos, 0, i_b, n_envs)
                    c_piv_b, _ = func_cow_slice(cc.screw_pivot, 0, i_b, n_envs)
                    cc.pos.pool.data[c_pos_b + i_v_cow] = self._contact_state.vertices.pos[i_v_clean, i_b]
                    cc.screw_pivot.pool.data[c_piv_b + i_v_cow] = self._screw_paths.pivot[i_v_clean, i_b]

    @qd.func(requires_top_level=True)
    def func_commit_solve(self, envs: NewtonEnvsState, errno: qd.Tensor, dynamic: qd.RuntimeTyped):
        pass

    # ---------------------- TermHandlers helpers (@qd.func) ------------------------------

    @qd.func(requires_top_level=True)
    def func_term_init_solve(self, dynamic: qd.RuntimeTyped, errno: qd.Tensor):
        self._cow_contact.func_init_solve(dynamic.contact_cow, self._halfplanes_pos, self._halfplanes_normal, errno)

    @qd.func(requires_top_level=True)
    def func_adapt_parameters(self, envs: NewtonEnvsState, dynamic: qd.RuntimeTyped):
        self._cow_contact.func_adapt_parameters(dynamic.contact_cow, envs)

    # ---------------------- SortedAssembleHandlers protocol (@qd.func) -------------------

    @qd.func
    def func_is_staging_short(self, dynamic: qd.RuntimeTyped) -> bool:
        return self._func_is_staging_short_impl(dynamic.contact_cow)

    @qd.func
    def _func_is_staging_short_impl(self, cc: qd.RuntimeTyped) -> bool:
        is_short = False
        if qd.static(self._has_moving_proxies):
            if cc.mutated_verts_schedule.total_items[()] > 0:
                n_pt = qd.min(cc.pairs.n_pairs[0], cc.pairs.pt_idx.shape[0])
                n_ee = qd.min(cc.pairs.n_pairs[1], cc.pairs.ee_idx.shape[0])
                n_fpt = qd.min(cc.lagged_pairs.n_pairs[0], cc.lagged_pairs.pt_idx.shape[0])
                n_fee = qd.min(cc.lagged_pairs.n_pairs[1], cc.lagged_pairs.ee_idx.shape[0])
                is_short = 10 * (n_pt + n_ee + n_fpt + n_fee) > cc.proxy_blocks.entry_idx.shape[0]
        return is_short

    @qd.func(requires_top_level=True)
    def func_assemble(self, newton_rows: NewtonRowsState, envs: NewtonEnvsState, dynamic: qd.RuntimeTyped):
        pass

    @qd.func
    def func_count_blocks(self, dynamic: qd.RuntimeTyped, is_bound: qd.template()) -> int:
        n_mutated_envs = self._n_envs - dynamic.fem.n_clean_envs[()]
        n_triplets = gs.qd_int(0)
        if n_mutated_envs > 0:
            bound = self._cow_contact.func_count_triplets_bound(dynamic.contact_cow)
            n_triplets = bound
            if qd.static(self._has_moving_proxies):
                n_triplets = 3 * bound + n_mutated_envs * self._n_proxy_verts
        return n_triplets

    @qd.func(requires_top_level=True)
    def func_write_blocks(
        self, triplet_start: int, newton_rows: NewtonRowsState, envs: NewtonEnvsState, dynamic: qd.RuntimeTyped
    ):
        """Assemble CoW contact terms, project moving proxy gradients/blocks via SE(3) Jacobians, and pad tail."""
        n_allocated = self.func_count_blocks(dynamic, is_bound=False)
        self._func_write_blocks_impl(triplet_start, n_allocated, newton_rows, dynamic.fem, dynamic.contact_cow)

    @qd.func(requires_top_level=True)
    def _func_write_blocks_impl(
        self,
        triplet_start: int,
        n_allocated: int,
        newton_rows: NewtonRowsState,
        fem_dyn: qd.RuntimeTyped,
        cc: qd.RuntimeTyped,
    ):
        n_envs = qd.static(self._n_envs)

        self._cow_contact.func_assemble_to_rows(
            triplet_start, newton_rows, cc, self._halfplanes_pos, self._halfplanes_normal
        )

        if qd.static(self._has_moving_proxies):
            # 1. Lift Region 0 proxy vertex gradients and PSD rotational curvature onto SE(3) proxy rows
            for i_pv, i_b in qd.ndrange(self._n_proxy_verts, n_envs):
                if fem_dyn.env_is_mutated[i_b]:
                    i_v = self._r0_proxy_vert_start + i_pv
                    fix_b, _ = func_cow_slice(cc.is_fixed, 0, i_b, n_envs)
                    if not cc.is_fixed.pool.data[fix_b + i_v]:
                        dof_b, _ = func_cow_slice(cc.dof_idx, 0, i_b, n_envs)
                        grad_b, _ = func_cow_slice(cc.gradient, 0, i_b, n_envs)
                        pos_b, _ = func_cow_slice(cc.pos, 0, i_b, n_envs)
                        piv_b, _ = func_cow_slice(cc.screw_pivot, 0, i_b, n_envs)
                        i_dof = cc.dof_idx.pool.data[dof_b + i_v]
                        gradient = cc.gradient.pool.data[grad_b + i_v]
                        lever = cc.pos.pool.data[pos_b + i_v] - cc.screw_pivot.pool.data[piv_b + i_v]
                        func_add_vec3(newton_rows.gradient, i_dof, gradient)
                        func_add_vec3(newton_rows.gradient, i_dof + 3, lever.cross(gradient))
                        curvature = 0.5 * (
                            gradient.outer_product(lever) + lever.outer_product(gradient)
                        ) - gradient.dot(lever) * qd.Matrix.identity(gs.qd_float, 3)
                        block = gu.qd_project_psd(
                            curvature,
                            3,
                            self._cow_contact.contact_info.projection_rank_tolerance[None],
                            self._cow_contact.contact_info.projection_eigen_tolerance[None],
                            self._cow_contact.contact_info.projection_max_sweeps[None],
                        )
                        i_t = triplet_start + qd.atomic_add(cc.proxy_blocks.n_fem_triplets[()], 1)
                        func_write_triplet(i_t, i_dof + 3, i_dof + 3, block, newton_rows.matrix, is_symmetric=True)

            # 2. Project canonicalized FEM-proxy and proxy-proxy 3x3 blocks onto DOF rows
            n_pb = qd.select(
                cc.mutated_verts_schedule.total_items[()] > 0,
                qd.min(cc.proxy_blocks.n_blocks[()], cc.proxy_blocks.entry_idx.shape[0]),
                0,
            )
            for i_pb in range(n_pb):
                entry = cc.proxy_blocks.entry_idx[i_pb]
                i_b, r_a, v_a, r_b, v_b = entry[0], entry[1], entry[2], entry[3], entry[4]
                block = cc.proxy_blocks.block[i_pb]
                fix_a_b, _ = func_cow_slice(cc.is_fixed, r_a, i_b, n_envs)
                fix_b_b, _ = func_cow_slice(cc.is_fixed, r_b, i_b, n_envs)
                if not cc.is_fixed.pool.data[fix_a_b + v_a] and not cc.is_fixed.pool.data[fix_b_b + v_b]:
                    part_a_b, _ = func_cow_slice(cc.vert_partition_idx, r_a, i_b, n_envs)
                    dof_a_b, _ = func_cow_slice(cc.dof_idx, r_a, i_b, n_envs)
                    dof_b_b, _ = func_cow_slice(cc.dof_idx, r_b, i_b, n_envs)
                    i_dof = cc.dof_idx.pool.data[dof_a_b + v_a]
                    j_dof = cc.dof_idx.pool.data[dof_b_b + v_b]
                    if cc.vert_partition_idx.pool.data[part_a_b + v_a] == FEM_PARTITION_IDX:
                        pos_b_b, _ = func_cow_slice(cc.pos, r_b, i_b, n_envs)
                        piv_b_b, _ = func_cow_slice(cc.screw_pivot, r_b, i_b, n_envs)
                        lever = cc.pos.pool.data[pos_b_b + v_b] - cc.screw_pivot.pool.data[piv_b_b + v_b]
                        block_t = block
                        block_r = -block @ gu.qd_vec_to_skew(lever)
                        i_t = triplet_start + qd.atomic_add(cc.proxy_blocks.n_fem_triplets[()], 2)
                        func_write_triplet(i_t, i_dof, j_dof, block_t, newton_rows.matrix, is_symmetric=True)
                        func_write_triplet(i_t + 1, i_dof, j_dof + 3, block_r, newton_rows.matrix, is_symmetric=True)
                    else:
                        pos_a_b, _ = func_cow_slice(cc.pos, r_a, i_b, n_envs)
                        piv_a_b, _ = func_cow_slice(cc.screw_pivot, r_a, i_b, n_envs)
                        pos_b_b, _ = func_cow_slice(cc.pos, r_b, i_b, n_envs)
                        piv_b_b, _ = func_cow_slice(cc.screw_pivot, r_b, i_b, n_envs)
                        skew_i = gu.qd_vec_to_skew(
                            cc.pos.pool.data[pos_a_b + v_a] - cc.screw_pivot.pool.data[piv_a_b + v_a]
                        )
                        skew_j = gu.qd_vec_to_skew(
                            cc.pos.pool.data[pos_b_b + v_b] - cc.screw_pivot.pool.data[piv_b_b + v_b]
                        )
                        block_tt = block
                        block_tr = -block @ skew_j
                        block_rr = -skew_i @ block @ skew_j
                        if v_a != v_b:
                            block_tt = block_tt + block.transpose()
                            block_tr = block_tr - block.transpose() @ skew_i
                            block_rr = block_rr - skew_j @ block.transpose() @ skew_i
                        i_t = triplet_start + qd.atomic_add(cc.proxy_blocks.n_fem_triplets[()], 3)
                        func_write_triplet(i_t, i_dof, i_dof, block_tt, newton_rows.matrix, is_symmetric=True)
                        func_write_triplet(i_t + 1, i_dof, i_dof + 3, block_tr, newton_rows.matrix, is_symmetric=True)
                        func_write_triplet(
                            i_t + 2, i_dof + 3, i_dof + 3, block_rr, newton_rows.matrix, is_symmetric=True
                        )

        # 3. Zero-fill any unused triplet slots up to the upper-bound allocation
        n_written = cc.proxy_blocks.n_fem_triplets[()]
        n_pad = qd.max(n_allocated - n_written, 0)
        for i_off in range(n_pad):
            zero3 = qd.Matrix.zero(gs.qd_float, 3, 3)
            func_write_triplet(triplet_start + n_written + i_off, 0, 0, zero3, newton_rows.matrix, is_symmetric=True)

    # ---------------------- Energy / CCD / Evolution protocols (@qd.func) ----------------

    @qd.func(requires_top_level=True)
    def func_eval_energy(self, energies: qd.Tensor, envs_mask: qd.Tensor, dynamic: qd.RuntimeTyped):
        self._cow_contact.func_eval_energy(
            dynamic.contact_cow, self._halfplanes_pos, self._halfplanes_normal, energies, envs_mask
        )

    @qd.func(requires_top_level=True)
    def func_filter_step(self, envs_mask: qd.Tensor, alpha_max: qd.Tensor, dynamic: qd.RuntimeTyped):
        self._cow_contact.func_filter_step(
            dynamic.contact_cow, self._halfplanes_pos, self._halfplanes_normal, envs_mask, alpha_max
        )

    @qd.func(requires_top_level=True)
    def func_evolve(self, envs: NewtonEnvsState, dynamic: qd.RuntimeTyped, errno: qd.Tensor):
        self._cow_contact.func_evolve(dynamic.contact_cow, envs, errno)


@qd.data_oriented
class _CowContactTermAdapter:
    """Thin `TermHandlers` adapter disambiguating `func_init_solve(dynamic, errno)` from `DofHandlers.func_init_solve`."""

    def __init__(self, bridge: CowContactBridge) -> None:
        self._bridge = bridge

    @qd.func(requires_top_level=True)
    def func_init_solve(self, dynamic: qd.RuntimeTyped, errno: qd.Tensor):
        self._bridge.func_term_init_solve(dynamic, errno)

    @qd.func(requires_top_level=True)
    def func_adapt_parameters(self, envs: NewtonEnvsState, dynamic: qd.RuntimeTyped):
        self._bridge.func_adapt_parameters(envs, dynamic)


def _build_auto_contact_tabular(
    fems_friction_mu: list[float], fems_resistance: list[float], rigids_friction_mu: list[float], n_planes: int
):
    """Build the contact tabular of a scene that gives none, from the friction and contact resistance of its materials.

    Each FEM entity, rigid entity and plane geom takes an element of its own. The friction of a pair is the mean of
    those of its two sides, and its resistance the mean of those of two FEM entities or that of its FEM entity against
    a rigid body, which has none. A plane contributes neither, its pairs taking the friction and the resistance of the
    FEM entity. Returns the tabular and the elements of the FEM entities, of the rigid entities and of the planes.
    """
    n_fems, n_rigids = len(fems_friction_mu), len(rigids_friction_mu)
    tabular = ContactTabular(
        elements_name=(
            "default",
            *(f"fem_{i}" for i in range(n_fems)),
            *(f"rigid_{i}" for i in range(n_rigids)),
            *(f"plane_{i}" for i in range(n_planes)),
        )
    )
    elements = tabular.elements
    fems_element = elements[1 : 1 + n_fems]
    rigids_element = elements[1 + n_fems : 1 + n_fems + n_rigids]
    planes_element = elements[1 + n_fems + n_rigids :]
    # The rows are gathered first and set at once, which validates the tabular a single time. Every pair lists the
    # element of lower id first, the FEM entities preceding the rigid entities and the planes.
    rows = list(tabular.rows)
    for i, (element, friction_mu, resistance) in enumerate(zip(fems_element, fems_friction_mu, fems_resistance)):
        for element_other, friction_mu_other, resistance_other in zip(
            fems_element[i:], fems_friction_mu[i:], fems_resistance[i:]
        ):
            friction_rate = 0.5 * (friction_mu + friction_mu_other)
            resistance_pair = 0.5 * (resistance + resistance_other)
            rows.append(
                ContactRow(
                    a_id=element.id, b_id=element_other.id, friction_rate=friction_rate, resistance=resistance_pair
                )
            )
        for element_other, friction_mu_other in zip(rigids_element, rigids_friction_mu):
            friction_rate = 0.5 * (friction_mu + friction_mu_other)
            rows.append(
                ContactRow(a_id=element.id, b_id=element_other.id, friction_rate=friction_rate, resistance=resistance)
            )
        for element_other in planes_element:
            rows.append(
                ContactRow(a_id=element.id, b_id=element_other.id, friction_rate=friction_mu, resistance=resistance)
            )
    tabular.rows = tuple(rows)
    return tabular, fems_element, rigids_element, planes_element


@qd.data_oriented
class PredictHandlers(HandlerGroup):
    """Coupler-level dispatch group for start-of-substep free prediction."""

    @qd.func(requires_top_level=True)
    def func_predict(self):
        for handler in qd.static(self.items):
            handler.func_predict()


@qd.data_oriented
class KinematicMapHandlers(HandlerGroup):
    """Coupler-level dispatch group for publishing entity poses to the contact surface."""

    @qd.func(requires_top_level=True)
    def func_forward_vertices(self):
        for handler in qd.static(self.items):
            handler.func_forward_vertices()

    @qd.func(requires_top_level=True)
    def func_reset_and_forward_vertices(self, envs_mask: qd.Tensor):
        for handler in qd.static(self.items):
            handler.func_reset_and_forward_vertices(envs_mask)


# FIXME: quadrants#1039 - the fastcache key misses the fields a data_oriented handler reads through its methods,
# so kernels taking handler groups or contact systems go without fastcache until the issue is fixed.
@qd.kernel(graph=True)
def kernel_predict(
    newton_loops: NewtonLoopsState,
    predict_handlers: qd.template(),
    kinematic_map_handlers: qd.template(),
):
    """Clear substep Newton status bits, run free prediction, and publish contact surface vertices."""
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
    predict_handlers.func_predict()
    kinematic_map_handlers.func_forward_vertices()


@qd.kernel(graph=True)
def kernel_forward_vertices(
    envs_mask: qd.types.ndarray(),
    kinematic_map_handlers: qd.template(),
):
    """Synchronize entity poses and publish contact surface vertices for the selected environments."""
    kinematic_map_handlers.func_reset_and_forward_vertices(envs_mask)


@qd.kernel(graph=True)
def kernel_contact_search(
    contact_dyn: qd.RuntimeTyped,
    status: qd.Tensor,
    contact_system: qd.template(),
    query_tree_config: qd.template(),
    query_groups_tree_config: qd.template(),
    is_swept: qd.template(),
):
    """Run broad-phase contact search and candidate reach filtering."""
    contact_system.func_search(contact_dyn, status, query_tree_config, query_groups_tree_config, is_swept)


@qd.kernel(graph=True)
def kernel_evolve_contact(
    contact_dyn: qd.RuntimeTyped, envs: NewtonEnvsState, contact_system: qd.template(), errno: qd.Tensor
):
    """Evolve the history of the contact model again, after its storage grew to hold the pairs of the substep."""
    contact_system.func_evolve(envs, contact_dyn, errno)


@qd.kernel(graph=True)
def kernel_check_intersections(
    contact_dyn: qd.RuntimeTyped,
    intersections: DOPBVHHits,
    contact_system: qd.template(),
    query_tree_config: qd.template(),
    query_groups_tree_config: qd.template(),
):
    """Run unswept broad-phase queries and collect edge-triangle intersection triplets."""
    contact_system.func_find_intersections(contact_dyn, intersections, query_tree_config, query_groups_tree_config)


@qd.kernel(graph=True)
def kernel_cow_predict_and_forward(
    dynamic: qd.RuntimeTyped,
    fem_cow_handlers: qd.template(),
    cow_contact_bridge: qd.template(),
):
    """Run CoW FEM free prediction and forward mutated FEM and Region 0 proxy vertices to CoW contact."""
    fem_cow_handlers.func_predict(dynamic)
    cow_contact_bridge.func_forward_vertices(dynamic)


@qd.kernel(graph=True)
def kernel_cow_forward_vertices(
    dynamic: qd.RuntimeTyped,
    cow_contact_bridge: qd.template(),
):
    """Forward mutated FEM and Region 0 proxy vertices to CoW contact outside a substep prediction."""
    cow_contact_bridge.func_forward_vertices(dynamic)


@qd.kernel(graph=True)
def kernel_cow_sync_proxy_sweeps(
    dynamic: qd.RuntimeTyped,
    cow_contact_bridge: qd.template(),
):
    """Synchronize Region 0 proxy sweeps and screw paths into CoW contact before swept broad phase."""
    cow_contact_bridge.func_sync_proxy_sweeps(dynamic)


class IPCCoupler(Coupler[IPCCouplerOptions]):
    """Incremental Potential Contact (IPC) coupler between FEM shells/solids and rigid bodies.

    The coupler builds one system per role (the FEM shells and volumetric tetrahedra and their energy terms, the rigid
    solver adapter, the rigid contact proxies and the contact system), registers them into the stages of a single
    Newton solve, and runs that solve every substep. It is active when the scene holds FEM entities
    (``gs.materials.FEM.Cloth``, ``IPCCloth``, ``gs.materials.FEM.Elastic``, or ``IPCElastic``). Otherwise
    ``RigidSolver`` runs its standard path.
    """

    is_checkpointable = True
    is_differentiable = False

    def __init__(
        self,
        simulator: "Simulator",
        options: IPCCouplerOptions,
    ) -> None:
        super().__init__(simulator, options)
        self._rigid_solver = simulator.rigid_solver
        self._fem_solver = simulator.fem_solver
        self._is_active = False

        self._errno_data: CouplerErrno | None = None
        self._newton_state: NewtonState | None = None
        self._newton_rows: NewtonRowsState | None = None
        self._newton_rows_retired: list[NewtonRowsState] = []
        self._is_dynamic_destroyed = False

        self._fem_system: FEMSystem | None = None
        self._fem_inertia: FEMInertia | None = None
        self._fem_terms: list[BaraffWitkinMembrane | QuadraticBending | DihedralBending | StableNeoHookean3D] = []
        self._rigid_solver_adapter: RigidSolverAdapter | None = None
        self._rigid_contact_proxy_system: RigidContactProxySystem | None = None
        self._contact_system: ContactSystem | None = None
        self._contact_model: IPCContactModel | None = None
        self._newton_stages: NewtonStages | None = None
        self._predict_handlers: PredictHandlers | None = None
        self._kinematic_map_handlers: KinematicMapHandlers | None = None

        self._envs_is_started: torch.Tensor | None = None
        self._pending_geometry_mask: torch.Tensor | None = None
        self._unabsorbed_geom_records: list[object] = []
        self._rigid_geom_tracker: Tracker | None = None
        self._fem_geom_tracker: Tracker | None = None

        self._has_mutable_topology = False
        self._region_registry: RegionRegistry | None = None
        self._fem_cow_state: FEMCowState | None = None
        self._fem_cow_handlers: FEMCowHandlers | None = None
        self._cow_contact_system: CowContactSystem | None = None
        self._cow_contact_bridge: CowContactBridge | None = None
        self._immutable_region0_spans: dict[object, slice] = {}
        self._n_fem_surface_verts = 0
        self._n_proxy_verts = 0
        self._topo_manager: TopoManager | BatchTopoManager | None = None

    @property
    def topo(self) -> TopoManager | BatchTopoManager:
        """Public Rev 10 topology manager (`TopoManager` when `n_envs == 0`, `BatchTopoManager` when `n_envs >= 1`)."""
        if self._topo_manager is None:
            gs.raise_exception("IPCCoupler.topo is only available after the scene is built.")
        return self._topo_manager

    @property
    def _dynamic(self):
        assert self._contact_system is not None
        if not self._has_mutable_topology:
            return self._contact_system.dynamic
        assert self._fem_cow_state is not None and self._cow_contact_system is not None
        return CouplerDynamic(
            contact=self._contact_system.dynamic,
            fem=self._fem_cow_state.dynamic,
            contact_cow=self._cow_contact_system.dynamic,
        )

    @property
    def is_active(self) -> bool:
        """Whether the coupler is active in this scene, which holds at least one FEM entity."""
        return self._is_active

    @property
    def has_moving_rigid_coupling(self) -> bool:
        """Whether moving rigid entities join the Karush-Kuhn-Tucker (KKT) solve via SE(3) contact proxies."""
        return self._rigid_contact_proxy_system is not None and self._rigid_contact_proxy_system.has_moving_proxies

    def resolve_handover(self):
        if len(self._fem_solver.entities) == 0:
            return {}
        handover = {FEMSolver: FEM_STAGE.SUBSTEP_START}
        has_moving_proxies = any(
            not link.is_fixed
            and any(
                geom.needs_coup and geom.type != gs.GEOM_TYPE.PLANE and len(geom.init_verts) > 0 for geom in link.geoms
            )
            for link in self._rigid_solver.links
        )
        if has_moving_proxies:
            handover[RigidSolver] = RIGID_STAGE.CONSTRAINT_SOLVE
        return handover

    @gs.assert_unbuilt
    def build(self, n_envs: int) -> None:
        super().build(n_envs)
        fem_entities = self._fem_solver.entities
        self._is_active = len(fem_entities) > 0
        if not self._is_active:
            self._topo_manager = TopoManager(self) if self.n_envs == 0 else BatchTopoManager(self)
            self._is_built = True
            return

        if gs.np_float == np.float32:
            # FIXME: remove once the IPC barrier and the shell bending are numerically stable in single precision
            gs.raise_exception("IPCCoupler requires double precision (`gs.init(precision='64')`).")
        supported_materials = (gs.materials.FEM.Cloth, gs.materials.FEM.Elastic)
        for entity in fem_entities:
            if isinstance(entity.material, gs.materials.FEM.Muscle) or not isinstance(
                entity.material, supported_materials
            ):
                gs.raise_exception(
                    f"IPCCoupler supports FEM.Cloth and FEM.Elastic entities alone, got {type(entity.material).__name__}."
                )
            if (
                isinstance(entity.material, gs.materials.FEM.Elastic)
                and "model" in entity.material.model_fields_set
                and entity.material.model != "stable_neohookean"
            ):
                gs.raise_exception(
                    "IPCCoupler supports only the 'stable_neohookean' constitutive model for FEM.Elastic entities, "
                    f"got '{entity.material.model}'."
                )

        substep_dt = self.sim.substep_dt
        plane_geoms = [geom for geom in self._rigid_solver.geoms if geom.type == gs.GEOM_TYPE.PLANE]
        assert all(geom.is_fixed for geom in plane_geoms)
        halfplanes_geom_idx = [geom.idx for geom in plane_geoms]

        # The contact elements of the entities, and the friction and resistance of every pair of elements
        tabular = self.options.contact_tabular
        rigid_entities = self._rigid_solver.entities
        if tabular is None:
            fems_resistance = []
            for entity in fem_entities:
                if entity.material.contact_resistance is not None:
                    fems_resistance.append(entity.material.contact_resistance)
                elif self.options.kappa is not None:
                    fems_resistance.append(self.options.kappa)
                else:
                    fems_resistance.append(max(1e4, entity.material.E))
            tabular, fems_element, rigids_element, halfplanes_element = _build_auto_contact_tabular(
                [entity.material.friction_mu for entity in fem_entities],
                fems_resistance,
                [entity.material.coup_friction for entity in rigid_entities],
                len(plane_geoms),
            )
        else:
            ignored_names = {"kappa"} & self.options.model_fields_set
            for entity in (*fem_entities, *rigid_entities):
                ignored_names |= {
                    "friction_mu",
                    "coup_friction",
                    "contact_resistance",
                } & entity.material.model_fields_set
            if ignored_names:
                gs.logger.warning(
                    "IPCCoupler takes the friction and contact resistance from 'contact_tabular', ignoring "
                    f"{sorted(ignored_names)} set on the coupler options or the materials."
                )
            for entity in (*fem_entities, *rigid_entities):
                element = (
                    entity.material.contact_element
                    if isinstance(entity.material, (IPCCloth, IPCElastic, IPCRigid))
                    else None
                )
                if element is not None and element not in tabular.elements:
                    gs.raise_exception(
                        f"The contact element '{element.name or element.id}' of entity {entity.idx} belongs to another "
                        "tabular than 'IPCCouplerOptions.contact_tabular'."
                    )
            fems_element = [
                (entity.material.contact_element if isinstance(entity.material, (IPCCloth, IPCElastic)) else None)
                or tabular.default_element
                for entity in fem_entities
            ]
            rigids_element = [
                (entity.material.contact_element if isinstance(entity.material, IPCRigid) else None)
                or tabular.default_element
                for entity in rigid_entities
            ]
            halfplanes_element = [rigids_element[rigid_entities.index(geom.entity)] for geom in plane_geoms]
        element_pairs = tabular.resolve()
        element_pairs_friction_mu = np.array([[pair.friction_rate for pair in row] for row in element_pairs])
        element_pairs_resistance = np.array([[pair.resistance for pair in row] for row in element_pairs])

        # Translate FEM materials into shell and volumetric tetrahedral element descriptors once at build time
        shells: list[FEMShell] = []
        tets: list[FEMTet] = []
        for entity, element in zip(fem_entities, fems_element):
            material = entity.material
            pos = tensor_to_array(entity.init_positions, dtype=gs.np_float)
            if isinstance(material, gs.materials.FEM.Cloth):
                if isinstance(material, IPCCloth):
                    shear_modulus = material.E / 2.0 if material.shear_modulus is None else material.shear_modulus
                    bending = material.bending
                    bending_E = material.E if material.bending_E is None else material.bending_E
                    strain_limit_multiplier = material.strain_limit_multiplier
                    contact_thickness = (
                        material.thickness if material.contact_thickness is None else material.contact_thickness
                    )
                else:
                    shear_modulus = material.E / 2.0
                    bending = "quadratic"
                    bending_E = material.E
                    strain_limit_multiplier = 100.0
                    contact_thickness = material.thickness
                shells.append(
                    FEMShell(
                        pos=pos,
                        tris=entity.elems,
                        v_start=entity.v_start,
                        thickness=material.thickness,
                        rho=material.rho,
                        E=material.E,
                        shear_modulus=shear_modulus,
                        bending=bending,
                        bending_E=bending_E,
                        strain_limit_multiplier=strain_limit_multiplier,
                        contact_thickness=contact_thickness,
                        element_idx=element.id,
                    )
                )
            else:
                assert isinstance(material, gs.materials.FEM.Elastic)
                contact_thickness = material.contact_thickness if isinstance(material, IPCElastic) else 0.0
                tets.append(
                    FEMTet(
                        pos=pos,
                        tets=entity.elems,
                        surface_tris=entity.surface_triangles,
                        v_start=entity.v_start,
                        rho=material.rho,
                        E=material.E,
                        nu=material.nu,
                        contact_thickness=contact_thickness,
                        element_idx=element.id,
                    )
                )
        is_mutable = [
            isinstance(entity.material, IPCCloth) and bool(entity.material.mutable_topology) for entity in fem_entities
        ]
        self._has_mutable_topology = any(is_mutable)
        if self._has_mutable_topology and tets:
            gs.raise_exception(
                "IPCCoupler does not yet support combining mutable_topology=True cloth with volumetric "
                "FEM.Elastic/IPCElastic entities."
            )

        surface, surface_node_idx = build_fem_contact_surface(shells, tets, self.options)
        n_fem_surface_verts = len(surface_node_idx)
        self._n_fem_surface_verts = n_fem_surface_verts
        n_fem_bodies = int(surface.vertices_body_idx.max(initial=-1)) + 1
        rigids_element_idx = {entity.idx: element.id for entity, element in zip(rigid_entities, rigids_element)}
        contact_proxies = (
            build_contact_proxies(self._rigid_solver, rigids_element_idx, self.options, n_fem_bodies)
            if self._rigid_solver.is_active
            else None
        )
        has_proxies = contact_proxies is not None
        has_moving_proxies = contact_proxies is not None and bool(not contact_proxies.is_fixed.all())
        if has_moving_proxies:
            validate_rigid_options(self._rigid_solver)

        if has_proxies:
            surface = _concat_surface_primitives(surface, contact_proxies.surface)

        self._errno_data = CouplerErrno(sizes={ENVS: self.n_envs_})
        self.register_errors(
            self._errno_data.errno,
            {
                NEWTON_ERROR_CODE.INVALID_SOLVE_NAN: lambda: (
                    "NaN or non-positive curvature detected in IPCCoupler Newton/PCG solve."
                ),
                NEWTON_ERROR_CODE.INVALID_INITIAL_STATE: lambda: (
                    "FEM vertex started within the contact thickness of another surface."
                ),
                NEWTON_ERROR_CODE.INVALID_FEASIBILITY_PATH: lambda: (
                    "Rigid contact proxy exceeded its kinematic consistency path bound."
                ),
                NEWTON_ERROR_CODE.SOLVE_EXHAUSTED: lambda: (
                    "IPCCoupler Newton solve reached max_iterations without satisfying proxy consistency."
                ),
                NEWTON_ERROR_CODE.NON_FINITE_ADHESION_INTENSITY: lambda: (
                    "Non-finite adhesion intensity in IPCCoupler. Check the adhesion of the contact tabular."
                ),
            },
        )

        n_contact_vertices = len(surface.vertices_body_idx)
        n_contact_triangles = len(surface.triangles_verts_idx)
        if tabular.has_adhesion:
            self._contact_model = RCCAdhesiveContactModel(
                self.n_envs_, n_contact_vertices, n_contact_triangles, element_pairs
            )
        else:
            self._contact_model = IPCContactModel()

        self._n_proxy_verts = len(contact_proxies.vertices_proxy_idx) if has_proxies else 0

        dyn_state = self._rigid_solver.dyn_state if self._rigid_solver.is_active else None
        dyn_info = self._rigid_solver.dyn_info if self._rigid_solver.is_active else None
        self._contact_system = ContactSystem(
            n_envs=self.n_envs_,
            substep_dt=substep_dt,
            n_halfplane_vertices=n_fem_surface_verts,
            surface=surface,
            element_pairs_friction_mu=element_pairs_friction_mu,
            element_pairs_resistance=element_pairs_resistance,
            halfplanes_geom_idx=halfplanes_geom_idx,
            halfplanes_element_idx=[element.id for element in halfplanes_element],
            dyn_state=dyn_state,
            dyn_info=dyn_info,
            model=self._contact_model,
            options=self.options,
            has_cow_topology=self._has_mutable_topology,
        )
        nodes_mass = np.zeros(self._fem_solver.n_vertices, dtype=gs.np_float)
        shell_rest = build_fem_shell_rest(shells) if shells else None
        if shell_rest is not None:
            offset = 0
            for shell in shells:
                n = len(shell.pos)
                nodes_mass[shell.v_start : shell.v_start + n] = shell_rest.vertices_mass[offset : offset + n]
                offset += n
        tet_rest = build_fem_tet_rest(tets) if tets else None
        if tet_rest is not None:
            offset = 0
            for tet in tets:
                n = len(tet.pos)
                nodes_mass[tet.v_start : tet.v_start + n] = tet_rest.vertices_mass[offset : offset + n]
                offset += n

        self._fem_system = FEMSystem(
            n_envs=self.n_envs_,
            substep_dt=substep_dt,
            fem_solver=self._fem_solver,
            nodes_mass=nodes_mass,
            surface_node_idx=surface_node_idx,
            links_state=self._rigid_solver.dyn_state.links,
            contact_state=self._contact_system.contact_state,
            options=self.options,
        )
        if has_moving_proxies:
            self._rigid_solver_adapter = RigidSolverAdapter(
                n_envs=self.n_envs_,
                rigid_solver=self._rigid_solver,
                dofs_body_idx=contact_proxies.dofs_body_idx,
                dofs_is_measured=contact_proxies.dofs_is_measured,
            )
        if has_proxies:
            self._rigid_contact_proxy_system = RigidContactProxySystem(
                n_envs=self.n_envs_,
                vertex_start=n_fem_surface_verts,
                contact_proxies=contact_proxies,
                links_state=self._rigid_solver.dyn_state.links,
                links_info=self._rigid_solver.dyn_info.links,
                rigid_config=self._rigid_solver.rigid_config,
                contact_state=self._contact_system.contact_state,
                rigid_adapter=self._rigid_solver_adapter,
                options=self.options,
            )
        self._newton_stages = NewtonStages()
        self._predict_handlers = PredictHandlers()
        self._kinematic_map_handlers = KinematicMapHandlers()
        fem_system = self._fem_system
        fem_system.build(
            self._newton_stages,
            predict_handlers=self._predict_handlers,
            kinematic_map_handlers=self._kinematic_map_handlers,
            contact_system=self._contact_system,
        )
        # Inertia writes the FEM rows first, and the registration order sets the summation order of the assembly
        fem_state = self._fem_solver.fem_state
        nodes = (fem_system.nodes_state, fem_system.nodes_info)
        self._fem_inertia = FEMInertia(fem_system.segment_config, fem_state, *nodes)
        self._fem_inertia.build(self._newton_stages)
        if shell_rest is not None:
            for term_cls, n_elements in (
                (BaraffWitkinMembrane, len(shell_rest.triangles_verts_idx)),
                (QuadraticBending, len(shell_rest.quadratic_hinges_verts_idx)),
                (DihedralBending, len(shell_rest.dihedral_hinges_verts_idx)),
            ):
                if n_elements > 0:
                    term = term_cls(fem_system.segment_config, shell_rest, fem_state, *nodes)
                    self._fem_terms.append(term)
                    term.build(self._newton_stages, shell_rest)
        if tet_rest is not None and len(tet_rest.tets_verts_idx) > 0:
            tet_term = StableNeoHookean3D(fem_system.segment_config, tet_rest, fem_state, *nodes)
            self._fem_terms.append(tet_term)
            tet_term.build(self._newton_stages, tet_rest)
        if self._rigid_solver_adapter is not None:
            self._rigid_solver_adapter.build(self._newton_stages)
        if self._rigid_contact_proxy_system is not None:
            self._rigid_contact_proxy_system.build(
                self._newton_stages,
                kinematic_map_handlers=self._kinematic_map_handlers,
                contact_system=self._contact_system,
                fem_partition_idx=fem_system.partition_idx,
            )
        self._contact_system.build(self._newton_stages)

        # Build PerEnvCoW subsystems only when at least one cloth declares mutable_topology=True
        if self._has_mutable_topology:
            self._build_cow_subsystems(
                fem_entities=fem_entities,
                shells=shells,
                is_mutable=is_mutable,
                contact_proxies=contact_proxies,
                element_pairs=element_pairs,
                element_pairs_friction_mu=element_pairs_friction_mu,
                element_pairs_resistance=element_pairs_resistance,
                halfplanes_element_idx=[element.id for element in halfplanes_element],
                has_moving_proxies=has_moving_proxies,
                has_adhesion=tabular.has_adhesion,
                substep_dt=substep_dt,
            )

        n_segments = len(self._newton_stages.dofs.items)
        static_plan = build_static_bin_plan(self._newton_stages.assembles.static_patterns)
        self._newton_stages.assembles.static_patterns.clear()
        n_static_blocks = len(static_plan.blocks_idx)
        self._newton_state = NewtonState(
            sizes={
                ENVS: self.n_envs_,
                NEWTON_SEGMENTS: max(n_segments, 1),
                STATIC_POSITIONS: len(static_plan.plan_positions),
                STATIC_BLOCKS: n_static_blocks,
                STATIC_BLOCKS_PLUS_ONE: n_static_blocks + 1,
            },
            values={
                "info": {
                    "max_iterations": self.options.max_iterations,
                    "line_search_max_iterations": LINE_SEARCH_MAX_ITERATIONS,
                    "line_search_shrink": LINE_SEARCH_SHRINK,
                    "displacement_tol": self.options.velocity_tol * substep_dt,
                    "pcg_max_iterations": self.options.pcg_max_iterations,
                    "pcg_tol": self.options.pcg_tol,
                }
            },
        )
        static_bin = self._newton_state.static_bin
        for array, values in zip(
            (static_bin.blocks_segment_idx, static_bin.blocks_idx, static_bin.plan_offsets, static_bin.plan_positions),
            static_plan,
        ):
            array.from_numpy(values)

        n_fem_blocks = self.n_envs_ * self._fem_solver.n_vertices
        n_proxy_blocks = 2 * self.n_envs_ * len(contact_proxies.links_idx) if has_moving_proxies else 0
        init_dofs = max(3 * (n_fem_blocks + n_proxy_blocks), 3)
        # The contact triplets grow with the pairs found, at the capacity check before every assembly
        self._newton_rows = grow_newton_rows(
            init_dofs,
            n_triplets=0,
            n_segments=n_segments,
            n_static_entries=self.n_envs_ * n_static_blocks,
            newton_rows=None,
            newton_rows_replaced=self._newton_rows_retired,
        )

        # Sync initial contact surface and run build-time ET intersection check if enabled
        all_envs_mask = torch.ones((self.n_envs_,), dtype=torch.bool, device=gs.device)
        self._forward_vertices(all_envs_mask)
        if self.options.intersection_check:
            self._check_intersections()

        # Track external StateChange.GEOMETRY writes outside substep commits
        self._envs_is_started = torch.zeros((self.n_envs_,), dtype=torch.bool, device=gs.device)
        self._pending_geometry_mask = torch.zeros((self.n_envs_,), dtype=torch.bool, device=gs.device)
        if self._rigid_solver.is_active:
            self._rigid_geom_tracker = Tracker(self._rigid_solver.changelog, StateChange.GEOMETRY, follow_commits=False)
        self._fem_geom_tracker = Tracker(self._fem_solver.changelog, StateChange.GEOMETRY, follow_commits=False)
        self._consume_trackers()
        self._topo_manager = TopoManager(self) if self.n_envs == 0 else BatchTopoManager(self)
        self._is_built = True

    def _build_cow_subsystems(
        self,
        *,
        fem_entities,
        shells: list[FEMShell],
        is_mutable: list[bool],
        contact_proxies,
        element_pairs,
        element_pairs_friction_mu: np.ndarray,
        element_pairs_resistance: np.ndarray,
        halfplanes_element_idx: list[int],
        has_moving_proxies: bool,
        has_adhesion: bool,
        substep_dt: float,
    ) -> None:
        assert self._fem_system is not None and self._contact_system is not None and self._newton_stages is not None

        # Precompute each shell's local contact surface and its global clean triangle offset
        per_shell_surfaces: list[SurfacePrimitives] = []
        clean_tri_starts: list[int] = []
        tri_cursor = 0
        for i_body, shell in enumerate(shells):
            local_shell = shell._replace(v_start=0)
            s_prim, _ = build_fem_contact_surface([local_shell], [], self.options)
            tag = 0 if self.options.enable_self_collision else (2 + i_body)
            s_prim = s_prim._replace(
                vertices_body_idx=np.full(len(shell.pos), i_body, dtype=gs.np_int),
                vertices_tag=np.full(len(shell.pos), tag, dtype=gs.np_int),
            )
            per_shell_surfaces.append(s_prim)
            clean_tri_starts.append(tri_cursor)
            tri_cursor += len(shell.tris)
        total_fem_tris = tri_cursor

        # Region 0: immutable cloths (FEM_PARTITION_IDX) + rigid contact proxies (PROXY_PARTITION_IDX)
        r0_surface = _empty_surface_primitives()
        r0_clean_v_parts: list[np.ndarray] = []
        r0_clean_t_parts: list[np.ndarray] = []
        r0_rest_pos_parts: list[np.ndarray] = []
        self._immutable_region0_spans = {}
        imm_v_cursor = 0
        imm_tri_count = 0
        imm_edge_count = 0
        for i_ent, (entity, shell, mut) in enumerate(zip(fem_entities, shells, is_mutable)):
            if not mut:
                n_v = len(shell.pos)
                self._immutable_region0_spans[entity] = slice(imm_v_cursor, imm_v_cursor + n_v)
                imm_v_cursor += n_v
                s_prim = per_shell_surfaces[i_ent]
                imm_tri_count += len(s_prim.triangles_verts_idx)
                imm_edge_count += len(s_prim.edges_verts_idx)
                r0_surface = _concat_surface_primitives(r0_surface, s_prim)
                r0_clean_v_parts.append(np.arange(shell.v_start, shell.v_start + n_v, dtype=np.int64))
                r0_clean_t_parts.append(
                    np.arange(clean_tri_starts[i_ent], clean_tri_starts[i_ent] + len(shell.tris), dtype=np.int64)
                )
                r0_rest_pos_parts.append(shell.pos)

        n_imm_fem_verts = imm_v_cursor
        n_proxy_verts = 0
        if contact_proxies is not None:
            n_proxy_verts = len(contact_proxies.vertices_proxy_idx)
            n_proxy_tris = len(contact_proxies.surface.triangles_verts_idx)
            r0_surface = _concat_surface_primitives(r0_surface, contact_proxies.surface)
            r0_clean_v_parts.append(
                np.arange(self._n_fem_surface_verts, self._n_fem_surface_verts + n_proxy_verts, dtype=np.int64)
            )
            r0_clean_t_parts.append(np.arange(total_fem_tris, total_fem_tris + n_proxy_tris, dtype=np.int64))
            r0_rest_pos_parts.append(contact_proxies.vertices_local_pos)

        r0_part_idx = np.concatenate(
            (
                np.full(n_imm_fem_verts, FEM_PARTITION_IDX, dtype=gs.np_int),
                np.full(n_proxy_verts, PROXY_PARTITION_IDX, dtype=gs.np_int),
            )
        )
        r0_template = RegionSurfaceTemplate(
            surface=r0_surface,
            vertices_partition_idx=r0_part_idx,
            clean_vert_indices=np.concatenate(r0_clean_v_parts) if r0_clean_v_parts else np.zeros(0, dtype=np.int64),
            clean_tri_indices=np.concatenate(r0_clean_t_parts) if r0_clean_t_parts else np.zeros(0, dtype=np.int64),
            rest_pos=np.concatenate(r0_rest_pos_parts, axis=0)
            if r0_rest_pos_parts
            else np.zeros((0, 3), dtype=gs.np_float),
        )

        # Regions 1..R: mutable cloths
        mutable_entities = []
        mutable_entity_topos: list[EntityTopology] = []
        region_templates: list[RegionSurfaceTemplate] = [r0_template]
        for i_ent, (entity, shell, mut) in enumerate(zip(fem_entities, shells, is_mutable)):
            if not mut:
                continue
            s_prim = per_shell_surfaces[i_ent]
            n_v = len(shell.pos)
            n_t = len(shell.tris)
            mutable_entities.append(entity)
            with torch.inference_mode(False), torch.no_grad():
                mutable_entity_topos.append(
                    EntityTopology(
                        n_verts=n_v,
                        n_tris=n_t,
                        tris=torch.as_tensor(s_prim.triangles_verts_idx, dtype=gs.tc_int, device=gs.device),
                        edges=torch.as_tensor(s_prim.edges_verts_idx, dtype=gs.tc_int, device=gs.device),
                        rest_pos=torch.as_tensor(shell.pos, dtype=gs.tc_float, device=gs.device),
                        epoch=0,
                        is_shared=True,
                    )
                )
            tag = 0 if self.options.enable_self_collision else (2 + i_ent)
            region_templates.append(
                RegionSurfaceTemplate(
                    surface=s_prim,
                    vertices_partition_idx=np.full(n_v, FEM_PARTITION_IDX, dtype=gs.np_int),
                    shell_thickness=shell.thickness,
                    contact_thickness=shell.contact_thickness,
                    d_hat=self.options.d_hat,
                    rho=shell.rho,
                    bending=shell.bending,
                    bending_E=shell.bending_E,
                    element_idx=shell.element_idx,
                    body_idx=i_ent,
                    tag=tag,
                    clean_vert_indices=np.arange(shell.v_start, shell.v_start + n_v, dtype=np.int64),
                    clean_tri_indices=np.arange(clean_tri_starts[i_ent], clean_tri_starts[i_ent] + n_t, dtype=np.int64),
                    rest_pos=shell.pos,
                )
            )

        self._region_registry = RegionRegistry(
            self.n_envs_,
            fixed_n_verts=n_imm_fem_verts,
            entities=mutable_entities,
            templates=mutable_entity_topos,
            fixed_n_tris=imm_tri_count,
            fixed_n_edges=imm_edge_count,
        )
        self._fem_cow_state = FEMCowState.from_shells(
            self._region_registry,
            shells,
            is_mutable,
            substep_dt=substep_dt,
            gravity=self._fem_solver.fem_info.gravity,
            constraint_pin_dist=float(qd_to_torch(self._fem_system.nodes_info.constraint_pin_dist, copy=False).item()),
            links_state=self._rigid_solver.dyn_state.links if self._rigid_solver.is_active else None,
        )
        self._cow_contact_system = CowContactSystem(
            n_envs=self.n_envs_,
            substep_dt=substep_dt,
            region_templates=region_templates,
            element_pairs_friction_mu=element_pairs_friction_mu,
            element_pairs_resistance=element_pairs_resistance,
            halfplanes_element_idx=halfplanes_element_idx,
            has_screw_paths=has_moving_proxies,
            adhesion_element_pairs=element_pairs if has_adhesion else None,
        )
        self._fem_cow_handlers = FEMCowHandlers(
            self._fem_cow_state,
            fem_segment_config=self._fem_system.segment_config,
            links_state=self._rigid_solver.dyn_state.links if self._rigid_solver.is_active else None,
            is_combined_dynamic=True,
        )
        self._fem_cow_handlers.build(self._newton_stages)

        self._cow_contact_bridge = CowContactBridge(
            self._cow_contact_system,
            self._contact_system.contact_state,
            self._contact_system.screw_paths,
            n_envs=self.n_envs_,
            n_fem_verts_clean=self._n_fem_surface_verts,
            r0_proxy_vert_start=n_imm_fem_verts,
            n_proxy_verts=n_proxy_verts,
            has_moving_proxies=has_moving_proxies,
            has_halfplanes=len(halfplanes_element_idx) > 0,
            has_adhesion=has_adhesion,
        )
        self._cow_contact_bridge.build(self._newton_stages)

    def _cow_forward_vertices(self) -> None:
        if self._has_mutable_topology and self._cow_contact_bridge is not None:
            kernel_cow_forward_vertices(self._dynamic, self._cow_contact_bridge)

    def _prepare_fem_render_visibility(self, current_active_mask: torch.Tensor) -> None:
        """Install per-entity visibility masks during Phase 2 so Phase 3 updates them in place with zero allocs."""
        if not self._has_mutable_topology or self._region_registry is None:
            return
        fem_rc = self._fem_solver.render_context
        if fem_rc is None:
            return
        with torch.inference_mode(False), torch.no_grad():
            for entity in self._fem_solver.entities:
                fem_rc.set_entity_envs_active(entity, current_active_mask)

    def _sync_fem_render_visibility(
        self,
        *,
        active_mask: torch.Tensor | None = None,
        use_precomputed: bool = False,
    ) -> None:
        if not self._has_mutable_topology or self._region_registry is None:
            return
        fem_rc = self._fem_solver.render_context
        if fem_rc is None:
            return
        with torch.inference_mode(False), torch.no_grad():
            if not use_precomputed:
                mutated = self._region_registry.env_is_mutated
                active_mask = (~mutated).to(dtype=gs.tc_bool, device=gs.device) if bool(mutated.any().item()) else None
            for entity in self._fem_solver.entities:
                fem_rc.set_entity_envs_active(entity, active_mask)

    def _sync_fem_skip_post_coupling(
        self,
        *,
        mutated_mask: torch.Tensor | None = None,
        use_precomputed: bool = False,
    ) -> None:
        if not self._has_mutable_topology or self._region_registry is None:
            return
        # Preserve any genuine external geometry writes before our internal skip-mask update
        self._absorb_external_geometry_mask()
        if not use_precomputed:
            with torch.inference_mode(False), torch.no_grad():
                mutated = self._region_registry.env_is_mutated
                mutated_mask = mutated.to(dtype=gs.tc_bool, device=gs.device) if bool(mutated.any().item()) else None
        self._fem_solver.set_envs_skip_post_coupling(mutated_mask)
        # Consume the StateChange.GEOMETRY event emitted by our own skip-mask write
        if self._fem_geom_tracker is not None:
            self._fem_geom_tracker.pull()

    def _ipc_render_context(self):
        from .render_context import IPCScopedRenderContext

        return self.render_context if isinstance(self.render_context, IPCScopedRenderContext) else None

    def _sync_pending_geometry_before_commit(self) -> None:
        assert self._pending_geometry_mask is not None and self._envs_is_started is not None
        self._absorb_external_geometry_mask()
        unstarted_pending = self._pending_geometry_mask & (~self._envs_is_started)
        if (
            self._has_mutable_topology
            and self._region_registry is not None
            and bool(self._region_registry.env_is_mutated.any().item())
        ):
            mutated_mask = self._region_registry.env_is_mutated.to(dtype=torch.bool, device=gs.device)
            unstarted_pending = unstarted_pending & (~mutated_mask)
        if bool(unstarted_pending.any().item()):
            self._forward_vertices(unstarted_pending)

    def _clear_consumed_precommit_geometry(self, keep_pending_mask: torch.Tensor | None) -> None:
        if keep_pending_mask is not None:
            assert self._pending_geometry_mask is not None
            with torch.inference_mode(False), torch.no_grad():
                self._pending_geometry_mask.logical_and_(keep_pending_mask)

    def _publish_topology_state(
        self,
        *,
        mutated_mask: torch.Tensor | None = None,
        active_mask: torch.Tensor | None = None,
        use_precomputed_masks: bool = False,
        use_staged_render: bool = False,
    ) -> None:
        self._sync_fem_skip_post_coupling(mutated_mask=mutated_mask, use_precomputed=use_precomputed_masks)
        self._sync_fem_render_visibility(active_mask=active_mask, use_precomputed=use_precomputed_masks)
        rc = self._ipc_render_context()
        if rc is not None:
            if use_staged_render:
                rc.commit_staged_meshes()
            else:
                rc.notify_topology_changed()
        self._cow_forward_vertices()

    def _consume_trackers(self) -> None:
        self._unabsorbed_geom_records.clear()
        if self._rigid_geom_tracker is not None:
            self._rigid_geom_tracker.pull()
        if self._fem_geom_tracker is not None:
            self._fem_geom_tracker.pull()

    def _absorb_external_geometry_mask(self) -> None:
        assert self._pending_geometry_mask is not None
        for tracker in (self._rigid_geom_tracker, self._fem_geom_tracker):
            if tracker is None:
                continue
            record = tracker.pull()
            if record is not None and StateChange.GEOMETRY in record.changes:
                self._unabsorbed_geom_records.append(record)
        with torch.inference_mode(False), torch.no_grad():
            while self._unabsorbed_geom_records:
                record = self._unabsorbed_geom_records[-1]
                envs = record.envs
                if envs is None:
                    self._pending_geometry_mask.fill_(True)
                else:
                    self._pending_geometry_mask.logical_or_(envs)
                self._unabsorbed_geom_records.pop()

    def _forward_vertices(self, envs_mask: torch.Tensor) -> None:
        assert self._kinematic_map_handlers is not None
        if self._rigid_solver.is_active:
            self._rigid_solver.changelog.refresh(self._rigid_solver.dyn_state.links.pos)
        kernel_forward_vertices(envs_mask, self._kinematic_map_handlers)

    def find_intersections(self) -> torch.Tensor:
        """Return `(env, edge, triangle)` triplets on `gs.device` where a contact edge intersects a triangle."""
        assert self._contact_system is not None
        cs = self._contact_system
        bp = cs.broad_phase
        intersections = DOPBVHHits(sizes={DOP_HITS: cs.pairs.pt_idx.shape[0]})
        is_complete = False
        n_intersections = 0
        while not is_complete:
            query_tree_config, query_groups_tree_config = bp.take_query_configs()
            kernel_check_intersections(self._dynamic, intersections, cs, query_tree_config, query_groups_tree_config)
            with torch.inference_mode(False), torch.no_grad():
                n_groups_hits, n_hits = (
                    int(qd_to_torch(hits.n_hits, copy=False).item()) for hits in (bp.groups_hits, bp.hits)
                )
                n_truncated = sum(
                    int(qd_to_torch(hits.n_truncated, copy=False).item()) for hits in (bp.groups_hits, bp.hits)
                )
                n_intersections = int(qd_to_torch(intersections.n_hits, copy=False).item())
            is_complete = not bp.grow(n_groups_hits, n_hits, n_sub_pt=0, n_sub_ee=0, n_truncated=n_truncated)
            capacity = intersections.hits_idx.shape[0]
            if n_intersections > capacity:
                is_complete = False
                cs.retire(intersections)
                intersections = DOPBVHHits(sizes={DOP_HITS: cs.grown_capacity(n_intersections, capacity)})
        with torch.inference_mode(False), torch.no_grad():
            triplets = qd_to_torch(intersections.hits_idx, copy=False)[:n_intersections].clone()
        cs.retire(intersections)
        return triplets

    def _check_intersections(self) -> None:
        intersections = self.find_intersections()
        if len(intersections) > 0:
            i_b, i_e, i_t = (int(v) for v in intersections[0].tolist())
            gs.raise_exception(
                f"IPCCoupler detected {len(intersections)} edge-triangle intersection(s) before stepping "
                f"(first in env {i_b}: contact edge {i_e} intersects contact triangle {i_t})."
            )
        if (
            self._has_mutable_topology
            and self._cow_contact_system is not None
            and self._region_registry is not None
            and bool(self._region_registry.env_is_mutated.any().item())
        ):
            cow_intersections = self._cow_contact_system.find_intersections_mutated()
            if len(cow_intersections) > 0:
                i_b, r_e, i_e, r_t, i_t = (int(v) for v in cow_intersections[0].tolist())
                gs.raise_exception(
                    f"IPCCoupler detected {len(cow_intersections)} mutated-env edge-triangle intersection(s) "
                    f"before stepping (first in env {i_b}: region {r_e} edge {i_e} intersects region {r_t} "
                    f"triangle {i_t})."
                )

    def _ensure_rows_capacity(self) -> None:
        assert (
            self._newton_state is not None
            and self._newton_rows is not None
            and self._newton_stages is not None
            and self._contact_system is not None
        )
        with torch.inference_mode(False), torch.no_grad():
            n_rows_needed = int(qd_to_torch(self._newton_state.loops.n_rows_needed, copy=False).item())
            n_triplets_needed = int(qd_to_torch(self._newton_state.loops.n_triplets_needed, copy=False).item())
        self._newton_rows = grow_newton_rows(
            n_rows_needed,
            n_triplets_needed,
            len(self._newton_stages.dofs.items),
            self.n_envs_ * self._newton_state.static_bin.blocks_idx.shape[0],
            self._newton_rows,
            self._newton_rows_retired,
        )
        self._contact_system.grow_blocks()
        if self._cow_contact_system is not None:
            self._cow_contact_system.ensure_proxy_blocks_capacity()
        kernel_clear_newton_status(int(NEWTON_STATUS.ROWS_OVERFLOW), self._newton_state.loops)

    def _search_with_growth(self, *, is_swept: bool) -> int:
        assert self._newton_state is not None and self._contact_system is not None
        status_tensor = self._newton_state.loops.status
        any_mutated = (
            self._has_mutable_topology
            and self._region_registry is not None
            and bool(self._region_registry.env_is_mutated.any().item())
        )
        if is_swept and any_mutated and self._cow_contact_bridge is not None:
            kernel_cow_sync_proxy_sweeps(self._dynamic, self._cow_contact_bridge)
        while True:
            query_tree_config, query_groups_tree_config = self._contact_system.broad_phase.take_query_configs()
            kernel_contact_search(
                self._dynamic,
                status_tensor,
                self._contact_system,
                query_tree_config,
                query_groups_tree_config,
                is_swept,
            )
            if any_mutated and self._cow_contact_system is not None:
                kernel_cow_contact_search(
                    self._cow_contact_system.dynamic,
                    status_tensor,
                    self._cow_contact_system,
                    is_swept,
                )
            with torch.inference_mode(False), torch.no_grad():
                status = int(qd_to_torch(status_tensor, copy=False).item())
            if (status & (NEWTON_STATUS.SEARCH_OVERFLOW | NEWTON_STATUS.TRUNCATED)) == 0:
                return status
            self._contact_system.grow_search()
            if any_mutated and self._cow_contact_system is not None:
                self._cow_contact_system.grow_search()
            kernel_clear_newton_status(
                int(NEWTON_STATUS.SEARCH_OVERFLOW | NEWTON_STATUS.TRUNCATED), self._newton_state.loops
            )

    def preprocess(self, i_substep: int) -> None:
        if not self._is_active:
            return
        assert self._envs_is_started is not None and self._pending_geometry_mask is not None
        self._absorb_external_geometry_mask()
        if bool(self._pending_geometry_mask.any().item()):
            if bool((self._pending_geometry_mask & self._envs_is_started).any().item()):
                gs.raise_exception(
                    "IPCCoupler prohibits external position/geometry changes after stepping has started. "
                    "Drive bodies via forces or control targets, or call scene.reset() first."
                )
            if (
                self._has_mutable_topology
                and self._region_registry is not None
                and bool(self._region_registry.env_is_mutated.any().item())
            ):
                mutated_mask = self._region_registry.env_is_mutated.to(dtype=torch.bool, device=gs.device)
                if bool((self._pending_geometry_mask & mutated_mask).any().item()):
                    gs.raise_exception(
                        "IPCCoupler prohibits external geometry setters on environments with mutated topology. "
                        "Use coupler.topo or call scene.reset() first."
                    )
            self._forward_vertices(self._pending_geometry_mask)
            self._check_intersections()
            self._pending_geometry_mask.zero_()
        self._envs_is_started.fill_(True)

    def couple(self, i_substep: int) -> None:
        if not self._is_active:
            return
        assert (
            self._contact_system is not None
            and self._newton_stages is not None
            and self._predict_handlers is not None
            and self._kinematic_map_handlers is not None
            and self._newton_state is not None
            and self._newton_rows is not None
            and self._errno_data is not None
        )
        errno = self._errno_data.errno
        loops = self._newton_state.loops
        stages = self._newton_stages

        # 1. Free prediction, contact surface publishing, and start-of-substep unswept contact search
        kernel_predict(loops, self._predict_handlers, self._kinematic_map_handlers)
        if (
            self._has_mutable_topology
            and self._fem_cow_handlers is not None
            and self._cow_contact_bridge is not None
            and self._region_registry is not None
            and bool(self._region_registry.env_is_mutated.any().item())
        ):
            kernel_cow_predict_and_forward(self._dynamic, self._fem_cow_handlers, self._cow_contact_bridge)
        self._search_with_growth(is_swept=False)
        self._contact_system.ensure_lagged_capacity()
        if self._cow_contact_system is not None:
            self._cow_contact_system.ensure_lagged_capacity()

        # 2. Initialize Newton solve state and starting per-env energies
        kernel_init_newton_solve(
            self._newton_rows,
            self._newton_state,
            self._dynamic,
            stages.dofs,
            stages.sorted_assembles,
            stages.energies,
            stages.terms,
            errno,
        )
        with torch.inference_mode(False), torch.no_grad():
            status = int(qd_to_torch(loops.status, copy=False).item())
        if status & NEWTON_STATUS.ROWS_OVERFLOW:
            self._ensure_rows_capacity()

        # 3. Unified Newton-PCG-CCD-LineSearch loop
        while status & NEWTON_STATUS.RUNNING:
            kernel_compute_newton_direction(
                self._newton_rows,
                self._newton_state,
                self._dynamic,
                stages.dofs,
                stages.assembles,
                stages.sorted_assembles,
                stages.energies,
                stages.terms,
                stages.kkt,
                stages.krylov_blocks,
                stages.line_search,
                errno,
            )
            self._search_with_growth(is_swept=True)
            kernel_line_search(
                self._newton_rows,
                self._newton_state,
                self._dynamic,
                stages.dofs,
                stages.sorted_assembles,
                stages.energies,
                stages.step_filters,
                stages.line_search,
                errno,
            )
            with torch.inference_mode(False), torch.no_grad():
                status = int(qd_to_torch(loops.status, copy=False).item())
            # A finished solve assembles nothing more, so the lists its last swept search found need no rows
            if status & NEWTON_STATUS.RUNNING and status & NEWTON_STATUS.ROWS_OVERFLOW:
                self._ensure_rows_capacity()

        # 4. Commit solved substep state
        kernel_commit_newton_solve(self._newton_state, self._dynamic, stages.dofs, stages.state_evolutions, errno)
        if self._contact_model.has_adhesion:
            while self._contact_model.grow():
                kernel_evolve_contact(self._dynamic, self._newton_state.envs, self._contact_system, errno)
        any_mutated = (
            self._has_mutable_topology
            and self._region_registry is not None
            and bool(self._region_registry.env_is_mutated.any().item())
        )
        if (
            any_mutated
            and self._cow_contact_system is not None
            and self._cow_contact_system.contact_config.has_adhesion
            and self._cow_contact_system.adhesion_model is not None
        ):
            while self._cow_contact_system.adhesion_model.grow():
                kernel_cow_evolve(
                    self._cow_contact_system.dynamic,
                    self._newton_state.envs,
                    errno,
                    self._cow_contact_system,
                )
        if any_mutated:
            rc = self._ipc_render_context()
            if rc is not None:
                rc.refresh_positions()
        if status & NEWTON_STATUS.FAILED_ITERATIONS:
            gs.logger.debug("IPCCoupler Newton solve reached max_iterations without full convergence.")

    def reset(self, envs_idx=None) -> None:
        if not self._is_active:
            return
        assert self._envs_is_started is not None and self._pending_geometry_mask is not None
        self._absorb_external_geometry_mask()
        reset_mask = indices_to_mask(envs_idx)
        assign_indexed_tensor(self._envs_is_started, reset_mask, False)
        assign_indexed_tensor(self._pending_geometry_mask, reset_mask, False)
        sync_mask = torch.zeros((self.n_envs_,), dtype=torch.bool, device=gs.device)
        assign_indexed_tensor(sync_mask, reset_mask, True)
        self._forward_vertices(sync_mask)
        if self._contact_model.has_adhesion:
            self._contact_model.clear_envs(sync_mask)
        if (
            self._has_mutable_topology
            and self._fem_cow_state is not None
            and self._cow_contact_system is not None
            and self._region_registry is not None
        ):
            with torch.inference_mode(False), torch.no_grad():
                reset_envs = torch.nonzero(sync_mask, as_tuple=False).reshape(-1)
            if int(reset_envs.numel()) > 0:
                self._fem_cow_state.reset_envs(reset_envs)
                self._cow_contact_system.reset_envs(reset_envs)
                self._region_registry.reset_envs(reset_envs)
            self._publish_topology_state()

    def destroy(self) -> None:
        super().destroy()
        if not self._is_active or self._is_dynamic_destroyed:
            return
        self._is_dynamic_destroyed = True
        if self._fem_cow_state is not None:
            self._fem_cow_state.destroy()
        if self._cow_contact_system is not None:
            self._cow_contact_system.destroy()
        if self._contact_system is not None:
            self._contact_system.destroy()
        if self._newton_rows is not None:
            destroy_newton_rows(self._newton_rows, self._newton_rows_retired)
            self._newton_rows = None

    @property
    def data(self) -> Iterator[DataItem | ConfigItem]:
        if not self._is_active:
            return
        # A build interrupted by an error leaves the later systems unbuilt, and their data unallocated
        if self._errno_data is not None:
            yield from iter_data(self, "_errno_data")
        if self._newton_state is not None:
            yield from iter_data(self, "_newton_state")
        if self._fem_system is not None:
            yield from self._fem_system.iter_fixed_data()
        for term in self._fem_terms:
            yield from term.iter_fixed_data()
        if self._rigid_solver_adapter is not None:
            yield from self._rigid_solver_adapter.iter_fixed_data()
        if self._rigid_contact_proxy_system is not None:
            yield from self._rigid_contact_proxy_system.iter_fixed_data()
        if self._contact_system is not None:
            yield from self._contact_system.iter_fixed_data()
        if self._region_registry is not None:
            yield from iter_data(self._region_registry, "envs_state")
        if self._cow_contact_system is not None:
            yield from self._cow_contact_system.iter_fixed_data()
