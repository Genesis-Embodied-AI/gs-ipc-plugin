"""Incremental Potential Contact (IPC) coupler between FEM shells/solids and rigid bodies."""

from collections.abc import Iterator
from typing import TYPE_CHECKING

import numpy as np
import torch

import quadrants as qd

import genesis as gs
from genesis.engine.couplers import Coupler
from genesis.engine.solvers import FEM_STAGE, RIGID_STAGE, FEMSolver, RigidSolver
from genesis.engine.state_change import StateChange, Tracker
from genesis.utils.data import ENVS, ConfigItem, Data, DataItem, DataKind, field, iter_data
from genesis.utils.misc import (
    assign_indexed_tensor,
    indices_to_mask,
    qd_to_numpy,
    tensor_to_array,
)
from gs_ipc.contact import ContactRow, ContactTabular
from gs_ipc.ipc.dop_bvh import DOP_HITS, DOPBVHHits
from gs_ipc.materials import IPCCloth, IPCElastic, IPCRigid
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
    grow_newton_rows,
)
from gs_ipc.options import IPCCouplerOptions
from gs_ipc.utils import HandlerGroup

from .contact_model import IPCContactModel, RCCAdhesiveContactModel
from .contact_system import ContactSystem, SurfacePrimitives
from .fem_system import (
    FEMShell,
    FEMSystem,
    FEMTet,
    build_fem_contact_surface,
    build_fem_shell_rest,
    build_fem_tet_rest,
)
from .fem_terms import (
    BaraffWitkinMembrane,
    DihedralBending,
    FEMInertia,
    QuadraticBending,
    StableNeoHookean3D,
    StVKMembrane,
)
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
        self._fem_terms: list[
            BaraffWitkinMembrane | StVKMembrane | QuadraticBending | DihedralBending | StableNeoHookean3D
        ] = []
        self._rigid_solver_adapter: RigidSolverAdapter | None = None
        self._rigid_contact_proxy_system: RigidContactProxySystem | None = None
        self._contact_system: ContactSystem | None = None
        self._contact_model: IPCContactModel | None = None
        self._newton_stages: NewtonStages | None = None
        self._predict_handlers: PredictHandlers | None = None
        self._kinematic_map_handlers: KinematicMapHandlers | None = None

        self._envs_is_started: torch.Tensor | None = None
        self._pending_geometry_mask: torch.Tensor | None = None
        self._rigid_geom_tracker: Tracker | None = None
        self._fem_geom_tracker: Tracker | None = None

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
                    model = material.model
                    shear_modulus = material.E / 2.0 if material.shear_modulus is None else material.shear_modulus
                    bending = material.bending
                    bending_E = material.E if material.bending_E is None else material.bending_E
                    strain_limit_multiplier = material.strain_limit_multiplier
                    contact_thickness = (
                        material.thickness if material.contact_thickness is None else material.contact_thickness
                    )
                else:
                    if not (-1.0 < material.nu < 0.5):
                        gs.raise_exception(
                            f"IPCCoupler requires FEM.Cloth Poisson's ratio 'nu' in (-1, 0.5), got {material.nu}."
                        )
                    model = "stvk"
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
                        model=model,
                        E=material.E,
                        nu=material.nu,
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
        surface, surface_node_idx = build_fem_contact_surface(shells, tets, self.options)
        n_fem_surface_verts = len(surface_node_idx)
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
                (BaraffWitkinMembrane, len(shell_rest.bw_triangles_verts_idx)),
                (StVKMembrane, len(shell_rest.stvk_triangles_verts_idx)),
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
        self._is_built = True

    def _consume_trackers(self) -> None:
        if self._rigid_geom_tracker is not None:
            self._rigid_geom_tracker.pull()
        if self._fem_geom_tracker is not None:
            self._fem_geom_tracker.pull()

    def _pull_external_geometry_mask(self) -> torch.Tensor | None:
        mask: torch.Tensor | None = None
        all_envs = False
        for tracker in (self._rigid_geom_tracker, self._fem_geom_tracker):
            if tracker is None:
                continue
            record = tracker.pull()
            if record is None or StateChange.GEOMETRY not in record.changes:
                continue
            if record.envs is None:
                all_envs = True
            elif not all_envs:
                mask = record.envs.clone() if mask is None else (mask | record.envs)
        if all_envs:
            return torch.ones((self.n_envs_,), dtype=torch.bool, device=gs.device)
        return mask

    def _forward_vertices(self, envs_mask: torch.Tensor) -> None:
        assert self._kinematic_map_handlers is not None
        kernel_forward_vertices(envs_mask, self._kinematic_map_handlers)

    def find_intersections(self) -> np.ndarray:
        """Return `(env, edge, triangle)` triplets where a contact edge intersects a triangle."""
        assert self._contact_system is not None
        cs = self._contact_system
        bp = cs.broad_phase
        intersections = DOPBVHHits(sizes={DOP_HITS: cs.pairs.pt_idx.shape[0]})
        is_complete = False
        n_intersections = 0
        while not is_complete:
            query_tree_config, query_groups_tree_config = bp.take_query_configs()
            kernel_check_intersections(cs.dynamic, intersections, cs, query_tree_config, query_groups_tree_config)
            n_groups_hits, n_hits = (int(qd_to_numpy(hits.n_hits)) for hits in (bp.groups_hits, bp.hits))
            n_truncated = sum(int(qd_to_numpy(hits.n_truncated)) for hits in (bp.groups_hits, bp.hits))
            is_complete = not bp.grow(n_groups_hits, n_hits, n_sub_pt=0, n_sub_ee=0, n_truncated=n_truncated)
            n_intersections = int(qd_to_numpy(intersections.n_hits))
            capacity = intersections.hits_idx.shape[0]
            if n_intersections > capacity:
                is_complete = False
                cs.retire(intersections)
                intersections = DOPBVHHits(sizes={DOP_HITS: cs.grown_capacity(n_intersections, capacity)})
        triplets = qd_to_numpy(intersections.hits_idx, copy=True)[:n_intersections]
        cs.retire(intersections)
        return triplets

    def _check_intersections(self) -> None:
        intersections = self.find_intersections()
        if len(intersections) > 0:
            i_b, i_e, i_t = (int(v) for v in intersections[0])
            gs.raise_exception(
                f"IPCCoupler detected {len(intersections)} edge-triangle intersection(s) before stepping "
                f"(first in env {i_b}: contact edge {i_e} intersects contact triangle {i_t})."
            )

    def _ensure_rows_capacity(self) -> None:
        assert (
            self._newton_state is not None
            and self._newton_rows is not None
            and self._newton_stages is not None
            and self._contact_system is not None
        )
        n_rows_needed = int(qd_to_numpy(self._newton_state.loops.n_rows_needed))
        n_triplets_needed = int(qd_to_numpy(self._newton_state.loops.n_triplets_needed))
        self._newton_rows = grow_newton_rows(
            n_rows_needed,
            n_triplets_needed,
            len(self._newton_stages.dofs.items),
            self.n_envs_ * self._newton_state.static_bin.blocks_idx.shape[0],
            self._newton_rows,
            self._newton_rows_retired,
        )
        self._contact_system.grow_blocks()
        kernel_clear_newton_status(int(NEWTON_STATUS.ROWS_OVERFLOW), self._newton_state.loops)

    def _search_with_growth(self, *, is_swept: bool) -> int:
        assert self._newton_state is not None and self._contact_system is not None
        status_tensor = self._newton_state.loops.status
        while True:
            query_tree_config, query_groups_tree_config = self._contact_system.broad_phase.take_query_configs()
            kernel_contact_search(
                self._contact_system.dynamic,
                status_tensor,
                self._contact_system,
                query_tree_config,
                query_groups_tree_config,
                is_swept,
            )
            status = int(qd_to_numpy(status_tensor))
            if (status & (NEWTON_STATUS.SEARCH_OVERFLOW | NEWTON_STATUS.TRUNCATED)) == 0:
                return status
            self._contact_system.grow_search()
            kernel_clear_newton_status(
                int(NEWTON_STATUS.SEARCH_OVERFLOW | NEWTON_STATUS.TRUNCATED), self._newton_state.loops
            )

    def preprocess(self, i_substep: int) -> None:
        if not self._is_active:
            return
        assert self._envs_is_started is not None and self._pending_geometry_mask is not None
        pulled_mask = self._pull_external_geometry_mask()
        if pulled_mask is not None:
            self._pending_geometry_mask |= pulled_mask
        if self._pending_geometry_mask.any():
            if (self._pending_geometry_mask & self._envs_is_started).any():
                gs.raise_exception(
                    "IPCCoupler prohibits external position/geometry changes after stepping has started. "
                    "Drive bodies via forces or control targets, or call scene.reset() first."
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
        self._search_with_growth(is_swept=False)
        self._contact_system.ensure_lagged_capacity()

        # 2. Initialize Newton solve state and starting per-env energies
        kernel_init_newton_solve(
            self._newton_rows,
            self._newton_state,
            self._contact_system.dynamic,
            stages.dofs,
            stages.sorted_assembles,
            stages.energies,
            stages.terms,
            errno,
        )
        status = int(qd_to_numpy(loops.status))
        if status & NEWTON_STATUS.ROWS_OVERFLOW:
            self._ensure_rows_capacity()

        # 3. Unified Newton-PCG-CCD-LineSearch loop
        while status & NEWTON_STATUS.RUNNING:
            kernel_compute_newton_direction(
                self._newton_rows,
                self._newton_state,
                self._contact_system.dynamic,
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
                self._contact_system.dynamic,
                stages.dofs,
                stages.sorted_assembles,
                stages.energies,
                stages.step_filters,
                stages.line_search,
                errno,
            )
            status = int(qd_to_numpy(loops.status))
            # A finished solve assembles nothing more, so the lists its last swept search found need no rows
            if status & NEWTON_STATUS.RUNNING and status & NEWTON_STATUS.ROWS_OVERFLOW:
                self._ensure_rows_capacity()

        # 4. Commit solved substep state
        kernel_commit_newton_solve(
            self._newton_state, self._contact_system.dynamic, stages.dofs, stages.state_evolutions, errno
        )
        if self._contact_model.has_adhesion:
            while self._contact_model.grow():
                kernel_evolve_contact(
                    self._contact_system.dynamic, self._newton_state.envs, self._contact_system, errno
                )
        if status & NEWTON_STATUS.FAILED_ITERATIONS:
            gs.logger.debug("IPCCoupler Newton solve reached max_iterations without full convergence.")

    def reset(self, envs_idx=None) -> None:
        if not self._is_active:
            return
        assert self._envs_is_started is not None and self._pending_geometry_mask is not None
        pulled_mask = self._pull_external_geometry_mask()
        if pulled_mask is not None:
            self._pending_geometry_mask |= pulled_mask
        reset_mask = indices_to_mask(envs_idx)
        assign_indexed_tensor(self._envs_is_started, reset_mask, False)
        assign_indexed_tensor(self._pending_geometry_mask, reset_mask, False)
        sync_mask = torch.zeros((self.n_envs_,), dtype=torch.bool, device=gs.device)
        assign_indexed_tensor(sync_mask, reset_mask, True)
        self._forward_vertices(sync_mask)
        if self._contact_model.has_adhesion:
            self._contact_model.clear_envs(sync_mask)

    def destroy(self) -> None:
        super().destroy()
        if not self._is_active or self._is_dynamic_destroyed:
            return
        self._is_dynamic_destroyed = True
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
