"""Region-aware copy-on-write (CoW) IPC contact surface, dual-tree EF broad phase, assembly, and CCD.

Serves environments whose cloth topology has mutated (`PerEnvCoW`), keeping untouched regions shared with zero copy
and isolating mutated-environment dynamic state in `CowColumn` pools:
- Region 0: immutable prefix (rigid contact proxies and immutable cloths).
- Regions 1..R-1: mutable cloth entities.

All contact geometry, barrier, friction, adhesion, CCD, and intersection primitives are reused verbatim from
`gs_ipc.ipc.*`, `contact_model.py`, and `contact_system.py`.
"""

import math
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass

import torch

import quadrants as qd

import genesis as gs
from genesis.utils.data import Config, ConfigItem, Data, DataItem, DataKind, Size, field, iter_data, iter_state_arrays
from genesis.utils.misc import qd_destroy_data, qd_from_torch, qd_isfinite, qd_to_torch
from gs_ipc.contact import ContactPair
from gs_ipc.ipc.adhesion import func_vertex_normal
from gs_ipc.ipc.barrier import func_barrier, func_barrier_normal_force, func_point_halfplane_barrier_gradient_hessian
from gs_ipc.ipc.ccd import (
    func_candidate_reach,
    func_directional_ccd,
    func_is_point_halfplane_in_reach,
    func_point_halfplane_ccd,
    func_screw_ccd,
)
from gs_ipc.ipc.dop_bvh import func_dop_add_point, func_dop_empty, func_dop_expand
from gs_ipc.ipc.friction import (
    func_friction_energy,
    func_friction_gradient_hessian,
    func_point_halfplane_friction_frame,
)
from gs_ipc.ipc.intersection import func_is_edge_triangle_intersecting
from gs_ipc.ipc.region_bvh import (
    REGION_GAP_COMBINE,
    REGION_HITS,
    REGION_TREES,
    RegionBVH,
    RegionBVHDynamic,
    RegionBVHHits,
    RegionBVHLeaves,
    func_build_region_bvh,
    func_query_dual_tree,
    func_refit_region_bvh,
    kernel_build_region_bvh,
    kernel_query_region_bvh,
)
from gs_ipc.numerics.bcoo import func_add_by_key, func_write_triplet
from gs_ipc.numerics.newton import NEWTON_ERROR_CODE, NEWTON_STATUS, NewtonEnvsState
from gs_ipc.numerics.newton_rows import NewtonRowsState, func_add_vec3
from gs_ipc.topo.storage import (
    CowColumn,
    CowColumnDynamic,
    RangeWorkSchedule,
    RangeWorkScheduleState,
    func_cow_slice,
    func_cow_slot,
    func_resolve_work_item,
)
from gs_ipc.topo.transform import DerivedShellRegion, ValidatedTransform, apply_coo_spmv, derive_shell_region

from .adhesion_cow import (
    COW_ADHESION_SLOTS,
    MAX_ADHESION_ENVS,
    MAX_ADHESION_LOCAL_TRIS,
    MAX_ADHESION_LOCAL_VERTS,
    MAX_ADHESION_REGIONS,
    CowAdhesionDynamic,
    CowAdhesionModel,
    CowAdhesionSlots,
    CowAdhesionStatus,
    extract_clean_entries,
    kernel_init_cow_adhesion_slots,
)
from .contact_model import AdhesionInfo, AdhesionSlots, func_flagged_friction_frame, func_pair_barrier
from .contact_system import (
    CONTACT_ELEMENTS,
    HALFPLANES_LABEL,
    INIT_PAIR_CAPACITY_PER_ENV,
    PAIR_GROW_FACTOR,
    ContactState,
    ElementPairsInfo,
    SurfacePrimitives,
    func_flagged_distance_sq,
    func_split_stencil,
)

COW_PT_PAIRS = Size("cow_pt_pairs")
COW_EE_PAIRS = Size("cow_ee_pairs")
COW_PROXY_BLOCKS = Size("cow_proxy_blocks")
COW_PARTITIONS = Size("cow_partitions")
COW_HALFPLANES = Size("cow_halfplanes")

# Partition conventions matching ContactSystem / FEMSystem / RigidContactProxySystem
FEM_PARTITION_IDX = 0
PROXY_PARTITION_IDX = 1


def _to_device_tensor(data, dtype: torch.dtype, *, clone: bool = False) -> torch.Tensor:
    """Convert `data` to a contiguous non-inference `torch.Tensor` on `gs.device` with `dtype`."""
    with torch.inference_mode(False), torch.no_grad():
        if isinstance(data, torch.Tensor):
            if data.is_inference():
                out = torch.empty(data.shape, dtype=dtype, device=gs.device)
                out.copy_(data)
                return out
            out = data.to(device=gs.device, dtype=dtype).contiguous()
            return out.clone() if clone else out
        out = torch.as_tensor(data, dtype=dtype, device=gs.device).contiguous()
        return out.clone() if clone else out


def compute_ef_ownership(
    n_verts: int, edges_verts_idx: torch.Tensor, triangles_verts_idx: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute unique edge->vertex and triangle->edge ownership tensors on `gs.device` for a region surface.

    Every vertex is owned by its lowest-index incident edge and every edge by its lowest-index incident triangle,
    matching `derive_shell_region` and `get_ef_topology`.
    """
    with torch.inference_mode(False), torch.no_grad():
        e_t = _to_device_tensor(edges_verts_idx, gs.tc_int)
        t_t = _to_device_tensor(triangles_verts_idx, gs.tc_int)
        n_edges = int(e_t.shape[0])
        n_tris = int(t_t.shape[0])
        if n_verts == 0 or n_edges == 0 or n_tris == 0:
            return (
                torch.zeros((n_edges, 2), dtype=gs.tc_int, device=gs.device),
                torch.zeros((n_tris, 3), dtype=gs.tc_int, device=gs.device),
            )

        edge_ids_i64 = torch.arange(n_edges, dtype=torch.int64, device=gs.device)
        e_i64 = e_t.to(dtype=torch.int64)
        verts_owner = torch.full((n_verts,), n_edges, dtype=torch.int64, device=gs.device)
        verts_owner.scatter_reduce_(
            0,
            e_i64.reshape(-1),
            edge_ids_i64[:, None].expand(-1, 2).reshape(-1),
            reduce="amin",
            include_self=True,
        )
        if bool((verts_owner == n_edges).any().item()):
            gs.raise_exception("CowContactSystem requires every contact vertex to belong to an edge.")
        edges_owned_verts_idx = torch.where(
            verts_owner[e_i64] == edge_ids_i64[:, None],
            e_t,
            torch.full_like(e_t, -1),
        )

        e0 = torch.minimum(e_t[:, 0], e_t[:, 1]).to(dtype=torch.int64)
        e1 = torch.maximum(e_t[:, 0], e_t[:, 1]).to(dtype=torch.int64)
        edges_key = (e0 << 32) | e1
        edges_order = torch.argsort(edges_key)
        edges_key_sorted = edges_key[edges_order]

        s_a = torch.stack((t_t[:, 0], t_t[:, 1], t_t[:, 2]), dim=1)
        s_b = torch.stack((t_t[:, 1], t_t[:, 2], t_t[:, 0]), dim=1)
        s0 = torch.minimum(s_a, s_b).to(dtype=torch.int64)
        s1 = torch.maximum(s_a, s_b).to(dtype=torch.int64)
        sides_key = (s0 << 32) | s1
        pos = torch.searchsorted(edges_key_sorted, sides_key.reshape(-1)).reshape(n_tris, 3)
        triangles_edges = edges_order[pos]
        assert bool((edges_key[triangles_edges] == sides_key).all().item())

        tri_ids_i64 = torch.arange(n_tris, dtype=torch.int64, device=gs.device)
        edges_owner = torch.full((n_edges,), n_tris, dtype=torch.int64, device=gs.device)
        edges_owner.scatter_reduce_(
            0,
            triangles_edges.reshape(-1),
            tri_ids_i64[:, None].expand(-1, 3).reshape(-1),
            reduce="amin",
            include_self=True,
        )
        if bool((edges_owner == n_tris).any().item()):
            gs.raise_exception("CowContactSystem requires every contact edge to belong to a triangle.")
        triangles_owned_edges_idx = torch.where(
            edges_owner[triangles_edges] == tri_ids_i64[:, None],
            triangles_edges.to(dtype=gs.tc_int),
            torch.full((n_tris, 3), -1, dtype=gs.tc_int, device=gs.device),
        )
        return edges_owned_verts_idx.contiguous(), triangles_owned_edges_idx.contiguous()


def _empty_derived_shell_region() -> DerivedShellRegion:
    with torch.inference_mode(False), torch.no_grad():
        return DerivedShellRegion(
            vertices_mass=torch.empty((0,), dtype=gs.tc_float, device=gs.device),
            vertices_area_weight=torch.empty((0,), dtype=gs.tc_float, device=gs.device),
            edges_verts_idx=torch.empty((0, 2), dtype=gs.tc_int, device=gs.device),
            edges_area_weight=torch.empty((0,), dtype=gs.tc_float, device=gs.device),
            edges_rest_length_sq=torch.empty((0,), dtype=gs.tc_float, device=gs.device),
            edges_owned_verts_idx=torch.empty((0, 2), dtype=gs.tc_int, device=gs.device),
            triangles_verts_idx=torch.empty((0, 3), dtype=gs.tc_int, device=gs.device),
            triangles_rest_inv=torch.empty((0, 2, 2), dtype=gs.tc_float, device=gs.device),
            triangles_volume=torch.empty((0,), dtype=gs.tc_float, device=gs.device),
            triangles_area_weight=torch.empty((0,), dtype=gs.tc_float, device=gs.device),
            triangles_owned_edges_idx=torch.empty((0, 3), dtype=gs.tc_int, device=gs.device),
            quadratic_hinges_verts_idx=torch.empty((0, 4), dtype=gs.tc_int, device=gs.device),
            quadratic_hinges_bending_form=torch.empty((0, 4, 4), dtype=gs.tc_float, device=gs.device),
            quadratic_hinges_stiffness=torch.empty((0,), dtype=gs.tc_float, device=gs.device),
            dihedral_hinges_verts_idx=torch.empty((0, 4), dtype=gs.tc_int, device=gs.device),
            dihedral_hinges_rest_angle=torch.empty((0,), dtype=gs.tc_float, device=gs.device),
            dihedral_hinges_weight=torch.empty((0,), dtype=gs.tc_float, device=gs.device),
            dihedral_hinges_stiffness=torch.empty((0,), dtype=gs.tc_float, device=gs.device),
        )


@dataclass(frozen=True)
class RegionSurfaceTemplate:
    """Initial shared template surface primitives and shell defaults for one topology region.

    Region 0 holds immutable geometry (rigid proxies and immutable cloths); regions 1..R-1 hold mutable cloths.
    """

    surface: SurfacePrimitives
    vertices_partition_idx: torch.Tensor
    edges_owned_verts_idx: torch.Tensor | None = None
    triangles_owned_edges_idx: torch.Tensor | None = None
    # Mutable cloth derivation parameters (regions >= 1)
    shell_thickness: float = 0.0
    contact_thickness: float = 0.0
    d_hat: float = 1e-3
    rho: float = 0.0
    bending: str | None = None
    bending_E: float = 0.0
    element_idx: int = 0
    body_idx: int = 0
    tag: int = 0
    # Optional mapping into the global clean ContactSystem arrays (for Clean -> Mutated seeding)
    clean_vert_indices: torch.Tensor | None = None
    clean_tri_indices: torch.Tensor | None = None
    rest_pos: torch.Tensor | None = None


class CowContactConfig(Config):
    """Compile-time flags of CoW contact broad phase, energy, assembly, and CCD."""

    has_halfplanes: bool
    has_screw_paths: bool
    has_adhesion: bool
    has_sticky_normals: bool


class CowContactInfo(Data, kind=DataKind.CONSTANT):
    """Scalar contact parameters, halfplane elements, partition motion flags, and tabular element pairs."""

    halfplanes_element_idx: qd.Tensor = field(int, shape=(COW_HALFPLANES,), labels=HALFPLANES_LABEL)
    n_halfplanes: qd.Tensor = field(int, shape=())
    partitions_is_screw_path: qd.Tensor = field(bool, shape=(COW_PARTITIONS,))
    substep_dt: qd.Tensor = field(float, shape=())
    friction_eps_v: qd.Tensor = field(float, shape=())
    ccd_eta: qd.Tensor = field(float, shape=())
    ccd_max_iterations: qd.Tensor = field(int, shape=())
    hessian_clamp_ratio: qd.Tensor = field(float, shape=())
    mollifier_ratio: qd.Tensor = field(float, shape=())
    projection_rank_tolerance: qd.Tensor = field(float, shape=())
    projection_eigen_tolerance: qd.Tensor = field(float, shape=())
    projection_max_sweeps: qd.Tensor = field(int, shape=())
    ee_parallel_tolerance: qd.Tensor = field(float, shape=())
    friction_parallel_ratio: qd.Tensor = field(float, shape=())
    intersection_tolerance: qd.Tensor = field(float, shape=())
    kappa_gap_ratio: qd.Tensor = field(float, shape=())
    kappa_grow: qd.Tensor = field(float, shape=())
    kappa_max_scale: qd.Tensor = field(float, shape=())
    kappa_calm_time: qd.Tensor = field(float, shape=())
    kappa_relax_time: qd.Tensor = field(float, shape=())
    kappa_hysteresis: qd.Tensor = field(float, shape=())
    min_gap_unrecorded: qd.Tensor = field(float, shape=())
    normal_norm_ratio_min: qd.Tensor = field(float, shape=())
    element_pairs: ElementPairsInfo


class CowContactPairs(Data, kind=DataKind.SCRATCH):
    """Canonical mutated-env candidate PT and EE pairs.

    `pt_idx`: `(env, r_p, local_v, r_t, local_t)`
    `ee_idx`: `(env, r_a, local_e_a, r_b, local_e_b)`
    `summary`: `(n_bvh_hits, n_bvh_truncated, n_bvh_frontier_max, n_pt, n_ee)`
    """

    pt_idx: qd.Tensor = field((int, 5), shape=(COW_PT_PAIRS,), ndarray=True)
    pt_flag: qd.Tensor = field(int, shape=(COW_PT_PAIRS,), ndarray=True)
    ee_idx: qd.Tensor = field((int, 5), shape=(COW_EE_PAIRS,), ndarray=True)
    ee_flag: qd.Tensor = field(int, shape=(COW_EE_PAIRS,), ndarray=True)
    n_pairs: qd.Tensor = field(int, shape=(2,), ndarray=True)
    summary: qd.Tensor = field(int, shape=(5,), ndarray=True)


class CowLaggedPairs(Data, kind=DataKind.SCRATCH):
    """Lagged PT and EE friction/adhesion pairs frozen at the start of a substep for mutated environments."""

    pt_idx: qd.Tensor = field((int, 5), shape=(COW_PT_PAIRS,), ndarray=True)
    pt_flag: qd.Tensor = field(int, shape=(COW_PT_PAIRS,), ndarray=True)
    pt_normal_force: qd.Tensor = field(float, shape=(COW_PT_PAIRS,), ndarray=True)
    pt_beta: qd.Tensor = field(float, shape=(COW_PT_PAIRS,), ndarray=True)
    ee_idx: qd.Tensor = field((int, 5), shape=(COW_EE_PAIRS,), ndarray=True)
    ee_flag: qd.Tensor = field(int, shape=(COW_EE_PAIRS,), ndarray=True)
    ee_normal_force: qd.Tensor = field(float, shape=(COW_EE_PAIRS,), ndarray=True)
    n_pairs: qd.Tensor = field(int, shape=(2,), ndarray=True)


class CowProxyBlocks(Data, kind=DataKind.SCRATCH):
    """Proxy-involved 3x3 vertex-space Hessian blocks and FEM triplet count written by `func_assemble_to_rows`.

    Each entry `entry_idx[k] = (env, r_a, local_v_a, r_b, local_v_b)` stores `block[k] = H[a, b]`, canonicalized so
    FEM-proxy blocks always put the FEM vertex (partition 0) first and the proxy vertex (partition 1) second, and
    proxy-proxy blocks always satisfy `local_v_a <= local_v_b`.
    """

    entry_idx: qd.Tensor = field((int, 5), shape=(COW_PROXY_BLOCKS,), ndarray=True)
    block: qd.Tensor = field((float, (3, 3)), shape=(COW_PROXY_BLOCKS,), ndarray=True)
    n_blocks: qd.Tensor = field(int, shape=(), ndarray=True)
    n_fem_triplets: qd.Tensor = field(int, shape=(), ndarray=True)


class CowBVHMasks(Data, kind=DataKind.SCRATCH, shape=(REGION_TREES,)):
    """Per-tree build/refit flags enabling one-time Region 0 build followed by per-iteration refit."""

    tree_is_built: qd.Tensor = field(bool, ndarray=True)
    tree_is_refit_only: qd.Tensor = field(bool, ndarray=True)
    build_mask: qd.Tensor = field(bool, ndarray=True)
    refit_mask: qd.Tensor = field(bool, ndarray=True)


class CowCheckMask(Data, kind=DataKind.SCRATCH, shape=(REGION_TREES,)):
    """Active-tree boolean mask for the scratch `RegionBVH` used by `find_staged_intersections`."""

    active: qd.Tensor = field(bool, ndarray=True)


class CowDummyHalfplanes(Data, kind=DataKind.SCRATCH, shape=(1, COW_HALFPLANES)):
    """Minimal dummy halfplane tensors for launching kernels when a scene has no halfplanes."""

    pos: qd.Tensor = field((float, 3), ndarray=True)
    normal: qd.Tensor = field((float, 3), ndarray=True)


@dataclass(frozen=True)
class CowContactDynamic:
    """All dynamic CoW contact columns, work schedules, RegionBVH, pairs, proxy blocks, and adhesion state."""

    # Shared-template topology columns
    vert_thickness: CowColumnDynamic
    vert_d_hat: CowColumnDynamic
    vert_area_weight: CowColumnDynamic
    vert_element_idx: CowColumnDynamic
    vert_body_idx: CowColumnDynamic
    vert_tag: CowColumnDynamic
    vert_partition_idx: CowColumnDynamic
    edge_verts_idx: CowColumnDynamic
    edge_area_weight: CowColumnDynamic
    edge_rest_length_sq: CowColumnDynamic
    edge_owned_verts_idx: CowColumnDynamic
    tri_verts_idx: CowColumnDynamic
    tri_area_weight: CowColumnDynamic
    tri_owned_edges_idx: CowColumnDynamic
    tri_is_shell: CowColumnDynamic

    # Per-env private state columns (mutated envs only)
    pos: CowColumnDynamic
    pos_lagged: CowColumnDynamic
    displacement: CowColumnDynamic
    is_fixed: CowColumnDynamic
    dof_idx: CowColumnDynamic
    gradient: CowColumnDynamic
    kappa_scale: CowColumnDynamic
    kappa_calm: CowColumnDynamic
    kappa_frame_min_gap: CowColumnDynamic
    kappa_iter_min_gap: CowColumnDynamic
    normal_sum: CowColumnDynamic
    normal_norm_sum: CowColumnDynamic
    normal: CowColumnDynamic
    screw_pivot: CowColumnDynamic
    screw_pivot_disp: CowColumnDynamic
    screw_rotation: CowColumnDynamic
    halfplane_friction_force: CowColumnDynamic

    # Work schedules over mutated-env primitives
    mutated_verts_schedule: RangeWorkScheduleState
    mutated_tris_schedule: RangeWorkScheduleState

    # Broad phase, candidate/lagged pairs, proxy blocks, and adhesion
    bvh: RegionBVHDynamic
    bvh_masks: CowBVHMasks
    pairs: CowContactPairs
    lagged_pairs: CowLaggedPairs
    proxy_blocks: CowProxyBlocks
    adhesion: CowAdhesionDynamic


# ------------------------------------------------------------------------------------
# ------------------------------ device stencil helpers ------------------------------
# ------------------------------------------------------------------------------------


@qd.func
def _func_cow_vertex_bulge(
    i_r: int,
    i_b: int,
    i_v: int,
    contact_cow_dyn: qd.RuntimeTyped,
    contact_info: CowContactInfo,
    n_envs: qd.template(),
    is_screw_enabled: qd.template(),
) -> float:
    """Return the screw-path sagitta bulge `0.125 * |pos - pivot| * |rot|^2` for a screw-path vertex, else 0."""
    bulge = gs.qd_float(0.0)
    if qd.static(is_screw_enabled):
        part_begin, _ = func_cow_slice(contact_cow_dyn.vert_partition_idx, i_r, i_b, n_envs)
        i_p = contact_cow_dyn.vert_partition_idx.pool.data[part_begin + i_v]
        if contact_info.partitions_is_screw_path[i_p]:
            pos_begin, _ = func_cow_slice(contact_cow_dyn.pos, i_r, i_b, n_envs)
            piv_begin, _ = func_cow_slice(contact_cow_dyn.screw_pivot, i_r, i_b, n_envs)
            rot_begin, _ = func_cow_slice(contact_cow_dyn.screw_rotation, i_r, i_b, n_envs)
            pos = contact_cow_dyn.pos.pool.data[pos_begin + i_v]
            piv = contact_cow_dyn.screw_pivot.pool.data[piv_begin + i_v]
            rot = contact_cow_dyn.screw_rotation.pool.data[rot_begin + i_v]
            bulge = 0.125 * (pos - piv).norm() * rot.norm_sqr()
    return bulge


@qd.func
def _func_cow_pair_parameters(
    i_b: int,
    i_r_a: int,
    i_prim_a: int,
    i_r_b: int,
    i_prim_b: int,
    contact_cow_dyn: qd.RuntimeTyped,
    contact_info: CowContactInfo,
    n_envs: qd.template(),
    is_edge_edge: bool,
):
    """Gather the 4 region-local vertex specs and barrier/friction parameters of a mutated PT or EE pair."""
    regions_idx = qd.Vector([i_r_a, i_r_b, i_r_b, i_r_b], dt=gs.qd_int)
    verts_idx = qd.Vector.zero(gs.qd_int, 4)
    d_hat_a = gs.qd_float(0.0)
    d_hat_b = gs.qd_float(0.0)
    thickness_a = gs.qd_float(0.0)
    thickness_b = gs.qd_float(0.0)
    area_a = gs.qd_float(0.0)
    area_b = gs.qd_float(0.0)
    mollifier_threshold = gs.qd_float(0.0)

    va_d_begin, _ = func_cow_slice(contact_cow_dyn.vert_d_hat, i_r_a, i_b, n_envs)
    vb_d_begin, _ = func_cow_slice(contact_cow_dyn.vert_d_hat, i_r_b, i_b, n_envs)
    va_th_begin, _ = func_cow_slice(contact_cow_dyn.vert_thickness, i_r_a, i_b, n_envs)
    vb_th_begin, _ = func_cow_slice(contact_cow_dyn.vert_thickness, i_r_b, i_b, n_envs)

    if is_edge_edge:
        regions_idx = qd.Vector([i_r_a, i_r_a, i_r_b, i_r_b], dt=gs.qd_int)
        ea_begin, _ = func_cow_slice(contact_cow_dyn.edge_verts_idx, i_r_a, i_b, n_envs)
        eb_begin, _ = func_cow_slice(contact_cow_dyn.edge_verts_idx, i_r_b, i_b, n_envs)
        edge_a = contact_cow_dyn.edge_verts_idx.pool.data[ea_begin + i_prim_a]
        edge_b = contact_cow_dyn.edge_verts_idx.pool.data[eb_begin + i_prim_b]
        i_v1_a, i_v2_a = edge_a[0], edge_a[1]
        i_v1_b, i_v2_b = edge_b[0], edge_b[1]
        verts_idx = qd.Vector([i_v1_a, i_v2_a, i_v1_b, i_v2_b], dt=gs.qd_int)
        d_hat_a = contact_cow_dyn.vert_d_hat.pool.data[va_d_begin + i_v1_a]
        d_hat_b = contact_cow_dyn.vert_d_hat.pool.data[vb_d_begin + i_v1_b]
        thickness_a = qd.max(
            contact_cow_dyn.vert_thickness.pool.data[va_th_begin + i_v1_a],
            contact_cow_dyn.vert_thickness.pool.data[va_th_begin + i_v2_a],
        )
        thickness_b = qd.max(
            contact_cow_dyn.vert_thickness.pool.data[vb_th_begin + i_v1_b],
            contact_cow_dyn.vert_thickness.pool.data[vb_th_begin + i_v2_b],
        )
        ea_area_begin, _ = func_cow_slice(contact_cow_dyn.edge_area_weight, i_r_a, i_b, n_envs)
        eb_area_begin, _ = func_cow_slice(contact_cow_dyn.edge_area_weight, i_r_b, i_b, n_envs)
        area_a = contact_cow_dyn.edge_area_weight.pool.data[ea_area_begin + i_prim_a]
        area_b = contact_cow_dyn.edge_area_weight.pool.data[eb_area_begin + i_prim_b]
        ea_len_begin, _ = func_cow_slice(contact_cow_dyn.edge_rest_length_sq, i_r_a, i_b, n_envs)
        eb_len_begin, _ = func_cow_slice(contact_cow_dyn.edge_rest_length_sq, i_r_b, i_b, n_envs)
        mollifier_threshold = (
            contact_info.mollifier_ratio[None]
            * contact_cow_dyn.edge_rest_length_sq.pool.data[ea_len_begin + i_prim_a]
            * contact_cow_dyn.edge_rest_length_sq.pool.data[eb_len_begin + i_prim_b]
        )
    else:
        tb_begin, _ = func_cow_slice(contact_cow_dyn.tri_verts_idx, i_r_b, i_b, n_envs)
        tri = contact_cow_dyn.tri_verts_idx.pool.data[tb_begin + i_prim_b]
        i_t1, i_t2, i_t3 = tri[0], tri[1], tri[2]
        verts_idx = qd.Vector([i_prim_a, i_t1, i_t2, i_t3], dt=gs.qd_int)
        d_hat_a = contact_cow_dyn.vert_d_hat.pool.data[va_d_begin + i_prim_a]
        d_hat_b = contact_cow_dyn.vert_d_hat.pool.data[vb_d_begin + i_t1]
        thickness_a = contact_cow_dyn.vert_thickness.pool.data[va_th_begin + i_prim_a]
        thickness_b = qd.max(
            qd.max(
                contact_cow_dyn.vert_thickness.pool.data[vb_th_begin + i_t1],
                contact_cow_dyn.vert_thickness.pool.data[vb_th_begin + i_t2],
            ),
            contact_cow_dyn.vert_thickness.pool.data[vb_th_begin + i_t3],
        )
        va_area_begin, _ = func_cow_slice(contact_cow_dyn.vert_area_weight, i_r_a, i_b, n_envs)
        tb_area_begin, _ = func_cow_slice(contact_cow_dyn.tri_area_weight, i_r_b, i_b, n_envs)
        area_a = contact_cow_dyn.vert_area_weight.pool.data[va_area_begin + i_prim_a]
        area_b = contact_cow_dyn.tri_area_weight.pool.data[tb_area_begin + i_prim_b]

    d_hat = 0.5 * (d_hat_a + d_hat_b)
    thickness = thickness_a + thickness_b
    area_weight = qd.min(area_a, area_b) * d_hat / 4.0

    i_v_a = verts_idx[0]
    i_v_b = qd.select(is_edge_edge, verts_idx[2], verts_idx[1])
    va_e_begin, _ = func_cow_slice(contact_cow_dyn.vert_element_idx, i_r_a, i_b, n_envs)
    vb_e_begin, _ = func_cow_slice(contact_cow_dyn.vert_element_idx, i_r_b, i_b, n_envs)
    i_e_a = contact_cow_dyn.vert_element_idx.pool.data[va_e_begin + i_v_a]
    i_e_b = contact_cow_dyn.vert_element_idx.pool.data[vb_e_begin + i_v_b]
    resistance = contact_info.element_pairs.resistance[i_e_a, i_e_b]
    friction_mu = contact_info.element_pairs.friction_mu[i_e_a, i_e_b]
    return (
        regions_idx,
        verts_idx,
        d_hat,
        thickness,
        area_weight,
        resistance,
        friction_mu,
        mollifier_threshold,
        i_e_a,
        i_e_b,
    )


@qd.func
def _func_cow_stencil_vec3(
    i_b: int,
    regions_idx: qd.types.vector(4, qd.i32),
    verts_idx: qd.types.vector(4, qd.i32),
    col_dyn: qd.RuntimeTyped,
    n_envs: qd.template(),
):
    """Gather a 4x3 matrix of per-vertex 3-vectors for a 4-vertex stencil from a `CowColumnDynamic`."""
    out = qd.Matrix.zero(gs.qd_float, 4, 3)
    for k in qd.static(range(4)):
        begin, _ = func_cow_slice(col_dyn, regions_idx[k], i_b, n_envs)
        out[k, :] = col_dyn.pool.data[begin + verts_idx[k]]
    return out


@qd.func
def _func_cow_kappa_scale(
    i_b: int,
    regions_idx: qd.types.vector(4, qd.i32),
    verts_idx: qd.types.vector(4, qd.i32),
    contact_cow_dyn: qd.RuntimeTyped,
    n_envs: qd.template(),
) -> float:
    """Return the maximum adaptive stiffness scale across a 4-vertex stencil."""
    begin0, _ = func_cow_slice(contact_cow_dyn.kappa_scale, regions_idx[0], i_b, n_envs)
    scale = contact_cow_dyn.kappa_scale.pool.data[begin0 + verts_idx[0]]
    for k in qd.static(range(1, 4)):
        begin_k, _ = func_cow_slice(contact_cow_dyn.kappa_scale, regions_idx[k], i_b, n_envs)
        scale = qd.max(scale, contact_cow_dyn.kappa_scale.pool.data[begin_k + verts_idx[k]])
    return scale


@qd.func
def _func_cow_record_gap(
    i_b: int,
    regions_idx: qd.types.vector(4, qd.i32),
    verts_idx: qd.types.vector(4, qd.i32),
    gap: float,
    contact_cow_dyn: qd.RuntimeTyped,
    n_envs: qd.template(),
):
    """Atomically record the minimum active contact gap on every vertex of a 4-vertex stencil."""
    for k in qd.static(range(4)):
        f_begin, _ = func_cow_slice(contact_cow_dyn.kappa_frame_min_gap, regions_idx[k], i_b, n_envs)
        i_begin, _ = func_cow_slice(contact_cow_dyn.kappa_iter_min_gap, regions_idx[k], i_b, n_envs)
        qd.atomic_min(contact_cow_dyn.kappa_frame_min_gap.pool.data[f_begin + verts_idx[k]], gap)
        qd.atomic_min(contact_cow_dyn.kappa_iter_min_gap.pool.data[i_begin + verts_idx[k]], gap)


@qd.func
def _func_cow_test_append_pt(
    i_b: int,
    i_r_p: int,
    i_v_p: int,
    i_r_t: int,
    i_t: int,
    contact_cow_dyn: qd.RuntimeTyped,
    contact_info: CowContactInfo,
    contact_config: qd.template(),
    n_envs: qd.template(),
    is_swept: qd.template(),
):
    """Filter one PT candidate `(i_b, i_r_p, i_v_p, i_r_t, i_t)` by adjacency, tag, and reach, appending to `pairs`."""
    tri_begin, _ = func_cow_slice(contact_cow_dyn.tri_verts_idx, i_r_t, i_b, n_envs)
    tri = contact_cow_dyn.tri_verts_idx.pool.data[tri_begin + i_t]
    is_kept = True
    if i_r_p == i_r_t:
        if i_v_p == tri[0] or i_v_p == tri[1] or i_v_p == tri[2]:
            is_kept = False
    if is_kept:
        vp_tag_begin, _ = func_cow_slice(contact_cow_dyn.vert_tag, i_r_p, i_b, n_envs)
        vt_tag_begin, _ = func_cow_slice(contact_cow_dyn.vert_tag, i_r_t, i_b, n_envs)
        tag_v = contact_cow_dyn.vert_tag.pool.data[vp_tag_begin + i_v_p]
        if tag_v > 0:
            t0_tag = contact_cow_dyn.vert_tag.pool.data[vt_tag_begin + tri[0]]
            t1_tag = contact_cow_dyn.vert_tag.pool.data[vt_tag_begin + tri[1]]
            t2_tag = contact_cow_dyn.vert_tag.pool.data[vt_tag_begin + tri[2]]
            if tag_v == t0_tag and tag_v == t1_tag and tag_v == t2_tag:
                is_kept = False
    if is_kept:
        vp_pos_begin, _ = func_cow_slice(contact_cow_dyn.pos, i_r_p, i_b, n_envs)
        vt_pos_begin, _ = func_cow_slice(contact_cow_dyn.pos, i_r_t, i_b, n_envs)
        points_a = qd.Matrix.zero(gs.qd_float, 1, 3)
        points_b = qd.Matrix.zero(gs.qd_float, 3, 3)
        points_a[0, :] = contact_cow_dyn.pos.pool.data[vp_pos_begin + i_v_p]
        for k in qd.static(range(3)):
            points_b[k, :] = contact_cow_dyn.pos.pool.data[vt_pos_begin + tri[k]]
        ends_a = points_a
        ends_b = points_b
        if qd.static(is_swept):
            vp_disp_begin, _ = func_cow_slice(contact_cow_dyn.displacement, i_r_p, i_b, n_envs)
            vt_disp_begin, _ = func_cow_slice(contact_cow_dyn.displacement, i_r_t, i_b, n_envs)
            ends_a[0, :] = points_a[0, :] + contact_cow_dyn.displacement.pool.data[vp_disp_begin + i_v_p]
            for k in qd.static(range(3)):
                ends_b[k, :] = points_b[k, :] + contact_cow_dyn.displacement.pool.data[vt_disp_begin + tri[k]]
        inflations_a = qd.Vector.zero(gs.qd_float, 1)
        inflations_b = qd.Vector.zero(gs.qd_float, 3)
        if qd.static(is_swept and contact_config.has_screw_paths):
            inflations_a[0] = _func_cow_vertex_bulge(
                i_r_p, i_b, i_v_p, contact_cow_dyn, contact_info, n_envs, is_screw_enabled=True
            )
            for k in qd.static(range(3)):
                inflations_b[k] = _func_cow_vertex_bulge(
                    i_r_t, i_b, tri[k], contact_cow_dyn, contact_info, n_envs, is_screw_enabled=True
                )
        vp_d_begin, _ = func_cow_slice(contact_cow_dyn.vert_d_hat, i_r_p, i_b, n_envs)
        vt_d_begin, _ = func_cow_slice(contact_cow_dyn.vert_d_hat, i_r_t, i_b, n_envs)
        vp_th_begin, _ = func_cow_slice(contact_cow_dyn.vert_thickness, i_r_p, i_b, n_envs)
        vt_th_begin, _ = func_cow_slice(contact_cow_dyn.vert_thickness, i_r_t, i_b, n_envs)
        d_hat = 0.5 * (
            contact_cow_dyn.vert_d_hat.pool.data[vp_d_begin + i_v_p]
            + contact_cow_dyn.vert_d_hat.pool.data[vt_d_begin + tri[0]]
        )
        thickness = contact_cow_dyn.vert_thickness.pool.data[vp_th_begin + i_v_p] + qd.max(
            qd.max(
                contact_cow_dyn.vert_thickness.pool.data[vt_th_begin + tri[0]],
                contact_cow_dyn.vert_thickness.pool.data[vt_th_begin + tri[1]],
            ),
            contact_cow_dyn.vert_thickness.pool.data[vt_th_begin + tri[2]],
        )
        verdict = func_candidate_reach(
            points_a,
            points_b,
            ends_a,
            ends_b,
            inflations_a,
            inflations_b,
            speeds_a=qd.Vector.zero(gs.qd_float, 1),
            speeds_b=qd.Vector.zero(gs.qd_float, 3),
            band=d_hat + thickness,
            parallel_tolerance=contact_info.ee_parallel_tolerance[None],
            is_directional=True,
        )
        if verdict == 1:
            i_pair = qd.atomic_add(contact_cow_dyn.pairs.n_pairs[0], 1)
            if i_pair < contact_cow_dyn.pairs.pt_idx.shape[0]:
                contact_cow_dyn.pairs.pt_idx[i_pair] = qd.Vector([i_b, i_r_p, i_v_p, i_r_t, i_t], dt=gs.qd_int)


@qd.func
def _func_cow_test_append_ee(
    i_b: int,
    i_r_a: int,
    i_e_a: int,
    i_r_b: int,
    i_e_b: int,
    contact_cow_dyn: qd.RuntimeTyped,
    contact_info: CowContactInfo,
    contact_config: qd.template(),
    n_envs: qd.template(),
    is_swept: qd.template(),
):
    """Filter one EE candidate `(i_b, i_r_a, i_e_a, i_r_b, i_e_b)` by adjacency, tag, and reach, appending to `pairs`."""
    ea_idx = i_e_a
    eb_idx = i_e_b
    if i_r_a == i_r_b and ea_idx > eb_idx:
        tmp = ea_idx
        ea_idx = eb_idx
        eb_idx = tmp

    ea_begin, _ = func_cow_slice(contact_cow_dyn.edge_verts_idx, i_r_a, i_b, n_envs)
    eb_begin, _ = func_cow_slice(contact_cow_dyn.edge_verts_idx, i_r_b, i_b, n_envs)
    edge_a = contact_cow_dyn.edge_verts_idx.pool.data[ea_begin + ea_idx]
    edge_b = contact_cow_dyn.edge_verts_idx.pool.data[eb_begin + eb_idx]

    is_kept = True
    if i_r_a == i_r_b:
        if edge_a[0] == edge_b[0] or edge_a[0] == edge_b[1] or edge_a[1] == edge_b[0] or edge_a[1] == edge_b[1]:
            is_kept = False
    if is_kept:
        va_tag_begin, _ = func_cow_slice(contact_cow_dyn.vert_tag, i_r_a, i_b, n_envs)
        vb_tag_begin, _ = func_cow_slice(contact_cow_dyn.vert_tag, i_r_b, i_b, n_envs)
        ta0 = contact_cow_dyn.vert_tag.pool.data[va_tag_begin + edge_a[0]]
        ta1 = contact_cow_dyn.vert_tag.pool.data[va_tag_begin + edge_a[1]]
        tag_a = qd.select(ta0 == ta1, ta0, 0)
        tb0 = contact_cow_dyn.vert_tag.pool.data[vb_tag_begin + edge_b[0]]
        tb1 = contact_cow_dyn.vert_tag.pool.data[vb_tag_begin + edge_b[1]]
        tag_b = qd.select(tb0 == tb1, tb0, 0)
        if tag_a > 0 and tag_a == tag_b:
            is_kept = False
    if is_kept:
        va_pos_begin, _ = func_cow_slice(contact_cow_dyn.pos, i_r_a, i_b, n_envs)
        vb_pos_begin, _ = func_cow_slice(contact_cow_dyn.pos, i_r_b, i_b, n_envs)
        points_a = qd.Matrix.zero(gs.qd_float, 2, 3)
        points_b = qd.Matrix.zero(gs.qd_float, 2, 3)
        for k in qd.static(range(2)):
            points_a[k, :] = contact_cow_dyn.pos.pool.data[va_pos_begin + edge_a[k]]
            points_b[k, :] = contact_cow_dyn.pos.pool.data[vb_pos_begin + edge_b[k]]
        ends_a = points_a
        ends_b = points_b
        if qd.static(is_swept):
            va_disp_begin, _ = func_cow_slice(contact_cow_dyn.displacement, i_r_a, i_b, n_envs)
            vb_disp_begin, _ = func_cow_slice(contact_cow_dyn.displacement, i_r_b, i_b, n_envs)
            for k in qd.static(range(2)):
                ends_a[k, :] = points_a[k, :] + contact_cow_dyn.displacement.pool.data[va_disp_begin + edge_a[k]]
                ends_b[k, :] = points_b[k, :] + contact_cow_dyn.displacement.pool.data[vb_disp_begin + edge_b[k]]
        inflations_a = qd.Vector.zero(gs.qd_float, 2)
        inflations_b = qd.Vector.zero(gs.qd_float, 2)
        if qd.static(is_swept and contact_config.has_screw_paths):
            for k in qd.static(range(2)):
                inflations_a[k] = _func_cow_vertex_bulge(
                    i_r_a, i_b, edge_a[k], contact_cow_dyn, contact_info, n_envs, is_screw_enabled=True
                )
                inflations_b[k] = _func_cow_vertex_bulge(
                    i_r_b, i_b, edge_b[k], contact_cow_dyn, contact_info, n_envs, is_screw_enabled=True
                )
        va_d_begin, _ = func_cow_slice(contact_cow_dyn.vert_d_hat, i_r_a, i_b, n_envs)
        vb_d_begin, _ = func_cow_slice(contact_cow_dyn.vert_d_hat, i_r_b, i_b, n_envs)
        va_th_begin, _ = func_cow_slice(contact_cow_dyn.vert_thickness, i_r_a, i_b, n_envs)
        vb_th_begin, _ = func_cow_slice(contact_cow_dyn.vert_thickness, i_r_b, i_b, n_envs)
        d_hat = 0.5 * (
            contact_cow_dyn.vert_d_hat.pool.data[va_d_begin + edge_a[0]]
            + contact_cow_dyn.vert_d_hat.pool.data[vb_d_begin + edge_b[0]]
        )
        thickness = qd.max(
            contact_cow_dyn.vert_thickness.pool.data[va_th_begin + edge_a[0]],
            contact_cow_dyn.vert_thickness.pool.data[va_th_begin + edge_a[1]],
        ) + qd.max(
            contact_cow_dyn.vert_thickness.pool.data[vb_th_begin + edge_b[0]],
            contact_cow_dyn.vert_thickness.pool.data[vb_th_begin + edge_b[1]],
        )
        verdict = func_candidate_reach(
            points_a,
            points_b,
            ends_a,
            ends_b,
            inflations_a,
            inflations_b,
            speeds_a=qd.Vector.zero(gs.qd_float, 2),
            speeds_b=qd.Vector.zero(gs.qd_float, 2),
            band=d_hat + thickness,
            parallel_tolerance=contact_info.ee_parallel_tolerance[None],
            is_directional=True,
        )
        if verdict == 1:
            i_pair = qd.atomic_add(contact_cow_dyn.pairs.n_pairs[1], 1)
            if i_pair < contact_cow_dyn.pairs.ee_idx.shape[0]:
                contact_cow_dyn.pairs.ee_idx[i_pair] = qd.Vector([i_b, i_r_a, ea_idx, i_r_b, eb_idx], dt=gs.qd_int)


@qd.func
def _func_cow_test_append_et_intersection(
    i_b: int,
    i_r_e: int,
    i_e: int,
    i_r_t: int,
    i_t: int,
    contact_cow_dyn: qd.RuntimeTyped,
    contact_info: CowContactInfo,
    intersections: RegionBVHHits,
    n_envs: qd.template(),
):
    """Test whether edge `(i_r_e, i_e)` intersects non-adjacent triangle `(i_r_t, i_t)` and append to `intersections`."""
    e_begin, _ = func_cow_slice(contact_cow_dyn.edge_verts_idx, i_r_e, i_b, n_envs)
    t_begin, _ = func_cow_slice(contact_cow_dyn.tri_verts_idx, i_r_t, i_b, n_envs)
    edge = contact_cow_dyn.edge_verts_idx.pool.data[e_begin + i_e]
    tri = contact_cow_dyn.tri_verts_idx.pool.data[t_begin + i_t]

    is_kept = True
    if i_r_e == i_r_t:
        for i, j in qd.static(qd.ndrange(2, 3)):
            if edge[i] == tri[j]:
                is_kept = False
    if is_kept:
        ve_tag_begin, _ = func_cow_slice(contact_cow_dyn.vert_tag, i_r_e, i_b, n_envs)
        vt_tag_begin, _ = func_cow_slice(contact_cow_dyn.vert_tag, i_r_t, i_b, n_envs)
        tag_e = contact_cow_dyn.vert_tag.pool.data[ve_tag_begin + edge[0]]
        tag_t = contact_cow_dyn.vert_tag.pool.data[vt_tag_begin + tri[0]]
        if tag_e > 0 and tag_e == tag_t:
            is_kept = False
    if is_kept:
        ve_pos_begin, _ = func_cow_slice(contact_cow_dyn.pos, i_r_e, i_b, n_envs)
        vt_pos_begin, _ = func_cow_slice(contact_cow_dyn.pos, i_r_t, i_b, n_envs)
        is_kept = func_is_edge_triangle_intersecting(
            contact_cow_dyn.pos.pool.data[vt_pos_begin + tri[0]],
            contact_cow_dyn.pos.pool.data[vt_pos_begin + tri[1]],
            contact_cow_dyn.pos.pool.data[vt_pos_begin + tri[2]],
            contact_cow_dyn.pos.pool.data[ve_pos_begin + edge[0]],
            contact_cow_dyn.pos.pool.data[ve_pos_begin + edge[1]],
            contact_info.intersection_tolerance[None],
        )
    if is_kept:
        i_x = qd.atomic_add(intersections.n_hits[()], 1)
        if i_x < intersections.hits_idx.shape[0]:
            intersections.hits_idx[i_x] = qd.Vector([i_b, i_r_e, i_e, i_r_t, i_t], dt=gs.qd_int)


# ------------------------------------------------------------------------------------
# ------------------------------ CoW contact surface ---------------------------------
# ------------------------------------------------------------------------------------


class CowContactSurface:
    """Collection of shared-template topology and per-env private state `CowColumn`s for mutated environments."""

    def __init__(
        self,
        n_regions: int,
        n_envs: int,
        region_templates: Sequence[RegionSurfaceTemplate],
        *,
        has_sticky_normals: bool,
        has_screw_paths: bool,
        n_halfplanes: int,
    ) -> None:
        assert len(region_templates) == n_regions
        self.n_regions = n_regions
        self.n_envs = n_envs
        self.has_sticky_normals = has_sticky_normals
        self.has_screw_paths = has_screw_paths
        self.n_halfplanes = n_halfplanes

        def _t(arr, dtype: torch.dtype) -> torch.Tensor | None:
            return _to_device_tensor(arr, dtype) if len(arr) > 0 else None

        # Precompute ownership tensors on gs.device for each region template
        edges_owned_list: list[torch.Tensor] = []
        tris_owned_list: list[torch.Tensor] = []
        for tmpl in region_templates:
            n_v = len(tmpl.surface.vertices_body_idx)
            if tmpl.edges_owned_verts_idx is not None and tmpl.triangles_owned_edges_idx is not None:
                e_own = _to_device_tensor(tmpl.edges_owned_verts_idx, gs.tc_int)
                t_own = _to_device_tensor(tmpl.triangles_owned_edges_idx, gs.tc_int)
            else:
                e_own, t_own = compute_ef_ownership(n_v, tmpl.surface.edges_verts_idx, tmpl.surface.triangles_verts_idx)
            edges_owned_list.append(e_own)
            tris_owned_list.append(t_own)
        self.template_edges_owned: tuple[torch.Tensor, ...] = tuple(edges_owned_list)
        self.template_tris_owned: tuple[torch.Tensor, ...] = tuple(tris_owned_list)

        # Shared-template topology & constant parameter columns
        self.vert_thickness = CowColumn(
            n_regions,
            n_envs,
            float,
            (),
            templates=[_t(t.surface.vertices_thickness, gs.tc_float) for t in region_templates],
        )
        self.vert_d_hat = CowColumn(
            n_regions,
            n_envs,
            float,
            (),
            templates=[_t(t.surface.vertices_d_hat, gs.tc_float) for t in region_templates],
        )
        self.vert_area_weight = CowColumn(
            n_regions,
            n_envs,
            float,
            (),
            templates=[_t(t.surface.vertices_area_weight, gs.tc_float) for t in region_templates],
        )
        self.vert_element_idx = CowColumn(
            n_regions,
            n_envs,
            int,
            (),
            templates=[_t(t.surface.vertices_element_idx, gs.tc_int) for t in region_templates],
        )
        self.vert_body_idx = CowColumn(
            n_regions, n_envs, int, (), templates=[_t(t.surface.vertices_body_idx, gs.tc_int) for t in region_templates]
        )
        self.vert_tag = CowColumn(
            n_regions, n_envs, int, (), templates=[_t(t.surface.vertices_tag, gs.tc_int) for t in region_templates]
        )
        self.vert_partition_idx = CowColumn(
            n_regions, n_envs, int, (), templates=[_t(t.vertices_partition_idx, gs.tc_int) for t in region_templates]
        )
        self.edge_verts_idx = CowColumn(
            n_regions, n_envs, int, (2,), templates=[_t(t.surface.edges_verts_idx, gs.tc_int) for t in region_templates]
        )
        self.edge_area_weight = CowColumn(
            n_regions,
            n_envs,
            float,
            (),
            templates=[_t(t.surface.edges_area_weight, gs.tc_float) for t in region_templates],
        )
        self.edge_rest_length_sq = CowColumn(
            n_regions,
            n_envs,
            float,
            (),
            templates=[_t(t.surface.edges_rest_length_sq, gs.tc_float) for t in region_templates],
        )
        self.edge_owned_verts_idx = CowColumn(
            n_regions, n_envs, int, (2,), templates=[arr if arr.shape[0] > 0 else None for arr in edges_owned_list]
        )
        self.tri_verts_idx = CowColumn(
            n_regions,
            n_envs,
            int,
            (3,),
            templates=[_t(t.surface.triangles_verts_idx, gs.tc_int) for t in region_templates],
        )
        self.tri_area_weight = CowColumn(
            n_regions,
            n_envs,
            float,
            (),
            templates=[_t(t.surface.triangles_area_weight, gs.tc_float) for t in region_templates],
        )
        self.tri_owned_edges_idx = CowColumn(
            n_regions, n_envs, int, (3,), templates=[arr if arr.shape[0] > 0 else None for arr in tris_owned_list]
        )
        self.tri_is_shell = CowColumn(
            n_regions,
            n_envs,
            bool,
            (),
            templates=[_t(t.surface.triangles_is_shell, gs.tc_bool) for t in region_templates],
        )

        # Per-env private state columns (empty until an env enters mutated state)
        self.pos = CowColumn(n_regions, n_envs, float, (3,))
        self.pos_lagged = CowColumn(n_regions, n_envs, float, (3,))
        self.displacement = CowColumn(n_regions, n_envs, float, (3,))
        self.is_fixed = CowColumn(n_regions, n_envs, bool, ())
        self.dof_idx = CowColumn(n_regions, n_envs, int, ())
        self.gradient = CowColumn(n_regions, n_envs, float, (3,))
        self.kappa_scale = CowColumn(n_regions, n_envs, float, ())
        self.kappa_calm = CowColumn(n_regions, n_envs, int, ())
        self.kappa_frame_min_gap = CowColumn(n_regions, n_envs, float, ())
        self.kappa_iter_min_gap = CowColumn(n_regions, n_envs, float, ())

        # Optional state columns (1-item dummy pools when disabled)
        self.normal_sum = CowColumn(n_regions, n_envs, float, (3,))
        self.normal_norm_sum = CowColumn(n_regions, n_envs, float, ())
        self.normal = CowColumn(n_regions, n_envs, float, (3,))
        self.screw_pivot = CowColumn(n_regions, n_envs, float, (3,))
        self.screw_pivot_disp = CowColumn(n_regions, n_envs, float, (3,))
        self.screw_rotation = CowColumn(n_regions, n_envs, float, (3,))
        self.halfplane_friction_force = CowColumn(n_regions, n_envs, float, ())

        self._all_columns: tuple[CowColumn, ...] = (
            self.vert_thickness,
            self.vert_d_hat,
            self.vert_area_weight,
            self.vert_element_idx,
            self.vert_body_idx,
            self.vert_tag,
            self.vert_partition_idx,
            self.edge_verts_idx,
            self.edge_area_weight,
            self.edge_rest_length_sq,
            self.edge_owned_verts_idx,
            self.tri_verts_idx,
            self.tri_area_weight,
            self.tri_owned_edges_idx,
            self.tri_is_shell,
            self.pos,
            self.pos_lagged,
            self.displacement,
            self.is_fixed,
            self.dof_idx,
            self.gradient,
            self.kappa_scale,
            self.kappa_calm,
            self.kappa_frame_min_gap,
            self.kappa_iter_min_gap,
            self.normal_sum,
            self.normal_norm_sum,
            self.normal,
            self.screw_pivot,
            self.screw_pivot_disp,
            self.screw_rotation,
            self.halfplane_friction_force,
        )

    def prepare_all(self) -> None:
        for col in self._all_columns:
            col.prepare_commit()

    def commit_all(self) -> None:
        for col in self._all_columns:
            col.commit_staged()

    def abort_all(self) -> None:
        for col in self._all_columns:
            col.abort_staged()

    def revert_env(self, env: int) -> None:
        for col in self._all_columns:
            for r in range(self.n_regions):
                col.stage_revert_to_shared(r, env)

    def destroy(self) -> None:
        for col in self._all_columns:
            col.destroy()


# ------------------------------------------------------------------------------------
# ------------------------------ CoW EF broad phase ----------------------------------
# ------------------------------------------------------------------------------------


class _BroadPhaseCache:
    """Host-only container for staged BVH layout and standby masks outside `@qd.data_oriented` attributes."""

    def __init__(self) -> None:
        self.staged_layout: tuple | None = None
        self.standby_masks: CowBVHMasks | None = None


@qd.data_oriented
class CowEFBroadPhase:
    """Triangle-proxy dual-tree EF broad phase over `RegionBVH` for mutated environments.

    Each `(region, env)` slot owns tree `i_t = region * n_envs + env`. Clean environments and empty regions have 0
    leaves (`root = -1`). Region 0 trees are built once after a topology/span change and refitted in place on
    subsequent Newton iterations (`func_refit_region_bvh`), while mutable regions `1..R-1` are built cleanly via
    `func_build_region_bvh`.
    """

    def __init__(
        self,
        n_regions: int,
        n_envs: int,
        *,
        init_hits_capacity: int = 1024,
        region0_all_same_positive_tag: bool = False,
        retire=None,
    ) -> None:
        self._n_regions = n_regions
        self._n_envs = n_envs
        self._region0_all_same_positive_tag = region0_all_same_positive_tag
        self._retired: list[Data] = []
        self._retire = self._retire_own if retire is None else retire

        n_trees = max(n_regions * n_envs, 1)
        self.bvh = RegionBVH(
            max_trees=n_trees,
            max_leaves=1,
            max_hits=max(init_hits_capacity, 1),
            max_root_pairs=max(n_envs * n_regions * (n_regions + 1) // 2, 1),
            gap_combine=REGION_GAP_COMBINE.MAX,
            retire=self._retire,
        )
        self.masks = self._alloc_masks(self.bvh.max_trees)
        self._cache = _BroadPhaseCache()

    def _retire_own(self, struct: Data) -> None:
        for _, array in iter_state_arrays(struct):
            qd_destroy_data(array)
        self._retired.append(struct)

    def _alloc_masks(self, max_trees: int) -> CowBVHMasks:
        masks = CowBVHMasks(sizes={REGION_TREES: max_trees})
        masks.tree_is_built.fill(False)
        with torch.inference_mode(False), torch.no_grad():
            is_refit_only = torch.zeros((max_trees,), dtype=gs.tc_bool, device=gs.device)
            is_refit_only[: self._n_envs] = True
            qd_from_torch(masks.tree_is_refit_only, is_refit_only)
        masks.build_mask.fill(False)
        masks.refit_mask.fill(False)
        return masks

    def _compute_root_pairs(
        self, n_tris: torch.Tensor, env_is_mutated: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        with torch.inference_mode(False), torch.no_grad():
            n_regions = self._n_regions
            n_envs = self._n_envs
            active = env_is_mutated[None, :] & (n_tris > 0)
            active_br = active.transpose(0, 1)
            triu = torch.triu(torch.ones((n_regions, n_regions), dtype=torch.bool, device=gs.device))
            if self._region0_all_same_positive_tag and n_regions > 0:
                triu[0, 0] = False
            pair_mask = active_br[:, :, None] & active_br[:, None, :] & triu[None, :, :]
            idx = torch.nonzero(pair_mask, as_tuple=False)
            if idx.shape[0] == 0:
                empty_i = torch.empty((0,), dtype=gs.tc_int, device=gs.device)
                empty_b = torch.empty((0,), dtype=gs.tc_bool, device=gs.device)
                return empty_i, empty_i.clone(), empty_i.clone(), empty_b
            pair_env = idx[:, 0].to(dtype=gs.tc_int)
            r_a = idx[:, 1].to(dtype=gs.tc_int)
            r_b = idx[:, 2].to(dtype=gs.tc_int)
            pair_tree_a = r_a * n_envs + pair_env
            pair_tree_b = r_b * n_envs + pair_env
            pair_same_tree = (r_a == r_b).to(dtype=gs.tc_bool)
            return (
                pair_env.contiguous(),
                pair_tree_a.contiguous(),
                pair_tree_b.contiguous(),
                pair_same_tree.contiguous(),
            )

    def _cache_standby_masks(self, masks: CowBVHMasks) -> None:
        cache = self._cache
        if cache.standby_masks is None:
            cache.standby_masks = masks
            return
        if masks.tree_is_built.shape[0] >= cache.standby_masks.tree_is_built.shape[0]:
            self._retire(cache.standby_masks)
            cache.standby_masks = masks
        else:
            self._retire(masks)

    def stage_layout(self, n_tris: torch.Tensor, env_is_mutated: torch.Tensor) -> None:
        """Stage BVH pools, spans, root pairs, and masks during Phase 2 without modifying live BVH buffers."""
        cache = self._cache
        with torch.inference_mode(False), torch.no_grad():
            leaf_counts = torch.where(env_is_mutated[None, :], n_tris, 0).reshape(-1).to(dtype=gs.tc_int).contiguous()
        pair_env, pair_tree_a, pair_tree_b, pair_same_tree = self._compute_root_pairs(n_tris, env_is_mutated)
        staged_bvh = self.bvh.stage_layout(leaf_counts, pair_env, pair_tree_a, pair_tree_b, pair_same_tree)
        staged_masks: CowBVHMasks | None = None
        masks_from_standby = False
        staged_ok = False
        try:
            if self.masks.tree_is_built.shape[0] != staged_bvh.target_max_trees:
                if (
                    cache.standby_masks is not None
                    and cache.standby_masks.tree_is_built.shape[0] == staged_bvh.target_max_trees
                ):
                    staged_masks = cache.standby_masks
                    masks_from_standby = True
                else:
                    staged_masks = self._alloc_masks(staged_bvh.target_max_trees)
            cache.staged_layout = (staged_bvh, staged_masks, masks_from_standby)
            staged_ok = True
        finally:
            if not staged_ok:
                if staged_masks is not None and not masks_from_standby:
                    self._cache_standby_masks(staged_masks)
                self.bvh.abort_staged_layout(staged_bvh)

    def commit_layout(self) -> None:
        """Install staged BVH pools, spans, root pairs, and masks in Phase 3 with zero allocations."""
        cache = self._cache
        assert cache.staged_layout is not None
        staged_bvh, staged_masks, masks_from_standby = cache.staged_layout
        self.bvh.commit_staged_layout(staged_bvh)
        if staged_masks is not None:
            if masks_from_standby:
                cache.standby_masks = None
            self._retire(self.masks)
            self.masks = staged_masks
        else:
            self.masks.tree_is_built.fill(False)
        cache.staged_layout = None

    def abort_layout(self) -> None:
        """Discard any staged BVH layout with zero allocations, caching freshly grown buffers as standby."""
        cache = self._cache
        if cache.staged_layout is not None:
            staged_bvh, staged_masks, masks_from_standby = cache.staged_layout
            if staged_masks is not None and not masks_from_standby:
                self._cache_standby_masks(staged_masks)
            self.bvh.abort_staged_layout(staged_bvh)
            cache.staged_layout = None

    def update_layout(self, n_tris: torch.Tensor, env_is_mutated: torch.Tensor) -> None:
        """Update `RegionBVH` tree spans, root pairs, and build/refit flags after a reset or abort."""
        with torch.inference_mode(False), torch.no_grad():
            leaf_counts = torch.where(env_is_mutated[None, :], n_tris, 0).reshape(-1).to(dtype=gs.tc_int).contiguous()
        self.bvh.set_tree_spans(leaf_counts)
        if self.masks.tree_is_built.shape[0] != self.bvh.max_trees:
            new_masks = self._alloc_masks(self.bvh.max_trees)
            self._retire(self.masks)
            self.masks = new_masks
        else:
            self.masks.tree_is_built.fill(False)

        pair_env, pair_tree_a, pair_tree_b, pair_same_tree = self._compute_root_pairs(n_tris, env_is_mutated)
        self.bvh.set_root_pairs(pair_env, pair_tree_a, pair_tree_b, pair_same_tree)

    @qd.func(requires_top_level=True)
    def func_fill_build_and_query(
        self,
        contact_cow_dyn: qd.RuntimeTyped,
        contact_info: CowContactInfo,
        contact_config: qd.template(),
        n_envs: qd.template(),
        is_swept: qd.template(),
    ):
        """Fill triangle-proxy 14-DOP leaves, build/refit RegionBVH trees, and run dual-tree query."""
        # Fill 14-DOP leaf bounds, max d_hat gap, and shared positive tag for every mutated-env triangle
        for i_item in range(contact_cow_dyn.mutated_tris_schedule.total_items[()]):
            i_r, i_b, i_tri = func_resolve_work_item(i_item, contact_cow_dyn.mutated_tris_schedule)
            if i_r >= 0:
                i_t = func_cow_slot(i_r, i_b, n_envs)
                i_leaf = contact_cow_dyn.bvh.spans.leaf_begin[i_t] + i_tri
                tri_begin, _ = func_cow_slice(contact_cow_dyn.tri_verts_idx, i_r, i_b, n_envs)
                tri = contact_cow_dyn.tri_verts_idx.pool.data[tri_begin + i_tri]

                pos_begin, _ = func_cow_slice(contact_cow_dyn.pos, i_r, i_b, n_envs)
                th_begin, _ = func_cow_slice(contact_cow_dyn.vert_thickness, i_r, i_b, n_envs)
                dh_begin, _ = func_cow_slice(contact_cow_dyn.vert_d_hat, i_r, i_b, n_envs)
                tag_begin, _ = func_cow_slice(contact_cow_dyn.vert_tag, i_r, i_b, n_envs)

                lower, upper = func_dop_empty()
                max_thickness = gs.qd_float(0.0)
                max_bulge = gs.qd_float(0.0)
                max_d_hat = gs.qd_float(0.0)
                for k in qd.static(range(3)):
                    i_v = tri[k]
                    p = contact_cow_dyn.pos.pool.data[pos_begin + i_v]
                    lower, upper = func_dop_add_point(lower, upper, p)
                    if qd.static(is_swept):
                        disp_begin, _ = func_cow_slice(contact_cow_dyn.displacement, i_r, i_b, n_envs)
                        p_end = p + contact_cow_dyn.displacement.pool.data[disp_begin + i_v]
                        lower, upper = func_dop_add_point(lower, upper, p_end)
                    max_thickness = qd.max(max_thickness, contact_cow_dyn.vert_thickness.pool.data[th_begin + i_v])
                    max_d_hat = qd.max(max_d_hat, contact_cow_dyn.vert_d_hat.pool.data[dh_begin + i_v])
                    if qd.static(is_swept and contact_config.has_screw_paths):
                        max_bulge = qd.max(
                            max_bulge,
                            _func_cow_vertex_bulge(
                                i_r, i_b, i_v, contact_cow_dyn, contact_info, n_envs, is_screw_enabled=True
                            ),
                        )
                radius = max_thickness + max_bulge
                if radius > 0.0:
                    lower, upper = func_dop_expand(lower, upper, radius)

                tag0 = contact_cow_dyn.vert_tag.pool.data[tag_begin + tri[0]]
                tag1 = contact_cow_dyn.vert_tag.pool.data[tag_begin + tri[1]]
                tag2 = contact_cow_dyn.vert_tag.pool.data[tag_begin + tri[2]]
                leaf_tag = qd.select(tag0 > 0 and tag0 == tag1 and tag0 == tag2, tag0, 0)

                contact_cow_dyn.bvh.leaves.lower[i_leaf] = lower
                contact_cow_dyn.bvh.leaves.upper[i_leaf] = upper
                contact_cow_dyn.bvh.leaves.gap[i_leaf] = qd.max(max_d_hat, contact_info.intersection_tolerance[None])
                contact_cow_dyn.bvh.leaves.tag[i_leaf] = leaf_tag

        # Partition non-empty trees into build (mutable regions + first-time Region 0) vs refit (cached Region 0)
        n_trees = contact_cow_dyn.bvh.spans.leaf_count.shape[0]
        for i_t in range(n_trees):
            has_leaves = contact_cow_dyn.bvh.spans.leaf_count[i_t] > 0
            use_refit = (
                has_leaves
                and contact_cow_dyn.bvh_masks.tree_is_built[i_t]
                and contact_cow_dyn.bvh_masks.tree_is_refit_only[i_t]
            )
            contact_cow_dyn.bvh_masks.build_mask[i_t] = has_leaves and not use_refit
            contact_cow_dyn.bvh_masks.refit_mask[i_t] = use_refit

        func_build_region_bvh(contact_cow_dyn.bvh, contact_cow_dyn.bvh_masks.build_mask, self.bvh.config)
        func_refit_region_bvh(contact_cow_dyn.bvh, contact_cow_dyn.bvh_masks.refit_mask, self.bvh.config)

        for i_t in range(n_trees):
            if contact_cow_dyn.bvh_masks.build_mask[i_t]:
                contact_cow_dyn.bvh_masks.tree_is_built[i_t] = True

        func_query_dual_tree(
            contact_cow_dyn.bvh,
            contact_cow_dyn.bvh.root_pairs,
            contact_cow_dyn.bvh.hits,
            True,
            self.bvh.config,
        )

    def destroy(self) -> None:
        self.abort_layout()
        self.bvh.destroy()
        seen: set[int] = set()
        for struct in (self.masks, self._cache.standby_masks):
            if struct is not None and id(struct) not in seen:
                seen.add(id(struct))
                self._retire(struct)
        self._cache.standby_masks = None
        self._retired.clear()


# ------------------------------------------------------------------------------------
# ------------------------------ CoW contact system ----------------------------------
# ------------------------------------------------------------------------------------


@qd.data_oriented
class CowContactSystem:
    """Region-aware CoW IPC contact system for mutated environments.

    Owns `CowContactSurface`, `CowEFBroadPhase`, dynamic candidate/lagged pair lists, `CowProxyBlocks`, work
    schedules, and optional `CowAdhesionModel`. All topology transitions are transactional via
    `stage_commit` / `commit_staged` / `abort_staged`, and per-env resets restore shared templates via `reset_envs`.
    """

    def __init__(
        self,
        n_envs: int,
        substep_dt: float,
        region_templates: Sequence[RegionSurfaceTemplate],
        element_pairs_friction_mu: torch.Tensor,
        element_pairs_resistance: torch.Tensor,
        *,
        halfplanes_element_idx: Sequence[int] = (),
        has_screw_paths: bool = False,
        adhesion_element_pairs: tuple[tuple[ContactPair, ...], ...] | None = None,
        adhesion_model: CowAdhesionModel | None = None,
        init_pair_capacity: int | None = None,
        init_bvh_hits_capacity: int | None = None,
        init_proxy_blocks_capacity: int | None = None,
        init_adhesion_capacity: int | None = None,
    ) -> None:
        assert len(region_templates) >= 1
        self._n_envs = n_envs
        self._n_regions = len(region_templates)
        self._region_templates = tuple(region_templates)
        # FIXME: quadrants#1074 - keep retired Data structs alive with freed arrays until destroy()
        self._retired: list[Data] = []

        # Build clean global-to-region device index mappings for Clean -> Mutated seeding
        with torch.inference_mode(False), torch.no_grad():
            self._clean_vert_indices: list[torch.Tensor] = []
            self._clean_tri_indices: list[torch.Tensor] = []
            self._template_rest_pos: list[torch.Tensor | None] = []
            self._template_edges: list[torch.Tensor] = []
            self._template_tris: list[torch.Tensor] = []
            self._template_tags: list[torch.Tensor] = []
            v_cursor = 0
            t_cursor = 0
            for tmpl in self._region_templates:
                n_v = len(tmpl.surface.vertices_body_idx)
                n_t = len(tmpl.surface.triangles_verts_idx)
                if tmpl.clean_vert_indices is not None:
                    v_idx = _to_device_tensor(tmpl.clean_vert_indices, torch.int64, clone=True)
                else:
                    v_idx = torch.arange(v_cursor, v_cursor + n_v, dtype=torch.int64, device=gs.device)
                if tmpl.clean_tri_indices is not None:
                    t_idx = _to_device_tensor(tmpl.clean_tri_indices, torch.int64, clone=True)
                else:
                    t_idx = torch.arange(t_cursor, t_cursor + n_t, dtype=torch.int64, device=gs.device)
                self._clean_vert_indices.append(v_idx)
                self._clean_tri_indices.append(t_idx)
                self._template_rest_pos.append(
                    None if tmpl.rest_pos is None else _to_device_tensor(tmpl.rest_pos, gs.tc_float, clone=True)
                )
                self._template_edges.append(_to_device_tensor(tmpl.surface.edges_verts_idx, gs.tc_int, clone=True))
                self._template_tris.append(_to_device_tensor(tmpl.surface.triangles_verts_idx, gs.tc_int, clone=True))
                self._template_tags.append(_to_device_tensor(tmpl.surface.vertices_tag, gs.tc_int, clone=True))
                v_cursor += n_v
                t_cursor += n_t

            max_clean_v = max((int(a.max().item()) + 1 for a in self._clean_vert_indices if a.numel() > 0), default=0)
            max_clean_t = max((int(a.max().item()) + 1 for a in self._clean_tri_indices if a.numel() > 0), default=0)
            self._region_of_global_vert = torch.full((max_clean_v,), -1, dtype=torch.int64, device=gs.device)
            self._local_vert_of_global = torch.full((max_clean_v,), -1, dtype=torch.int64, device=gs.device)
            self._region_of_global_tri = torch.full((max_clean_t,), -1, dtype=torch.int64, device=gs.device)
            self._local_tri_of_global = torch.full((max_clean_t,), -1, dtype=torch.int64, device=gs.device)
            for r, (v_idx, t_idx) in enumerate(zip(self._clean_vert_indices, self._clean_tri_indices)):
                if v_idx.numel() > 0:
                    self._region_of_global_vert[v_idx] = r
                    self._local_vert_of_global[v_idx] = torch.arange(
                        v_idx.shape[0], dtype=torch.int64, device=gs.device
                    )
                if t_idx.numel() > 0:
                    self._region_of_global_tri[t_idx] = r
                    self._local_tri_of_global[t_idx] = torch.arange(t_idx.shape[0], dtype=torch.int64, device=gs.device)

        # Adhesion model (either provided, constructed from element pairs, or dummy disabled)
        if adhesion_model is not None:
            self._adhesion_model: CowAdhesionModel | None = adhesion_model
            self._owns_adhesion_model = False
        elif adhesion_element_pairs is not None and any(
            pair.adhesion is not None for row in adhesion_element_pairs for pair in row
        ):
            self._adhesion_model = CowAdhesionModel(
                n_envs,
                adhesion_element_pairs,
                init_capacity=init_adhesion_capacity,
                retire=self.retire,
            )
            self._owns_adhesion_model = True
        else:
            self._adhesion_model = None
            self._owns_adhesion_model = False

        has_adhesion = self._adhesion_model is not None and self._adhesion_model.has_adhesion
        if has_adhesion:
            if not (0 <= n_envs <= MAX_ADHESION_ENVS):
                raise ValueError(f"Adhesion n_envs={n_envs} exceeds bit budget [0, {MAX_ADHESION_ENVS}].")
            if self._n_regions > MAX_ADHESION_REGIONS:
                raise ValueError(f"Adhesion n_regions={self._n_regions} exceeds bit budget {MAX_ADHESION_REGIONS}.")
            for r_i, tmpl in enumerate(self._region_templates):
                if len(tmpl.surface.vertices_body_idx) > MAX_ADHESION_LOCAL_VERTS:
                    raise ValueError(
                        f"Region {r_i} vertex count exceeds adhesion bit budget {MAX_ADHESION_LOCAL_VERTS}."
                    )
                if len(tmpl.surface.triangles_verts_idx) > MAX_ADHESION_LOCAL_TRIS:
                    raise ValueError(
                        f"Region {r_i} triangle count exceeds adhesion bit budget {MAX_ADHESION_LOCAL_TRIS}."
                    )
        has_sticky_normals = self._adhesion_model is not None and self._adhesion_model.has_sticky_normals
        n_halfplanes = len(halfplanes_element_idx)
        has_halfplanes = n_halfplanes > 0

        if not has_adhesion:
            self._dummy_adhesion_slots = CowAdhesionSlots(sizes={COW_ADHESION_SLOTS: 2})
            self._dummy_adhesion_status = CowAdhesionStatus()
            kernel_init_cow_adhesion_slots(self._dummy_adhesion_slots, self._dummy_adhesion_status)
        else:
            self._dummy_adhesion_slots = None
            self._dummy_adhesion_status = None

        self.contact_config = CowContactConfig(
            has_halfplanes=has_halfplanes,
            has_screw_paths=has_screw_paths,
            has_adhesion=has_adhesion,
            has_sticky_normals=has_sticky_normals,
        )

        mu_t = _to_device_tensor(element_pairs_friction_mu, gs.tc_float)
        res_t = _to_device_tensor(element_pairs_resistance, gs.tc_float)
        self.contact_info = CowContactInfo(
            sizes={
                COW_HALFPLANES: max(n_halfplanes, 1),
                COW_PARTITIONS: 2,
                CONTACT_ELEMENTS: int(res_t.shape[0]),
            },
            values={
                "n_halfplanes": n_halfplanes,
                "substep_dt": substep_dt,
                "friction_eps_v": 1e-2,
                "ccd_eta": 0.2,
                "ccd_max_iterations": 50000,
                "hessian_clamp_ratio": 1e-6,
                "mollifier_ratio": 1e-3,
                "projection_rank_tolerance": 1e-12,
                "projection_eigen_tolerance": 1e-15,
                "projection_max_sweeps": 12,
                "ee_parallel_tolerance": 1e-6,
                "friction_parallel_ratio": 1e-3,
                "intersection_tolerance": 1e-12,
                "kappa_gap_ratio": 0.01,
                "kappa_grow": 2.0,
                "kappa_max_scale": 128.0,
                "kappa_calm_time": 0.3,
                "kappa_relax_time": 0.4,
                "kappa_hysteresis": 2.0,
                "min_gap_unrecorded": float(torch.finfo(gs.tc_float).max),
                "normal_norm_ratio_min": 1e-6,
            },
            unused={HALFPLANES_LABEL: not has_halfplanes},
        )
        with torch.inference_mode(False), torch.no_grad():
            qd_from_torch(self.contact_info.element_pairs.friction_mu, mu_t)
            qd_from_torch(self.contact_info.element_pairs.resistance, res_t)
            qd_from_torch(
                self.contact_info.partitions_is_screw_path,
                torch.tensor([False, has_screw_paths], dtype=gs.tc_bool, device=gs.device),
            )
            if has_halfplanes:
                qd_from_torch(
                    self.contact_info.halfplanes_element_idx,
                    torch.tensor([int(h) for h in halfplanes_element_idx], dtype=gs.tc_int, device=gs.device),
                )

        # Dummy halfplane tensors for callers without halfplanes
        self._dummy_halfplanes = CowDummyHalfplanes(sizes={COW_HALFPLANES: max(n_envs, 1)})
        self.dummy_halfplanes_pos = self._dummy_halfplanes.pos
        self.dummy_halfplanes_normal = self._dummy_halfplanes.normal

        self.surface = CowContactSurface(
            self._n_regions,
            n_envs,
            self._region_templates,
            has_sticky_normals=has_sticky_normals,
            has_screw_paths=has_screw_paths,
            n_halfplanes=n_halfplanes,
        )

        # Device-resident topology mirrors on gs.device
        with torch.inference_mode(False), torch.no_grad():
            self._template_n_verts = torch.tensor(
                [len(t.surface.vertices_body_idx) for t in self._region_templates],
                dtype=gs.tc_int,
                device=gs.device,
            )
            self._template_n_tris = torch.tensor(
                [len(t.surface.triangles_verts_idx) for t in self._region_templates],
                dtype=gs.tc_int,
                device=gs.device,
            )
            self._template_n_edges = torch.tensor(
                [len(t.surface.edges_verts_idx) for t in self._region_templates],
                dtype=gs.tc_int,
                device=gs.device,
            )
            self._env_is_mutated = torch.zeros((n_envs,), dtype=gs.tc_bool, device=gs.device)
            self._n_verts = self._template_n_verts[:, None].expand(self._n_regions, n_envs).clone()
            self._n_tris = self._template_n_tris[:, None].expand(self._n_regions, n_envs).clone()
            self._n_edges = self._template_n_edges[:, None].expand(self._n_regions, n_envs).clone()

            # Check whether Region 0 triangles all share one positive tag (e.g. rigid proxies only, tag 1)
            r0_tags = self._template_tags[0]
            r0_same_pos_tag = r0_tags.numel() > 0 and bool(((r0_tags > 0) & (r0_tags == r0_tags[0])).all().item())

        pair_cap = INIT_PAIR_CAPACITY_PER_ENV * max(n_envs, 1) if init_pair_capacity is None else init_pair_capacity
        hits_cap = 4 * pair_cap if init_bvh_hits_capacity is None else init_bvh_hits_capacity
        proxy_cap = max(pair_cap, 1) if init_proxy_blocks_capacity is None else init_proxy_blocks_capacity

        self.broad_phase = CowEFBroadPhase(
            self._n_regions,
            n_envs,
            init_hits_capacity=hits_cap,
            region0_all_same_positive_tag=r0_same_pos_tag,
            retire=self.retire,
        )
        self.mutated_verts_schedule = RangeWorkSchedule(self._n_regions, n_envs)
        self.mutated_tris_schedule = RangeWorkSchedule(self._n_regions, n_envs)

        self.pairs = self._alloc_pairs(max(pair_cap, 1))
        self.lagged_pairs = self._alloc_lagged_pairs(max(pair_cap, 1))
        self.proxy_blocks = self._alloc_proxy_blocks(max(proxy_cap, 1))

        # Reusable scratch BVH and mask for pure-device find_staged_intersections (lazily allocated)
        self._check_bvh: RegionBVH | None = None
        self._check_bvh_mask: CowCheckMask | None = None

        # Pending staging metadata: (pending_mutated, pending_n_verts, pending_n_tris, pending_n_edges, staged_slots)
        self._staged_meta: (
            tuple[
                torch.Tensor,
                torch.Tensor,
                torch.Tensor,
                torch.Tensor,
                dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
            ]
            | None
        ) = None

    def _alloc_pairs(self, capacity: int) -> CowContactPairs:
        pairs = CowContactPairs(sizes={COW_PT_PAIRS: capacity, COW_EE_PAIRS: capacity})
        pairs.n_pairs.fill(0)
        pairs.summary.fill(0)
        return pairs

    def _alloc_lagged_pairs(self, capacity: int) -> CowLaggedPairs:
        lagged = CowLaggedPairs(sizes={COW_PT_PAIRS: capacity, COW_EE_PAIRS: capacity})
        lagged.n_pairs.fill(0)
        return lagged

    def _alloc_proxy_blocks(self, capacity: int) -> CowProxyBlocks:
        pb = CowProxyBlocks(sizes={COW_PROXY_BLOCKS: capacity})
        pb.n_blocks.fill(0)
        pb.n_fem_triplets.fill(0)
        return pb

    def retire(self, struct: Data) -> None:
        """Free state arrays of a replaced dynamic `Data` struct and retain its Python shell until `destroy`."""
        for _, array in iter_state_arrays(struct):
            qd_destroy_data(array)
        self._retired.append(struct)

    @property
    def adhesion_model(self) -> CowAdhesionModel | None:
        """The region-aware RCC adhesion model, or None when adhesion is disabled."""
        return self._adhesion_model

    @property
    def env_is_mutated(self) -> torch.Tensor:
        """Read-only boolean mask of environments currently tracked in CoW storage on `gs.device`."""
        return self._env_is_mutated

    @property
    def n_verts(self) -> torch.Tensor:
        """Vertex counts of shape `(n_regions, n_envs)` on `gs.device`."""
        return self._n_verts

    @property
    def n_tris(self) -> torch.Tensor:
        """Triangle counts of shape `(n_regions, n_envs)` on `gs.device`."""
        return self._n_tris

    @property
    def n_edges(self) -> torch.Tensor:
        """Edge counts of shape `(n_regions, n_envs)` on `gs.device`."""
        return self._n_edges

    @property
    def dynamic(self) -> CowContactDynamic:
        """Current dynamically grown CoW contact buffers for kernel launch (`qd.RuntimeTyped`)."""
        if self._adhesion_model is not None and self.contact_config.has_adhesion:
            adhesion_dyn = self._adhesion_model.dynamic
        else:
            assert self._dummy_adhesion_slots is not None and self._dummy_adhesion_status is not None
            adhesion_dyn = CowAdhesionDynamic(slots=self._dummy_adhesion_slots, status=self._dummy_adhesion_status)
        s = self.surface
        return CowContactDynamic(
            vert_thickness=s.vert_thickness.dynamic,
            vert_d_hat=s.vert_d_hat.dynamic,
            vert_area_weight=s.vert_area_weight.dynamic,
            vert_element_idx=s.vert_element_idx.dynamic,
            vert_body_idx=s.vert_body_idx.dynamic,
            vert_tag=s.vert_tag.dynamic,
            vert_partition_idx=s.vert_partition_idx.dynamic,
            edge_verts_idx=s.edge_verts_idx.dynamic,
            edge_area_weight=s.edge_area_weight.dynamic,
            edge_rest_length_sq=s.edge_rest_length_sq.dynamic,
            edge_owned_verts_idx=s.edge_owned_verts_idx.dynamic,
            tri_verts_idx=s.tri_verts_idx.dynamic,
            tri_area_weight=s.tri_area_weight.dynamic,
            tri_owned_edges_idx=s.tri_owned_edges_idx.dynamic,
            tri_is_shell=s.tri_is_shell.dynamic,
            pos=s.pos.dynamic,
            pos_lagged=s.pos_lagged.dynamic,
            displacement=s.displacement.dynamic,
            is_fixed=s.is_fixed.dynamic,
            dof_idx=s.dof_idx.dynamic,
            gradient=s.gradient.dynamic,
            kappa_scale=s.kappa_scale.dynamic,
            kappa_calm=s.kappa_calm.dynamic,
            kappa_frame_min_gap=s.kappa_frame_min_gap.dynamic,
            kappa_iter_min_gap=s.kappa_iter_min_gap.dynamic,
            normal_sum=s.normal_sum.dynamic,
            normal_norm_sum=s.normal_norm_sum.dynamic,
            normal=s.normal.dynamic,
            screw_pivot=s.screw_pivot.dynamic,
            screw_pivot_disp=s.screw_pivot_disp.dynamic,
            screw_rotation=s.screw_rotation.dynamic,
            halfplane_friction_force=s.halfplane_friction_force.dynamic,
            mutated_verts_schedule=self.mutated_verts_schedule.state,
            mutated_tris_schedule=self.mutated_tris_schedule.state,
            bvh=self.broad_phase.bvh.dynamic,
            bvh_masks=self.broad_phase.masks,
            pairs=self.pairs,
            lagged_pairs=self.lagged_pairs,
            proxy_blocks=self.proxy_blocks,
            adhesion=adhesion_dyn,
        )

    def iter_fixed_data(self) -> Iterator[DataItem | ConfigItem]:
        """Yield fixed-size Data structs owned by the CoW contact system."""
        yield from iter_data(self, "contact_info")
        if self._adhesion_model is not None and self._owns_adhesion_model:
            yield from self._adhesion_model.iter_fixed_data()

    # ---------------------- capacity growth helpers ------------------------------------

    def _grown_capacity(self, count: int, capacity: int) -> int:
        return max(math.ceil(count * PAIR_GROW_FACTOR), capacity)

    def grow_search(self) -> bool:
        """Grow broad-phase hits/frontier and candidate pair buffers after `SEARCH_OVERFLOW` or `TRUNCATED`."""
        with torch.inference_mode(False), torch.no_grad():
            n_bvh_hits, n_truncated, n_frontier_max, n_pt, n_ee = qd_to_torch(self.pairs.summary, copy=False).tolist()
        grew = self.broad_phase.bvh.grow_hits(int(n_bvh_hits))
        if int(n_truncated) > 0:
            grew = self.broad_phase.bvh.grow_frontier(int(n_frontier_max)) or True
        pair_cap = self.pairs.pt_idx.shape[0]
        if max(int(n_pt), int(n_ee)) > pair_cap:
            self.retire(self.pairs)
            self.pairs = self._alloc_pairs(self._grown_capacity(max(int(n_pt), int(n_ee)), pair_cap))
            grew = True
        return grew

    def ensure_lagged_capacity(self) -> None:
        """Ensure `lagged_pairs` can hold every candidate pair from the start-of-substep unswept search."""
        with torch.inference_mode(False), torch.no_grad():
            needed = max(int(v) for v in qd_to_torch(self.pairs.n_pairs, copy=False).tolist())
        capacity = max(self.pairs.pt_idx.shape[0], needed)
        if self.lagged_pairs.pt_idx.shape[0] < capacity:
            self.retire(self.lagged_pairs)
            self.lagged_pairs = self._alloc_lagged_pairs(capacity)

    def ensure_proxy_blocks_capacity(self, min_capacity: int | None = None) -> None:
        """Ensure `proxy_blocks` holds at least `min_capacity` (or the worst-case bound of current pairs)."""
        if min_capacity is None:
            with torch.inference_mode(False), torch.no_grad():
                n_live = qd_to_torch(self.pairs.n_pairs, copy=False)
                n_lag = qd_to_torch(self.lagged_pairs.n_pairs, copy=False)
                min_capacity = 10 * int((n_live.sum() + n_lag.sum()).item())
        cap = self.proxy_blocks.entry_idx.shape[0]
        if min_capacity > cap:
            self.retire(self.proxy_blocks)
            self.proxy_blocks = self._alloc_proxy_blocks(self._grown_capacity(min_capacity, cap))

    def grow_proxy_blocks(self) -> bool:
        """Grow `proxy_blocks` if the last assembly overflowed its capacity, returning whether it grew."""
        with torch.inference_mode(False), torch.no_grad():
            n_needed = int(qd_to_torch(self.proxy_blocks.n_blocks, copy=False).item())
        cap = self.proxy_blocks.entry_idx.shape[0]
        if n_needed > cap:
            self.retire(self.proxy_blocks)
            self.proxy_blocks = self._alloc_proxy_blocks(self._grown_capacity(n_needed, cap))
            return True
        return False

    # ---------------------- transactional retopology & reset ---------------------------

    def _stage_state_columns(
        self,
        r: int,
        env: int,
        pos: torch.Tensor,
        pos_lagged: torch.Tensor,
        kappa_scale: torch.Tensor,
        kappa_calm: torch.Tensor,
        is_fixed: torch.Tensor,
        *,
        displacement: torch.Tensor | None = None,
        dof_idx: torch.Tensor | None = None,
        frame_min_gap: torch.Tensor | None = None,
        iter_min_gap: torch.Tensor | None = None,
    ) -> None:
        n_v = int(pos.shape[0])
        s = self.surface
        unrecorded = float(torch.finfo(gs.tc_float).max)
        with torch.inference_mode(False), torch.no_grad():
            zero_vec = torch.zeros((n_v, 3), dtype=gs.tc_float, device=gs.device)
            disp_t = zero_vec if displacement is None else _to_device_tensor(displacement, gs.tc_float)
            dof_t = (
                torch.full((n_v,), -1, dtype=gs.tc_int, device=gs.device)
                if dof_idx is None
                else _to_device_tensor(dof_idx, gs.tc_int)
            )
            fg_t = (
                torch.full((n_v,), unrecorded, dtype=gs.tc_float, device=gs.device)
                if frame_min_gap is None
                else _to_device_tensor(frame_min_gap, gs.tc_float)
            )
            ig_t = (
                torch.full((n_v,), unrecorded, dtype=gs.tc_float, device=gs.device)
                if iter_min_gap is None
                else _to_device_tensor(iter_min_gap, gs.tc_float)
            )

            for col, data in (
                (s.pos, _to_device_tensor(pos, gs.tc_float)),
                (s.pos_lagged, _to_device_tensor(pos_lagged, gs.tc_float)),
                (s.displacement, disp_t),
                (s.is_fixed, _to_device_tensor(is_fixed, gs.tc_bool)),
                (s.dof_idx, dof_t),
                (s.gradient, zero_vec),
                (s.kappa_scale, _to_device_tensor(kappa_scale, gs.tc_float)),
                (s.kappa_calm, _to_device_tensor(kappa_calm, gs.tc_int)),
                (s.kappa_frame_min_gap, fg_t),
                (s.kappa_iter_min_gap, ig_t),
            ):
                col.stage_next(r, env, n_v)
                if n_v > 0:
                    col.write_staged(r, env, data)

            if s.has_sticky_normals:
                zero_scalar = torch.zeros((n_v,), dtype=gs.tc_float, device=gs.device)
                for col, data in (
                    (s.normal_sum, zero_vec),
                    (s.normal_norm_sum, zero_scalar),
                    (s.normal, zero_vec),
                ):
                    col.stage_next(r, env, n_v)
                    if n_v > 0:
                        col.write_staged(r, env, data)

            if s.has_screw_paths:
                for col in (s.screw_pivot, s.screw_pivot_disp, s.screw_rotation):
                    col.stage_next(r, env, n_v)
                    if n_v > 0:
                        col.write_staged(r, env, zero_vec)

            if s.n_halfplanes > 0:
                n_hp_entries = n_v * s.n_halfplanes
                s.halfplane_friction_force.stage_next(r, env, n_hp_entries)
                if n_hp_entries > 0:
                    s.halfplane_friction_force.write_staged(
                        r, env, torch.zeros((n_hp_entries,), dtype=gs.tc_float, device=gs.device)
                    )

    def _stage_topology_columns(self, r: int, env: int, derived: DerivedShellRegion) -> torch.Tensor:
        tmpl = self._region_templates[r]
        s = self.surface
        n_v = int(derived.vertices_area_weight.shape[0])
        n_e = int(derived.edges_verts_idx.shape[0])
        n_t = int(derived.triangles_verts_idx.shape[0])

        with torch.inference_mode(False), torch.no_grad():
            tags_t = torch.full((n_v,), tmpl.tag, dtype=gs.tc_int, device=gs.device)
            for col, data in (
                (s.vert_thickness, torch.full((n_v,), tmpl.contact_thickness, dtype=gs.tc_float, device=gs.device)),
                (s.vert_d_hat, torch.full((n_v,), tmpl.d_hat, dtype=gs.tc_float, device=gs.device)),
                (s.vert_area_weight, derived.vertices_area_weight),
                (s.vert_element_idx, torch.full((n_v,), tmpl.element_idx, dtype=gs.tc_int, device=gs.device)),
                (s.vert_body_idx, torch.full((n_v,), tmpl.body_idx, dtype=gs.tc_int, device=gs.device)),
                (s.vert_tag, tags_t),
                (s.vert_partition_idx, torch.full((n_v,), FEM_PARTITION_IDX, dtype=gs.tc_int, device=gs.device)),
            ):
                col.stage_next(r, env, n_v)
                if n_v > 0:
                    col.write_staged(r, env, data)

            for col, data in (
                (s.edge_verts_idx, derived.edges_verts_idx),
                (s.edge_area_weight, derived.edges_area_weight),
                (s.edge_rest_length_sq, derived.edges_rest_length_sq),
                (s.edge_owned_verts_idx, derived.edges_owned_verts_idx),
            ):
                col.stage_next(r, env, n_e)
                if n_e > 0:
                    col.write_staged(r, env, data)

            for col, data in (
                (s.tri_verts_idx, derived.triangles_verts_idx),
                (s.tri_area_weight, derived.triangles_area_weight),
                (s.tri_owned_edges_idx, derived.triangles_owned_edges_idx),
                (s.tri_is_shell, torch.ones((n_t,), dtype=gs.tc_bool, device=gs.device)),
            ):
                col.stage_next(r, env, n_t)
                if n_t > 0:
                    col.write_staged(r, env, data)
            return tags_t

    def _read_clean_region_state(
        self, r: int, env: int, clean_contact_state: ContactState | Mapping | None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Extract `(pos, pos_lagged, kappa_scale, kappa_calm, frame_min_gap, iter_min_gap, is_fixed)` on `gs.device`."""
        n_v = int(self._template_n_verts[r].item())
        unrecorded = float(torch.finfo(gs.tc_float).max)
        with torch.inference_mode(False), torch.no_grad():
            if n_v == 0:
                return (
                    torch.empty((0, 3), dtype=gs.tc_float, device=gs.device),
                    torch.empty((0, 3), dtype=gs.tc_float, device=gs.device),
                    torch.empty((0,), dtype=gs.tc_float, device=gs.device),
                    torch.empty((0,), dtype=gs.tc_int, device=gs.device),
                    torch.empty((0,), dtype=gs.tc_float, device=gs.device),
                    torch.empty((0,), dtype=gs.tc_float, device=gs.device),
                    torch.empty((0,), dtype=gs.tc_bool, device=gs.device),
                )
            if clean_contact_state is None:
                rest_t = self._template_rest_pos[r]
                pos = torch.zeros((n_v, 3), dtype=gs.tc_float, device=gs.device) if rest_t is None else rest_t.clone()
                return (
                    pos,
                    pos.clone(),
                    torch.ones((n_v,), dtype=gs.tc_float, device=gs.device),
                    torch.zeros((n_v,), dtype=gs.tc_int, device=gs.device),
                    torch.full((n_v,), unrecorded, dtype=gs.tc_float, device=gs.device),
                    torch.full((n_v,), unrecorded, dtype=gs.tc_float, device=gs.device),
                    torch.zeros((n_v,), dtype=gs.tc_bool, device=gs.device),
                )
            if isinstance(clean_contact_state, Mapping):
                entry = clean_contact_state[(r, env)]
                pos = _to_device_tensor(entry["pos"], gs.tc_float)
                pos_lagged = (
                    pos.clone() if "pos_lagged" not in entry else _to_device_tensor(entry["pos_lagged"], gs.tc_float)
                )
                kappa_scale = (
                    torch.ones((n_v,), dtype=gs.tc_float, device=gs.device)
                    if "kappa_scale" not in entry
                    else _to_device_tensor(entry["kappa_scale"], gs.tc_float)
                )
                kappa_calm = (
                    torch.zeros((n_v,), dtype=gs.tc_int, device=gs.device)
                    if "kappa_calm" not in entry
                    else _to_device_tensor(entry["kappa_calm"], gs.tc_int)
                )
                frame_min_gap = (
                    torch.full((n_v,), unrecorded, dtype=gs.tc_float, device=gs.device)
                    if "kappa_frame_min_gap" not in entry
                    else _to_device_tensor(entry["kappa_frame_min_gap"], gs.tc_float)
                )
                iter_min_gap = (
                    torch.full((n_v,), unrecorded, dtype=gs.tc_float, device=gs.device)
                    if "kappa_iter_min_gap" not in entry
                    else _to_device_tensor(entry["kappa_iter_min_gap"], gs.tc_float)
                )
                is_fixed = (
                    torch.zeros((n_v,), dtype=gs.tc_bool, device=gs.device)
                    if "is_fixed" not in entry
                    else _to_device_tensor(entry["is_fixed"], gs.tc_bool)
                )
                return pos, pos_lagged, kappa_scale, kappa_calm, frame_min_gap, iter_min_gap, is_fixed

            # Standard ContactState from ContactSystem
            v_idx = self._clean_vert_indices[r]
            pos = qd_to_torch(clean_contact_state.vertices.pos, copy=False)[v_idx, env].contiguous()
            pos_lagged = qd_to_torch(clean_contact_state.vertices.pos_lagged, copy=False)[v_idx, env].contiguous()
            kappa_scale = qd_to_torch(clean_contact_state.vertices_kappa.scale, copy=False)[v_idx, env].contiguous()
            kappa_calm = qd_to_torch(clean_contact_state.vertices_kappa.calm, copy=False)[v_idx, env].contiguous()
            frame_min_gap = qd_to_torch(clean_contact_state.vertices_kappa.frame_min_gap, copy=False)[
                v_idx, env
            ].contiguous()
            iter_min_gap = qd_to_torch(clean_contact_state.vertices_kappa.iter_min_gap, copy=False)[
                v_idx, env
            ].contiguous()
            is_fixed = qd_to_torch(clean_contact_state.vertices.is_fixed, copy=False)[v_idx, env].contiguous()
            return pos, pos_lagged, kappa_scale, kappa_calm, frame_min_gap, iter_min_gap, is_fixed

    def _clear_transient_counts(self) -> None:
        """Zero dynamic pair and proxy-block counts so stale mutated pairs never leak across topology transitions."""
        self.pairs.n_pairs.fill(0)
        self.pairs.summary.fill(0)
        self.lagged_pairs.n_pairs.fill(0)
        self.proxy_blocks.n_blocks.fill(0)
        self.proxy_blocks.n_fem_triplets.fill(0)

    def stage_commit(
        self,
        transforms: Mapping[tuple[int, int], ValidatedTransform],
        clean_contact_state: ContactState | Mapping | None = None,
        clean_adhesion_slots: AdhesionSlots | None = None,
        *,
        clean_adhesion_info: AdhesionInfo | None = None,
        force_mutated_envs: Sequence[int] = (),
    ) -> None:
        """Stage a transactional topology commit for dirty `(region, env)` slots without mutating live buffers.

        For environments transitioning `Clean -> Mutated`, forks all regions `0..R-1` into private per-env state
        columns (preserving `kappa_scale`, `kappa_calm`, `kappa_frame_min_gap`, `kappa_iter_min_gap`, `pos`,
        `pos_lagged`, and seeding clean RCC adhesion beta if `clean_adhesion_slots` is given), while untouched regions
        keep sharing their template topology with zero copy. For dirty regions, derives new surface topology via
        device `derive_shell_region` and migrates vertex state via `apply_coo_spmv`.
        """
        assert self._staged_meta is None, "A topology commit is already staged."
        for region, env in transforms:
            if not (1 <= region < self._n_regions and 0 <= env < self._n_envs):
                raise ValueError(f"Slot (region={region}, env={env}) is out of mutable region range.")
            if self.contact_config.has_adhesion:
                vt = transforms[(region, env)]
                if vt.n_new_verts > MAX_ADHESION_LOCAL_VERTS:
                    raise ValueError(
                        f"Region {region} env {env} n_verts={vt.n_new_verts} exceeds adhesion bit budget "
                        f"{MAX_ADHESION_LOCAL_VERTS}."
                    )
                if vt.n_new_tris > MAX_ADHESION_LOCAL_TRIS:
                    raise ValueError(
                        f"Region {region} env {env} n_tris={vt.n_new_tris} exceeds adhesion bit budget "
                        f"{MAX_ADHESION_LOCAL_TRIS}."
                    )

        touched_envs = sorted({int(env) for _, env in transforms} | {int(e) for e in force_mutated_envs})
        with torch.inference_mode(False), torch.no_grad():
            mutated_list = self._env_is_mutated.tolist()
            newly_mutated_envs = [env for env in touched_envs if not mutated_list[env]]

            pending_mutated = self._env_is_mutated.clone()
            pending_n_verts = self._n_verts.clone()
            pending_n_tris = self._n_tris.clone()
            pending_n_edges = self._n_edges.clone()
            staged_slots: dict[
                tuple[int, int], tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
            ] = {}

        staged_ok = False
        try:
            with torch.inference_mode(False), torch.no_grad():
                for env in touched_envs:
                    was_mutated = bool(mutated_list[env])
                    pending_mutated[env] = True
                    for r in range(self._n_regions):
                        vt = transforms.get((r, env))
                        if vt is None:
                            # Untouched region: only fork per-env private state when transitioning Clean -> Mutated
                            if not was_mutated:
                                pos, pos_lagged, k_scale, k_calm, k_frame_gap, k_iter_gap, is_fixed = (
                                    self._read_clean_region_state(r, env, clean_contact_state)
                                )
                                self._stage_state_columns(
                                    r,
                                    env,
                                    pos,
                                    pos_lagged,
                                    k_scale,
                                    k_calm,
                                    is_fixed,
                                    frame_min_gap=k_frame_gap,
                                    iter_min_gap=k_iter_gap,
                                )
                                staged_slots[(r, env)] = (
                                    pos,
                                    self._template_edges[r],
                                    self._template_tris[r],
                                    self.surface.template_tris_owned[r],
                                    self._template_tags[r],
                                )
                            continue

                        # Dirty mutable region: derive new shell surface topology and migrate per-env state on gs.device
                        tmpl = self._region_templates[r]
                        if vt.n_new_tris == 0:
                            derived = _empty_derived_shell_region()
                        else:
                            derived = derive_shell_region(
                                vt.new_rest_pos,
                                vt.new_tris,
                                thickness=tmpl.shell_thickness,
                                rho=tmpl.rho,
                                bending=tmpl.bending,
                                bending_E=tmpl.bending_E,
                            )

                        if was_mutated:
                            old_pos = self.surface.pos.read_slice_torch(r, env)
                            old_pos_lagged = self.surface.pos_lagged.read_slice_torch(r, env)
                            old_k_scale = self.surface.kappa_scale.read_slice_torch(r, env)
                            old_k_calm = self.surface.kappa_calm.read_slice_torch(r, env)
                            old_k_frame_gap = self.surface.kappa_frame_min_gap.read_slice_torch(r, env)
                            old_k_iter_gap = self.surface.kappa_iter_min_gap.read_slice_torch(r, env)
                            old_is_fixed = self.surface.is_fixed.read_slice_torch(r, env)
                        else:
                            (
                                old_pos,
                                old_pos_lagged,
                                old_k_scale,
                                old_k_calm,
                                old_k_frame_gap,
                                old_k_iter_gap,
                                old_is_fixed,
                            ) = self._read_clean_region_state(r, env, clean_contact_state)

                        n_new_v = vt.n_new_verts
                        if n_new_v == 0:
                            new_pos = torch.empty((0, 3), dtype=gs.tc_float, device=gs.device)
                            new_pos_lagged = torch.empty((0, 3), dtype=gs.tc_float, device=gs.device)
                            new_k_scale = torch.empty((0,), dtype=gs.tc_float, device=gs.device)
                            new_k_calm = torch.empty((0,), dtype=gs.tc_int, device=gs.device)
                            new_k_frame_gap = torch.empty((0,), dtype=gs.tc_float, device=gs.device)
                            new_k_iter_gap = torch.empty((0,), dtype=gs.tc_float, device=gs.device)
                            new_is_fixed = torch.empty((0,), dtype=gs.tc_bool, device=gs.device)
                        else:
                            new_pos = apply_coo_spmv(vt.wv_row, vt.wv_col, vt.wv_val, n_new_v, old_pos)
                            new_pos_lagged = apply_coo_spmv(vt.wv_row, vt.wv_col, vt.wv_val, n_new_v, old_pos_lagged)
                            dom = vt.dominant_v_parent.to(dtype=torch.int64)
                            new_k_scale = old_k_scale[dom]
                            new_k_calm = old_k_calm[dom]
                            new_k_frame_gap = old_k_frame_gap[dom]
                            new_k_iter_gap = old_k_iter_gap[dom]
                            new_is_fixed = old_is_fixed[dom]

                        tags_t = self._stage_topology_columns(r, env, derived)
                        self._stage_state_columns(
                            r,
                            env,
                            new_pos,
                            new_pos_lagged,
                            new_k_scale,
                            new_k_calm,
                            new_is_fixed,
                            frame_min_gap=new_k_frame_gap,
                            iter_min_gap=new_k_iter_gap,
                        )
                        staged_slots[(r, env)] = (
                            new_pos,
                            derived.edges_verts_idx,
                            derived.triangles_verts_idx,
                            derived.triangles_owned_edges_idx,
                            tags_t,
                        )
                        pending_n_verts[r, env] = n_new_v
                        pending_n_tris[r, env] = int(derived.triangles_verts_idx.shape[0])
                        pending_n_edges[r, env] = int(derived.edges_verts_idx.shape[0])

                # Stage work schedules over mutated envs
                self.mutated_verts_schedule.stage(torch.where(pending_mutated[None, :], pending_n_verts, 0))
                self.mutated_tris_schedule.stage(torch.where(pending_mutated[None, :], pending_n_tris, 0))

            # Precompute BVH layout and kept-slice move indices during Phase 2 so Phase 3 performs zero allocations
            self.broad_phase.stage_layout(pending_n_tris, pending_mutated)
            self.surface.prepare_all()

            # Stage RCC adhesion seeding & topology migration
            if self._adhesion_model is not None and self.contact_config.has_adhesion:
                seed_entries = None
                if clean_adhesion_slots is not None and clean_adhesion_info is not None and newly_mutated_envs:
                    seed_entries = extract_clean_entries(
                        newly_mutated_envs,
                        clean_adhesion_slots,
                        clean_adhesion_info,
                        self._region_of_global_vert,
                        self._local_vert_of_global,
                        self._region_of_global_tri,
                        self._local_tri_of_global,
                    )
                self._adhesion_model.stage_commit_migration(transforms, seed_entries=seed_entries)

            self._staged_meta = (pending_mutated, pending_n_verts, pending_n_tris, pending_n_edges, staged_slots)
            staged_ok = True
        finally:
            if not staged_ok:
                self.abort_staged()

    def commit_staged(self) -> None:
        """Publish all staged CoW columns, work schedules, RegionBVH layout, and adhesion table with zero allocs."""
        assert self._staged_meta is not None
        pending_mutated, pending_n_verts, pending_n_tris, pending_n_edges, _staged_slots = self._staged_meta
        self.surface.commit_all()
        self.mutated_verts_schedule.commit()
        self.mutated_tris_schedule.commit()
        if self._adhesion_model is not None and self.contact_config.has_adhesion:
            self._adhesion_model.commit_migration()
        self._env_is_mutated = pending_mutated
        self._n_verts = pending_n_verts
        self._n_tris = pending_n_tris
        self._n_edges = pending_n_edges
        self._staged_meta = None
        self.broad_phase.commit_layout()
        self._clear_transient_counts()

    def abort_staged(self) -> None:
        """Discard all staged topology, state, schedule, BVH layout, and adhesion changes."""
        self.surface.abort_all()
        self.mutated_verts_schedule.abort()
        self.mutated_tris_schedule.abort()
        if self._adhesion_model is not None and self.contact_config.has_adhesion:
            self._adhesion_model.abort_migration()
        self._staged_meta = None
        self.broad_phase.abort_layout()

    def reset_envs(self, envs_idx: Sequence[int] | torch.Tensor | None = None) -> None:
        """Return `envs_idx` (or all environments when None) to clean state, freeing their CoW slices and adhesion."""
        assert self._staged_meta is None, "Cannot reset environments while a commit is staged."
        with torch.inference_mode(False), torch.no_grad():
            if envs_idx is None:
                idx = torch.arange(self._n_envs, dtype=torch.int64, device=gs.device)
            elif isinstance(envs_idx, torch.Tensor):
                idx = torch.unique(_to_device_tensor(envs_idx, torch.int64).reshape(-1))
            else:
                idx = torch.unique(torch.tensor([int(e) for e in envs_idx], dtype=torch.int64, device=gs.device))
            if idx.numel() == 0:
                return
            if bool(((idx < 0) | (idx >= self._n_envs)).any().item()):
                raise ValueError(f"Environments to reset must lie in [0, {self._n_envs}), got {idx.tolist()}.")
            idx_list = idx.tolist()

        for env in idx_list:
            self.surface.revert_env(env)
        self.surface.commit_all()

        with torch.inference_mode(False), torch.no_grad():
            self._env_is_mutated[idx] = False
            self._n_verts[:, idx] = self._template_n_verts[:, None]
            self._n_tris[:, idx] = self._template_n_tris[:, None]
            self._n_edges[:, idx] = self._template_n_edges[:, None]

            self.mutated_verts_schedule.stage(torch.where(self._env_is_mutated[None, :], self._n_verts, 0))
            self.mutated_verts_schedule.commit()
            self.mutated_tris_schedule.stage(torch.where(self._env_is_mutated[None, :], self._n_tris, 0))
            self.mutated_tris_schedule.commit()
        self.broad_phase.update_layout(self._n_tris, self._env_is_mutated)
        self._clear_transient_counts()

        if self._adhesion_model is not None and self.contact_config.has_adhesion:
            self._adhesion_model.reset_envs(idx)

    def destroy(self) -> None:
        """Free all CoW columns, RegionBVH pools, scratch check BVH, pair/block buffers, and owned adhesion model."""
        self.abort_staged()
        self.surface.destroy()
        self.broad_phase.destroy()
        if self._check_bvh is not None:
            self._check_bvh.destroy()
            self._check_bvh = None
        for struct in (
            self.pairs,
            self.lagged_pairs,
            self.proxy_blocks,
            self._dummy_halfplanes,
            self._dummy_adhesion_slots,
            self._dummy_adhesion_status,
            self._check_bvh_mask,
        ):
            if struct is not None:
                self.retire(struct)
        self._check_bvh_mask = None
        self._retired.clear()
        if self._adhesion_model is not None and self._owns_adhesion_model:
            self._adhesion_model.destroy()

    # ---------------------- device model evaluation helpers (@qd.func) ------------------

    @qd.func
    def _func_halfplanes_terms(
        self,
        i_r: int,
        i_b: int,
        i_v: int,
        contact_cow_dyn: qd.RuntimeTyped,
        halfplanes_pos: qd.Tensor,
        halfplanes_normal: qd.Tensor,
        is_assembly: qd.template(),
    ):
        """Compute barrier and lagged friction terms of one mutated FEM vertex against all fixed scene halfplanes."""
        n_envs = qd.static(self._n_envs)
        n_hp = self.contact_info.n_halfplanes[None]
        pos_begin, _ = func_cow_slice(contact_cow_dyn.pos, i_r, i_b, n_envs)
        pl_begin, _ = func_cow_slice(contact_cow_dyn.pos_lagged, i_r, i_b, n_envs)
        th_begin, _ = func_cow_slice(contact_cow_dyn.vert_thickness, i_r, i_b, n_envs)
        dh_begin, _ = func_cow_slice(contact_cow_dyn.vert_d_hat, i_r, i_b, n_envs)
        ks_begin, _ = func_cow_slice(contact_cow_dyn.kappa_scale, i_r, i_b, n_envs)
        el_begin, _ = func_cow_slice(contact_cow_dyn.vert_element_idx, i_r, i_b, n_envs)
        aw_begin, _ = func_cow_slice(contact_cow_dyn.vert_area_weight, i_r, i_b, n_envs)
        hp_begin, _ = func_cow_slice(contact_cow_dyn.halfplane_friction_force, i_r, i_b, n_envs)

        x = contact_cow_dyn.pos.pool.data[pos_begin + i_v]
        x_lagged = contact_cow_dyn.pos_lagged.pool.data[pl_begin + i_v]
        thickness = contact_cow_dyn.vert_thickness.pool.data[th_begin + i_v]
        d_hat = contact_cow_dyn.vert_d_hat.pool.data[dh_begin + i_v]
        kappa_scale = contact_cow_dyn.kappa_scale.pool.data[ks_begin + i_v]
        i_e_v = contact_cow_dyn.vert_element_idx.pool.data[el_begin + i_v]
        eps_vh = self.contact_info.friction_eps_v[None] * self.contact_info.substep_dt[None]

        energy = gs.qd_float(0.0)
        gradient = qd.Vector.zero(gs.qd_float, 3)
        hessian = qd.Matrix.zero(gs.qd_float, 3, 3)
        for i_h in range(n_hp):
            i_e_h = self.contact_info.halfplanes_element_idx[i_h]
            kappa = kappa_scale * self.contact_info.element_pairs.resistance[i_e_v, i_e_h]
            friction_mu = self.contact_info.element_pairs.friction_mu[i_e_v, i_e_h]
            normal = halfplanes_normal[i_h, i_b]
            distance = normal.dot(x - halfplanes_pos[i_h, i_b])
            if distance > thickness and distance < thickness + d_hat:
                barrier, _b_d, _b_dd = func_barrier(distance * distance, d_hat, thickness, kappa)
                energy = energy + barrier
                if qd.static(is_assembly):
                    g_pair, h_pair = func_point_halfplane_barrier_gradient_hessian(
                        distance, normal, d_hat, thickness, kappa
                    )
                    gradient = gradient + g_pair
                    hessian = hessian + h_pair
                    gap = (distance - thickness) / d_hat
                    fg_begin, _ = func_cow_slice(contact_cow_dyn.kappa_frame_min_gap, i_r, i_b, n_envs)
                    ig_begin, _ = func_cow_slice(contact_cow_dyn.kappa_iter_min_gap, i_r, i_b, n_envs)
                    qd.atomic_min(contact_cow_dyn.kappa_frame_min_gap.pool.data[fg_begin + i_v], gap)
                    qd.atomic_min(contact_cow_dyn.kappa_iter_min_gap.pool.data[ig_begin + i_v], gap)
            friction_force = contact_cow_dyn.halfplane_friction_force.pool.data[hp_begin + i_v * n_hp + i_h]
            if friction_force > 0.0:
                basis, weights = func_point_halfplane_friction_frame(normal)
                displacements = qd.Matrix.rows([x - x_lagged])
                force = kappa_scale * friction_force
                energy = energy + func_friction_energy(basis, weights, displacements, force, friction_mu, eps_vh)
                if qd.static(is_assembly):
                    g_pair, h_pair = func_friction_gradient_hessian(
                        basis, weights, displacements, force, friction_mu, eps_vh
                    )
                    gradient = gradient + g_pair
                    hessian = hessian + h_pair
        dt = self.contact_info.substep_dt[None]
        scale = dt * dt * contact_cow_dyn.vert_area_weight.pool.data[aw_begin + i_v] * d_hat
        return scale * energy, scale * gradient, scale * hessian

    @qd.func
    def _func_pair_terms(
        self,
        i_b: int,
        i_r_a: int,
        i_prim_a: int,
        i_r_b: int,
        i_prim_b: int,
        flag_lagged: int,
        normal_force: float,
        beta: float,
        contact_cow_dyn: qd.RuntimeTyped,
        is_assembly: qd.template(),
        is_edge_edge: bool,
        is_friction: bool,
    ):
        """Compute barrier or lagged friction (+ RCC adhesion) energy, gradient, and PSD Hessian of a mutated pair."""
        n_envs = qd.static(self._n_envs)
        (
            regions_idx,
            verts_idx,
            d_hat,
            thickness,
            area_weight,
            resistance,
            friction_mu,
            mollifier_threshold,
            i_e_a,
            i_e_b,
        ) = _func_cow_pair_parameters(
            i_b, i_r_a, i_prim_a, i_r_b, i_prim_b, contact_cow_dyn, self.contact_info, n_envs, is_edge_edge
        )
        kappa_scale = _func_cow_kappa_scale(i_b, regions_idx, verts_idx, contact_cow_dyn, n_envs)
        x = _func_cow_stencil_vec3(i_b, regions_idx, verts_idx, contact_cow_dyn.pos, n_envs)
        flag = gs.qd_int(0)
        is_active = False
        gap = gs.qd_float(0.0)
        energy = gs.qd_float(0.0)
        gradient = qd.Vector.zero(gs.qd_float, 12)
        hessian = qd.Matrix.zero(gs.qd_float, 12, 12)
        dt = self.contact_info.substep_dt[None]
        scale = dt * dt * area_weight
        if is_friction:
            x_lagged = _func_cow_stencil_vec3(i_b, regions_idx, verts_idx, contact_cow_dyn.pos_lagged, n_envs)
            basis, weights = func_flagged_friction_frame(flag_lagged, x_lagged, is_edge_edge)
            eps_vh = self.contact_info.friction_eps_v[None] * dt
            force = kappa_scale * normal_force
            energy = func_friction_energy(basis, weights, x - x_lagged, force, friction_mu, eps_vh)
            if qd.static(is_assembly):
                gradient, hessian = func_friction_gradient_hessian(
                    basis, weights, x - x_lagged, force, friction_mu, eps_vh
                )
            energy, gradient, hessian = scale * energy, scale * gradient, scale * hessian
            if qd.static(self.contact_config.has_adhesion):
                if not is_edge_edge and beta > 0.0:
                    e_adh, g_adh, h_adh = self._adhesion_model.func_adhesion_terms(
                        beta, i_e_a, i_e_b, x, x_lagged, basis, weights, d_hat, thickness, dt, is_assembly
                    )
                    energy = energy + e_adh
                    gradient = gradient + g_adh
                    hessian = hessian + h_adh
        else:
            flag, is_active, gap, energy, gradient, hessian = func_pair_barrier(
                x,
                mollifier_threshold,
                d_hat,
                thickness,
                resistance * kappa_scale,
                self.contact_info,
                is_edge_edge,
                is_assembly,
            )
            energy, gradient, hessian = scale * energy, scale * gradient, scale * hessian
        return regions_idx, verts_idx, flag, is_active, gap, energy, gradient, hessian

    # ---------------------- public device stages (@qd.func) -----------------------------

    @qd.func(requires_top_level=True)
    def func_search(self, contact_cow_dyn: qd.RuntimeTyped, status: qd.Tensor, is_swept: qd.template()):
        """Build/refit RegionBVH, query dual-tree hits, and expand + filter mutated PT and EE candidate pairs."""
        n_envs = qd.static(self._n_envs)
        self.broad_phase.func_fill_build_and_query(
            contact_cow_dyn, self.contact_info, self.contact_config, n_envs, is_swept
        )
        for _ in range(1):
            contact_cow_dyn.pairs.n_pairs[0] = 0
            contact_cow_dyn.pairs.n_pairs[1] = 0

        n_hits = qd.min(contact_cow_dyn.bvh.hits.n_hits[()], contact_cow_dyn.bvh.hits.hits_idx.shape[0])
        for i_h in range(n_hits):
            hit = contact_cow_dyn.bvh.hits.hits_idx[i_h]
            i_b, i_t_a, i_tri_a, i_t_b, i_tri_b = hit[0], hit[1], hit[2], hit[3], hit[4]
            i_r_a = i_t_a // n_envs
            i_r_b = i_t_b // n_envs
            if not (i_r_a == i_r_b and i_tri_a == i_tri_b):
                ta_own_begin, _ = func_cow_slice(contact_cow_dyn.tri_owned_edges_idx, i_r_a, i_b, n_envs)
                tb_own_begin, _ = func_cow_slice(contact_cow_dyn.tri_owned_edges_idx, i_r_b, i_b, n_envs)
                ea_own_begin, _ = func_cow_slice(contact_cow_dyn.edge_owned_verts_idx, i_r_a, i_b, n_envs)
                eb_own_begin, _ = func_cow_slice(contact_cow_dyn.edge_owned_verts_idx, i_r_b, i_b, n_envs)
                owned_edges_a = contact_cow_dyn.tri_owned_edges_idx.pool.data[ta_own_begin + i_tri_a]
                owned_edges_b = contact_cow_dyn.tri_owned_edges_idx.pool.data[tb_own_begin + i_tri_b]

                # PT direction 1: owned vertices of tri_a against tri_b
                for k_e in qd.static(range(3)):
                    i_e_a = owned_edges_a[k_e]
                    if i_e_a >= 0:
                        owned_verts_a = contact_cow_dyn.edge_owned_verts_idx.pool.data[ea_own_begin + i_e_a]
                        for k_v in qd.static(range(2)):
                            i_v_a = owned_verts_a[k_v]
                            if i_v_a >= 0:
                                _func_cow_test_append_pt(
                                    i_b,
                                    i_r_a,
                                    i_v_a,
                                    i_r_b,
                                    i_tri_b,
                                    contact_cow_dyn,
                                    self.contact_info,
                                    self.contact_config,
                                    n_envs,
                                    is_swept,
                                )

                # PT direction 2: owned vertices of tri_b against tri_a
                for k_e in qd.static(range(3)):
                    i_e_b = owned_edges_b[k_e]
                    if i_e_b >= 0:
                        owned_verts_b = contact_cow_dyn.edge_owned_verts_idx.pool.data[eb_own_begin + i_e_b]
                        for k_v in qd.static(range(2)):
                            i_v_b = owned_verts_b[k_v]
                            if i_v_b >= 0:
                                _func_cow_test_append_pt(
                                    i_b,
                                    i_r_b,
                                    i_v_b,
                                    i_r_a,
                                    i_tri_a,
                                    contact_cow_dyn,
                                    self.contact_info,
                                    self.contact_config,
                                    n_envs,
                                    is_swept,
                                )

                # EE: owned edges of tri_a against owned edges of tri_b
                for k_a in qd.static(range(3)):
                    i_e_a = owned_edges_a[k_a]
                    if i_e_a >= 0:
                        for k_b in qd.static(range(3)):
                            i_e_b = owned_edges_b[k_b]
                            if i_e_b >= 0:
                                _func_cow_test_append_ee(
                                    i_b,
                                    i_r_a,
                                    i_e_a,
                                    i_r_b,
                                    i_e_b,
                                    contact_cow_dyn,
                                    self.contact_info,
                                    self.contact_config,
                                    n_envs,
                                    is_swept,
                                )

        for _ in range(1):
            n_bvh_hits = contact_cow_dyn.bvh.hits.n_hits[()]
            n_truncated = contact_cow_dyn.bvh.hits.n_truncated[()]
            n_frontier_max = contact_cow_dyn.bvh.frontier.n_pairs_max[()]
            n_pt = contact_cow_dyn.pairs.n_pairs[0]
            n_ee = contact_cow_dyn.pairs.n_pairs[1]
            contact_cow_dyn.pairs.summary[0] = n_bvh_hits
            contact_cow_dyn.pairs.summary[1] = n_truncated
            contact_cow_dyn.pairs.summary[2] = n_frontier_max
            contact_cow_dyn.pairs.summary[3] = n_pt
            contact_cow_dyn.pairs.summary[4] = n_ee
            is_overflow = (
                n_bvh_hits > contact_cow_dyn.bvh.hits.hits_idx.shape[0]
                or n_pt > contact_cow_dyn.pairs.pt_idx.shape[0]
                or n_ee > contact_cow_dyn.pairs.ee_idx.shape[0]
            )
            if is_overflow:
                status[()] = status[()] | int(NEWTON_STATUS.SEARCH_OVERFLOW)
            if n_truncated > 0:
                status[()] = status[()] | int(NEWTON_STATUS.TRUNCATED)

    @qd.func(requires_top_level=True)
    def func_find_intersections(self, contact_cow_dyn: qd.RuntimeTyped, intersections: RegionBVHHits):
        """Run unswept dual-tree query and collect `(env, r_e, local_e, r_t, local_t)` edge-triangle intersections."""
        n_envs = qd.static(self._n_envs)
        self.broad_phase.func_fill_build_and_query(
            contact_cow_dyn, self.contact_info, self.contact_config, n_envs, is_swept=False
        )
        for _ in range(1):
            intersections.n_hits[()] = 0
            intersections.n_truncated[()] = 0

        n_hits = qd.min(contact_cow_dyn.bvh.hits.n_hits[()], contact_cow_dyn.bvh.hits.hits_idx.shape[0])
        for i_h in range(n_hits):
            hit = contact_cow_dyn.bvh.hits.hits_idx[i_h]
            i_b, i_t_a, i_tri_a, i_t_b, i_tri_b = hit[0], hit[1], hit[2], hit[3], hit[4]
            i_r_a = i_t_a // n_envs
            i_r_b = i_t_b // n_envs
            if not (i_r_a == i_r_b and i_tri_a == i_tri_b):
                ta_own_begin, _ = func_cow_slice(contact_cow_dyn.tri_owned_edges_idx, i_r_a, i_b, n_envs)
                tb_own_begin, _ = func_cow_slice(contact_cow_dyn.tri_owned_edges_idx, i_r_b, i_b, n_envs)
                owned_edges_a = contact_cow_dyn.tri_owned_edges_idx.pool.data[ta_own_begin + i_tri_a]
                owned_edges_b = contact_cow_dyn.tri_owned_edges_idx.pool.data[tb_own_begin + i_tri_b]
                for k_e in qd.static(range(3)):
                    i_e_a = owned_edges_a[k_e]
                    if i_e_a >= 0:
                        _func_cow_test_append_et_intersection(
                            i_b, i_r_a, i_e_a, i_r_b, i_tri_b, contact_cow_dyn, self.contact_info, intersections, n_envs
                        )
                for k_e in qd.static(range(3)):
                    i_e_b = owned_edges_b[k_e]
                    if i_e_b >= 0:
                        _func_cow_test_append_et_intersection(
                            i_b, i_r_b, i_e_b, i_r_a, i_tri_a, contact_cow_dyn, self.contact_info, intersections, n_envs
                        )

    def find_intersections_mutated(self) -> torch.Tensor:
        """Return `(N, 5)` `gs.tc_int` tensor on `gs.device` of `(env, r_e, local_e, r_t, local_t)` ET hits."""
        intersections = RegionBVHHits(sizes={REGION_HITS: max(self.pairs.pt_idx.shape[0], 16)})
        is_complete = False
        n_intersections = 0
        with torch.inference_mode(False), torch.no_grad():
            while not is_complete:
                kernel_cow_find_intersections(self.dynamic, intersections, self)
                is_complete = not self.broad_phase.bvh.grow_after_query()
                n_intersections = int(qd_to_torch(intersections.n_hits, copy=False).item())
                cap = intersections.hits_idx.shape[0]
                if n_intersections > cap:
                    is_complete = False
                    self.retire(intersections)
                    intersections = RegionBVHHits(sizes={REGION_HITS: self._grown_capacity(n_intersections, cap)})
            result = qd_to_torch(intersections.hits_idx, copy=False)[:n_intersections].clone().contiguous()
        self.retire(intersections)
        return result

    def find_staged_intersections(
        self,
        envs_to_check: Sequence[int] | torch.Tensor,
        *,
        clean_contact_state: ContactState | Mapping | None = None,
        proxy_clean_start: int = 0,
        n_imm_fem_verts: int = 0,
        n_proxy_verts: int = 0,
    ) -> tuple[int, int, int, int, int] | None:
        """Check staged surfaces of `envs_to_check` for non-adjacent edge-triangle intersections purely on `gs.device`.

        Called during Phase 2 after `stage_commit(...)` and before `commit_staged()`. Uses a dedicated reusable
        scratch `RegionBVH` so live `self.broad_phase.bvh` and live `self.surface` pools remain completely untouched
        whether the commit succeeds or aborts.

        Returns the first `(env, r_e, local_e, r_t, local_t)` intersection hit if any, else `None`.
        """
        with torch.inference_mode(False), torch.no_grad():
            if isinstance(envs_to_check, torch.Tensor):
                env_list = [int(e) for e in _to_device_tensor(envs_to_check, torch.int64).reshape(-1).tolist()]
            else:
                env_list = [int(e) for e in envs_to_check]
            # Deduplicate preserving order
            check_envs = list(dict.fromkeys(env_list))
            if not check_envs:
                return None

            staged_slots = self._staged_meta[4] if self._staged_meta is not None else {}
            mutated_list = self._env_is_mutated.tolist()
            n_regions = self._n_regions
            n_check = len(check_envs)
            n_trees = n_check * n_regions

            clean_pos_view: torch.Tensor | None = None
            if clean_contact_state is not None and not isinstance(clean_contact_state, Mapping) and n_proxy_verts > 0:
                clean_pos_view = qd_to_torch(clean_contact_state.vertices.pos, copy=False)

            pos_parts: list[torch.Tensor] = []
            tag_parts: list[torch.Tensor] = []
            edge_parts: list[torch.Tensor] = []
            tri_parts: list[torch.Tensor] = []
            tri_owned_parts: list[torch.Tensor] = []

            tree_v_begin_list: list[int] = []
            tree_e_begin_list: list[int] = []
            tree_t_begin_list: list[int] = []
            tree_region_list: list[int] = []
            leaf_counts_list: list[int] = []

            v_cursor = 0
            e_cursor = 0
            t_cursor = 0

            for env in check_envs:
                was_mutated = bool(mutated_list[env])
                for r in range(n_regions):
                    slot_data = staged_slots.get((r, env))
                    if slot_data is not None:
                        pos_r, edges_r, tris_r, tri_owned_r, tags_r = slot_data
                    elif was_mutated:
                        pos_r = self.surface.pos.read_slice_torch(r, env)
                        edges_r = self.surface.edge_verts_idx.read_slice_torch(r, env)
                        tris_r = self.surface.tri_verts_idx.read_slice_torch(r, env)
                        tri_owned_r = self.surface.tri_owned_edges_idx.read_slice_torch(r, env)
                        tags_r = self.surface.vert_tag.read_slice_torch(r, env)
                    else:
                        pos_r = self._read_clean_region_state(r, env, clean_contact_state)[0]
                        edges_r = self._template_edges[r]
                        tris_r = self._template_tris[r]
                        tri_owned_r = self.surface.template_tris_owned[r]
                        tags_r = self._template_tags[r]

                    # Overlay fresh Region 0 moving rigid proxy poses from clean ContactState when provided
                    if r == 0 and n_proxy_verts > 0 and pos_r.shape[0] >= n_imm_fem_verts + n_proxy_verts:
                        if clean_pos_view is not None:
                            proxy_pos = clean_pos_view[proxy_clean_start : proxy_clean_start + n_proxy_verts, env]
                            pos_r = pos_r.clone()
                            pos_r[n_imm_fem_verts : n_imm_fem_verts + n_proxy_verts] = proxy_pos
                        elif isinstance(clean_contact_state, Mapping) and (0, env) in clean_contact_state:
                            entry0 = clean_contact_state[(0, env)]
                            if "proxy_pos" in entry0:
                                proxy_pos = _to_device_tensor(entry0["proxy_pos"], gs.tc_float)
                                pos_r = pos_r.clone()
                                pos_r[n_imm_fem_verts : n_imm_fem_verts + n_proxy_verts] = proxy_pos

                    n_v_r = int(pos_r.shape[0])
                    n_e_r = int(edges_r.shape[0])
                    n_t_r = int(tris_r.shape[0])

                    tree_v_begin_list.append(v_cursor)
                    tree_e_begin_list.append(e_cursor)
                    tree_t_begin_list.append(t_cursor)
                    tree_region_list.append(r)
                    leaf_counts_list.append(n_t_r)

                    if n_v_r > 0:
                        pos_parts.append(pos_r)
                        tag_parts.append(tags_r)
                    if n_e_r > 0:
                        edge_parts.append(edges_r)
                    if n_t_r > 0:
                        tri_parts.append(tris_r)
                        tri_owned_parts.append(tri_owned_r)

                    v_cursor += n_v_r
                    e_cursor += n_e_r
                    t_cursor += n_t_r

            if t_cursor == 0 or e_cursor == 0:
                return None

            leaf_counts = torch.tensor(leaf_counts_list, dtype=gs.tc_int, device=gs.device)
            leaf_counts_kr = leaf_counts.reshape(n_check, n_regions)
            active_kr = leaf_counts_kr > 0
            triu = torch.triu(torch.ones((n_regions, n_regions), dtype=torch.bool, device=gs.device))
            if self.broad_phase._region0_all_same_positive_tag and n_regions > 0:
                triu[0, 0] = False
            pair_mask = active_kr[:, :, None] & active_kr[:, None, :] & triu[None, :, :]
            idx = torch.nonzero(pair_mask, as_tuple=False)
            if idx.shape[0] == 0:
                return None

            check_envs_t = torch.tensor(check_envs, dtype=gs.tc_int, device=gs.device)
            k_idx = idx[:, 0]
            r_a = idx[:, 1].to(dtype=gs.tc_int)
            r_b = idx[:, 2].to(dtype=gs.tc_int)
            pair_env = check_envs_t[k_idx].contiguous()
            pair_tree_a = (k_idx.to(dtype=gs.tc_int) * n_regions + r_a).contiguous()
            pair_tree_b = (k_idx.to(dtype=gs.tc_int) * n_regions + r_b).contiguous()
            pair_same_tree = (r_a == r_b).to(dtype=gs.tc_bool).contiguous()

            all_pos = torch.cat(pos_parts, dim=0).contiguous()
            all_tags = torch.cat(tag_parts, dim=0).contiguous()
            all_edges = torch.cat(edge_parts, dim=0).contiguous()
            all_tris = torch.cat(tri_parts, dim=0).contiguous()
            all_tri_owned_edges = torch.cat(tri_owned_parts, dim=0).contiguous()

            tree_v_begin = torch.tensor(tree_v_begin_list, dtype=gs.tc_int, device=gs.device)
            tree_e_begin = torch.tensor(tree_e_begin_list, dtype=gs.tc_int, device=gs.device)
            tree_t_begin = torch.tensor(tree_t_begin_list, dtype=gs.tc_int, device=gs.device)
            tree_region = torch.tensor(tree_region_list, dtype=gs.tc_int, device=gs.device)

            if self._check_bvh is None:
                self._check_bvh = RegionBVH(
                    max_trees=max(n_trees, 1),
                    max_leaves=max(t_cursor, 1),
                    max_hits=max(4 * t_cursor, 64),
                    max_root_pairs=max(int(pair_env.shape[0]), 1),
                    gap_combine=REGION_GAP_COMBINE.MAX,
                    retire=self.retire,
                )
            check_bvh = self._check_bvh
            check_bvh.set_tree_spans(leaf_counts)
            check_bvh.set_root_pairs(pair_env, pair_tree_a, pair_tree_b, pair_same_tree)

            if self._check_bvh_mask is None or self._check_bvh_mask.active.shape[0] != check_bvh.max_trees:
                new_mask = CowCheckMask(sizes={REGION_TREES: check_bvh.max_trees})
                if self._check_bvh_mask is not None:
                    self.retire(self._check_bvh_mask)
                self._check_bvh_mask = new_mask
            active_mask_t = (qd_to_torch(check_bvh.spans.leaf_count, copy=False) > 0).to(dtype=gs.tc_bool)
            qd_from_torch(self._check_bvh_mask.active, active_mask_t)

            tol = float(self.contact_info.intersection_tolerance[None])
            _kernel_fill_staged_et_leaves(
                check_bvh.leaves,
                all_pos,
                all_tags,
                all_tris,
                tree_v_begin,
                tol,
            )
            kernel_build_region_bvh(check_bvh.dynamic, self._check_bvh_mask.active, check_bvh.config)

            best_cand = torch.empty((1,), dtype=gs.tc_int, device=gs.device)
            out_hit = torch.zeros((5,), dtype=gs.tc_int, device=gs.device)
            out_found = torch.zeros((1,), dtype=gs.tc_int, device=gs.device)

            while True:
                kernel_query_region_bvh(check_bvh.dynamic, True, check_bvh.config)
                _kernel_test_staged_et_hits(
                    check_bvh.hits,
                    all_pos,
                    all_tags,
                    all_edges,
                    all_tris,
                    all_tri_owned_edges,
                    tree_v_begin,
                    tree_e_begin,
                    tree_t_begin,
                    tree_region,
                    tol,
                    best_cand,
                    out_hit,
                    out_found,
                )
                if int(out_found[0].item()) != 0:
                    vals = out_hit.tolist()
                    return (int(vals[0]), int(vals[1]), int(vals[2]), int(vals[3]), int(vals[4]))
                if not check_bvh.grow_after_query():
                    return None

    @qd.func(requires_top_level=True)
    def func_init_solve(
        self,
        contact_cow_dyn: qd.RuntimeTyped,
        halfplanes_pos: qd.Tensor,
        halfplanes_normal: qd.Tensor,
        errno: qd.Tensor,
    ):
        """Compute sticky normals, freeze lagged PT/EE pairs and halfplane friction forces, and update adaptive kappa."""
        n_envs = qd.static(self._n_envs)

        # 1. Sticky shell vertex normals at lagged positions
        if qd.static(self.contact_config.has_sticky_normals):
            for i_item in range(contact_cow_dyn.mutated_verts_schedule.total_items[()]):
                i_r, i_b, i_v = func_resolve_work_item(i_item, contact_cow_dyn.mutated_verts_schedule)
                if i_r >= 0:
                    ns_begin, _ = func_cow_slice(contact_cow_dyn.normal_sum, i_r, i_b, n_envs)
                    nns_begin, _ = func_cow_slice(contact_cow_dyn.normal_norm_sum, i_r, i_b, n_envs)
                    contact_cow_dyn.normal_sum.pool.data[ns_begin + i_v] = qd.Vector.zero(gs.qd_float, 3)
                    contact_cow_dyn.normal_norm_sum.pool.data[nns_begin + i_v] = 0.0
            for i_item in range(contact_cow_dyn.mutated_tris_schedule.total_items[()]):
                i_r, i_b, i_t = func_resolve_work_item(i_item, contact_cow_dyn.mutated_tris_schedule)
                if i_r >= 0:
                    sh_begin, _ = func_cow_slice(contact_cow_dyn.tri_is_shell, i_r, i_b, n_envs)
                    if contact_cow_dyn.tri_is_shell.pool.data[sh_begin + i_t]:
                        tv_begin, _ = func_cow_slice(contact_cow_dyn.tri_verts_idx, i_r, i_b, n_envs)
                        pl_begin, _ = func_cow_slice(contact_cow_dyn.pos_lagged, i_r, i_b, n_envs)
                        ns_begin, _ = func_cow_slice(contact_cow_dyn.normal_sum, i_r, i_b, n_envs)
                        nns_begin, _ = func_cow_slice(contact_cow_dyn.normal_norm_sum, i_r, i_b, n_envs)
                        tri = contact_cow_dyn.tri_verts_idx.pool.data[tv_begin + i_t]
                        x1 = contact_cow_dyn.pos_lagged.pool.data[pl_begin + tri[0]]
                        normal = (contact_cow_dyn.pos_lagged.pool.data[pl_begin + tri[1]] - x1).cross(
                            contact_cow_dyn.pos_lagged.pool.data[pl_begin + tri[2]] - x1
                        )
                        normal_norm = normal.norm()
                        for k in qd.static(range(3)):
                            i_v = tri[k]
                            qd.atomic_add(contact_cow_dyn.normal_sum.pool.data[ns_begin + i_v], normal)
                            qd.atomic_add(contact_cow_dyn.normal_norm_sum.pool.data[nns_begin + i_v], normal_norm)
            for i_item in range(contact_cow_dyn.mutated_verts_schedule.total_items[()]):
                i_r, i_b, i_v = func_resolve_work_item(i_item, contact_cow_dyn.mutated_verts_schedule)
                if i_r >= 0:
                    ns_begin, _ = func_cow_slice(contact_cow_dyn.normal_sum, i_r, i_b, n_envs)
                    nns_begin, _ = func_cow_slice(contact_cow_dyn.normal_norm_sum, i_r, i_b, n_envs)
                    n_begin, _ = func_cow_slice(contact_cow_dyn.normal, i_r, i_b, n_envs)
                    contact_cow_dyn.normal.pool.data[n_begin + i_v] = func_vertex_normal(
                        contact_cow_dyn.normal_sum.pool.data[ns_begin + i_v],
                        contact_cow_dyn.normal_norm_sum.pool.data[nns_begin + i_v],
                        self.contact_info.normal_norm_ratio_min[None],
                    )

        # 2. Freeze lagged friction and adhesion pairs from start-of-substep unswept candidates
        for _ in range(1):
            contact_cow_dyn.lagged_pairs.n_pairs[0] = 0
            contact_cow_dyn.lagged_pairs.n_pairs[1] = 0
        has_mutated = contact_cow_dyn.mutated_verts_schedule.total_items[()] > 0
        n_pt = qd.select(
            has_mutated, qd.min(contact_cow_dyn.pairs.n_pairs[0], contact_cow_dyn.pairs.pt_idx.shape[0]), 0
        )
        n_ee = qd.select(
            has_mutated, qd.min(contact_cow_dyn.pairs.n_pairs[1], contact_cow_dyn.pairs.ee_idx.shape[0]), 0
        )
        for i_pair in range(n_pt + n_ee):
            is_edge_edge = i_pair >= n_pt
            i_kind = qd.select(is_edge_edge, 1, 0)
            pair = qd.Vector.zero(gs.qd_int, 5)
            if is_edge_edge:
                pair = contact_cow_dyn.pairs.ee_idx[i_pair - n_pt]
            else:
                pair = contact_cow_dyn.pairs.pt_idx[i_pair]
            i_b, i_r_a, i_prim_a, i_r_b, i_prim_b = pair[0], pair[1], pair[2], pair[3], pair[4]
            (
                regions_idx,
                verts_idx,
                d_hat,
                thickness,
                _aw,
                resistance,
                _fmu,
                _moll,
                i_e_a,
                i_e_b,
            ) = _func_cow_pair_parameters(
                i_b, i_r_a, i_prim_a, i_r_b, i_prim_b, contact_cow_dyn, self.contact_info, n_envs, is_edge_edge
            )
            x = _func_cow_stencil_vec3(i_b, regions_idx, verts_idx, contact_cow_dyn.pos_lagged, n_envs)
            flag, distance_sq, _d_sq_grad = func_flagged_distance_sq(x, self.contact_info, is_edge_edge)
            if not (distance_sq > thickness * thickness):
                qd.atomic_or(errno[i_b], int(NEWTON_ERROR_CODE.INVALID_INITIAL_STATE))
            is_friction = distance_sq > thickness * thickness and distance_sq < (d_hat + thickness) * (
                d_hat + thickness
            )
            if is_edge_edge and qd.math.popcnt(flag) == 4:
                edge_a = x[1, :] - x[0, :]
                edge_b = x[3, :] - x[2, :]
                if edge_a.cross(edge_b).norm_sqr() < (
                    self.contact_info.friction_parallel_ratio[None] * edge_a.norm_sqr() * edge_b.norm_sqr()
                ):
                    is_friction = False
            if is_friction:
                normal_force = func_barrier_normal_force(distance_sq, d_hat, thickness, resistance)
                i_f = qd.atomic_add(contact_cow_dyn.lagged_pairs.n_pairs[i_kind], 1)
                if is_edge_edge:
                    if i_f < contact_cow_dyn.lagged_pairs.ee_idx.shape[0]:
                        contact_cow_dyn.lagged_pairs.ee_idx[i_f] = pair
                        contact_cow_dyn.lagged_pairs.ee_flag[i_f] = flag
                        contact_cow_dyn.lagged_pairs.ee_normal_force[i_f] = normal_force
                else:
                    if i_f < contact_cow_dyn.lagged_pairs.pt_idx.shape[0]:
                        contact_cow_dyn.lagged_pairs.pt_idx[i_f] = pair
                        contact_cow_dyn.lagged_pairs.pt_flag[i_f] = flag
                        contact_cow_dyn.lagged_pairs.pt_normal_force[i_f] = normal_force
                        if qd.static(self.contact_config.has_adhesion):
                            normal_p = qd.Vector.zero(gs.qd_float, 3)
                            if qd.static(self.contact_config.has_sticky_normals):
                                n_begin, _ = func_cow_slice(contact_cow_dyn.normal, i_r_a, i_b, n_envs)
                                normal_p = contact_cow_dyn.normal.pool.data[n_begin + i_prim_a]
                            contact_cow_dyn.lagged_pairs.pt_beta[i_f] = self._adhesion_model.func_lagged_beta(
                                i_b,
                                i_r_a,
                                i_prim_a,
                                i_r_b,
                                i_prim_b,
                                i_e_a,
                                i_e_b,
                                x,
                                normal_p,
                                contact_cow_dyn.adhesion.slots,
                            )

        # 3. Halfplane friction forces and initial penetration checks for mutated FEM vertices
        if qd.static(self.contact_config.has_halfplanes):
            n_hp = self.contact_info.n_halfplanes[None]
            for i_item in range(contact_cow_dyn.mutated_verts_schedule.total_items[()]):
                i_r, i_b, i_v = func_resolve_work_item(i_item, contact_cow_dyn.mutated_verts_schedule)
                if i_r >= 0:
                    part_begin, _ = func_cow_slice(contact_cow_dyn.vert_partition_idx, i_r, i_b, n_envs)
                    if contact_cow_dyn.vert_partition_idx.pool.data[part_begin + i_v] == FEM_PARTITION_IDX:
                        th_begin, _ = func_cow_slice(contact_cow_dyn.vert_thickness, i_r, i_b, n_envs)
                        dh_begin, _ = func_cow_slice(contact_cow_dyn.vert_d_hat, i_r, i_b, n_envs)
                        pl_begin, _ = func_cow_slice(contact_cow_dyn.pos_lagged, i_r, i_b, n_envs)
                        el_begin, _ = func_cow_slice(contact_cow_dyn.vert_element_idx, i_r, i_b, n_envs)
                        hp_begin, _ = func_cow_slice(contact_cow_dyn.halfplane_friction_force, i_r, i_b, n_envs)
                        thickness = contact_cow_dyn.vert_thickness.pool.data[th_begin + i_v]
                        d_hat = contact_cow_dyn.vert_d_hat.pool.data[dh_begin + i_v]
                        x_lagged = contact_cow_dyn.pos_lagged.pool.data[pl_begin + i_v]
                        i_e_v = contact_cow_dyn.vert_element_idx.pool.data[el_begin + i_v]
                        for i_h in range(n_hp):
                            normal = halfplanes_normal[i_h, i_b]
                            distance = normal.dot(x_lagged - halfplanes_pos[i_h, i_b])
                            if not (distance > thickness):
                                qd.atomic_or(errno[i_b], int(NEWTON_ERROR_CODE.INVALID_INITIAL_STATE))
                            friction_force = gs.qd_float(0.0)
                            if distance > thickness and distance < thickness + d_hat:
                                i_e_h = self.contact_info.halfplanes_element_idx[i_h]
                                resistance = self.contact_info.element_pairs.resistance[i_e_v, i_e_h]
                                friction_force = func_barrier_normal_force(
                                    distance * distance, d_hat, thickness, resistance
                                )
                            contact_cow_dyn.halfplane_friction_force.pool.data[hp_begin + i_v * n_hp + i_h] = (
                                friction_force
                            )

        # 4. Adaptive kappa relaxation across substeps
        for i_item in range(contact_cow_dyn.mutated_verts_schedule.total_items[()]):
            i_r, i_b, i_v = func_resolve_work_item(i_item, contact_cow_dyn.mutated_verts_schedule)
            if i_r >= 0:
                ks_begin, _ = func_cow_slice(contact_cow_dyn.kappa_scale, i_r, i_b, n_envs)
                kc_begin, _ = func_cow_slice(contact_cow_dyn.kappa_calm, i_r, i_b, n_envs)
                fg_begin, _ = func_cow_slice(contact_cow_dyn.kappa_frame_min_gap, i_r, i_b, n_envs)
                dt = self.contact_info.substep_dt[None]
                gap_ratio = self.contact_info.kappa_gap_ratio[None]
                n_hold = qd.max(qd.cast(qd.ceil(self.contact_info.kappa_calm_time[None] / dt), gs.qd_int), 1)
                gap = contact_cow_dyn.kappa_frame_min_gap.pool.data[fg_begin + i_v]
                scale = contact_cow_dyn.kappa_scale.pool.data[ks_begin + i_v]
                calm = contact_cow_dyn.kappa_calm.pool.data[kc_begin + i_v]
                if gap < gap_ratio:
                    calm = 0
                elif not (gap <= self.contact_info.kappa_hysteresis[None] * gap_ratio):
                    if calm < n_hold:
                        calm = calm + 1
                    else:
                        scale = qd.max(scale * qd.exp(-dt / self.contact_info.kappa_relax_time[None]), 1.0)
                contact_cow_dyn.kappa_scale.pool.data[ks_begin + i_v] = scale
                contact_cow_dyn.kappa_calm.pool.data[kc_begin + i_v] = calm
                contact_cow_dyn.kappa_frame_min_gap.pool.data[fg_begin + i_v] = self.contact_info.min_gap_unrecorded[
                    None
                ]

    @qd.func(requires_top_level=True)
    def func_adapt_parameters(self, contact_cow_dyn: qd.RuntimeTyped, envs: NewtonEnvsState):
        """Grow per-vertex adaptive kappa inside Newton iterations and flag `envs.is_energy_dirty` when grown."""
        n_envs = qd.static(self._n_envs)
        for i_item in range(contact_cow_dyn.mutated_verts_schedule.total_items[()]):
            i_r, i_b, i_v = func_resolve_work_item(i_item, contact_cow_dyn.mutated_verts_schedule)
            if i_r >= 0:
                ks_begin, _ = func_cow_slice(contact_cow_dyn.kappa_scale, i_r, i_b, n_envs)
                ig_begin, _ = func_cow_slice(contact_cow_dyn.kappa_iter_min_gap, i_r, i_b, n_envs)
                if (
                    envs.is_active[i_b]
                    and contact_cow_dyn.kappa_iter_min_gap.pool.data[ig_begin + i_v]
                    < self.contact_info.kappa_gap_ratio[None]
                ):
                    scale = contact_cow_dyn.kappa_scale.pool.data[ks_begin + i_v]
                    scale_grown = qd.min(
                        scale * self.contact_info.kappa_grow[None], self.contact_info.kappa_max_scale[None]
                    )
                    if scale_grown > scale:
                        contact_cow_dyn.kappa_scale.pool.data[ks_begin + i_v] = scale_grown
                        envs.is_energy_dirty[i_b] = True
                contact_cow_dyn.kappa_iter_min_gap.pool.data[ig_begin + i_v] = self.contact_info.min_gap_unrecorded[
                    None
                ]

    @qd.func(requires_top_level=True)
    def func_eval_energy(
        self,
        contact_cow_dyn: qd.RuntimeTyped,
        halfplanes_pos: qd.Tensor,
        halfplanes_normal: qd.Tensor,
        energies: qd.Tensor,
        envs_mask: qd.Tensor,
    ):
        """Accumulate mutated-env halfplane, PT/EE barrier, lagged friction, and RCC adhesion energies into `energies`."""
        BLOCK_DIM = qd.static(256)
        n_envs = qd.static(self._n_envs)

        if qd.static(self.contact_config.has_halfplanes):
            n_total_v = contact_cow_dyn.mutated_verts_schedule.total_items[()]
            qd.loop_config(block_dim=BLOCK_DIM)
            for i_blk, tid in qd.ndrange((n_total_v + BLOCK_DIM - 1) // BLOCK_DIM, BLOCK_DIM):
                i_item = i_blk * BLOCK_DIM + tid
                i_b_key = gs.qd_int(-1)
                energy = gs.qd_float(0.0)
                if i_item < n_total_v:
                    i_r, i_b, i_v = func_resolve_work_item(i_item, contact_cow_dyn.mutated_verts_schedule)
                    if i_r >= 0 and envs_mask[i_b]:
                        part_begin, _ = func_cow_slice(contact_cow_dyn.vert_partition_idx, i_r, i_b, n_envs)
                        fix_begin, _ = func_cow_slice(contact_cow_dyn.is_fixed, i_r, i_b, n_envs)
                        if (
                            contact_cow_dyn.vert_partition_idx.pool.data[part_begin + i_v] == FEM_PARTITION_IDX
                            and not contact_cow_dyn.is_fixed.pool.data[fix_begin + i_v]
                        ):
                            i_b_key = i_b
                            energy, _hp_grad, _hp_hess = self._func_halfplanes_terms(
                                i_r, i_b, i_v, contact_cow_dyn, halfplanes_pos, halfplanes_normal, is_assembly=False
                            )
                func_add_by_key(i_b_key, energy, energies)

        has_mutated = contact_cow_dyn.mutated_verts_schedule.total_items[()] > 0
        n_pt = qd.select(
            has_mutated, qd.min(contact_cow_dyn.pairs.n_pairs[0], contact_cow_dyn.pairs.pt_idx.shape[0]), 0
        )
        n_ee = qd.select(
            has_mutated, qd.min(contact_cow_dyn.pairs.n_pairs[1], contact_cow_dyn.pairs.ee_idx.shape[0]), 0
        )
        n_fpt = qd.select(
            has_mutated,
            qd.min(contact_cow_dyn.lagged_pairs.n_pairs[0], contact_cow_dyn.lagged_pairs.pt_idx.shape[0]),
            0,
        )
        n_fee = qd.select(
            has_mutated,
            qd.min(contact_cow_dyn.lagged_pairs.n_pairs[1], contact_cow_dyn.lagged_pairs.ee_idx.shape[0]),
            0,
        )
        n_total = n_pt + n_ee + n_fpt + n_fee
        qd.loop_config(block_dim=BLOCK_DIM)
        for i_blk, tid in qd.ndrange((n_total + BLOCK_DIM - 1) // BLOCK_DIM, BLOCK_DIM):
            i_pair = i_blk * BLOCK_DIM + tid
            i_b_key = gs.qd_int(-1)
            energy = gs.qd_float(0.0)
            if i_pair < n_total:
                pair = qd.Vector.zero(gs.qd_int, 5)
                flag_lagged = gs.qd_int(0)
                normal_force = gs.qd_float(0.0)
                beta = gs.qd_float(0.0)
                is_edge_edge = False
                is_friction = False
                if i_pair < n_pt:
                    pair = contact_cow_dyn.pairs.pt_idx[i_pair]
                elif i_pair < n_pt + n_ee:
                    is_edge_edge = True
                    pair = contact_cow_dyn.pairs.ee_idx[i_pair - n_pt]
                elif i_pair < n_pt + n_ee + n_fpt:
                    is_friction = True
                    i_loc = i_pair - n_pt - n_ee
                    pair = contact_cow_dyn.lagged_pairs.pt_idx[i_loc]
                    flag_lagged = contact_cow_dyn.lagged_pairs.pt_flag[i_loc]
                    normal_force = contact_cow_dyn.lagged_pairs.pt_normal_force[i_loc]
                    if qd.static(self.contact_config.has_adhesion):
                        beta = contact_cow_dyn.lagged_pairs.pt_beta[i_loc]
                else:
                    is_edge_edge = True
                    is_friction = True
                    i_loc = i_pair - n_pt - n_ee - n_fpt
                    pair = contact_cow_dyn.lagged_pairs.ee_idx[i_loc]
                    flag_lagged = contact_cow_dyn.lagged_pairs.ee_flag[i_loc]
                    normal_force = contact_cow_dyn.lagged_pairs.ee_normal_force[i_loc]
                i_b = pair[0]
                if envs_mask[i_b]:
                    i_b_key = i_b
                    (
                        _p_regs,
                        _p_verts,
                        _p_flag,
                        _p_active,
                        _p_gap,
                        energy,
                        _p_grad,
                        _p_hess,
                    ) = self._func_pair_terms(
                        i_b,
                        pair[1],
                        pair[2],
                        pair[3],
                        pair[4],
                        flag_lagged,
                        normal_force,
                        beta,
                        contact_cow_dyn,
                        is_assembly=False,
                        is_edge_edge=is_edge_edge,
                        is_friction=is_friction,
                    )
            func_add_by_key(i_b_key, energy, energies)

    @qd.func
    def func_count_triplets_bound(self, contact_cow_dyn: qd.RuntimeTyped) -> int:
        """Return an exact upper bound on the FEM triplets and proxy blocks `func_assemble_to_rows` may write."""
        PAIR_SLOTS = qd.static(10)
        has_mutated = contact_cow_dyn.mutated_verts_schedule.total_items[()] > 0
        n_pt = qd.min(contact_cow_dyn.pairs.n_pairs[0], contact_cow_dyn.pairs.pt_idx.shape[0])
        n_ee = qd.min(contact_cow_dyn.pairs.n_pairs[1], contact_cow_dyn.pairs.ee_idx.shape[0])
        n_fpt = qd.min(contact_cow_dyn.lagged_pairs.n_pairs[0], contact_cow_dyn.lagged_pairs.pt_idx.shape[0])
        n_fee = qd.min(contact_cow_dyn.lagged_pairs.n_pairs[1], contact_cow_dyn.lagged_pairs.ee_idx.shape[0])
        bound = PAIR_SLOTS * (n_pt + n_ee + n_fpt + n_fee)
        if qd.static(self.contact_config.has_halfplanes):
            bound = bound + contact_cow_dyn.mutated_verts_schedule.total_items[()]
        return qd.select(has_mutated, bound, 0)

    @qd.func(requires_top_level=True)
    def func_assemble_to_rows(
        self,
        triplet_start: int,
        newton_rows: NewtonRowsState,
        contact_cow_dyn: qd.RuntimeTyped,
        halfplanes_pos: qd.Tensor,
        halfplanes_normal: qd.Tensor,
    ):
        """Assemble mutated-env contact gradients and 3x3 PSD Hessian blocks into `newton_rows` and `proxy_blocks`.

        FEM-FEM (partition 0) gradients are added directly to `newton_rows.gradient` (skipping fixed vertices) and
        their 3x3 Hessian blocks are written to `newton_rows.matrix` starting at `triplet_start` via
        `func_write_triplet(..., is_symmetric=True)` (exact count stored in `proxy_blocks.n_fem_triplets[()]`).
        Vertex-space gradients are accumulated into `contact_cow_dyn.gradient` for all mutated vertices (including
        Region 0 rigid proxies), and proxy-involved 3x3 Hessian blocks are appended into `contact_cow_dyn.proxy_blocks`.
        """
        n_envs = qd.static(self._n_envs)

        for i_item in range(contact_cow_dyn.mutated_verts_schedule.total_items[()]):
            i_r, i_b, i_v = func_resolve_work_item(i_item, contact_cow_dyn.mutated_verts_schedule)
            if i_r >= 0:
                g_begin, _ = func_cow_slice(contact_cow_dyn.gradient, i_r, i_b, n_envs)
                contact_cow_dyn.gradient.pool.data[g_begin + i_v] = qd.Vector.zero(gs.qd_float, 3)

        for _ in range(1):
            contact_cow_dyn.proxy_blocks.n_blocks[()] = 0
            contact_cow_dyn.proxy_blocks.n_fem_triplets[()] = 0

        # 1. Halfplane barrier + friction assembly (partition 0 FEM vertices only)
        if qd.static(self.contact_config.has_halfplanes):
            for i_item in range(contact_cow_dyn.mutated_verts_schedule.total_items[()]):
                i_r, i_b, i_v = func_resolve_work_item(i_item, contact_cow_dyn.mutated_verts_schedule)
                if i_r >= 0:
                    part_begin, _ = func_cow_slice(contact_cow_dyn.vert_partition_idx, i_r, i_b, n_envs)
                    fix_begin, _ = func_cow_slice(contact_cow_dyn.is_fixed, i_r, i_b, n_envs)
                    if (
                        contact_cow_dyn.vert_partition_idx.pool.data[part_begin + i_v] == FEM_PARTITION_IDX
                        and not contact_cow_dyn.is_fixed.pool.data[fix_begin + i_v]
                    ):
                        _hp_energy, gradient, hessian = self._func_halfplanes_terms(
                            i_r, i_b, i_v, contact_cow_dyn, halfplanes_pos, halfplanes_normal, is_assembly=True
                        )
                        g_begin, _ = func_cow_slice(contact_cow_dyn.gradient, i_r, i_b, n_envs)
                        dof_begin, _ = func_cow_slice(contact_cow_dyn.dof_idx, i_r, i_b, n_envs)
                        qd.atomic_add(contact_cow_dyn.gradient.pool.data[g_begin + i_v], gradient)
                        i_dof = contact_cow_dyn.dof_idx.pool.data[dof_begin + i_v]
                        func_add_vec3(newton_rows.gradient, i_dof, gradient)
                        i_t = triplet_start + qd.atomic_add(contact_cow_dyn.proxy_blocks.n_fem_triplets[()], 1)
                        func_write_triplet(i_t, i_dof, i_dof, hessian, newton_rows.matrix, is_symmetric=True)

        # 2. PT/EE barrier and lagged friction (+ RCC adhesion) assembly
        has_mutated = contact_cow_dyn.mutated_verts_schedule.total_items[()] > 0
        n_pt = qd.select(
            has_mutated, qd.min(contact_cow_dyn.pairs.n_pairs[0], contact_cow_dyn.pairs.pt_idx.shape[0]), 0
        )
        n_ee = qd.select(
            has_mutated, qd.min(contact_cow_dyn.pairs.n_pairs[1], contact_cow_dyn.pairs.ee_idx.shape[0]), 0
        )
        n_fpt = qd.select(
            has_mutated,
            qd.min(contact_cow_dyn.lagged_pairs.n_pairs[0], contact_cow_dyn.lagged_pairs.pt_idx.shape[0]),
            0,
        )
        n_fee = qd.select(
            has_mutated,
            qd.min(contact_cow_dyn.lagged_pairs.n_pairs[1], contact_cow_dyn.lagged_pairs.ee_idx.shape[0]),
            0,
        )
        for i_pair in range(n_pt + n_ee + n_fpt + n_fee):
            pair = qd.Vector.zero(gs.qd_int, 5)
            flag_lagged = gs.qd_int(0)
            normal_force = gs.qd_float(0.0)
            beta = gs.qd_float(0.0)
            is_edge_edge = False
            is_friction = False
            i_loc = gs.qd_int(0)
            if i_pair < n_pt:
                i_loc = i_pair
                pair = contact_cow_dyn.pairs.pt_idx[i_loc]
            elif i_pair < n_pt + n_ee:
                is_edge_edge = True
                i_loc = i_pair - n_pt
                pair = contact_cow_dyn.pairs.ee_idx[i_loc]
            elif i_pair < n_pt + n_ee + n_fpt:
                is_friction = True
                i_loc = i_pair - n_pt - n_ee
                pair = contact_cow_dyn.lagged_pairs.pt_idx[i_loc]
                flag_lagged = contact_cow_dyn.lagged_pairs.pt_flag[i_loc]
                normal_force = contact_cow_dyn.lagged_pairs.pt_normal_force[i_loc]
                if qd.static(self.contact_config.has_adhesion):
                    beta = contact_cow_dyn.lagged_pairs.pt_beta[i_loc]
            else:
                is_edge_edge = True
                is_friction = True
                i_loc = i_pair - n_pt - n_ee - n_fpt
                pair = contact_cow_dyn.lagged_pairs.ee_idx[i_loc]
                flag_lagged = contact_cow_dyn.lagged_pairs.ee_flag[i_loc]
                normal_force = contact_cow_dyn.lagged_pairs.ee_normal_force[i_loc]

            i_b = pair[0]
            regions_idx, verts_idx, flag, is_active, gap, _p_energy, gradient, hessian = self._func_pair_terms(
                i_b,
                pair[1],
                pair[2],
                pair[3],
                pair[4],
                flag_lagged,
                normal_force,
                beta,
                contact_cow_dyn,
                is_assembly=True,
                is_edge_edge=is_edge_edge,
                is_friction=is_friction,
            )
            if not is_friction:
                if is_edge_edge:
                    contact_cow_dyn.pairs.ee_flag[i_loc] = qd.select(is_active, flag, 0)
                else:
                    contact_cow_dyn.pairs.pt_flag[i_loc] = qd.select(is_active, flag, 0)
                if is_active:
                    _func_cow_record_gap(i_b, regions_idx, verts_idx, gap, contact_cow_dyn, n_envs)

            if is_friction or is_active:
                # Cache per-vertex partition, fixed flag, and DOF index for the 4 stencil vertices
                parts = qd.Vector.zero(gs.qd_int, 4)
                fixed = qd.Vector.zero(gs.qd_int, 4)
                dofs = qd.Vector.zero(gs.qd_int, 4)
                for k in qd.static(range(4)):
                    i_r_k = regions_idx[k]
                    i_v_k = verts_idx[k]
                    p_begin, _ = func_cow_slice(contact_cow_dyn.vert_partition_idx, i_r_k, i_b, n_envs)
                    f_begin, _ = func_cow_slice(contact_cow_dyn.is_fixed, i_r_k, i_b, n_envs)
                    d_begin, _ = func_cow_slice(contact_cow_dyn.dof_idx, i_r_k, i_b, n_envs)
                    g_begin, _ = func_cow_slice(contact_cow_dyn.gradient, i_r_k, i_b, n_envs)
                    part_k = contact_cow_dyn.vert_partition_idx.pool.data[p_begin + i_v_k]
                    fix_k = contact_cow_dyn.is_fixed.pool.data[f_begin + i_v_k]
                    dof_k = contact_cow_dyn.dof_idx.pool.data[d_begin + i_v_k]
                    parts[k] = part_k
                    fixed[k] = qd.select(fix_k, 1, 0)
                    dofs[k] = dof_k
                    g_k = gradient[3 * k : 3 * k + 3]
                    qd.atomic_add(contact_cow_dyn.gradient.pool.data[g_begin + i_v_k], g_k)
                    if part_k == FEM_PARTITION_IDX and not fix_k:
                        func_add_vec3(newton_rows.gradient, dof_k, g_k)

                # Route 10 upper-triangular 3x3 Hessian blocks to newton_rows (FEM-FEM) or proxy_blocks
                for i in qd.static(range(4)):
                    for j in qd.static(range(i, 4)):
                        block = hessian[3 * i : 3 * i + 3, 3 * j : 3 * j + 3]
                        part_i = parts[i]
                        part_j = parts[j]
                        if part_i == FEM_PARTITION_IDX and part_j == FEM_PARTITION_IDX:
                            if fixed[i] == 0 and fixed[j] == 0:
                                i_t = triplet_start + qd.atomic_add(contact_cow_dyn.proxy_blocks.n_fem_triplets[()], 1)
                                func_write_triplet(i_t, dofs[i], dofs[j], block, newton_rows.matrix, is_symmetric=True)
                        else:
                            fem_fixed = (part_i == FEM_PARTITION_IDX and fixed[i] != 0) or (
                                part_j == FEM_PARTITION_IDX and fixed[j] != 0
                            )
                            if not fem_fixed:
                                r_a = regions_idx[i]
                                v_a = verts_idx[i]
                                r_b = regions_idx[j]
                                v_b = verts_idx[j]
                                block_out = block
                                need_swap = (part_i == PROXY_PARTITION_IDX and part_j == FEM_PARTITION_IDX) or (
                                    part_i == PROXY_PARTITION_IDX and part_j == PROXY_PARTITION_IDX and v_a > v_b
                                )
                                if need_swap:
                                    r_a = regions_idx[j]
                                    v_a = verts_idx[j]
                                    r_b = regions_idx[i]
                                    v_b = verts_idx[i]
                                    block_out = block.transpose()
                                i_pb = qd.atomic_add(contact_cow_dyn.proxy_blocks.n_blocks[()], 1)
                                if i_pb < contact_cow_dyn.proxy_blocks.entry_idx.shape[0]:
                                    contact_cow_dyn.proxy_blocks.entry_idx[i_pb] = qd.Vector(
                                        [i_b, r_a, v_a, r_b, v_b], dt=gs.qd_int
                                    )
                                    contact_cow_dyn.proxy_blocks.block[i_pb] = block_out

    @qd.func(requires_top_level=True)
    def func_filter_step(
        self,
        contact_cow_dyn: qd.RuntimeTyped,
        halfplanes_pos: qd.Tensor,
        halfplanes_normal: qd.Tensor,
        envs_mask: qd.Tensor,
        alpha_max: qd.Tensor,
    ):
        """Bound per-environment `alpha_max` by conservative directional and screw-path CCD for mutated environments."""
        n_envs = qd.static(self._n_envs)

        if qd.static(self.contact_config.has_halfplanes):
            n_hp = self.contact_info.n_halfplanes[None]
            for i_item in range(contact_cow_dyn.mutated_verts_schedule.total_items[()]):
                i_r, i_b, i_v = func_resolve_work_item(i_item, contact_cow_dyn.mutated_verts_schedule)
                if i_r >= 0 and envs_mask[i_b]:
                    part_begin, _ = func_cow_slice(contact_cow_dyn.vert_partition_idx, i_r, i_b, n_envs)
                    if contact_cow_dyn.vert_partition_idx.pool.data[part_begin + i_v] == FEM_PARTITION_IDX:
                        pos_begin, _ = func_cow_slice(contact_cow_dyn.pos, i_r, i_b, n_envs)
                        disp_begin, _ = func_cow_slice(contact_cow_dyn.displacement, i_r, i_b, n_envs)
                        th_begin, _ = func_cow_slice(contact_cow_dyn.vert_thickness, i_r, i_b, n_envs)
                        dh_begin, _ = func_cow_slice(contact_cow_dyn.vert_d_hat, i_r, i_b, n_envs)
                        x = contact_cow_dyn.pos.pool.data[pos_begin + i_v]
                        disp = contact_cow_dyn.displacement.pool.data[disp_begin + i_v]
                        thickness = contact_cow_dyn.vert_thickness.pool.data[th_begin + i_v]
                        band = contact_cow_dyn.vert_d_hat.pool.data[dh_begin + i_v] + thickness
                        eta = self.contact_info.ccd_eta[None]
                        for i_h in range(n_hp):
                            plane_pos = halfplanes_pos[i_h, i_b]
                            normal = halfplanes_normal[i_h, i_b]
                            if func_is_point_halfplane_in_reach(
                                x, x + disp, plane_pos, normal, inflation=0.0, band=band
                            ):
                                toi, is_bounding = func_point_halfplane_ccd(x, disp, plane_pos, normal, eta, thickness)
                                if is_bounding and qd_isfinite(toi) and toi < 1.0:
                                    qd.atomic_min(alpha_max[i_b], toi)

        has_mutated = contact_cow_dyn.mutated_verts_schedule.total_items[()] > 0
        for i_kind in qd.static(range(2)):
            is_edge_edge = qd.static(i_kind == 1)
            N_A = qd.static(2 if is_edge_edge else 1)
            n_pairs = qd.select(
                has_mutated,
                qd.min(
                    contact_cow_dyn.pairs.n_pairs[i_kind],
                    contact_cow_dyn.pairs.ee_idx.shape[0]
                    if qd.static(is_edge_edge)
                    else contact_cow_dyn.pairs.pt_idx.shape[0],
                ),
                0,
            )
            for i_pair in range(n_pairs):
                pair = qd.Vector.zero(gs.qd_int, 5)
                if qd.static(is_edge_edge):
                    pair = contact_cow_dyn.pairs.ee_idx[i_pair]
                else:
                    pair = contact_cow_dyn.pairs.pt_idx[i_pair]
                i_b = pair[0]
                if envs_mask[i_b]:
                    (
                        regions_idx,
                        verts_idx,
                        _d_hat,
                        thickness,
                        _aw,
                        _res,
                        _fmu,
                        _moll,
                        _ie_a,
                        _ie_b,
                    ) = _func_cow_pair_parameters(
                        i_b,
                        pair[1],
                        pair[2],
                        pair[3],
                        pair[4],
                        contact_cow_dyn,
                        self.contact_info,
                        n_envs,
                        is_edge_edge,
                    )
                    x = _func_cow_stencil_vec3(i_b, regions_idx, verts_idx, contact_cow_dyn.pos, n_envs)
                    disp = _func_cow_stencil_vec3(i_b, regions_idx, verts_idx, contact_cow_dyn.displacement, n_envs)
                    points_a, points_b = func_split_stencil(x, is_edge_edge)
                    displacements_a, displacements_b = func_split_stencil(disp, is_edge_edge)
                    eta = self.contact_info.ccd_eta[None]
                    toc = gs.qd_float(1.0)
                    is_screw = False
                    if qd.static(self.contact_config.has_screw_paths):
                        i_r_a = regions_idx[0]
                        i_v_a = verts_idx[0]
                        i_r_b = regions_idx[N_A]
                        i_v_b = verts_idx[N_A]
                        pa_begin, _ = func_cow_slice(contact_cow_dyn.vert_partition_idx, i_r_a, i_b, n_envs)
                        pb_begin, _ = func_cow_slice(contact_cow_dyn.vert_partition_idx, i_r_b, i_b, n_envs)
                        is_screw_a = self.contact_info.partitions_is_screw_path[
                            contact_cow_dyn.vert_partition_idx.pool.data[pa_begin + i_v_a]
                        ]
                        is_screw_b = self.contact_info.partitions_is_screw_path[
                            contact_cow_dyn.vert_partition_idx.pool.data[pb_begin + i_v_b]
                        ]
                        is_screw = is_screw_a or is_screw_b
                        if is_screw:
                            rotation_a = qd.Vector.zero(gs.qd_float, 3)
                            pivot_a = x[0, :]
                            pivot_displacement_a = disp[0, :]
                            if is_screw_a:
                                sr_a, _ = func_cow_slice(contact_cow_dyn.screw_rotation, i_r_a, i_b, n_envs)
                                sp_a, _ = func_cow_slice(contact_cow_dyn.screw_pivot, i_r_a, i_b, n_envs)
                                sd_a, _ = func_cow_slice(contact_cow_dyn.screw_pivot_disp, i_r_a, i_b, n_envs)
                                rotation_a = contact_cow_dyn.screw_rotation.pool.data[sr_a + i_v_a]
                                pivot_a = contact_cow_dyn.screw_pivot.pool.data[sp_a + i_v_a]
                                pivot_displacement_a = contact_cow_dyn.screw_pivot_disp.pool.data[sd_a + i_v_a]
                            rotation_b = qd.Vector.zero(gs.qd_float, 3)
                            pivot_b = x[N_A, :]
                            pivot_displacement_b = disp[N_A, :]
                            if is_screw_b:
                                sr_b, _ = func_cow_slice(contact_cow_dyn.screw_rotation, i_r_b, i_b, n_envs)
                                sp_b, _ = func_cow_slice(contact_cow_dyn.screw_pivot, i_r_b, i_b, n_envs)
                                sd_b, _ = func_cow_slice(contact_cow_dyn.screw_pivot_disp, i_r_b, i_b, n_envs)
                                rotation_b = contact_cow_dyn.screw_rotation.pool.data[sr_b + i_v_b]
                                pivot_b = contact_cow_dyn.screw_pivot.pool.data[sp_b + i_v_b]
                                pivot_displacement_b = contact_cow_dyn.screw_pivot_disp.pool.data[sd_b + i_v_b]
                            _flag, distance_sq, _d_sq_grad = func_flagged_distance_sq(
                                x, self.contact_info, is_edge_edge
                            )
                            toc_screw, _n_iters, _status = func_screw_ccd(
                                points_a,
                                displacements_a,
                                rotation_a,
                                pivot_a,
                                pivot_displacement_a,
                                points_b,
                                displacements_b,
                                rotation_b,
                                pivot_b,
                                pivot_displacement_b,
                                t_start=0.0,
                                t_end=1.0,
                                distance_start=qd.sqrt(distance_sq),
                                eta=eta,
                                thickness=thickness,
                                max_iters=self.contact_info.ccd_max_iterations[None],
                                is_same_rigid_motion=False,
                            )
                            toc = toc_screw
                    if not is_screw:
                        toc = func_directional_ccd(
                            points_a,
                            points_b,
                            displacements_a,
                            displacements_b,
                            eta,
                            thickness,
                            self.contact_info.ccd_max_iterations[None],
                        )
                    qd.atomic_min(alpha_max[i_b], toc)

    @qd.func(requires_top_level=True)
    def func_evolve(self, contact_cow_dyn: qd.RuntimeTyped, envs: NewtonEnvsState, errno: qd.Tensor):
        """Evolve CoW RCC adhesion beta intensities after a committed substep."""
        if qd.static(self.contact_config.has_adhesion):
            self._adhesion_model.func_evolve(
                contact_cow_dyn.lagged_pairs,
                contact_cow_dyn.adhesion,
                contact_cow_dyn,
                self.contact_info,
                qd.static(self._n_envs),
                errno,
            )


# ------------------------------------------------------------------------------------
# ------------------------------ standalone graph kernels ----------------------------
# ------------------------------------------------------------------------------------


@qd.kernel(graph=True)
def _kernel_cow_contact_search_unswept(
    contact_cow_dyn: qd.RuntimeTyped,
    status: qd.Tensor,
    contact_cow: qd.template(),
):
    contact_cow.func_search(contact_cow_dyn, status, False)


@qd.kernel(graph=True)
def _kernel_cow_contact_search_swept(
    contact_cow_dyn: qd.RuntimeTyped,
    status: qd.Tensor,
    contact_cow: qd.template(),
):
    contact_cow.func_search(contact_cow_dyn, status, True)


def kernel_cow_contact_search(
    contact_cow_dyn: CowContactDynamic,
    status: qd.Tensor,
    contact_cow: CowContactSystem,
    is_swept: bool,
) -> None:
    """Run CoW broad-phase build/refit, dual-tree query, and PT/EE candidate reach filtering.

    Dispatches to separate graph kernels for unswept vs swept queries because they access different field subsets of
    `CowContactDynamic` (`displacement` and screw-path columns are read only when `is_swept=True`).
    """
    if is_swept:
        _kernel_cow_contact_search_swept(contact_cow_dyn, status, contact_cow)
    else:
        _kernel_cow_contact_search_unswept(contact_cow_dyn, status, contact_cow)


@qd.kernel(graph=True)
def kernel_cow_find_intersections(
    contact_cow_dyn: qd.RuntimeTyped,
    intersections: RegionBVHHits,
    contact_cow: qd.template(),
):
    """Run unswept CoW dual-tree query and collect intersecting `(env, r_e, local_e, r_t, local_t)` pairs."""
    contact_cow.func_find_intersections(contact_cow_dyn, intersections)


@qd.kernel(graph=True)
def kernel_cow_init_solve(
    contact_cow_dyn: qd.RuntimeTyped,
    halfplanes_pos: qd.Tensor,
    halfplanes_normal: qd.Tensor,
    errno: qd.Tensor,
    contact_cow: qd.template(),
):
    """Run `CowContactSystem.func_init_solve`."""
    contact_cow.func_init_solve(contact_cow_dyn, halfplanes_pos, halfplanes_normal, errno)


@qd.kernel(graph=True)
def kernel_cow_adapt_parameters(
    contact_cow_dyn: qd.RuntimeTyped,
    envs: NewtonEnvsState,
    contact_cow: qd.template(),
):
    """Run `CowContactSystem.func_adapt_parameters`."""
    contact_cow.func_adapt_parameters(contact_cow_dyn, envs)


@qd.kernel(graph=True)
def kernel_cow_eval_energy(
    contact_cow_dyn: qd.RuntimeTyped,
    halfplanes_pos: qd.Tensor,
    halfplanes_normal: qd.Tensor,
    energies: qd.Tensor,
    envs_mask: qd.Tensor,
    contact_cow: qd.template(),
):
    """Run `CowContactSystem.func_eval_energy`."""
    contact_cow.func_eval_energy(contact_cow_dyn, halfplanes_pos, halfplanes_normal, energies, envs_mask)


@qd.kernel(graph=True)
def kernel_cow_assemble_to_rows(
    triplet_start: int,
    newton_rows: NewtonRowsState,
    contact_cow_dyn: qd.RuntimeTyped,
    halfplanes_pos: qd.Tensor,
    halfplanes_normal: qd.Tensor,
    contact_cow: qd.template(),
):
    """Run `CowContactSystem.func_assemble_to_rows`."""
    contact_cow.func_assemble_to_rows(triplet_start, newton_rows, contact_cow_dyn, halfplanes_pos, halfplanes_normal)


@qd.kernel(graph=True)
def kernel_cow_filter_step(
    contact_cow_dyn: qd.RuntimeTyped,
    halfplanes_pos: qd.Tensor,
    halfplanes_normal: qd.Tensor,
    envs_mask: qd.Tensor,
    alpha_max: qd.Tensor,
    contact_cow: qd.template(),
):
    """Run `CowContactSystem.func_filter_step`."""
    contact_cow.func_filter_step(contact_cow_dyn, halfplanes_pos, halfplanes_normal, envs_mask, alpha_max)


@qd.kernel(graph=True)
def kernel_cow_evolve(
    contact_cow_dyn: qd.RuntimeTyped,
    envs: NewtonEnvsState,
    errno: qd.Tensor,
    contact_cow: qd.template(),
):
    """Run `CowContactSystem.func_evolve`."""
    contact_cow.func_evolve(contact_cow_dyn, envs, errno)


# ------------------------------------------------------------------------------------
# --------------------- pure-device staged ET intersection kernels -------------------
# ------------------------------------------------------------------------------------


@qd.kernel
def _kernel_fill_staged_et_leaves(
    bvh_leaves: RegionBVHLeaves,
    all_pos: qd.types.ndarray(),
    all_tags: qd.types.ndarray(),
    all_tris: qd.types.ndarray(),
    tree_v_begin: qd.types.ndarray(),
    tolerance: float,
):
    """Fill 14-DOP leaves of the scratch check BVH from flat staged triangles on `gs.device`."""
    for i_leaf in range(all_tris.shape[0]):
        i_t = bvh_leaves.tree_idx[i_leaf]
        if i_t >= 0:
            v_off = tree_v_begin[i_t]
            v0 = all_tris[i_leaf, 0]
            v1 = all_tris[i_leaf, 1]
            v2 = all_tris[i_leaf, 2]
            p0 = qd.Vector([all_pos[v_off + v0, 0], all_pos[v_off + v0, 1], all_pos[v_off + v0, 2]])
            p1 = qd.Vector([all_pos[v_off + v1, 0], all_pos[v_off + v1, 1], all_pos[v_off + v1, 2]])
            p2 = qd.Vector([all_pos[v_off + v2, 0], all_pos[v_off + v2, 1], all_pos[v_off + v2, 2]])
            lower, upper = func_dop_empty()
            lower, upper = func_dop_add_point(lower, upper, p0)
            lower, upper = func_dop_add_point(lower, upper, p1)
            lower, upper = func_dop_add_point(lower, upper, p2)
            tag0 = all_tags[v_off + v0]
            tag1 = all_tags[v_off + v1]
            tag2 = all_tags[v_off + v2]
            leaf_tag = qd.select(tag0 > 0 and tag0 == tag1 and tag0 == tag2, tag0, 0)
            bvh_leaves.lower[i_leaf] = lower
            bvh_leaves.upper[i_leaf] = upper
            bvh_leaves.gap[i_leaf] = tolerance
            bvh_leaves.tag[i_leaf] = leaf_tag


@qd.func
def _func_staged_et_intersects(
    i_tree_e: int,
    i_e: int,
    i_tree_t: int,
    i_t: int,
    all_pos: qd.types.ndarray(),
    all_tags: qd.types.ndarray(),
    all_edges: qd.types.ndarray(),
    all_tris: qd.types.ndarray(),
    tree_v_begin: qd.types.ndarray(),
    tree_e_begin: qd.types.ndarray(),
    tree_t_begin: qd.types.ndarray(),
    tolerance: float,
) -> bool:
    """Return whether staged edge `(i_tree_e, i_e)` intersects non-adjacent triangle `(i_tree_t, i_t)`."""
    e_idx = tree_e_begin[i_tree_e] + i_e
    t_idx = tree_t_begin[i_tree_t] + i_t
    ev0 = all_edges[e_idx, 0]
    ev1 = all_edges[e_idx, 1]
    tv0 = all_tris[t_idx, 0]
    tv1 = all_tris[t_idx, 1]
    tv2 = all_tris[t_idx, 2]

    is_kept = True
    if i_tree_e == i_tree_t:
        if ev0 == tv0 or ev0 == tv1 or ev0 == tv2 or ev1 == tv0 or ev1 == tv1 or ev1 == tv2:
            is_kept = False
    if is_kept:
        ve_off = tree_v_begin[i_tree_e]
        vt_off = tree_v_begin[i_tree_t]
        tag_e = all_tags[ve_off + ev0]
        tag_t = all_tags[vt_off + tv0]
        if tag_e > 0 and tag_e == tag_t:
            is_kept = False
    if is_kept:
        ve_off = tree_v_begin[i_tree_e]
        vt_off = tree_v_begin[i_tree_t]
        t1 = qd.Vector([all_pos[vt_off + tv0, 0], all_pos[vt_off + tv0, 1], all_pos[vt_off + tv0, 2]])
        t2 = qd.Vector([all_pos[vt_off + tv1, 0], all_pos[vt_off + tv1, 1], all_pos[vt_off + tv1, 2]])
        t3 = qd.Vector([all_pos[vt_off + tv2, 0], all_pos[vt_off + tv2, 1], all_pos[vt_off + tv2, 2]])
        e1 = qd.Vector([all_pos[ve_off + ev0, 0], all_pos[ve_off + ev0, 1], all_pos[ve_off + ev0, 2]])
        e2 = qd.Vector([all_pos[ve_off + ev1, 0], all_pos[ve_off + ev1, 1], all_pos[ve_off + ev1, 2]])
        is_kept = func_is_edge_triangle_intersecting(t1, t2, t3, e1, e2, tolerance)
    return is_kept


@qd.kernel
def _kernel_test_staged_et_hits(
    hits: RegionBVHHits,
    all_pos: qd.types.ndarray(),
    all_tags: qd.types.ndarray(),
    all_edges: qd.types.ndarray(),
    all_tris: qd.types.ndarray(),
    all_tri_owned_edges: qd.types.ndarray(),
    tree_v_begin: qd.types.ndarray(),
    tree_e_begin: qd.types.ndarray(),
    tree_t_begin: qd.types.ndarray(),
    tree_region: qd.types.ndarray(),
    tolerance: float,
    best_cand: qd.types.ndarray(),
    out_hit: qd.types.ndarray(),
    out_found: qd.types.ndarray(),
):
    """Test dual-tree triangle hits for exact edge-triangle intersections and record the lowest-index hit."""
    INF = qd.static(0x7FFFFFFF)
    for _ in range(1):
        best_cand[0] = INF
        out_found[0] = 0
    n_hits = qd.min(hits.n_hits[()], hits.hits_idx.shape[0])
    for i_h in range(n_hits):
        hit = hits.hits_idx[i_h]
        i_t_a, i_tri_a, i_t_b, i_tri_b = hit[1], hit[2], hit[3], hit[4]
        if not (i_t_a == i_t_b and i_tri_a == i_tri_b):
            t_off_a = tree_t_begin[i_t_a]
            t_off_b = tree_t_begin[i_t_b]
            for k_e in qd.static(range(3)):
                i_e_a = all_tri_owned_edges[t_off_a + i_tri_a, k_e]
                if i_e_a >= 0:
                    if _func_staged_et_intersects(
                        i_t_a,
                        i_e_a,
                        i_t_b,
                        i_tri_b,
                        all_pos,
                        all_tags,
                        all_edges,
                        all_tris,
                        tree_v_begin,
                        tree_e_begin,
                        tree_t_begin,
                        tolerance,
                    ):
                        qd.atomic_min(best_cand[0], i_h * 6 + k_e)
            for k_e in qd.static(range(3)):
                i_e_b = all_tri_owned_edges[t_off_b + i_tri_b, k_e]
                if i_e_b >= 0:
                    if _func_staged_et_intersects(
                        i_t_b,
                        i_e_b,
                        i_t_a,
                        i_tri_a,
                        all_pos,
                        all_tags,
                        all_edges,
                        all_tris,
                        tree_v_begin,
                        tree_e_begin,
                        tree_t_begin,
                        tolerance,
                    ):
                        qd.atomic_min(best_cand[0], i_h * 6 + 3 + k_e)
    for _ in range(1):
        cand = best_cand[0]
        if cand < INF:
            i_h = cand // 6
            sub = cand % 6
            hit = hits.hits_idx[i_h]
            i_b, i_t_a, i_tri_a, i_t_b, i_tri_b = hit[0], hit[1], hit[2], hit[3], hit[4]
            out_hit[0] = i_b
            if sub < 3:
                out_hit[1] = tree_region[i_t_a]
                out_hit[2] = all_tri_owned_edges[tree_t_begin[i_t_a] + i_tri_a, sub]
                out_hit[3] = tree_region[i_t_b]
                out_hit[4] = i_tri_b
            else:
                out_hit[1] = tree_region[i_t_b]
                out_hit[2] = all_tri_owned_edges[tree_t_begin[i_t_b] + i_tri_b, sub - 3]
                out_hit[3] = tree_region[i_t_a]
                out_hit[4] = i_tri_a
            out_found[0] = 1
