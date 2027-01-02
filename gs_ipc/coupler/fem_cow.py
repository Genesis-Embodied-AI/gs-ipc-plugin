"""Per-environment copy-on-write (CoW) FEM shell solver, elastic terms, and constraint migration.

Clean environments (`not env_is_mutated[i_b]`) execute the existing static tiled `FEMSystem` / `FEMTerms` path and
`NewtonStaticBin`. Mutated environments (`env_is_mutated[i_b] == True`) store their node state in private per-env
`CowColumn` slices and their geometry/rest arrays in template-sharing `CowColumn`s across regions `0..R` (region 0 is
the immutable cloth prefix, regions `1..R` are the mutable cloth entities). Untouched mutable regions inside a mutated
environment keep pointing to the shared template prefix with zero duplication.

Mutated environments allocate variable-length DOF rows inside the single FEM DOF segment of `NewtonRowsState` and
assemble inertia, Baraff-Witkin membrane, quadratic bending, and dihedral bending gradients and upper-triangular 3x3
PSD Hessian blocks into `NewtonRowsState.matrix`'s sorted BCOO bin via `SortedAssembleHandlers`.
"""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import NamedTuple

import torch

import quadrants as qd

import genesis as gs
import genesis.utils.geom as gu
from genesis.engine.solvers.fem_solver import FEMVertexConstraints
from genesis.engine.solvers.rigid.data import LinksState
from genesis.utils.data import ENVS, Data, DataKind, Size, field, iter_state_arrays
from genesis.utils.misc import qd_destroy_data, qd_from_torch, qd_isfinite, qd_to_torch
from gs_ipc.materials import (
    func_baraff_witkin_energy,
    func_baraff_witkin_gradient_hessian,
    func_dihedral_angle,
    func_dihedral_bending_energy,
    func_dihedral_bending_gradient_hessian,
    func_quadratic_bending_energy,
    func_quadratic_bending_gradient_hessian,
    func_triangle_deformation_gradient,
    func_triangle_gradient_hessian,
)
from gs_ipc.numerics.bcoo import func_add_by_key, func_write_triplet
from gs_ipc.numerics.newton import (
    FEM_DYNAMIC_MODE,
    NEWTON_ERROR_CODE,
    DofSegmentConfig,
    NewtonEnvsState,
    NewtonStages,
)
from gs_ipc.numerics.newton_rows import NewtonRowsState, func_add_vec3, func_read_vec3
from gs_ipc.topo import (
    CowColumn,
    CowColumnDynamic,
    RangeWorkSchedule,
    RangeWorkScheduleState,
    RegionRegistry,
    ValidatedTransform,
    apply_coo_spmv,
    derive_shell_region,
    func_cow_slice,
    func_resolve_work_item,
)

from .fem_system import VERTEX_CONSTRAINT_STRENGTH_RATIO, FEMShell, FEMSystem
from .fem_terms import BaraffWitkinMembrane, DihedralBending, FEMInertia, QuadraticBending, StableNeoHookean3D

FEM_COW_REGIONS = Size("fem_cow_regions")


class FEMCowInfo(Data, kind=DataKind.CONSTANT):
    """Scalar substep constants and per-environment gravity read by the CoW FEM kernels."""

    substep_dt: qd.Tensor = field(float, shape=())
    gravity: qd.Tensor = field((float, 3), shape=(ENVS,), kind=DataKind.INFO)
    constraint_strength_ratio: qd.Tensor = field(float, shape=())
    constraint_pin_dist: qd.Tensor = field(float, shape=())


class FEMCowLayout(Data, kind=DataKind.SCRATCH):
    """Fixed-size device tables mapping clean and mutated environments to variable-length FEM DOF rows."""

    env_is_mutated: qd.Tensor = field(bool, shape=(ENVS,), ndarray=True)
    env_fem_dof_start: qd.Tensor = field(int, shape=(ENVS,), ndarray=True)
    env_fem_n_verts: qd.Tensor = field(int, shape=(ENVS,), ndarray=True)
    region_vert_offsets: qd.Tensor = field(int, shape=(FEM_COW_REGIONS, ENVS), ndarray=True)
    clean_envs_idx: qd.Tensor = field(int, shape=(ENVS,), ndarray=True)
    n_clean_envs: qd.Tensor = field(int, shape=(), ndarray=True)
    total_fem_dofs: qd.Tensor = field(int, shape=(), ndarray=True)


class CleanVertexConstraints(NamedTuple):
    """Per-vertex constraint snapshot of one clean environment on `gs.device` in global clean vertex indexing."""

    has_constraint: torch.Tensor
    is_soft_constraint: torch.Tensor
    constraint_stiffness: torch.Tensor
    target_pos: torch.Tensor
    link_idx: torch.Tensor
    link_local_pos: torch.Tensor


class _RegionMaterial(NamedTuple):
    thickness: float
    rho: float
    E: float
    shear_modulus: float
    bending: str | None
    bending_E: float
    strain_limit_multiplier: float


class _StagedCowCommit(NamedTuple):
    env_is_mutated: torch.Tensor
    geom_is_shared: torch.Tensor
    n_nodes: torch.Tensor
    n_tris: torch.Tensor
    n_qhinges: torch.Tensor
    n_dhinges: torch.Tensor
    region_vert_offsets: torch.Tensor
    env_fem_n_verts: torch.Tensor
    env_fem_dof_start: torch.Tensor
    clean_envs_idx: torch.Tensor
    n_clean_envs_t: torch.Tensor
    total_fem_dofs_t: torch.Tensor


@dataclass(frozen=True)
class FEMCowDynamic:
    """Published CoW FEM layout, column buffers, and work schedules passed as a `qd.RuntimeTyped` argument.

    Exposes mutated per-(region, env) node positions, next positions, displacements, fixed flags, and scalar DOF
    indices so contact-surface and render bridges can read them directly without modifying the core FEM kernels.
    """

    env_is_mutated: qd.Tensor
    env_fem_dof_start: qd.Tensor
    env_fem_n_verts: qd.Tensor
    region_vert_offsets: qd.Tensor
    clean_envs_idx: qd.Tensor
    n_clean_envs: qd.Tensor
    total_fem_dofs: qd.Tensor

    # Private per-env node state columns (populated for mutated environments across regions 0..R)
    pos: CowColumnDynamic
    vel: CowColumnDynamic
    pos_next: CowColumnDynamic
    vel_next: CowColumnDynamic
    pos_tilde: CowColumnDynamic
    pos_start: CowColumnDynamic
    displacement: CowColumnDynamic
    is_fixed: CowColumnDynamic
    is_kinematic: CowColumnDynamic
    target_pos: CowColumnDynamic
    constraint_mass: CowColumnDynamic
    dof_idx: CowColumnDynamic
    link_idx: CowColumnDynamic
    link_local_pos: CowColumnDynamic
    is_soft_constraint: CowColumnDynamic
    constraint_stiffness: CowColumnDynamic
    has_constraint: CowColumnDynamic

    # Shared-template + CoW-private geometry and rest columns
    node_mass: CowColumnDynamic
    tri_verts_idx: CowColumnDynamic
    tri_rest_inv: CowColumnDynamic
    tri_volume: CowColumnDynamic
    tri_stretch_k: CowColumnDynamic
    tri_shear_k: CowColumnDynamic
    tri_strain_limit: CowColumnDynamic
    qhinge_verts_idx: CowColumnDynamic
    qhinge_form: CowColumnDynamic
    qhinge_k: CowColumnDynamic
    dhinge_verts_idx: CowColumnDynamic
    dhinge_rest_angle: CowColumnDynamic
    dhinge_weight: CowColumnDynamic
    dhinge_k: CowColumnDynamic

    # Fixed-shell work schedules over mutated environments only
    nodes_sched: RangeWorkScheduleState
    tris_sched: RangeWorkScheduleState
    qhinges_sched: RangeWorkScheduleState
    dhinges_sched: RangeWorkScheduleState


# ------------------------------------------------------------------------------------
# -------------------------- device helpers & constraint I/O -------------------------
# ------------------------------------------------------------------------------------


def _device_key(device: torch.device) -> tuple[str, int]:
    """Normalize a `torch.device` to a comparable `(type, index)` pair."""
    if device.type == "cpu":
        return ("cpu", 0)
    return (device.type, 0 if device.index is None else int(device.index))


def _to_normal_tensor(tensor: torch.Tensor, *, dtype: torch.dtype | None = None) -> torch.Tensor:
    """Return a non-inference tensor on the same device with optional `dtype` conversion."""
    target_dtype = tensor.dtype if dtype is None else dtype
    if not tensor.is_inference():
        return tensor if tensor.dtype == target_dtype else tensor.to(dtype=target_dtype)
    with torch.inference_mode(False), torch.no_grad():
        out = torch.empty(tensor.shape, dtype=target_dtype, device=tensor.device)
        out.copy_(tensor)
        return out


def _ingest_static_tensor(data: object, *, dtype: torch.dtype) -> torch.Tensor:
    """Ingest static initialization data (sequence, host array, or tensor) once onto `gs.device`."""
    with torch.inference_mode(False), torch.no_grad():
        if isinstance(data, torch.Tensor):
            if data.is_inference():
                out = torch.empty(data.shape, dtype=dtype, device=gs.device)
                out.copy_(data)
                return out
            return data.to(dtype=dtype, device=gs.device)
        return torch.as_tensor(data, dtype=dtype, device=gs.device)


_ALLOWED_INT_DTYPES = (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64)


def _require_device_tensor(obj: object, *, name: str, kind: str) -> torch.Tensor:
    """Validate that `obj` is a `torch.Tensor` on `gs.device` matching dtype kind `'int'`, `'float'`, or `'bool'`."""
    if not isinstance(obj, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor on {gs.device}, got {type(obj).__name__}.")
    if _device_key(obj.device) != _device_key(gs.device):
        raise TypeError(f"{name} must reside on {gs.device}, got {obj.device}.")
    if kind == "int":
        if obj.dtype not in _ALLOWED_INT_DTYPES:
            raise TypeError(f"{name} must have an integer dtype, got {obj.dtype}.")
    elif kind == "float":
        if not obj.is_floating_point() or obj.is_complex():
            raise TypeError(f"{name} must have a floating-point dtype, got {obj.dtype}.")
    elif kind == "bool":
        if obj.dtype != torch.bool:
            raise TypeError(f"{name} must have dtype torch.bool, got {obj.dtype}.")
    else:
        raise ValueError(f"Unknown dtype kind {kind!r}.")
    return obj


def _empty_constraints(n_verts: int) -> CleanVertexConstraints:
    with torch.inference_mode(False), torch.no_grad():
        return CleanVertexConstraints(
            has_constraint=torch.zeros((n_verts,), dtype=gs.tc_bool, device=gs.device),
            is_soft_constraint=torch.zeros((n_verts,), dtype=gs.tc_bool, device=gs.device),
            constraint_stiffness=torch.zeros((n_verts,), dtype=gs.tc_float, device=gs.device),
            target_pos=torch.zeros((n_verts, 3), dtype=gs.tc_float, device=gs.device),
            link_idx=torch.full((n_verts,), -1, dtype=gs.tc_int, device=gs.device),
            link_local_pos=torch.zeros((n_verts, 3), dtype=gs.tc_float, device=gs.device),
        )


def _slice_constraints(con: CleanVertexConstraints, v_idx: torch.Tensor) -> CleanVertexConstraints:
    with torch.inference_mode(False), torch.no_grad():
        return CleanVertexConstraints(
            has_constraint=con.has_constraint[v_idx],
            is_soft_constraint=con.is_soft_constraint[v_idx],
            constraint_stiffness=con.constraint_stiffness[v_idx],
            target_pos=con.target_pos[v_idx],
            link_idx=con.link_idx[v_idx],
            link_local_pos=con.link_local_pos[v_idx],
        )


def read_fem_vertex_constraints(vertex_constraints: FEMVertexConstraints, env: int) -> CleanVertexConstraints:
    """Snapshot the active vertex constraints of one clean environment from `FEMSolver.vertex_constraints`."""
    with torch.inference_mode(False), torch.no_grad():
        v_to_con = qd_to_torch(vertex_constraints.vertices_constraint_idx, copy=False)[:, env]
        n_verts = int(v_to_con.shape[0])
        out = _empty_constraints(n_verts)
        n_con = int(qd_to_torch(vertex_constraints.n_constraints, copy=False)[env].item())
        if n_con <= 0:
            return out
        constrained_v = torch.nonzero(v_to_con >= 0, as_tuple=False).reshape(-1)
        if int(constrained_v.numel()) == 0:
            return out
        slots = v_to_con[constrained_v].to(dtype=torch.int64)
        target_all = qd_to_torch(vertex_constraints.target_pos, copy=False)[:n_con, env]
        is_soft_all = qd_to_torch(vertex_constraints.is_soft_constraint, copy=False)[:n_con, env]
        stiffness_all = qd_to_torch(vertex_constraints.stiffness, copy=False)[:n_con, env]
        link_idx_all = qd_to_torch(vertex_constraints.link_idx, copy=False)[:n_con, env]
        link_offset_all = qd_to_torch(vertex_constraints.link_offset_pos, copy=False)[:n_con, env]
        link_quat0_all = qd_to_torch(vertex_constraints.link_quat0, copy=False)[:n_con, env]

        out.has_constraint[constrained_v] = True
        out.is_soft_constraint[constrained_v] = is_soft_all[slots].to(dtype=gs.tc_bool)
        out.constraint_stiffness[constrained_v] = stiffness_all[slots].to(dtype=gs.tc_float)
        out.target_pos[constrained_v] = target_all[slots].to(dtype=gs.tc_float)
        out.link_idx[constrained_v] = link_idx_all[slots].to(dtype=gs.tc_int)
        is_linked = out.link_idx[constrained_v] >= 0
        if bool(is_linked.any().item()):
            linked_v = constrained_v[is_linked]
            linked_slots = slots[is_linked]
            # Convert Genesis's (link_offset_pos, link_quat0) to link-frame local position: R(q0)^T @ offset_pos
            offset = link_offset_all[linked_slots].to(dtype=gs.tc_float)
            quat0 = link_quat0_all[linked_slots].to(dtype=gs.tc_float)
            local_pos = gu.transform_by_quat(offset, gu.inv_quat(quat0))
            out.link_local_pos[linked_v] = local_pos
        return out


def _migrate_constraints(transform: ValidatedTransform, old_con: CleanVertexConstraints) -> CleanVertexConstraints:
    """Migrate vertex constraints across COO vertex lineage `W_v` purely on `gs.device`.

    A vertex with a single active parent retains that parent's exact constraint. An interpolated vertex with multiple
    parents inherits convex-interpolated target/local position and stiffness only when every active parent is
    constrained with the same constraint mode (`is_soft_constraint` and `link_idx`); otherwise it is safely released.
    """
    with torch.inference_mode(False), torch.no_grad():
        n_new = transform.n_new_verts
        if n_new == 0 or not bool(old_con.has_constraint.any().item()):
            return _empty_constraints(n_new)

        active = transform.wv_val > 0.0
        if not bool(active.any().item()):
            return _empty_constraints(n_new)

        device = gs.device
        r = transform.wv_row[active].to(dtype=torch.int64)
        c = transform.wv_col[active].to(dtype=torch.int64)
        w = transform.wv_val[active].to(dtype=gs.tc_float)
        dom = transform.dominant_v_parent.to(dtype=torch.int64)

        ref_soft = old_con.is_soft_constraint[dom]
        ref_link = old_con.link_idx[dom]
        mismatch = (
            (~old_con.has_constraint[c])
            | (old_con.is_soft_constraint[c] != ref_soft[r])
            | (old_con.link_idx[c] != ref_link[r])
        )

        n_active = torch.zeros((n_new,), dtype=torch.int64, device=device)
        n_active.index_add_(0, r, torch.ones_like(r))
        n_mismatch = torch.zeros((n_new,), dtype=torch.int64, device=device)
        n_mismatch.index_add_(0, r, mismatch.to(dtype=torch.int64))
        inherited = (n_active > 0) & (n_mismatch == 0)
        if not bool(inherited.any().item()):
            return _empty_constraints(n_new)

        w_sum = torch.zeros((n_new,), dtype=gs.tc_float, device=device)
        w_sum.index_add_(0, r, w)
        w_norm = w / torch.clamp(w_sum[r], min=1e-30)

        interp_stiff = torch.zeros((n_new,), dtype=gs.tc_float, device=device)
        interp_stiff.index_add_(0, r, w_norm * old_con.constraint_stiffness[c])
        interp_target = torch.zeros((n_new, 3), dtype=gs.tc_float, device=device)
        interp_target.index_add_(0, r, w_norm[:, None] * old_con.target_pos[c])
        interp_local = torch.zeros((n_new, 3), dtype=gs.tc_float, device=device)
        interp_local.index_add_(0, r, w_norm[:, None] * old_con.link_local_pos[c])

        is_single = n_active == 1
        stiff = torch.where(is_single, old_con.constraint_stiffness[dom], interp_stiff)
        target = torch.where(is_single[:, None], old_con.target_pos[dom], interp_target)
        local = torch.where(is_single[:, None], old_con.link_local_pos[dom], interp_local)

        zeros_f = torch.zeros((n_new,), dtype=gs.tc_float, device=device)
        zeros_v3 = torch.zeros((n_new, 3), dtype=gs.tc_float, device=device)
        neg_one_i = torch.full((n_new,), -1, dtype=gs.tc_int, device=device)

        return CleanVertexConstraints(
            has_constraint=inherited.to(dtype=gs.tc_bool),
            is_soft_constraint=torch.where(inherited, ref_soft, False).to(dtype=gs.tc_bool),
            constraint_stiffness=torch.where(inherited, stiff, zeros_f),
            target_pos=torch.where(inherited[:, None], target, zeros_v3),
            link_idx=torch.where(inherited, ref_link, neg_one_i),
            link_local_pos=torch.where(inherited[:, None], local, zeros_v3),
        )


def _concat_or_empty(arrays: list[torch.Tensor], tail_shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
    with torch.inference_mode(False), torch.no_grad():
        if not arrays:
            return torch.zeros((0, *tail_shape), dtype=dtype, device=gs.device)
        return torch.cat(arrays, dim=0).to(dtype=dtype, device=gs.device).contiguous()


def _build_region_templates(shells: Sequence[FEMShell]):
    """Build region-local template rest tensors on `gs.device` for a sequence of shells."""
    with torch.inference_mode(False), torch.no_grad():
        clean_v_indices: list[torch.Tensor] = []
        masses: list[torch.Tensor] = []
        tri_verts: list[torch.Tensor] = []
        tri_rest_inv: list[torch.Tensor] = []
        tri_vol: list[torch.Tensor] = []
        tri_stretch: list[torch.Tensor] = []
        tri_shear: list[torch.Tensor] = []
        tri_strain: list[torch.Tensor] = []
        qh_verts: list[torch.Tensor] = []
        qh_form: list[torch.Tensor] = []
        qh_k: list[torch.Tensor] = []
        dh_verts: list[torch.Tensor] = []
        dh_angle: list[torch.Tensor] = []
        dh_weight: list[torch.Tensor] = []
        dh_k: list[torch.Tensor] = []

        v_offset = 0
        for shell in shells:
            pos_t = _ingest_static_tensor(shell.pos, dtype=gs.tc_float)
            tris_t = _ingest_static_tensor(shell.tris, dtype=gs.tc_int)
            n_v = int(pos_t.shape[0])
            clean_v_indices.append(
                torch.arange(shell.v_start, shell.v_start + n_v, dtype=torch.int64, device=gs.device)
            )
            derived = derive_shell_region(
                pos_t,
                tris_t,
                thickness=shell.thickness,
                rho=shell.rho,
                bending=shell.bending,
                bending_E=shell.bending_E,
            )
            n_t = int(derived.triangles_verts_idx.shape[0])
            masses.append(derived.vertices_mass)
            tri_verts.append(derived.triangles_verts_idx + v_offset)
            tri_rest_inv.append(derived.triangles_rest_inv)
            tri_vol.append(derived.triangles_volume)
            tri_stretch.append(torch.full((n_t,), shell.E / 2.0, dtype=gs.tc_float, device=gs.device))
            tri_shear.append(torch.full((n_t,), shell.shear_modulus / 2.0, dtype=gs.tc_float, device=gs.device))
            tri_strain.append(torch.full((n_t,), shell.strain_limit_multiplier, dtype=gs.tc_float, device=gs.device))
            qh_verts.append(derived.quadratic_hinges_verts_idx + v_offset)
            qh_form.append(derived.quadratic_hinges_bending_form)
            qh_k.append(derived.quadratic_hinges_stiffness)
            dh_verts.append(derived.dihedral_hinges_verts_idx + v_offset)
            dh_angle.append(derived.dihedral_hinges_rest_angle)
            dh_weight.append(derived.dihedral_hinges_weight)
            dh_k.append(derived.dihedral_hinges_stiffness)
            v_offset += n_v

        return (
            _concat_or_empty(clean_v_indices, (), torch.int64),
            _concat_or_empty(masses, (), gs.tc_float),
            _concat_or_empty(tri_verts, (3,), gs.tc_int),
            _concat_or_empty(tri_rest_inv, (2, 2), gs.tc_float),
            _concat_or_empty(tri_vol, (), gs.tc_float),
            _concat_or_empty(tri_stretch, (), gs.tc_float),
            _concat_or_empty(tri_shear, (), gs.tc_float),
            _concat_or_empty(tri_strain, (), gs.tc_float),
            _concat_or_empty(qh_verts, (4,), gs.tc_int),
            _concat_or_empty(qh_form, (4, 4), gs.tc_float),
            _concat_or_empty(qh_k, (), gs.tc_float),
            _concat_or_empty(dh_verts, (4,), gs.tc_int),
            _concat_or_empty(dh_angle, (), gs.tc_float),
            _concat_or_empty(dh_weight, (), gs.tc_float),
            _concat_or_empty(dh_k, (), gs.tc_float),
        )


@qd.kernel
def _kernel_set_cow_constraints(
    region: int,
    env: int,
    n_envs: int,
    verts_idx: qd.types.ndarray(),
    target_poss: qd.types.ndarray(),
    is_soft: qd.types.ndarray(),
    stiffness: qd.types.ndarray(),
    link_idx: qd.types.ndarray(),
    link_local_pos: qd.types.ndarray(),
    fem_dyn: qd.RuntimeTyped,
):
    i_has_begin, _ = func_cow_slice(fem_dyn.has_constraint, region, env, n_envs)
    i_soft_begin, _ = func_cow_slice(fem_dyn.is_soft_constraint, region, env, n_envs)
    i_stiff_begin, _ = func_cow_slice(fem_dyn.constraint_stiffness, region, env, n_envs)
    i_target_begin, _ = func_cow_slice(fem_dyn.target_pos, region, env, n_envs)
    i_link_begin, _ = func_cow_slice(fem_dyn.link_idx, region, env, n_envs)
    i_local_begin, _ = func_cow_slice(fem_dyn.link_local_pos, region, env, n_envs)
    for k in range(verts_idx.shape[0]):
        i_v = verts_idx[k]
        fem_dyn.has_constraint.pool.data[i_has_begin + i_v] = True
        fem_dyn.is_soft_constraint.pool.data[i_soft_begin + i_v] = is_soft[k]
        fem_dyn.constraint_stiffness.pool.data[i_stiff_begin + i_v] = stiffness[k]
        fem_dyn.target_pos.pool.data[i_target_begin + i_v] = qd.Vector(
            [target_poss[k, 0], target_poss[k, 1], target_poss[k, 2]]
        )
        fem_dyn.link_idx.pool.data[i_link_begin + i_v] = link_idx[k]
        fem_dyn.link_local_pos.pool.data[i_local_begin + i_v] = qd.Vector(
            [link_local_pos[k, 0], link_local_pos[k, 1], link_local_pos[k, 2]]
        )


@qd.kernel
def _kernel_remove_cow_constraints(
    region: int,
    env: int,
    n_envs: int,
    verts_idx: qd.types.ndarray(),
    fem_dyn: qd.RuntimeTyped,
):
    i_has_begin, _ = func_cow_slice(fem_dyn.has_constraint, region, env, n_envs)
    i_soft_begin, _ = func_cow_slice(fem_dyn.is_soft_constraint, region, env, n_envs)
    i_stiff_begin, _ = func_cow_slice(fem_dyn.constraint_stiffness, region, env, n_envs)
    i_target_begin, _ = func_cow_slice(fem_dyn.target_pos, region, env, n_envs)
    i_link_begin, _ = func_cow_slice(fem_dyn.link_idx, region, env, n_envs)
    i_local_begin, _ = func_cow_slice(fem_dyn.link_local_pos, region, env, n_envs)
    for k in range(verts_idx.shape[0]):
        i_v = verts_idx[k]
        fem_dyn.has_constraint.pool.data[i_has_begin + i_v] = False
        fem_dyn.is_soft_constraint.pool.data[i_soft_begin + i_v] = False
        fem_dyn.constraint_stiffness.pool.data[i_stiff_begin + i_v] = 0.0
        fem_dyn.target_pos.pool.data[i_target_begin + i_v] = qd.Vector.zero(gs.qd_float, 3)
        fem_dyn.link_idx.pool.data[i_link_begin + i_v] = -1
        fem_dyn.link_local_pos.pool.data[i_local_begin + i_v] = qd.Vector.zero(gs.qd_float, 3)


# ------------------------------------------------------------------------------------
# ------------------------------- host state controller ------------------------------
# ------------------------------------------------------------------------------------


class FEMCowState:
    """Host controller owning all CoW FEM columns, work schedules, layout tables, and transactional updates.

    Parameters
    ----------
    registry : RegionRegistry
        The region registry of the scene (region 0 = immutable prefix, regions `1..R` = mutable cloth entities).
    region_shells : Sequence[Sequence[FEMShell] | FEMShell | None]
        Shell definitions per region of length `registry.n_regions`. Entry 0 holds the immutable cloth shells
        (None, empty sequence, a single `FEMShell`, or a sequence of `FEMShell`s). Entries `1..R` each hold the
        `FEMShell` of mutable region `r`.
    substep_dt : float
        Substep duration (s).
    gravity : torch.Tensor | Sequence[float] | qd.Tensor
        Gravity vector of shape `(3,)` or per-environment `(n_envs, 3)`.
    constraint_pin_dist : float
        Distance below which a kinematic vertex constraint locks (`is_fixed = True`).
    constraint_strength_ratio : float, optional
        Ratio of hard kinematic constraint mass to nodal mass. Defaults to `VERTEX_CONSTRAINT_STRENGTH_RATIO`.
    """

    def __init__(
        self,
        registry: RegionRegistry,
        region_shells: Sequence[Sequence[FEMShell] | FEMShell | None],
        *,
        substep_dt: float,
        gravity: torch.Tensor | Sequence[float] | qd.Tensor,
        constraint_pin_dist: float,
        constraint_strength_ratio: float = VERTEX_CONSTRAINT_STRENGTH_RATIO,
        links_state: LinksState | None = None,
    ) -> None:
        assert len(region_shells) == registry.n_regions
        self._registry = registry
        self._n_regions = registry.n_regions
        self._n_envs = registry.n_envs
        self._links_state: LinksState | None = links_state

        # Normalize per-region shells
        normalized_regions: list[list[FEMShell]] = []
        region_materials: list[_RegionMaterial | None] = [None]
        for i_r, entry in enumerate(region_shells):
            if i_r == 0:
                if entry is None:
                    normalized_regions.append([])
                elif isinstance(entry, FEMShell):
                    normalized_regions.append([entry])
                else:
                    normalized_regions.append(list(entry))
            else:
                assert isinstance(entry, FEMShell)
                normalized_regions.append([entry])
                region_materials.append(
                    _RegionMaterial(
                        thickness=entry.thickness,
                        rho=entry.rho,
                        E=entry.E,
                        shear_modulus=entry.shear_modulus,
                        bending=entry.bending,
                        bending_E=entry.bending_E,
                        strain_limit_multiplier=entry.strain_limit_multiplier,
                    )
                )
        self._region_materials: tuple[_RegionMaterial | None, ...] = tuple(region_materials)

        with torch.inference_mode(False), torch.no_grad():
            # Derive shared templates per region on gs.device
            region_clean_v_idx: list[torch.Tensor] = []
            tmpl_node_mass: list[torch.Tensor] = []
            tmpl_tri_verts: list[torch.Tensor] = []
            tmpl_tri_rest_inv: list[torch.Tensor] = []
            tmpl_tri_vol: list[torch.Tensor] = []
            tmpl_tri_stretch: list[torch.Tensor] = []
            tmpl_tri_shear: list[torch.Tensor] = []
            tmpl_tri_strain: list[torch.Tensor] = []
            tmpl_qh_verts: list[torch.Tensor] = []
            tmpl_qh_form: list[torch.Tensor] = []
            tmpl_qh_k: list[torch.Tensor] = []
            tmpl_dh_verts: list[torch.Tensor] = []
            tmpl_dh_angle: list[torch.Tensor] = []
            tmpl_dh_weight: list[torch.Tensor] = []
            tmpl_dh_k: list[torch.Tensor] = []

            for shells_r in normalized_regions:
                (
                    v_idx,
                    mass,
                    tv,
                    tri_inv,
                    tvol,
                    tstretch,
                    tshear,
                    tstrain,
                    qv,
                    qf,
                    qk,
                    dv,
                    da,
                    dw,
                    dk,
                ) = _build_region_templates(shells_r)
                region_clean_v_idx.append(v_idx)
                tmpl_node_mass.append(mass)
                tmpl_tri_verts.append(tv)
                tmpl_tri_rest_inv.append(tri_inv)
                tmpl_tri_vol.append(tvol)
                tmpl_tri_stretch.append(tstretch)
                tmpl_tri_shear.append(tshear)
                tmpl_tri_strain.append(tstrain)
                tmpl_qh_verts.append(qv)
                tmpl_qh_form.append(qf)
                tmpl_qh_k.append(qk)
                tmpl_dh_verts.append(dv)
                tmpl_dh_angle.append(da)
                tmpl_dh_weight.append(dw)
                tmpl_dh_k.append(dk)

            self._region_clean_v_idx: tuple[torch.Tensor, ...] = tuple(region_clean_v_idx)
            self._tmpl_n_nodes = torch.tensor(
                [int(a.shape[0]) for a in tmpl_node_mass], dtype=gs.tc_int, device=gs.device
            )
            self._tmpl_n_tris = torch.tensor(
                [int(a.shape[0]) for a in tmpl_tri_verts], dtype=gs.tc_int, device=gs.device
            )
            self._tmpl_n_qhinges = torch.tensor(
                [int(a.shape[0]) for a in tmpl_qh_verts], dtype=gs.tc_int, device=gs.device
            )
            self._tmpl_n_dhinges = torch.tensor(
                [int(a.shape[0]) for a in tmpl_dh_verts], dtype=gs.tc_int, device=gs.device
            )
            assert bool(torch.equal(self._tmpl_n_nodes, registry.template_verts))
            self._total_clean_verts = int(self._tmpl_n_nodes.sum(dtype=torch.int64).item())

            # Fixed-size constants and layout
            self.info = FEMCowInfo(
                sizes={ENVS: self._n_envs},
                values={
                    "substep_dt": float(substep_dt),
                    "constraint_strength_ratio": float(constraint_strength_ratio),
                    "constraint_pin_dist": float(constraint_pin_dist),
                },
            )
            # Share the live FEMSolver gravity field directly so runtime sim.set_gravity(...) updates mutated envs too
            if isinstance(gravity, (qd.Tensor, qd.Field, qd.Ndarray)):
                self.gravity = gravity
            else:
                gravity_t = _ingest_static_tensor(gravity, dtype=gs.tc_float)
                if gravity_t.ndim == 1:
                    assert gravity_t.shape == (3,)
                    gravity_t = gravity_t.unsqueeze(0).expand(self._n_envs, 3).contiguous()
                else:
                    assert gravity_t.shape == (self._n_envs, 3)
                    gravity_t = gravity_t.contiguous()
                qd_from_torch(self.info.gravity, gravity_t)
                self.gravity = self.info.gravity

            self.layout = FEMCowLayout(sizes={ENVS: self._n_envs, FEM_COW_REGIONS: self._n_regions})

            # Private per-env node state columns (no templates: clean envs hold count=0)
            n_r, n_e = self._n_regions, self._n_envs
            self._pos = CowColumn(n_r, n_e, float, (3,))
            self._vel = CowColumn(n_r, n_e, float, (3,))
            self._pos_next = CowColumn(n_r, n_e, float, (3,))
            self._vel_next = CowColumn(n_r, n_e, float, (3,))
            self._pos_tilde = CowColumn(n_r, n_e, float, (3,))
            self._pos_start = CowColumn(n_r, n_e, float, (3,))
            self._displacement = CowColumn(n_r, n_e, float, (3,))
            self._is_fixed = CowColumn(n_r, n_e, bool)
            self._is_kinematic = CowColumn(n_r, n_e, bool)
            self._target_pos = CowColumn(n_r, n_e, float, (3,))
            self._constraint_mass = CowColumn(n_r, n_e, float)
            self._dof_idx = CowColumn(n_r, n_e, int)
            self._link_idx = CowColumn(n_r, n_e, int)
            self._link_local_pos = CowColumn(n_r, n_e, float, (3,))
            self._is_soft_constraint = CowColumn(n_r, n_e, bool)
            self._constraint_stiffness = CowColumn(n_r, n_e, float)
            self._has_constraint = CowColumn(n_r, n_e, bool)

            # Shared-template + CoW-private geometry/rest columns
            self._node_mass = CowColumn(n_r, n_e, float, templates=tmpl_node_mass)
            self._tri_verts_idx = CowColumn(n_r, n_e, int, (3,), templates=tmpl_tri_verts)
            self._tri_rest_inv = CowColumn(n_r, n_e, float, (2, 2), templates=tmpl_tri_rest_inv)
            self._tri_volume = CowColumn(n_r, n_e, float, templates=tmpl_tri_vol)
            self._tri_stretch_k = CowColumn(n_r, n_e, float, templates=tmpl_tri_stretch)
            self._tri_shear_k = CowColumn(n_r, n_e, float, templates=tmpl_tri_shear)
            self._tri_strain_limit = CowColumn(n_r, n_e, float, templates=tmpl_tri_strain)
            self._qhinge_verts_idx = CowColumn(n_r, n_e, int, (4,), templates=tmpl_qh_verts)
            self._qhinge_form = CowColumn(n_r, n_e, float, (4, 4), templates=tmpl_qh_form)
            self._qhinge_k = CowColumn(n_r, n_e, float, templates=tmpl_qh_k)
            self._dhinge_verts_idx = CowColumn(n_r, n_e, int, (4,), templates=tmpl_dh_verts)
            self._dhinge_rest_angle = CowColumn(n_r, n_e, float, templates=tmpl_dh_angle)
            self._dhinge_weight = CowColumn(n_r, n_e, float, templates=tmpl_dh_weight)
            self._dhinge_k = CowColumn(n_r, n_e, float, templates=tmpl_dh_k)

            self._node_state_columns: tuple[CowColumn, ...] = (
                self._pos,
                self._vel,
                self._pos_next,
                self._vel_next,
                self._pos_tilde,
                self._pos_start,
                self._displacement,
                self._is_fixed,
                self._is_kinematic,
                self._target_pos,
                self._constraint_mass,
                self._dof_idx,
                self._link_idx,
                self._link_local_pos,
                self._is_soft_constraint,
                self._constraint_stiffness,
                self._has_constraint,
            )
            self._geometry_columns: tuple[CowColumn, ...] = (
                self._node_mass,
                self._tri_verts_idx,
                self._tri_rest_inv,
                self._tri_volume,
                self._tri_stretch_k,
                self._tri_shear_k,
                self._tri_strain_limit,
                self._qhinge_verts_idx,
                self._qhinge_form,
                self._qhinge_k,
                self._dhinge_verts_idx,
                self._dhinge_rest_angle,
                self._dhinge_weight,
                self._dhinge_k,
            )
            self._all_columns: tuple[CowColumn, ...] = self._node_state_columns + self._geometry_columns

            # Fixed-shell work schedules (mutated environments only)
            self._nodes_sched = RangeWorkSchedule(n_r, n_e)
            self._tris_sched = RangeWorkSchedule(n_r, n_e)
            self._qhinges_sched = RangeWorkSchedule(n_r, n_e)
            self._dhinges_sched = RangeWorkSchedule(n_r, n_e)

            # Published device mirrors
            self._env_is_mutated = torch.zeros((n_e,), dtype=gs.tc_bool, device=gs.device)
            self._geom_is_shared = torch.ones((n_r, n_e), dtype=gs.tc_bool, device=gs.device)
            self._n_nodes = self._tmpl_n_nodes[:, None].expand(n_r, n_e).clone()
            self._n_tris = self._tmpl_n_tris[:, None].expand(n_r, n_e).clone()
            self._n_qhinges = self._tmpl_n_qhinges[:, None].expand(n_r, n_e).clone()
            self._n_dhinges = self._tmpl_n_dhinges[:, None].expand(n_r, n_e).clone()
            self._region_vert_offsets = torch.zeros((n_r, n_e), dtype=gs.tc_int, device=gs.device)
            self._env_fem_n_verts = torch.zeros((n_e,), dtype=gs.tc_int, device=gs.device)
            self._env_fem_dof_start = torch.zeros((n_e,), dtype=gs.tc_int, device=gs.device)

            self._staged: _StagedCowCommit | None = None
            self._publish_layout(
                self._env_is_mutated,
                self._n_nodes,
            )
            self._dynamic = self._build_dynamic()

    @classmethod
    def from_shells(
        cls,
        registry: RegionRegistry,
        shells: Sequence[FEMShell],
        is_mutable: Sequence[bool],
        *,
        substep_dt: float,
        gravity: torch.Tensor | Sequence[float] | qd.Tensor,
        constraint_pin_dist: float,
        constraint_strength_ratio: float = VERTEX_CONSTRAINT_STRENGTH_RATIO,
        links_state: LinksState | None = None,
    ) -> "FEMCowState":
        """Construct `FEMCowState` by splitting a flat `FEMShell` list into region 0 (immutable) and regions `1..R`."""
        assert len(shells) == len(is_mutable)
        immutable = [shell for shell, mut in zip(shells, is_mutable) if not mut]
        mutable = [shell for shell, mut in zip(shells, is_mutable) if mut]
        return cls(
            registry,
            [immutable, *mutable],
            substep_dt=substep_dt,
            gravity=gravity,
            constraint_pin_dist=constraint_pin_dist,
            constraint_strength_ratio=constraint_strength_ratio,
            links_state=links_state,
        )

    def _compute_layout(self, env_is_mutated: torch.Tensor, n_nodes: torch.Tensor):
        with torch.inference_mode(False), torch.no_grad():
            region_vert_offsets = torch.cumsum(n_nodes, dim=0, dtype=gs.tc_int) - n_nodes
            env_fem_n_verts = n_nodes.sum(dim=0, dtype=gs.tc_int)
            env_fem_dof_start = (3 * (torch.cumsum(env_fem_n_verts, dim=0, dtype=gs.tc_int) - env_fem_n_verts)).to(
                dtype=gs.tc_int
            )
            total_fem_dofs_t = (3 * env_fem_n_verts.sum(dtype=torch.int64)).to(dtype=gs.tc_int)
            clean_idx = torch.nonzero(~env_is_mutated, as_tuple=False).reshape(-1).to(dtype=gs.tc_int)
            n_clean = int(clean_idx.shape[0])
            clean_envs_idx = torch.full((self._n_envs,), -1, dtype=gs.tc_int, device=gs.device)
            if n_clean > 0:
                clean_envs_idx[:n_clean] = clean_idx
            n_clean_envs_t = torch.tensor(n_clean, dtype=gs.tc_int, device=gs.device)
        return (
            region_vert_offsets,
            env_fem_n_verts,
            env_fem_dof_start,
            clean_envs_idx,
            n_clean_envs_t,
            total_fem_dofs_t,
        )

    def _publish_layout(self, env_is_mutated: torch.Tensor, n_nodes: torch.Tensor) -> None:
        (
            region_vert_offsets,
            env_fem_n_verts,
            env_fem_dof_start,
            clean_envs_idx,
            n_clean_envs_t,
            total_fem_dofs_t,
        ) = self._compute_layout(env_is_mutated, n_nodes)
        self._upload_layout(
            env_is_mutated,
            region_vert_offsets,
            env_fem_n_verts,
            env_fem_dof_start,
            clean_envs_idx,
            n_clean_envs_t,
            total_fem_dofs_t,
        )

    def _upload_layout(
        self,
        env_is_mutated: torch.Tensor,
        region_vert_offsets: torch.Tensor,
        env_fem_n_verts: torch.Tensor,
        env_fem_dof_start: torch.Tensor,
        clean_envs_idx: torch.Tensor,
        n_clean_envs_t: torch.Tensor,
        total_fem_dofs_t: torch.Tensor,
    ) -> None:
        self._region_vert_offsets = region_vert_offsets
        self._env_fem_n_verts = env_fem_n_verts
        self._env_fem_dof_start = env_fem_dof_start
        with torch.inference_mode(False), torch.no_grad():
            qd_from_torch(self.layout.env_is_mutated, env_is_mutated)
            qd_from_torch(self.layout.env_fem_dof_start, env_fem_dof_start)
            qd_from_torch(self.layout.env_fem_n_verts, env_fem_n_verts)
            qd_from_torch(self.layout.region_vert_offsets, region_vert_offsets)
            qd_from_torch(self.layout.clean_envs_idx, clean_envs_idx)
            qd_from_torch(self.layout.n_clean_envs, n_clean_envs_t)
            qd_from_torch(self.layout.total_fem_dofs, total_fem_dofs_t)

    def _build_dynamic(self) -> FEMCowDynamic:
        return FEMCowDynamic(
            env_is_mutated=self.layout.env_is_mutated,
            env_fem_dof_start=self.layout.env_fem_dof_start,
            env_fem_n_verts=self.layout.env_fem_n_verts,
            region_vert_offsets=self.layout.region_vert_offsets,
            clean_envs_idx=self.layout.clean_envs_idx,
            n_clean_envs=self.layout.n_clean_envs,
            total_fem_dofs=self.layout.total_fem_dofs,
            pos=self._pos.dynamic,
            vel=self._vel.dynamic,
            pos_next=self._pos_next.dynamic,
            vel_next=self._vel_next.dynamic,
            pos_tilde=self._pos_tilde.dynamic,
            pos_start=self._pos_start.dynamic,
            displacement=self._displacement.dynamic,
            is_fixed=self._is_fixed.dynamic,
            is_kinematic=self._is_kinematic.dynamic,
            target_pos=self._target_pos.dynamic,
            constraint_mass=self._constraint_mass.dynamic,
            dof_idx=self._dof_idx.dynamic,
            link_idx=self._link_idx.dynamic,
            link_local_pos=self._link_local_pos.dynamic,
            is_soft_constraint=self._is_soft_constraint.dynamic,
            constraint_stiffness=self._constraint_stiffness.dynamic,
            has_constraint=self._has_constraint.dynamic,
            node_mass=self._node_mass.dynamic,
            tri_verts_idx=self._tri_verts_idx.dynamic,
            tri_rest_inv=self._tri_rest_inv.dynamic,
            tri_volume=self._tri_volume.dynamic,
            tri_stretch_k=self._tri_stretch_k.dynamic,
            tri_shear_k=self._tri_shear_k.dynamic,
            tri_strain_limit=self._tri_strain_limit.dynamic,
            qhinge_verts_idx=self._qhinge_verts_idx.dynamic,
            qhinge_form=self._qhinge_form.dynamic,
            qhinge_k=self._qhinge_k.dynamic,
            dhinge_verts_idx=self._dhinge_verts_idx.dynamic,
            dhinge_rest_angle=self._dhinge_rest_angle.dynamic,
            dhinge_weight=self._dhinge_weight.dynamic,
            dhinge_k=self._dhinge_k.dynamic,
            nodes_sched=self._nodes_sched.state,
            tris_sched=self._tris_sched.state,
            qhinges_sched=self._qhinges_sched.state,
            dhinges_sched=self._dhinges_sched.state,
        )

    @property
    def dynamic(self) -> FEMCowDynamic:
        """The published `FEMCowDynamic` bundle for kernel launches."""
        return self._dynamic

    @property
    def registry(self) -> RegionRegistry:
        """The associated `RegionRegistry`."""
        return self._registry

    @property
    def n_regions(self) -> int:
        """The number of regions, region 0 included."""
        return self._n_regions

    @property
    def n_envs(self) -> int:
        """The number of environments."""
        return self._n_envs

    @property
    def is_staged(self) -> bool:
        """Whether a topology commit is currently staged."""
        return self._staged is not None

    @property
    def env_is_mutated(self) -> torch.Tensor:
        """Whether each environment is currently on the CoW FEM path (`gs.device` bool tensor)."""
        with torch.inference_mode(False), torch.no_grad():
            return self._env_is_mutated.clone()

    @property
    def env_fem_n_verts(self) -> torch.Tensor:
        """Total FEM vertex count of every environment (`gs.device` int tensor)."""
        with torch.inference_mode(False), torch.no_grad():
            return self._env_fem_n_verts.clone()

    @property
    def env_fem_dof_start(self) -> torch.Tensor:
        """Scalar DOF offset within the FEM segment of every environment (`gs.device` int tensor)."""
        with torch.inference_mode(False), torch.no_grad():
            return self._env_fem_dof_start.clone()

    @property
    def region_vert_offsets(self) -> torch.Tensor:
        """First env-local vertex index of every `(region, env)` slot (`gs.device` int tensor)."""
        with torch.inference_mode(False), torch.no_grad():
            return self._region_vert_offsets.clone()

    def region_geometry_is_shared(self, region: int, env: int) -> bool:
        """Return whether the rest geometry and connectivity columns of `(region, env)` share the region template."""
        if not (0 <= region < self._n_regions and 0 <= env < self._n_envs):
            raise ValueError(f"Slot (region {region}, env {env}) out of range.")
        return bool(self._geom_is_shared[region, env].item())

    def _stage_node_slice(
        self,
        region: int,
        env: int,
        pos: torch.Tensor,
        vel: torch.Tensor,
        con: CleanVertexConstraints,
    ) -> None:
        with torch.inference_mode(False), torch.no_grad():
            n_v = int(pos.shape[0])
            zeros_v3 = torch.zeros((n_v, 3), dtype=gs.tc_float, device=gs.device)
            zeros_b = torch.zeros((n_v,), dtype=gs.tc_bool, device=gs.device)
            zeros_f = torch.zeros((n_v,), dtype=gs.tc_float, device=gs.device)
            zeros_i = torch.zeros((n_v,), dtype=gs.tc_int, device=gs.device)
            for col, data in (
                (self._pos, pos),
                (self._vel, vel),
                (self._pos_next, pos),
                (self._vel_next, vel),
                (self._pos_tilde, pos),
                (self._pos_start, pos),
                (self._displacement, zeros_v3),
                (self._is_fixed, zeros_b),
                (self._is_kinematic, zeros_b),
                (self._target_pos, con.target_pos),
                (self._constraint_mass, zeros_f),
                (self._dof_idx, zeros_i),
                (self._link_idx, con.link_idx),
                (self._link_local_pos, con.link_local_pos),
                (self._is_soft_constraint, con.is_soft_constraint),
                (self._constraint_stiffness, con.constraint_stiffness),
                (self._has_constraint, con.has_constraint),
            ):
                col.stage_next(region, env, n_v)
                col.write_staged(region, env, data)

    def _read_live_constraints(self, region: int, env: int) -> CleanVertexConstraints:
        with torch.inference_mode(False), torch.no_grad():
            return CleanVertexConstraints(
                has_constraint=self._has_constraint.read_slice(region, env).to(dtype=gs.tc_bool),
                is_soft_constraint=self._is_soft_constraint.read_slice(region, env).to(dtype=gs.tc_bool),
                constraint_stiffness=self._constraint_stiffness.read_slice(region, env).to(dtype=gs.tc_float),
                target_pos=self._target_pos.read_slice(region, env).to(dtype=gs.tc_float),
                link_idx=self._link_idx.read_slice(region, env).to(dtype=gs.tc_int),
                link_local_pos=self._link_local_pos.read_slice(region, env).to(dtype=gs.tc_float),
            )

    def stage_commit(
        self,
        transforms: Mapping[tuple[int, int], ValidatedTransform],
        *,
        current_clean_pos: torch.Tensor | None = None,
        current_clean_vel: torch.Tensor | None = None,
        clean_constraints_reader: (FEMVertexConstraints | Callable[[int], CleanVertexConstraints] | None) = None,
    ) -> None:
        """Stage a transactional topology commit across a batch of `(region, env)` transforms on `gs.device`.

        For environments transitioning Clean -> Mutated, node state across regions `0..R` is forked from
        `current_clean_pos`, `current_clean_vel`, and `clean_constraints_reader`; untouched regions keep pointing to
        shared template geometry columns with zero duplication. Live state is never modified until `commit_staged()`.
        """
        assert self._staged is None
        for region, env in transforms:
            if not (1 <= region < self._n_regions and 0 <= env < self._n_envs):
                raise ValueError(f"Slot (region {region}, env {env}) is not a valid mutable region slot.")

        if current_clean_pos is not None:
            _require_device_tensor(current_clean_pos, name="current_clean_pos", kind="float")
            if current_clean_pos.shape != (self._total_clean_verts, self._n_envs, 3):
                raise ValueError(
                    f"current_clean_pos must have shape {(self._total_clean_verts, self._n_envs, 3)}, "
                    f"got {tuple(current_clean_pos.shape)}."
                )
        if current_clean_vel is not None:
            _require_device_tensor(current_clean_vel, name="current_clean_vel", kind="float")
            if current_clean_vel.shape != (self._total_clean_verts, self._n_envs, 3):
                raise ValueError(
                    f"current_clean_vel must have shape {(self._total_clean_verts, self._n_envs, 3)}, "
                    f"got {tuple(current_clean_vel.shape)}."
                )

        touched_envs = sorted({env for _, env in transforms})
        needs_clean_read = any(not bool(self._env_is_mutated[env].item()) for env in touched_envs)
        if needs_clean_read and (current_clean_pos is None or current_clean_vel is None):
            raise ValueError("Clean -> Mutated transition requires `current_clean_pos` and `current_clean_vel`.")

        staged_ok = False
        try:
            with torch.inference_mode(False), torch.no_grad():
                pending_env_is_mutated = self._env_is_mutated.clone()
                pending_geom_is_shared = self._geom_is_shared.clone()
                pending_n_nodes = self._n_nodes.clone()
                pending_n_tris = self._n_tris.clone()
                pending_n_qhinges = self._n_qhinges.clone()
                pending_n_dhinges = self._n_dhinges.clone()

                clean_pos_t: torch.Tensor | None = None
                clean_vel_t: torch.Tensor | None = None
                if needs_clean_read:
                    assert current_clean_pos is not None and current_clean_vel is not None
                    clean_pos_t = _to_normal_tensor(current_clean_pos, dtype=gs.tc_float)
                    clean_vel_t = _to_normal_tensor(current_clean_vel, dtype=gs.tc_float)

                for env in touched_envs:
                    was_clean = not bool(self._env_is_mutated[env].item())
                    pending_env_is_mutated[env] = True
                    clean_con: CleanVertexConstraints | None = None
                    if was_clean:
                        if clean_constraints_reader is None:
                            clean_con = _empty_constraints(self._total_clean_verts)
                        elif isinstance(clean_constraints_reader, FEMVertexConstraints):
                            clean_con = read_fem_vertex_constraints(clean_constraints_reader, env)
                        else:
                            clean_con = clean_constraints_reader(env)

                    for region in range(self._n_regions):
                        transform = transforms.get((region, env))
                        if transform is not None:
                            if was_clean:
                                assert clean_pos_t is not None and clean_vel_t is not None and clean_con is not None
                                v_idx = self._region_clean_v_idx[region]
                                old_pos = clean_pos_t[v_idx, env]
                                old_vel = clean_vel_t[v_idx, env]
                                old_con = _slice_constraints(clean_con, v_idx)
                            else:
                                old_pos = self._pos.read_slice(region, env)
                                old_vel = self._vel.read_slice(region, env)
                                old_con = self._read_live_constraints(region, env)

                            new_pos = apply_coo_spmv(
                                transform.wv_row,
                                transform.wv_col,
                                transform.wv_val,
                                transform.n_new_verts,
                                old_pos,
                            ).to(dtype=gs.tc_float)
                            new_vel = apply_coo_spmv(
                                transform.wv_row,
                                transform.wv_col,
                                transform.wv_val,
                                transform.n_new_verts,
                                old_vel,
                            ).to(dtype=gs.tc_float)
                            new_con = _migrate_constraints(transform, old_con)

                            mat = self._region_materials[region]
                            assert mat is not None
                            derived = derive_shell_region(
                                transform.new_rest_pos,
                                transform.new_tris,
                                thickness=mat.thickness,
                                rho=mat.rho,
                                bending=mat.bending,
                                bending_E=mat.bending_E,
                            )
                            n_v = int(derived.vertices_mass.shape[0])
                            n_t = int(derived.triangles_verts_idx.shape[0])
                            n_qh = int(derived.quadratic_hinges_verts_idx.shape[0])
                            n_dh = int(derived.dihedral_hinges_verts_idx.shape[0])

                            self._stage_node_slice(region, env, new_pos, new_vel, new_con)

                            self._node_mass.stage_next(region, env, n_v)
                            self._node_mass.write_staged(region, env, derived.vertices_mass)

                            for col, data in (
                                (self._tri_verts_idx, derived.triangles_verts_idx),
                                (self._tri_rest_inv, derived.triangles_rest_inv),
                                (self._tri_volume, derived.triangles_volume),
                                (
                                    self._tri_stretch_k,
                                    torch.full((n_t,), mat.E / 2.0, dtype=gs.tc_float, device=gs.device),
                                ),
                                (
                                    self._tri_shear_k,
                                    torch.full((n_t,), mat.shear_modulus / 2.0, dtype=gs.tc_float, device=gs.device),
                                ),
                                (
                                    self._tri_strain_limit,
                                    torch.full(
                                        (n_t,), mat.strain_limit_multiplier, dtype=gs.tc_float, device=gs.device
                                    ),
                                ),
                            ):
                                col.stage_next(region, env, n_t)
                                col.write_staged(region, env, data)

                            for col, data in (
                                (self._qhinge_verts_idx, derived.quadratic_hinges_verts_idx),
                                (self._qhinge_form, derived.quadratic_hinges_bending_form),
                                (self._qhinge_k, derived.quadratic_hinges_stiffness),
                            ):
                                col.stage_next(region, env, n_qh)
                                col.write_staged(region, env, data)

                            for col, data in (
                                (self._dhinge_verts_idx, derived.dihedral_hinges_verts_idx),
                                (self._dhinge_rest_angle, derived.dihedral_hinges_rest_angle),
                                (self._dhinge_weight, derived.dihedral_hinges_weight),
                                (self._dhinge_k, derived.dihedral_hinges_stiffness),
                            ):
                                col.stage_next(region, env, n_dh)
                                col.write_staged(region, env, data)

                            pending_geom_is_shared[region, env] = False
                            pending_n_nodes[region, env] = n_v
                            pending_n_tris[region, env] = n_t
                            pending_n_qhinges[region, env] = n_qh
                            pending_n_dhinges[region, env] = n_dh
                        elif was_clean:
                            # Untouched region of a newly mutated env: fork node state only, share template geometry!
                            assert clean_pos_t is not None and clean_vel_t is not None and clean_con is not None
                            v_idx = self._region_clean_v_idx[region]
                            if int(v_idx.numel()) > 0:
                                self._stage_node_slice(
                                    region,
                                    env,
                                    clean_pos_t[v_idx, env],
                                    clean_vel_t[v_idx, env],
                                    _slice_constraints(clean_con, v_idx),
                                )

                mutated_mask = pending_env_is_mutated[None, :]
                self._nodes_sched.stage(torch.where(mutated_mask, pending_n_nodes, 0))
                self._tris_sched.stage(torch.where(mutated_mask, pending_n_tris, 0))
                self._qhinges_sched.stage(torch.where(mutated_mask, pending_n_qhinges, 0))
                self._dhinges_sched.stage(torch.where(mutated_mask, pending_n_dhinges, 0))

                (
                    region_vert_offsets,
                    env_fem_n_verts,
                    env_fem_dof_start,
                    clean_envs_idx,
                    n_clean_envs_t,
                    total_fem_dofs_t,
                ) = self._compute_layout(pending_env_is_mutated, pending_n_nodes)

                for col in self._all_columns:
                    col.prepare_commit()

                self._staged = _StagedCowCommit(
                    env_is_mutated=pending_env_is_mutated,
                    geom_is_shared=pending_geom_is_shared,
                    n_nodes=pending_n_nodes,
                    n_tris=pending_n_tris,
                    n_qhinges=pending_n_qhinges,
                    n_dhinges=pending_n_dhinges,
                    region_vert_offsets=region_vert_offsets,
                    env_fem_n_verts=env_fem_n_verts,
                    env_fem_dof_start=env_fem_dof_start,
                    clean_envs_idx=clean_envs_idx,
                    n_clean_envs_t=n_clean_envs_t,
                    total_fem_dofs_t=total_fem_dofs_t,
                )
            staged_ok = True
        finally:
            if not staged_ok:
                self.abort_staged()

    def commit_staged(self) -> None:
        """Atomically publish all staged CoW columns, work schedules, and DOF layout tables with zero allocations."""
        assert self._staged is not None
        staged = self._staged
        with torch.inference_mode(False), torch.no_grad():
            for col in self._all_columns:
                col.commit_staged()
            self._nodes_sched.commit()
            self._tris_sched.commit()
            self._qhinges_sched.commit()
            self._dhinges_sched.commit()

            self._env_is_mutated = staged.env_is_mutated
            self._geom_is_shared = staged.geom_is_shared
            self._n_nodes = staged.n_nodes
            self._n_tris = staged.n_tris
            self._n_qhinges = staged.n_qhinges
            self._n_dhinges = staged.n_dhinges
            self._upload_layout(
                staged.env_is_mutated,
                staged.region_vert_offsets,
                staged.env_fem_n_verts,
                staged.env_fem_dof_start,
                staged.clean_envs_idx,
                staged.n_clean_envs_t,
                staged.total_fem_dofs_t,
            )
        self._staged = None
        self._dynamic = self._build_dynamic()

    def abort_staged(self) -> None:
        """Atomically discard all staged CoW slices and schedules, leaving live state untouched."""
        for col in self._all_columns:
            col.abort_staged()
        self._nodes_sched.abort()
        self._tris_sched.abort()
        self._qhinges_sched.abort()
        self._dhinges_sched.abort()
        self._staged = None

    def reset_envs(self, envs_idx: torch.Tensor | Sequence[int] | None = None) -> None:
        """Revert all CoW columns of the selected environments to shared/empty in O(1) and rebuild schedules."""
        assert self._staged is None
        with torch.inference_mode(False), torch.no_grad():
            if envs_idx is None:
                envs_t = torch.arange(self._n_envs, dtype=torch.int64, device=gs.device)
            elif isinstance(envs_idx, torch.Tensor):
                if envs_idx.dtype not in _ALLOWED_INT_DTYPES:
                    raise TypeError(f"envs_idx must have an integer dtype, got {envs_idx.dtype}.")
                if envs_idx.is_inference():
                    buf = torch.empty(envs_idx.shape, dtype=torch.int64, device=gs.device)
                    buf.copy_(envs_idx)
                    envs_t = buf.reshape(-1)
                else:
                    envs_t = envs_idx.to(device=gs.device, dtype=torch.int64).reshape(-1)
            else:
                envs_list = list(envs_idx)
                for item in envs_list:
                    if isinstance(item, bool) or not isinstance(item, int):
                        raise TypeError(f"envs_idx elements must be integers, got {type(item).__name__}.")
                envs_t = torch.tensor(envs_list, dtype=torch.int64, device=gs.device).reshape(-1)

            if int(envs_t.numel()) == 0:
                return

            envs_unique = torch.unique(envs_t)
            if bool(((envs_unique < 0) | (envs_unique >= self._n_envs)).any().item()):
                raise ValueError(f"Environments to reset must lie in [0, {self._n_envs}), got {envs_unique.tolist()}.")

            if not bool(self._env_is_mutated[envs_unique].any().item()):
                return

            for i_b in envs_unique.tolist():
                if bool(self._env_is_mutated[i_b].item()):
                    for i_r in range(self._n_regions):
                        for col in self._all_columns:
                            col.stage_revert_to_shared(i_r, i_b)

            new_env_is_mutated = self._env_is_mutated.clone()
            new_geom_is_shared = self._geom_is_shared.clone()
            new_n_nodes = self._n_nodes.clone()
            new_n_tris = self._n_tris.clone()
            new_n_qhinges = self._n_qhinges.clone()
            new_n_dhinges = self._n_dhinges.clone()

            new_env_is_mutated[envs_unique] = False
            new_geom_is_shared[:, envs_unique] = True
            new_n_nodes[:, envs_unique] = self._tmpl_n_nodes[:, None]
            new_n_tris[:, envs_unique] = self._tmpl_n_tris[:, None]
            new_n_qhinges[:, envs_unique] = self._tmpl_n_qhinges[:, None]
            new_n_dhinges[:, envs_unique] = self._tmpl_n_dhinges[:, None]

            for col in self._all_columns:
                col.prepare_commit()
                col.commit_staged()

            self._env_is_mutated = new_env_is_mutated
            self._geom_is_shared = new_geom_is_shared
            self._n_nodes = new_n_nodes
            self._n_tris = new_n_tris
            self._n_qhinges = new_n_qhinges
            self._n_dhinges = new_n_dhinges

            mutated_mask = self._env_is_mutated[None, :]
            self._nodes_sched.stage(torch.where(mutated_mask, self._n_nodes, 0))
            self._nodes_sched.commit()
            self._tris_sched.stage(torch.where(mutated_mask, self._n_tris, 0))
            self._tris_sched.commit()
            self._qhinges_sched.stage(torch.where(mutated_mask, self._n_qhinges, 0))
            self._qhinges_sched.commit()
            self._dhinges_sched.stage(torch.where(mutated_mask, self._n_dhinges, 0))
            self._dhinges_sched.commit()

            self._publish_layout(self._env_is_mutated, self._n_nodes)
            self._dynamic = self._build_dynamic()

    # ---------------------- Runtime state & constraint I/O ------------------------------

    def _check_mutated_slot(self, region: int, env: int) -> None:
        if not (0 <= region < self._n_regions and 0 <= env < self._n_envs):
            raise ValueError(f"Slot (region {region}, env {env}) out of range.")
        if not bool(self._env_is_mutated[env].item()):
            raise ValueError(f"Environment {env} is clean; access its state through FEMSolver.")

    def get_region_positions(self, region: int, env: int) -> torch.Tensor:
        """Return a copy of the live vertex positions of `(region, env)` on the simulation device."""
        self._check_mutated_slot(region, env)
        with torch.inference_mode(False), torch.no_grad():
            return self._pos.read_slice_torch(region, env)

    def get_region_velocities(self, region: int, env: int) -> torch.Tensor:
        """Return a copy of the live vertex velocities of `(region, env)` on the simulation device."""
        self._check_mutated_slot(region, env)
        with torch.inference_mode(False), torch.no_grad():
            return self._vel.read_slice_torch(region, env)

    def set_vertex_constraints(
        self,
        region: int,
        env: int,
        verts_idx: torch.Tensor,
        target_pos: torch.Tensor,
        *,
        is_soft_constraint: bool | torch.Tensor = False,
        stiffness: float | torch.Tensor = 0.0,
        link_idx: int | torch.Tensor = -1,
        link_local_pos: torch.Tensor | None = None,
    ) -> None:
        """Set or overwrite vertex constraints on a mutated environment's region in place on `gs.device`."""
        self._check_mutated_slot(region, env)
        verts_raw = _require_device_tensor(verts_idx, name="verts_idx", kind="int")
        target_raw = _require_device_tensor(target_pos, name="target_pos", kind="float")
        if not isinstance(is_soft_constraint, bool):
            _require_device_tensor(is_soft_constraint, name="is_soft_constraint", kind="bool")
        if isinstance(stiffness, bool) or not isinstance(stiffness, (int, float)):
            _require_device_tensor(stiffness, name="stiffness", kind="float")
        if isinstance(link_idx, bool) or not isinstance(link_idx, int):
            link_raw = _require_device_tensor(link_idx, name="link_idx", kind="int")
            link_scalar: int | None = None
        else:
            link_raw = None
            link_scalar = link_idx
            if link_scalar < -1 or link_scalar > 0x7FFFFFFF:
                raise ValueError(f"link_idx {link_scalar} is out of range.")
            if self._links_state is not None and link_scalar >= self._links_state.pos.shape[0]:
                raise ValueError(f"link_idx {link_scalar} is out of range [0, {self._links_state.pos.shape[0]}).")
        if link_local_pos is not None:
            _require_device_tensor(link_local_pos, name="link_local_pos", kind="float")

        with torch.inference_mode(False), torch.no_grad():
            verts_i64 = _to_normal_tensor(verts_raw).to(dtype=torch.int64).reshape(-1)
            n_sel = int(verts_i64.shape[0])
            link_i64: torch.Tensor | None = None
            if link_raw is not None:
                link_i64 = _to_normal_tensor(link_raw).to(dtype=torch.int64)
                if link_i64.ndim == 0:
                    link_check = link_i64.reshape(1)
                elif link_i64.shape == (n_sel,):
                    link_check = link_i64
                else:
                    raise ValueError(f"link_idx must be scalar or have shape ({n_sel},), got {tuple(link_i64.shape)}.")
                if int(link_check.numel()) > 0:
                    bad_link = (link_check < -1) | (link_check > 0x7FFFFFFF)
                    if self._links_state is not None:
                        bad_link = bad_link | (link_check >= self._links_state.pos.shape[0])
                    if bool(bad_link.any().item()):
                        raise ValueError("link_idx contains an out-of-range rigid link index.")
            if n_sel == 0:
                return
            n_region_verts = int(self._n_nodes[region, env].item())
            if bool(((verts_i64 < 0) | (verts_i64 >= n_region_verts)).any().item()):
                raise ValueError(f"verts_idx must lie in [0, {n_region_verts}) for slot ({region}, {env}).")
            verts_t = verts_i64.to(dtype=gs.tc_int).contiguous()

            targets_t = _to_normal_tensor(target_raw, dtype=gs.tc_float)
            if targets_t.ndim == 1:
                if targets_t.shape != (3,):
                    raise ValueError(f"target_pos must have shape (3,) or ({n_sel}, 3), got {tuple(targets_t.shape)}.")
                targets_t = targets_t.unsqueeze(0).expand(n_sel, 3).contiguous()
            elif targets_t.shape == (n_sel, 3):
                targets_t = targets_t.contiguous()
            else:
                raise ValueError(f"target_pos must have shape (3,) or ({n_sel}, 3), got {tuple(targets_t.shape)}.")

            if isinstance(is_soft_constraint, bool):
                is_soft_t = torch.full((n_sel,), is_soft_constraint, dtype=gs.tc_bool, device=gs.device)
            else:
                is_soft_t = _to_normal_tensor(is_soft_constraint, dtype=gs.tc_bool)
                if is_soft_t.ndim == 0:
                    is_soft_t = is_soft_t.expand(n_sel).contiguous()
                elif is_soft_t.shape == (n_sel,):
                    is_soft_t = is_soft_t.contiguous()
                else:
                    raise ValueError(
                        f"is_soft_constraint must be scalar or have shape ({n_sel},), got {tuple(is_soft_t.shape)}."
                    )

            if isinstance(stiffness, (int, float)) and not isinstance(stiffness, bool):
                stiffness_t = torch.full((n_sel,), float(stiffness), dtype=gs.tc_float, device=gs.device)
            else:
                stiffness_t = _to_normal_tensor(stiffness, dtype=gs.tc_float)
                if stiffness_t.ndim == 0:
                    stiffness_t = stiffness_t.expand(n_sel).contiguous()
                elif stiffness_t.shape == (n_sel,):
                    stiffness_t = stiffness_t.contiguous()
                else:
                    raise ValueError(
                        f"stiffness must be scalar or have shape ({n_sel},), got {tuple(stiffness_t.shape)}."
                    )

            if link_scalar is not None:
                link_idx_t = torch.full((n_sel,), link_scalar, dtype=gs.tc_int, device=gs.device)
            else:
                assert link_i64 is not None
                link_idx_t = link_i64.to(dtype=gs.tc_int)
                if link_idx_t.ndim == 0:
                    link_idx_t = link_idx_t.expand(n_sel).contiguous()
                else:
                    link_idx_t = link_idx_t.contiguous()

            if link_local_pos is None:
                local_t = torch.zeros((n_sel, 3), dtype=gs.tc_float, device=gs.device)
            else:
                local_t = _to_normal_tensor(link_local_pos, dtype=gs.tc_float)
                if local_t.ndim == 1:
                    if local_t.shape != (3,):
                        raise ValueError(
                            f"link_local_pos must have shape (3,) or ({n_sel}, 3), got {tuple(local_t.shape)}."
                        )
                    local_t = local_t.unsqueeze(0).expand(n_sel, 3).contiguous()
                elif local_t.shape == (n_sel, 3):
                    local_t = local_t.contiguous()
                else:
                    raise ValueError(
                        f"link_local_pos must have shape (3,) or ({n_sel}, 3), got {tuple(local_t.shape)}."
                    )

            _kernel_set_cow_constraints(
                region,
                env,
                self._n_envs,
                verts_t,
                targets_t,
                is_soft_t,
                stiffness_t,
                link_idx_t,
                local_t,
                self._dynamic,
            )

    def remove_vertex_constraints(
        self,
        region: int,
        env: int,
        verts_idx: torch.Tensor | None = None,
    ) -> None:
        """Remove vertex constraints from `verts_idx` (or all vertices if None) of a mutated region on `gs.device`."""
        self._check_mutated_slot(region, env)
        n_region_verts = int(self._n_nodes[region, env].item())
        with torch.inference_mode(False), torch.no_grad():
            if verts_idx is None:
                verts_t = torch.arange(n_region_verts, dtype=gs.tc_int, device=gs.device)
            else:
                verts_raw = _require_device_tensor(verts_idx, name="verts_idx", kind="int")
                verts_i64 = _to_normal_tensor(verts_raw).to(dtype=torch.int64).reshape(-1)
                if int(verts_i64.numel()) > 0 and bool(((verts_i64 < 0) | (verts_i64 >= n_region_verts)).any().item()):
                    raise ValueError(f"verts_idx must lie in [0, {n_region_verts}) for slot ({region}, {env}).")
                verts_t = verts_i64.to(dtype=gs.tc_int).contiguous()
            if int(verts_t.numel()) == 0:
                return
            _kernel_remove_cow_constraints(region, env, self._n_envs, verts_t, self._dynamic)

    def destroy(self) -> None:
        """Free all CoW columns, work schedules, and fixed-size layout/info buffers."""
        for col in self._all_columns:
            col.destroy()
        for struct in (
            self.info,
            self.layout,
            self._nodes_sched.state,
            self._tris_sched.state,
            self._qhinges_sched.state,
            self._dhinges_sched.state,
        ):
            for _, array in iter_state_arrays(struct):
                qd_destroy_data(array)


# ------------------------------------------------------------------------------------
# ----------------------------- Quadrants Newton handlers ----------------------------
# ------------------------------------------------------------------------------------


@qd.func
def _func_add_cow_stencil_terms(
    i_r: int,
    i_b: int,
    triplet_start: int,
    dof_start: int,
    verts_idx,
    gradient,
    hessian,
    newton_rows: NewtonRowsState,
    fem_dyn: qd.RuntimeTyped,
):
    """Add gradient entries and write upper-triangular 3x3 PSD Hessian triplets for a CoW triangle or hinge."""
    n_envs = fem_dyn.env_is_mutated.shape[0]
    n_stencil = qd.static(verts_idx.n)
    i_fix_begin, _ = func_cow_slice(fem_dyn.is_fixed, i_r, i_b, n_envs)
    base_dof = dof_start + fem_dyn.env_fem_dof_start[i_b] + 3 * fem_dyn.region_vert_offsets[i_r, i_b]
    is_fixed = qd.Vector.zero(gs.qd_int, n_stencil)
    dofs = qd.Vector.zero(gs.qd_int, n_stencil)
    for k in qd.static(range(n_stencil)):
        i_v = verts_idx[k]
        is_fixed[k] = gs.qd_int(fem_dyn.is_fixed.pool.data[i_fix_begin + i_v])
        dofs[k] = base_dof + 3 * i_v
    for k in qd.static(range(n_stencil)):
        if is_fixed[k] == 0:
            func_add_vec3(newton_rows.gradient, dofs[k], gradient[3 * k : 3 * k + 3])
    i_pair = 0
    for i in qd.static(range(n_stencil)):
        for j in qd.static(range(i, n_stencil)):
            block = hessian[3 * i : 3 * i + 3, 3 * j : 3 * j + 3]
            if is_fixed[i] != 0 or is_fixed[j] != 0:
                block = qd.Matrix.zero(gs.qd_float, 3, 3)
            func_write_triplet(triplet_start + i_pair, dofs[i], dofs[j], block, newton_rows.matrix, is_symmetric=True)
            i_pair += 1


@qd.data_oriented
class FEMCowAssemble:
    """Sorted-bin assembly handler for mutated-environment FEM inertia, membrane, and bending terms."""

    def __init__(
        self, segment_config: DofSegmentConfig, cow_info: FEMCowInfo, *, is_combined_dynamic: bool = False
    ) -> None:
        self._segment_config = segment_config
        self._info = cow_info
        self._is_combined_dynamic = is_combined_dynamic

    @qd.func
    def func_is_staging_short(self, dynamic: qd.RuntimeTyped) -> bool:
        """CoW FEM assembly writes directly into `newton_rows.matrix` triplets without intermediate staging."""
        return False

    @qd.func
    def _func_count_blocks_impl(self, fem_dyn: qd.RuntimeTyped) -> int:
        return (
            fem_dyn.nodes_sched.total_items[()]
            + 6 * fem_dyn.tris_sched.total_items[()]
            + 10 * fem_dyn.qhinges_sched.total_items[()]
            + 10 * fem_dyn.dhinges_sched.total_items[()]
        )

    @qd.func
    def func_count_blocks(self, dynamic: qd.RuntimeTyped, is_bound: qd.template()) -> int:
        """Return the exact number of 3x3 Hessian triplets emitted by all mutated environments."""
        n_blocks = gs.qd_int(0)
        if qd.static(self._is_combined_dynamic):
            n_blocks = self._func_count_blocks_impl(dynamic.fem)
        else:
            n_blocks = self._func_count_blocks_impl(dynamic)
        return n_blocks

    @qd.func(requires_top_level=True)
    def func_assemble(self, newton_rows: NewtonRowsState, envs: NewtonEnvsState, dynamic: qd.RuntimeTyped):
        """No-op: gradient and Hessian are evaluated once together in `func_write_blocks` to avoid duplicate work."""
        pass

    @qd.func(requires_top_level=True)
    def func_write_blocks(
        self, triplet_start: int, newton_rows: NewtonRowsState, envs: NewtonEnvsState, dynamic: qd.RuntimeTyped
    ):
        """Evaluate and write mutated FEM inertia, membrane, quadratic, and dihedral gradients and 3x3 triplets."""
        if qd.static(self._is_combined_dynamic):
            self._func_write_blocks_impl(triplet_start, newton_rows, envs, dynamic.fem)
        else:
            self._func_write_blocks_impl(triplet_start, newton_rows, envs, dynamic)

    @qd.func(requires_top_level=True)
    def _func_write_blocks_impl(
        self, triplet_start: int, newton_rows: NewtonRowsState, envs: NewtonEnvsState, fem_dyn: qd.RuntimeTyped
    ):
        TRIANGLE_PAIRS = qd.static(6)
        HINGE_PAIRS = qd.static(10)
        n_envs = fem_dyn.env_is_mutated.shape[0]
        n_nodes = fem_dyn.nodes_sched.total_items[()]
        n_tris = fem_dyn.tris_sched.total_items[()]
        n_qhinges = fem_dyn.qhinges_sched.total_items[()]
        n_dhinges = fem_dyn.dhinges_sched.total_items[()]

        t_nodes = triplet_start
        t_tris = t_nodes + n_nodes
        t_qhinges = t_tris + TRIANGLE_PAIRS * n_tris
        t_dhinges = t_qhinges + HINGE_PAIRS * n_qhinges

        # 1. Inertia and vertex-constraint pull (1 diagonal triplet per node)
        for i_item in range(n_nodes):
            i_r, i_b, i_v = func_resolve_work_item(i_item, fem_dyn.nodes_sched)
            dof_start = newton_rows.segments_start[qd.static(self._segment_config.segment_idx)]
            i_dof = dof_start + fem_dyn.env_fem_dof_start[i_b] + 3 * (fem_dyn.region_vert_offsets[i_r, i_b] + i_v)
            i_fix_begin, _ = func_cow_slice(fem_dyn.is_fixed, i_r, i_b, n_envs)
            hessian = qd.Matrix.identity(gs.qd_float, 3)
            if not fem_dyn.is_fixed.pool.data[i_fix_begin + i_v]:
                i_mass_begin, _ = func_cow_slice(fem_dyn.node_mass, i_r, i_b, n_envs)
                i_kin_begin, _ = func_cow_slice(fem_dyn.is_kinematic, i_r, i_b, n_envs)
                i_cmass_begin, _ = func_cow_slice(fem_dyn.constraint_mass, i_r, i_b, n_envs)
                i_pn_begin, _ = func_cow_slice(fem_dyn.pos_next, i_r, i_b, n_envs)
                i_tilde_begin, _ = func_cow_slice(fem_dyn.pos_tilde, i_r, i_b, n_envs)
                i_target_begin, _ = func_cow_slice(fem_dyn.target_pos, i_r, i_b, n_envs)
                mass = fem_dyn.node_mass.pool.data[i_mass_begin + i_v]
                if fem_dyn.is_kinematic.pool.data[i_kin_begin + i_v]:
                    mass = gs.qd_float(0.0)
                cmass = fem_dyn.constraint_mass.pool.data[i_cmass_begin + i_v]
                x = fem_dyn.pos_next.pool.data[i_pn_begin + i_v]
                gradient = mass * (x - fem_dyn.pos_tilde.pool.data[i_tilde_begin + i_v]) + cmass * (
                    x - fem_dyn.target_pos.pool.data[i_target_begin + i_v]
                )
                hessian = (mass + cmass) * qd.Matrix.identity(gs.qd_float, 3)
                func_add_vec3(newton_rows.gradient, i_dof, gradient)
            func_write_triplet(t_nodes + i_item, i_dof, i_dof, hessian, newton_rows.matrix, is_symmetric=True)

        # 2. Baraff-Witkin membrane (6 upper-triangular triplets per triangle)
        for i_item in range(n_tris):
            i_r, i_b, i_t = func_resolve_work_item(i_item, fem_dyn.tris_sched)
            dt = self._info.substep_dt[None]
            dof_start = newton_rows.segments_start[qd.static(self._segment_config.segment_idx)]
            i_tv_begin, _ = func_cow_slice(fem_dyn.tri_verts_idx, i_r, i_b, n_envs)
            i_inv_begin, _ = func_cow_slice(fem_dyn.tri_rest_inv, i_r, i_b, n_envs)
            i_vol_begin, _ = func_cow_slice(fem_dyn.tri_volume, i_r, i_b, n_envs)
            i_st_begin, _ = func_cow_slice(fem_dyn.tri_stretch_k, i_r, i_b, n_envs)
            i_sh_begin, _ = func_cow_slice(fem_dyn.tri_shear_k, i_r, i_b, n_envs)
            i_sl_begin, _ = func_cow_slice(fem_dyn.tri_strain_limit, i_r, i_b, n_envs)
            i_pn_begin, _ = func_cow_slice(fem_dyn.pos_next, i_r, i_b, n_envs)
            verts_idx = fem_dyn.tri_verts_idx.pool.data[i_tv_begin + i_t]
            rest_inv = fem_dyn.tri_rest_inv.pool.data[i_inv_begin + i_t]
            F = func_triangle_deformation_gradient(
                fem_dyn.pos_next.pool.data[i_pn_begin + verts_idx[0]],
                fem_dyn.pos_next.pool.data[i_pn_begin + verts_idx[1]],
                fem_dyn.pos_next.pool.data[i_pn_begin + verts_idx[2]],
                rest_inv,
            )
            grad_F, hess_F = func_baraff_witkin_gradient_hessian(
                F,
                fem_dyn.tri_stretch_k.pool.data[i_st_begin + i_t],
                fem_dyn.tri_shear_k.pool.data[i_sh_begin + i_t],
                fem_dyn.tri_strain_limit.pool.data[i_sl_begin + i_t],
            )
            gradient, hessian = func_triangle_gradient_hessian(rest_inv, grad_F, hess_F)
            scale = dt * dt * fem_dyn.tri_volume.pool.data[i_vol_begin + i_t]
            _func_add_cow_stencil_terms(
                i_r,
                i_b,
                t_tris + TRIANGLE_PAIRS * i_item,
                dof_start,
                verts_idx,
                scale * gradient,
                scale * hessian,
                newton_rows,
                fem_dyn,
            )

        # 3. Quadratic bending (10 upper-triangular triplets per hinge)
        for i_item in range(n_qhinges):
            i_r, i_b, i_h = func_resolve_work_item(i_item, fem_dyn.qhinges_sched)
            dt = self._info.substep_dt[None]
            dof_start = newton_rows.segments_start[qd.static(self._segment_config.segment_idx)]
            i_qv_begin, _ = func_cow_slice(fem_dyn.qhinge_verts_idx, i_r, i_b, n_envs)
            i_qf_begin, _ = func_cow_slice(fem_dyn.qhinge_form, i_r, i_b, n_envs)
            i_qk_begin, _ = func_cow_slice(fem_dyn.qhinge_k, i_r, i_b, n_envs)
            i_pn_begin, _ = func_cow_slice(fem_dyn.pos_next, i_r, i_b, n_envs)
            verts_idx = fem_dyn.qhinge_verts_idx.pool.data[i_qv_begin + i_h]
            positions = qd.Matrix.zero(gs.qd_float, 4, 3)
            for k in qd.static(range(4)):
                positions[k, :] = fem_dyn.pos_next.pool.data[i_pn_begin + verts_idx[k]]
            gradient, hessian = func_quadratic_bending_gradient_hessian(
                positions,
                fem_dyn.qhinge_form.pool.data[i_qf_begin + i_h],
                fem_dyn.qhinge_k.pool.data[i_qk_begin + i_h],
            )
            _func_add_cow_stencil_terms(
                i_r,
                i_b,
                t_qhinges + HINGE_PAIRS * i_item,
                dof_start,
                verts_idx,
                dt * dt * gradient,
                dt * dt * hessian,
                newton_rows,
                fem_dyn,
            )

        # 4. Dihedral bending (10 upper-triangular triplets per hinge)
        for i_item in range(n_dhinges):
            i_r, i_b, i_h = func_resolve_work_item(i_item, fem_dyn.dhinges_sched)
            dt = self._info.substep_dt[None]
            dof_start = newton_rows.segments_start[qd.static(self._segment_config.segment_idx)]
            i_dv_begin, _ = func_cow_slice(fem_dyn.dhinge_verts_idx, i_r, i_b, n_envs)
            i_da_begin, _ = func_cow_slice(fem_dyn.dhinge_rest_angle, i_r, i_b, n_envs)
            i_dw_begin, _ = func_cow_slice(fem_dyn.dhinge_weight, i_r, i_b, n_envs)
            i_dk_begin, _ = func_cow_slice(fem_dyn.dhinge_k, i_r, i_b, n_envs)
            i_pn_begin, _ = func_cow_slice(fem_dyn.pos_next, i_r, i_b, n_envs)
            verts_idx = fem_dyn.dhinge_verts_idx.pool.data[i_dv_begin + i_h]
            positions = qd.Matrix.zero(gs.qd_float, 4, 3)
            for k in qd.static(range(4)):
                positions[k, :] = fem_dyn.pos_next.pool.data[i_pn_begin + verts_idx[k]]
            gradient, hessian = func_dihedral_bending_gradient_hessian(
                positions,
                fem_dyn.dhinge_rest_angle.pool.data[i_da_begin + i_h],
                fem_dyn.dhinge_weight.pool.data[i_dw_begin + i_h],
                fem_dyn.dhinge_k.pool.data[i_dk_begin + i_h],
            )
            _func_add_cow_stencil_terms(
                i_r,
                i_b,
                t_dhinges + HINGE_PAIRS * i_item,
                dof_start,
                verts_idx,
                dt * dt * gradient,
                dt * dt * hessian,
                newton_rows,
                fem_dyn,
            )


@qd.data_oriented
class FEMCowEnergy:
    """Energy handler accumulating mutated-environment inertia, membrane, quadratic, and dihedral energies."""

    def __init__(self, cow_info: FEMCowInfo, *, is_combined_dynamic: bool = False) -> None:
        self._info = cow_info
        self._is_combined_dynamic = is_combined_dynamic

    @qd.func(requires_top_level=True)
    def func_eval_energy(self, energies: qd.Tensor, envs_mask: qd.Tensor, dynamic: qd.RuntimeTyped):
        """Accumulate per-environment CoW FEM energies into `energies` for masked mutated environments."""
        if qd.static(self._is_combined_dynamic):
            self._func_eval_energy_impl(energies, envs_mask, dynamic.fem)
        else:
            self._func_eval_energy_impl(energies, envs_mask, dynamic)

    @qd.func(requires_top_level=True)
    def _func_eval_energy_impl(self, energies: qd.Tensor, envs_mask: qd.Tensor, fem_dyn: qd.RuntimeTyped):
        BLOCK_DIM = qd.static(256)
        n_envs = fem_dyn.env_is_mutated.shape[0]

        # 1. Inertia + vertex-constraint energy
        n_nodes = fem_dyn.nodes_sched.total_items[()]
        qd.loop_config(block_dim=BLOCK_DIM)
        for i_blk, tid in qd.ndrange((n_nodes + BLOCK_DIM - 1) // BLOCK_DIM, BLOCK_DIM):
            i_item = i_blk * BLOCK_DIM + tid
            i_b_key = gs.qd_int(-1)
            energy = gs.qd_float(0.0)
            if i_item < n_nodes:
                i_r, i_b, i_v = func_resolve_work_item(i_item, fem_dyn.nodes_sched)
                i_fix_begin, _ = func_cow_slice(fem_dyn.is_fixed, i_r, i_b, n_envs)
                if envs_mask[i_b] and not fem_dyn.is_fixed.pool.data[i_fix_begin + i_v]:
                    i_b_key = i_b
                    i_mass_begin, _ = func_cow_slice(fem_dyn.node_mass, i_r, i_b, n_envs)
                    i_kin_begin, _ = func_cow_slice(fem_dyn.is_kinematic, i_r, i_b, n_envs)
                    i_cmass_begin, _ = func_cow_slice(fem_dyn.constraint_mass, i_r, i_b, n_envs)
                    i_pn_begin, _ = func_cow_slice(fem_dyn.pos_next, i_r, i_b, n_envs)
                    i_tilde_begin, _ = func_cow_slice(fem_dyn.pos_tilde, i_r, i_b, n_envs)
                    i_target_begin, _ = func_cow_slice(fem_dyn.target_pos, i_r, i_b, n_envs)
                    mass = fem_dyn.node_mass.pool.data[i_mass_begin + i_v]
                    if fem_dyn.is_kinematic.pool.data[i_kin_begin + i_v]:
                        mass = gs.qd_float(0.0)
                    x = fem_dyn.pos_next.pool.data[i_pn_begin + i_v]
                    energy = 0.5 * mass * (x - fem_dyn.pos_tilde.pool.data[i_tilde_begin + i_v]).norm_sqr() + 0.5 * (
                        fem_dyn.constraint_mass.pool.data[i_cmass_begin + i_v]
                        * (x - fem_dyn.target_pos.pool.data[i_target_begin + i_v]).norm_sqr()
                    )
            func_add_by_key(i_b_key, energy, energies)

        # 2. Baraff-Witkin membrane energy
        n_tris = fem_dyn.tris_sched.total_items[()]
        qd.loop_config(block_dim=BLOCK_DIM)
        for i_blk, tid in qd.ndrange((n_tris + BLOCK_DIM - 1) // BLOCK_DIM, BLOCK_DIM):
            i_item = i_blk * BLOCK_DIM + tid
            i_b_key = gs.qd_int(-1)
            energy = gs.qd_float(0.0)
            if i_item < n_tris:
                i_r, i_b, i_t = func_resolve_work_item(i_item, fem_dyn.tris_sched)
                if envs_mask[i_b]:
                    dt = self._info.substep_dt[None]
                    i_b_key = i_b
                    i_tv_begin, _ = func_cow_slice(fem_dyn.tri_verts_idx, i_r, i_b, n_envs)
                    i_inv_begin, _ = func_cow_slice(fem_dyn.tri_rest_inv, i_r, i_b, n_envs)
                    i_vol_begin, _ = func_cow_slice(fem_dyn.tri_volume, i_r, i_b, n_envs)
                    i_st_begin, _ = func_cow_slice(fem_dyn.tri_stretch_k, i_r, i_b, n_envs)
                    i_sh_begin, _ = func_cow_slice(fem_dyn.tri_shear_k, i_r, i_b, n_envs)
                    i_sl_begin, _ = func_cow_slice(fem_dyn.tri_strain_limit, i_r, i_b, n_envs)
                    i_pn_begin, _ = func_cow_slice(fem_dyn.pos_next, i_r, i_b, n_envs)
                    verts_idx = fem_dyn.tri_verts_idx.pool.data[i_tv_begin + i_t]
                    F = func_triangle_deformation_gradient(
                        fem_dyn.pos_next.pool.data[i_pn_begin + verts_idx[0]],
                        fem_dyn.pos_next.pool.data[i_pn_begin + verts_idx[1]],
                        fem_dyn.pos_next.pool.data[i_pn_begin + verts_idx[2]],
                        fem_dyn.tri_rest_inv.pool.data[i_inv_begin + i_t],
                    )
                    energy = (dt * dt * fem_dyn.tri_volume.pool.data[i_vol_begin + i_t]) * func_baraff_witkin_energy(
                        F,
                        fem_dyn.tri_stretch_k.pool.data[i_st_begin + i_t],
                        fem_dyn.tri_shear_k.pool.data[i_sh_begin + i_t],
                        fem_dyn.tri_strain_limit.pool.data[i_sl_begin + i_t],
                    )
            func_add_by_key(i_b_key, energy, energies)

        # 3. Quadratic bending energy
        n_qhinges = fem_dyn.qhinges_sched.total_items[()]
        qd.loop_config(block_dim=BLOCK_DIM)
        for i_blk, tid in qd.ndrange((n_qhinges + BLOCK_DIM - 1) // BLOCK_DIM, BLOCK_DIM):
            i_item = i_blk * BLOCK_DIM + tid
            i_b_key = gs.qd_int(-1)
            energy = gs.qd_float(0.0)
            if i_item < n_qhinges:
                i_r, i_b, i_h = func_resolve_work_item(i_item, fem_dyn.qhinges_sched)
                if envs_mask[i_b]:
                    dt = self._info.substep_dt[None]
                    i_b_key = i_b
                    i_qv_begin, _ = func_cow_slice(fem_dyn.qhinge_verts_idx, i_r, i_b, n_envs)
                    i_qf_begin, _ = func_cow_slice(fem_dyn.qhinge_form, i_r, i_b, n_envs)
                    i_qk_begin, _ = func_cow_slice(fem_dyn.qhinge_k, i_r, i_b, n_envs)
                    i_pn_begin, _ = func_cow_slice(fem_dyn.pos_next, i_r, i_b, n_envs)
                    verts_idx = fem_dyn.qhinge_verts_idx.pool.data[i_qv_begin + i_h]
                    positions = qd.Matrix.zero(gs.qd_float, 4, 3)
                    for k in qd.static(range(4)):
                        positions[k, :] = fem_dyn.pos_next.pool.data[i_pn_begin + verts_idx[k]]
                    energy = (dt * dt) * func_quadratic_bending_energy(
                        positions,
                        fem_dyn.qhinge_form.pool.data[i_qf_begin + i_h],
                        fem_dyn.qhinge_k.pool.data[i_qk_begin + i_h],
                    )
            func_add_by_key(i_b_key, energy, energies)

        # 4. Dihedral bending energy
        n_dhinges = fem_dyn.dhinges_sched.total_items[()]
        qd.loop_config(block_dim=BLOCK_DIM)
        for i_blk, tid in qd.ndrange((n_dhinges + BLOCK_DIM - 1) // BLOCK_DIM, BLOCK_DIM):
            i_item = i_blk * BLOCK_DIM + tid
            i_b_key = gs.qd_int(-1)
            energy = gs.qd_float(0.0)
            if i_item < n_dhinges:
                i_r, i_b, i_h = func_resolve_work_item(i_item, fem_dyn.dhinges_sched)
                if envs_mask[i_b]:
                    dt = self._info.substep_dt[None]
                    i_b_key = i_b
                    i_dv_begin, _ = func_cow_slice(fem_dyn.dhinge_verts_idx, i_r, i_b, n_envs)
                    i_da_begin, _ = func_cow_slice(fem_dyn.dhinge_rest_angle, i_r, i_b, n_envs)
                    i_dw_begin, _ = func_cow_slice(fem_dyn.dhinge_weight, i_r, i_b, n_envs)
                    i_dk_begin, _ = func_cow_slice(fem_dyn.dhinge_k, i_r, i_b, n_envs)
                    i_pn_begin, _ = func_cow_slice(fem_dyn.pos_next, i_r, i_b, n_envs)
                    verts_idx = fem_dyn.dhinge_verts_idx.pool.data[i_dv_begin + i_h]
                    angle = func_dihedral_angle(
                        fem_dyn.pos_next.pool.data[i_pn_begin + verts_idx[0]],
                        fem_dyn.pos_next.pool.data[i_pn_begin + verts_idx[1]],
                        fem_dyn.pos_next.pool.data[i_pn_begin + verts_idx[2]],
                        fem_dyn.pos_next.pool.data[i_pn_begin + verts_idx[3]],
                    )
                    energy = (dt * dt) * func_dihedral_bending_energy(
                        angle,
                        fem_dyn.dhinge_rest_angle.pool.data[i_da_begin + i_h],
                        fem_dyn.dhinge_weight.pool.data[i_dw_begin + i_h],
                        fem_dyn.dhinge_k.pool.data[i_dk_begin + i_h],
                    )
            func_add_by_key(i_b_key, energy, energies)


@qd.data_oriented
class FEMCowHandlers:
    """Quadrants Newton stage handlers for mutated-environment CoW FEM nodes, assembly, and energies.

    When `fem_segment_config` is provided (mixed clean + mutated batch alongside `FEMSystem`), `FEMCowHandlers`
    shares the existing FEM DOF segment (`FEMSystem.func_count_rows` reports `total_fem_dofs` and this handler
    reports 0 rows). When `fem_segment_config` is None (standalone CoW-only mode), this handler owns its own segment
    and reports `total_fem_dofs`.
    """

    def __init__(
        self,
        cow_state: FEMCowState,
        *,
        fem_segment_config: DofSegmentConfig | None = None,
        links_state: LinksState | None = None,
        is_combined_dynamic: bool = False,
    ) -> None:
        self._info = cow_state.info
        self._gravity = cow_state.gravity
        self._links_state = links_state
        if links_state is not None and cow_state._links_state is None:
            cow_state._links_state = links_state
        self._has_links_state = links_state is not None
        self._is_combined_dynamic = is_combined_dynamic
        self._owns_segment = fem_segment_config is None
        self.segment_config: DofSegmentConfig | None = fem_segment_config
        self.assemble: FEMCowAssemble | None = None
        self.energy: FEMCowEnergy | None = None

    def build(self, stages: NewtonStages) -> None:
        """Register CoW DOF, sorted assembly, and energy handlers into the Newton stages."""
        own_seg_idx = stages.dofs.add(self)
        if self._owns_segment:
            self.segment_config = DofSegmentConfig(segment_idx=own_seg_idx)
        assert self.segment_config is not None
        mode = FEM_DYNAMIC_MODE.COMBINED_COW if self._is_combined_dynamic else FEM_DYNAMIC_MODE.STANDALONE_COW
        stages.dofs.fem_dynamic_mode = mode
        for handler in (*stages.dofs.items, *stages.assembles.items, *stages.energies.items):
            if isinstance(
                handler,
                (FEMSystem, FEMInertia, BaraffWitkinMembrane, QuadraticBending, DihedralBending, StableNeoHookean3D),
            ):
                handler.fem_dynamic_mode = mode
        self.assemble = FEMCowAssemble(self.segment_config, self._info, is_combined_dynamic=self._is_combined_dynamic)
        self.energy = FEMCowEnergy(self._info, is_combined_dynamic=self._is_combined_dynamic)
        stages.sorted_assembles.add(self.assemble)
        stages.energies.add(self.energy)

    # ---------------------- Prediction (@qd.func) ---------------------------------------

    @qd.func(requires_top_level=True)
    def func_predict(self, dynamic: qd.RuntimeTyped):
        """Predict free node positions and evaluate vertex constraints for all mutated environments."""
        if qd.static(self._is_combined_dynamic):
            self._func_predict_impl(dynamic.fem, self._links_state, has_links=self._has_links_state)
        else:
            self._func_predict_impl(dynamic, self._links_state, has_links=self._has_links_state)

    @qd.func(requires_top_level=True)
    def _func_predict_impl(self, fem_dyn: qd.RuntimeTyped, active_links: qd.template(), has_links: qd.template()):
        n_envs = fem_dyn.env_is_mutated.shape[0]
        n_nodes = fem_dyn.nodes_sched.total_items[()]
        for i_item in range(n_nodes):
            i_r, i_b, i_v = func_resolve_work_item(i_item, fem_dyn.nodes_sched)
            dt = self._info.substep_dt[None]
            i_pos_begin, _ = func_cow_slice(fem_dyn.pos, i_r, i_b, n_envs)
            i_vel_begin, _ = func_cow_slice(fem_dyn.vel, i_r, i_b, n_envs)
            i_tilde_begin, _ = func_cow_slice(fem_dyn.pos_tilde, i_r, i_b, n_envs)
            i_pn_begin, _ = func_cow_slice(fem_dyn.pos_next, i_r, i_b, n_envs)
            i_disp_begin, _ = func_cow_slice(fem_dyn.displacement, i_r, i_b, n_envs)
            i_has_begin, _ = func_cow_slice(fem_dyn.has_constraint, i_r, i_b, n_envs)
            i_soft_begin, _ = func_cow_slice(fem_dyn.is_soft_constraint, i_r, i_b, n_envs)
            i_stiff_begin, _ = func_cow_slice(fem_dyn.constraint_stiffness, i_r, i_b, n_envs)
            i_link_begin, _ = func_cow_slice(fem_dyn.link_idx, i_r, i_b, n_envs)
            i_local_begin, _ = func_cow_slice(fem_dyn.link_local_pos, i_r, i_b, n_envs)
            i_target_begin, _ = func_cow_slice(fem_dyn.target_pos, i_r, i_b, n_envs)
            i_kin_begin, _ = func_cow_slice(fem_dyn.is_kinematic, i_r, i_b, n_envs)
            i_fix_begin, _ = func_cow_slice(fem_dyn.is_fixed, i_r, i_b, n_envs)
            i_cmass_begin, _ = func_cow_slice(fem_dyn.constraint_mass, i_r, i_b, n_envs)
            i_mass_begin, _ = func_cow_slice(fem_dyn.node_mass, i_r, i_b, n_envs)

            pos = fem_dyn.pos.pool.data[i_pos_begin + i_v]
            vel = fem_dyn.vel.pool.data[i_vel_begin + i_v]
            fem_dyn.pos_tilde.pool.data[i_tilde_begin + i_v] = pos + dt * vel + dt * dt * self._gravity[i_b]

            is_kinematic = False
            is_fixed = False
            target_pos = pos
            constraint_mass = gs.qd_float(0.0)
            if fem_dyn.has_constraint.pool.data[i_has_begin + i_v]:
                i_l = fem_dyn.link_idx.pool.data[i_link_begin + i_v]
                if qd.static(has_links):
                    if i_l >= 0:
                        local_p = fem_dyn.link_local_pos.pool.data[i_local_begin + i_v]
                        target_pos = active_links.pos[i_l, i_b] + gu.qd_transform_by_quat(
                            local_p, active_links.quat[i_l, i_b]
                        )
                        fem_dyn.target_pos.pool.data[i_target_begin + i_v] = target_pos
                    else:
                        target_pos = fem_dyn.target_pos.pool.data[i_target_begin + i_v]
                else:
                    target_pos = fem_dyn.target_pos.pool.data[i_target_begin + i_v]

                if fem_dyn.is_soft_constraint.pool.data[i_soft_begin + i_v]:
                    constraint_mass = dt * dt * fem_dyn.constraint_stiffness.pool.data[i_stiff_begin + i_v]
                else:
                    is_kinematic = True
                    constraint_mass = (
                        self._info.constraint_strength_ratio[None] * fem_dyn.node_mass.pool.data[i_mass_begin + i_v]
                    )
                    pin_dist = self._info.constraint_pin_dist[None]
                    is_fixed = (pos - target_pos).norm_sqr() < pin_dist * pin_dist
            else:
                fem_dyn.target_pos.pool.data[i_target_begin + i_v] = target_pos

            fem_dyn.is_kinematic.pool.data[i_kin_begin + i_v] = is_kinematic
            fem_dyn.is_fixed.pool.data[i_fix_begin + i_v] = is_fixed
            fem_dyn.constraint_mass.pool.data[i_cmass_begin + i_v] = constraint_mass
            fem_dyn.pos_next.pool.data[i_pn_begin + i_v] = pos
            fem_dyn.displacement.pool.data[i_disp_begin + i_v] = qd.Vector.zero(gs.qd_float, 3)

    # ---------------------- Newton DOF protocol (@qd.func) ------------------------------

    @qd.func
    def func_count_rows(self, dynamic: qd.RuntimeTyped) -> int:
        """Return total FEM scalar DOFs in standalone mode, or 0 when sharing `FEMSystem`'s segment."""
        n_rows = gs.qd_int(0)
        if qd.static(self._owns_segment):
            if qd.static(self._is_combined_dynamic):
                n_rows = dynamic.fem.total_fem_dofs[()]
            else:
                n_rows = dynamic.total_fem_dofs[()]
        return n_rows

    @qd.func(requires_top_level=True)
    def func_init_solve(self, envs: NewtonEnvsState, dynamic: qd.RuntimeTyped):
        """No-op for core FEM; contact-surface bridges read `FEMCowDynamic` directly."""
        pass

    @qd.func(requires_top_level=True)
    def func_derive_solve_scope(self, newton_rows: NewtonRowsState, envs: NewtonEnvsState, dynamic: qd.RuntimeTyped):
        """Pin kinematic nodes within `constraint_pin_dist` and populate `dof_idx` and `dofs_env_idx`."""
        if qd.static(self._is_combined_dynamic):
            self._func_derive_solve_scope_impl(newton_rows, envs, dynamic.fem)
        else:
            self._func_derive_solve_scope_impl(newton_rows, envs, dynamic)

    @qd.func(requires_top_level=True)
    def _func_derive_solve_scope_impl(
        self, newton_rows: NewtonRowsState, envs: NewtonEnvsState, fem_dyn: qd.RuntimeTyped
    ):
        n_envs = fem_dyn.env_is_mutated.shape[0]
        n_nodes = fem_dyn.nodes_sched.total_items[()]
        for i_item in range(n_nodes):
            i_r, i_b, i_v = func_resolve_work_item(i_item, fem_dyn.nodes_sched)
            dof_start = newton_rows.segments_start[qd.static(self.segment_config.segment_idx)]
            pin_dist = self._info.constraint_pin_dist[None]
            i_kin_begin, _ = func_cow_slice(fem_dyn.is_kinematic, i_r, i_b, n_envs)
            i_fix_begin, _ = func_cow_slice(fem_dyn.is_fixed, i_r, i_b, n_envs)
            if fem_dyn.is_kinematic.pool.data[i_kin_begin + i_v] and not fem_dyn.is_fixed.pool.data[i_fix_begin + i_v]:
                i_pn_begin, _ = func_cow_slice(fem_dyn.pos_next, i_r, i_b, n_envs)
                i_target_begin, _ = func_cow_slice(fem_dyn.target_pos, i_r, i_b, n_envs)
                pos_error = (
                    fem_dyn.pos_next.pool.data[i_pn_begin + i_v] - fem_dyn.target_pos.pool.data[i_target_begin + i_v]
                )
                if pos_error.norm_sqr() < pin_dist * pin_dist:
                    fem_dyn.is_fixed.pool.data[i_fix_begin + i_v] = True
            i_dof = dof_start + fem_dyn.env_fem_dof_start[i_b] + 3 * (fem_dyn.region_vert_offsets[i_r, i_b] + i_v)
            i_dof_begin, _ = func_cow_slice(fem_dyn.dof_idx, i_r, i_b, n_envs)
            fem_dyn.dof_idx.pool.data[i_dof_begin + i_v] = i_dof
            for k in qd.static(range(3)):
                newton_rows.dofs_env_idx[i_dof + k] = i_b

    @qd.func(requires_top_level=True)
    def func_retrieve_solution(self, newton_rows: NewtonRowsState, envs: NewtonEnvsState, dynamic: qd.RuntimeTyped):
        """Record mutated node Newton directions from `newton_rows.solution` and update `max_displacement`."""
        if qd.static(self._is_combined_dynamic):
            self._func_retrieve_solution_impl(newton_rows, envs, dynamic.fem)
        else:
            self._func_retrieve_solution_impl(newton_rows, envs, dynamic)

    @qd.func(requires_top_level=True)
    def _func_retrieve_solution_impl(
        self, newton_rows: NewtonRowsState, envs: NewtonEnvsState, fem_dyn: qd.RuntimeTyped
    ):
        n_envs = fem_dyn.env_is_mutated.shape[0]
        n_nodes = fem_dyn.nodes_sched.total_items[()]
        for i_item in range(n_nodes):
            i_r, i_b, i_v = func_resolve_work_item(i_item, fem_dyn.nodes_sched)
            if envs.is_active[i_b]:
                dof_start = newton_rows.segments_start[qd.static(self.segment_config.segment_idx)]
                i_fix_begin, _ = func_cow_slice(fem_dyn.is_fixed, i_r, i_b, n_envs)
                i_pn_begin, _ = func_cow_slice(fem_dyn.pos_next, i_r, i_b, n_envs)
                i_ps_begin, _ = func_cow_slice(fem_dyn.pos_start, i_r, i_b, n_envs)
                i_disp_begin, _ = func_cow_slice(fem_dyn.displacement, i_r, i_b, n_envs)
                displacement = qd.Vector.zero(gs.qd_float, 3)
                if not fem_dyn.is_fixed.pool.data[i_fix_begin + i_v]:
                    i_dof = (
                        dof_start + fem_dyn.env_fem_dof_start[i_b] + 3 * (fem_dyn.region_vert_offsets[i_r, i_b] + i_v)
                    )
                    displacement = -func_read_vec3(newton_rows.solution, i_dof)
                fem_dyn.pos_start.pool.data[i_ps_begin + i_v] = fem_dyn.pos_next.pool.data[i_pn_begin + i_v]
                fem_dyn.displacement.pool.data[i_disp_begin + i_v] = displacement
                qd.atomic_max(envs.max_displacement[i_b], qd.max(qd.abs(displacement).max(), 0.0))

    @qd.func(requires_top_level=True)
    def func_scale_direction(self, envs_mask: qd.Tensor, scale: qd.Tensor, dynamic: qd.RuntimeTyped):
        """Scale mutated node Newton directions by per-env `scale`."""
        if qd.static(self._is_combined_dynamic):
            self._func_scale_direction_impl(envs_mask, scale, dynamic.fem)
        else:
            self._func_scale_direction_impl(envs_mask, scale, dynamic)

    @qd.func(requires_top_level=True)
    def _func_scale_direction_impl(self, envs_mask: qd.Tensor, scale: qd.Tensor, fem_dyn: qd.RuntimeTyped):
        n_envs = fem_dyn.env_is_mutated.shape[0]
        n_nodes = fem_dyn.nodes_sched.total_items[()]
        for i_item in range(n_nodes):
            i_r, i_b, i_v = func_resolve_work_item(i_item, fem_dyn.nodes_sched)
            if envs_mask[i_b]:
                i_disp_begin, _ = func_cow_slice(fem_dyn.displacement, i_r, i_b, n_envs)
                fem_dyn.displacement.pool.data[i_disp_begin + i_v] = (
                    scale[i_b] * fem_dyn.displacement.pool.data[i_disp_begin + i_v]
                )

    @qd.func(requires_top_level=True)
    def func_step_forward(self, envs_mask: qd.Tensor, alpha: qd.Tensor, errno: qd.Tensor, dynamic: qd.RuntimeTyped):
        """Advance mutated node trial positions by `alpha[i_b]` along the Newton direction."""
        if qd.static(self._is_combined_dynamic):
            self._func_step_forward_impl(envs_mask, alpha, errno, dynamic.fem)
        else:
            self._func_step_forward_impl(envs_mask, alpha, errno, dynamic)

    @qd.func(requires_top_level=True)
    def _func_step_forward_impl(
        self, envs_mask: qd.Tensor, alpha: qd.Tensor, errno: qd.Tensor, fem_dyn: qd.RuntimeTyped
    ):
        n_envs = fem_dyn.env_is_mutated.shape[0]
        n_nodes = fem_dyn.nodes_sched.total_items[()]
        for i_item in range(n_nodes):
            i_r, i_b, i_v = func_resolve_work_item(i_item, fem_dyn.nodes_sched)
            if envs_mask[i_b]:
                i_ps_begin, _ = func_cow_slice(fem_dyn.pos_start, i_r, i_b, n_envs)
                i_disp_begin, _ = func_cow_slice(fem_dyn.displacement, i_r, i_b, n_envs)
                i_pn_begin, _ = func_cow_slice(fem_dyn.pos_next, i_r, i_b, n_envs)
                fem_dyn.pos_next.pool.data[i_pn_begin + i_v] = (
                    fem_dyn.pos_start.pool.data[i_ps_begin + i_v]
                    + alpha[i_b] * fem_dyn.displacement.pool.data[i_disp_begin + i_v]
                )

    @qd.func(requires_top_level=True)
    def func_commit_solve(self, envs: NewtonEnvsState, errno: qd.Tensor, dynamic: qd.RuntimeTyped):
        """Commit end-of-solve positions and velocities to mutated CoW columns, flagging non-finite results."""
        if qd.static(self._is_combined_dynamic):
            self._func_commit_solve_impl(envs, errno, dynamic.fem)
        else:
            self._func_commit_solve_impl(envs, errno, dynamic)

    @qd.func(requires_top_level=True)
    def _func_commit_solve_impl(self, envs: NewtonEnvsState, errno: qd.Tensor, fem_dyn: qd.RuntimeTyped):
        n_envs = fem_dyn.env_is_mutated.shape[0]
        n_nodes = fem_dyn.nodes_sched.total_items[()]
        for i_item in range(n_nodes):
            i_r, i_b, i_v = func_resolve_work_item(i_item, fem_dyn.nodes_sched)
            dt = self._info.substep_dt[None]
            i_pos_begin, _ = func_cow_slice(fem_dyn.pos, i_r, i_b, n_envs)
            i_vel_begin, _ = func_cow_slice(fem_dyn.vel, i_r, i_b, n_envs)
            i_pn_begin, _ = func_cow_slice(fem_dyn.pos_next, i_r, i_b, n_envs)
            i_vn_begin, _ = func_cow_slice(fem_dyn.vel_next, i_r, i_b, n_envs)
            pos = fem_dyn.pos.pool.data[i_pos_begin + i_v]
            if errno[i_b] != 0:
                fem_dyn.pos_next.pool.data[i_pn_begin + i_v] = pos
                fem_dyn.vel_next.pool.data[i_vn_begin + i_v] = fem_dyn.vel.pool.data[i_vel_begin + i_v]
            else:
                pos_next = fem_dyn.pos_next.pool.data[i_pn_begin + i_v]
                if not qd_isfinite(pos_next):
                    qd.atomic_or(errno[i_b], int(NEWTON_ERROR_CODE.INVALID_SOLVE_NAN))
                    fem_dyn.pos_next.pool.data[i_pn_begin + i_v] = pos
                    fem_dyn.vel_next.pool.data[i_vn_begin + i_v] = fem_dyn.vel.pool.data[i_vel_begin + i_v]
                else:
                    vel_next = (pos_next - pos) / dt
                    fem_dyn.vel_next.pool.data[i_vn_begin + i_v] = vel_next
                    fem_dyn.pos.pool.data[i_pos_begin + i_v] = pos_next
                    fem_dyn.vel.pool.data[i_vel_begin + i_v] = vel_next


@qd.kernel(graph=True)
def kernel_fem_cow_predict(fem_dyn: qd.RuntimeTyped, cow_handlers: qd.template()):
    """Launch `FEMCowHandlers.func_predict` as a standalone graph kernel."""
    cow_handlers.func_predict(fem_dyn)


__all__ = [
    "FEM_COW_REGIONS",
    "CleanVertexConstraints",
    "FEMCowAssemble",
    "FEMCowDynamic",
    "FEMCowEnergy",
    "FEMCowHandlers",
    "FEMCowInfo",
    "FEMCowLayout",
    "FEMCowState",
    "kernel_fem_cow_predict",
    "read_fem_vertex_constraints",
]
