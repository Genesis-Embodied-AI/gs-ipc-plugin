"""Per-environment copy-on-write (CoW) FEM topology state and thin Newton stage dispatchers.

Clean environments execute static `FEMSystem` / `fem_terms`; mutated environments use CoW columns and
delegate all local constitutive math to the shared `@qd.func` helpers in `gs_ipc.coupler.fem_terms`.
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
from gs_ipc.numerics.bcoo import func_add_by_key, func_write_triplet
from gs_ipc.numerics.newton import FEM_DYNAMIC_MODE, NEWTON_ERROR_CODE, DofSegmentConfig, NewtonEnvsState, NewtonStages
from gs_ipc.numerics.newton_rows import NewtonRowsState, func_add_vec3, func_read_vec3
import gs_ipc.topo as topo
from gs_ipc.topo import CowColumn, CowColumnDynamic, RangeWorkSchedule, RangeWorkScheduleState, func_cow_slice
from gs_ipc.topo.transform import _device_key, _to_normal_tensor

from . import fem_terms as ft
from .fem_system import (
    VERTEX_CONSTRAINT_STRENGTH_RATIO,
    FEMShell,
    FEMSystem,
    func_predict_fem_vertex_constraint,
)

FEM_COW_REGIONS = Size("fem_cow_regions")
_INT_DTYPES = (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64)
_SCHED_FIELDS = ("nodes_sched", "tris_sched", "qhinges_sched", "dhinges_sched")
# Packed columns: aux_pos=[pos_tilde, pos_start], con_vec3=[target_pos, link_local_pos],
# con_scalars=[stiffness, constraint_mass], con_meta=[has_constraint, is_soft, is_kinematic, link_idx].
_NODE_GROUPS = (
    (float, (3,), ("pos", "vel", "pos_next", "displacement")),
    (float, (2, 3), ("aux_pos", "con_vec3")),
    (float, (2,), ("con_scalars",)),
    (int, (4,), ("con_meta",)),
    (bool, (), ("is_fixed",)),
    (int, (), ("dof_idx",)),
)
_GEOM_SPECS = (
    ("node_mass", float, ()),
    ("tri_verts_idx", int, (3,)),
    ("tri_rest_inv", float, (2, 2)),
    ("tri_params", float, (4,)),
    ("qhinge_verts_idx", int, (4,)),
    ("qhinge_form", float, (4, 4)),
    ("qhinge_k", float, ()),
    ("dhinge_verts_idx", int, (4,)),
    ("dhinge_params", float, (3,)),
)
_NODE_NAMES = tuple(n for _, _, ns in _NODE_GROUPS for n in ns)
_GEOM_NAMES = tuple(n for n, _, _ in _GEOM_SPECS)
_COUNT_KEYS = ("node_mass", "tri_verts_idx", "qhinge_verts_idx", "dhinge_verts_idx")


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


_LAYOUT_FIELDS = tuple(FEMCowLayout.__annotations__)


class CleanVertexConstraints(NamedTuple):
    """Per-vertex constraint snapshot of one environment on `gs.device`."""

    has_constraint: torch.Tensor
    is_soft_constraint: torch.Tensor
    constraint_stiffness: torch.Tensor
    target_pos: torch.Tensor
    link_idx: torch.Tensor
    link_local_pos: torch.Tensor


@dataclass(frozen=True)
class FEMCowDynamic:
    """Published CoW FEM layout, column buffers, and work schedules passed as a `qd.RuntimeTyped` argument."""

    env_is_mutated: qd.Tensor
    env_fem_dof_start: qd.Tensor
    env_fem_n_verts: qd.Tensor
    region_vert_offsets: qd.Tensor
    clean_envs_idx: qd.Tensor
    n_clean_envs: qd.Tensor
    total_fem_dofs: qd.Tensor
    pos: CowColumnDynamic
    vel: CowColumnDynamic
    pos_next: CowColumnDynamic
    displacement: CowColumnDynamic
    aux_pos: CowColumnDynamic
    con_vec3: CowColumnDynamic
    con_scalars: CowColumnDynamic
    con_meta: CowColumnDynamic
    is_fixed: CowColumnDynamic
    dof_idx: CowColumnDynamic
    node_mass: CowColumnDynamic
    tri_verts_idx: CowColumnDynamic
    tri_rest_inv: CowColumnDynamic
    tri_params: CowColumnDynamic
    qhinge_verts_idx: CowColumnDynamic
    qhinge_form: CowColumnDynamic
    qhinge_k: CowColumnDynamic
    dhinge_verts_idx: CowColumnDynamic
    dhinge_params: CowColumnDynamic
    nodes_sched: RangeWorkScheduleState
    tris_sched: RangeWorkScheduleState
    qhinges_sched: RangeWorkScheduleState
    dhinges_sched: RangeWorkScheduleState


def _require_dev(obj: object, name: str, kind: str) -> torch.Tensor:
    if not isinstance(obj, torch.Tensor) or _device_key(obj.device) != _device_key(gs.device):
        raise TypeError(f"{name} must be a torch.Tensor on {gs.device}.")
    dt = obj.dtype
    ok = dt in _INT_DTYPES if kind == "int" else obj.is_floating_point() if kind == "float" else dt == torch.bool
    if not ok:
        raise TypeError(f"{name} must have a {kind} dtype, got {dt}.")
    return obj


def _check_bounds_i64(t: torch.Tensor, name: str, lo: int, hi: int) -> torch.Tensor:
    # Widen narrow integer tensors to int64 BEFORE bounds checks to prevent scalar-bound wraparound
    t64 = _to_normal_tensor(t).to(dtype=torch.int64)
    if int(t64.numel()) > 0 and bool(((t64 < lo) | (t64 > hi)).any().item()):
        raise ValueError(f"{name} contains an out-of-range index (expected [{lo}, {hi}]).")
    return t64


def _bcast(val: object, n: int, tail: tuple[int, ...], kind: str, dtype: torch.dtype, name: str) -> torch.Tensor:
    if isinstance(val, torch.Tensor):
        t = _to_normal_tensor(_require_dev(val, name, kind)).to(dtype=dtype)
        if t.shape == tail:
            return t.unsqueeze(0).expand(n, *tail).contiguous()
        if t.shape == (n, *tail):
            return t.contiguous()
        raise ValueError(f"{name} must have shape {tail} or {(n, *tail)}, got {tuple(t.shape)}.")
    if (kind == "bool" and not isinstance(val, bool)) or (
        kind == "float" and (isinstance(val, bool) or not isinstance(val, (int, float)))
    ):
        _require_dev(val, name, kind)
    return torch.full((n, *tail), float(val) if kind == "float" else val, dtype=dtype, device=gs.device)


def _empty_constraints(n: int) -> CleanVertexConstraints:
    with torch.inference_mode(False), torch.no_grad():
        d = gs.device
        zb, zf = torch.zeros((n,), dtype=gs.tc_bool, device=d), torch.zeros((n,), dtype=gs.tc_float, device=d)
        z3, lnk = torch.zeros((n, 3), dtype=gs.tc_float, device=d), torch.full((n,), -1, dtype=gs.tc_int, device=d)
        return CleanVertexConstraints(zb, zb.clone(), zf, z3, lnk, z3.clone())


def read_fem_vertex_constraints(vc: FEMVertexConstraints, env: int) -> CleanVertexConstraints:
    """Snapshot the active vertex constraints of one clean environment from `FEMSolver.vertex_constraints`."""
    with torch.inference_mode(False), torch.no_grad():
        v_to_c = qd_to_torch(vc.vertices_constraint_idx, copy=False)[:, env]
        out, n_c = _empty_constraints(len(v_to_c)), int(qd_to_torch(vc.n_constraints, copy=False)[env].item())
        v = torch.nonzero(v_to_c >= 0, as_tuple=False).reshape(-1) if n_c > 0 else v_to_c[:0]
        if len(v) == 0:
            return out
        s, out.has_constraint[v] = v_to_c[v].to(torch.int64), True
        dsts = (out.is_soft_constraint, out.constraint_stiffness, out.target_pos, out.link_idx)
        for dst, src in zip(dsts, (vc.is_soft_constraint, vc.stiffness, vc.target_pos, vc.link_idx)):
            dst[v] = qd_to_torch(src, copy=False)[:n_c, env][s].to(dst.dtype)
        lnk = out.link_idx[v] >= 0
        if bool(lnk.any().item()):
            ls = s[lnk]
            off = qd_to_torch(vc.link_offset_pos, copy=False)[:n_c, env][ls].to(gs.tc_float)
            q0 = qd_to_torch(vc.link_quat0, copy=False)[:n_c, env][ls].to(gs.tc_float)
            out.link_local_pos[v[lnk]] = gu.transform_by_quat(off, gu.inv_quat(q0))
        return out


def _migrate_constraints(tr: topo.ValidatedTransform, old: CleanVertexConstraints) -> CleanVertexConstraints:
    """Migrate vertex constraints across COO vertex lineage `W_v` purely on `gs.device`."""
    with torch.inference_mode(False), torch.no_grad():
        n_new, dev, act = tr.n_new_verts, gs.device, tr.wv_val > 0.0
        if n_new == 0 or not bool(old.has_constraint.any().item()) or not bool(act.any().item()):
            return _empty_constraints(n_new)
        r, c = tr.wv_row[act].to(torch.int64), tr.wv_col[act].to(torch.int64)
        w, dom = tr.wv_val[act].to(gs.tc_float), tr.dominant_v_parent.to(torch.int64)
        rs, rl = old.is_soft_constraint[dom], old.link_idx[dom]
        bad = (~old.has_constraint[c]) | (old.is_soft_constraint[c] != rs[r]) | (old.link_idx[c] != rl[r])
        n_act = torch.zeros((n_new,), dtype=torch.int64, device=dev).index_add_(0, r, torch.ones_like(r))
        n_bad = torch.zeros((n_new,), dtype=torch.int64, device=dev).index_add_(0, r, bad.to(torch.int64))
        inh = (n_act > 0) & (n_bad == 0)
        if not bool(inh.any().item()):
            return _empty_constraints(n_new)
        w_sum = torch.zeros((n_new,), dtype=gs.tc_float, device=dev).index_add_(0, r, w)
        wn, sg = w / torch.clamp(w_sum[r], min=1e-30), n_act == 1
        vals = []
        for a in (old.constraint_stiffness, old.target_pos, old.link_local_pos):
            m, we, sm = (inh, wn, sg) if a.ndim == 1 else (inh[:, None], wn[:, None], sg[:, None])
            acc = torch.zeros((n_new, *a.shape[1:]), dtype=gs.tc_float, device=dev).index_add_(0, r, we * a[c])
            vals.append(torch.where(m, torch.where(sm, a[dom], acc), 0.0).to(gs.tc_float))
        soft_o, lnk_o = torch.where(inh, rs, False).to(gs.tc_bool), torch.where(inh, rl, -1).to(gs.tc_int)
        return CleanVertexConstraints(inh.to(gs.tc_bool), soft_o, vals[0], vals[1], lnk_o, vals[2])


def _pack_derived_geom(d: topo.DerivedShellRegion, s: FEMShell, v_off: int = 0) -> tuple[torch.Tensor, ...]:
    n_t, dev = len(d.triangles_verts_idx), gs.device
    mk = torch.tensor([s.E / 2.0, s.shear_modulus / 2.0, s.strain_limit_multiplier], dtype=gs.tc_float, device=dev)
    tp = torch.cat((d.triangles_volume[:, None], mk[None, :].expand(n_t, 3)), dim=-1).contiguous()
    dp = torch.stack((d.dihedral_hinges_rest_angle, d.dihedral_hinges_weight, d.dihedral_hinges_stiffness), -1)
    q = (d.quadratic_hinges_verts_idx + v_off, d.quadratic_hinges_bending_form, d.quadratic_hinges_stiffness)
    dh = (d.dihedral_hinges_verts_idx + v_off, dp.contiguous())
    return (d.vertices_mass, d.triangles_verts_idx + v_off, d.triangles_rest_inv, tp, *q, *dh)


def _derived_geom(pos: torch.Tensor, tris: torch.Tensor, s: FEMShell, v_off: int = 0) -> tuple[torch.Tensor, ...]:
    d = topo.derive_shell_region(pos, tris, thickness=s.thickness, rho=s.rho, bending=s.bending, bending_E=s.bending_E)
    return _pack_derived_geom(d, s, v_off=v_off)


def _build_region_templates(shells: Sequence[FEMShell]) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    tc_map, dev, v_off = {float: gs.tc_float, int: gs.tc_int, bool: gs.tc_bool}, gs.device, 0
    with torch.inference_mode(False), torch.no_grad():
        clean_v, parts = [], {n: [] for n in _GEOM_NAMES}
        for s in shells:
            p_t = torch.as_tensor(s.pos, dtype=gs.tc_float, device=dev)
            t_t = torch.as_tensor(s.tris, dtype=gs.tc_int, device=dev)
            clean_v.append(torch.arange(s.v_start, s.v_start + len(p_t), dtype=torch.int64, device=dev))
            for name, tensor in zip(_GEOM_NAMES, _derived_geom(p_t, t_t, s, v_off=v_off)):
                parts[name].append(tensor)
            v_off += len(p_t)
        v_idx = torch.cat(clean_v).contiguous() if clean_v else torch.zeros((0,), dtype=torch.int64, device=dev)
        tmpls = {}
        for n, dt, sh in _GEOM_SPECS:
            tc, p = tc_map[dt], parts[n]
            tmpls[n] = torch.cat(p).to(tc).contiguous() if p else torch.zeros((0, *sh), dtype=tc, device=dev)
        return v_idx, tmpls


@qd.func
def _cow(col: qd.RuntimeTyped, r: int, b: int, k: int, n_e: int):
    i0, _ = func_cow_slice(col, r, b, n_e)
    return col.pool.data[i0 + k]


@qd.func
def _cow_row(col: qd.RuntimeTyped, r: int, b: int, k: int, n_e: int, row: qd.template()):
    m = _cow(col, r, b, k, n_e)
    return m[row, :]


@qd.func
def _cow_set(col: qd.RuntimeTyped, r: int, b: int, k: int, n_e: int, val):
    i0, _ = func_cow_slice(col, r, b, n_e)
    col.pool.data[i0 + k] = val


@qd.kernel
def _kernel_write_cow_constraints(
    r: int, b: int, n_e: int, vi: qd.Tensor, meta: qd.Tensor, scal: qd.Tensor, vec3: qd.Tensor, fd: qd.RuntimeTyped
):
    for k in range(vi.shape[0]):
        iv = vi[k]
        _cow_set(fd.con_meta, r, b, iv, n_e, qd.Vector([meta[k, j] for j in qd.static(range(4))], dt=gs.qd_int))
        _cow_set(fd.con_scalars, r, b, iv, n_e, qd.Vector([scal[k, j] for j in qd.static(range(2))]))
        v23 = qd.Matrix.zero(gs.qd_float, 2, 3)
        for row, col in qd.static(qd.ndrange(2, 3)):
            v23[row, col] = vec3[k, row, col]
        _cow_set(fd.con_vec3, r, b, iv, n_e, v23)


class FEMTopoState:
    """Host controller owning all CoW FEM columns, work schedules, layout tables, and transactional updates."""

    def __init__(
        self,
        registry: topo.RegionRegistry,
        region_shells: Sequence[Sequence[FEMShell] | FEMShell | None],
        *,
        substep_dt: float,
        gravity: torch.Tensor | Sequence[float] | qd.Tensor,
        constraint_pin_dist: float,
        constraint_strength_ratio: float = VERTEX_CONSTRAINT_STRENGTH_RATIO,
        links_state: LinksState | None = None,
    ) -> None:
        assert len(region_shells) == registry.n_regions
        n_r, n_e, dev = registry.n_regions, registry.n_envs, gs.device
        self.registry, self.n_regions, self.n_envs, self._links_state = registry, n_r, n_e, links_state
        r0, self._region_shells = region_shells[0], (None, *region_shells[1:])
        assert all(isinstance(e, FEMShell) for e in self._region_shells[1:])
        r0_l = [] if r0 is None else [r0] if isinstance(r0, FEMShell) else list(r0)
        with torch.inference_mode(False), torch.no_grad():
            built = [_build_region_templates(sl) for sl in (r0_l, *([e] for e in self._region_shells[1:]))]
            self._region_clean_v_idx = tuple(v for v, _ in built)
            geom_tmpls = {n: [t[n] for _, t in built] for n in _GEOM_NAMES}
            self._tmpl_counts = tuple(
                torch.tensor([len(t) for t in geom_tmpls[k]], dtype=gs.tc_int, device=dev) for k in _COUNT_KEYS
            )
            assert bool(torch.equal(self._tmpl_counts[0], registry.template_verts))
            self._total_clean_verts = int(self._tmpl_counts[0].sum(dtype=torch.int64).item())
            iv = {"substep_dt": float(substep_dt), "constraint_pin_dist": float(constraint_pin_dist)}
            iv["constraint_strength_ratio"] = float(constraint_strength_ratio)
            self.info = FEMCowInfo(sizes={ENVS: n_e}, values=iv)
            self.gravity = gravity
            if not isinstance(gravity, (qd.Tensor, qd.Field, qd.Ndarray)):
                g = _to_normal_tensor(gravity).to(gs.tc_float) if isinstance(gravity, torch.Tensor) else gravity
                g = torch.as_tensor(g, dtype=gs.tc_float, device=dev)
                g = (g.unsqueeze(0).expand(n_e, 3) if g.ndim == 1 else g).contiguous()
                assert g.shape == (n_e, 3)
                qd_from_torch(self.info.gravity, g)
                self.gravity = self.info.gravity
            self.layout = FEMCowLayout(sizes={ENVS: n_e, FEM_COW_REGIONS: n_r})
            self._cols = {
                **{n: CowColumn(n_r, n_e, dt, sh) for dt, sh, ns in _NODE_GROUPS for n in ns},
                **{n: CowColumn(n_r, n_e, dt, sh, templates=geom_tmpls[n]) for n, dt, sh in _GEOM_SPECS},
            }
            self._schedules = tuple(RangeWorkSchedule(n_r, n_e) for _ in range(4))
            self.env_is_mutated = torch.zeros((n_e,), dtype=gs.tc_bool, device=dev)
            self._geom_is_shared = torch.ones((n_r, n_e), dtype=gs.tc_bool, device=dev)
            self._counts = tuple(tc[:, None].expand(n_r, n_e).clone() for tc in self._tmpl_counts)
            self._staged: tuple | None = None
            self._publish_layout(self._compute_layout(self.env_is_mutated, self._counts[0]))

    @classmethod
    def from_shells(
        cls, registry: topo.RegionRegistry, shells: Sequence[FEMShell], is_mutable: Sequence[bool], **kwargs
    ) -> "FEMTopoState":
        """Construct `FEMTopoState` by splitting a flat `FEMShell` list into region 0 (immutable) and `1..R`."""
        assert len(shells) == len(is_mutable)
        r_shells = [[s for s, m in zip(shells, is_mutable) if not m], *(s for s, m in zip(shells, is_mutable) if m)]
        return cls(registry, r_shells, **kwargs)

    def _compute_layout(self, env_mut: torch.Tensor, n_nodes: torch.Tensor) -> dict[str, torch.Tensor]:
        with torch.inference_mode(False), torch.no_grad():
            offsets, env_nv = torch.cumsum(n_nodes, 0, dtype=gs.tc_int) - n_nodes, n_nodes.sum(0, dtype=gs.tc_int)
            env_dof = (3 * (torch.cumsum(env_nv, 0, dtype=gs.tc_int) - env_nv)).to(gs.tc_int)
            clean = torch.nonzero(~env_mut, as_tuple=False).reshape(-1).to(gs.tc_int)
            clean_idx = torch.full((self.n_envs,), -1, dtype=gs.tc_int, device=gs.device)
            clean_idx[: len(clean)] = clean
            n_c = torch.tensor(len(clean), dtype=gs.tc_int, device=gs.device)
            tot_dof = (3 * env_nv.sum(dtype=torch.int64)).to(gs.tc_int)
            return dict(zip(_LAYOUT_FIELDS, (env_mut, env_dof, env_nv, offsets, clean_idx, n_c, tot_dof)))

    def _publish_layout(self, layout: dict[str, torch.Tensor]) -> None:
        self.env_fem_n_verts, self.env_fem_dof_start = layout["env_fem_n_verts"], layout["env_fem_dof_start"]
        self.region_vert_offsets = layout["region_vert_offsets"]
        with torch.inference_mode(False), torch.no_grad():
            for name, src in layout.items():
                qd_from_torch(getattr(self.layout, name), src)
        self.dynamic = FEMCowDynamic(
            **{f: getattr(self.layout, f) for f in _LAYOUT_FIELDS},
            **{f: s.state for f, s in zip(_SCHED_FIELDS, self._schedules)},
            **{n: c.dynamic for n, c in self._cols.items()},
        )

    @property
    def is_staged(self) -> bool:
        return self._staged is not None

    def column(self, name: str) -> CowColumn:
        return self._cols[name]

    def region_clean_vertex_indices(self, region: int) -> torch.Tensor:
        return self._region_clean_v_idx[region]

    def _check_slot(self, region: int, env: int, *, require_mutated: bool = True) -> None:
        if not (0 <= region < self.n_regions and 0 <= env < self.n_envs):
            raise ValueError(f"Slot (region {region}, env {env}) out of range.")
        if require_mutated and not bool(self.env_is_mutated[env].item()):
            raise ValueError(f"Environment {env} is clean; access its state through FEMSolver.")

    def region_geometry_is_shared(self, region: int, env: int) -> bool:
        self._check_slot(region, env, require_mutated=False)
        return bool(self._geom_is_shared[region, env].item())

    def get_region_positions(self, region: int, env: int) -> torch.Tensor:
        self._check_slot(region, env)
        return self._cols["pos"].read_slice_torch(region, env)

    def get_region_velocities(self, region: int, env: int) -> torch.Tensor:
        self._check_slot(region, env)
        return self._cols["vel"].read_slice_torch(region, env)

    def get_region_constraints(self, region: int, env: int) -> CleanVertexConstraints:
        """Return a copy of the live vertex constraints of mutated `(region, env)` on `gs.device`."""
        self._check_slot(region, env)
        with torch.inference_mode(False), torch.no_grad():
            m, s, v = (self._cols[k].read_slice_torch(region, env) for k in ("con_meta", "con_scalars", "con_vec3"))
            k_t, tgt, lnk, loc = s[:, 0].contiguous(), v[:, 0].contiguous(), m[:, 3].contiguous(), v[:, 1].contiguous()
            return CleanVertexConstraints(m[:, 0] != 0, m[:, 1] != 0, k_t, tgt, lnk, loc)

    def _stage_pairs(self, r: int, b: int, names: Sequence[str], tensors: Sequence[torch.Tensor]) -> None:
        for name, data in zip(names, tensors):
            col = self._cols[name]
            col.stage_next(r, b, int(data.shape[0]))
            col.write_staged(r, b, data)

    def _stage_node_slice(
        self, r: int, b: int, pos: torch.Tensor, vel: torch.Tensor, c: CleanVertexConstraints
    ) -> None:
        n_v, d = len(pos), gs.device
        z3, zb = torch.zeros((n_v, 3), dtype=gs.tc_float, device=d), torch.zeros((n_v,), dtype=gs.tc_bool, device=d)
        zi, zf = torch.zeros((n_v,), dtype=gs.tc_int, device=d), torch.zeros((n_v,), dtype=gs.tc_float, device=d)
        aux, cv3 = torch.stack((pos, pos), 1), torch.stack((c.target_pos, c.link_local_pos), 1)
        scal = torch.stack((c.constraint_stiffness, zf), -1)
        meta = torch.stack((c.has_constraint.to(gs.tc_int), c.is_soft_constraint.to(gs.tc_int), zi, c.link_idx), -1)
        self._stage_pairs(r, b, _NODE_NAMES, (pos, vel, pos, z3, aux, cv3, scal, meta, zb, zi))

    def _stage_schedules_and_prepare(self, mut: torch.Tensor, sh: torch.Tensor, cnts: tuple[torch.Tensor, ...]) -> None:
        for sched, cnt in zip(self._schedules, cnts):
            sched.stage(torch.where(mut[None, :], cnt, 0))
        for col in self._cols.values():
            col.prepare_commit()
        self._staged = (mut, sh, cnts, self._compute_layout(mut, cnts[0]))

    def stage_commit(
        self,
        transforms: Mapping[tuple[int, int], topo.ValidatedTransform],
        *,
        current_clean_pos: torch.Tensor | None = None,
        current_clean_vel: torch.Tensor | None = None,
        clean_constraints_reader: (FEMVertexConstraints | Callable[[int], CleanVertexConstraints] | None) = None,
        derived_shells: Mapping[tuple[int, int], topo.DerivedShellRegion] | None = None,
    ) -> None:
        """Stage a transactional topology commit across `(region, env)` transforms on `gs.device`."""
        assert self._staged is None
        for r, e in transforms:
            if not (1 <= r < self.n_regions and 0 <= e < self.n_envs):
                raise ValueError(f"Slot (region {r}, env {e}) is not a valid mutable region slot.")
        touched = sorted({e for _, e in transforms})
        needs_clean = any(not bool(self.env_is_mutated[e].item()) for e in touched)
        if needs_clean and (current_clean_pos is None or current_clean_vel is None):
            raise ValueError("Clean -> Mutated transition requires `current_clean_pos` and `current_clean_vel`.")
        exp = (self._total_clean_verts, self.n_envs, 3)
        for name, t in (("current_clean_pos", current_clean_pos), ("current_clean_vel", current_clean_vel)):
            if t is not None and _require_dev(t, name, "float").shape != exp:
                raise ValueError(f"{name} must have shape {exp}, got {tuple(t.shape)}.")
        staged_ok = False
        try:
            with torch.inference_mode(False), torch.no_grad():
                p_mut, p_sh = self.env_is_mutated.clone(), self._geom_is_shared.clone()
                p_cnt, rdr = tuple(c.clone() for c in self._counts), clean_constraints_reader
                c_pos = _to_normal_tensor(current_clean_pos).to(gs.tc_float) if needs_clean else None
                c_vel = _to_normal_tensor(current_clean_vel).to(gs.tc_float) if needs_clean else None
                for env in touched:
                    was_clean, p_mut[env] = not bool(self.env_is_mutated[env].item()), True
                    c_con = None
                    if was_clean:
                        if rdr is None:
                            c_con = _empty_constraints(self._total_clean_verts)
                        elif isinstance(rdr, FEMVertexConstraints):
                            c_con = read_fem_vertex_constraints(rdr, env)
                        else:
                            c_con = rdr(env)
                    for r in range(self.n_regions):
                        tr, vi = transforms.get((r, env)), self._region_clean_v_idx[r]
                        if tr is None and (not was_clean or len(vi) == 0):
                            continue
                        if was_clean:
                            op, ov, oc = c_pos[vi, env], c_vel[vi, env], CleanVertexConstraints(*(f[vi] for f in c_con))
                            if tr is None:
                                self._stage_node_slice(r, env, op, ov, oc)
                                continue
                        else:
                            op, ov = self._cols["pos"].read_slice(r, env), self._cols["vel"].read_slice(r, env)
                            oc = self.get_region_constraints(r, env)
                        sp = (tr.wv_row, tr.wv_col, tr.wv_val, tr.n_new_verts)
                        np_t = topo.apply_coo_spmv(*sp, op).to(gs.tc_float)
                        nv_t = topo.apply_coo_spmv(*sp, ov).to(gs.tc_float)
                        s = self._region_shells[r]
                        assert s is not None
                        d_shell = None if derived_shells is None else derived_shells.get((r, env))
                        if d_shell is not None:
                            if (
                                not isinstance(d_shell, topo.DerivedShellRegion)
                                or _device_key(d_shell.vertices_mass.device) != _device_key(gs.device)
                                or _device_key(d_shell.triangles_verts_idx.device) != _device_key(tr.new_tris.device)
                                or d_shell.vertices_mass.shape != (tr.n_new_verts,)
                                or d_shell.triangles_verts_idx.shape != tr.new_tris.shape
                                or not bool(torch.equal(d_shell.triangles_verts_idx, tr.new_tris))
                            ):
                                raise ValueError(
                                    f"derived_shells[{(r, env)}] does not match ValidatedTransform topology."
                                )
                            geom = _pack_derived_geom(d_shell, s)
                        else:
                            geom = _derived_geom(tr.new_rest_pos, tr.new_tris, s)
                        self._stage_node_slice(r, env, np_t, nv_t, _migrate_constraints(tr, oc))
                        self._stage_pairs(r, env, _GEOM_NAMES, geom)
                        p_sh[r, env] = False
                        for pc, idx in zip(p_cnt, (0, 1, 4, 7)):
                            pc[r, env] = len(geom[idx])
                self._stage_schedules_and_prepare(p_mut, p_sh, p_cnt)
                staged_ok = True
        finally:
            if not staged_ok:
                self.abort_staged()

    def commit_staged(self) -> None:
        """Atomically publish all staged CoW columns, work schedules, and DOF layout tables with zero allocations."""
        assert self._staged is not None
        p_mut, p_shared, p_cnt, layout = self._staged
        with torch.inference_mode(False), torch.no_grad():
            for col in self._cols.values():
                col.commit_staged()
            for sched in self._schedules:
                sched.commit()
            self.env_is_mutated, self._geom_is_shared, self._counts = p_mut, p_shared, p_cnt
            self._publish_layout(layout)
        self._staged = None

    def abort_staged(self) -> None:
        """Atomically discard all staged CoW slices and schedules, leaving live state untouched."""
        for col in self._cols.values():
            col.abort_staged()
        for sched in self._schedules:
            sched.abort()
        self._staged = None

    def reset_envs(self, envs_idx: torch.Tensor | Sequence[int] | None = None) -> None:
        """Revert all CoW columns of the selected environments to shared/empty in O(1) and rebuild schedules."""
        assert self._staged is None
        with torch.inference_mode(False), torch.no_grad():
            if envs_idx is None:
                et = torch.arange(self.n_envs, dtype=torch.int64, device=gs.device)
            elif isinstance(envs_idx, torch.Tensor):
                if envs_idx.dtype not in _INT_DTYPES:
                    raise TypeError(f"envs_idx must have an integer dtype, got {envs_idx.dtype}.")
                et = _to_normal_tensor(envs_idx).to(dtype=torch.int64, device=gs.device).reshape(-1)
            else:
                items = list(envs_idx)
                if any(isinstance(i, bool) or not isinstance(i, int) for i in items):
                    raise TypeError("envs_idx elements must be integers.")
                et = torch.tensor(items, dtype=torch.int64, device=gs.device).reshape(-1)
            eu = torch.unique(_check_bounds_i64(et, "envs_idx", 0, self.n_envs - 1))
            mut_envs = eu[self.env_is_mutated[eu]].tolist()
            if not mut_envs:
                return
            for i_b in mut_envs:
                for i_r in range(self.n_regions):
                    for col in self._cols.values():
                        col.stage_revert_to_shared(i_r, i_b)
            n_mut, n_sh = self.env_is_mutated.clone(), self._geom_is_shared.clone()
            n_cnt = tuple(c.clone() for c in self._counts)
            n_mut[eu], n_sh[:, eu] = False, True
            for nc, tc in zip(n_cnt, self._tmpl_counts):
                nc[:, eu] = tc[:, None]
            self._stage_schedules_and_prepare(n_mut, n_sh, n_cnt)
            self.commit_staged()

    def _validate_verts(self, r: int, b: int, verts_idx: torch.Tensor) -> torch.Tensor:
        hi = int(self._counts[0][r, b].item()) - 1
        return _check_bounds_i64(_require_dev(verts_idx, "verts_idx", "int").reshape(-1), "verts_idx", 0, hi)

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
        self._check_slot(region, env)
        with torch.inference_mode(False), torch.no_grad():
            v64 = self._validate_verts(region, env, verts_idx)
            n_sel, dev = len(v64), gs.device
            hi_l = 0x7FFFFFFF if self._links_state is None else min(0x7FFFFFFF, self._links_state.pos.shape[0] - 1)
            if isinstance(link_idx, int) and not isinstance(link_idx, bool):
                if not (-1 <= link_idx <= hi_l):
                    raise ValueError(f"link_idx {link_idx} is out of range.")
                l_src: int | torch.Tensor = link_idx
            else:
                lt = _require_dev(link_idx, "link_idx", "int")
                if lt.ndim != 0 and lt.shape != (n_sel,):
                    raise ValueError(f"link_idx must be scalar or have shape ({n_sel},), got {tuple(lt.shape)}.")
                l_src = _check_bounds_i64(lt, "link_idx", -1, hi_l)
            tgt_t = _bcast(target_pos, n_sel, (3,), "float", gs.tc_float, "target_pos")
            soft_t = _bcast(is_soft_constraint, n_sel, (), "bool", gs.tc_bool, "is_soft_constraint")
            stiff_t = _bcast(stiffness, n_sel, (), "float", gs.tc_float, "stiffness")
            link_t = _bcast(l_src, n_sel, (), "int", gs.tc_int, "link_idx")
            z3 = torch.zeros((n_sel, 3), dtype=gs.tc_float, device=dev)
            loc_t = _bcast(z3 if link_local_pos is None else link_local_pos, n_sel, (3,), "float", gs.tc_float, "loc")
            if n_sel == 0:
                return
            if n_sel > 1:
                uniq, inv = torch.unique(v64, return_inverse=True)
                if len(uniq) < n_sel:
                    order = torch.arange(n_sel, device=dev, dtype=torch.int64)
                    last_pos = torch.full((len(uniq),), -1, dtype=torch.int64, device=dev)
                    last_pos.scatter_reduce_(0, inv, order, reduce="amax", include_self=False)
                    v64 = v64[last_pos]
                    tgt_t, soft_t, stiff_t, link_t, loc_t = (
                        t[last_pos].contiguous() for t in (tgt_t, soft_t, stiff_t, link_t, loc_t)
                    )
            vt = v64.to(gs.tc_int).contiguous()
            zi = torch.zeros((len(vt),), dtype=gs.tc_int, device=dev)
            meta = torch.stack((torch.ones_like(zi), soft_t.to(gs.tc_int), zi, link_t), -1)
            scal, vec3 = torch.stack((stiff_t, torch.zeros_like(stiff_t)), -1), torch.stack((tgt_t, loc_t), 1)
            _kernel_write_cow_constraints(region, env, self.n_envs, vt, meta, scal, vec3, self.dynamic)

    def remove_vertex_constraints(self, region: int, env: int, verts_idx: torch.Tensor | None = None) -> None:
        """Remove vertex constraints from `verts_idx` (or all vertices if None) of a mutated region on `gs.device`."""
        self._check_slot(region, env)
        with torch.inference_mode(False), torch.no_grad():
            n_rv, dev = int(self._counts[0][region, env].item()), gs.device
            vt = torch.arange(n_rv, dtype=gs.tc_int, device=dev)
            if verts_idx is not None:
                v64 = self._validate_verts(region, env, verts_idx)
                vt = (torch.unique(v64) if len(v64) > 1 else v64).to(gs.tc_int).contiguous()
            if len(vt) == 0:
                return
            meta = torch.tensor([[0, 0, 0, -1]], dtype=gs.tc_int, device=dev).expand(len(vt), 4).contiguous()
            z2, z23 = (
                torch.zeros((len(vt), 2), dtype=gs.tc_float, device=dev),
                torch.zeros((len(vt), 2, 3), dtype=gs.tc_float, device=dev),
            )
            _kernel_write_cow_constraints(region, env, self.n_envs, vt, meta, z2, z23, self.dynamic)

    def destroy(self) -> None:
        """Free all CoW columns, work schedules, and fixed-size layout/info buffers."""
        for col in self._cols.values():
            col.destroy()
        for struct in (self.info, self.layout, *(s.state for s in self._schedules)):
            for _, array in iter_state_arrays(struct):
                qd_destroy_data(array)


@qd.func
def _gather_pos(pos_col: qd.RuntimeTyped, r: int, b: int, v_idx, n_e: int):
    n = qd.static(v_idx.n)
    i0, _ = func_cow_slice(pos_col, r, b, n_e)
    pos = qd.Matrix.zero(gs.qd_float, n, 3)
    for j in qd.static(range(n)):
        pos[j, :] = pos_col.pool.data[i0 + v_idx[j]]
    return pos


@qd.func
def _cow_scatter(r: int, b: int, t0: int, dof0: int, v_idx, grad, hess, nrows: NewtonRowsState, fd: qd.RuntimeTyped):
    n_s = qd.static(v_idx.n)
    n_e = fd.env_is_mutated.shape[0]
    i_fix, _ = func_cow_slice(fd.is_fixed, r, b, n_e)
    base = dof0 + fd.env_fem_dof_start[b] + 3 * fd.region_vert_offsets[r, b]
    is_fix, rows = qd.Vector.zero(gs.qd_int, n_s), qd.Vector.zero(gs.qd_int, n_s)
    for j in qd.static(range(n_s)):
        iv = v_idx[j]
        is_fix[j], rows[j] = gs.qd_int(fd.is_fixed.pool.data[i_fix + iv]), base + 3 * iv
    ft.func_scatter_stencil_triplets(t0, rows, is_fix, grad, hess, nrows)


@qd.func(requires_top_level=True)
def _cow_energy_pass(
    fd: qd.RuntimeTyped, sc: RangeWorkScheduleState, dt: float, en: qd.Tensor, m: qd.Tensor, kind: qd.template()
):
    BLOCK_DIM = qd.static(256)
    n_e, n_items = fd.env_is_mutated.shape[0], sc.total_items[()]
    qd.loop_config(block_dim=BLOCK_DIM)
    for i_blk, tid in qd.ndrange((n_items + BLOCK_DIM - 1) // BLOCK_DIM, BLOCK_DIM):
        i_item, i_b_key, e = i_blk * BLOCK_DIM + tid, gs.qd_int(-1), gs.qd_float(0.0)
        if i_item < n_items:
            r, b, k = topo.func_resolve_work_item(i_item, sc)
            if m[b]:
                if qd.static(kind == 0):
                    if not _cow(fd.is_fixed, r, b, k, n_e):
                        i_b_key, mass = b, _cow(fd.node_mass, r, b, k, n_e)
                        cm, cs = _cow(fd.con_meta, r, b, k, n_e), _cow(fd.con_scalars, r, b, k, n_e)
                        xt, tg = _cow_row(fd.aux_pos, r, b, k, n_e, 0), _cow_row(fd.con_vec3, r, b, k, n_e, 0)
                        e = ft.func_fem_inertia_energy(mass, cm[2] != 0, cs[1], _cow(fd.pos_next, r, b, k, n_e), xt, tg)
                elif qd.static(kind == 1):
                    i_b_key, v, tp = b, _cow(fd.tri_verts_idx, r, b, k, n_e), _cow(fd.tri_params, r, b, k, n_e)
                    p3, ri = _gather_pos(fd.pos_next, r, b, v, n_e), _cow(fd.tri_rest_inv, r, b, k, n_e)
                    e = ft.func_fem_membrane_energy(p3[0, :], p3[1, :], p3[2, :], ri, tp[0], tp[1], tp[2], tp[3], dt)
                elif qd.static(kind == 2):
                    i_b_key, v = b, _cow(fd.qhinge_verts_idx, r, b, k, n_e)
                    p4, qf = _gather_pos(fd.pos_next, r, b, v, n_e), _cow(fd.qhinge_form, r, b, k, n_e)
                    e = ft.func_fem_quadratic_energy(p4, qf, _cow(fd.qhinge_k, r, b, k, n_e), dt)
                else:
                    i_b_key, v, dp = b, _cow(fd.dhinge_verts_idx, r, b, k, n_e), _cow(fd.dhinge_params, r, b, k, n_e)
                    e = ft.func_fem_dihedral_energy(_gather_pos(fd.pos_next, r, b, v, n_e), dp[0], dp[1], dp[2], dt)
        func_add_by_key(i_b_key, e, en)


@qd.data_oriented
class FEMCowAssemble:
    """Sorted-bin assembly handler delegating local shell math to `fem_terms`."""

    def __init__(self, seg_cfg: DofSegmentConfig, cow_info: FEMCowInfo, *, is_combined_dynamic: bool = False) -> None:
        self._segment_config, self._info, self._is_combined_dynamic = seg_cfg, cow_info, is_combined_dynamic

    @qd.func
    def func_is_staging_short(self, dynamic: qd.RuntimeTyped) -> bool:
        return False

    @qd.func
    def func_count_blocks(self, dynamic: qd.RuntimeTyped, is_bound: qd.template()) -> int:
        res = gs.qd_int(0)
        if qd.static(self._is_combined_dynamic):
            n_h = dynamic.fem.qhinges_sched.total_items[()] + dynamic.fem.dhinges_sched.total_items[()]
            res = dynamic.fem.nodes_sched.total_items[()] + 6 * dynamic.fem.tris_sched.total_items[()] + 10 * n_h
        else:
            n_h = dynamic.qhinges_sched.total_items[()] + dynamic.dhinges_sched.total_items[()]
            res = dynamic.nodes_sched.total_items[()] + 6 * dynamic.tris_sched.total_items[()] + 10 * n_h
        return res

    @qd.func(requires_top_level=True)
    def func_assemble(self, newton_rows: NewtonRowsState, envs: NewtonEnvsState, dynamic: qd.RuntimeTyped):
        pass

    @qd.func(requires_top_level=True)
    def func_write_blocks(self, t0: int, nrows: NewtonRowsState, envs: NewtonEnvsState, dynamic: qd.RuntimeTyped):
        if qd.static(self._is_combined_dynamic):
            self._write_blocks_impl(t0, nrows, dynamic.fem)
        else:
            self._write_blocks_impl(t0, nrows, dynamic)

    @qd.func(requires_top_level=True)
    def _write_blocks_impl(self, t0: int, nrows: NewtonRowsState, fd: qd.RuntimeTyped):
        n_e, dt = fd.env_is_mutated.shape[0], self._info.substep_dt[None]
        n_v, n_t = fd.nodes_sched.total_items[()], fd.tris_sched.total_items[()]
        n_qh, n_dh = fd.qhinges_sched.total_items[()], fd.dhinges_sched.total_items[()]
        t_tri, t_qh, t_dh = t0 + n_v, t0 + n_v + 6 * n_t, t0 + n_v + 6 * n_t + 10 * n_qh
        for i in range(n_v):
            r, b, k = topo.func_resolve_work_item(i, fd.nodes_sched)
            dof0 = nrows.segments_start[qd.static(self._segment_config.segment_idx)]
            i_dof = dof0 + fd.env_fem_dof_start[b] + 3 * (fd.region_vert_offsets[r, b] + k)
            hess = qd.Matrix.identity(gs.qd_float, 3)
            if not _cow(fd.is_fixed, r, b, k, n_e):
                m, cm = _cow(fd.node_mass, r, b, k, n_e), _cow(fd.con_meta, r, b, k, n_e)
                cs, x = _cow(fd.con_scalars, r, b, k, n_e), _cow(fd.pos_next, r, b, k, n_e)
                xt, tg = _cow_row(fd.aux_pos, r, b, k, n_e, 0), _cow_row(fd.con_vec3, r, b, k, n_e, 0)
                grad, hess = ft.func_fem_inertia_grad_hess(m, cm[2] != 0, cs[1], x, xt, tg)
                func_add_vec3(nrows.gradient, i_dof, grad)
            func_write_triplet(t0 + i, i_dof, i_dof, hess, nrows.matrix, is_symmetric=True)
        for i in range(n_t):
            r, b, k = topo.func_resolve_work_item(i, fd.tris_sched)
            dof0 = nrows.segments_start[qd.static(self._segment_config.segment_idx)]
            v, tp = _cow(fd.tri_verts_idx, r, b, k, n_e), _cow(fd.tri_params, r, b, k, n_e)
            p3, ri = _gather_pos(fd.pos_next, r, b, v, n_e), _cow(fd.tri_rest_inv, r, b, k, n_e)
            g, h = ft.func_fem_membrane_grad_hess(p3[0, :], p3[1, :], p3[2, :], ri, tp[0], tp[1], tp[2], tp[3], dt)
            _cow_scatter(r, b, t_tri + 6 * i, dof0, v, g, h, nrows, fd)
        for i in range(n_qh):
            r, b, k = topo.func_resolve_work_item(i, fd.qhinges_sched)
            dof0 = nrows.segments_start[qd.static(self._segment_config.segment_idx)]
            v = _cow(fd.qhinge_verts_idx, r, b, k, n_e)
            p4, qf = _gather_pos(fd.pos_next, r, b, v, n_e), _cow(fd.qhinge_form, r, b, k, n_e)
            g, h = ft.func_fem_quadratic_grad_hess(p4, qf, _cow(fd.qhinge_k, r, b, k, n_e), dt)
            _cow_scatter(r, b, t_qh + 10 * i, dof0, v, g, h, nrows, fd)
        for i in range(n_dh):
            r, b, k = topo.func_resolve_work_item(i, fd.dhinges_sched)
            dof0 = nrows.segments_start[qd.static(self._segment_config.segment_idx)]
            v, dp = _cow(fd.dhinge_verts_idx, r, b, k, n_e), _cow(fd.dhinge_params, r, b, k, n_e)
            g, h = ft.func_fem_dihedral_grad_hess(_gather_pos(fd.pos_next, r, b, v, n_e), dp[0], dp[1], dp[2], dt)
            _cow_scatter(r, b, t_dh + 10 * i, dof0, v, g, h, nrows, fd)


@qd.func(requires_top_level=True)
def _cow_eval_energy(fd: qd.RuntimeTyped, dt: float, energies: qd.Tensor, envs_mask: qd.Tensor):
    _cow_energy_pass(fd, fd.nodes_sched, dt, energies, envs_mask, 0)
    _cow_energy_pass(fd, fd.tris_sched, dt, energies, envs_mask, 1)
    _cow_energy_pass(fd, fd.qhinges_sched, dt, energies, envs_mask, 2)
    _cow_energy_pass(fd, fd.dhinges_sched, dt, energies, envs_mask, 3)


@qd.data_oriented
class FEMCowEnergy:
    """Energy handler delegating local shell energy math to `fem_terms`."""

    def __init__(self, cow_info: FEMCowInfo, *, is_combined_dynamic: bool = False) -> None:
        self._info, self._is_combined_dynamic = cow_info, is_combined_dynamic

    @qd.func(requires_top_level=True)
    def func_eval_energy(self, energies: qd.Tensor, envs_mask: qd.Tensor, dynamic: qd.RuntimeTyped):
        dt = self._info.substep_dt[None]
        if qd.static(self._is_combined_dynamic):
            _cow_eval_energy(dynamic.fem, dt, energies, envs_mask)
        else:
            _cow_eval_energy(dynamic, dt, energies, envs_mask)


@qd.func(requires_top_level=True)
def _cow_dof_op(
    fd: qd.RuntimeTyped, nr: NewtonRowsState, envs: NewtonEnvsState, pin_d: float, seg: qd.template(), op: qd.template()
):
    n_e = fd.env_is_mutated.shape[0]
    for i in range(fd.nodes_sched.total_items[()]):
        r, b, k = topo.func_resolve_work_item(i, fd.nodes_sched)
        i_dof = nr.segments_start[seg] + fd.env_fem_dof_start[b] + 3 * (fd.region_vert_offsets[r, b] + k)
        if qd.static(op == 0):
            cm = _cow(fd.con_meta, r, b, k, n_e)
            if cm[2] != 0 and not _cow(fd.is_fixed, r, b, k, n_e):
                pn, tg = _cow(fd.pos_next, r, b, k, n_e), _cow_row(fd.con_vec3, r, b, k, n_e, 0)
                if (pn - tg).norm_sqr() < pin_d * pin_d:
                    _cow_set(fd.is_fixed, r, b, k, n_e, True)
            _cow_set(fd.dof_idx, r, b, k, n_e, i_dof)
            for c in qd.static(range(3)):
                nr.dofs_env_idx[i_dof + c] = b
        elif envs.is_active[b]:
            disp = qd.Vector.zero(gs.qd_float, 3)
            if not _cow(fd.is_fixed, r, b, k, n_e):
                disp = -func_read_vec3(nr.solution, i_dof)
            aux = _cow(fd.aux_pos, r, b, k, n_e)
            aux[1, :] = _cow(fd.pos_next, r, b, k, n_e)
            _cow_set(fd.aux_pos, r, b, k, n_e, aux)
            _cow_set(fd.displacement, r, b, k, n_e, disp)
            qd.atomic_max(envs.max_displacement[b], qd.max(qd.abs(disp).max(), 0.0))


@qd.func(requires_top_level=True)
def _cow_node_op(fd: qd.RuntimeTyped, mask: qd.Tensor, arr: qd.Tensor, dt: float, op: qd.template()):
    n_e = fd.env_is_mutated.shape[0]
    for i in range(fd.nodes_sched.total_items[()]):
        r, b, k = topo.func_resolve_work_item(i, fd.nodes_sched)
        if qd.static(op == 0):
            if mask[b]:
                _cow_set(fd.displacement, r, b, k, n_e, arr[b] * _cow(fd.displacement, r, b, k, n_e))
        elif qd.static(op == 1):
            if mask[b]:
                p = _cow_row(fd.aux_pos, r, b, k, n_e, 1) + arr[b] * _cow(fd.displacement, r, b, k, n_e)
                _cow_set(fd.pos_next, r, b, k, n_e, p)
        else:
            pos, pn = _cow(fd.pos, r, b, k, n_e), _cow(fd.pos_next, r, b, k, n_e)
            if arr[b] != 0 or not qd_isfinite(pn):
                if arr[b] == 0:
                    qd.atomic_or(arr[b], int(NEWTON_ERROR_CODE.INVALID_SOLVE_NAN))
                _cow_set(fd.pos_next, r, b, k, n_e, pos)
            else:
                _cow_set(fd.pos, r, b, k, n_e, pn)
                _cow_set(fd.vel, r, b, k, n_e, (pn - pos) / dt)


@qd.data_oriented
class FEMCowHandlers:
    """Quadrants Newton stage handlers for mutated-environment CoW FEM nodes, assembly, and energies."""

    def __init__(
        self,
        cow_state: FEMTopoState,
        *,
        fem_segment_config: DofSegmentConfig | None = None,
        links_state: LinksState | None = None,
        is_combined_dynamic: bool = False,
    ) -> None:
        self._info, self._gravity, self._links_state = cow_state.info, cow_state.gravity, links_state
        if links_state is not None and cow_state._links_state is None:
            cow_state._links_state = links_state
        self._has_links_state, self._is_combined_dynamic = links_state is not None, is_combined_dynamic
        self._owns_segment, self.segment_config = fem_segment_config is None, fem_segment_config
        self.assemble, self.energy = None, None

    def build(self, stages: NewtonStages) -> None:
        """Register CoW DOF, sorted assembly, and energy handlers into the Newton stages."""
        own_seg = stages.dofs.add(self)
        self.segment_config = DofSegmentConfig(segment_idx=own_seg) if self._owns_segment else self.segment_config
        assert self.segment_config is not None
        mode = FEM_DYNAMIC_MODE.COMBINED_COW if self._is_combined_dynamic else FEM_DYNAMIC_MODE.STANDALONE_COW
        stages.dofs.fem_dynamic_mode = mode
        clean_t = (FEMSystem, ft.FEMInertia, ft.BaraffWitkinMembrane, ft.QuadraticBending) + (
            ft.DihedralBending,
            ft.StableNeoHookean3D,
        )
        for h in (*stages.dofs.items, *stages.assembles.items, *stages.energies.items):
            if isinstance(h, clean_t):
                h.fem_dynamic_mode = mode
        self.assemble = FEMCowAssemble(self.segment_config, self._info, is_combined_dynamic=self._is_combined_dynamic)
        self.energy = FEMCowEnergy(self._info, is_combined_dynamic=self._is_combined_dynamic)
        stages.sorted_assembles.add(self.assemble)
        stages.energies.add(self.energy)

    @qd.func(requires_top_level=True)
    def func_predict(self, dynamic: qd.RuntimeTyped):
        if qd.static(self._is_combined_dynamic):
            self._predict_impl(dynamic.fem)
        else:
            self._predict_impl(dynamic)

    @qd.func(requires_top_level=True)
    def _predict_impl(self, fd: qd.RuntimeTyped):
        n_e = fd.env_is_mutated.shape[0]
        for i in range(fd.nodes_sched.total_items[()]):
            r, b, k = topo.func_resolve_work_item(i, fd.nodes_sched)
            dt = self._info.substep_dt[None]
            pos, vel, aux = _cow(fd.pos, r, b, k, n_e), _cow(fd.vel, r, b, k, n_e), _cow(fd.aux_pos, r, b, k, n_e)
            aux[0, :] = pos + dt * vel + dt * dt * self._gravity[b]
            _cow_set(fd.aux_pos, r, b, k, n_e, aux)
            meta, scal = _cow(fd.con_meta, r, b, k, n_e), _cow(fd.con_scalars, r, b, k, n_e)
            cv3 = _cow(fd.con_vec3, r, b, k, n_e)
            tgt, is_fix, is_kin, cmass, pos_next = func_predict_fem_vertex_constraint(
                dt,
                _cow(fd.node_mass, r, b, k, n_e),
                pos,
                meta[0] != 0,
                meta[1] != 0,
                scal[0],
                cv3[0, :],
                meta[3],
                cv3[1, :],
                b,
                self._links_state,
                self._has_links_state,
                self._info.constraint_strength_ratio[None],
                self._info.constraint_pin_dist[None],
            )
            cv3[0, :], meta[2], scal[1] = tgt, gs.qd_int(is_kin), cmass
            _cow_set(fd.con_vec3, r, b, k, n_e, cv3)
            _cow_set(fd.con_meta, r, b, k, n_e, meta)
            _cow_set(fd.con_scalars, r, b, k, n_e, scal)
            _cow_set(fd.is_fixed, r, b, k, n_e, is_fix)
            _cow_set(fd.pos_next, r, b, k, n_e, pos_next)
            _cow_set(fd.displacement, r, b, k, n_e, qd.Vector.zero(gs.qd_float, 3))

    @qd.func
    def func_count_rows(self, dynamic: qd.RuntimeTyped) -> int:
        res = gs.qd_int(0)
        if qd.static(self._owns_segment):
            if qd.static(self._is_combined_dynamic):
                res = dynamic.fem.total_fem_dofs[()]
            else:
                res = dynamic.total_fem_dofs[()]
        return res

    @qd.func(requires_top_level=True)
    def func_init_solve(self, envs: NewtonEnvsState, dynamic: qd.RuntimeTyped):
        pass

    @qd.func(requires_top_level=True)
    def func_derive_solve_scope(self, nrows: NewtonRowsState, envs: NewtonEnvsState, dynamic: qd.RuntimeTyped):
        pin_d = self._info.constraint_pin_dist[None]
        if qd.static(self._is_combined_dynamic):
            _cow_dof_op(dynamic.fem, nrows, envs, pin_d, self.segment_config.segment_idx, 0)
        else:
            _cow_dof_op(dynamic, nrows, envs, pin_d, self.segment_config.segment_idx, 0)

    @qd.func(requires_top_level=True)
    def func_retrieve_solution(self, nrows: NewtonRowsState, envs: NewtonEnvsState, dynamic: qd.RuntimeTyped):
        if qd.static(self._is_combined_dynamic):
            _cow_dof_op(dynamic.fem, nrows, envs, 0.0, self.segment_config.segment_idx, 1)
        else:
            _cow_dof_op(dynamic, nrows, envs, 0.0, self.segment_config.segment_idx, 1)

    @qd.func(requires_top_level=True)
    def func_scale_direction(self, envs_mask: qd.Tensor, scale: qd.Tensor, dynamic: qd.RuntimeTyped):
        if qd.static(self._is_combined_dynamic):
            _cow_node_op(dynamic.fem, envs_mask, scale, 0.0, 0)
        else:
            _cow_node_op(dynamic, envs_mask, scale, 0.0, 0)

    @qd.func(requires_top_level=True)
    def func_step_forward(self, envs_mask: qd.Tensor, alpha: qd.Tensor, errno: qd.Tensor, dynamic: qd.RuntimeTyped):
        if qd.static(self._is_combined_dynamic):
            _cow_node_op(dynamic.fem, envs_mask, alpha, 0.0, 1)
        else:
            _cow_node_op(dynamic, envs_mask, alpha, 0.0, 1)

    @qd.func(requires_top_level=True)
    def func_commit_solve(self, envs: NewtonEnvsState, errno: qd.Tensor, dynamic: qd.RuntimeTyped):
        if qd.static(self._is_combined_dynamic):
            _cow_node_op(dynamic.fem, envs.is_active, errno, self._info.substep_dt[None], 2)
        else:
            _cow_node_op(dynamic, envs.is_active, errno, self._info.substep_dt[None], 2)


@qd.kernel(graph=True)
def kernel_fem_cow_predict(fem_dyn: qd.RuntimeTyped, cow_handlers: qd.template()):
    """Launch `FEMCowHandlers.func_predict` as a standalone graph kernel."""
    cow_handlers.func_predict(fem_dyn)
