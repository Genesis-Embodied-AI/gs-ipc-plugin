"""Lean CoW contact & adhesion state delegating 100% of physics to `contact_model` / `contact_system`. Zero NumPy."""

import functools
import math
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass

import torch

import quadrants as qd

import genesis as gs
from genesis.utils.data import ConfigItem, Data, DataItem, DataKind, Size, field, iter_data, iter_state_arrays
from genesis.utils.misc import qd_destroy_data, qd_from_torch, qd_isfinite, qd_to_torch
from gs_ipc.ipc import dop_bvh as dbvh
from gs_ipc.ipc.adhesion import func_vertex_normal
from gs_ipc.ipc.barrier import func_barrier_normal_force
from gs_ipc.ipc.broad_phase import compute_ef_ownership, func_screw_bulge
from gs_ipc.ipc.ccd import func_candidate_reach, func_is_point_halfplane_in_reach, func_point_halfplane_ccd
from gs_ipc.ipc.intersection import func_is_edge_triangle_intersecting
from gs_ipc.numerics.bcoo import func_add_by_key, func_write_triplet
from gs_ipc.numerics.newton import NEWTON_ERROR_CODE, NEWTON_STATUS, NewtonEnvsState
from gs_ipc.numerics.newton_rows import NewtonRowsState, func_add_vec3
from gs_ipc.topo import storage as cow_s, transform as cow_t

from . import contact_model as cm, contact_system as cs

COW_PT_PAIRS, COW_EE_PAIRS, COW_PROXY_BLOCKS = Size("cow_pt_pairs"), Size("cow_ee_pairs"), Size("cow_proxy_blocks")
FEM_PARTITION_IDX, PROXY_PARTITION_IDX = 0, 1
# 63-bit int64 key: (env << 49) | (r_p << 43) | (local_v << 25) | (r_t << 19) | local_t (stride=1<<49)
KEY_ENV_SHIFT, KEY_RP_SHIFT, KEY_VP_SHIFT, KEY_RT_SHIFT = 49, 43, 25, 19
KEY_REGION_MASK, KEY_VERT_MASK, KEY_TRI_MASK = (1 << 6) - 1, (1 << 18) - 1, (1 << 19) - 1
MAX_ADHESION_ENVS, MAX_ADHESION_REGIONS, _ADH_NV, _ADH_NT = 1 << 14, 1 << 6, 1 << 24, 1 << 25
MAX_ADHESION_LOCAL_VERTS, MAX_ADHESION_LOCAL_TRIS = 1 << 18, 1 << 19
_INT_DTYPES = (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64)
_ADH_NAMES = ("c_n", "c_t", "retention", "relaxation", "growth", "compression_saturation", "beta0", "rest_gap_ratio")
_ADH_ATTRS = ("Cn", "Ct", "W", "eta", "bonding_rate", "p0", "beta0", "rest_gap_ratio")
_COL_DEFS = (
    "vert_geom:f3 vert_meta:i4 edge_idx:i4 edge_geom:f2 tri_idx:i6 tri_geom:f2 pos:f3 pos_lagged:f3 "
    "displacement:f3 is_fixed:b dof_idx:i gradient:f3 kappa:f4 normal:f4 screw_paths:f3x3 halfplane_friction_force:f"
)
_DT_MAP = {"f": float, "i": int, "b": bool}
_COL_SPECS = tuple(
    (k, _DT_MAP[t[0]], tuple(int(d) for d in t[1:].split("x") if d))
    for k, t in (s.split(":") for s in _COL_DEFS.split())
)


def _no_inf(fn):
    @functools.wraps(fn)
    def wrap(*a, **kw):
        with torch.inference_mode(False), torch.no_grad():
            return fn(*a, **kw)

    return wrap


def _z(shape, dt=None) -> torch.Tensor:
    return torch.zeros(shape, dtype=gs.tc_float if dt is None else dt, device=gs.device)


def _f(shape, val, dt=None) -> torch.Tensor:
    return torch.full(shape, val, dtype=gs.tc_float if dt is None else dt, device=gs.device)


def _ar(n: int, start: int = 0) -> torch.Tensor:
    return torch.arange(start, n, dtype=torch.int64, device=gs.device)


def _st(xs, dt: torch.dtype) -> torch.Tensor:
    return torch.stack([_dev(a, dt) for a in xs], 1)


def _dev(data, dtype: torch.dtype, *, clone: bool = False) -> torch.Tensor:
    src = cow_t._to_normal_tensor(data) if isinstance(data, torch.Tensor) else data
    out = torch.as_tensor(src, dtype=dtype, device=gs.device).contiguous()
    return out.clone() if clone else out


def _retire_into(retired: list[Data], *structs: Data) -> None:
    for s in structs:
        for _, arr in iter_state_arrays(s):
            qd_destroy_data(arr)
        retired.append(s)


@_no_inf
def _strict_int_tensor(val, name: str, *, limit: int | None = None, allow_nd: bool = False) -> torch.Tensor:
    if isinstance(val, torch.Tensor):
        if val.dtype not in _INT_DTYPES or val.device != gs.device or (not allow_nd and val.ndim != 1):
            raise TypeError(f"{name} must be a {gs.device} integer tensor, got {val.dtype}/{val.device}/{val.ndim}D.")
        t = cow_t._to_normal_tensor(val).to(dtype=torch.int64).contiguous()
        if limit is not None and t.numel() > 0 and bool(((t < 0) | (t >= limit)).any().item()):
            raise ValueError(f"{name} must lie in [0, {limit}), got out-of-range values.")
        return t
    if isinstance(val, int) and not isinstance(val, bool):
        if limit is not None and not (0 <= val < limit):
            raise ValueError(f"{name} must lie in [0, {limit}), got {val}.")
        return torch.tensor(val if allow_nd else [val], dtype=torch.int64, device=gs.device)
    if isinstance(val, Sequence) and not isinstance(val, (str, bytes)):
        vals = list(val)
        if any(not isinstance(v, int) or isinstance(v, bool) for v in vals):
            raise TypeError(f"{name} sequence elements must be non-bool Python ints.")
        if limit is not None and any(not (0 <= v < limit) for v in vals):
            raise ValueError(f"{name} must lie in [0, {limit}), got {vals}.")
        return torch.tensor(vals, dtype=torch.int64, device=gs.device)
    raise TypeError(f"{name} must be a Python int, sequence of ints, or {gs.device} integer tensor.")


def _validate_idx(values: int | Sequence[int] | torch.Tensor, limit: int, name: str) -> torch.Tensor:
    idx = _strict_int_tensor(values, name, limit=limit)
    return torch.unique(idx) if idx.numel() > 0 else idx


def _expand_csr(dom, idx, *rest):
    if dom is None:
        return (idx, *rest)
    d = _dev(dom, torch.int64)
    if d.numel() == 0:
        return (_z((0,), torch.int64), *(x[:0] for x in rest))
    cnt = torch.bincount(d, minlength=int(d.max().item()) + 1).to(torch.int64)
    beg, cids = torch.cumsum(cnt, 0, dtype=torch.int64) - cnt, torch.argsort(d, stable=True)
    c = torch.where(idx < cnt.shape[0], cnt[idx.clamp(max=cnt.shape[0] - 1)], 0)
    ok = c > 0
    c, idx, n = c[ok], idx[ok], int(c[ok].sum().item())
    if n == 0:
        return (_z((0,), torch.int64), *(x[:0] for x in rest))
    src = torch.repeat_interleave(_ar(c.shape[0]), c, output_size=n)
    off = _ar(n) - (torch.cumsum(c, 0) - c)[src]
    return (cids[beg[idx[src]] + off], *(x[ok][src] for x in rest))


@dataclass(frozen=True)
class RegionSurfaceTemplate:
    surface: cs.SurfacePrimitives
    vertices_partition_idx: torch.Tensor
    edges_owned_verts_idx: torch.Tensor | None = None
    triangles_owned_edges_idx: torch.Tensor | None = None
    shell_thickness: float = 0.0
    contact_thickness: float = 0.0
    d_hat: float = 1e-3
    rho: float = 0.0
    bending: str | None = None
    bending_E: float = 0.0
    element_idx: int = 0
    body_idx: int = 0
    tag: int = 0
    clean_vert_indices: torch.Tensor | None = None
    clean_tri_indices: torch.Tensor | None = None
    rest_pos: torch.Tensor | None = None


class CowAdhesionStatus(Data, kind=DataKind.SCRATCH, shape=()):
    n_used: qd.Tensor = field(int, ndarray=True)
    n_live: qd.Tensor = field(int, ndarray=True)
    is_overflow: qd.Tensor = field(bool, ndarray=True)


@dataclass(frozen=True)
class CowAdhesionDynamic:
    slots: cm.AdhesionSlots
    status: CowAdhesionStatus


@_no_inf
def pack_cow_adhesion_key(env, r_p, local_v, r_t, local_t) -> torch.Tensor:
    ls = (MAX_ADHESION_ENVS, MAX_ADHESION_REGIONS, MAX_ADHESION_LOCAL_VERTS, MAX_ADHESION_REGIONS)
    v = [_strict_int_tensor(x, "key", limit=m, allow_nd=True) for x, m in zip((env, r_p, local_v, r_t), ls)]
    v.append(_strict_int_tensor(local_t, "local_t", limit=MAX_ADHESION_LOCAL_TRIS, allow_nd=True))
    return (v[0] << KEY_ENV_SHIFT) | (v[1] << KEY_RP_SHIFT) | (v[2] << KEY_VP_SHIFT) | (v[3] << KEY_RT_SHIFT) | v[4]


@_no_inf
def unpack_cow_adhesion_key(key: torch.Tensor) -> tuple[torch.Tensor, ...]:
    k = _dev(key, torch.int64)
    e, rp = k >> KEY_ENV_SHIFT, (k >> KEY_RP_SHIFT) & KEY_REGION_MASK
    return e, rp, (k >> KEY_VP_SHIFT) & KEY_VERT_MASK, (k >> KEY_RT_SHIFT) & KEY_REGION_MASK, k & KEY_TRI_MASK


@qd.func
def func_cow_adhesion_key(b: int, rp: int, vp: int, rt: int, it: int) -> qd.i64:
    hi = (qd.cast(b, qd.i64) << qd.i64(KEY_ENV_SHIFT)) | (qd.cast(rp, qd.i64) << qd.i64(KEY_RP_SHIFT))
    lo = (qd.cast(vp, qd.i64) << qd.i64(KEY_VP_SHIFT)) | (qd.cast(rt, qd.i64) << qd.i64(KEY_RT_SHIFT))
    return hi | lo | qd.cast(it, qd.i64)


@_no_inf
def extract_clean_entries(env_idx, clean_slots, clean_info, maps):
    et = _dev([env_idx] if isinstance(env_idx, int) else env_idx, torch.int64).reshape(-1)
    keys, nt = qd_to_torch(clean_slots.key, copy=False), int(clean_info.n_triangles[None])
    live, stride = keys >= 0, int(clean_info.n_vertices[None]) * nt
    if et.numel() == 0 or stride <= 0 or not bool(live.any().item()):
        return _z((0,), torch.int64), _z((0,)), _z((0,), gs.tc_int)
    kl = keys[live].to(torch.int64)
    el = torch.div(kl, stride, rounding_mode="floor")
    sel = (el == et[0]) if et.numel() == 1 else torch.isin(el, et)
    if not bool(sel.any().item()):
        return _z((0,), torch.int64), _z((0,)), _z((0,), gs.tc_int)
    rem, (rv, lv, rt, lt) = kl[sel] - el[sel] * stride, (_dev(x, torch.int64) for x in maps)
    gv, gt = torch.div(rem, nt, rounding_mode="floor"), rem % nt
    b = qd_to_torch(clean_slots.beta, copy=False)[live][sel].to(gs.tc_float).contiguous()
    t = qd_to_torch(clean_slots.ttl, copy=False)[live][sel].to(gs.tc_int).contiguous()
    return pack_cow_adhesion_key(el[sel], rv[gv], lv[gv], rt[gt], lt[gt]).contiguous(), b, t


@qd.data_oriented
class CowAdhesionState:
    """Lean region-aware RCC adhesion state reusing `AdhesionSlots`, `AdhesionInfo`, and kernels from `contact_model`."""

    @_no_inf
    def __init__(self, n_envs, element_pairs, *, init_capacity=None, ttl=cm.ADHESION_TTL, sticky_min=0.1, retire=None):
        if not (0 <= n_envs <= MAX_ADHESION_ENVS):
            raise ValueError(f"Adhesion n_envs={n_envs} exceeds bit budget [0, {MAX_ADHESION_ENVS}].")
        self._n_envs, self._retired, n_el = n_envs, [], len(element_pairs)
        vals = dict(ttl=ttl, sticky_alignment_min=sticky_min, n_vertices=_ADH_NV, n_triangles=_ADH_NT)
        self.adhesion_info = cm.AdhesionInfo(sizes={cs.CONTACT_ELEMENTS: n_el}, values=vals)
        flat = [p.adhesion for row in element_pairs for p in row]
        rows = [tuple(getattr(a, f) for f in _ADH_ATTRS) if a else (0.0,) * 8 for a in flat]
        p_t = _dev(rows, gs.tc_float).reshape(n_el, n_el, 8)
        s_t = _dev([int(a.sticky_mask) if a else 0xF for a in flat], gs.tc_int).reshape(n_el, n_el)
        e_t = _dev([a is not None for a in flat], gs.tc_bool).reshape(n_el, n_el)
        ep = self.adhesion_info.element_pairs
        for k, nm in enumerate(_ADH_NAMES):
            qd_from_torch(getattr(ep, nm), p_t[..., k].contiguous())
        for arr, src in ((ep.is_enabled, e_t), (ep.sticky_mask, s_t)):
            qd_from_torch(arr, src)
        self.has_adhesion, self.has_sticky_normals = bool(e_t.any().item()), bool((s_t != 0xF).any().item())
        cap = cm.INIT_ADHESION_SLOTS_PER_ENV * max(n_envs, 1) if init_capacity is None else init_capacity
        self.adhesion_slots = cm.AdhesionSlots(sizes={cm.ADHESION_SLOTS: 1 << (max(int(cap), 2) - 1).bit_length()})
        self.adhesion_status, self._standby, self._staged = CowAdhesionStatus(), None, None
        cm.kernel_init_adhesion_slots(self.adhesion_slots, self.adhesion_status)

    def _build_table(self, min_cap: int, k, b, t):
        target = 1 << (max(int(min_cap), 2) - 1).bit_length()
        u = self._standby is not None and self._standby[0].key.shape[0] >= target
        ns, nst = self._standby if u else (cm.AdhesionSlots(sizes={cm.ADHESION_SLOTS: target}), CowAdhesionStatus())
        if isinstance(k, torch.Tensor) and k.numel() == 0:
            cm.kernel_init_adhesion_slots(ns, nst)
        elif isinstance(k, torch.Tensor):
            cm.kernel_rehash_adhesion_slots(_dev(k, torch.int64), _dev(b, gs.tc_float), _dev(t, gs.tc_int), ns, nst)
        else:
            cm.kernel_rehash_adhesion_slots(k, b, t, ns, nst)
        return ns, nst, u

    def _publish(self, ns, nst, u: bool) -> None:
        old = (self.adhesion_slots, self.adhesion_status)
        if not u and self._standby is not None:
            _retire_into(self._retired, *self._standby)
        same = ns.key.shape[0] == old[0].key.shape[0]
        self._standby = old if same else (_retire_into(self._retired, *old) or None)
        self.adhesion_slots, self.adhesion_status = ns, nst

    def _merge_live(self, sk, sb, st, replace_envs: torch.Tensor):
        ck, cb, ct = self.read_live_entries()
        if ck.numel() > 0 and replace_envs.numel() > 0:
            keep = ~torch.isin(ck >> KEY_ENV_SHIFT, replace_envs)
            ck, cb, ct = ck[keep], cb[keep], ct[keep]
        return torch.cat((ck, sk)), torch.cat((cb, sb)), torch.cat((ct, st))

    @property
    def dynamic(self) -> CowAdhesionDynamic:
        return CowAdhesionDynamic(self.adhesion_slots, self.adhesion_status)

    @property
    def capacity(self) -> int:
        return self.adhesion_slots.key.shape[0]

    def iter_fixed_data(self) -> Iterator[DataItem | ConfigItem]:
        yield from iter_data(self, "adhesion_info")

    @_no_inf
    def read_live_entries(self):
        s, keys = self.adhesion_slots, qd_to_torch(self.adhesion_slots.key, copy=False)
        live = keys >= 0
        if not bool(live.any().item()):
            return _z((0,), torch.int64), _z((0,)), _z((0,), gs.tc_int)
        b = qd_to_torch(s.beta, copy=False)[live].to(gs.tc_float).contiguous()
        t = qd_to_torch(s.ttl, copy=False)[live].to(gs.tc_int).contiguous()
        return keys[live].to(torch.int64).contiguous(), b, t

    @_no_inf
    def grow(self) -> bool:
        assert self._staged is None
        st, s = self.adhesion_status, self.adhesion_slots
        if not bool(qd_to_torch(st.is_overflow, copy=False).item()):
            return False
        nl, nu = int(qd_to_torch(st.n_live, copy=False).item()), int(qd_to_torch(st.n_used, copy=False).item())
        cap = max(2 * self.capacity if nl >= nu else self.capacity, 4 * max(nl, 1), 2)
        self._publish(*self._build_table(cap, s.key, s.beta, s.ttl))
        return True

    @_no_inf
    def reset_envs(self, envs_idx: Sequence[int] | torch.Tensor | None = None) -> None:
        mask = _f((self._n_envs,), envs_idx is None, gs.tc_bool)
        if envs_idx is not None:
            if (idx := _validate_idx(envs_idx, self._n_envs, "envs_idx")).numel() == 0:
                return
            mask[idx] = True
        cm.kernel_clear_adhesion_envs(mask, self.adhesion_slots, self.adhesion_status, self.adhesion_info)

    @_no_inf
    def seed_from_clean_table(self, env_idx, clean_slots, clean_info, reg_v, loc_v, reg_t, loc_t) -> int:
        assert self._staged is None
        sk, sb, st = extract_clean_entries(env_idx, clean_slots, clean_info, (reg_v, loc_v, reg_t, loc_t))
        et = _dev([env_idx] if isinstance(env_idx, int) else env_idx, torch.int64).reshape(-1)
        mk, mb, mt = self._merge_live(sk, sb, st, et)
        self._publish(*self._build_table(max(self.capacity, 4 * max(int(mk.shape[0]), 1), 2), mk, mb, mt))
        return int(sk.shape[0])

    @_no_inf
    def stage_commit_migration(self, transforms, *, seed_entries=None) -> None:
        assert self._staged is None
        for (r, e), vt in transforms.items():
            ok_slot = 0 <= int(e) < self._n_envs and 0 <= int(r) < MAX_ADHESION_REGIONS
            if not ok_slot or vt.n_new_verts > MAX_ADHESION_LOCAL_VERTS or vt.n_new_tris > MAX_ADHESION_LOCAL_TRIS:
                raise ValueError(f"Adhesion migration slot ({r}, {e}) out of range or key bit budget.")
        ck, cb, ct = self.read_live_entries()
        if seed_entries is not None and seed_entries[0].numel() > 0:
            sk, sb, st = (_dev(a, d) for a, d in zip(seed_entries, (torch.int64, gs.tc_float, gs.tc_int)))
            ck, cb, ct = self._merge_live(sk, sb, st, torch.unique(sk >> KEY_ENV_SHIFT))
        ak, ab, at = _z((0,), torch.int64), _z((0,)), _z((0,), gs.tc_int)
        if ck.numel() > 0:
            vm = {(int(r), int(e)): vt.dominant_v_parent for (r, e), vt in transforms.items()}
            tm = {(int(r), int(e)): vt.dominant_t_parent for (r, e), vt in transforms.items()}
            ce, crp, cv, crt, cti = unpack_cow_adhesion_key(ck)
            td = _dev(sorted({int(e) for _, e in transforms}), torch.int64)
            is_t = torch.isin(ce, td) if td.numel() > 0 else torch.zeros_like(ce, dtype=torch.bool)
            out = ([ck[~is_t]], [cb[~is_t]], [ct[~is_t]]) if bool((~is_t).any().item()) else ([], [], [])
            if bool(is_t.any().item()):
                ug, ginv = torch.unique(torch.stack((ce[is_t], crp[is_t], crt[is_t]), 1), dim=0, return_inverse=True)
                tb, ttl, tv, tt = cb[is_t], ct[is_t], cv[is_t], cti[is_t]
                for gi, (ei, rpi, rti) in enumerate(ug.tolist()):
                    sel = ginv == gi
                    nvi, gt1, b1, t1 = _expand_csr(vm.get((rpi, ei)), tv[sel], tt[sel], tb[sel], ttl[sel])
                    nti, nv2, b2, t2 = _expand_csr(tm.get((rti, ei)), gt1, nvi, b1, t1)
                    if nti.numel() > 0:
                        k_new = (ei << KEY_ENV_SHIFT) | (rpi << KEY_RP_SHIFT) | (rti << KEY_RT_SHIFT)
                        for dst, val in zip(out, (k_new | (nv2 << KEY_VP_SHIFT) | nti, b2, t2)):
                            dst.append(val)
            if out[0]:
                ak, ab, at = (torch.cat(x) for x in out)
                uk, inv = torch.unique(ak, return_inverse=True)
                if uk.shape[0] < ak.shape[0]:
                    ub, ut = _z((uk.shape[0],)), _z((uk.shape[0],), gs.tc_int)
                    ub.scatter_reduce_(0, inv, ab, reduce="amax", include_self=False)
                    ut.scatter_reduce_(0, inv, at, reduce="amax", include_self=False)
                    ak, ab, at = uk.contiguous(), ub, ut
        self._staged = self._build_table(max(self.capacity, 4 * max(int(ak.shape[0]), 1), 2), ak, ab, at)

    def commit_migration(self) -> bool:
        assert self._staged is not None
        staged, self._staged = self._staged, None
        self._publish(*staged)
        return True

    def abort_migration(self) -> None:
        if self._staged is not None:
            s, st, u = self._staged
            self._staged = None
            if not u:
                keep = self._standby is None or s.key.shape[0] >= self._standby[0].key.shape[0]
                _retire_into(self._retired, *((self._standby or ()) if keep else (s, st)))
                self._standby = (s, st) if keep else self._standby

    def destroy(self) -> None:
        self.abort_migration()
        _retire_into(self._retired, *dict.fromkeys((self.adhesion_slots, self.adhesion_status, *(self._standby or ()))))
        self._standby, _ = None, self._retired.clear()

    @qd.func(requires_top_level=True)
    def func_evolve(self, d: qd.RuntimeTyped, inf: qd.template(), n: qd.template(), err: qd.Tensor):
        lp, sl, st = qd.static((d.lagged_pairs, d.adhesion.slots, d.adhesion.status))
        ai, ep = qd.static((self.adhesion_info, self.adhesion_info.element_pairs))
        n_fpt = qd.min(lp.n_pairs[0], lp.pt_idx.shape[0])
        for _ in range(1):
            st.is_overflow[()] = False
        for i_p in range(n_fpt):
            p = lp.pt_idx[i_p]
            b, tri = p[0], _cg(d.tri_idx, p[3], p[0], p[4], n)
            iep, iet = _cg(d.vert_meta, p[1], b, p[2], n)[0], _cg(d.vert_meta, p[3], b, tri[0], n)[0]
            if err[b] == 0 and ep.is_enabled[iep, iet]:
                cm.func_claim_adhesion_slot(func_cow_adhesion_key(b, p[1], p[2], p[3], p[4]), sl, st)
        for i_s in range(sl.key.shape[0]):
            k = sl.key[i_s]
            if not st.is_overflow[()] and k >= 0 and err[cm.func_adhesion_key_env(k, ai)] == 0:
                sl.ttl[i_s] = sl.ttl[i_s] - 1
        for i_p in range(n_fpt):
            p = lp.pt_idx[i_p]
            regs, verts, dh, th, _aw, res, _mu, _m, iep, iet = _func_pair_params(p, d, inf, n, False)
            if not st.is_overflow[()] and err[p[0]] == 0 and ep.is_enabled[iep, iet]:
                x = _func_stencil_vec3(p[0], regs, verts, d.pos, n)
                xl = _func_stencil_vec3(p[0], regs, verts, d.pos_lagged, n)
                np_v = qd.Vector.zero(gs.qd_float, 3)
                if qd.static(self.has_sticky_normals):
                    np_v = _cg(d.normal, p[1], p[0], p[2], n)[0:3]
                kp, b0, fl0 = res * _func_kappa_max(p[0], regs, verts, d, n), lp.pt_beta[i_p], lp.pt_flag[i_p]
                bn, ok = cm.func_evolve_adhesion_beta(x, xl, np_v, b0, fl0, dh, th, kp, iep, iet, inf, ai)
                if ok:
                    isl = cm.func_find_adhesion_slot(func_cow_adhesion_key(p[0], p[1], p[2], p[3], p[4]), sl)
                    if isl >= 0:
                        sl.beta[isl], sl.ttl[isl] = bn, ai.ttl[None]
                else:
                    qd.atomic_or(err[p[0]], int(NEWTON_ERROR_CODE.NON_FINITE_ADHESION_INTENSITY))
        for i_s in range(sl.key.shape[0]):
            if not st.is_overflow[()] and sl.key[i_s] >= 0 and sl.ttl[i_s] <= 0:
                sl.key[i_s] = -2
                qd.atomic_sub(st.n_live[()], 1)


class CowContactPairs(Data, kind=DataKind.SCRATCH):
    pt_idx: qd.Tensor = field((int, 5), shape=(COW_PT_PAIRS,), ndarray=True)
    pt_flag: qd.Tensor = field(int, shape=(COW_PT_PAIRS,), ndarray=True)
    ee_idx: qd.Tensor = field((int, 5), shape=(COW_EE_PAIRS,), ndarray=True)
    ee_flag: qd.Tensor = field(int, shape=(COW_EE_PAIRS,), ndarray=True)
    n_pairs: qd.Tensor = field(int, shape=(2,), ndarray=True)
    summary: qd.Tensor = field(int, shape=(5,), ndarray=True)


class CowLaggedPairs(Data, kind=DataKind.SCRATCH):
    pt_idx: qd.Tensor = field((int, 5), shape=(COW_PT_PAIRS,), ndarray=True)
    pt_flag: qd.Tensor = field(int, shape=(COW_PT_PAIRS,), ndarray=True)
    pt_normal_force: qd.Tensor = field(float, shape=(COW_PT_PAIRS,), ndarray=True)
    pt_beta: qd.Tensor = field(float, shape=(COW_PT_PAIRS,), ndarray=True)
    ee_idx: qd.Tensor = field((int, 5), shape=(COW_EE_PAIRS,), ndarray=True)
    ee_flag: qd.Tensor = field(int, shape=(COW_EE_PAIRS,), ndarray=True)
    ee_normal_force: qd.Tensor = field(float, shape=(COW_EE_PAIRS,), ndarray=True)
    n_pairs: qd.Tensor = field(int, shape=(2,), ndarray=True)


class CowProxyBlocks(Data, kind=DataKind.SCRATCH):
    entry_idx: qd.Tensor = field((int, 5), shape=(COW_PROXY_BLOCKS,), ndarray=True)
    block: qd.Tensor = field((float, (3, 3)), shape=(COW_PROXY_BLOCKS,), ndarray=True)
    n_blocks: qd.Tensor = field(int, shape=(), ndarray=True)
    n_fem_triplets: qd.Tensor = field(int, shape=(), ndarray=True)


class CowBVHActiveLists(Data, kind=DataKind.SCRATCH, shape=(dbvh.REGION_TREES,)):
    tree_is_built: qd.Tensor = field(bool, ndarray=True)
    tree_is_refit_only: qd.Tensor = field(bool, ndarray=True)
    build_trees: qd.Tensor = field(int, ndarray=True)
    refit_trees: qd.Tensor = field(int, ndarray=True)


@dataclass(frozen=True)
class CowContactDynamic:
    vert_geom: cow_s.CowColumnDynamic
    vert_meta: cow_s.CowColumnDynamic
    edge_idx: cow_s.CowColumnDynamic
    edge_geom: cow_s.CowColumnDynamic
    tri_idx: cow_s.CowColumnDynamic
    tri_geom: cow_s.CowColumnDynamic
    pos: cow_s.CowColumnDynamic
    pos_lagged: cow_s.CowColumnDynamic
    displacement: cow_s.CowColumnDynamic
    is_fixed: cow_s.CowColumnDynamic
    dof_idx: cow_s.CowColumnDynamic
    gradient: cow_s.CowColumnDynamic
    kappa: cow_s.CowColumnDynamic
    normal: cow_s.CowColumnDynamic
    screw_paths: cow_s.CowColumnDynamic
    halfplane_friction_force: cow_s.CowColumnDynamic
    mutated_verts_schedule: cow_s.RangeWorkScheduleState
    mutated_tris_schedule: cow_s.RangeWorkScheduleState
    bvh: dbvh.RegionBVHDynamic
    bvh_active: CowBVHActiveLists
    pairs: CowContactPairs
    lagged_pairs: CowLaggedPairs
    proxy_blocks: CowProxyBlocks
    adhesion: CowAdhesionDynamic


@qd.func
def _cb(col: qd.RuntimeTyped, r: int, b: int, n: qd.template()) -> int:
    return col.ranges.begin[r * n + b]


@qd.func
def _cg(col: qd.RuntimeTyped, r: int, b: int, i: int, n: qd.template()):
    return col.pool.data[col.ranges.begin[r * n + b] + i]


@qd.func
def _func_kappa_max(b: int, regs, verts, d: qd.RuntimeTyped, n: qd.template()) -> float:
    k0, k1 = _cg(d.kappa, regs[0], b, verts[0], n)[0], _cg(d.kappa, regs[1], b, verts[1], n)[0]
    k2, k3 = _cg(d.kappa, regs[2], b, verts[2], n)[0], _cg(d.kappa, regs[3], b, verts[3], n)[0]
    return cs.func_max_kappa4(k0, k1, k2, k3)


@qd.func
def _pair_counts(dyn: qd.RuntimeTyped):
    p, lp = qd.static((dyn.pairs, dyn.lagged_pairs))
    hm = dyn.mutated_verts_schedule.total_items[()] > 0
    a, b = qd.min(p.n_pairs[0], p.pt_idx.shape[0]), qd.min(p.n_pairs[1], p.ee_idx.shape[0])
    c, d = qd.min(lp.n_pairs[0], lp.pt_idx.shape[0]), qd.min(lp.n_pairs[1], lp.ee_idx.shape[0])
    return qd.select(hm, a, 0), qd.select(hm, b, 0), qd.select(hm, c, 0), qd.select(hm, d, 0)


@qd.func
def _func_pair_params(p, d: qd.RuntimeTyped, inf: cs.ContactInfo, n: qd.template(), is_ee: bool):
    b, ra, pa, rb, pb = p[0], p[1], p[2], p[3], p[4]
    regs, verts = qd.Vector([ra, rb, rb, rb], dt=gs.qd_int), qd.Vector.zero(gs.qd_int, 4)
    dh_a = dh_b = th_a = th_b = aa = ab = moll = gs.qd_float(0.0)
    if is_ee:
        regs = qd.Vector([ra, ra, rb, rb], dt=gs.qd_int)
        ea, eb = _cg(d.edge_idx, ra, b, pa, n), _cg(d.edge_idx, rb, b, pb, n)
        verts = qd.Vector([ea[0], ea[1], eb[0], eb[1]], dt=gs.qd_int)
        ga0, ga1 = _cg(d.vert_geom, ra, b, ea[0], n), _cg(d.vert_geom, ra, b, ea[1], n)
        gb0, gb1 = _cg(d.vert_geom, rb, b, eb[0], n), _cg(d.vert_geom, rb, b, eb[1], n)
        dh_a, dh_b, th_a, th_b = ga0[1], gb0[1], qd.max(ga0[0], ga1[0]), qd.max(gb0[0], gb1[0])
        eag, ebg = _cg(d.edge_geom, ra, b, pa, n), _cg(d.edge_geom, rb, b, pb, n)
        aa, ab = eag[0], ebg[0]
        moll = cm.func_ee_mollifier_threshold(inf.mollifier_ratio[None], eag[1], ebg[1])
    else:
        tri = _cg(d.tri_idx, rb, b, pb, n)
        verts = qd.Vector([pa, tri[0], tri[1], tri[2]], dt=gs.qd_int)
        gp, g0 = _cg(d.vert_geom, ra, b, pa, n), _cg(d.vert_geom, rb, b, tri[0], n)
        g1, g2 = _cg(d.vert_geom, rb, b, tri[1], n), _cg(d.vert_geom, rb, b, tri[2], n)
        dh_a, dh_b, th_a, th_b = gp[1], g0[1], gp[0], qd.max(qd.max(g0[0], g1[0]), g2[0])
        aa, ab = gp[2], _cg(d.tri_geom, rb, b, pb, n)[0]
    iea = _cg(d.vert_meta, ra, b, verts[0], n)[0]
    ieb = _cg(d.vert_meta, rb, b, qd.select(is_ee, verts[2], verts[1]), n)[0]
    res, mu = inf.element_pairs.resistance[iea, ieb], inf.element_pairs.friction_mu[iea, ieb]
    dh, th, aw, res, mu = cs.func_combine_pair_params(dh_a, dh_b, th_a, th_b, aa, ab, res, mu)
    return regs, verts, dh, th, aw, res, mu, moll, iea, ieb


@qd.func
def _func_stencil_vec3(b: int, regs, verts, col: qd.RuntimeTyped, n: qd.template()):
    out = qd.Matrix.zero(gs.qd_float, 4, 3)
    for k in qd.static(range(4)):
        out[k, :] = _cg(col, regs[k], b, verts[k], n)
    return out


@qd.func
def _func_decode_pair(i_p: int, n_pt: int, n_ee: int, n_fpt: int, d: qd.RuntimeTyped, has_adh: qd.template()):
    p, fl, nf, bt = qd.Vector.zero(gs.qd_int, 5), gs.qd_int(0), gs.qd_float(0.0), gs.qd_float(0.0)
    ee, fr, il = False, False, gs.qd_int(0)
    if i_p < n_pt:
        il, p = i_p, d.pairs.pt_idx[i_p]
    elif i_p < n_pt + n_ee:
        ee, il, p = True, i_p - n_pt, d.pairs.ee_idx[i_p - n_pt]
    elif i_p < n_pt + n_ee + n_fpt:
        fr, il = True, i_p - n_pt - n_ee
        p, fl, nf = d.lagged_pairs.pt_idx[il], d.lagged_pairs.pt_flag[il], d.lagged_pairs.pt_normal_force[il]
        if qd.static(has_adh):
            bt = d.lagged_pairs.pt_beta[il]
    else:
        ee, fr, il = True, True, i_p - n_pt - n_ee - n_fpt
        p, fl, nf = d.lagged_pairs.ee_idx[il], d.lagged_pairs.ee_flag[il], d.lagged_pairs.ee_normal_force[il]
    return p, fl, nf, bt, ee, fr, il


@qd.func
def _v3(a: qd.template(), i: int):
    return qd.Vector([a[i, 0], a[i, 1], a[i, 2]])


@qd.func
def _et_shared(e0: int, e1: int, t0: int, t1: int, t2: int) -> bool:
    return e0 == t0 or e0 == t1 or e0 == t2 or e1 == t0 or e1 == t1 or e1 == t2


@qd.data_oriented
class ContactTopoState:
    """Lean region-aware CoW contact state delegating 100% of contact/adhesion/CCD physics to shared `@qd.func`s."""

    @_no_inf
    def __init__(
        self,
        n_envs,
        substep_dt,
        region_templates,
        element_pairs_friction_mu,
        element_pairs_resistance,
        *,
        halfplanes_element_idx=(),
        has_screw_paths=False,
        adhesion_element_pairs=None,
        adhesion_state=None,
        init_pair_capacity=None,
        init_bvh_hits_capacity=None,
        init_proxy_blocks_capacity=None,
        init_adhesion_capacity=None,
    ) -> None:
        assert len(region_templates) >= 1
        nr = self._n_regions = len(region_templates)
        self._n_envs, self._region_templates, self._retired = n_envs, tuple(region_templates), []
        self._clean_v, self._clean_t, self._rest_pos, counts = [], [], [], []
        tmpls: dict[str, list[torch.Tensor]] = {k: [] for k, _, _ in _COL_SPECS[:6]}
        vc = tc = 0
        for t in self._region_templates:
            s = t.surface
            nv, nt, ne = len(s.vertices_body_idx), len(s.triangles_verts_idx), len(s.edges_verts_idx)
            counts.append((nv, nt, ne))
            cv_i, ct_i = t.clean_vert_indices, t.clean_tri_indices
            self._clean_v.append(_ar(vc + nv, vc) if cv_i is None else _dev(cv_i, torch.int64, clone=True))
            self._clean_t.append(_ar(tc + nt, tc) if ct_i is None else _dev(ct_i, torch.int64, clone=True))
            self._rest_pos.append(None if t.rest_pos is None else _dev(t.rest_pos, gs.tc_float, clone=True))
            et, tt = _dev(s.edges_verts_idx, gs.tc_int, clone=True), _dev(s.triangles_verts_idx, gs.tc_int, clone=True)
            eo, to = compute_ef_ownership(nv, et, tt)
            if t.edges_owned_verts_idx is not None and t.triangles_owned_edges_idx is not None:
                eo, to = _dev(t.edges_owned_verts_idx, gs.tc_int), _dev(t.triangles_owned_edges_idx, gs.tc_int)
            vg = _st((s.vertices_thickness, s.vertices_d_hat, s.vertices_area_weight), gs.tc_float)
            vm = _st((s.vertices_element_idx, s.vertices_body_idx, s.vertices_tag, t.vertices_partition_idx), gs.tc_int)
            eg = _st((s.edges_area_weight, s.edges_rest_length_sq), gs.tc_float)
            tg = _st((s.triangles_area_weight, s.triangles_is_shell), gs.tc_float)
            for (k, _, _), val in zip(_COL_SPECS[:6], (vg, vm, torch.cat((et, eo), 1), eg, torch.cat((tt, to), 1), tg)):
                tmpls[k].append(val.contiguous())
            vc, tc = vc + nv, tc + nt
        maps = []
        for lst in (self._clean_v, self._clean_t):
            mc = max((int(a.max().item()) + 1 for a in lst if a.numel() > 0), default=0)
            rm, lm = _f((mc,), -1, torch.int64), _f((mc,), -1, torch.int64)
            for r, idx in enumerate(lst):
                rm[idx], lm[idx] = r, _ar(idx.shape[0])
            maps += [rm, lm]
        self._clean_maps = tuple(maps)
        self.cols = {k: cow_s.CowColumn(nr, n_envs, dt, sh, templates=tmpls.get(k)) for k, dt, sh in _COL_SPECS}
        self._tmpl_n, self.env_is_mutated = _dev(counts, gs.tc_int).T.contiguous(), _z((n_envs,), gs.tc_bool)
        self.n_verts, self.n_tris, self.n_edges = self._tmpl_n[:, :, None].expand(3, nr, n_envs).clone().unbind(0)
        r0t = tmpls["vert_meta"][0][:, 2]
        self._r0_same_pos_tag = r0t.numel() > 0 and bool(((r0t > 0) & (r0t == r0t[0])).all().item())
        aep, a_st = adhesion_element_pairs, adhesion_state
        self._owns_adhesion = a_st is None and bool(aep) and any(p.adhesion for row in aep for p in row)
        if self._owns_adhesion:
            a_st = CowAdhesionState(n_envs, aep, init_capacity=init_adhesion_capacity, retire=self.retire)
        self.adhesion_state, self._adh = a_st, (a_st if (a_st and a_st.has_adhesion) else None)
        bad_a = any(c[0] > MAX_ADHESION_LOCAL_VERTS or c[1] > MAX_ADHESION_LOCAL_TRIS for c in counts)
        if self._adh and (nr > MAX_ADHESION_REGIONS or bad_a):
            raise ValueError("Adhesion dimensions exceed single-int64 key bit budget.")
        self._adhesion_info = self._adh.adhesion_info if self._adh else None
        self._n_halfplanes, has_hp, self._dummy_adh = len(halfplanes_element_idx), len(halfplanes_element_idx) > 0, None
        if not self._adh:
            self._dummy_adh = (cm.AdhesionSlots(sizes={cm.ADHESION_SLOTS: 2}), CowAdhesionStatus())
            cm.kernel_init_adhesion_slots(*self._dummy_adh)
        has_st = self._adh is not None and self._adh.has_sticky_normals
        cfg_kw = dict(has_halfplanes=has_hp, has_screw_paths=has_screw_paths, has_adhesion=self._adh is not None)
        self.contact_config = cs.ContactConfig(**cfg_kw, has_sticky_normals=has_st, has_cow_topology=True)
        mu_t, res_t = _dev(element_pairs_friction_mu, gs.tc_float), _dev(element_pairs_resistance, gs.tc_float)
        sz_k = (cs.HALFPLANES, cs.CONTACT_VERTICES, cs.CONTACT_EDGES, cs.CONTACT_TRIANGLES, cs.CONTACT_ELEMENTS)
        c_vals = cs.default_contact_info_values(substep_dt, float(torch.finfo(gs.tc_float).max))
        c_sz = dict(zip(sz_k, (max(self._n_halfplanes, 1), 1, 1, 1, int(res_t.shape[0]))))
        self.contact_info = cs.ContactInfo(sizes=c_sz, values=c_vals, unused={cs.HALFPLANES_LABEL: not has_hp})
        qd_from_torch(self.contact_info.element_pairs.friction_mu, mu_t)
        qd_from_torch(self.contact_info.element_pairs.resistance, res_t)
        if has_hp:
            hp_t = _dev([int(h) for h in halfplanes_element_idx], gs.tc_int)
            qd_from_torch(self.contact_info.halfplanes_element_idx, hp_t)
        self.dummy_halfplanes_pos = qd.Vector.ndarray(3, gs.qd_float, shape=(1, max(n_envs, 1)))
        self.dummy_halfplanes_normal = qd.Vector.ndarray(3, gs.qd_float, shape=(1, max(n_envs, 1)))
        pcap = cs.INIT_PAIR_CAPACITY_PER_ENV * max(n_envs, 1) if init_pair_capacity is None else init_pair_capacity
        pcap = max(pcap, 1)
        hcap = 4 * pcap if init_bvh_hits_capacity is None else init_bvh_hits_capacity
        bcap = pcap if init_proxy_blocks_capacity is None else max(init_proxy_blocks_capacity, 1)
        kw_b = dict(max_root_pairs=max(n_envs * nr * (nr + 1) // 2, 1), gap_combine=dbvh.REGION_GAP_COMBINE.MAX)
        self._bvh = dbvh.RegionBVH(max(nr * n_envs, 1), 1, max(hcap, 1), **kw_b, retire=self.retire)
        ba = self._bvh_active = CowBVHActiveLists(sizes={dbvh.REGION_TREES: self._bvh.max_trees})
        ba.tree_is_built.fill(False)
        ba.build_trees.fill(-1)
        ba.refit_trees.fill(-1)
        ba.tree_is_refit_only.fill(False)
        qd_to_torch(ba.tree_is_refit_only, copy=False)[:n_envs] = True
        self.mutated_verts_schedule = cow_s.RangeWorkSchedule(nr, n_envs)
        self.mutated_tris_schedule = cow_s.RangeWorkSchedule(nr, n_envs)
        self.pairs, self.lagged_pairs = self._alloc(CowContactPairs, pcap), self._alloc(CowLaggedPairs, pcap)
        self.proxy_blocks, self._check_bvh, self._staged_meta = self._alloc(CowProxyBlocks, bcap), None, None
        self._query_hits: dbvh.RegionBVHHits | None = None

    def _alloc(self, cls, cap: int):
        obj = cls(sizes={COW_PROXY_BLOCKS: cap} if cls is CowProxyBlocks else {COW_PT_PAIRS: cap, COW_EE_PAIRS: cap})
        for attr in ("n_blocks", "n_fem_triplets") if cls is CowProxyBlocks else ("n_pairs",):
            getattr(obj, attr).fill(0)
        if cls is CowContactPairs:
            obj.summary.fill(0)
        return obj

    def retire(self, struct: Data) -> None:
        _retire_into(self._retired, struct)

    @property
    def dynamic(self) -> CowContactDynamic:
        adh = self._adh.dynamic if self._adh else CowAdhesionDynamic(*self._dummy_adh)
        args = [c.dynamic for c in self.cols.values()]
        args += [self.mutated_verts_schedule.state, self.mutated_tris_schedule.state, self._bvh.dynamic]
        return CowContactDynamic(*args, self._bvh_active, self.pairs, self.lagged_pairs, self.proxy_blocks, adh)

    def iter_fixed_data(self) -> Iterator[DataItem | ConfigItem]:
        yield from iter_data(self, "contact_info")
        if self.adhesion_state is not None and self._owns_adhesion:
            yield from self.adhesion_state.iter_fixed_data()

    def _grow_buf(self, attr: str, cls, need: int, *, exact: bool = False) -> bool:
        cur = getattr(self, attr)
        cap = cur.entry_idx.shape[0] if cls is CowProxyBlocks else cur.pt_idx.shape[0]
        if need <= cap:
            return False
        self.retire(cur)
        setattr(self, attr, self._alloc(cls, need if exact else max(math.ceil(need * cs.PAIR_GROW_FACTOR), cap)))
        return True

    @_no_inf
    def grow_search(self) -> bool:
        grew = self._bvh.grow_after_query()
        need = int(qd_to_torch(self.pairs.n_pairs, copy=False).max().item())
        return self._grow_buf("pairs", CowContactPairs, need) or grew

    @_no_inf
    def ensure_lagged_capacity(self) -> None:
        need = max(self.pairs.pt_idx.shape[0], int(qd_to_torch(self.pairs.n_pairs, copy=False).max().item()))
        self._grow_buf("lagged_pairs", CowLaggedPairs, need, exact=True)

    @_no_inf
    def ensure_proxy_blocks_capacity(self, min_cap: int | None = None) -> None:
        if min_cap is None:
            np_ = qd_to_torch(self.pairs.n_pairs, copy=False).sum()
            min_cap = 10 * int((np_ + qd_to_torch(self.lagged_pairs.n_pairs, copy=False).sum()).item())
        self._grow_buf("proxy_blocks", CowProxyBlocks, min_cap)

    @_no_inf
    def grow_proxy_blocks(self) -> bool:
        need = int(qd_to_torch(self.proxy_blocks.n_blocks, copy=False).item())
        return self._grow_buf("proxy_blocks", CowProxyBlocks, need)

    def _root_pairs(self, act_er: torch.Tensor, env_ids: torch.Tensor | None = None) -> torch.Tensor:
        nr = self._n_regions
        triu = torch.triu(torch.ones((nr, nr), dtype=torch.bool, device=gs.device))
        if self._r0_same_pos_tag and nr > 0:
            triu[0, 0] = False
        idx = torch.nonzero(act_er[:, :, None] & act_er[:, None, :] & triu[None, :, :], as_tuple=False)
        if idx.shape[0] == 0:
            return _z((0, 3), gs.tc_int)
        ki, ra, rb = idx[:, 0].to(gs.tc_int), idx[:, 1].to(gs.tc_int), idx[:, 2].to(gs.tc_int)
        if env_ids is None:
            return torch.stack((ki, ra * self._n_envs + ki, rb * self._n_envs + ki), 1).contiguous()
        return torch.stack((env_ids[ki], ki * nr + ra, ki * nr + rb), 1).contiguous()

    def _stage_cols(self, r: int, env: int, pairs) -> None:
        for name, data in pairs:
            self.cols[name].stage_next(r, env, int(data.shape[0]))
            if data.shape[0] > 0:
                self.cols[name].write_staged(r, env, data)

    def _stage_state(self, r: int, env: int, pos, pl, kap, fx) -> None:
        nv, z3, f, b, it = int(pos.shape[0]), _z((int(pos.shape[0]), 3)), gs.tc_float, gs.tc_bool, gs.tc_int
        ks = ("pos", "pos_lagged", "displacement", "is_fixed", "dof_idx", "gradient", "kappa")
        items = list(zip(ks, (_dev(pos, f), _dev(pl, f), z3, _dev(fx, b), _f((nv,), -1, it), z3, _dev(kap, f))))
        cc, nh = self.contact_config, self._n_halfplanes
        ex = ((cc.has_sticky_normals, "normal", (nv, 4)), (cc.has_screw_paths, "screw_paths", (nv, 3, 3)))
        items += [(k, _z(sh)) for on, k, sh in (*ex, (nh > 0, "halfplane_friction_force", (nv * nh,))) if on]
        self._stage_cols(r, env, items)

    def _stage_topo(self, r: int, env: int, d: cow_t.DerivedShellRegion):
        t, nv, nt = self._region_templates[r], int(d.vertices_area_weight.shape[0]), int(d.triangles_verts_idx.shape[0])
        it, tags = gs.tc_int, _f((nv,), t.tag, gs.tc_int)
        vg = torch.stack((_f((nv,), t.contact_thickness), _f((nv,), t.d_hat), d.vertices_area_weight), 1)
        vm = torch.stack((_f((nv,), t.element_idx, it), _f((nv,), t.body_idx, it), tags, _z((nv,), it)), 1)
        e4 = torch.cat((d.edges_verts_idx, d.edges_owned_verts_idx), 1).contiguous()
        eg = torch.stack((d.edges_area_weight, d.edges_rest_length_sq), 1)
        t6 = torch.cat((d.triangles_verts_idx, d.triangles_owned_edges_idx), 1).contiguous()
        tg = torch.stack((d.triangles_area_weight, _f((nt,), 1.0)), 1)
        self._stage_cols(r, env, zip((k for k, _, _ in _COL_SPECS[:6]), (vg, vm, e4, eg, t6, tg)))
        return e4, t6, tags

    def _read_clean_state(self, r: int, env: int, cs_in: cs.ContactState | Mapping | None):
        nv, ur = int(self._tmpl_n[0, r].item()), float(torch.finfo(gs.tc_float).max)
        if nv == 0:
            return _z((0, 3)), _z((0, 3)), _z((0, 4)), _z((0,), gs.tc_bool)
        if cs_in is None:
            pos = _z((nv, 3)) if self._rest_pos[r] is None else self._rest_pos[r].clone()
            kap = torch.stack((_f((nv,), 1.0), _f((nv,), ur), _f((nv,), ur), _z((nv,))), 1)
            return pos, pos.clone(), kap, _z((nv,), gs.tc_bool)
        if isinstance(cs_in, Mapping):
            e = cs_in[(r, env)]
            pos = _dev(e["pos"], gs.tc_float)
            pl = _dev(e["pos_lagged"], gs.tc_float) if "pos_lagged" in e else pos.clone()
            sp = (("kappa_scale", 1.0), ("kappa_frame_min_gap", ur), ("kappa_iter_min_gap", ur), ("kappa_calm", 0.0))
            kap = torch.stack([_dev(e[k], gs.tc_float) if k in e else _f((nv,), v) for k, v in sp], 1)
            return pos, pl, kap, _dev(e["is_fixed"], gs.tc_bool) if "is_fixed" in e else _z((nv,), gs.tc_bool)
        vi, vk, cv = self._clean_v[r], cs_in.vertices_kappa, cs_in.vertices
        ka = (vk.scale, vk.frame_min_gap, vk.iter_min_gap, vk.calm)
        kap = torch.stack([qd_to_torch(a, copy=False)[vi, env].to(gs.tc_float) for a in ka], 1).contiguous()
        p, pl = qd_to_torch(cv.pos, copy=False)[vi, env], qd_to_torch(cv.pos_lagged, copy=False)[vi, env]
        return p.contiguous(), pl.contiguous(), kap, qd_to_torch(cv.is_fixed, copy=False)[vi, env].contiguous()

    def _sync_layout(self, mut: torch.Tensor, nv: torch.Tensor, nt: torch.Tensor, *, stage: bool) -> None:
        for sched, cnt in ((self.mutated_verts_schedule, nv), (self.mutated_tris_schedule, nt)):
            sched.stage(torch.where(mut[None, :], cnt, 0))
            if not stage:
                sched.commit()
        lc = torch.where(mut[None, :], nt, 0).reshape(-1).to(gs.tc_int).contiguous()
        rp = self._root_pairs((mut[None, :] & (nt > 0)).transpose(0, 1))
        self._bvh.stage_layout(lc, rp) if stage else (self._bvh.set_tree_spans(lc), self._bvh.set_root_pairs(rp))

    @_no_inf
    def stage_commit(
        self,
        transforms,
        clean_contact_state=None,
        clean_adhesion_slots=None,
        *,
        clean_adhesion_info=None,
        force_mutated_envs=(),
        derived_shells: Mapping[tuple[int, int], cow_t.DerivedShellRegion] | None = None,
    ) -> None:
        assert self._staged_meta is None, "A topology commit is already staged."
        for (r, e), vt in transforms.items():
            if not (1 <= r < self._n_regions and 0 <= e < self._n_envs):
                raise ValueError(f"Slot (region={r}, env={e}) is out of mutable region range.")
            if self._adh and (vt.n_new_verts > MAX_ADHESION_LOCAL_VERTS or vt.n_new_tris > MAX_ADHESION_LOCAL_TRIS):
                raise ValueError(f"Slot ({r}, {e}) counts exceed adhesion key bit budget.")
        if derived_shells is not None:
            for (r, e), vt in transforms.items():
                ds = derived_shells.get((r, e))
                if ds is not None and not (
                    isinstance(ds, cow_t.DerivedShellRegion)
                    and ds.vertices_mass.shape[0] == vt.n_new_verts
                    and ds.triangles_verts_idx.shape == vt.new_tris.shape
                    and ds.triangles_verts_idx.device == vt.new_tris.device
                    and ds.triangles_verts_idx.dtype == vt.new_tris.dtype
                    and bool(torch.equal(ds.triangles_verts_idx, vt.new_tris))
                ):
                    raise ValueError(f"derived_shells[{(r, e)}] does not match ValidatedTransform.")
        touched = sorted({int(e) for _, e in transforms} | {int(e) for e in force_mutated_envs})
        mut_l = self.env_is_mutated.tolist()
        newly_mut = [e for e in touched if not mut_l[e]]
        p_mut, p_nv = self.env_is_mutated.clone(), self.n_verts.clone()
        p_nt, p_ne = self.n_tris.clone(), self.n_edges.clone()
        staged_slots: dict[tuple[int, int], tuple[torch.Tensor, ...]] = {}
        ok, sks = False, ("pos", "pos_lagged", "kappa", "is_fixed")
        try:
            for env in touched:
                was_mut, p_mut[env] = bool(mut_l[env]), True
                for r in range(self._n_regions):
                    vt = transforms.get((r, env))
                    if vt is None:
                        if not was_mut:
                            pos, pl, kap, fx = self._read_clean_state(r, env, clean_contact_state)
                            self._stage_state(r, env, pos, pl, kap, fx)
                            staged_slots[(r, env)] = (pos,)
                        continue
                    d = None if derived_shells is None else derived_shells.get((r, env))
                    if d is None:
                        t = self._region_templates[r]
                        kw = dict(thickness=t.shell_thickness, rho=t.rho, bending=t.bending, bending_E=t.bending_E)
                        d = cow_t.derive_shell_region(vt.new_rest_pos, vt.new_tris, **kw)
                    if was_mut:
                        old = tuple(self.cols[k].read_slice_torch(r, env) for k in sks)
                    else:
                        old = self._read_clean_state(r, env, clean_contact_state)
                    nv_n, dom = vt.n_new_verts, vt.dominant_v_parent.to(torch.int64)
                    np_ = cow_t.apply_coo_spmv(vt.wv_row, vt.wv_col, vt.wv_val, nv_n, old[0])
                    npl = cow_t.apply_coo_spmv(vt.wv_row, vt.wv_col, vt.wv_val, nv_n, old[1])
                    e4, t6, tags_t = self._stage_topo(r, env, d)
                    self._stage_state(r, env, np_, npl, old[2][dom], old[3][dom])
                    staged_slots[(r, env)] = (np_, e4, t6, tags_t)
                    p_nv[r, env], p_nt[r, env], p_ne[r, env] = nv_n, int(t6.shape[0]), int(e4.shape[0])
            self._sync_layout(p_mut, p_nv, p_nt, stage=True)
            for col in self.cols.values():
                col.prepare_commit()
            if self._adh:
                cs_, ci_, seeds = clean_adhesion_slots, clean_adhesion_info, None
                if cs_ is not None and ci_ is not None and newly_mut:
                    seeds = extract_clean_entries(newly_mut, cs_, ci_, self._clean_maps)
                self._adh.stage_commit_migration(transforms, seed_entries=seeds)
            self._staged_meta, ok = (p_mut, p_nv, p_nt, p_ne, staged_slots), True
        finally:
            if not ok:
                self.abort_staged()

    def _finish_staged(self, commit: bool) -> None:
        meta, self._staged_meta = self._staged_meta, None
        for obj in (*self.cols.values(), self._bvh):
            obj.commit_staged() if commit else obj.abort_staged()
        for sched in (self.mutated_verts_schedule, self.mutated_tris_schedule):
            sched.commit() if commit else sched.abort()
        if self._adh:
            self._adh.commit_migration() if commit else self._adh.abort_migration()
        if commit:
            self._bvh_active.tree_is_built.fill(False)
            self.env_is_mutated, self.n_verts, self.n_tris, self.n_edges = meta[:4]
            self._zero_counts()

    def _zero_counts(self) -> None:
        pb = self.proxy_blocks
        for a in (self.pairs.n_pairs, self.pairs.summary, self.lagged_pairs.n_pairs, pb.n_blocks, pb.n_fem_triplets):
            a.fill(0)

    def commit_staged(self) -> None:
        assert self._staged_meta is not None
        self._finish_staged(True)

    def abort_staged(self) -> None:
        self._finish_staged(False)

    @_no_inf
    def reset_envs(self, envs_idx: Sequence[int] | torch.Tensor | None = None) -> None:
        assert self._staged_meta is None, "Cannot reset environments while a commit is staged."
        idx = _ar(self._n_envs) if envs_idx is None else _validate_idx(envs_idx, self._n_envs, "envs_idx")
        if idx.numel() == 0:
            return
        for col in self.cols.values():
            for env in idx.tolist():
                for r in range(self._n_regions):
                    col.stage_revert_to_shared(r, env)
            col.commit_staged()
        self.env_is_mutated[idx] = False
        for i, arr in enumerate((self.n_verts, self.n_tris, self.n_edges)):
            arr[:, idx] = self._tmpl_n[i, :, None]
        self._sync_layout(self.env_is_mutated, self.n_verts, self.n_tris, stage=False)
        self._bvh_active.tree_is_built.fill(False)
        self._zero_counts()
        if self._adh:
            self._adh.reset_envs(idx)

    def destroy(self) -> None:
        self.abort_staged()
        for obj in (*self.cols.values(), self._bvh, self._check_bvh):
            if obj is not None:
                obj.destroy()
        self._check_bvh = None
        for arr in (self.dummy_halfplanes_pos, self.dummy_halfplanes_normal):
            qd_destroy_data(arr)
        qh = (self._query_hits,) if self._query_hits is not None else ()
        self._query_hits = None
        da = self._dummy_adh or ()
        _retire_into(self._retired, self._bvh_active, self.pairs, self.lagged_pairs, self.proxy_blocks, *da, *qh)
        self._retired.clear()
        if self.adhesion_state is not None and self._owns_adhesion:
            self.adhesion_state.destroy()

    @qd.func
    def _func_test_pair(self, pv, dyn: qd.RuntimeTyped, is_ee: qd.template(), is_sw: qd.template()):
        n, N_A, ik = qd.static((self._n_envs, 2 if is_ee else 1, 1 if is_ee else 0))
        b, ra, pa, rb, pb = pv[0], pv[1], pv[2], pv[3], pv[4]
        if qd.static(is_ee) and ra == rb and pa > pb:
            pv = qd.Vector([b, ra, pb, rb, pa], dt=gs.qd_int)
        regs, verts, dh, th, _aw, _r, _mu, _m, _ia, _ib = _func_pair_params(pv, dyn, self.contact_info, n, is_ee)
        kept = True
        if ra == rb:
            for i, j in qd.static(qd.ndrange(N_A, 4 - N_A)):
                kept = kept and verts[i] != verts[N_A + j]
        ta = _cg(dyn.vert_meta, ra, b, verts[0], n)[2]
        if qd.static(is_ee):
            ta = qd.select(ta == _cg(dyn.vert_meta, ra, b, verts[1], n)[2], ta, 0)
        tb = _cg(dyn.vert_meta, rb, b, verts[N_A], n)[2]
        for k in qd.static(range(N_A + 1, 4)):
            tb = qd.select(tb == _cg(dyn.vert_meta, rb, b, verts[k], n)[2], tb, 0)
        if kept and not (ta > 0 and ta == tb):
            x = _func_stencil_vec3(b, regs, verts, dyn.pos, n)
            end = x + _func_stencil_vec3(b, regs, verts, dyn.displacement, n) if qd.static(is_sw) else x
            pts_a, pts_b = cs.func_split_stencil(x, is_ee)
            ends_a, ends_b = cs.func_split_stencil(end, is_ee)
            inf_a, inf_b = qd.Vector.zero(gs.qd_float, N_A), qd.Vector.zero(gs.qd_float, 4 - N_A)
            if qd.static(is_sw and self.contact_config.has_screw_paths):
                for k in qd.static(range(4)):
                    rk, vk = regs[k], verts[k]
                    if _cg(dyn.vert_meta, rk, b, vk, n)[3] == PROXY_PARTITION_IDX:
                        sp = _cg(dyn.screw_paths, rk, b, vk, n)
                        bg = func_screw_bulge(_cg(dyn.pos, rk, b, vk, n), sp[0, :], sp[2, :])
                        if qd.static(k < N_A):
                            inf_a[k] = bg
                        else:
                            inf_b[k - N_A] = bg
            za, zb = qd.Vector.zero(gs.qd_float, N_A), qd.Vector.zero(gs.qd_float, 4 - N_A)
            ptol = self.contact_info.ee_parallel_tolerance[None]
            if func_candidate_reach(pts_a, pts_b, ends_a, ends_b, inf_a, inf_b, za, zb, dh + th, ptol, True) == 1:
                ip = qd.atomic_add(dyn.pairs.n_pairs[ik], 1)
                if qd.static(is_ee):
                    if ip < dyn.pairs.ee_idx.shape[0]:
                        dyn.pairs.ee_idx[ip] = pv
                elif ip < dyn.pairs.pt_idx.shape[0]:
                    dyn.pairs.pt_idx[ip] = pv

    @qd.func
    def _func_hp_terms(self, r, b, v, d: qd.RuntimeTyped, hp: qd.template(), hn: qd.template(), asm: qd.template()):
        n, n_hp, inf = qd.static((self._n_envs, self._n_halfplanes, self.contact_info))
        kd, hpd = qd.static((d.kappa.pool.data, d.halfplane_friction_force.pool.data))
        vg, iev = _cg(d.vert_geom, r, b, v, n), _cg(d.vert_meta, r, b, v, n)[0]
        x, xl, kb = _cg(d.pos, r, b, v, n), _cg(d.pos_lagged, r, b, v, n), _cb(d.kappa, r, b, n) + v
        hpb, th, dh, ks = _cb(d.halfplane_friction_force, r, b, n), vg[0], vg[1], kd[kb][0]
        ev = inf.friction_eps_v[None] * inf.substep_dt[None]
        en, gr, hs = gs.qd_float(0.0), qd.Vector.zero(gs.qd_float, 3), qd.Matrix.zero(gs.qd_float, 3, 3)
        for ih in range(n_hp):
            ieh, ff = inf.halfplanes_element_idx[ih], hpd[hpb + v * n_hp + ih]
            res, mu = inf.element_pairs.resistance[iev, ieh], inf.element_pairs.friction_mu[iev, ieh]
            act, gap, eh, gh, hh = cm.func_vertex_halfplane_terms(
                x, xl, hp[ih, b], hn[ih, b], ff, th, dh, ks, res, mu, ev, asm
            )
            en = en + eh
            if qd.static(asm):
                gr, hs = gr + gh, hs + hh
                if act:
                    qd.atomic_min(kd[kb][1], gap)
                    qd.atomic_min(kd[kb][2], gap)
        sc = cm.func_halfplane_scale(inf.substep_dt[None], vg[2], dh)
        return sc * en, sc * gr, sc * hs

    @qd.func
    def _func_pair_terms(self, p, fl, nf, bt, d: qd.RuntimeTyped, asm: qd.template(), ee: bool, fr: bool):
        n, inf = qd.static((self._n_envs, self.contact_info))
        ai, ha = qd.static((self._adhesion_info, self.contact_config.has_adhesion))
        b = p[0]
        regs, verts, dh, th, aw, r, mu, m, ia, ib = _func_pair_params(p, d, inf, n, ee)
        ks = _func_kappa_max(b, regs, verts, d, n)
        x, xl = _func_stencil_vec3(b, regs, verts, d.pos, n), qd.Matrix.zero(gs.qd_float, 4, 3)
        if fr:
            xl = _func_stencil_vec3(b, regs, verts, d.pos_lagged, n)
        fl2, act, gap, e, g, h = cm.func_stencil_pair_terms(
            x, xl, m, fl, nf, bt, dh, th, aw, r, mu, ks, ia, ib, inf, ai, ha, asm, ee, fr
        )
        return regs, verts, fl2, act, gap, e, g, h

    @qd.func(requires_top_level=True)
    def _func_bvh_query(self, dyn: qd.RuntimeTyped, is_swept: qd.template()):
        n, bvh, act = qd.static((self._n_envs, dyn.bvh, dyn.bvh_active))
        for i_item in range(dyn.mutated_tris_schedule.total_items[()]):
            r, b, it = cow_s.func_resolve_work_item(i_item, dyn.mutated_tris_schedule)
            if r >= 0:
                il, tri = bvh.spans.leaf_begin[r * n + b] + it, _cg(dyn.tri_idx, r, b, it, n)
                lo, hi = dbvh.func_dop_empty()
                m_th, m_bg, m_dh = gs.qd_float(0.0), gs.qd_float(0.0), gs.qd_float(0.0)
                for k in qd.static(range(3)):
                    iv = tri[k]
                    p, vg = _cg(dyn.pos, r, b, iv, n), _cg(dyn.vert_geom, r, b, iv, n)
                    lo, hi = dbvh.func_dop_add_point(lo, hi, p)
                    if qd.static(is_swept):
                        lo, hi = dbvh.func_dop_add_point(lo, hi, p + _cg(dyn.displacement, r, b, iv, n))
                    m_th, m_dh = qd.max(m_th, vg[0]), qd.max(m_dh, vg[1])
                    if qd.static(is_swept and self.contact_config.has_screw_paths):
                        if _cg(dyn.vert_meta, r, b, iv, n)[3] == PROXY_PARTITION_IDX:
                            sp = _cg(dyn.screw_paths, r, b, iv, n)
                            m_bg = qd.max(m_bg, func_screw_bulge(p, sp[0, :], sp[2, :]))
                if m_th + m_bg > 0.0:
                    lo, hi = dbvh.func_dop_expand(lo, hi, m_th + m_bg)
                t0 = _cg(dyn.vert_meta, r, b, tri[0], n)[2]
                t1, t2 = _cg(dyn.vert_meta, r, b, tri[1], n)[2], _cg(dyn.vert_meta, r, b, tri[2], n)[2]
                bvh.leaves.lower[il], bvh.leaves.upper[il] = lo, hi
                bvh.leaves.gap[il] = qd.max(m_dh, self.contact_info.intersection_tolerance[None])
                bvh.leaves.tag[il] = qd.select(t0 > 0 and t0 == t1 and t0 == t2, t0, 0)
        for i_t in range(bvh.n_trees):
            hl = bvh.spans.leaf_count[i_t] > 0
            rf = hl and act.tree_is_built[i_t] and act.tree_is_refit_only[i_t]
            act.build_trees[i_t], act.refit_trees[i_t] = qd.select(hl and not rf, i_t, -1), qd.select(rf, i_t, -1)
        dbvh.func_build_region_bvh(bvh, self._bvh.config, act.build_trees, bvh.n_trees, False)
        dbvh.func_refit_region_bvh(bvh, self._bvh.config, act.refit_trees, bvh.n_trees, False)
        for i_t in range(bvh.n_trees):
            if act.build_trees[i_t] >= 0:
                act.tree_is_built[i_t] = True
        dbvh.func_query_region_bvh(bvh, self._bvh.config, True)

    @qd.func(requires_top_level=True)
    def func_search(self, dyn: qd.RuntimeTyped, status: qd.Tensor, is_swept: qd.template()):
        n = qd.static(self._n_envs)
        self._func_bvh_query(dyn, is_swept)
        for _ in range(1):
            dyn.pairs.n_pairs[0], dyn.pairs.n_pairs[1] = 0, 0
        for i_h in range(qd.min(dyn.bvh.hits.n_hits[()], dyn.bvh.hits.hits_idx.shape[0])):
            h = dyn.bvh.hits.hits_idx[i_h]
            b, ra, tri_a, rb, tri_b = h[0], h[1] // n, h[2], h[3] // n, h[4]
            if not (ra == rb and tri_a == tri_b):
                ta, tb = _cg(dyn.tri_idx, ra, b, tri_a, n), _cg(dyn.tri_idx, rb, b, tri_b, n)
                for sd in qd.static(range(2)):
                    rs, rt = qd.select(qd.static(sd == 0), ra, rb), qd.select(qd.static(sd == 0), rb, ra)
                    ts, tt = qd.select(qd.static(sd == 0), ta, tb), qd.select(qd.static(sd == 0), tri_b, tri_a)
                    for ke in qd.static(range(3)):
                        if ts[3 + ke] >= 0:
                            es = _cg(dyn.edge_idx, rs, b, ts[3 + ke], n)
                            for kv in qd.static(range(2)):
                                if es[2 + kv] >= 0:
                                    pv = qd.Vector([b, rs, es[2 + kv], rt, tt], dt=gs.qd_int)
                                    self._func_test_pair(pv, dyn, False, is_swept)
                for ka, kb in qd.static(qd.ndrange(3, 3)):
                    if ta[3 + ka] >= 0 and tb[3 + kb] >= 0:
                        pv = qd.Vector([b, ra, ta[3 + ka], rb, tb[3 + kb]], dt=gs.qd_int)
                        self._func_test_pair(pv, dyn, True, is_swept)
        for _ in range(1):
            nb, no = dyn.bvh.hits.n_hits[()], dyn.bvh.hits.n_frontier_overflow[()]
            npt, nee = dyn.pairs.n_pairs[0], dyn.pairs.n_pairs[1]
            dyn.pairs.summary[0], dyn.pairs.summary[1], dyn.pairs.summary[2] = nb, no, dyn.bvh.scratch.frontier_state[3]
            dyn.pairs.summary[3], dyn.pairs.summary[4] = npt, nee
            ovf = nb > dyn.bvh.hits.hits_idx.shape[0] or npt > dyn.pairs.pt_idx.shape[0]
            if ovf or nee > dyn.pairs.ee_idx.shape[0]:
                status[()] = status[()] | int(NEWTON_STATUS.SEARCH_OVERFLOW)
            if no > 0:
                status[()] = status[()] | int(NEWTON_STATUS.TRUNCATED)

    @qd.func(requires_top_level=True)
    def func_find_intersections(self, d: qd.RuntimeTyped, hits: dbvh.RegionBVHHits):
        n, pd, tol = qd.static((self._n_envs, d.pos.pool.data, self.contact_info.intersection_tolerance[None]))
        self._func_bvh_query(d, False)
        for _ in range(1):
            hits.n_hits[()], hits.n_frontier_overflow[()] = 0, 0
        for i_h in range(qd.min(d.bvh.hits.n_hits[()], d.bvh.hits.hits_idx.shape[0])):
            h = d.bvh.hits.hits_idx[i_h]
            b, ra, tri_a, rb, tri_b = h[0], h[1] // n, h[2], h[3] // n, h[4]
            if not (ra == rb and tri_a == tri_b):
                ta, tb = _cg(d.tri_idx, ra, b, tri_a, n), _cg(d.tri_idx, rb, b, tri_b, n)
                for sd in qd.static(range(2)):
                    s0 = qd.static(sd == 0)
                    re, rt = qd.select(s0, ra, rb), qd.select(s0, rb, ra)
                    ts, tri, it = qd.select(s0, ta, tb), qd.select(s0, tb, ta), qd.select(s0, tri_b, tri_a)
                    for ke in qd.static(range(3)):
                        ie = ts[3 + ke]
                        if ie >= 0:
                            e = _cg(d.edge_idx, re, b, ie, n)
                            sh = _et_shared(e[0], e[1], tri[0], tri[1], tri[2])
                            te = _cg(d.vert_meta, re, b, e[0], n)[2]
                            if not (re == rt and sh) and not (te > 0 and te == _cg(d.vert_meta, rt, b, tri[0], n)[2]):
                                pe, pt = _cb(d.pos, re, b, n), _cb(d.pos, rt, b, n)
                                a0, a1, a2 = pd[pt + tri[0]], pd[pt + tri[1]], pd[pt + tri[2]]
                                if func_is_edge_triangle_intersecting(a0, a1, a2, pd[pe + e[0]], pd[pe + e[1]], tol):
                                    ix = qd.atomic_add(hits.n_hits[()], 1)
                                    if ix < hits.hits_idx.shape[0]:
                                        hits.hits_idx[ix] = qd.Vector([b, re, ie, rt, it], dt=gs.qd_int)

    @_no_inf
    def find_intersections_mutated(self) -> torch.Tensor:
        if self._query_hits is None:
            self._query_hits = dbvh.RegionBVHHits(sizes={dbvh.REGION_HITS: max(self.pairs.pt_idx.shape[0], 16)})
        while True:
            kernel_cow_find_intersections(self.dynamic, self._query_hits, self)
            grew = self._bvh.grow_after_query()
            nx = int(qd_to_torch(self._query_hits.n_hits, copy=False).item())
            if nx > self._query_hits.hits_idx.shape[0]:
                old_hits, self._query_hits = self._query_hits, None
                for _, arr in iter_state_arrays(old_hits):
                    qd_destroy_data(arr)
                cap = max(math.ceil(nx * cs.PAIR_GROW_FACTOR), 16)
                self._query_hits = dbvh.RegionBVHHits(sizes={dbvh.REGION_HITS: cap})
            elif not grew:
                return qd_to_torch(self._query_hits.hits_idx, copy=False)[:nx].clone().contiguous()

    @_no_inf
    def find_staged_intersections(
        self, envs_to_check, *, clean_contact_state=None, proxy_clean_start=0, n_imm_fem_verts=0, n_proxy_verts=0
    ) -> tuple[int, int, int, int, int] | None:
        envs = list(dict.fromkeys(_dev(envs_to_check, torch.int64).reshape(-1).tolist()))
        if not envs:
            return None
        staged, mut_l = (self._staged_meta[4] if self._staged_meta else {}), self.env_is_mutated.tolist()
        nr, cs_in, cpos, c = self._n_regions, clean_contact_state, None, self.cols
        if cs_in is not None and not isinstance(cs_in, Mapping) and n_proxy_verts > 0:
            cpos = qd_to_torch(cs_in.vertices.pos, copy=False)
        pools, tmeta, lc_l, vc, ec, tc = ([], [], [], []), [], [], 0, 0, 0
        for env in envs:
            was_mut = bool(mut_l[env])
            for r in range(nr):
                sl = staged.get((r, env))
                if sl is not None and len(sl) == 4:
                    pr, e4, t6, tg = sl
                else:
                    if sl:
                        pr = sl[0]
                    else:
                        pr = c["pos"].read_slice_torch(r, env) if was_mut else self._read_clean_state(r, env, cs_in)[0]
                    e4 = c["edge_idx"].read_slice_torch(r, env)
                    t6 = c["tri_idx"].read_slice_torch(r, env)
                    tg = c["vert_meta"].read_slice_torch(r, env)[:, 2].contiguous()
                if r == 0 and n_proxy_verts > 0 and pr.shape[0] >= n_imm_fem_verts + n_proxy_verts:
                    p0, p1 = n_imm_fem_verts, n_imm_fem_verts + n_proxy_verts
                    if cpos is not None:
                        pr = pr.clone()
                        pr[p0:p1] = cpos[proxy_clean_start : proxy_clean_start + n_proxy_verts, env]
                    elif isinstance(cs_in, Mapping) and "proxy_pos" in cs_in.get((0, env), {}):
                        pr = pr.clone()
                        pr[p0:p1] = _dev(cs_in[(0, env)]["proxy_pos"], gs.tc_float)
                tmeta.append((vc, ec, tc, r))
                lc_l.append(int(t6.shape[0]))
                for dst, src in zip(pools, (pr, tg, e4, t6)):
                    if src.shape[0] > 0:
                        dst.append(src)
                vc, ec, tc = vc + int(pr.shape[0]), ec + int(e4.shape[0]), tc + int(t6.shape[0])
        if tc == 0 or ec == 0:
            return None
        lc = _dev(lc_l, gs.tc_int)
        rp_t = self._root_pairs(lc.reshape(len(envs), nr) > 0, _dev(envs, gs.tc_int))
        if rp_t.shape[0] == 0:
            return None
        ap, atg, ae, at6, tm_t = *(torch.cat(p, 0).contiguous() for p in pools), _dev(tmeta, gs.tc_int)
        if self._check_bvh is None:
            kw_b = dict(max_root_pairs=max(int(rp_t.shape[0]), 1), gap_combine=dbvh.REGION_GAP_COMBINE.MAX)
            nt_b = max(len(envs) * nr, 1)
            self._check_bvh = dbvh.RegionBVH(nt_b, max(tc, 1), max(4 * tc, 64), **kw_b, retire=self.retire)
        cb, tol, best_c = self._check_bvh, float(self.contact_info.intersection_tolerance[None]), _z((1,), gs.tc_int)
        cb.set_tree_spans(lc)
        cb.set_root_pairs(rp_t)
        while True:
            _kernel_staged_et(cb.dynamic, cb.config, ap, atg, ae, at6, tm_t, tol, best_c)
            if (code := int(best_c[0].item())) < 0x7FFFFFFF:
                ih, sub = code // 6, code % 6
                ev_i, ta, tri_a, tb, tri_b = (int(v) for v in qd_to_torch(cb.hits.hits_idx, copy=False)[ih].tolist())
                te, t_e, tt, t_t, ke = (ta, tri_a, tb, tri_b, sub) if sub < 3 else (tb, tri_b, ta, tri_a, sub - 3)
                return (ev_i, tmeta[te][3], int(at6[tmeta[te][2] + t_e, 3 + ke].item()), tmeta[tt][3], t_t)
            if not cb.grow_after_query():
                return None

    @qd.func(requires_top_level=True)
    def func_init_solve(self, d: qd.RuntimeTyped, hp: qd.Tensor, hn: qd.Tensor, errno: qd.Tensor):
        n, inf, nd, kd = qd.static((self._n_envs, self.contact_info, d.normal.pool.data, d.kappa.pool.data))
        pld, lp, ai, n_hp = qd.static((d.pos_lagged.pool.data, d.lagged_pairs, self._adhesion_info, self._n_halfplanes))
        if qd.static(self.contact_config.has_sticky_normals):
            for i_item in range(d.mutated_verts_schedule.total_items[()]):
                r, b, v = cow_s.func_resolve_work_item(i_item, d.mutated_verts_schedule)
                if r >= 0:
                    nd[_cb(d.normal, r, b, n) + v] = qd.Vector.zero(gs.qd_float, 4)
            for i_item in range(d.mutated_tris_schedule.total_items[()]):
                r, b, it = cow_s.func_resolve_work_item(i_item, d.mutated_tris_schedule)
                if r >= 0 and _cg(d.tri_geom, r, b, it, n)[1] > 0.5:
                    tri, ab, plb = _cg(d.tri_idx, r, b, it, n), _cb(d.normal, r, b, n), _cb(d.pos_lagged, r, b, n)
                    x1 = pld[plb + tri[0]]
                    nrm = (pld[plb + tri[1]] - x1).cross(pld[plb + tri[2]] - x1)
                    acc = qd.Vector([nrm[0], nrm[1], nrm[2], nrm.norm()], dt=gs.qd_float)
                    for k in qd.static(range(3)):
                        qd.atomic_add(nd[ab + tri[k]], acc)
        for i_item in range(d.mutated_verts_schedule.total_items[()]):
            r, b, v = cow_s.func_resolve_work_item(i_item, d.mutated_verts_schedule)
            if r >= 0:
                if qd.static(self.contact_config.has_sticky_normals):
                    idx = _cb(d.normal, r, b, n) + v
                    nv3 = func_vertex_normal(nd[idx][0:3], nd[idx][3], inf.normal_norm_ratio_min[None])
                    nd[idx] = qd.Vector([nv3[0], nv3[1], nv3[2], gs.qd_float(0.0)], dt=gs.qd_float)
                if qd.static(self.contact_config.has_halfplanes):
                    vm = _cg(d.vert_meta, r, b, v, n)
                    if vm[3] == FEM_PARTITION_IDX:
                        vg, xl = _cg(d.vert_geom, r, b, v, n), _cg(d.pos_lagged, r, b, v, n)
                        hpb, th, dh = _cb(d.halfplane_friction_force, r, b, n), vg[0], vg[1]
                        for ih in range(n_hp):
                            dist, ff = hn[ih, b].dot(xl - hp[ih, b]), gs.qd_float(0.0)
                            if not (dist > th):
                                qd.atomic_or(errno[b], int(NEWTON_ERROR_CODE.INVALID_INITIAL_STATE))
                            elif dist < th + dh:
                                res_h = inf.element_pairs.resistance[vm[0], inf.halfplanes_element_idx[ih]]
                                ff = func_barrier_normal_force(dist * dist, dh, th, res_h)
                            d.halfplane_friction_force.pool.data[hpb + v * n_hp + ih] = ff
                kb = _cb(d.kappa, r, b, n) + v
                kf = kd[kb]
                sc, cm_v = cs.func_relax_vertex_kappa(kf[0], qd.cast(kf[3], gs.qd_int), kf[1], inf)
                kd[kb] = qd.Vector([sc, inf.min_gap_unrecorded[None], kf[2], gs.qd_float(cm_v)])
        for _ in range(1):
            lp.n_pairs[0], lp.n_pairs[1] = 0, 0
        n_pt, n_ee, _fpt, _fee = _pair_counts(d)
        for i_p in range(n_pt + n_ee):
            is_ee, p = i_p >= n_pt, qd.Vector.zero(gs.qd_int, 5)
            if is_ee:
                p = d.pairs.ee_idx[i_p - n_pt]
            else:
                p = d.pairs.pt_idx[i_p]
            b = p[0]
            regs, verts, dh, th, _aw, res, _mu, _m, iea, ieb = _func_pair_params(p, d, inf, n, is_ee)
            x = _func_stencil_vec3(b, regs, verts, d.pos_lagged, n)
            is_pen, is_fr, fl, dsq = cs.func_is_lagged_pair_active(x, dh, th, inf, is_ee)
            if is_pen:
                qd.atomic_or(errno[b], int(NEWTON_ERROR_CODE.INVALID_INITIAL_STATE))
            if is_fr:
                nf = func_barrier_normal_force(dsq, dh, th, res)
                i_f = qd.atomic_add(lp.n_pairs[qd.select(is_ee, 1, 0)], 1)
                if is_ee:
                    if i_f < lp.ee_idx.shape[0]:
                        lp.ee_idx[i_f], lp.ee_flag[i_f], lp.ee_normal_force[i_f] = p, fl, nf
                elif i_f < lp.pt_idx.shape[0]:
                    lp.pt_idx[i_f], lp.pt_flag[i_f], lp.pt_normal_force[i_f] = p, fl, nf
                    if qd.static(self.contact_config.has_adhesion):
                        np_v = qd.Vector.zero(gs.qd_float, 3)
                        if qd.static(self.contact_config.has_sticky_normals):
                            np_v = _cg(d.normal, p[1], b, p[2], n)[0:3]
                        ak = func_cow_adhesion_key(b, p[1], p[2], p[3], p[4])
                        lp.pt_beta[i_f] = cm.func_lookup_adhesion_beta(ak, iea, ieb, x, np_v, d.adhesion.slots, ai)

    @qd.func(requires_top_level=True)
    def func_adapt_parameters(self, dyn: qd.RuntimeTyped, envs: NewtonEnvsState):
        n, inf, kd = qd.static((self._n_envs, self.contact_info, dyn.kappa.pool.data))
        for i_item in range(dyn.mutated_verts_schedule.total_items[()]):
            r, b, v = cow_s.func_resolve_work_item(i_item, dyn.mutated_verts_schedule)
            if r >= 0:
                kb = _cb(dyn.kappa, r, b, n) + v
                if envs.is_active[b]:
                    sc, grew = cs.func_adapt_vertex_kappa(kd[kb][0], kd[kb][2], inf)
                    if grew:
                        kd[kb][0], envs.is_energy_dirty[b] = sc, True
                kd[kb][2] = inf.min_gap_unrecorded[None]

    @qd.func(requires_top_level=True)
    def func_eval_energy(self, d: qd.RuntimeTyped, hp: qd.Tensor, hn: qd.Tensor, en: qd.Tensor, mask: qd.Tensor):
        BLOCK_DIM, n, ha = qd.static((256, self._n_envs, self.contact_config.has_adhesion))
        if qd.static(self.contact_config.has_halfplanes):
            ntv = d.mutated_verts_schedule.total_items[()]
            qd.loop_config(block_dim=BLOCK_DIM)
            for i_blk, tid in qd.ndrange((ntv + BLOCK_DIM - 1) // BLOCK_DIM, BLOCK_DIM):
                i_item, key, energy = i_blk * BLOCK_DIM + tid, gs.qd_int(-1), gs.qd_float(0.0)
                if i_item < ntv:
                    r, b, v = cow_s.func_resolve_work_item(i_item, d.mutated_verts_schedule)
                    ok = r >= 0 and mask[b] and not _cg(d.is_fixed, r, b, v, n)
                    if ok and _cg(d.vert_meta, r, b, v, n)[3] == FEM_PARTITION_IDX:
                        key = b
                        energy, _ghp, _hhp = self._func_hp_terms(r, b, v, d, hp, hn, False)
                func_add_by_key(key, energy, en)
        n_pt, n_ee, n_fpt, n_fee = _pair_counts(d)
        n_tot = n_pt + n_ee + n_fpt + n_fee
        qd.loop_config(block_dim=BLOCK_DIM)
        for i_blk, tid in qd.ndrange((n_tot + BLOCK_DIM - 1) // BLOCK_DIM, BLOCK_DIM):
            i_p, key, energy = i_blk * BLOCK_DIM + tid, gs.qd_int(-1), gs.qd_float(0.0)
            if i_p < n_tot:
                p, fl, nf, bt, ee, fr, _il = _func_decode_pair(i_p, n_pt, n_ee, n_fpt, d, ha)
                if mask[p[0]]:
                    key = p[0]
                    _r, _v, _f, _a, _g, energy, _gv, _hv = self._func_pair_terms(p, fl, nf, bt, d, False, ee, fr)
            func_add_by_key(key, energy, en)

    @qd.func
    def func_count_triplets_bound(self, dyn: qd.RuntimeTyped) -> int:
        n_pt, n_ee, n_fpt, n_fee = _pair_counts(dyn)
        b = 10 * (n_pt + n_ee + n_fpt + n_fee)
        return b + dyn.mutated_verts_schedule.total_items[()] if qd.static(self.contact_config.has_halfplanes) else b

    @qd.func(requires_top_level=True)
    def func_assemble_to_rows(self, t0: int, rows: NewtonRowsState, d: qd.RuntimeTyped, hp: qd.Tensor, hn: qd.Tensor):
        n, pb, gd, kd = qd.static((self._n_envs, d.proxy_blocks, d.gradient.pool.data, d.kappa.pool.data))
        for _ in range(1):
            pb.n_blocks[()], pb.n_fem_triplets[()] = 0, 0
        for i_item in range(d.mutated_verts_schedule.total_items[()]):
            r, b, v = cow_s.func_resolve_work_item(i_item, d.mutated_verts_schedule)
            if r >= 0:
                gidx = _cb(d.gradient, r, b, n) + v
                gd[gidx] = qd.Vector.zero(gs.qd_float, 3)
                if qd.static(self.contact_config.has_halfplanes):
                    if _cg(d.vert_meta, r, b, v, n)[3] == FEM_PARTITION_IDX and not _cg(d.is_fixed, r, b, v, n):
                        _eh, grad, hess = self._func_hp_terms(r, b, v, d, hp, hn, True)
                        gd[gidx], i_dof = grad, _cg(d.dof_idx, r, b, v, n)
                        if i_dof >= 0:
                            func_add_vec3(rows.gradient, i_dof, grad)
                            slot = t0 + qd.atomic_add(pb.n_fem_triplets[()], 1)
                            func_write_triplet(slot, i_dof, i_dof, hess, rows.matrix, is_symmetric=True)
        n_pt, n_ee, n_fpt, n_fee = _pair_counts(d)
        ha = qd.static(self.contact_config.has_adhesion)
        for i_p in range(n_pt + n_ee + n_fpt + n_fee):
            p, fl, nf, bt, ee, fr, il = _func_decode_pair(i_p, n_pt, n_ee, n_fpt, d, ha)
            b = p[0]
            regs, verts, flag, act, gap, _ep, grad, hess = self._func_pair_terms(p, fl, nf, bt, d, True, ee, fr)
            if not fr:
                fv = qd.select(act, flag, 0)
                if ee:
                    d.pairs.ee_flag[il] = fv
                else:
                    d.pairs.pt_flag[il] = fv
                if act:
                    for k in qd.static(range(4)):
                        idx = _cb(d.kappa, regs[k], b, n) + verts[k]
                        qd.atomic_min(kd[idx][1], gap)
                        qd.atomic_min(kd[idx][2], gap)
            if fr or act:
                parts, fixed = qd.Vector.zero(gs.qd_int, 4), qd.Vector.zero(gs.qd_int, 4)
                dofs = qd.Vector.zero(gs.qd_int, 4)
                for k in qd.static(range(4)):
                    rk, vk = regs[k], verts[k]
                    pk, fk = _cg(d.vert_meta, rk, b, vk, n)[3], _cg(d.is_fixed, rk, b, vk, n)
                    dk = _cg(d.dof_idx, rk, b, vk, n)
                    parts[k], fixed[k], dofs[k], gk = pk, qd.select(fk, 1, 0), dk, grad[3 * k : 3 * k + 3]
                    qd.atomic_add(gd[_cb(d.gradient, rk, b, n) + vk], gk)
                    if pk == FEM_PARTITION_IDX and not fk and dk >= 0:
                        func_add_vec3(rows.gradient, dk, gk)
                for i in qd.static(range(4)):
                    for j in qd.static(range(i, 4)):
                        blk, pi, pj = hess[3 * i : 3 * i + 3, 3 * j : 3 * j + 3], parts[i], parts[j]
                        if pi == FEM_PARTITION_IDX and pj == FEM_PARTITION_IDX:
                            if fixed[i] == 0 and fixed[j] == 0 and dofs[i] >= 0 and dofs[j] >= 0:
                                slot = t0 + qd.atomic_add(pb.n_fem_triplets[()], 1)
                                func_write_triplet(slot, dofs[i], dofs[j], blk, rows.matrix, is_symmetric=True)
                        elif not ((pi == 0 and fixed[i] != 0) or (pj == 0 and fixed[j] != 0)):
                            ra, va, rb, vb, bout = regs[i], verts[i], regs[j], verts[j], blk
                            if (pi == 1 and pj == 0) or (pi == 1 and pj == 1 and va > vb):
                                ra, va, rb, vb, bout = regs[j], verts[j], regs[i], verts[i], blk.transpose()
                            ipb = qd.atomic_add(pb.n_blocks[()], 1)
                            if ipb < pb.entry_idx.shape[0]:
                                pb.entry_idx[ipb], pb.block[ipb] = qd.Vector([b, ra, va, rb, vb], dt=gs.qd_int), bout

    @qd.func(requires_top_level=True)
    def func_filter_step(self, d: qd.RuntimeTyped, hp: qd.Tensor, hn: qd.Tensor, mask: qd.Tensor, amax: qd.Tensor):
        n, inf = qd.static((self._n_envs, self.contact_info))
        if qd.static(self.contact_config.has_halfplanes):
            n_hp = qd.static(self._n_halfplanes)
            for i_item in range(d.mutated_verts_schedule.total_items[()]):
                r, b, v = cow_s.func_resolve_work_item(i_item, d.mutated_verts_schedule)
                if r >= 0 and mask[b] and _cg(d.vert_meta, r, b, v, n)[3] == FEM_PARTITION_IDX:
                    x, dp, vg = _cg(d.pos, r, b, v, n), _cg(d.displacement, r, b, v, n), _cg(d.vert_geom, r, b, v, n)
                    for ih in range(n_hp):
                        hpi, hni = hp[ih, b], hn[ih, b]
                        if func_is_point_halfplane_in_reach(x, x + dp, hpi, hni, 0.0, vg[0] + vg[1]):
                            toi, is_b = func_point_halfplane_ccd(x, dp, hpi, hni, inf.ccd_eta[None], vg[0])
                            if is_b and qd_isfinite(toi) and toi < 1.0:
                                qd.atomic_min(amax[b], toi)
        n_pt, n_ee, _fpt, _fee = _pair_counts(d)
        has_sc = qd.static(self.contact_config.has_screw_paths)
        for i_kind in qd.static(range(2)):
            is_ee, N_A = qd.static((i_kind == 1, 2 if i_kind == 1 else 1))
            for i_p in range(qd.select(qd.static(is_ee), n_ee, n_pt)):
                p = d.pairs.ee_idx[i_p] if qd.static(is_ee) else d.pairs.pt_idx[i_p]
                b = p[0]
                if mask[b]:
                    regs, verts, _dh, th, _aw, _r, _mu, _m, _ia, _ib = _func_pair_params(p, d, inf, n, is_ee)
                    x = _func_stencil_vec3(b, regs, verts, d.pos, n)
                    dp = _func_stencil_vec3(b, regs, verts, d.displacement, n)
                    is_sa, is_sb, z3 = False, False, qd.Vector.zero(gs.qd_float, 3)
                    sc_a, sc_b = qd.Matrix.rows([x[0, :], dp[0, :], z3]), qd.Matrix.rows([x[N_A, :], dp[N_A, :], z3])
                    if qd.static(has_sc):
                        ra, va, rb, vb = regs[0], verts[0], regs[N_A], verts[N_A]
                        is_sa = _cg(d.vert_meta, ra, b, va, n)[3] == PROXY_PARTITION_IDX
                        is_sb = _cg(d.vert_meta, rb, b, vb, n)[3] == PROXY_PARTITION_IDX
                        if is_sa:
                            sc_a = _cg(d.screw_paths, ra, b, va, n)
                        if is_sb:
                            sc_b = _cg(d.screw_paths, rb, b, vb, n)
                    qd.atomic_min(amax[b], cs.func_stencil_ccd(x, dp, th, is_sa, sc_a, is_sb, sc_b, inf, has_sc, is_ee))

    @qd.func(requires_top_level=True)
    def func_evolve_adhesion(self, dyn: qd.RuntimeTyped, envs: NewtonEnvsState, errno: qd.Tensor):
        if qd.static(self.contact_config.has_adhesion):
            self.adhesion_state.func_evolve(dyn, self.contact_info, self._n_envs, errno)


@qd.kernel(graph=True)
def _kernel_cow_contact_search_unswept(d: qd.RuntimeTyped, st: qd.Tensor, t: qd.template()):
    t.func_search(d, st, False)


@qd.kernel(graph=True)
def _kernel_cow_contact_search_swept(d: qd.RuntimeTyped, st: qd.Tensor, t: qd.template()):
    t.func_search(d, st, True)


def kernel_cow_contact_search(d: qd.RuntimeTyped, st: qd.Tensor, t, is_swept: bool) -> None:
    (_kernel_cow_contact_search_swept if is_swept else _kernel_cow_contact_search_unswept)(d, st, t)


@qd.kernel(graph=True)
def kernel_cow_find_intersections(d: qd.RuntimeTyped, hits: dbvh.RegionBVHHits, t: qd.template()):
    t.func_find_intersections(d, hits)


@qd.kernel(graph=True)
def kernel_cow_evolve(d: qd.RuntimeTyped, envs: NewtonEnvsState, err: qd.Tensor, t: qd.template()):
    t.func_evolve_adhesion(d, envs, err)


@qd.kernel(graph=True)
def _kernel_staged_et(
    bvh: qd.RuntimeTyped,
    cfg: qd.template(),
    pos: qd.types.ndarray(),
    tags: qd.types.ndarray(),
    edg: qd.types.ndarray(),
    tri6: qd.types.ndarray(),
    tm: qd.types.ndarray(),
    tol: float,
    best_c: qd.types.ndarray(),
):
    for il in range(tri6.shape[0]):
        it = bvh.leaves.tree_idx[il]
        if it >= 0:
            vo = tm[it, 0]
            lo, hi = dbvh.func_dop_empty()
            for k in qd.static(range(3)):
                lo, hi = dbvh.func_dop_add_point(lo, hi, _v3(pos, vo + tri6[il, k]))
            t0, t1, t2 = tags[vo + tri6[il, 0]], tags[vo + tri6[il, 1]], tags[vo + tri6[il, 2]]
            bvh.leaves.lower[il], bvh.leaves.upper[il], bvh.leaves.gap[il] = lo, hi, tol
            bvh.leaves.tag[il] = qd.select(t0 > 0 and t0 == t1 and t0 == t2, t0, 0)
    dbvh.func_build_region_bvh(bvh, cfg, bvh.spans.root, 0, True)
    dbvh.func_query_region_bvh(bvh, cfg, True)
    for _ in range(1):
        best_c[0] = 0x7FFFFFFF
    for ih in range(qd.min(bvh.hits.n_hits[()], bvh.hits.hits_idx.shape[0])):
        h = bvh.hits.hits_idx[ih]
        ta, tri_a, tb, tri_b = h[1], h[2], h[3], h[4]
        if not (ta == tb and tri_a == tri_b):
            for side in qd.static(range(2)):
                s0 = qd.static(side == 0)
                ite, itt = qd.select(s0, ta, tb), qd.select(s0, tb, ta)
                te_tri, it = qd.select(s0, tri_a, tri_b), qd.select(s0, tri_b, tri_a)
                for ke in qd.static(range(3)):
                    ie = tri6[tm[ite, 2] + te_tri, 3 + ke]
                    if ie >= 0:
                        ei, ti = tm[ite, 1] + ie, tm[itt, 2] + it
                        ev0, ev1, tv0, tv1, tv2 = edg[ei, 0], edg[ei, 1], tri6[ti, 0], tri6[ti, 1], tri6[ti, 2]
                        sh, veo, vto = _et_shared(ev0, ev1, tv0, tv1, tv2), tm[ite, 0], tm[itt, 0]
                        if not (ite == itt and sh) and not (tags[veo + ev0] > 0 and tags[veo + ev0] == tags[vto + tv0]):
                            a0, a1, a2 = _v3(pos, vto + tv0), _v3(pos, vto + tv1), _v3(pos, vto + tv2)
                            e0, e1 = _v3(pos, veo + ev0), _v3(pos, veo + ev1)
                            if func_is_edge_triangle_intersecting(a0, a1, a2, e0, e1, tol):
                                qd.atomic_min(best_c[0], ih * 6 + qd.static(3 * side) + ke)
