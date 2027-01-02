"""Region-aware copy-on-write (CoW) releasable cohesive contact (RCC) adhesion table and topology migration.

Replicates RCCAdhesiveContactModel with collision-free 2 x int64 region-local keys so per-pair adhesion intensity
beta survives arbitrary per-environment vertex and triangle renumbering across batched retopology.

Key layout (both halves strictly non-negative for live entries; negative values in `key_a` are sentinels):
    key_a = (env << 40) | (r_p << 28) | local_v     (23-bit env, 12-bit region, 28-bit local vertex)
    key_b = (r_t << 32) | local_t                   (31-bit region, 32-bit local triangle)
"""

from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass

import torch

import quadrants as qd

import genesis as gs
from genesis.utils.data import ConfigItem, Data, DataItem, DataKind, Size, field, iter_data, iter_state_arrays
from genesis.utils.misc import qd_destroy_data, qd_from_torch, qd_isfinite, qd_to_torch
from gs_ipc.contact import ContactPair
from gs_ipc.ipc.adhesion import (
    func_adhesion_beta_rate,
    func_adhesion_normal_energy,
    func_adhesion_normal_gradient_hessian,
    func_adhesion_tangential_energy,
    func_adhesion_tangential_gradient_hessian,
    func_is_sticky_side,
)
from gs_ipc.ipc.barrier import func_barrier
from gs_ipc.ipc.distance import func_point_triangle_distance_flag, func_point_triangle_flagged_distance_sq
from gs_ipc.numerics.newton import NEWTON_ERROR_CODE
from gs_ipc.topo.storage import func_cow_slot
from gs_ipc.topo.transform import ValidatedTransform

from .contact_model import (
    ADHESION_TTL,
    INIT_ADHESION_SLOTS_PER_ENV,
    AdhesionElementPairsInfo,
    AdhesionInfo,
    AdhesionSlots,
    func_flagged_friction_frame,
)
from .contact_system import CONTACT_ELEMENTS

COW_ADHESION_SLOTS = Size("cow_adhesion_slots")

EMPTY_KEY = -1
TOMBSTONE_KEY = -2

# Bit layout of the 2 x int64 composite key
KEY_A_ENV_SHIFT = 40
KEY_A_REGION_SHIFT = 28
KEY_A_REGION_MASK = 0xFFF
KEY_A_VERT_MASK = 0xFFFFFFF
KEY_B_REGION_SHIFT = 32
KEY_B_TRI_MASK = 0xFFFFFFFF

MAX_ADHESION_ENVS = 1 << 23
MAX_ADHESION_REGIONS = 1 << 12
MAX_ADHESION_LOCAL_VERTS = 1 << 28
MAX_ADHESION_TRI_REGIONS = 1 << 31
MAX_ADHESION_LOCAL_TRIS = 1 << 32


def _as_device_tensor(val: torch.Tensor | int | Sequence, dtype: torch.dtype) -> torch.Tensor:
    """Convert `val` to a contiguous non-inference `torch.Tensor` on `gs.device` with `dtype`."""
    with torch.inference_mode(False), torch.no_grad():
        if isinstance(val, torch.Tensor):
            if val.is_inference():
                out = torch.empty(val.shape, dtype=dtype, device=gs.device)
                out.copy_(val)
                return out
            return val.to(device=gs.device, dtype=dtype).contiguous()
        return torch.as_tensor(val, dtype=dtype, device=gs.device).contiguous()


def validate_cow_adhesion_key_a_bounds(
    env: torch.Tensor | int, r_p: torch.Tensor | int, local_v: torch.Tensor | int
) -> None:
    """Validate `(env, r_p, local_v)` fit within the non-negative bit budget of `key_a`."""
    with torch.inference_mode(False), torch.no_grad():
        env_t = _as_device_tensor(env, torch.int64)
        rp_t = _as_device_tensor(r_p, torch.int64)
        v_t = _as_device_tensor(local_v, torch.int64)
        if bool(((env_t < 0) | (env_t >= MAX_ADHESION_ENVS)).any().item()):
            raise ValueError(f"Adhesion env index out of bit budget [0, {MAX_ADHESION_ENVS}).")
        if bool(((rp_t < 0) | (rp_t >= MAX_ADHESION_REGIONS)).any().item()):
            raise ValueError(f"Adhesion point region index out of bit budget [0, {MAX_ADHESION_REGIONS}).")
        if bool(((v_t < 0) | (v_t >= MAX_ADHESION_LOCAL_VERTS)).any().item()):
            raise ValueError(f"Adhesion local vertex index out of bit budget [0, {MAX_ADHESION_LOCAL_VERTS}).")


def validate_cow_adhesion_key_b_bounds(r_t: torch.Tensor | int, local_t: torch.Tensor | int) -> None:
    """Validate `(r_t, local_t)` fit within the non-negative bit budget of `key_b`."""
    with torch.inference_mode(False), torch.no_grad():
        rt_t = _as_device_tensor(r_t, torch.int64)
        t_t = _as_device_tensor(local_t, torch.int64)
        if bool(((rt_t < 0) | (rt_t >= MAX_ADHESION_TRI_REGIONS)).any().item()):
            raise ValueError(f"Adhesion triangle region index out of bit budget [0, {MAX_ADHESION_TRI_REGIONS}).")
        if bool(((t_t < 0) | (t_t >= MAX_ADHESION_LOCAL_TRIS)).any().item()):
            raise ValueError(f"Adhesion local triangle index out of bit budget [0, {MAX_ADHESION_LOCAL_TRIS}).")


class CowAdhesionInfo(Data, kind=DataKind.CONSTANT):
    """Constant adhesion parameters of the element pairs and scalar constants of the CoW adhesion table."""

    ttl: qd.Tensor = field(int, shape=())
    sticky_alignment_min: qd.Tensor = field(float, shape=())
    element_pairs: AdhesionElementPairsInfo


class CowAdhesionSlots(Data, kind=DataKind.SCRATCH, shape=(COW_ADHESION_SLOTS,)):
    """Open-addressing table of region-local PT adhesion intensities keyed by `(key_a, key_b)`.

    Free slots hold `EMPTY_KEY = -1` in both `key_a` and `key_b`; expired slots hold `TOMBSTONE_KEY = -2` in `key_a`
    and `EMPTY_KEY = -1` in `key_b`. Keeping `key_b == -1` on every free and expired slot guarantees that concurrent
    claims of distinct keys sharing `key_a` never falsely match before `key_b` is written.
    """

    key_a: qd.Tensor = field(qd.i64, ndarray=True)
    key_b: qd.Tensor = field(qd.i64, ndarray=True)
    beta: qd.Tensor = field(float, ndarray=True)
    ttl: qd.Tensor = field(int, ndarray=True)


class CowAdhesionStatus(Data, kind=DataKind.SCRATCH, shape=()):
    """Slot usage counts and overflow flag of a CoW adhesion table (ndarray-backed for transactional swaps)."""

    n_used: qd.Tensor = field(int, ndarray=True)
    n_live: qd.Tensor = field(int, ndarray=True)
    is_overflow: qd.Tensor = field(bool, ndarray=True)


@dataclass(frozen=True)
class CowAdhesionDynamic:
    """Dynamically grown or transactionally swapped CoW adhesion buffers passed as `qd.RuntimeTyped`."""

    slots: CowAdhesionSlots
    status: CowAdhesionStatus


# ------------------------------------------------------------------------------------
# ------------------------------ key packing & hashing -------------------------------
# ------------------------------------------------------------------------------------


def pack_cow_adhesion_key_a(
    env: torch.Tensor | int, r_p: torch.Tensor | int, local_v: torch.Tensor | int
) -> torch.Tensor:
    """Pack `(env, r_p, local_v)` into a non-negative 64-bit integer `key_a` tensor on `gs.device`."""
    validate_cow_adhesion_key_a_bounds(env, r_p, local_v)
    with torch.inference_mode(False), torch.no_grad():
        env_t = _as_device_tensor(env, torch.int64)
        rp_t = _as_device_tensor(r_p, torch.int64)
        v_t = _as_device_tensor(local_v, torch.int64)
        return (env_t << KEY_A_ENV_SHIFT) | (rp_t << KEY_A_REGION_SHIFT) | v_t


def pack_cow_adhesion_key_b(r_t: torch.Tensor | int, local_t: torch.Tensor | int) -> torch.Tensor:
    """Pack `(r_t, local_t)` into a non-negative 64-bit integer `key_b` tensor on `gs.device`."""
    validate_cow_adhesion_key_b_bounds(r_t, local_t)
    with torch.inference_mode(False), torch.no_grad():
        rt_t = _as_device_tensor(r_t, torch.int64)
        t_t = _as_device_tensor(local_t, torch.int64)
        return (rt_t << KEY_B_REGION_SHIFT) | t_t


def unpack_cow_adhesion_keys(
    key_a: torch.Tensor, key_b: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Decode `(key_a, key_b)` tensors on `gs.device` into `(env, r_p, local_v, r_t, local_t)` int64 tensors."""
    with torch.inference_mode(False), torch.no_grad():
        ka = _as_device_tensor(key_a, torch.int64)
        kb = _as_device_tensor(key_b, torch.int64)
        env = ka >> KEY_A_ENV_SHIFT
        r_p = (ka >> KEY_A_REGION_SHIFT) & KEY_A_REGION_MASK
        local_v = ka & KEY_A_VERT_MASK
        r_t = kb >> KEY_B_REGION_SHIFT
        local_t = kb & KEY_B_TRI_MASK
        return env, r_p, local_v, r_t, local_t


@qd.func
def _func_cow_begin(cow_dyn: qd.RuntimeTyped, i_r: int, i_b: int, n_envs: int) -> int:
    """Return the first item index in the pool of region `i_r` in environment `i_b`."""
    return cow_dyn.ranges.begin[func_cow_slot(i_r, i_b, n_envs)]


@qd.func
def func_cow_adhesion_key_a(i_b: int, i_r_p: int, i_v_p: int) -> qd.i64:
    """Pack `(env, r_p, local_v)` into the first 64-bit key half."""
    return (
        (qd.cast(i_b, qd.i64) << qd.i64(KEY_A_ENV_SHIFT))
        | (qd.cast(i_r_p, qd.i64) << qd.i64(KEY_A_REGION_SHIFT))
        | qd.cast(i_v_p, qd.i64)
    )


@qd.func
def func_cow_adhesion_key_b(i_r_t: int, i_t: int) -> qd.i64:
    """Pack `(r_t, local_t)` into the second 64-bit key half."""
    return (qd.cast(i_r_t, qd.i64) << qd.i64(KEY_B_REGION_SHIFT)) | qd.cast(i_t, qd.i64)


@qd.func
def func_cow_adhesion_key_env(key_a: qd.i64) -> int:
    """Decode the environment index from `key_a`."""
    return qd.cast(key_a >> qd.i64(KEY_A_ENV_SHIFT), gs.qd_int)


@qd.func
def func_cow_adhesion_hash(key_a: qd.i64, key_b: qd.i64, mask: int) -> int:
    """Mix `(key_a, key_b)` into a table slot index in `[0, mask]` using a splitmix64 finalizer."""
    h = qd.cast(key_a, qd.u64) * qd.u64(0x9E3779B97F4A7C15)
    h = h ^ (qd.cast(key_b, qd.u64) * qd.u64(0xBF58476D1CE4E5B9))
    h = h ^ (h >> qd.u64(30))
    h = h * qd.u64(0x94D049BB133111EB)
    h = h ^ (h >> qd.u64(31))
    return qd.cast(h & qd.cast(mask, qd.u64), gs.qd_int)


@qd.func
def func_find_cow_adhesion_slot(key_a: qd.i64, key_b: qd.i64, adhesion_slots: CowAdhesionSlots) -> int:
    """Return the slot of `(key_a, key_b)` in the CoW adhesion table, or -1 when absent."""
    EMPTY = qd.static(EMPTY_KEY)
    capacity = adhesion_slots.key_a.shape[0]
    mask = capacity - 1
    i_slot = func_cow_adhesion_hash(key_a, key_b, mask)
    i_found = -1
    for _ in range(capacity):
        slot_key_a = qd.atomic_add(adhesion_slots.key_a[i_slot], qd.i64(0))
        if slot_key_a == key_a:
            slot_key_b = qd.atomic_add(adhesion_slots.key_b[i_slot], qd.i64(0))
            if slot_key_b == key_b:
                i_found = i_slot
                break
        if slot_key_a == EMPTY:
            break
        i_slot = (i_slot + 1) & mask
    return i_found


@qd.func
def func_claim_cow_adhesion_slot(
    key_a: qd.i64, key_b: qd.i64, adhesion_slots: CowAdhesionSlots, adhesion_status: CowAdhesionStatus
) -> int:
    """Return the slot of `(key_a, key_b)`, claiming a free or expired slot when absent, or -1 when full.

    All keys claimed concurrently in one pass must be distinct. Free and expired slots keep `key_b == EMPTY_KEY`
    (published and read atomically), so a concurrent probe for a different `key_b` sharing `key_a` never observes
    a non-atomic half-written slot and never spin-waits.
    """
    EMPTY = qd.static(EMPTY_KEY)
    TOMBSTONE = qd.static(TOMBSTONE_KEY)
    capacity = adhesion_slots.key_a.shape[0]
    mask = capacity - 1
    i_found = -1
    is_full = False
    for _attempt in range(capacity):
        i_slot = func_cow_adhesion_hash(key_a, key_b, mask)
        i_tombstone = -1
        i_empty = -1
        for _probe in range(capacity):
            slot_key_a = qd.atomic_add(adhesion_slots.key_a[i_slot], qd.i64(0))
            if slot_key_a == EMPTY:
                i_empty = i_slot
                break
            if slot_key_a == key_a:
                slot_key_b = qd.atomic_add(adhesion_slots.key_b[i_slot], qd.i64(0))
                if slot_key_b == key_b:
                    i_found = i_slot
                    break
            if slot_key_a == TOMBSTONE and i_tombstone < 0:
                i_tombstone = i_slot
            i_slot = (i_slot + 1) & mask
        if i_found < 0:
            i_claim = qd.select(i_tombstone >= 0, i_tombstone, i_empty)
            is_full = i_claim < 0
            if not is_full:
                key_free = qd.cast(qd.select(i_tombstone >= 0, TOMBSTONE, EMPTY), qd.i64)
                if qd.atomic_cas(adhesion_slots.key_a[i_claim], key_free, key_a) == key_free:
                    qd.atomic_cas(adhesion_slots.key_b[i_claim], qd.i64(EMPTY), key_b)
                    adhesion_slots.beta[i_claim] = 0.0
                    adhesion_slots.ttl[i_claim] = 0
                    i_found = i_claim
                    qd.atomic_add(adhesion_status.n_live[()], 1)
                    if i_tombstone < 0:
                        if qd.atomic_add(adhesion_status.n_used[()], 1) >= capacity // 2:
                            adhesion_status.is_overflow[()] = True
        if i_found >= 0 or is_full:
            break
    if i_found < 0:
        adhesion_status.is_overflow[()] = True
    return i_found


# ------------------------------------------------------------------------------------
# ---------------------------------- table kernels -----------------------------------
# ------------------------------------------------------------------------------------


@qd.kernel
def kernel_init_cow_adhesion_slots(adhesion_slots: CowAdhesionSlots, adhesion_status: CowAdhesionStatus):
    """Clear every slot and counter of a CoW adhesion table."""
    EMPTY = qd.static(EMPTY_KEY)
    for i_slot in range(adhesion_slots.key_a.shape[0]):
        adhesion_slots.key_a[i_slot] = EMPTY
        adhesion_slots.key_b[i_slot] = EMPTY
        adhesion_slots.beta[i_slot] = 0.0
        adhesion_slots.ttl[i_slot] = 0
    for _ in range(1):
        adhesion_status.n_used[()] = 0
        adhesion_status.n_live[()] = 0
        adhesion_status.is_overflow[()] = False


@qd.kernel
def kernel_rehash_cow_adhesion_slots(
    keys_a_from: qd.types.ndarray(),
    keys_b_from: qd.types.ndarray(),
    betas_from: qd.types.ndarray(),
    ttls_from: qd.types.ndarray(),
    adhesion_slots: CowAdhesionSlots,
    adhesion_status: CowAdhesionStatus,
):
    """Insert every live entry from `(keys_a_from, keys_b_from, betas_from, ttls_from)` into an empty table."""
    EMPTY = qd.static(EMPTY_KEY)
    for i_slot in range(adhesion_slots.key_a.shape[0]):
        adhesion_slots.key_a[i_slot] = EMPTY
        adhesion_slots.key_b[i_slot] = EMPTY
        adhesion_slots.beta[i_slot] = 0.0
        adhesion_slots.ttl[i_slot] = 0
    for _ in range(1):
        adhesion_status.n_used[()] = 0
        adhesion_status.n_live[()] = 0
        adhesion_status.is_overflow[()] = False
    for i_from in range(keys_a_from.shape[0]):
        key_a = keys_a_from[i_from]
        if key_a >= 0:
            key_b = keys_b_from[i_from]
            i_slot = func_claim_cow_adhesion_slot(key_a, key_b, adhesion_slots, adhesion_status)
            if i_slot >= 0:
                adhesion_slots.beta[i_slot] = betas_from[i_from]
                adhesion_slots.ttl[i_slot] = ttls_from[i_from]


@qd.kernel
def kernel_clear_cow_adhesion_envs(
    envs_mask: qd.types.ndarray(),
    adhesion_slots: CowAdhesionSlots,
    adhesion_status: CowAdhesionStatus,
):
    """Expire every adhesion entry belonging to an environment selected by `envs_mask`.

    When no live entry remains, every expired slot is cleared back to EMPTY_KEY as well.
    """
    EMPTY = qd.static(EMPTY_KEY)
    TOMBSTONE = qd.static(TOMBSTONE_KEY)
    for i_slot in range(adhesion_slots.key_a.shape[0]):
        key_a = adhesion_slots.key_a[i_slot]
        if key_a >= 0:
            i_b = func_cow_adhesion_key_env(key_a)
            if envs_mask[i_b]:
                adhesion_slots.key_a[i_slot] = TOMBSTONE
                adhesion_slots.key_b[i_slot] = EMPTY
                qd.atomic_sub(adhesion_status.n_live[()], 1)
    for i_slot in range(adhesion_slots.key_a.shape[0]):
        if adhesion_status.n_live[()] == 0:
            adhesion_slots.key_a[i_slot] = EMPTY
            adhesion_slots.key_b[i_slot] = EMPTY
    for _ in range(1):
        if adhesion_status.n_live[()] == 0:
            adhesion_status.n_used[()] = 0


# ------------------------------------------------------------------------------------
# ------------------------------- host & device model --------------------------------
# ------------------------------------------------------------------------------------


def _next_pow2(capacity: int) -> int:
    capacity = max(int(capacity), 2)
    return 1 << (capacity - 1).bit_length()


def _build_reverse_dominant_csr(dom: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build reverse dominant-parent CSR `(child_begin, child_count, child_ids)` on `gs.device`."""
    with torch.inference_mode(False), torch.no_grad():
        n_new = int(dom.shape[0])
        if n_new == 0:
            empty = torch.empty((0,), dtype=torch.int64, device=gs.device)
            return empty, empty.clone(), empty.clone()
        dom_i64 = _as_device_tensor(dom, torch.int64)
        max_old = int(dom_i64.max().item()) + 1
        child_ids = torch.argsort(dom_i64, stable=True)
        child_count = torch.bincount(dom_i64, minlength=max_old).to(dtype=torch.int64)
        child_begin = torch.cumsum(child_count, dim=0, dtype=torch.int64) - child_count
        return child_begin, child_count, child_ids


def _empty_entries() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return empty `(key_a, key_b, beta, ttl)` tensors on `gs.device`."""
    with torch.inference_mode(False), torch.no_grad():
        return (
            torch.empty((0,), dtype=torch.int64, device=gs.device),
            torch.empty((0,), dtype=torch.int64, device=gs.device),
            torch.empty((0,), dtype=gs.tc_float, device=gs.device),
            torch.empty((0,), dtype=gs.tc_int, device=gs.device),
        )


def extract_clean_entries(
    env_idx: int | Sequence[int] | torch.Tensor,
    clean_slots: AdhesionSlots,
    clean_info: AdhesionInfo,
    region_of_global_vert_t: torch.Tensor,
    local_vert_of_global_t: torch.Tensor,
    region_of_global_tri_t: torch.Tensor,
    local_tri_of_global_t: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Extract live clean-table adhesion entries for `env_idx` translated into region-local `(key_a, key_b)`.

    All index map inputs and returned `(key_a, key_b, beta, ttl)` tensors reside on `gs.device`.
    """
    with torch.inference_mode(False), torch.no_grad():
        if isinstance(env_idx, int):
            envs_t = torch.tensor([env_idx], dtype=torch.int64, device=gs.device)
        elif isinstance(env_idx, torch.Tensor):
            envs_t = _as_device_tensor(env_idx, torch.int64).reshape(-1)
        else:
            envs_t = torch.tensor([int(e) for e in env_idx], dtype=torch.int64, device=gs.device)

        if envs_t.numel() == 0:
            return _empty_entries()

        keys = qd_to_torch(clean_slots.key, copy=False)
        betas = qd_to_torch(clean_slots.beta, copy=False)
        ttls = qd_to_torch(clean_slots.ttl, copy=False)
        live = keys >= 0
        if not bool(live.any().item()):
            return _empty_entries()

        keys_live = keys[live].to(dtype=torch.int64)
        betas_live = betas[live].to(dtype=gs.tc_float)
        ttls_live = ttls[live].to(dtype=gs.tc_int)

        n_vertices = int(clean_info.n_vertices[None])
        n_triangles = int(clean_info.n_triangles[None])
        stride = n_vertices * n_triangles
        if stride <= 0:
            return _empty_entries()

        envs_live = torch.div(keys_live, stride, rounding_mode="floor")
        if envs_t.numel() == 1:
            selected = envs_live == envs_t[0]
        else:
            selected = torch.isin(envs_live, envs_t)
        if not bool(selected.any().item()):
            return _empty_entries()

        keys_sel = keys_live[selected]
        envs_sel = envs_live[selected]
        rem = keys_sel - envs_sel * stride
        global_v = torch.div(rem, n_triangles, rounding_mode="floor")
        global_t = rem - global_v * n_triangles

        reg_v_t = _as_device_tensor(region_of_global_vert_t, torch.int64)
        loc_v_t = _as_device_tensor(local_vert_of_global_t, torch.int64)
        reg_t_t = _as_device_tensor(region_of_global_tri_t, torch.int64)
        loc_t_t = _as_device_tensor(local_tri_of_global_t, torch.int64)

        r_p = reg_v_t[global_v]
        local_v = loc_v_t[global_v]
        r_t = reg_t_t[global_t]
        local_t = loc_t_t[global_t]

        key_a = pack_cow_adhesion_key_a(envs_sel, r_p, local_v)
        key_b = pack_cow_adhesion_key_b(r_t, local_t)
        return key_a, key_b, betas_live[selected].contiguous(), ttls_live[selected].contiguous()


class _AdhesionTableCache:
    """Host-only container for standby and staged adhesion tables.

    Kept outside `@qd.data_oriented` instance attributes because Quadrants requires any dataclass attribute discovered
    on a `@qd.data_oriented` argument to remain a dataclass across kernel launches.
    """

    def __init__(self) -> None:
        self.standby_slots: CowAdhesionSlots | None = None
        self.standby_status: CowAdhesionStatus | None = None
        self.staged_slots: CowAdhesionSlots | None = None
        self.staged_status: CowAdhesionStatus | None = None
        self.stage_uses_standby: bool = False


@qd.data_oriented
class CowAdhesionModel:
    """Region-aware RCC adhesion model for mutated environments with transactional topology migration.

    Parameters
    ----------
    n_envs : int
        Number of environments in the scene.
    element_pairs : tuple[tuple[ContactPair, ...], ...]
        Resolved contact pairs from `ContactTabular.resolve()`.
    init_capacity : int | None, optional
        Initial hash-table slot capacity (rounded up to a power of two >= 2). Defaults to
        `INIT_ADHESION_SLOTS_PER_ENV * max(n_envs, 1)`.
    ttl : int, optional
        Number of substeps an inactive adhesive pair retains its intensity. Defaults to `ADHESION_TTL`.
    sticky_alignment_min : float, optional
        Minimum sine alignment for determining a vertex's engaged face. Defaults to 0.1.
    retire : Callable[[Data], None] | None, optional
        Optional callback retiring replaced dynamic `Data` structs.
    """

    def __init__(
        self,
        n_envs: int,
        element_pairs: tuple[tuple[ContactPair, ...], ...],
        *,
        init_capacity: int | None = None,
        ttl: int = ADHESION_TTL,
        sticky_alignment_min: float = 0.1,
        retire: Callable[[Data], None] | None = None,
    ) -> None:
        if not (0 <= n_envs <= MAX_ADHESION_ENVS):
            raise ValueError(f"Adhesion n_envs={n_envs} exceeds bit budget [0, {MAX_ADHESION_ENVS}].")
        self._n_envs = n_envs
        # FIXME: quadrants#1074 - keep retired Data structs alive with freed arrays until destroy()
        self._retired: list[Data] = []
        self._retire = self._retire_own if retire is None else retire

        n_elements = len(element_pairs)
        self.adhesion_info = CowAdhesionInfo(
            sizes={CONTACT_ELEMENTS: n_elements},
            values={"ttl": ttl, "sticky_alignment_min": sticky_alignment_min},
        )
        adhesions = [[pair.adhesion for pair in row] for row in element_pairs]
        params_rows: list[list[tuple[float, ...]]] = []
        sticky_rows: list[list[int]] = []
        enabled_rows: list[list[bool]] = []
        for row in adhesions:
            p_row: list[tuple[float, ...]] = []
            s_row: list[int] = []
            e_row: list[bool] = []
            for adhesion in row:
                if adhesion is not None:
                    p_row.append(
                        (
                            float(adhesion.Cn),
                            float(adhesion.Ct),
                            float(adhesion.W),
                            float(adhesion.eta),
                            float(adhesion.bonding_rate),
                            float(adhesion.p0),
                            float(adhesion.beta0),
                            float(adhesion.rest_gap_ratio),
                        )
                    )
                    s_row.append(int(adhesion.sticky_mask))
                    e_row.append(True)
                else:
                    p_row.append((0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0))
                    s_row.append(0xF)
                    e_row.append(False)
            params_rows.append(p_row)
            sticky_rows.append(s_row)
            enabled_rows.append(e_row)

        with torch.inference_mode(False), torch.no_grad():
            params_t = torch.tensor(params_rows, dtype=gs.tc_float, device=gs.device).reshape(n_elements, n_elements, 8)
            sticky_t = torch.tensor(sticky_rows, dtype=gs.tc_int, device=gs.device).reshape(n_elements, n_elements)
            enabled_t = torch.tensor(enabled_rows, dtype=gs.tc_bool, device=gs.device).reshape(n_elements, n_elements)

            ep_info = self.adhesion_info.element_pairs
            for k, array in enumerate(
                (
                    ep_info.c_n,
                    ep_info.c_t,
                    ep_info.retention,
                    ep_info.relaxation,
                    ep_info.growth,
                    ep_info.compression_saturation,
                    ep_info.beta0,
                    ep_info.rest_gap_ratio,
                )
            ):
                qd_from_torch(array, params_t[..., k].contiguous())
            qd_from_torch(ep_info.is_enabled, enabled_t)
            qd_from_torch(ep_info.sticky_mask, sticky_t)

            self.has_adhesion = bool(enabled_t.any().item())
            self.has_sticky_normals = bool((sticky_t != 0xF).any().item())

        capacity = INIT_ADHESION_SLOTS_PER_ENV * max(n_envs, 1) if init_capacity is None else init_capacity
        self.adhesion_slots, self.adhesion_status = self._alloc_empty_table(capacity)
        self._table_cache = _AdhesionTableCache()

    def _retire_own(self, struct: Data) -> None:
        for _, array in iter_state_arrays(struct):
            qd_destroy_data(array)
        self._retired.append(struct)

    def _alloc_empty_table(self, capacity: int) -> tuple[CowAdhesionSlots, CowAdhesionStatus]:
        slots = CowAdhesionSlots(sizes={COW_ADHESION_SLOTS: _next_pow2(capacity)})
        status = CowAdhesionStatus()
        kernel_init_cow_adhesion_slots(slots, status)
        return slots, status

    def _acquire_table(self, min_capacity: int) -> tuple[CowAdhesionSlots, CowAdhesionStatus, bool]:
        """Return `(slots, status, uses_standby)`, reusing the standby table whenever it fits `min_capacity`."""
        target_cap = _next_pow2(max(min_capacity, 2))
        cache = self._table_cache
        if (
            cache.standby_slots is not None
            and cache.standby_status is not None
            and cache.standby_slots.key_a.shape[0] >= target_cap
        ):
            return cache.standby_slots, cache.standby_status, True
        slots = CowAdhesionSlots(sizes={COW_ADHESION_SLOTS: target_cap})
        status = CowAdhesionStatus()
        return slots, status, False

    def _populate_table(
        self,
        slots: CowAdhesionSlots,
        status: CowAdhesionStatus,
        key_a: torch.Tensor,
        key_b: torch.Tensor,
        beta: torch.Tensor,
        ttl: torch.Tensor,
    ) -> None:
        if key_a.numel() == 0:
            kernel_init_cow_adhesion_slots(slots, status)
        else:
            kernel_rehash_cow_adhesion_slots(
                _as_device_tensor(key_a, torch.int64),
                _as_device_tensor(key_b, torch.int64),
                _as_device_tensor(beta, gs.tc_float),
                _as_device_tensor(ttl, gs.tc_int),
                slots,
                status,
            )

    def _publish_table(self, new_slots: CowAdhesionSlots, new_status: CowAdhesionStatus, uses_standby: bool) -> None:
        """Install `(new_slots, new_status)` as live, ping-ponging equal-capacity tables with zero retires."""
        cache = self._table_cache
        old_slots, old_status = self.adhesion_slots, self.adhesion_status
        same_cap = new_slots.key_a.shape[0] == old_slots.key_a.shape[0]
        if uses_standby:
            if same_cap:
                self.adhesion_slots, self.adhesion_status = new_slots, new_status
                cache.standby_slots, cache.standby_status = old_slots, old_status
            else:
                self._retire(old_slots)
                self._retire(old_status)
                self.adhesion_slots, self.adhesion_status = new_slots, new_status
                cache.standby_slots = None
                cache.standby_status = None
        else:
            if same_cap:
                if cache.standby_slots is not None:
                    self._retire(cache.standby_slots)
                if cache.standby_status is not None:
                    self._retire(cache.standby_status)
                cache.standby_slots, cache.standby_status = old_slots, old_status
                self.adhesion_slots, self.adhesion_status = new_slots, new_status
            else:
                self._retire(old_slots)
                self._retire(old_status)
                if cache.standby_slots is not None:
                    self._retire(cache.standby_slots)
                    cache.standby_slots = None
                if cache.standby_status is not None:
                    self._retire(cache.standby_status)
                    cache.standby_status = None
                self.adhesion_slots, self.adhesion_status = new_slots, new_status

    @property
    def dynamic(self) -> CowAdhesionDynamic:
        """Current published adhesion slots and status for kernel launch."""
        return CowAdhesionDynamic(slots=self.adhesion_slots, status=self.adhesion_status)

    @property
    def adhesion_slots_dynamic(self) -> CowAdhesionSlots:
        """Current published adhesion hash-table slots."""
        return self.adhesion_slots

    @property
    def capacity(self) -> int:
        """Current hash-table slot capacity."""
        return self.adhesion_slots.key_a.shape[0]

    @property
    def is_migration_staged(self) -> bool:
        """Whether a topology migration table is currently staged."""
        return self._table_cache.staged_slots is not None

    def iter_fixed_data(self) -> Iterator[DataItem | ConfigItem]:
        """Yield fixed-size Data structs owned by the model."""
        yield from iter_data(self, "adhesion_info")

    def read_live_entries(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return `(key_a, key_b, beta, ttl)` tensors on `gs.device` for every live entry in the published table."""
        with torch.inference_mode(False), torch.no_grad():
            keys_a = qd_to_torch(self.adhesion_slots.key_a, copy=False)
            live = keys_a >= 0
            if not bool(live.any().item()):
                return _empty_entries()
            keys_b = qd_to_torch(self.adhesion_slots.key_b, copy=False)
            betas = qd_to_torch(self.adhesion_slots.beta, copy=False)
            ttls = qd_to_torch(self.adhesion_slots.ttl, copy=False)
            return (
                keys_a[live].to(dtype=torch.int64).contiguous(),
                keys_b[live].to(dtype=torch.int64).contiguous(),
                betas[live].to(dtype=gs.tc_float).contiguous(),
                ttls[live].to(dtype=gs.tc_int).contiguous(),
            )

    def grow(self) -> bool:
        """Compact or grow the table if the last claim pass overflowed it, returning whether it resized/compacted."""
        assert self._table_cache.staged_slots is None, "Cannot grow adhesion table while a migration is staged."
        with torch.inference_mode(False), torch.no_grad():
            is_overflow = bool(qd_to_torch(self.adhesion_status.is_overflow, copy=False).item())
            if not is_overflow:
                return False
            n_live = int(qd_to_torch(self.adhesion_status.n_live, copy=False).item())
            n_used = int(qd_to_torch(self.adhesion_status.n_used, copy=False).item())
        cur_cap = self.adhesion_slots.key_a.shape[0]
        # Guarantee progress: compact if tombstones exist, double capacity otherwise
        min_cap = 2 * cur_cap if n_live >= n_used else cur_cap
        target_cap = max(min_cap, 4 * max(n_live, 1), 2)
        new_slots, new_status, uses_standby = self._acquire_table(target_cap)
        old_slots = self.adhesion_slots
        kernel_rehash_cow_adhesion_slots(
            old_slots.key_a, old_slots.key_b, old_slots.beta, old_slots.ttl, new_slots, new_status
        )
        self._publish_table(new_slots, new_status, uses_standby)
        return True

    def clear_envs(self, envs_mask: torch.Tensor) -> None:
        """Expire all adhesion entries belonging to environments where `envs_mask` is True."""
        mask_t = _as_device_tensor(envs_mask, gs.tc_bool)
        kernel_clear_cow_adhesion_envs(mask_t, self.adhesion_slots, self.adhesion_status)

    def reset_envs(self, envs_idx: Sequence[int] | torch.Tensor | None = None) -> None:
        """Expire all adhesion entries belonging to `envs_idx` (or all environments when None)."""
        with torch.inference_mode(False), torch.no_grad():
            if envs_idx is None:
                mask = torch.ones((self._n_envs,), dtype=gs.tc_bool, device=gs.device)
            else:
                if isinstance(envs_idx, torch.Tensor):
                    idx = _as_device_tensor(envs_idx, torch.int64).reshape(-1)
                else:
                    idx = torch.tensor([int(e) for e in envs_idx], dtype=torch.int64, device=gs.device)
                if idx.numel() == 0:
                    return
                mask = torch.zeros((self._n_envs,), dtype=gs.tc_bool, device=gs.device)
                mask[idx] = True
        self.clear_envs(mask)

    def seed_from_clean_table(
        self,
        env_idx: int | Sequence[int] | torch.Tensor,
        clean_slots: AdhesionSlots,
        clean_info: AdhesionInfo,
        region_of_global_vert_t: torch.Tensor,
        local_vert_of_global_t: torch.Tensor,
        region_of_global_tri_t: torch.Tensor,
        local_tri_of_global_t: torch.Tensor,
    ) -> int:
        """Copy live adhesion entries of `env_idx` from the clean table into this CoW table.

        Replaces any prior entries of `env_idx` in this table while leaving all other environments untouched. Returns
        the number of entries seeded.
        """
        assert self._table_cache.staged_slots is None, "Cannot seed directly while a migration is staged."
        seed_a, seed_b, seed_beta, seed_ttl = extract_clean_entries(
            env_idx,
            clean_slots,
            clean_info,
            region_of_global_vert_t,
            local_vert_of_global_t,
            region_of_global_tri_t,
            local_tri_of_global_t,
        )
        with torch.inference_mode(False), torch.no_grad():
            if isinstance(env_idx, int):
                envs_t = torch.tensor([env_idx], dtype=torch.int64, device=gs.device)
            elif isinstance(env_idx, torch.Tensor):
                envs_t = _as_device_tensor(env_idx, torch.int64).reshape(-1)
            else:
                envs_t = torch.tensor([int(e) for e in env_idx], dtype=torch.int64, device=gs.device)
            cur_a, cur_b, cur_beta, cur_ttl = self.read_live_entries()
            if cur_a.numel() > 0 and envs_t.numel() > 0:
                cur_envs = cur_a >> KEY_A_ENV_SHIFT
                keep = ~torch.isin(cur_envs, envs_t)
                cur_a, cur_b, cur_beta, cur_ttl = cur_a[keep], cur_b[keep], cur_beta[keep], cur_ttl[keep]
            merged_a = torch.cat((cur_a, seed_a))
            merged_b = torch.cat((cur_b, seed_b))
            merged_beta = torch.cat((cur_beta, seed_beta))
            merged_ttl = torch.cat((cur_ttl, seed_ttl))
            n_merged = int(merged_a.shape[0])
            n_seeded = int(seed_a.shape[0])
        target_capacity = max(self.capacity, 4 * max(n_merged, 1), 2)
        new_slots, new_status, uses_standby = self._acquire_table(target_capacity)
        self._populate_table(new_slots, new_status, merged_a, merged_b, merged_beta, merged_ttl)
        self._publish_table(new_slots, new_status, uses_standby)
        return n_seeded

    def stage_commit_migration(
        self,
        transforms: Mapping[tuple[int, int], ValidatedTransform],
        *,
        seed_entries: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    ) -> None:
        """Stage a migrated CoW adhesion table for `transforms` on `gs.device` without modifying the live table.

        Parameters
        ----------
        transforms : Mapping[tuple[int, int], ValidatedTransform]
            Validated Rev 10 topology transforms keyed by `(region, env)` for dirty slots.
        seed_entries : tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None, optional
            Optional `(key_a, key_b, beta, ttl)` device tensors extracted from the clean table for environments
            transitioning `Clean -> Mutated` in this batch; merged before applying `transforms` so `abort_migration`
            rolls them back as well.
        """
        cache = self._table_cache
        assert cache.staged_slots is None, "A migration is already staged."
        for (region, env), vt in transforms.items():
            if not (0 <= int(env) < self._n_envs and 0 <= int(env) < MAX_ADHESION_ENVS):
                raise ValueError(f"Adhesion migration env={env} out of range.")
            if not (0 <= int(region) < MAX_ADHESION_REGIONS and 0 <= int(region) < MAX_ADHESION_TRI_REGIONS):
                raise ValueError(f"Adhesion migration region={region} out of bit budget [0, {MAX_ADHESION_REGIONS}).")
            if vt.n_new_verts > MAX_ADHESION_LOCAL_VERTS:
                raise ValueError(
                    f"Adhesion migration n_verts={vt.n_new_verts} exceeds bit budget {MAX_ADHESION_LOCAL_VERTS}."
                )
            if vt.n_new_tris > MAX_ADHESION_LOCAL_TRIS:
                raise ValueError(
                    f"Adhesion migration n_tris={vt.n_new_tris} exceeds bit budget {MAX_ADHESION_LOCAL_TRIS}."
                )

        with torch.inference_mode(False), torch.no_grad():
            cur_a, cur_b, cur_beta, cur_ttl = self.read_live_entries()
            if seed_entries is not None and seed_entries[0].numel() > 0:
                seed_a = _as_device_tensor(seed_entries[0], torch.int64)
                seed_b = _as_device_tensor(seed_entries[1], torch.int64)
                seed_beta = _as_device_tensor(seed_entries[2], gs.tc_float)
                seed_ttl = _as_device_tensor(seed_entries[3], gs.tc_int)
                seed_envs = torch.unique(seed_a >> KEY_A_ENV_SHIFT)
                if cur_a.numel() > 0:
                    keep = ~torch.isin(cur_a >> KEY_A_ENV_SHIFT, seed_envs)
                    cur_a, cur_b, cur_beta, cur_ttl = cur_a[keep], cur_b[keep], cur_beta[keep], cur_ttl[keep]
                cur_a = torch.cat((cur_a, seed_a))
                cur_b = torch.cat((cur_b, seed_b))
                cur_beta = torch.cat((cur_beta, seed_beta))
                cur_ttl = torch.cat((cur_ttl, seed_ttl))

            if cur_a.numel() == 0:
                slots, status, uses_standby = self._acquire_table(self.capacity)
                cache.staged_slots = slots
                cache.staged_status = status
                cache.stage_uses_standby = uses_standby
                kernel_init_cow_adhesion_slots(slots, status)
                return

            # Build reverse dominant-parent CSR on gs.device for every dirty (region, env)
            v_children: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
            t_children: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
            for (region, env), vt in transforms.items():
                key = (int(region), int(env))
                v_children[key] = _build_reverse_dominant_csr(vt.dominant_v_parent)
                t_children[key] = _build_reverse_dominant_csr(vt.dominant_t_parent)

            cur_envs, cur_rp, cur_v, cur_rt, cur_t = unpack_cow_adhesion_keys(cur_a, cur_b)
            touched_envs = sorted({int(env) for _, env in transforms})
            if touched_envs:
                touched_envs_t = torch.tensor(touched_envs, dtype=torch.int64, device=gs.device)
                is_touched = torch.isin(cur_envs, touched_envs_t)
            else:
                is_touched = torch.zeros_like(cur_envs, dtype=torch.bool)

            out_a_list: list[torch.Tensor] = []
            out_b_list: list[torch.Tensor] = []
            out_beta_list: list[torch.Tensor] = []
            out_ttl_list: list[torch.Tensor] = []

            # Untouched environments keep their exact entries without decoding/repacking
            untouched = ~is_touched
            if bool(untouched.any().item()):
                out_a_list.append(cur_a[untouched])
                out_b_list.append(cur_b[untouched])
                out_beta_list.append(cur_beta[untouched])
                out_ttl_list.append(cur_ttl[untouched])

            # Touched environments expand surviving (old_v, old_t) across dominant children purely on gs.device
            if bool(is_touched.any().item()):
                t_a = cur_a[is_touched]
                t_b = cur_b[is_touched]
                t_env = cur_envs[is_touched]
                t_rp = cur_rp[is_touched]
                t_v = cur_v[is_touched]
                t_rt = cur_rt[is_touched]
                t_t = cur_t[is_touched]
                t_beta = cur_beta[is_touched]
                t_ttl = cur_ttl[is_touched]

                group_triples = torch.stack((t_env, t_rp, t_rt), dim=1)
                unique_groups, group_inv = torch.unique(group_triples, dim=0, return_inverse=True)

                mig_a_list: list[torch.Tensor] = []
                mig_b_list: list[torch.Tensor] = []
                mig_beta_list: list[torch.Tensor] = []
                mig_ttl_list: list[torch.Tensor] = []

                for g_idx, (env_i, rp_i, rt_i) in enumerate(unique_groups.tolist()):
                    sel = group_inv == g_idx
                    vp_csr = v_children.get((rp_i, env_i))
                    tp_csr = t_children.get((rt_i, env_i))

                    if vp_csr is None and tp_csr is None:
                        mig_a_list.append(t_a[sel])
                        mig_b_list.append(t_b[sel])
                        mig_beta_list.append(t_beta[sel])
                        mig_ttl_list.append(t_ttl[sel])
                        continue

                    g_old_v = t_v[sel]
                    g_old_t = t_t[sel]
                    g_beta = t_beta[sel]
                    g_ttl = t_ttl[sel]

                    if vp_csr is not None:
                        v_cb, v_cc, v_cids = vp_csr
                        if v_cids.numel() == 0:
                            continue
                        in_v = g_old_v < v_cc.shape[0]
                        safe_v = torch.where(in_v, g_old_v, torch.zeros_like(g_old_v))
                        v_counts = torch.where(in_v, v_cc[safe_v], torch.zeros_like(g_old_v))
                        v_begins = torch.where(in_v, v_cb[safe_v], torch.zeros_like(g_old_v))
                    else:
                        v_cids = None
                        v_counts = torch.ones_like(g_old_v)
                        v_begins = None

                    if tp_csr is not None:
                        t_cb, t_cc, t_cids = tp_csr
                        if t_cids.numel() == 0:
                            continue
                        in_t = g_old_t < t_cc.shape[0]
                        safe_t = torch.where(in_t, g_old_t, torch.zeros_like(g_old_t))
                        t_counts = torch.where(in_t, t_cc[safe_t], torch.zeros_like(g_old_t))
                        t_begins = torch.where(in_t, t_cb[safe_t], torch.zeros_like(g_old_t))
                    else:
                        t_cids = None
                        t_counts = torch.ones_like(g_old_t)
                        t_begins = None

                    pair_counts = v_counts * t_counts
                    surv = pair_counts > 0
                    if not bool(surv.any().item()):
                        continue

                    s_pc = pair_counts[surv]
                    s_tc = t_counts[surv]
                    s_beta = g_beta[surv]
                    s_ttl = g_ttl[surv]
                    n_exp = int(s_pc.sum().item())

                    entry_starts = torch.cumsum(s_pc, dim=0, dtype=torch.int64) - s_pc
                    src_idx = torch.repeat_interleave(
                        torch.arange(s_pc.shape[0], dtype=torch.int64, device=gs.device),
                        s_pc,
                        output_size=n_exp,
                    )
                    local_idx = torch.arange(n_exp, dtype=torch.int64, device=gs.device) - entry_starts[src_idx]
                    tc_exp = s_tc[src_idx]
                    v_off = torch.div(local_idx, tc_exp, rounding_mode="trunc")
                    t_off = local_idx - v_off * tc_exp

                    if v_cids is not None:
                        assert v_begins is not None
                        new_v = v_cids[v_begins[surv][src_idx] + v_off]
                    else:
                        new_v = g_old_v[surv][src_idx]

                    if t_cids is not None:
                        assert t_begins is not None
                        new_t = t_cids[t_begins[surv][src_idx] + t_off]
                    else:
                        new_t = g_old_t[surv][src_idx]

                    ka_base = (int(env_i) << KEY_A_ENV_SHIFT) | (int(rp_i) << KEY_A_REGION_SHIFT)
                    kb_base = int(rt_i) << KEY_B_REGION_SHIFT
                    mig_a_list.append(new_v | ka_base)
                    mig_b_list.append(new_t | kb_base)
                    mig_beta_list.append(s_beta[src_idx])
                    mig_ttl_list.append(s_ttl[src_idx])

                if mig_a_list:
                    out_a_list.append(torch.cat(mig_a_list))
                    out_b_list.append(torch.cat(mig_b_list))
                    out_beta_list.append(torch.cat(mig_beta_list))
                    out_ttl_list.append(torch.cat(mig_ttl_list))

            if out_a_list:
                all_a = torch.cat(out_a_list)
                all_b = torch.cat(out_b_list)
                all_beta = torch.cat(out_beta_list)
                all_ttl = torch.cat(out_ttl_list)
                if all_a.shape[0] > 1:
                    pairs = torch.stack((all_a, all_b), dim=1)
                    uniq_pairs, inv = torch.unique(pairs, dim=0, return_inverse=True)
                    if uniq_pairs.shape[0] < all_a.shape[0]:
                        n_uniq = int(uniq_pairs.shape[0])
                        u_beta = torch.empty((n_uniq,), dtype=gs.tc_float, device=gs.device)
                        u_beta.scatter_reduce_(0, inv, all_beta, reduce="amax", include_self=False)
                        u_ttl = torch.empty((n_uniq,), dtype=gs.tc_int, device=gs.device)
                        u_ttl.scatter_reduce_(0, inv, all_ttl, reduce="amax", include_self=False)
                        all_a = uniq_pairs[:, 0].contiguous()
                        all_b = uniq_pairs[:, 1].contiguous()
                        all_beta = u_beta
                        all_ttl = u_ttl
            else:
                all_a, all_b, all_beta, all_ttl = _empty_entries()

            n_all = int(all_a.shape[0])

        target_capacity = max(self.capacity, 4 * max(n_all, 1), 2)
        slots, status, uses_standby = self._acquire_table(target_capacity)
        cache.staged_slots = slots
        cache.staged_status = status
        cache.stage_uses_standby = uses_standby
        self._populate_table(slots, status, all_a, all_b, all_beta, all_ttl)

    def commit_migration(self) -> bool:
        """Publish the staged adhesion table with zero allocations, ping-ponging equal-capacity tables."""
        cache = self._table_cache
        assert cache.staged_slots is not None and cache.staged_status is not None
        self._publish_table(cache.staged_slots, cache.staged_status, cache.stage_uses_standby)
        cache.staged_slots = None
        cache.staged_status = None
        cache.stage_uses_standby = False
        return True

    def abort_migration(self) -> None:
        """Discard the staged adhesion table, retaining any freshly allocated table as standby."""
        cache = self._table_cache
        if cache.staged_slots is not None and cache.staged_status is not None:
            if not cache.stage_uses_standby:
                if (
                    cache.standby_slots is None
                    or cache.staged_slots.key_a.shape[0] >= cache.standby_slots.key_a.shape[0]
                ):
                    if cache.standby_slots is not None:
                        self._retire(cache.standby_slots)
                    if cache.standby_status is not None:
                        self._retire(cache.standby_status)
                    cache.standby_slots = cache.staged_slots
                    cache.standby_status = cache.staged_status
                else:
                    self._retire(cache.staged_slots)
                    self._retire(cache.staged_status)
        elif cache.staged_slots is not None and not cache.stage_uses_standby:
            self._retire(cache.staged_slots)
        elif cache.staged_status is not None and not cache.stage_uses_standby:
            self._retire(cache.staged_status)
        cache.staged_slots = None
        cache.staged_status = None
        cache.stage_uses_standby = False

    def destroy(self) -> None:
        """Free all published, standby, staged, and retired adhesion table structs."""
        cache = self._table_cache
        seen: set[int] = set()
        for struct in (
            self.adhesion_slots,
            self.adhesion_status,
            cache.standby_slots,
            cache.standby_status,
            cache.staged_slots,
            cache.staged_status,
        ):
            if struct is not None and id(struct) not in seen:
                seen.add(id(struct))
                self._retire(struct)
        cache.standby_slots = None
        cache.standby_status = None
        cache.staged_slots = None
        cache.staged_status = None
        cache.stage_uses_standby = False
        self._retired.clear()

    # ---------------------- device contact-model funcs (@qd.func) ----------------------

    @qd.func
    def func_lagged_beta(
        self,
        i_b: int,
        i_r_p: int,
        i_v_p: int,
        i_r_t: int,
        i_t: int,
        i_e_p: int,
        i_e_t: int,
        x_lagged: qd.types.matrix(4, 3),
        normal_p: qd.types.vector(3),
        adhesion_slots: CowAdhesionSlots,
    ) -> float:
        """Return the lagged adhesion intensity of a region-local PT pair, 0 where sticky faces are disengaged."""
        is_sticky = func_is_sticky_side(
            self.adhesion_info.element_pairs.sticky_mask[i_e_p, i_e_t],
            x_lagged[0, :],
            x_lagged[1, :],
            x_lagged[2, :],
            x_lagged[3, :],
            normal_p,
            self.adhesion_info.sticky_alignment_min[None],
        )
        beta = gs.qd_float(0.0)
        if self.adhesion_info.element_pairs.is_enabled[i_e_p, i_e_t] and is_sticky:
            key_a = func_cow_adhesion_key_a(i_b, i_r_p, i_v_p)
            key_b = func_cow_adhesion_key_b(i_r_t, i_t)
            i_slot = func_find_cow_adhesion_slot(key_a, key_b, adhesion_slots)
            beta = self.adhesion_info.element_pairs.beta0[i_e_p, i_e_t]
            if i_slot >= 0:
                beta = adhesion_slots.beta[i_slot]
        return beta

    @qd.func
    def func_adhesion_terms(
        self,
        beta: float,
        i_e_p: int,
        i_e_t: int,
        x: qd.types.matrix(4, 3),
        x_lagged: qd.types.matrix(4, 3),
        basis: qd.types.matrix(3, 2),
        weights: qd.types.vector(4),
        d_hat: float,
        thickness: float,
        dt: float,
        is_assembly: qd.template(),
    ):
        """Compute the normal and tangential adhesion energy, gradient, and PSD Hessian of a lagged PT pair."""
        c_n = self.adhesion_info.element_pairs.c_n[i_e_p, i_e_t]
        c_t = self.adhesion_info.element_pairs.c_t[i_e_p, i_e_t]
        rest_gap = thickness + self.adhesion_info.element_pairs.rest_gap_ratio[i_e_p, i_e_t] * d_hat
        flag = func_point_triangle_distance_flag(x[0, :], x[1, :], x[2, :], x[3, :])
        distance_sq, distance_sq_gradient = func_point_triangle_flagged_distance_sq(
            flag, x[0, :], x[1, :], x[2, :], x[3, :]
        )
        displacements = x - x_lagged
        energy = func_adhesion_normal_energy(distance_sq, beta, rest_gap, d_hat, c_n, dt)
        energy = energy + func_adhesion_tangential_energy(basis, weights, displacements, beta, d_hat, c_t, dt)
        gradient = qd.Vector.zero(gs.qd_float, 12)
        hessian = qd.Matrix.zero(gs.qd_float, 12, 12)
        if qd.static(is_assembly):
            gradient_n, hessian_n = func_adhesion_normal_gradient_hessian(
                distance_sq, distance_sq_gradient, beta, rest_gap, d_hat, c_n, dt
            )
            gradient_t, hessian_t = func_adhesion_tangential_gradient_hessian(
                basis, weights, displacements, beta, d_hat, c_t, dt
            )
            gradient = gradient_n + gradient_t
            hessian = hessian_n + hessian_t
        return energy, gradient, hessian

    @qd.func(requires_top_level=True)
    def func_evolve(
        self,
        lagged_pairs: qd.RuntimeTyped,
        adhesion_dyn: qd.RuntimeTyped,
        contact_cow_dyn: qd.RuntimeTyped,
        contact_info: qd.template(),
        n_envs: qd.template(),
        errno: qd.Tensor,
    ):
        """Evolve adhesion intensities of mutated-env lagged PT pairs after a committed substep.

        Follows the exact claim -> age -> evolve -> sweep protocol of `RCCAdhesiveContactModel.func_evolve`, setting
        `adhesion_dyn.status.is_overflow` on table overflow (so the host grows and replays) and recording
        `NON_FINITE_ADHESION_INTENSITY` on non-finite trial beta.
        """
        EMPTY = qd.static(EMPTY_KEY)
        TOMBSTONE = qd.static(TOMBSTONE_KEY)

        for _ in range(1):
            adhesion_dyn.status.is_overflow[()] = False

        n_fpt = qd.min(lagged_pairs.n_pairs[0], lagged_pairs.pt_idx.shape[0])
        # Pass 1: claim slots for every enabled lagged PT pair in error-free environments
        for i_pair in range(n_fpt):
            pair = lagged_pairs.pt_idx[i_pair]
            i_b, i_r_p, i_v_p, i_r_t, i_t = pair[0], pair[1], pair[2], pair[3], pair[4]
            tri_begin = _func_cow_begin(contact_cow_dyn.tri_verts_idx, i_r_t, i_b, n_envs)
            tri = contact_cow_dyn.tri_verts_idx.pool.data[tri_begin + i_t]
            vp_e_begin = _func_cow_begin(contact_cow_dyn.vert_element_idx, i_r_p, i_b, n_envs)
            vt_e_begin = _func_cow_begin(contact_cow_dyn.vert_element_idx, i_r_t, i_b, n_envs)
            i_e_p = contact_cow_dyn.vert_element_idx.pool.data[vp_e_begin + i_v_p]
            i_e_t = contact_cow_dyn.vert_element_idx.pool.data[vt_e_begin + tri[0]]
            if errno[i_b] == 0 and self.adhesion_info.element_pairs.is_enabled[i_e_p, i_e_t]:
                key_a = func_cow_adhesion_key_a(i_b, i_r_p, i_v_p)
                key_b = func_cow_adhesion_key_b(i_r_t, i_t)
                func_claim_cow_adhesion_slot(key_a, key_b, adhesion_dyn.slots, adhesion_dyn.status)

        # Pass 2: age all live entries in error-free environments
        for i_slot in range(adhesion_dyn.slots.key_a.shape[0]):
            key_a = adhesion_dyn.slots.key_a[i_slot]
            if not adhesion_dyn.status.is_overflow[()] and key_a >= 0:
                i_b = func_cow_adhesion_key_env(key_a)
                if errno[i_b] == 0:
                    adhesion_dyn.slots.ttl[i_slot] = adhesion_dyn.slots.ttl[i_slot] - 1

        # Pass 3: evolve beta for every active lagged PT pair and refresh its TTL
        for i_pair in range(n_fpt):
            pair = lagged_pairs.pt_idx[i_pair]
            i_b, i_r_p, i_v_p, i_r_t, i_t = pair[0], pair[1], pair[2], pair[3], pair[4]
            tri_begin = _func_cow_begin(contact_cow_dyn.tri_verts_idx, i_r_t, i_b, n_envs)
            tri = contact_cow_dyn.tri_verts_idx.pool.data[tri_begin + i_t]
            vp_e_begin = _func_cow_begin(contact_cow_dyn.vert_element_idx, i_r_p, i_b, n_envs)
            vt_e_begin = _func_cow_begin(contact_cow_dyn.vert_element_idx, i_r_t, i_b, n_envs)
            i_e_p = contact_cow_dyn.vert_element_idx.pool.data[vp_e_begin + i_v_p]
            i_e_t = contact_cow_dyn.vert_element_idx.pool.data[vt_e_begin + tri[0]]
            if (
                not adhesion_dyn.status.is_overflow[()]
                and errno[i_b] == 0
                and self.adhesion_info.element_pairs.is_enabled[i_e_p, i_e_t]
            ):
                vp_pos_begin = _func_cow_begin(contact_cow_dyn.pos, i_r_p, i_b, n_envs)
                vt_pos_begin = _func_cow_begin(contact_cow_dyn.pos, i_r_t, i_b, n_envs)
                x = qd.Matrix.zero(gs.qd_float, 4, 3)
                x[0, :] = contact_cow_dyn.pos.pool.data[vp_pos_begin + i_v_p]
                for k in qd.static(range(3)):
                    x[k + 1, :] = contact_cow_dyn.pos.pool.data[vt_pos_begin + tri[k]]

                vp_d_begin = _func_cow_begin(contact_cow_dyn.vert_d_hat, i_r_p, i_b, n_envs)
                vt_d_begin = _func_cow_begin(contact_cow_dyn.vert_d_hat, i_r_t, i_b, n_envs)
                d_hat = 0.5 * (
                    contact_cow_dyn.vert_d_hat.pool.data[vp_d_begin + i_v_p]
                    + contact_cow_dyn.vert_d_hat.pool.data[vt_d_begin + tri[0]]
                )

                vp_th_begin = _func_cow_begin(contact_cow_dyn.vert_thickness, i_r_p, i_b, n_envs)
                vt_th_begin = _func_cow_begin(contact_cow_dyn.vert_thickness, i_r_t, i_b, n_envs)
                thickness_a = contact_cow_dyn.vert_thickness.pool.data[vp_th_begin + i_v_p]
                thickness_b = qd.max(
                    qd.max(
                        contact_cow_dyn.vert_thickness.pool.data[vt_th_begin + tri[0]],
                        contact_cow_dyn.vert_thickness.pool.data[vt_th_begin + tri[1]],
                    ),
                    contact_cow_dyn.vert_thickness.pool.data[vt_th_begin + tri[2]],
                )
                thickness = thickness_a + thickness_b

                vp_k_begin = _func_cow_begin(contact_cow_dyn.kappa_scale, i_r_p, i_b, n_envs)
                vt_k_begin = _func_cow_begin(contact_cow_dyn.kappa_scale, i_r_t, i_b, n_envs)
                kappa_scale = contact_cow_dyn.kappa_scale.pool.data[vp_k_begin + i_v_p]
                for k in qd.static(range(3)):
                    kappa_scale = qd.max(kappa_scale, contact_cow_dyn.kappa_scale.pool.data[vt_k_begin + tri[k]])

                normal_p = qd.Vector.zero(gs.qd_float, 3)
                if qd.static(self.has_sticky_normals):
                    vp_n_begin = _func_cow_begin(contact_cow_dyn.normal, i_r_p, i_b, n_envs)
                    normal_p = contact_cow_dyn.normal.pool.data[vp_n_begin + i_v_p]

                is_sticky = func_is_sticky_side(
                    self.adhesion_info.element_pairs.sticky_mask[i_e_p, i_e_t],
                    x[0, :],
                    x[1, :],
                    x[2, :],
                    x[3, :],
                    normal_p,
                    self.adhesion_info.sticky_alignment_min[None],
                )
                beta_next = gs.qd_float(0.0)
                is_finite = True
                if is_sticky:
                    beta = lagged_pairs.pt_beta[i_pair]
                    vp_pl_begin = _func_cow_begin(contact_cow_dyn.pos_lagged, i_r_p, i_b, n_envs)
                    vt_pl_begin = _func_cow_begin(contact_cow_dyn.pos_lagged, i_r_t, i_b, n_envs)
                    x_lagged = qd.Matrix.zero(gs.qd_float, 4, 3)
                    x_lagged[0, :] = contact_cow_dyn.pos_lagged.pool.data[vp_pl_begin + i_v_p]
                    for k in qd.static(range(3)):
                        x_lagged[k + 1, :] = contact_cow_dyn.pos_lagged.pool.data[vt_pl_begin + tri[k]]

                    basis, weights = func_flagged_friction_frame(
                        lagged_pairs.pt_flag[i_pair], x_lagged, is_edge_edge=False
                    )
                    slip = basis.transpose() @ ((x - x_lagged).transpose() @ weights)
                    flag = func_point_triangle_distance_flag(x[0, :], x[1, :], x[2, :], x[3, :])
                    distance_sq, _d_sq_grad = func_point_triangle_flagged_distance_sq(
                        flag, x[0, :], x[1, :], x[2, :], x[3, :]
                    )
                    resistance = contact_info.element_pairs.resistance[i_e_p, i_e_t]
                    kappa = resistance * kappa_scale
                    distance_mid = thickness + 0.5 * d_hat
                    barrier_d_energy = gs.qd_float(0.0)
                    barrier_d_energy_mid = gs.qd_float(0.0)
                    for i_point in range(2):
                        distance_sq_point = qd.select(i_point == 0, distance_sq, distance_mid * distance_mid)
                        d_energy = gs.qd_float(0.0)
                        if distance_sq_point > thickness * thickness and distance_sq_point < (d_hat + thickness) ** 2:
                            _b_e, d_energy, _b_dd = func_barrier(distance_sq_point, d_hat, thickness, kappa)
                        if i_point == 0:
                            barrier_d_energy = d_energy
                        else:
                            barrier_d_energy_mid = d_energy
                    rate = func_adhesion_beta_rate(
                        qd.sqrt(distance_sq),
                        slip.norm_sqr(),
                        beta,
                        thickness + self.adhesion_info.element_pairs.rest_gap_ratio[i_e_p, i_e_t] * d_hat,
                        distance_mid,
                        barrier_d_energy,
                        barrier_d_energy_mid,
                        d_hat,
                        self.adhesion_info.element_pairs.c_n[i_e_p, i_e_t],
                        self.adhesion_info.element_pairs.c_t[i_e_p, i_e_t],
                        self.adhesion_info.element_pairs.retention[i_e_p, i_e_t],
                        self.adhesion_info.element_pairs.relaxation[i_e_p, i_e_t],
                        self.adhesion_info.element_pairs.growth[i_e_p, i_e_t],
                        self.adhesion_info.element_pairs.compression_saturation[i_e_p, i_e_t],
                    )
                    beta_trial = beta + contact_info.substep_dt[None] * rate
                    is_finite = qd_isfinite(beta_trial)
                    if is_finite:
                        beta_next = qd.math.clamp(beta_trial, 0.0, 1.0)
                    else:
                        qd.atomic_or(errno[i_b], int(NEWTON_ERROR_CODE.NON_FINITE_ADHESION_INTENSITY))
                if is_finite:
                    key_a = func_cow_adhesion_key_a(i_b, i_r_p, i_v_p)
                    key_b = func_cow_adhesion_key_b(i_r_t, i_t)
                    i_slot = func_find_cow_adhesion_slot(key_a, key_b, adhesion_dyn.slots)
                    if i_slot >= 0:
                        adhesion_dyn.slots.beta[i_slot] = beta_next
                        adhesion_dyn.slots.ttl[i_slot] = self.adhesion_info.ttl[None]

        # Pass 4: expire slots whose TTL reached 0
        for i_slot in range(adhesion_dyn.slots.key_a.shape[0]):
            if (
                not adhesion_dyn.status.is_overflow[()]
                and adhesion_dyn.slots.key_a[i_slot] >= 0
                and adhesion_dyn.slots.ttl[i_slot] <= 0
            ):
                adhesion_dyn.slots.key_a[i_slot] = TOMBSTONE
                adhesion_dyn.slots.key_b[i_slot] = EMPTY
                qd.atomic_sub(adhesion_dyn.status.n_live[()], 1)
