"""Rev 10 device-resident COO topology transforms, channel registry, validation, and pure-device shell derivation."""

from dataclasses import dataclass
from typing import Any, Literal, NamedTuple, Self

import torch

import genesis as gs

VERT = "vert"
EDGE = "edge"
TRI = "tri"
TET = "tet"

_BUILTIN_CHANNELS: tuple[tuple[str, int], ...] = (
    (VERT, 0),
    (EDGE, 2),
    (TRI, 3),
    (TET, 4),
)
_KNOWN_ARITIES: dict[str, int] = {EDGE: 2, TRI: 3, TET: 4}

_FNV1A_64_OFFSET_BASIS = 0xCBF29CE484222325
_FNV1A_64_PRIME = 0x100000001B3
_FNV1A_64_MASK = 0xFFFFFFFFFFFFFFFF

# Standard DLPack device type codes (dlpack.h)
_DLPACK_CPU = 1
_DLPACK_CUDA = 2
_DLPACK_METAL = 8
_DLPACK_ROCM = 10
_DLPACK_DEV_TYPES: dict[str, tuple[int, ...]] = {
    "cpu": (_DLPACK_CPU,),
    "cuda": (_DLPACK_CUDA, _DLPACK_ROCM),
    "mps": (_DLPACK_METAL,),
}


def _fnv1a_64(name: str) -> int:
    """Compute the unsigned 64-bit FNV-1a hash of a UTF-8 channel name."""
    h = _FNV1A_64_OFFSET_BASIS
    for byte in name.encode("utf-8"):
        h = ((h ^ byte) * _FNV1A_64_PRIME) & _FNV1A_64_MASK
    return h


def _device_key(device: torch.device) -> tuple[str, int]:
    """Normalize a torch.device to a comparable (type, index) pair."""
    if device.type == "cpu":
        return ("cpu", 0)
    return (device.type, 0 if device.index is None else int(device.index))


def _check_dlpack_device(dev_type: int, dev_id: int, expected: torch.device, name: str) -> None:
    """Verify a DLPack (device_type, device_id) pair matches the active Genesis device."""
    exp_type, exp_id = _device_key(expected)
    allowed = _DLPACK_DEV_TYPES.get(exp_type)
    if allowed is None:
        raise TypeError(f"{name} cannot validate DLPack device ({dev_type}, {dev_id}) against {expected}.")
    if dev_type not in allowed or (exp_type != "cpu" and dev_id != exp_id):
        raise TypeError(f"{name} must reside on {expected}, got DLPack device ({dev_type}, {dev_id}).")


def _require_device_tensor(obj: Any, *, expected_dtype: torch.dtype, name: str) -> torch.Tensor:
    """Validate that `obj` is a `torch.Tensor` or same-device DLPack buffer on `gs.device` with exact dtype."""
    expected_device = gs.device
    if isinstance(obj, torch.Tensor):
        tensor = obj
    else:
        # Reject host C-array buffers even when they expose CPU DLPack.
        if getattr(obj, "__array_interface__", None) is not None:
            raise TypeError(
                f"{name} must be a device tensor on {expected_device}, got host array {type(obj).__name__}."
            )
        dlpack_fn = getattr(obj, "__dlpack__", None)
        dlpack_dev_fn = getattr(obj, "__dlpack_device__", None)
        if not callable(dlpack_fn) or not callable(dlpack_dev_fn):
            raise TypeError(
                f"{name} must be a torch.Tensor or same-device DLPack object on {expected_device}, "
                f"got {type(obj).__name__}."
            )
        dev_type, dev_id = dlpack_dev_fn()
        _check_dlpack_device(int(dev_type), int(dev_id), expected_device, name)
        tensor = torch.from_dlpack(obj)

    if _device_key(tensor.device) != _device_key(expected_device):
        raise TypeError(f"{name} must reside on {expected_device}, got {tensor.device}.")
    if tensor.dtype != expected_dtype:
        raise TypeError(f"{name} must have dtype {expected_dtype}, got {tensor.dtype}.")
    return tensor


def _to_normal_tensor(tensor: torch.Tensor) -> torch.Tensor:
    """Return a non-inference copy if `tensor` is an inference tensor, else return `tensor` as-is."""
    if not tensor.is_inference():
        return tensor
    with torch.inference_mode(False), torch.no_grad():
        out = torch.empty(tensor.shape, dtype=tensor.dtype, device=tensor.device)
        out.copy_(tensor)
        return out


class TopoChannelRegistry:
    """Host registry mapping topology channel names to dense channel IDs, FNV-1a 64-bit UIDs, and arities."""

    def __init__(self) -> None:
        self._channels: list[str] = []
        self._name_to_id: dict[str, int] = {}
        self._uids: list[int] = []
        self._uid_to_name: dict[int, str] = {}
        self._arities: list[int] = []
        for name, arity in _BUILTIN_CHANNELS:
            self.register_channel(name, arity)

    def register_channel(self, name: str, arity: int) -> int:
        """Register a topology channel with its vertex arity and return its dense channel ID."""
        if not isinstance(name, str) or len(name) == 0:
            raise ValueError("Topology channel name must be a non-empty string.")
        if isinstance(arity, bool) or not isinstance(arity, int) or arity < 0:
            raise ValueError(f"Topology channel arity must be a non-negative integer, got {arity!r}.")
        if name in self._name_to_id:
            raise ValueError(f"Topology channel {name!r} is already registered.")
        uid = _fnv1a_64(name)
        existing = self._uid_to_name.get(uid)
        if existing is not None:
            raise ValueError(f"Topology channel {name!r} collides in 64-bit FNV-1a UID with {existing!r}.")
        cid = len(self._channels)
        self._channels.append(name)
        self._name_to_id[name] = cid
        self._uids.append(uid)
        self._uid_to_name[uid] = name
        self._arities.append(arity)
        return cid

    def resolve_channel(self, name: str) -> int:
        """Return the dense channel ID of a registered channel, raising `ValueError` if unknown."""
        cid = self._name_to_id.get(name)
        if cid is None:
            raise ValueError(f"Unknown topology channel {name!r}.")
        return cid

    def channels(self) -> tuple[str, ...]:
        """Return all registered channel names in registration order."""
        return tuple(self._channels)

    def uid_of(self, name: str) -> int:
        """Return the 64-bit FNV-1a UID of a registered channel."""
        return self._uids[self.resolve_channel(name)]

    def arity_of(self, name: str) -> int:
        """Return the vertex arity of a registered channel."""
        return self._arities[self.resolve_channel(name)]


_DEFAULT_CHANNEL_REGISTRY = TopoChannelRegistry()


@dataclass(frozen=True)
class CooMatrix:
    """Row-sorted unique scalar COO on `gs.device`. Rank-0 device scalars specify live prefix and shape.

    Fields:
    - `row`, `col`: 1D `gs.tc_int` index buffers on `gs.device`, equal capacity >= `nnz`.
    - `val`: 1D `gs.tc_float` weight buffer on `gs.device`, same capacity as `row`.
    - `nnz`, `n_rows`, `n_cols`: rank-0 `gs.tc_int` scalars on `gs.device`.
    """

    row: torch.Tensor
    col: torch.Tensor
    val: torch.Tensor
    nnz: torch.Tensor
    n_rows: torch.Tensor
    n_cols: torch.Tensor

    def __post_init__(self) -> None:
        specs = (
            ("row", gs.tc_int),
            ("col", gs.tc_int),
            ("val", gs.tc_float),
            ("nnz", gs.tc_int),
            ("n_rows", gs.tc_int),
            ("n_cols", gs.tc_int),
        )
        tensors = {
            field_name: _require_device_tensor(
                getattr(self, field_name), expected_dtype=dtype, name=f"CooMatrix.{field_name}"
            )
            for field_name, dtype in specs
        }
        row, col, val = tensors["row"], tensors["col"], tensors["val"]
        nnz, n_rows, n_cols = tensors["nnz"], tensors["n_rows"], tensors["n_cols"]

        if row.ndim != 1 or col.ndim != 1 or val.ndim != 1:
            raise ValueError(
                f"CooMatrix row, col and val must be 1D, got shapes {tuple(row.shape)}, {tuple(col.shape)}, "
                f"{tuple(val.shape)}."
            )
        if row.shape != col.shape or row.shape != val.shape:
            raise ValueError(
                f"CooMatrix row, col and val must have equal capacity, got shapes {tuple(row.shape)}, "
                f"{tuple(col.shape)}, {tuple(val.shape)}."
            )
        if nnz.ndim != 0 or n_rows.ndim != 0 or n_cols.ndim != 0:
            raise ValueError(
                f"CooMatrix nnz, n_rows and n_cols must be rank-0 scalars, got ranks "
                f"{nnz.ndim}, {n_rows.ndim}, {n_cols.ndim}."
            )
        for field_name, tensor in tensors.items():
            object.__setattr__(self, field_name, tensor)

    @property
    def shape(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(n_rows, n_cols)` rank-0 device scalars."""
        return self.n_rows, self.n_cols

    @property
    def capacity(self) -> int:
        """Return the allocated buffer capacity of `row`, `col` and `val`."""
        return int(self.row.shape[0])


class TopoTransform:
    """Register reusable device-resident COO lineage buffers by topology channel."""

    def __init__(self) -> None:
        self._matrices: dict[str, CooMatrix] = {}
        self._connectivities: dict[str, torch.Tensor | None] = {}

    def register(self, channel: str, W: CooMatrix, connectivity: torch.Tensor | None = None) -> Self:
        """Register a channel lineage matrix and optional device connectivity buffer."""
        if not isinstance(channel, str) or len(channel) == 0:
            raise ValueError("Channel name must be a non-empty string.")
        if channel in self._matrices:
            raise ValueError(f"Channel {channel!r} is already registered.")
        if not isinstance(W, CooMatrix):
            raise TypeError(f"Lineage matrix W must be a CooMatrix, got {type(W).__name__}.")
        if channel == VERT and connectivity is not None:
            raise ValueError("Vertex lineage cannot carry connectivity.")

        conn_t: torch.Tensor | None = None
        if connectivity is not None:
            conn_t = _require_device_tensor(connectivity, expected_dtype=gs.tc_int, name=f"connectivity[{channel!r}]")
            if conn_t.ndim not in (1, 2):
                raise ValueError(f"Connectivity for channel {channel!r} must have rank 1 or 2, got rank {conn_t.ndim}.")
            arity = _KNOWN_ARITIES.get(channel)
            if arity is not None:
                if conn_t.ndim == 2 and conn_t.shape[1] != arity:
                    raise ValueError(
                        f"Connectivity for channel {channel!r} must have width {arity}, got shape {tuple(conn_t.shape)}."
                    )
                if conn_t.ndim == 1 and conn_t.shape[0] % arity != 0:
                    raise ValueError(
                        f"Flat connectivity for channel {channel!r} must have length divisible by {arity}, "
                        f"got {conn_t.shape[0]}."
                    )

        self._matrices[channel] = W
        self._connectivities[channel] = conn_t
        return self

    def channels(self) -> tuple[str, ...]:
        """Return registered channel names in registration order."""
        return tuple(self._matrices.keys())

    def has(self, channel: str) -> bool:
        """Return whether `channel` is registered on this transform."""
        return channel in self._matrices

    def matrix(self, channel: str) -> CooMatrix:
        """Return the `CooMatrix` registered for `channel`."""
        return self._matrices[channel]

    def connectivity(self, channel: str) -> torch.Tensor | None:
        """Return the connectivity tensor registered for `channel`, or None."""
        return self._connectivities[channel]


@dataclass(frozen=True)
class EntityTopology:
    """The topology of one cloth entity in one environment, with entity-local vertex indices on `gs.device`."""

    n_verts: int
    n_tris: int
    tris: torch.Tensor
    edges: torch.Tensor
    rest_pos: torch.Tensor
    epoch: int
    is_shared: bool


class ValidatedTransform(NamedTuple):
    """A topology transform validated on `gs.device`, holding defensively copied live COO prefixes."""

    wv_row: torch.Tensor
    wv_col: torch.Tensor
    wv_val: torch.Tensor
    wt_row: torch.Tensor
    wt_col: torch.Tensor
    wt_val: torch.Tensor
    new_tris: torch.Tensor
    new_rest_pos: torch.Tensor
    dominant_v_parent: torch.Tensor
    dominant_t_parent: torch.Tensor
    n_new_verts: int
    n_new_tris: int
    is_identity_topology: bool


def apply_coo_spmv(
    row: torch.Tensor,
    col: torch.Tensor,
    val: torch.Tensor,
    n_rows: int,
    src: torch.Tensor,
) -> torch.Tensor:
    """Compute sparse matrix-vector / matrix-matrix product `W @ src` on `gs.device` from live COO arrays."""
    with torch.inference_mode(False), torch.no_grad():
        src_t = _to_normal_tensor(src)
        out = torch.zeros((n_rows, *src_t.shape[1:]), dtype=src_t.dtype, device=src_t.device)
        if n_rows == 0 or row.numel() == 0:
            return out
        row_i64 = _to_normal_tensor(row).to(dtype=torch.int64)
        col_i64 = _to_normal_tensor(col).to(dtype=torch.int64)
        val_t = _to_normal_tensor(val).to(dtype=src_t.dtype)
        weights = val_t.reshape((-1,) + (1,) * (src_t.ndim - 1))
        out.index_add_(0, row_i64, weights * src_t[col_i64])
        return out


def validate_coo_matrix(
    W: CooMatrix,
    n_cols_expected: int,
    *,
    mode: Literal["vertex", "element"],
    validate: bool = True,
    tol: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, torch.Tensor]:
    """Validate a device `CooMatrix` on `gs.device` and return defensively copied live buffers + dominant parent.

    Structural checks (scalar bounds, capacity, row/col bounds, strict row-sorted uniqueness, finite non-negative
    weights, non-empty output rows) always run. Mathematical checks (convexity for `mode="vertex"`, positive row sum
    and column sum <= 1 + tol for `mode="element"`) run when `validate=True`.
    """
    if not isinstance(W, CooMatrix):
        raise TypeError(f"Expected CooMatrix, got {type(W).__name__}.")
    if mode not in ("vertex", "element"):
        raise ValueError(f"Unsupported COO validation mode {mode!r}; expected 'vertex' or 'element'.")

    with torch.inference_mode(False), torch.no_grad():
        nnz, n_rows, n_cols = torch.stack((W.nnz, W.n_rows, W.n_cols)).tolist()
        if nnz < 0 or nnz > W.capacity or n_rows < 0 or n_cols != n_cols_expected or n_rows > nnz:
            raise ValueError("Invalid COO scalar, capacity or empty output row")

        row = torch.empty((nnz,), dtype=gs.tc_int, device=gs.device)
        col = torch.empty((nnz,), dtype=gs.tc_int, device=gs.device)
        val = torch.empty((nnz,), dtype=gs.tc_float, device=gs.device)
        if nnz > 0:
            row.copy_(W.row[:nnz])
            col.copy_(W.col[:nnz])
            val.copy_(W.val[:nnz])

        if n_rows == 0:
            if nnz > 0:
                raise ValueError("Invalid COO parent index, row order, duplicate entry, weight or connectivity index")
            return row, col, val, 0, torch.empty((0,), dtype=gs.tc_int, device=gs.device)

        structural_bad = ((row < 0) | (row >= n_rows) | (col < 0) | (col >= n_cols)).any()
        structural_bad = structural_bad | (~torch.isfinite(val) | (val < 0.0)).any()
        if nnz > 1:
            strictly_sorted = (row[:-1] < row[1:]) | ((row[:-1] == row[1:]) & (col[:-1] < col[1:]))
            structural_bad = structural_bad | (~strictly_sorted).any()

        # Given non-decreasing row indices in [0, n_rows), every row is non-empty iff row spans 0..n_rows-1 without gaps.
        empty_row_bad = (row[0] != 0) | (row[-1] != n_rows - 1)
        if nnz > 1:
            empty_row_bad = empty_row_bad | ((row[1:] - row[:-1]) > 1).any()

        is_structural_bad, is_empty_row_bad = torch.stack((structural_bad, empty_row_bad)).tolist()
        if is_structural_bad:
            raise ValueError("Invalid COO parent index, row order, duplicate entry, weight or connectivity index")
        if is_empty_row_bad:
            raise ValueError("Invalid COO scalar, capacity or empty output row")

        row_i64 = row.to(dtype=torch.int64)
        col_i64 = col.to(dtype=torch.int64)

        if validate:
            row_sums = torch.zeros((n_rows,), dtype=gs.tc_float, device=gs.device)
            row_sums.index_add_(0, row_i64, val)
            if mode == "vertex":
                if bool(((row_sums - 1.0).abs() > tol).any().item()):
                    raise ValueError("Vertex lineage rows must be convex combinations summing to 1.")
            else:
                col_sums = torch.zeros((n_cols,), dtype=gs.tc_float, device=gs.device)
                col_sums.index_add_(0, col_i64, val)
                if bool(((row_sums <= 0.0).any() | (col_sums > 1.0 + tol).any()).item()):
                    raise ValueError(
                        "Element lineage must have strictly positive row sums and column sums at most 1 + tol."
                    )

        # Deterministic dominant parent: lowest column index among equal maxima (col is strictly ascending per row).
        row_max = torch.full((n_rows,), -float("inf"), dtype=gs.tc_float, device=gs.device)
        row_max.scatter_reduce_(0, row_i64, val, reduce="amax", include_self=False)
        entry_idx = torch.arange(nnz, dtype=torch.int64, device=gs.device)
        masked_idx = torch.where(val == row_max[row_i64], entry_idx, torch.full_like(entry_idx, nnz))
        first_k = torch.full((n_rows,), nnz, dtype=torch.int64, device=gs.device)
        first_k.scatter_reduce_(0, row_i64, masked_idx, reduce="amin", include_self=False)
        return row, col, val, int(n_rows), col[first_k].contiguous()


def _is_identity_coo(row: torch.Tensor, col: torch.Tensor, val: torch.Tensor, n_new: int, n_old: int) -> bool:
    """Check on `gs.device` whether a validated live COO prefix is the exact `n_old x n_old` identity."""
    if n_new != n_old or int(row.shape[0]) != n_old:
        return False
    if n_old == 0:
        return True
    arange = torch.arange(n_old, dtype=gs.tc_int, device=row.device)
    return bool(((row == arange).all() & (col == arange).all() & (val == 1.0).all()).item())


def validate_entity_transform(
    transform: TopoTransform,
    n_old_verts: int,
    n_old_tris: int,
    old_rest_pos: torch.Tensor,
    old_tris: torch.Tensor,
    *,
    old_is_fixed: torch.Tensor | None = None,
    registry: TopoChannelRegistry | None = None,
    validate: bool = True,
    tol: float = 1e-6,
) -> ValidatedTransform:
    """Validate a Rev 10 `TopoTransform` for one cloth/shell entity purely on `gs.device`."""
    if not isinstance(transform, TopoTransform):
        raise TypeError(f"Expected TopoTransform, got {type(transform).__name__}.")

    reg = _DEFAULT_CHANNEL_REGISTRY if registry is None else registry
    for ch in transform.channels():
        reg.resolve_channel(ch)

    if not transform.has(VERT) or not transform.has(TRI):
        raise ValueError("Shell topology transform must register both 'vert' and 'tri' channels.")

    for ch in transform.channels():
        if ch not in (VERT, TRI):
            extra_W = transform.matrix(ch)
            extra_nnz, extra_rows = torch.stack((extra_W.nnz, extra_W.n_rows)).tolist()
            if extra_nnz != 0 or extra_rows != 0:
                raise ValueError(f"Unsupported non-empty topology channel {ch!r} for shell entity.")

    old_rest_pos_t = _require_device_tensor(old_rest_pos, expected_dtype=gs.tc_float, name="old_rest_pos")
    old_tris_t = _require_device_tensor(old_tris, expected_dtype=gs.tc_int, name="old_tris")
    assert old_rest_pos_t.shape == (n_old_verts, 3) and old_tris_t.shape == (n_old_tris, 3)
    old_fixed_t = (
        _require_device_tensor(old_is_fixed, expected_dtype=gs.tc_bool, name="old_is_fixed")
        if old_is_fixed is not None
        else None
    )
    if old_fixed_t is not None:
        assert old_fixed_t.shape == (n_old_verts,)

    wv_row, wv_col, wv_val, n_new_verts, dominant_v_parent = validate_coo_matrix(
        transform.matrix(VERT), n_old_verts, mode="vertex", validate=validate, tol=tol
    )
    wt_row, wt_col, wt_val, n_new_tris, dominant_t_parent = validate_coo_matrix(
        transform.matrix(TRI), n_old_tris, mode="element", validate=validate, tol=tol
    )

    conn_tri = transform.connectivity(TRI)
    with torch.inference_mode(False), torch.no_grad():
        if conn_tri is None:
            if n_new_tris > 0:
                raise ValueError("Invalid COO scalar, capacity or empty output row")
            new_tris = torch.empty((0, 3), dtype=gs.tc_int, device=gs.device)
        else:
            if conn_tri.ndim == 2:
                if conn_tri.shape[1] != 3 or conn_tri.shape[0] < n_new_tris:
                    raise ValueError("Invalid COO scalar, capacity or empty output row")
                raw_tris = conn_tri[:n_new_tris]
            else:
                if conn_tri.shape[0] < 3 * n_new_tris:
                    raise ValueError("Invalid COO scalar, capacity or empty output row")
                raw_tris = conn_tri[: 3 * n_new_tris].reshape(n_new_tris, 3)
            new_tris = torch.empty((n_new_tris, 3), dtype=gs.tc_int, device=gs.device)
            if n_new_tris > 0:
                new_tris.copy_(raw_tris)

        if n_new_tris > 0:
            oob_tris = ((new_tris < 0) | (new_tris >= n_new_verts)).any()
            repeated_vert = (
                (new_tris[:, 0] == new_tris[:, 1])
                | (new_tris[:, 1] == new_tris[:, 2])
                | (new_tris[:, 2] == new_tris[:, 0])
            ).any()
            is_oob, is_rep = torch.stack((oob_tris, repeated_vert)).tolist()
            if is_oob:
                raise ValueError("Invalid COO parent index, row order, duplicate entry, weight or connectivity index")
            if is_rep:
                raise ValueError("Degenerate edge, triangle or tetrahedron")
            if int(torch.unique(torch.sort(new_tris, dim=1).values, dim=0).shape[0]) != n_new_tris:
                raise ValueError("Duplicate edge, triangle or tetrahedron")

        new_rest_pos = apply_coo_spmv(wv_row, wv_col, wv_val, n_new_verts, old_rest_pos_t)
        if n_new_verts > 0 and not bool(torch.isfinite(new_rest_pos).all().item()):
            raise ValueError("New rest positions must be finite.")

        if validate:
            if n_new_tris > 0:
                e_a = new_rest_pos[new_tris[:, 1].to(torch.int64)] - new_rest_pos[new_tris[:, 0].to(torch.int64)]
                e_b = new_rest_pos[new_tris[:, 2].to(torch.int64)] - new_rest_pos[new_tris[:, 0].to(torch.int64)]
                areas = 0.5 * torch.linalg.vector_norm(torch.linalg.cross(e_a, e_b, dim=-1), dim=-1)
                if not bool((areas > 0.0).all().item()):
                    raise ValueError("Degenerate edge, triangle or tetrahedron in rest geometry")

            if n_new_verts > 0:
                is_referenced = torch.zeros((n_new_verts,), dtype=gs.tc_bool, device=gs.device)
                if n_new_tris > 0:
                    is_referenced[new_tris.reshape(-1).to(torch.int64)] = True
                if old_fixed_t is not None:
                    old_fixed_n = _to_normal_tensor(old_fixed_t)
                    has_unfixed_parent = (wv_val > 0.0) & (~old_fixed_n[wv_col.to(torch.int64)])
                    unfixed_count = torch.zeros((n_new_verts,), dtype=gs.tc_int, device=gs.device)
                    unfixed_count.index_add_(0, wv_row.to(torch.int64), has_unfixed_parent.to(dtype=gs.tc_int))
                    has_stranded = bool((~is_referenced & (unfixed_count > 0)).any().item())
                else:
                    has_stranded = bool((~is_referenced).any().item())
                if has_stranded:
                    raise ValueError("Stranded non-fixed vertex without incident elements")

        is_identity = (
            _is_identity_coo(wv_row, wv_col, wv_val, n_new_verts, n_old_verts)
            and _is_identity_coo(wt_row, wt_col, wt_val, n_new_tris, n_old_tris)
            and bool(torch.equal(new_tris, _to_normal_tensor(old_tris_t)))
        )

    return ValidatedTransform(
        wv_row=wv_row,
        wv_col=wv_col,
        wv_val=wv_val,
        wt_row=wt_row,
        wt_col=wt_col,
        wt_val=wt_val,
        new_tris=new_tris,
        new_rest_pos=new_rest_pos,
        dominant_v_parent=dominant_v_parent,
        dominant_t_parent=dominant_t_parent,
        n_new_verts=n_new_verts,
        n_new_tris=n_new_tris,
        is_identity_topology=is_identity,
    )


def unique_sorted_edges(tris: torch.Tensor) -> torch.Tensor:
    """Return unique sorted undirected edges `(n_edges, 2)` of triangle tensor `tris` on `gs.device`."""
    with torch.inference_mode(False), torch.no_grad():
        tris_t = _to_normal_tensor(tris)
        device = tris_t.device
        if int(tris_t.shape[0]) == 0:
            return torch.empty((0, 2), dtype=gs.tc_int, device=device)
        e_a = torch.stack((tris_t[:, 0], tris_t[:, 1], tris_t[:, 2]), dim=1).reshape(-1)
        e_b = torch.stack((tris_t[:, 1], tris_t[:, 2], tris_t[:, 0]), dim=1).reshape(-1)
        keys = (torch.minimum(e_a, e_b).to(torch.int64) << 32) | torch.maximum(e_a, e_b).to(torch.int64)
        unique_keys = torch.unique(keys, sorted=True)
        return torch.stack(
            ((unique_keys >> 32).to(dtype=gs.tc_int), (unique_keys & 0xFFFFFFFF).to(dtype=gs.tc_int)), dim=-1
        ).contiguous()


class DerivedShellRegion(NamedTuple):
    """Rest data of a cloth shell entity derived on `gs.device`, with entity-local vertex, edge and tri indices."""

    vertices_mass: torch.Tensor
    vertices_area_weight: torch.Tensor
    edges_verts_idx: torch.Tensor
    edges_area_weight: torch.Tensor
    edges_rest_length_sq: torch.Tensor
    edges_owned_verts_idx: torch.Tensor
    triangles_verts_idx: torch.Tensor
    triangles_rest_inv: torch.Tensor
    triangles_volume: torch.Tensor
    triangles_area_weight: torch.Tensor
    triangles_owned_edges_idx: torch.Tensor
    quadratic_hinges_verts_idx: torch.Tensor
    quadratic_hinges_bending_form: torch.Tensor
    quadratic_hinges_stiffness: torch.Tensor
    dihedral_hinges_verts_idx: torch.Tensor
    dihedral_hinges_rest_angle: torch.Tensor
    dihedral_hinges_weight: torch.Tensor
    dihedral_hinges_stiffness: torch.Tensor
    source_rest_pos: torch.Tensor
    thickness: float
    rho: float
    bending: str | None
    bending_E: float


def _tc_z_to_R_transpose(unit_normals: torch.Tensor) -> torch.Tensor:
    """Compute the transpose of `gu.z_to_R(unit_normals)` on `gs.device`, matching the `-z` antiparallel convention."""
    vx, vy, vz = unit_normals[:, 0], unit_normals[:, 1], unit_normals[:, 2]
    f = torch.where(
        vz >= 0.0,
        1.0 / torch.clamp(1.0 + vz, min=1e-30),
        (1.0 - vz) / torch.clamp(vx * vx + vy * vy, min=1e-30),
    )
    f_xy = -f * vx * vy
    rotations = torch.stack(
        (
            torch.stack((1.0 - f * vx * vx, f_xy, -vx), dim=-1),
            torch.stack((f_xy, 1.0 - f * vy * vy, -vy), dim=-1),
            torch.stack((vx, vy, vz), dim=-1),
        ),
        dim=1,
    )
    anti = (vz + 1.0) < 1e-12
    if bool(anti.any().item()):
        flip = torch.diag(torch.tensor([-1.0, -1.0, 1.0], dtype=unit_normals.dtype, device=unit_normals.device))
        rotations = torch.where(anti[:, None, None], flip[None, :, :], rotations)
    return rotations


def _inv_2x2(m: torch.Tensor) -> torch.Tensor:
    """Analytical inverse of batched 2x2 matrices `(N, 2, 2)` on `gs.device`."""
    a, b, c, d = m[:, 0, 0], m[:, 0, 1], m[:, 1, 0], m[:, 1, 1]
    inv_det = 1.0 / (a * d - b * c)
    return torch.stack(
        (torch.stack((d * inv_det, -b * inv_det), dim=-1), torch.stack((-c * inv_det, a * inv_det), dim=-1)), dim=1
    )


def derive_shell_region(
    rest_pos: torch.Tensor,
    tris: torch.Tensor,
    *,
    thickness: float,
    rho: float,
    bending: str | None,
    bending_E: float,
) -> DerivedShellRegion:
    """Derive all cloth shell rest quantities purely on `gs.device` from `rest_pos` and `tris`."""
    with torch.inference_mode(False), torch.no_grad():
        rest_pos_t = _to_normal_tensor(_require_device_tensor(rest_pos, expected_dtype=gs.tc_float, name="rest_pos"))
        tris_t = _to_normal_tensor(_require_device_tensor(tris, expected_dtype=gs.tc_int, name="tris"))
        device = gs.device
        n_vertices, n_tris = int(rest_pos_t.shape[0]), int(tris_t.shape[0])

        qh_verts = torch.empty((0, 4), dtype=gs.tc_int, device=device)
        qh_form = torch.empty((0, 4, 4), dtype=gs.tc_float, device=device)
        qh_k = torch.empty((0,), dtype=gs.tc_float, device=device)
        dh_verts = torch.empty((0, 4), dtype=gs.tc_int, device=device)
        dh_angle = torch.empty((0,), dtype=gs.tc_float, device=device)
        dh_weight = torch.empty((0,), dtype=gs.tc_float, device=device)
        dh_k = torch.empty((0,), dtype=gs.tc_float, device=device)

        if n_tris == 0:
            if n_vertices > 0:
                raise ValueError("Every vertex of a shell must belong to a triangle.")
            empty_f = torch.empty((0,), dtype=gs.tc_float, device=device)
            return DerivedShellRegion(
                vertices_mass=empty_f,
                vertices_area_weight=empty_f.clone(),
                edges_verts_idx=torch.empty((0, 2), dtype=gs.tc_int, device=device),
                edges_area_weight=empty_f.clone(),
                edges_rest_length_sq=empty_f.clone(),
                edges_owned_verts_idx=torch.empty((0, 2), dtype=gs.tc_int, device=device),
                triangles_verts_idx=torch.empty((0, 3), dtype=gs.tc_int, device=device),
                triangles_rest_inv=torch.empty((0, 2, 2), dtype=gs.tc_float, device=device),
                triangles_volume=empty_f.clone(),
                triangles_area_weight=empty_f.clone(),
                triangles_owned_edges_idx=torch.empty((0, 3), dtype=gs.tc_int, device=device),
                quadratic_hinges_verts_idx=qh_verts,
                quadratic_hinges_bending_form=qh_form,
                quadratic_hinges_stiffness=qh_k,
                dihedral_hinges_verts_idx=dh_verts,
                dihedral_hinges_rest_angle=dh_angle,
                dihedral_hinges_weight=dh_weight,
                dihedral_hinges_stiffness=dh_k,
                source_rest_pos=rest_pos_t.clone(),
                thickness=float(thickness),
                rho=float(rho),
                bending=bending,
                bending_E=float(bending_E),
            )

        t0, t1, t2 = tris_t[:, 0].to(torch.int64), tris_t[:, 1].to(torch.int64), tris_t[:, 2].to(torch.int64)
        edge_a = rest_pos_t[t1] - rest_pos_t[t0]
        edge_b = rest_pos_t[t2] - rest_pos_t[t0]
        normals = torch.linalg.cross(edge_a, edge_b, dim=-1)
        areas = 0.5 * torch.linalg.vector_norm(normals, dim=-1)
        if not bool((areas > 0.0).all().item()):
            raise ValueError("Shell triangles must have a positive rest area.")

        rotations = _tc_z_to_R_transpose(normals / (2.0 * areas[:, None]))
        rest_edges = torch.stack(
            (torch.bmm(rotations, edge_a.unsqueeze(-1)), torch.bmm(rotations, edge_b.unsqueeze(-1))), dim=-1
        )[:, :2, 0, :]
        triangles_rest_inv = _inv_2x2(rest_edges)

        tris_flat_i64 = tris_t.reshape(-1).to(torch.int64)
        vertices_mass = torch.zeros((n_vertices,), dtype=gs.tc_float, device=device)
        vertices_mass.index_add_(
            0, tris_flat_i64, (2.0 * thickness * rho / 3.0 * areas)[:, None].expand(-1, 3).reshape(-1)
        )

        # Single stable sort of 64-bit packed undirected corner edges drives both unique edges and interior hinges.
        corners = torch.stack((tris_t, tris_t.roll(-1, dims=1), tris_t.roll(-2, dims=1)), dim=1).reshape(-1, 3)
        c_e0 = torch.minimum(corners[:, 0], corners[:, 1])
        c_e1 = torch.maximum(corners[:, 0], corners[:, 1])
        sorted_keys, order = torch.sort((c_e0.to(torch.int64) << 32) | c_e1.to(torch.int64), stable=True)
        unique_keys, edges_count = torch.unique_consecutive(sorted_keys, return_counts=True)
        n_edges = int(unique_keys.shape[0])
        edges_start = torch.cumsum(edges_count, dim=0) - edges_count

        edges_verts_idx = torch.stack(
            ((unique_keys >> 32).to(dtype=gs.tc_int), (unique_keys & 0xFFFFFFFF).to(dtype=gs.tc_int)), dim=-1
        ).contiguous()
        edges_inverse = torch.empty_like(order)
        edges_inverse[order] = torch.repeat_interleave(
            torch.arange(n_edges, dtype=torch.int64, device=device), edges_count
        )

        interior_starts = edges_start[edges_count == 2]
        n_interior = int(interior_starts.shape[0])
        rigidity = bending_E * (2.0 * thickness) ** 3 / 12.0
        if n_interior > 0 and bending_E > 0.0 and bending in ("quadratic", "hinge"):
            first, second = order[interior_starts], order[interior_starts + 1]
            edge0, edge1 = c_e0[first], c_e1[first]
            wing0, wing1 = corners[first, 2], corners[second, 2]
            x_i, x_j = rest_pos_t[edge0.to(torch.int64)], rest_pos_t[edge1.to(torch.int64)]
            x_k, x_l = rest_pos_t[wing0.to(torch.int64)], rest_pos_t[wing1.to(torch.int64)]

            if bending == "quadratic":
                cots: list[torch.Tensor] = []
                for u, v in (
                    (x_j - x_i, x_k - x_i),
                    (x_j - x_i, x_l - x_i),
                    (x_i - x_j, x_k - x_j),
                    (x_i - x_j, x_l - x_j),
                ):
                    cn = torch.linalg.vector_norm(torch.linalg.cross(u, v, dim=-1), dim=-1)
                    cots.append(torch.where(cn > 1e-30, (u * v).sum(dim=-1) / torch.clamp(cn, min=1e-30), 0.0))
                c01, c02, c03, c04 = cots
                K0 = torch.stack((c03 + c04, c01 + c02, -c01 - c03, -c02 - c04), dim=-1)
                area_sum_q = 0.5 * (
                    torch.linalg.vector_norm(torch.linalg.cross(x_j - x_i, x_k - x_i, dim=-1), dim=-1)
                    + torch.linalg.vector_norm(torch.linalg.cross(x_j - x_i, x_l - x_i, dim=-1), dim=-1)
                )
                bending_form = torch.where(
                    (area_sum_q > 1e-30)[:, None, None],
                    K0[:, :, None] * K0[:, None, :] / torch.clamp(area_sum_q, min=1e-30)[:, None, None],
                    torch.zeros((n_interior, 4, 4), dtype=gs.tc_float, device=device),
                )
                is_quad = (bending_form != 0.0).any(dim=-1).any(dim=-1)
                qh_verts = torch.stack((edge0, edge1, wing0, wing1), dim=-1)[is_quad].contiguous()
                qh_form = bending_form[is_quad].contiguous()
                qh_k = torch.full((int(qh_verts.shape[0]),), rigidity, dtype=gs.tc_float, device=device)
            else:
                normal0 = torch.linalg.cross(x_i - x_k, x_j - x_k, dim=-1)
                normal1 = torch.linalg.cross(x_j - x_l, x_i - x_l, dim=-1)
                hinge_edge = x_j - x_i
                area_sum_d = 0.5 * (
                    torch.linalg.vector_norm(normal0, dim=-1) + torch.linalg.vector_norm(normal1, dim=-1)
                )
                weight = torch.where(
                    area_sum_d > 1e-30,
                    (hinge_edge * hinge_edge).sum(dim=-1) / torch.clamp(area_sum_d, min=1e-30),
                    0.0,
                )
                rest_angle = torch.atan2(
                    (torch.linalg.cross(normal0, normal1, dim=-1) * hinge_edge).sum(dim=-1)
                    / torch.linalg.vector_norm(hinge_edge, dim=-1),
                    (normal0 * normal1).sum(dim=-1),
                )
                is_dih = weight > 0.0
                dh_verts = torch.stack((wing0, edge0, edge1, wing1), dim=-1)[is_dih].contiguous()
                dh_angle = rest_angle[is_dih].contiguous()
                dh_weight = weight[is_dih].contiguous()
                dh_k = torch.full((int(dh_verts.shape[0]),), 0.5 * rigidity, dtype=gs.tc_float, device=device)

        # Contact surface area weights
        vertices_area_weight = torch.zeros((n_vertices,), dtype=gs.tc_float, device=device)
        vertices_area_weight.index_add_(0, tris_flat_i64, (areas / 3.0)[:, None].expand(-1, 3).reshape(-1))
        edges_area_weight = torch.zeros((n_edges,), dtype=gs.tc_float, device=device)
        edges_area_weight.index_add_(0, edges_inverse, (areas / 3.0).repeat_interleave(3))
        edge_diff = (
            rest_pos_t[edges_verts_idx[:, 1].to(torch.int64)] - rest_pos_t[edges_verts_idx[:, 0].to(torch.int64)]
        )
        edges_rest_length_sq = (edge_diff * edge_diff).sum(dim=-1)

        # Broad-phase ownership: lowest-index incident edge owns each vertex; lowest-index incident tri owns each edge.
        vertices_owner = torch.full((n_vertices,), n_edges, dtype=gs.tc_int, device=device)
        edge_ids = torch.arange(n_edges, dtype=gs.tc_int, device=device)
        vertices_owner.scatter_reduce_(
            0,
            edges_verts_idx.reshape(-1).to(torch.int64),
            edge_ids[:, None].expand(-1, 2).reshape(-1),
            reduce="amin",
            include_self=True,
        )
        if bool((vertices_owner == n_edges).any().item()):
            raise ValueError("Every vertex of a shell must belong to a triangle.")
        edges_owned_verts_idx = torch.where(
            vertices_owner[edges_verts_idx.to(torch.int64)] == edge_ids[:, None], edges_verts_idx, -1
        )

        triangles_edges = edges_inverse.reshape(n_tris, 3).to(dtype=gs.tc_int)
        edges_owner = torch.full((n_edges,), n_tris, dtype=gs.tc_int, device=device)
        tri_ids = torch.arange(n_tris, dtype=gs.tc_int, device=device)
        edges_owner.scatter_reduce_(
            0,
            triangles_edges.reshape(-1).to(torch.int64),
            tri_ids[:, None].expand(-1, 3).reshape(-1),
            reduce="amin",
            include_self=True,
        )
        triangles_owned_edges_idx = torch.where(
            edges_owner[triangles_edges.to(torch.int64)] == tri_ids[:, None], triangles_edges, -1
        )

        return DerivedShellRegion(
            vertices_mass=vertices_mass,
            vertices_area_weight=vertices_area_weight,
            edges_verts_idx=edges_verts_idx,
            edges_area_weight=edges_area_weight,
            edges_rest_length_sq=edges_rest_length_sq,
            edges_owned_verts_idx=edges_owned_verts_idx,
            triangles_verts_idx=tris_t.clone(),
            triangles_rest_inv=triangles_rest_inv,
            triangles_volume=2.0 * areas * thickness,
            triangles_area_weight=areas,
            triangles_owned_edges_idx=triangles_owned_edges_idx,
            quadratic_hinges_verts_idx=qh_verts,
            quadratic_hinges_bending_form=qh_form,
            quadratic_hinges_stiffness=qh_k,
            dihedral_hinges_verts_idx=dh_verts,
            dihedral_hinges_rest_angle=dh_angle,
            dihedral_hinges_weight=dh_weight,
            dihedral_hinges_stiffness=dh_k,
            source_rest_pos=rest_pos_t.clone(),
            thickness=float(thickness),
            rho=float(rho),
            bending=bending,
            bending_E=float(bending_E),
        )


def validate_derived_shell_region(
    derived: object,
    transform: ValidatedTransform,
    *,
    thickness: float,
    rho: float,
    bending: str | None = None,
    bending_E: float = 0.0,
    check_bending: bool = True,
) -> DerivedShellRegion:
    """Validate that a cached `DerivedShellRegion` matches `transform` and shell parameters on `gs.device`."""
    if not isinstance(derived, DerivedShellRegion):
        raise ValueError(f"Expected DerivedShellRegion, got {type(derived).__name__}.")

    exp_dev = _device_key(gs.device)
    n_v, n_t = transform.n_new_verts, transform.n_new_tris
    if not isinstance(derived.edges_verts_idx, torch.Tensor) or derived.edges_verts_idx.ndim != 2:
        raise ValueError("DerivedShellRegion.edges_verts_idx must be a 2D tensor.")
    if not isinstance(derived.quadratic_hinges_verts_idx, torch.Tensor) or derived.quadratic_hinges_verts_idx.ndim != 2:
        raise ValueError("DerivedShellRegion.quadratic_hinges_verts_idx must be a 2D tensor.")
    if not isinstance(derived.dihedral_hinges_verts_idx, torch.Tensor) or derived.dihedral_hinges_verts_idx.ndim != 2:
        raise ValueError("DerivedShellRegion.dihedral_hinges_verts_idx must be a 2D tensor.")

    n_e = int(derived.edges_verts_idx.shape[0])
    n_qh = int(derived.quadratic_hinges_verts_idx.shape[0])
    n_dh = int(derived.dihedral_hinges_verts_idx.shape[0])
    specs: tuple[tuple[str, torch.dtype, tuple[int, ...]], ...] = (
        ("source_rest_pos", gs.tc_float, (n_v, 3)),
        ("vertices_mass", gs.tc_float, (n_v,)),
        ("vertices_area_weight", gs.tc_float, (n_v,)),
        ("edges_verts_idx", gs.tc_int, (n_e, 2)),
        ("edges_area_weight", gs.tc_float, (n_e,)),
        ("edges_rest_length_sq", gs.tc_float, (n_e,)),
        ("edges_owned_verts_idx", gs.tc_int, (n_e, 2)),
        ("triangles_verts_idx", gs.tc_int, (n_t, 3)),
        ("triangles_rest_inv", gs.tc_float, (n_t, 2, 2)),
        ("triangles_volume", gs.tc_float, (n_t,)),
        ("triangles_area_weight", gs.tc_float, (n_t,)),
        ("triangles_owned_edges_idx", gs.tc_int, (n_t, 3)),
        ("quadratic_hinges_verts_idx", gs.tc_int, (n_qh, 4)),
        ("quadratic_hinges_bending_form", gs.tc_float, (n_qh, 4, 4)),
        ("quadratic_hinges_stiffness", gs.tc_float, (n_qh,)),
        ("dihedral_hinges_verts_idx", gs.tc_int, (n_dh, 4)),
        ("dihedral_hinges_rest_angle", gs.tc_float, (n_dh,)),
        ("dihedral_hinges_weight", gs.tc_float, (n_dh,)),
        ("dihedral_hinges_stiffness", gs.tc_float, (n_dh,)),
    )
    for name, exp_dtype, exp_shape in specs:
        t = getattr(derived, name)
        if not isinstance(t, torch.Tensor):
            raise ValueError(f"DerivedShellRegion.{name} must be a torch.Tensor, got {type(t).__name__}.")
        if _device_key(t.device) != exp_dev:
            raise ValueError(f"DerivedShellRegion.{name} must reside on {gs.device}, got {t.device}.")
        if t.dtype != exp_dtype:
            raise ValueError(f"DerivedShellRegion.{name} must have dtype {exp_dtype}, got {t.dtype}.")
        if tuple(t.shape) != exp_shape:
            raise ValueError(f"DerivedShellRegion.{name} must have shape {exp_shape}, got {tuple(t.shape)}.")

    with torch.inference_mode(False), torch.no_grad():
        if not bool(torch.equal(derived.triangles_verts_idx, transform.new_tris)):
            raise ValueError("DerivedShellRegion.triangles_verts_idx does not match transform.new_tris.")
        if not bool(torch.equal(derived.source_rest_pos, transform.new_rest_pos)):
            raise ValueError("DerivedShellRegion.source_rest_pos does not match transform.new_rest_pos.")
        if derived.thickness != float(thickness) or derived.rho != float(rho):
            raise ValueError("DerivedShellRegion thickness or rho does not match expected shell parameters.")
        if check_bending and (derived.bending != bending or derived.bending_E != float(bending_E)):
            raise ValueError("DerivedShellRegion bending or bending_E does not match expected shell parameters.")

    return derived
