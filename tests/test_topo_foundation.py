import math
import random

import numpy as np
import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

import quadrants as qd

import genesis as gs

import gs_ipc
from gs_ipc.coupler.contact_system import surface_area_weights
from gs_ipc.coupler.fem_system import FEMShell, build_fem_shell_rest
from gs_ipc.ipc.broad_phase import get_ef_topology
from gs_ipc.topo import (
    EDGE,
    TET,
    TRI,
    VERT,
    CooMatrix,
    CowColumn,
    EntityTopology,
    RangeWorkSchedule,
    RangeWorkScheduleState,
    RegionRegistry,
    TopoChannelRegistry,
    TopoTransform,
    apply_coo_spmv,
    derive_shell_region,
    func_cow_slice,
    func_resolve_work_item,
    unique_sorted_edges,
    validate_coo_matrix,
    validate_entity_transform,
)
from genesis.utils.mesh import create_grid

from .utils.assertions import assert_allclose, assert_equal


def _i32(data, *, device=None) -> torch.Tensor:
    return torch.tensor(data, dtype=gs.tc_int, device=gs.device if device is None else device)


def _f(data, *, device=None) -> torch.Tensor:
    return torch.tensor(data, dtype=gs.tc_float, device=gs.device if device is None else device)


def _make_coo(rows, cols, vals, n_rows: int, n_cols: int, *, capacity: int | None = None) -> CooMatrix:
    nnz = len(rows)
    cap = nnz if capacity is None else capacity
    assert cap >= nnz
    row_buf = torch.full((cap,), -1, dtype=gs.tc_int, device=gs.device)
    col_buf = torch.full((cap,), -1, dtype=gs.tc_int, device=gs.device)
    val_buf = torch.full((cap,), -99.0, dtype=gs.tc_float, device=gs.device)
    if nnz > 0:
        row_buf[:nnz] = _i32(rows)
        col_buf[:nnz] = _i32(cols)
        val_buf[:nnz] = _f(vals)
    return CooMatrix(
        row=row_buf,
        col=col_buf,
        val=val_buf,
        nnz=_i32(nnz),
        n_rows=_i32(n_rows),
        n_cols=_i32(n_cols),
    )


def _make_identity_coo(n: int, *, capacity: int | None = None) -> CooMatrix:
    idx = list(range(n))
    return _make_coo(idx, idx, [1.0] * n, n, n, capacity=capacity)


class _DLPackWrapper:
    """Minimal DLPack producer wrapping a torch.Tensor to test same-device DLPack ingestion."""

    def __init__(self, tensor: torch.Tensor, *, override_device: tuple[int, int] | None = None) -> None:
        self._tensor = tensor
        self._override_device = override_device

    def __dlpack__(self, stream=None):
        return self._tensor.__dlpack__(stream=stream)

    def __dlpack_device__(self):
        if self._override_device is not None:
            return self._override_device
        return self._tensor.__dlpack_device__()


class _AllocCounterMode(TorchDispatchMode):
    """Counts aten tensor-creation ops inside a critical Phase 3 section."""

    _ALLOC_OPS = frozenset(
        {
            torch.ops.aten.empty.memory_format,
            torch.ops.aten.empty_strided.default,
            torch.ops.aten.zeros.default,
            torch.ops.aten.ones.default,
            torch.ops.aten.full.default,
            torch.ops.aten.clone.default,
            torch.ops.aten._to_copy.default,
        }
    )

    def __init__(self) -> None:
        super().__init__()
        self.alloc_ops: list[str] = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = {} if kwargs is None else kwargs
        if func in self._ALLOC_OPS:
            self.alloc_ops.append(str(func))
        return func(*args, **kwargs)


def test_rev10_public_exports_and_channel_registry():
    # Top-level gs_ipc exports all frozen Rev 10 symbols
    for sym in ("VERT", "EDGE", "TRI", "TET", "CooMatrix", "TopoChannelRegistry", "TopoTransform", "EntityTopology"):
        assert getattr(gs_ipc, sym) is not None

    reg = TopoChannelRegistry()
    assert reg.channels() == (VERT, EDGE, TRI, TET)
    assert [reg.resolve_channel(c) for c in (VERT, EDGE, TRI, TET)] == [0, 1, 2, 3]
    assert [reg.arity_of(c) for c in (VERT, EDGE, TRI, TET)] == [0, 2, 3, 4]

    # Verify exact 64-bit FNV-1a UIDs against independent formula
    for name in (VERT, EDGE, TRI, TET):
        h = 0xCBF29CE484222325
        for b in name.encode("utf-8"):
            h = ((h ^ b) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
        assert reg.uid_of(name) == h

    # Custom channel registration
    cid = reg.register_channel("quad", 4)
    assert cid == 4
    assert reg.resolve_channel("quad") == 4
    assert reg.arity_of("quad") == 4
    assert reg.channels() == (VERT, EDGE, TRI, TET, "quad")

    with pytest.raises(ValueError):
        reg.register_channel("quad", 4)
    with pytest.raises(ValueError):
        reg.register_channel("", 2)
    with pytest.raises(ValueError):
        reg.register_channel("neg", -1)
    with pytest.raises(ValueError):
        reg.resolve_channel("unknown")
    with pytest.raises(ValueError):
        reg.uid_of("unknown")
    with pytest.raises(ValueError):
        reg.arity_of("unknown")


def test_coo_matrix_and_topo_transform_contract():
    # Fixed-capacity slack buffers with nnz < capacity
    W = _make_coo([0, 1], [0, 1], [1.0, 1.0], 2, 2, capacity=8)
    assert W.capacity == 8
    n_rows_t, n_cols_t = W.shape
    assert int(n_rows_t.item()) == 2 and int(n_cols_t.item()) == 2

    # Same-device DLPack wrapper is accepted and normalized to torch.Tensor on gs.device
    W_dl = CooMatrix(
        row=_DLPackWrapper(_i32([0, 1])),
        col=_DLPackWrapper(_i32([0, 1])),
        val=_DLPackWrapper(_f([1.0, 1.0])),
        nnz=_DLPackWrapper(_i32(2)),
        n_rows=_DLPackWrapper(_i32(2)),
        n_cols=_DLPackWrapper(_i32(2)),
    )
    assert isinstance(W_dl.row, torch.Tensor) and W_dl.row.device == gs.device

    # Reject NumPy, Python lists, tuples, scalars
    base_kwargs = dict(row=_i32([0]), col=_i32([0]), val=_f([1.0]), nnz=_i32(1), n_rows=_i32(1), n_cols=_i32(1))
    for bad_row in (np.array([0], dtype=np.int32), [0], (0,), 0):
        with pytest.raises(TypeError):
            CooMatrix(**{**base_kwargs, "row": bad_row})
    for bad_nnz in (np.array(1, dtype=np.int32), 1, 1.0, [1]):
        with pytest.raises(TypeError):
            CooMatrix(**{**base_kwargs, "nnz": bad_nnz})

    # Reject wrong dtypes (int64 for integer fields, wrong float precision for val)
    with pytest.raises(TypeError):
        CooMatrix(**{**base_kwargs, "row": torch.tensor([0], dtype=torch.int64, device=gs.device)})
    with pytest.raises(TypeError):
        CooMatrix(**{**base_kwargs, "nnz": torch.tensor(1, dtype=torch.int64, device=gs.device)})
    wrong_float = torch.float32 if gs.tc_float == torch.float64 else torch.float64
    with pytest.raises(TypeError):
        CooMatrix(**{**base_kwargs, "val": torch.tensor([1.0], dtype=wrong_float, device=gs.device)})

    # Reject wrong device (CPU tensor on GPU backend, or mismatched DLPack device code)
    if gs.device.type == "cuda":
        with pytest.raises(TypeError):
            CooMatrix(**{**base_kwargs, "row": torch.tensor([0], dtype=gs.tc_int, device="cpu")})
    wrong_dl_dev = (1, 0) if gs.device.type == "cuda" else (2, 0)
    with pytest.raises(TypeError):
        CooMatrix(**{**base_kwargs, "row": _DLPackWrapper(_i32([0]), override_device=wrong_dl_dev)})

    # Reject wrong ranks and mismatched capacities
    with pytest.raises(ValueError):
        CooMatrix(**{**base_kwargs, "row": _i32([[0]])})
    with pytest.raises(ValueError):
        CooMatrix(**{**base_kwargs, "col": _i32([0, 1])})
    with pytest.raises(ValueError):
        CooMatrix(**{**base_kwargs, "nnz": _i32([1])})

    # TopoTransform.register rules
    tris_2d = _i32([[0, 1, 2]])
    tris_1d = _i32([0, 1, 2])
    tf = TopoTransform().register(VERT, W).register(TRI, W, tris_2d)
    assert tf.channels() == (VERT, TRI)
    assert tf.has(VERT) and tf.has(TRI) and not tf.has(EDGE)
    assert tf.matrix(VERT) is W
    assert tf.connectivity(VERT) is None
    assert tf.connectivity(TRI) is tris_2d

    # Flat 1D connectivity and DLPack connectivity accepted
    tf_flat = TopoTransform().register(VERT, W).register(TRI, W, _DLPackWrapper(tris_1d))
    assert tf_flat.connectivity(TRI) is not None and tf_flat.connectivity(TRI).shape == (3,)

    # Rejections on TopoTransform.register
    with pytest.raises(ValueError):
        TopoTransform().register("", W)
    with pytest.raises(ValueError):
        TopoTransform().register(VERT, W).register(VERT, W)
    with pytest.raises(TypeError):
        TopoTransform().register(VERT, "not_a_coo")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="cannot carry connectivity"):
        TopoTransform().register(VERT, W, _i32([0, 1]))
    with pytest.raises(ValueError):
        TopoTransform().register(TRI, W, _i32([[0, 1]]))  # wrong width for TRI
    with pytest.raises(ValueError):
        TopoTransform().register(TRI, W, _i32([0, 1, 2, 3]))  # length % 3 != 0
    with pytest.raises(ValueError):
        TopoTransform().register(EDGE, W, _i32([[0, 1, 2]]))  # wrong width for EDGE
    with pytest.raises(ValueError):
        TopoTransform().register(TET, W, _i32([[0, 1, 2]]))  # wrong width for TET
    with pytest.raises(ValueError):
        TopoTransform().register(TRI, W, _i32([[[0, 1, 2]]]))  # rank 3
    with pytest.raises(TypeError):
        TopoTransform().register(TRI, W, np.array([[0, 1, 2]], dtype=np.int32))  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        TopoTransform().register(TRI, W, torch.tensor([[0, 1, 2]], dtype=torch.int64, device=gs.device))


def test_validate_coo_and_entity_transform(tol):
    # 2x1 grid: 6 vertices, 4 triangles (0, 2, 3), (0, 3, 1), (2, 4, 5), (2, 5, 3)
    mesh = create_grid(size=(1.0, 1.0), n_cells=(2, 1))
    rest_pos = _f(mesh.vertices)
    tris = _i32(mesh.faces)
    n_v, n_t = len(rest_pos), len(tris)

    # Identity transform
    id_tf = TopoTransform().register(VERT, _make_identity_coo(n_v)).register(TRI, _make_identity_coo(n_t), tris)
    vt = validate_entity_transform(id_tf, n_v, n_t, rest_pos, tris)
    assert vt.is_identity_topology
    assert vt.n_new_verts == n_v and vt.n_new_tris == n_t
    assert vt.new_rest_pos.device == gs.device and vt.new_tris.device == gs.device
    assert_equal(vt.new_rest_pos, rest_pos)
    assert_equal(vt.dominant_v_parent, list(range(n_v)))
    assert_equal(vt.dominant_t_parent, list(range(n_t)))

    # Centroid split of triangle 1 (verts 0, 3, 1) with slack capacity & in-place buffer reuse
    wv_buf = _make_coo(
        [0, 1, 2, 3, 4, 5, 6, 6, 6],
        [0, 1, 2, 3, 4, 5, 0, 1, 3],
        [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0],
        7,
        n_v,
        capacity=16,
    )
    wt_buf = _make_coo(
        [0, 1, 2, 3, 4, 5],
        [0, 1, 1, 1, 2, 3],
        [1.0, 1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0, 1.0, 1.0],
        6,
        n_t,
        capacity=16,
    )
    tris_buf = torch.full((10, 3), -1, dtype=gs.tc_int, device=gs.device)
    split_tris = _i32([[0, 2, 3], [0, 3, 6], [3, 1, 6], [1, 0, 6], [2, 4, 5], [2, 5, 3]])
    tris_buf[:6] = split_tris
    split_tf = TopoTransform().register(VERT, wv_buf).register(TRI, wt_buf, tris_buf)

    vt_split = validate_entity_transform(split_tf, n_v, n_t, rest_pos, tris)
    assert not vt_split.is_identity_topology
    assert vt_split.n_new_verts == 7 and vt_split.n_new_tris == 6
    assert_allclose(vt_split.new_rest_pos[6], rest_pos[_i32([0, 3, 1]).long()].mean(dim=0), tol=tol)
    # Tie-breaking: vertex 6 has equal weights (1/3) on cols (0, 1, 3) -> lowest col 0 wins
    assert_equal(vt_split.dominant_v_parent, [0, 1, 2, 3, 4, 5, 0])
    assert_equal(vt_split.dominant_t_parent, [0, 1, 1, 1, 2, 3])

    # apply_coo_spmv on both 1D and 2D tensors
    vel = _f(np.random.default_rng(0).standard_normal((n_v, 3)))
    vel_split = apply_coo_spmv(vt_split.wv_row, vt_split.wv_col, vt_split.wv_val, vt_split.n_new_verts, vel)
    assert_allclose(vel_split[:6], vel, tol=tol)
    assert_allclose(vel_split[6], vel[_i32([0, 3, 1]).long()].mean(dim=0), tol=tol)
    scalar_src = _f([10.0, 20.0, 30.0, 40.0, 50.0, 60.0])
    scalar_out = apply_coo_spmv(vt_split.wv_row, vt_split.wv_col, vt_split.wv_val, vt_split.n_new_verts, scalar_src)
    assert_allclose(scalar_out[6], (10.0 + 20.0 + 40.0) / 3.0, tol=tol)

    # In-place reuse of the SAME TopoTransform buffers for a 2-triangle split (col_sum == 1, row_sum == 0.5)
    # First snapshot vt_split to verify defensive copy isolation
    saved_tris_0 = vt_split.new_tris.clone()
    saved_wv_val = vt_split.wv_val.clone()
    wv_buf.row[:6] = _i32([0, 1, 2, 3, 4, 5])
    wv_buf.col[:6] = _i32([0, 1, 2, 3, 4, 5])
    wv_buf.val[:6] = _f([1.0] * 6)
    wv_buf.nnz.fill_(6)
    wv_buf.n_rows.fill_(6)
    wt_buf.row[:4] = _i32([0, 1, 2, 3])
    wt_buf.col[:4] = _i32([0, 1, 2, 3])
    wt_buf.val[:4] = _f([0.5, 0.5, 1.0, 1.0])
    wt_buf.nnz.fill_(4)
    wt_buf.n_rows.fill_(4)
    tris_buf[:4] = tris
    vt_reused = validate_entity_transform(split_tf, n_v, n_t, rest_pos, tris)
    assert not vt_reused.is_identity_topology  # wt_val has 0.5 != 1.0
    assert vt_reused.n_new_verts == 6 and vt_reused.n_new_tris == 4
    # Prior validated snapshot is completely untouched by in-place caller buffer mutation
    assert_equal(vt_split.new_tris, saved_tris_0)
    assert_equal(vt_split.wv_val, saved_wv_val)

    # Element split with row_sum = 0.5, col_sum = 1.0 (e.g., splitting tri 0 along midpoint of edge (0, 2))
    wv_half = _make_coo([0, 1, 2, 3, 4, 5, 6, 6], [0, 1, 2, 3, 4, 5, 0, 2], [1.0] * 6 + [0.5, 0.5], 7, n_v)
    wt_half = _make_coo([0, 1, 2, 3, 4], [0, 0, 1, 2, 3], [0.5, 0.5, 1.0, 1.0, 1.0], 5, n_t)
    tris_half = _i32([[0, 6, 3], [6, 2, 3], [0, 3, 1], [2, 4, 5], [2, 5, 3]])
    vt_half = validate_entity_transform(
        TopoTransform().register(VERT, wv_half).register(TRI, wt_half, tris_half), n_v, n_t, rest_pos, tris
    )
    assert vt_half.n_new_verts == 7 and vt_half.n_new_tris == 5

    # Whole-region deletion (0 verts, 0 tris) is valid
    empty_v = _make_coo([], [], [], 0, n_v)
    empty_t = _make_coo([], [], [], 0, n_t)
    empty_tf = (
        TopoTransform()
        .register(VERT, empty_v)
        .register(TRI, empty_t, torch.empty((0, 3), dtype=gs.tc_int, device=gs.device))
    )
    vt_empty = validate_entity_transform(empty_tf, n_v, n_t, rest_pos, tris)
    assert vt_empty.n_new_verts == 0 and vt_empty.n_new_tris == 0 and not vt_empty.is_identity_topology
    assert apply_coo_spmv(vt_empty.wv_row, vt_empty.wv_col, vt_empty.wv_val, 0, vel).shape == (0, 3)

    # Stranded vertex with old_is_fixed: fixed stranded vertex allowed, non-fixed stranded vertex rejected
    wv_extra = _make_coo([0, 1, 2, 3, 4, 5, 6], [0, 1, 2, 3, 4, 5, 0], [1.0] * 7, 7, n_v)
    tf_stranded = TopoTransform().register(VERT, wv_extra).register(TRI, _make_identity_coo(n_t), tris)
    with pytest.raises(ValueError, match="Stranded non-fixed vertex"):
        validate_entity_transform(tf_stranded, n_v, n_t, rest_pos, tris)
    old_fixed = torch.tensor([True, False, False, False, False, False], dtype=gs.tc_bool, device=gs.device)
    vt_fixed_ok = validate_entity_transform(tf_stranded, n_v, n_t, rest_pos, tris, old_is_fixed=old_fixed)
    assert vt_fixed_ok.n_new_verts == 7
    # Mixed fixed + unfixed parent makes vertex 6 unfixed -> stranded rejection
    wv_mixed = _make_coo([0, 1, 2, 3, 4, 5, 6, 6], [0, 1, 2, 3, 4, 5, 0, 1], [1.0] * 6 + [0.5, 0.5], 7, n_v)
    with pytest.raises(ValueError, match="Stranded non-fixed vertex"):
        validate_entity_transform(
            TopoTransform().register(VERT, wv_mixed).register(TRI, _make_identity_coo(n_t), tris),
            n_v,
            n_t,
            rest_pos,
            tris,
            old_is_fixed=old_fixed,
        )

    # Rejections in validate_coo_matrix & validate_entity_transform
    bad_coos = (
        # nnz > capacity
        CooMatrix(_i32([0]), _i32([0]), _f([1.0]), _i32(2), _i32(1), _i32(n_v)),
        # nnz < 0
        CooMatrix(_i32([0]), _i32([0]), _f([1.0]), _i32(-1), _i32(0), _i32(n_v)),
        # n_cols mismatch
        _make_coo([0], [0], [1.0], 1, n_v + 1),
        # n_rows > nnz (empty row)
        _make_coo([0], [0], [1.0], 2, n_v),
        # empty middle row with nnz >= n_rows
        _make_coo([0, 0, 2], [0, 1, 2], [0.5, 0.5, 1.0], 3, n_v),
        # unsorted rows
        _make_coo([1, 0], [1, 0], [1.0, 1.0], 2, n_v),
        # unsorted cols within row
        _make_coo([0, 0], [2, 1], [0.5, 0.5], 1, n_v),
        # duplicate (row, col)
        _make_coo([0, 0], [1, 1], [0.5, 0.5], 1, n_v),
        # OOB col
        _make_coo([0], [n_v], [1.0], 1, n_v),
        # negative col
        _make_coo([0], [-1], [1.0], 1, n_v),
        # NaN weight
        _make_coo([0], [0], [float("nan")], 1, n_v),
        # negative weight
        _make_coo([0], [0], [-0.5], 1, n_v),
    )
    for bad_w in bad_coos:
        with pytest.raises(ValueError):
            validate_coo_matrix(bad_w, n_v, mode="vertex", validate=False)

    # Non-convex W_v rejected with validate=True, allowed with validate=False
    nonconvex_wv = _make_coo(list(range(n_v)), list(range(n_v)), [0.9] * n_v, n_v, n_v)
    tf_nonconvex = TopoTransform().register(VERT, nonconvex_wv).register(TRI, _make_identity_coo(n_t), tris)
    with pytest.raises(ValueError, match="convex"):
        validate_entity_transform(tf_nonconvex, n_v, n_t, rest_pos, tris, validate=True)
    vt_nc = validate_entity_transform(tf_nonconvex, n_v, n_t, rest_pos, tris, validate=False)
    assert_allclose(vt_nc.wv_val, [0.9] * n_v, tol=tol)

    # Non-conserved W_t (col_sum > 1) and zero row_sum rejected with validate=True, allowed with validate=False
    over_wt = _make_coo([0, 1, 2, 3], [0, 0, 2, 3], [0.6, 0.6, 1.0, 1.0], n_t, n_t)
    tf_over = TopoTransform().register(VERT, _make_identity_coo(n_v)).register(TRI, over_wt, tris)
    with pytest.raises(ValueError, match="column sums"):
        validate_entity_transform(tf_over, n_v, n_t, rest_pos, tris, validate=True)
    validate_entity_transform(tf_over, n_v, n_t, rest_pos, tris, validate=False)

    zero_wt = _make_coo([0, 1, 2, 3], [0, 1, 2, 3], [0.0, 1.0, 1.0, 1.0], n_t, n_t)
    with pytest.raises(ValueError):
        validate_coo_matrix(zero_wt, n_t, mode="element", validate=True)

    # Degenerate (repeated vert) and duplicate unordered triangles always rejected
    rep_tris = _i32([[0, 0, 3], [0, 3, 1], [2, 4, 5], [2, 5, 3]])
    with pytest.raises(ValueError, match="Degenerate"):
        validate_entity_transform(
            TopoTransform().register(VERT, _make_identity_coo(n_v)).register(TRI, _make_identity_coo(n_t), rep_tris),
            n_v,
            n_t,
            rest_pos,
            tris,
            validate=False,
        )
    dup_tris = _i32([[0, 2, 3], [3, 2, 0], [2, 4, 5], [2, 5, 3]])
    with pytest.raises(ValueError, match="Duplicate"):
        validate_entity_transform(
            TopoTransform().register(VERT, _make_identity_coo(n_v)).register(TRI, _make_identity_coo(n_t), dup_tris),
            n_v,
            n_t,
            rest_pos,
            tris,
            validate=False,
        )

    # OOB triangle vertex index and connectivity capacity overflow always rejected
    oob_tris = _i32([[0, 2, n_v], [0, 3, 1], [2, 4, 5], [2, 5, 3]])
    with pytest.raises(ValueError):
        validate_entity_transform(
            TopoTransform().register(VERT, _make_identity_coo(n_v)).register(TRI, _make_identity_coo(n_t), oob_tris),
            n_v,
            n_t,
            rest_pos,
            tris,
            validate=False,
        )
    short_tris = _i32([[0, 2, 3], [0, 3, 1]])
    with pytest.raises(ValueError, match="capacity"):
        validate_entity_transform(
            TopoTransform().register(VERT, _make_identity_coo(n_v)).register(TRI, _make_identity_coo(n_t), short_tris),
            n_v,
            n_t,
            rest_pos,
            tris,
            validate=False,
        )

    # Collinear zero-area rest triangle rejected when validate=True, skipped when validate=False
    collinear_wv = _make_coo([0, 1, 2, 3, 4, 5, 6, 6], [0, 1, 2, 3, 4, 5, 0, 2], [1.0] * 6 + [0.5, 0.5], 7, n_v)
    collinear_wt = _make_coo([0, 1, 2, 3, 4], [0, 1, 2, 3, 0], [0.5, 1.0, 1.0, 1.0, 0.5], 5, n_t)
    collinear_tris = torch.cat((tris, _i32([[0, 6, 2]])), dim=0)
    tf_collinear = TopoTransform().register(VERT, collinear_wv).register(TRI, collinear_wt, collinear_tris)
    with pytest.raises(ValueError, match="rest geometry"):
        validate_entity_transform(tf_collinear, n_v, n_t, rest_pos, tris, validate=True)
    validate_entity_transform(tf_collinear, n_v, n_t, rest_pos, tris, validate=False)

    # Unknown channel and unsupported non-empty channel rejected
    with pytest.raises(ValueError, match="Unknown topology channel"):
        validate_entity_transform(
            TopoTransform()
            .register(VERT, _make_identity_coo(n_v))
            .register(TRI, _make_identity_coo(n_t), tris)
            .register("mystery", _make_coo([], [], [], 0, 0)),
            n_v,
            n_t,
            rest_pos,
            tris,
        )
    with pytest.raises(ValueError, match="Unsupported non-empty"):
        validate_entity_transform(
            TopoTransform()
            .register(VERT, _make_identity_coo(n_v))
            .register(TRI, _make_identity_coo(n_t), tris)
            .register(TET, _make_coo([0], [0], [1.0], 1, 1), _i32([[0, 1, 2, 3]])),
            n_v,
            n_t,
            rest_pos,
            tris,
        )
    # Missing required channel rejected
    with pytest.raises(ValueError, match="both 'vert' and 'tri'"):
        validate_entity_transform(TopoTransform().register(VERT, _make_identity_coo(n_v)), n_v, n_t, rest_pos, tris)


@pytest.mark.parametrize("mesh_shape", ["flat", "curved", "inverted_z", "single_tri"])
@pytest.mark.parametrize("bending", ["quadratic", "hinge", None])
def test_shell_region_derivation_device_parity(mesh_shape, bending):
    V_START = 7
    if mesh_shape == "single_tri":
        rest_pos_np = np.array([[0.0, 0.0, 0.0], [0.2, 0.0, 0.0], [0.0, 0.3, 0.0]], dtype=gs.np_float)
        tris_np = np.array([[0, 1, 2]], dtype=gs.np_int)
    else:
        mesh = create_grid(size=(0.4, 0.3), n_cells=(4, 3))
        rest_pos_np = mesh.vertices.astype(gs.np_float)
        tris_np = mesh.faces.astype(gs.np_int)
        if mesh_shape == "curved":
            RADIUS = 0.2
            angle = rest_pos_np[:, 0] / RADIUS
            rest_pos_np = np.stack((RADIUS * np.sin(angle), rest_pos_np[:, 1], RADIUS * (1.0 - np.cos(angle))), axis=-1)
        elif mesh_shape == "inverted_z":
            # Flip winding so every triangle normal points strictly along -z (antiparallel branch)
            tris_np = tris_np[:, [0, 2, 1]].copy()

    rest_pos_t = _f(rest_pos_np)
    tris_t = _i32(tris_np)
    region = derive_shell_region(rest_pos_t, tris_t, thickness=1e-3, rho=200.0, bending=bending, bending_E=2e4)

    # Every field is a non-inference torch.Tensor on gs.device
    for field_val in region:
        assert isinstance(field_val, torch.Tensor)
        assert field_val.device == gs.device
        assert not field_val.is_inference()

    shell = FEMShell(
        pos=rest_pos_np,
        tris=tris_np,
        v_start=V_START,
        thickness=1e-3,
        rho=200.0,
        E=1e4,
        shear_modulus=5e3,
        bending=bending,
        bending_E=2e4,
        strain_limit_multiplier=100.0,
        contact_thickness=1e-3,
        element_idx=0,
    )
    shell_rest = build_fem_shell_rest([shell])
    if mesh_shape != "single_tri" and bending is not None:
        assert len(region.quadratic_hinges_verts_idx) + len(region.dihedral_hinges_verts_idx) > 0
    assert_allclose(region.vertices_mass, shell_rest.vertices_mass, atol=1e-12)
    assert_equal(region.triangles_verts_idx + V_START, shell_rest.triangles_verts_idx)
    assert_allclose(region.triangles_rest_inv, shell_rest.triangles_rest_inv, atol=1e-12)
    assert_allclose(region.triangles_volume, shell_rest.triangles_volume, atol=1e-12)
    assert_equal(region.quadratic_hinges_verts_idx + V_START, shell_rest.quadratic_hinges_verts_idx)
    assert_allclose(region.quadratic_hinges_bending_form, shell_rest.quadratic_hinges_bending_form, atol=1e-12)
    assert_allclose(region.quadratic_hinges_stiffness, shell_rest.quadratic_hinges_stiffness, atol=1e-12)
    assert_equal(region.dihedral_hinges_verts_idx + V_START, shell_rest.dihedral_hinges_verts_idx)
    assert_allclose(region.dihedral_hinges_rest_angle, shell_rest.dihedral_hinges_rest_angle, atol=1e-12)
    assert_allclose(region.dihedral_hinges_weight, shell_rest.dihedral_hinges_weight, atol=1e-12)
    assert_allclose(region.dihedral_hinges_stiffness, shell_rest.dihedral_hinges_stiffness, atol=1e-12)

    areas, edges_verts_idx, edges_area_weight, edges_rest_length_sq, vertices_area_weight = surface_area_weights(
        rest_pos_np, tris_np
    )
    assert_allclose(region.triangles_area_weight, areas, atol=1e-12)
    assert_equal(region.edges_verts_idx, edges_verts_idx)
    assert_equal(unique_sorted_edges(tris_t), edges_verts_idx)
    assert_allclose(region.edges_area_weight, edges_area_weight, atol=1e-12)
    assert_allclose(region.edges_rest_length_sq, edges_rest_length_sq, atol=1e-12)
    assert_allclose(region.vertices_area_weight, vertices_area_weight, atol=1e-12)

    vertices_group_idx = np.zeros(len(rest_pos_np), dtype=gs.np_int)
    topology, _ = get_ef_topology(edges_verts_idx, tris_np, vertices_group_idx, vertices_group_idx)
    assert_equal(region.edges_owned_verts_idx, topology.edges_owned_verts_idx)
    assert_equal(region.triangles_owned_edges_idx, topology.triangles_owned_edges_idx)


def test_shell_region_derivation_analytical_and_empty():
    # Folded 90-degree 2-triangle hinge along edge (0, 1) of length 1.0:
    # Tri 0 = (0, 1, 2) in xy-plane (area 0.5), Tri 1 = (1, 0, 3) in xz-plane (area 0.5).
    rest_pos = _f([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    tris = _i32([[0, 1, 2], [1, 0, 3]])
    thickness = 1e-3
    bending_E = 1.2e4
    rigidity = bending_E * (2.0 * thickness) ** 3 / 12.0
    derived = derive_shell_region(rest_pos, tris, thickness=thickness, rho=100.0, bending="hinge", bending_E=bending_E)
    assert len(derived.dihedral_hinges_verts_idx) == 1
    assert_allclose(abs(float(derived.dihedral_hinges_rest_angle[0].item())), 0.5 * math.pi, atol=1e-12)
    assert_allclose(derived.dihedral_hinges_weight, [1.0], atol=1e-12)  # |e|^2 / (0.5 + 0.5) = 1.0
    assert_allclose(derived.dihedral_hinges_stiffness, [0.5 * rigidity], atol=1e-12)

    # Empty mesh (0 verts, 0 tris) returns valid empty device tensors
    empty_pos = torch.empty((0, 3), dtype=gs.tc_float, device=gs.device)
    empty_tris = torch.empty((0, 3), dtype=gs.tc_int, device=gs.device)
    empty_region = derive_shell_region(
        empty_pos, empty_tris, thickness=1e-3, rho=200.0, bending="quadratic", bending_E=1e4
    )
    assert empty_region.vertices_mass.shape == (0,)
    assert empty_region.edges_verts_idx.shape == (0, 2)
    assert empty_region.triangles_rest_inv.shape == (0, 2, 2)
    assert empty_region.quadratic_hinges_bending_form.shape == (0, 4, 4)
    assert empty_region.dihedral_hinges_verts_idx.shape == (0, 4)
    assert unique_sorted_edges(empty_tris).shape == (0, 2)

    # Stranded vertex with 0 tris rejected
    with pytest.raises(ValueError, match="belong to a triangle"):
        derive_shell_region(rest_pos[:1], empty_tris, thickness=1e-3, rho=200.0, bending=None, bending_E=0.0)


def test_cow_column_staging_and_oracle():
    N_REGIONS, N_ENVS, MAX_ITEMS = 3, 3, 64

    @qd.kernel
    def gather_slices(
        slots_n_items: qd.types.ndarray(), slots_items: qd.types.ndarray(), cow_dyn: qd.RuntimeTyped, n_envs: int
    ):
        for i_slot in range(slots_n_items.shape[0]):
            i_item_start, n_items = func_cow_slice(cow_dyn, i_slot // n_envs, i_slot % n_envs, n_envs)
            slots_n_items[i_slot] = n_items
            for i_item_ in range(n_items):
                item = cow_dyn.pool.data[i_item_start + i_item_]
                for i in qd.static(range(3)):
                    slots_items[i_slot, i_item_, i] = item[i]

    @qd.kernel
    def double_items(cow_dyn: qd.RuntimeTyped, n_envs: int):
        for i_slot in range(cow_dyn.ranges.begin.shape[0]):
            i_item_start, n_items = func_cow_slice(cow_dyn, i_slot // n_envs, i_slot % n_envs, n_envs)
            for i_item_ in range(n_items):
                i_item = i_item_start + i_item_
                cow_dyn.pool.data[i_item] = 2.0 * cow_dyn.pool.data[i_item]

    pos_templates = [
        None,
        torch.arange(12, dtype=gs.tc_float, device=gs.device).reshape(4, 3),
        -torch.arange(1, 7, dtype=gs.tc_float, device=gs.device).reshape(2, 3),
    ]
    pos_column = CowColumn(N_REGIONS, N_ENVS, float, (3,), templates=pos_templates)
    slots_n_items = torch.zeros(N_REGIONS * N_ENVS, dtype=gs.tc_int, device=gs.device)
    slots_items = torch.zeros((N_REGIONS * N_ENVS, MAX_ITEMS, 3), dtype=gs.tc_float, device=gs.device)
    pos_expected = (
        [torch.empty((0, 3), dtype=gs.tc_float, device=gs.device)] * N_ENVS
        + [pos_templates[1]] * N_ENVS
        + [pos_templates[2]] * N_ENVS
    )
    gather_slices(slots_n_items, slots_items, pos_column.dynamic, N_ENVS)
    assert_equal(slots_n_items, [len(items) for items in pos_expected])
    for i_slot, items in enumerate(pos_expected):
        assert_equal(slots_items[i_slot, : len(items)], items)
    n_compiled = len(gather_slices._primal._materialized_kernels)
    slots_items_shared = slots_items.clone()

    # Staged slice stays unpublished; abort preserves published slices bit-exact
    pos_a, pos_b, pos_c = (_f(np.random.default_rng(seed).standard_normal((n, 3))) for seed, n in enumerate((6, 5, 40)))
    pos_column.stage_next(1, 1, len(pos_a))
    pos_column.write_staged(1, 1, pos_a)
    read_11 = pos_column.read_slice(1, 1)
    assert isinstance(read_11, torch.Tensor) and read_11.device == gs.device
    assert_equal(read_11, pos_templates[1])
    pos_column.abort_staged()
    gather_slices(slots_n_items, slots_items, pos_column.dynamic, N_ENVS)
    assert_equal(slots_items, slots_items_shared)

    # Multiple growths in one transaction publish at once without kernel recompilation
    pos_column.stage_next(1, 1, len(pos_a))
    pos_column.write_staged(1, 1, pos_a)
    pos_column.stage_next(2, 2, len(pos_b))
    pos_column.write_staged(2, 2, pos_b)
    pos_column.stage_next(1, 0, len(pos_c))
    pos_column.write_staged(1, 0, pos_c)
    gather_slices(slots_n_items, slots_items, pos_column.dynamic, N_ENVS)
    assert_equal(slots_items, slots_items_shared)
    assert pos_column.commit_staged()
    pos_expected[N_ENVS + 0], pos_expected[N_ENVS + 1], pos_expected[2 * N_ENVS + 2] = pos_c, pos_a, pos_b
    gather_slices(slots_n_items, slots_items, pos_column.dynamic, N_ENVS)
    assert_equal(slots_n_items, [len(items) for items in pos_expected])
    for i_slot, items in enumerate(pos_expected):
        assert_equal(slots_items[i_slot, : len(items)], items)

    pos_column.revert_to_shared(1, 1)
    pos_column.stage_next(2, 0, 3)
    pos_column.write_staged(2, 0, pos_b[:3])
    assert not pos_column.commit_staged()
    pos_expected[N_ENVS + 1], pos_expected[2 * N_ENVS + 0] = pos_templates[1], pos_b[:3]
    gather_slices(slots_n_items, slots_items, pos_column.dynamic, N_ENVS)
    assert_equal(slots_n_items, [len(items) for items in pos_expected])
    for i_slot, items in enumerate(pos_expected):
        assert_equal(slots_items[i_slot, : len(items)], items)
    assert len(gather_slices._primal._materialized_kernels) == n_compiled

    # Private column preserves kernel writes to published slices across a growing commit
    kappa_column = CowColumn(N_REGIONS, N_ENVS, float, arena_capacity=3)
    kappa_column.stage_next(1, 0, 3)
    kappa_column.write_staged(1, 0, _f([1.0, 2.0, 3.0]))
    assert not kappa_column.commit_staged()
    double_items(kappa_column.dynamic, N_ENVS)
    n_compiled = len(double_items._primal._materialized_kernels)
    kappa_column.stage_next(2, 1, 5)
    kappa_column.write_staged(2, 1, torch.arange(10, 15, dtype=gs.tc_float, device=gs.device))
    double_items(kappa_column.dynamic, N_ENVS)
    assert_equal(kappa_column.read_slice(1, 0), [4.0, 8.0, 12.0])
    assert kappa_column.commit_staged()
    double_items(kappa_column.dynamic, N_ENVS)
    assert_equal(kappa_column.read_slice(1, 0), [8.0, 16.0, 24.0])
    assert_equal(kappa_column.read_slice(2, 1), 2.0 * torch.arange(10, 15, dtype=gs.tc_float, device=gs.device))
    assert len(double_items._primal._materialized_kernels) == n_compiled

    # Integer vector and float matrix columns
    tris_templates = [None, _i32([[0, 1, 2], [1, 3, 2]]), _i32([[0, 1, 2]])]
    tris_column = CowColumn(N_REGIONS, N_ENVS, int, (3,), templates=tris_templates)
    rest_inv_templates = [
        None,
        torch.stack(
            (torch.eye(2, dtype=gs.tc_float, device=gs.device), 2.0 * torch.eye(2, dtype=gs.tc_float, device=gs.device))
        ),
        None,
    ]
    rest_inv_column = CowColumn(N_REGIONS, N_ENVS, float, (2, 2), templates=rest_inv_templates)
    tris_split = _i32([[0, 1, 4], [1, 2, 4], [2, 0, 4], [1, 3, 2]])
    rest_inv_split = torch.arange(16, dtype=gs.tc_float, device=gs.device).reshape(4, 2, 2)
    tris_column.stage_next(1, 2, len(tris_split))
    tris_column.write_staged(1, 2, tris_split)
    rest_inv_column.stage_next(1, 2, len(rest_inv_split))
    rest_inv_column.write_staged(1, 2, rest_inv_split)
    assert tris_column.commit_staged() and rest_inv_column.commit_staged()
    assert_equal(tris_column.read_slice(1, 2), tris_split)
    assert_equal(tris_column.read_slice(1, 1), tris_templates[1])
    assert_equal(rest_inv_column.read_slice(1, 2), rest_inv_split)

    # 60-transaction randomized grow/shrink/revert/abort oracle test
    rng = random.Random(42)
    oracle_tmpls = [
        torch.arange(6, dtype=gs.tc_float, device=gs.device).reshape(2, 3),
        torch.arange(100, 109, dtype=gs.tc_float, device=gs.device).reshape(3, 3),
    ]
    oracle_col = CowColumn(2, 4, float, (3,), templates=oracle_tmpls, arena_capacity=4)
    oracle_state: dict[tuple[int, int], torch.Tensor] = {
        (r, b): oracle_tmpls[r].clone() for r in range(2) for b in range(4)
    }
    try:
        for tx in range(60):
            staged_oracle = dict(oracle_state)
            n_ops = rng.randint(1, 4)
            touched = rng.sample([(r, b) for r in range(2) for b in range(4)], n_ops)
            for r, b in touched:
                op = rng.choice(["write", "write", "revert", "empty"])
                if op == "revert":
                    oracle_col.stage_revert_to_shared(r, b)
                    staged_oracle[(r, b)] = oracle_tmpls[r].clone()
                elif op == "empty":
                    oracle_col.stage_next(r, b, 0)
                    oracle_col.write_staged(r, b, torch.empty((0, 3), dtype=gs.tc_float, device=gs.device))
                    staged_oracle[(r, b)] = torch.empty((0, 3), dtype=gs.tc_float, device=gs.device)
                else:
                    cnt = rng.randint(1, 20)
                    vals = torch.arange(cnt * 3, dtype=gs.tc_float, device=gs.device).reshape(cnt, 3) + float(
                        tx * 100 + r * 10 + b
                    )
                    oracle_col.stage_next(r, b, cnt)
                    oracle_col.write_staged(r, b, vals)
                    staged_oracle[(r, b)] = vals
            if rng.random() < 0.25:
                oracle_col.abort_staged()
            else:
                oracle_col.prepare_commit()
                with _AllocCounterMode() as counter:
                    oracle_col.commit_staged()
                assert counter.alloc_ops == [], f"Phase 3 commit_staged allocated: {counter.alloc_ops}"
                oracle_state = staged_oracle
            for r in range(2):
                for b in range(4):
                    assert_equal(oracle_col.read_slice(r, b), oracle_state[(r, b)])
        # Bounded O(log max_cap) retires across 60 transactions
        assert len(oracle_col._retired) <= 12
    finally:
        oracle_col.destroy()
        for column in (pos_column, kappa_column, tris_column, rest_inv_column):
            column.destroy()


def test_cow_column_pingpong_aborted_growth_prepare_and_inference_mode():
    # Constant-size repeated commits ping-pong standby pool with 0 retires
    col = CowColumn(2, 2, float, (3,), arena_capacity=16)
    try:
        vals = torch.arange(27, dtype=gs.tc_float, device=gs.device).reshape(9, 3)
        for i in range(12):
            col.stage_next(1, 1, 9)
            col.write_staged(1, 1, vals + float(i))
            col.prepare_commit()
            with _AllocCounterMode() as counter:
                col.commit_staged()
            assert counter.alloc_ops == []
        assert len(col._retired) == 0
        assert_allclose(col.read_slice(1, 1), vals + 11.0, atol=1e-12)
    finally:
        col.destroy()

    # 10 repeated growing stage + abort cycles on a 1-item column retain standby spare with 0 retires
    col2 = CowColumn(1, 2, float, (3,), arena_capacity=1)
    try:
        vals0 = torch.arange(27, dtype=gs.tc_float, device=gs.device).reshape(9, 3)
        for i in range(10):
            col2.stage_next(0, 0, 9)
            col2.write_staged(0, 0, vals0 + float(i))
            col2.abort_staged()
        assert len(col2._retired) == 0

        # Commit inside inference_mode must not poison later normal-mode updates or reads
        with torch.inference_mode():
            inf_vals = torch.arange(27, dtype=gs.tc_float, device=gs.device).reshape(9, 3)
            col2.stage_next(0, 0, 9)
            col2.write_staged(0, 0, inf_vals)
            col2.prepare_commit()
            assert col2._staging is not None and col2._staging.is_prepared
            with _AllocCounterMode() as counter:
                col2.commit_staged()
            assert counter.alloc_ops == []
        assert len(col2._retired) <= 1
        out0 = col2.read_slice(0, 0)
        assert not out0.is_inference()
        assert_allclose(out0, vals0, atol=1e-12)

        # Growing commit with kept slice precomputes kept_src_t/kept_dst_t in prepare_commit() -> 0 allocs in Phase 3
        vals1 = torch.arange(36, dtype=gs.tc_float, device=gs.device).reshape(12, 3) + 100.0
        col2.stage_next(0, 1, 12)
        col2.write_staged(0, 1, vals1)
        col2.prepare_commit()
        assert col2._staging is not None and col2._staging.is_prepared
        assert col2._staging.kept_src_t is not None and col2._staging.kept_dst_t is not None
        with _AllocCounterMode() as counter:
            col2.commit_staged()
        assert counter.alloc_ops == []
        assert_allclose(col2.read_slice(0, 0), vals0, atol=1e-12)
        assert_allclose(col2.read_slice(0, 1), vals1, atol=1e-12)
    finally:
        col2.destroy()


def test_range_work_schedule_resolution():
    N_REGIONS, N_ENVS, N_PROBES = 3, 4, 24

    @qd.kernel
    def resolve_items(
        items_region: qd.types.ndarray(),
        items_env: qd.types.ndarray(),
        items_local: qd.types.ndarray(),
        schedule_state: RangeWorkScheduleState,
    ):
        for i_item in range(items_region.shape[0]):
            i_r, i_b, i_item_local = func_resolve_work_item(i_item, schedule_state)
            items_region[i_item] = i_r
            items_env[i_item] = i_b
            items_local[i_item] = i_item_local

    schedule = RangeWorkSchedule(N_REGIONS, N_ENVS)
    items_resolved = torch.zeros((3, N_PROBES), dtype=gs.tc_int, device=gs.device)
    resolve_items(*items_resolved, schedule.state)
    assert schedule.total_items == 0
    assert_equal(items_resolved, -1)
    n_compiled = len(resolve_items._primal._materialized_kernels)

    counts_single = torch.zeros((N_REGIONS, N_ENVS), dtype=gs.tc_int, device=gs.device)
    counts_single[2, 3] = 5
    counts_sparse = _i32([[3, 0, 0, 1], [0, 0, 0, 0], [0, 2, 0, 4]])
    items_expected = None
    for counts in (counts_single, counts_sparse):
        schedule.stage(counts)
        with _AllocCounterMode() as counter:
            schedule.commit()
        assert counter.alloc_ops == [], f"RangeWorkSchedule.commit allocated: {counter.alloc_ops}"

        counts_np = counts.cpu().numpy()
        slots_n_items = counts_np.reshape(-1)
        active_slots_idx = np.flatnonzero(slots_n_items)
        n_items = int(slots_n_items.sum())
        items_expected = np.full((3, N_PROBES), -1, dtype=gs.np_int)
        items_expected[0, :n_items] = np.repeat(active_slots_idx // N_ENVS, slots_n_items[active_slots_idx])
        items_expected[1, :n_items] = np.repeat(active_slots_idx % N_ENVS, slots_n_items[active_slots_idx])
        items_expected[2, :n_items] = np.concatenate([np.arange(n) for n in slots_n_items[active_slots_idx]])
        resolve_items(*items_resolved, schedule.state)
        assert schedule.total_items == n_items
        assert_equal(items_resolved, items_expected)

    # Abort leaves published schedule unchanged
    schedule.stage(torch.ones((N_REGIONS, N_ENVS), dtype=gs.tc_int, device=gs.device))
    schedule.abort()
    resolve_items(*items_resolved, schedule.state)
    assert_equal(items_resolved, items_expected)
    assert len(resolve_items._primal._materialized_kernels) == n_compiled

    # Inference-mode staging & commit followed by normal-mode staging & commit
    with torch.inference_mode():
        inf_counts = _i32([[1, 0, 0, 0], [0, 2, 0, 0], [0, 0, 0, 0]])
        schedule.stage(inf_counts)
        schedule.commit()
    assert schedule.total_items == 3
    schedule.stage(counts_single)
    schedule.commit()
    assert schedule.total_items == 5


def test_region_registry_commit_and_reset():
    N_ENVS, FIXED_N_VERTS = 3, 5
    meshes = (create_grid(size=(1.0, 1.0), n_cells=(2, 1)), create_grid(size=(1.0, 1.0), n_cells=(1, 1)))
    topologies = []
    for rest_pos_np, tris_np in ((meshes[0].vertices, meshes[0].faces), (meshes[1].vertices, meshes[1].faces)):
        rest_pos_t = _f(rest_pos_np)
        tris_t = _i32(tris_np)
        edges_t = unique_sorted_edges(tris_t)
        topologies.append(
            EntityTopology(
                n_verts=len(rest_pos_t),
                n_tris=len(tris_t),
                tris=tris_t,
                edges=edges_t,
                rest_pos=rest_pos_t,
                epoch=0,
                is_shared=True,
            )
        )
    registry = RegionRegistry(N_ENVS, FIXED_N_VERTS, ["cloth_a", "cloth_b"], topologies)
    assert registry.region_by_entity == {"cloth_a": 1, "cloth_b": 2}
    assert isinstance(registry.vert_offsets, torch.Tensor) and registry.vert_offsets.device == gs.device
    assert_equal(registry.vert_offsets, [[0, 0, 0], [5, 5, 5], [11, 11, 11]])
    assert_equal(registry.env_total_verts, [15, 15, 15])

    split_tris = _i32([[0, 2, 3], [0, 3, 6], [3, 1, 6], [1, 0, 6], [2, 4, 5], [2, 5, 3]])
    m0_verts = _f(meshes[0].vertices)
    split_rest_pos = torch.cat((m0_verts, m0_verts[_i32([0, 3, 1]).long()].mean(dim=0, keepdim=True)), dim=0)
    delete_tris = _i32([[0, 1, 2]])
    m1_verts = _f(meshes[1].vertices)
    snapshots = {}
    for slot, rest_pos_t, tris_t in (((1, 1), split_rest_pos, split_tris), ((2, 2), m1_verts[:3], delete_tris)):
        edges_t = unique_sorted_edges(tris_t)
        snapshots[slot] = EntityTopology(
            n_verts=len(rest_pos_t),
            n_tris=len(tris_t),
            tris=tris_t,
            edges=edges_t,
            rest_pos=rest_pos_t,
            epoch=0,
            is_shared=False,
        )
    counts = {(1, 1): (7, 6, 12), (2, 2): (3, 1, 3)}

    # Staged batch leaves live state untouched until commit; abort discards it
    registry.begin_batch(counts, snapshots)
    assert registry.pending_counts is not None and registry.pending_vert_offsets is not None
    assert registry.pending_env_is_mutated is not None
    assert_equal(registry.pending_counts[1, 1], (7, 6, 12))
    assert_equal(registry.pending_vert_offsets, [[0, 0, 0], [5, 5, 5], [11, 12, 11]])
    assert_equal(registry.pending_env_is_mutated, [False, True, True])
    assert_equal(registry.n_verts, [[5, 5, 5], [6, 6, 6], [4, 4, 4]])
    assert_equal(registry.env_is_mutated, False)
    registry.abort_batch()
    assert not registry.is_batch_pending

    for slots_counts, slots_snapshots, match in (
        ({(0, 1): (5, 0, 0)}, {(0, 1): snapshots[(1, 1)]}, "no mutable region"),
        ({(1, N_ENVS): (7, 6, 12)}, {(1, N_ENVS): snapshots[(1, 1)]}, "no mutable region"),
        ({(1, 1): (7, 6, 11)}, {(1, 1): snapshots[(1, 1)]}, "disagree"),
        (counts, {(1, 1): snapshots[(1, 1)]}, "same slots"),
    ):
        with pytest.raises(ValueError, match=match):
            registry.begin_batch(slots_counts, slots_snapshots)
        assert not registry.is_batch_pending

    # Commit with zero allocations in Phase 3 (tested inside inference_mode too!)
    with torch.inference_mode():
        registry.begin_batch(counts, snapshots)
        with _AllocCounterMode() as counter:
            registry.commit_batch()
        assert counter.alloc_ops == [], f"RegionRegistry.commit_batch allocated: {counter.alloc_ops}"

    assert not registry.env_epoch.is_inference()
    assert not registry.env_is_mutated.is_inference()
    assert not registry.n_verts.is_inference()
    assert registry.version == 1
    assert_equal(registry.env_epoch, [0, 1, 1])
    assert_equal(registry.env_is_mutated, [False, True, True])
    assert_equal(registry.region_is_shared, [[True, True, True], [True, False, True], [True, True, False]])
    assert_equal(registry.n_verts, [[5, 5, 5], [6, 7, 6], [4, 4, 3]])
    assert_equal(registry.n_tris[:, 1], [0, 6, 2])
    assert_equal(registry.n_edges[:, 2], [0, 9, 3])
    assert_equal(registry.vert_offsets, [[0, 0, 0], [5, 5, 5], [11, 12, 11]])
    assert_equal(registry.env_total_verts, [15, 16, 14])
    assert_equal(registry.envs_state.is_mutated, [False, True, True])
    assert_equal(registry.envs_state.epoch, [0, 1, 1])
    topology_shared = registry.get_topology(2, 1)
    assert topology_shared.is_shared and topology_shared.epoch == 1 and topology_shared.tris is topologies[1].tris
    topology_split = registry.get_topology(1, 1)
    assert not topology_split.is_shared and topology_split.epoch == 1
    assert_equal(topology_split.tris, split_tris)

    # Aborted batch preserves live state
    env_epoch_prev = registry.env_epoch.clone()
    n_verts_prev = registry.n_verts.clone()
    region_shared_prev = registry.region_is_shared.clone()
    registry.begin_batch({(1, 2): counts[(1, 1)]}, {(1, 2): snapshots[(1, 1)]})
    registry.abort_batch()
    assert registry.version == 1
    assert_equal(registry.env_epoch, env_epoch_prev)
    assert_equal(registry.n_verts, n_verts_prev)
    assert_equal(registry.region_is_shared, region_shared_prev)
    assert registry.get_topology(1, 2).tris is topologies[0].tris

    # Reset via device tensor & via Python list
    registry.reset_envs(_i32([1]))
    assert registry.version == 2
    assert_equal(registry.env_epoch, [0, 0, 1])
    assert_equal(registry.env_is_mutated, [False, False, True])
    assert_equal(registry.region_is_shared, [[True, True, True], [True, True, True], [True, True, False]])
    assert_equal(registry.n_verts, [[5, 5, 5], [6, 6, 6], [4, 4, 3]])
    assert_equal(registry.env_total_verts, [15, 15, 14])
    assert_equal(registry.envs_state.is_mutated, [False, False, True])
    assert registry.get_topology(1, 1).tris is topologies[0].tris
    topology_delete = registry.get_topology(2, 2)
    assert not topology_delete.is_shared and topology_delete.epoch == 1
    assert_equal(topology_delete.tris, delete_tris)

    # Reset of already clean env does not bump version; out-of-range env raises ValueError
    registry.reset_envs([0])
    assert registry.version == 2
    with pytest.raises(ValueError, match="out of range|must lie in"):
        registry.reset_envs([N_ENVS])
