import ast
import pathlib
import re
import sys
from collections.abc import Sequence

import numpy as np
import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

import trimesh

import genesis as gs
from genesis.utils.misc import qd_to_numpy, qd_to_torch, tensor_to_array
import gs_ipc
from gs_ipc import (
    EDGE,
    TET,
    TRI,
    VERT,
    Adhesion,
    BatchTopoManager,
    ContactTabular,
    CooMatrix,
    EntityTopology,
    IPCCloth,
    IPCCouplerOptions,
    IPCRigid,
    TopoManager,
    TopoTransform,
)
from gs_ipc.coupler import IPCScopedRenderContext

from .utils.assertions import assert_allclose


def _i32(data, *, device=None) -> torch.Tensor:
    return torch.tensor(data, dtype=gs.tc_int, device=gs.device if device is None else device)


def _f(data, *, device=None) -> torch.Tensor:
    return torch.tensor(data, dtype=gs.tc_float, device=gs.device if device is None else device)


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


def _make_identity_transform(topo: EntityTopology) -> TopoTransform:
    return (
        TopoTransform()
        .register(VERT, _make_identity_coo(topo.n_verts))
        .register(TRI, _make_identity_coo(topo.n_tris), topo.tris.clone())
    )


def _make_delete_tris_transform(topo: EntityTopology, keep_tri_mask: torch.Tensor) -> TopoTransform:
    """Build a Rev 10 TopoTransform keeping triangles where `keep_tri_mask` is True and compacting unused vertices."""
    old_tris = topo.tris.to(device=gs.device, dtype=gs.tc_int)
    mask_t = keep_tri_mask.to(device=gs.device, dtype=torch.bool)
    keep_tri_idx = torch.nonzero(mask_t, as_tuple=False).reshape(-1).to(dtype=gs.tc_int)
    n_new_t = int(keep_tri_idx.shape[0])
    if n_new_t == 0:
        W_v = _make_coo([], [], [], 0, topo.n_verts)
        W_t = _make_coo([], [], [], 0, topo.n_tris)
        return (
            TopoTransform()
            .register(VERT, W_v)
            .register(TRI, W_t, torch.empty((0, 3), dtype=gs.tc_int, device=gs.device))
        )

    kept_tris = old_tris[keep_tri_idx.to(torch.int64)]
    used_verts = torch.unique(kept_tris, sorted=True).to(dtype=gs.tc_int)
    n_new_v = int(used_verts.shape[0])
    remap = torch.full((topo.n_verts,), -1, dtype=gs.tc_int, device=gs.device)
    remap[used_verts.to(torch.int64)] = torch.arange(n_new_v, dtype=gs.tc_int, device=gs.device)
    new_tris = remap[kept_tris.to(torch.int64)].contiguous()

    W_v = CooMatrix(
        row=torch.arange(n_new_v, dtype=gs.tc_int, device=gs.device),
        col=used_verts.contiguous(),
        val=torch.ones((n_new_v,), dtype=gs.tc_float, device=gs.device),
        nnz=_i32(n_new_v),
        n_rows=_i32(n_new_v),
        n_cols=_i32(topo.n_verts),
    )
    W_t = CooMatrix(
        row=torch.arange(n_new_t, dtype=gs.tc_int, device=gs.device),
        col=keep_tri_idx.contiguous(),
        val=torch.ones((n_new_t,), dtype=gs.tc_float, device=gs.device),
        nnz=_i32(n_new_t),
        n_rows=_i32(n_new_t),
        n_cols=_i32(topo.n_tris),
    )
    return TopoTransform().register(VERT, W_v).register(TRI, W_t, new_tris)


def _make_centroid_split_transform(topo: EntityTopology, split_tri_idx: int) -> TopoTransform:
    """Build a Rev 10 TopoTransform splitting triangle `split_tri_idx` into 3 sub-triangles via its centroid."""
    n_old_v = topo.n_verts
    n_old_t = topo.n_tris
    v0, v1, v2 = (int(v) for v in topo.tris[split_tri_idx].tolist())
    v_new = n_old_v

    sorted_parents = sorted([v0, v1, v2])
    wv_rows = list(range(n_old_v)) + [v_new, v_new, v_new]
    wv_cols = list(range(n_old_v)) + sorted_parents
    wv_vals = [1.0] * n_old_v + [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0]
    W_v = _make_coo(wv_rows, wv_cols, wv_vals, n_old_v + 1, n_old_v)

    other_tris = [t for t in range(n_old_t) if t != split_tri_idx]
    old_tris_list = topo.tris.tolist()
    new_tris_list = [old_tris_list[t] for t in other_tris] + [
        [v0, v1, v_new],
        [v1, v2, v_new],
        [v2, v0, v_new],
    ]
    n_new_t = len(new_tris_list)
    wt_rows = list(range(n_new_t))
    wt_cols = other_tris + [split_tri_idx, split_tri_idx, split_tri_idx]
    wt_vals = [1.0] * len(other_tris) + [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0]
    W_t = _make_coo(wt_rows, wt_cols, wt_vals, n_new_t, n_old_t)
    return TopoTransform().register(VERT, W_v).register(TRI, W_t, _i32(new_tris_list))


def _concat_global_transform(local_tfs: Sequence[TopoTransform]) -> TopoTransform:
    """Concatenate per-entity Rev 10 `TopoTransform`s in flat entity order into one global FEM `TopoTransform`."""
    wv_rows, wv_cols, wv_vals = [], [], []
    wt_rows, wt_cols, wt_vals = [], [], []
    tris_parts = []
    v_row_off = 0
    v_col_off = 0
    t_row_off = 0
    t_col_off = 0
    for tf in local_tfs:
        wv = tf.matrix(VERT)
        wt = tf.matrix(TRI)
        nv_nnz, nv_r, nv_c = torch.stack((wv.nnz, wv.n_rows, wv.n_cols)).tolist()
        nt_nnz, nt_r, nt_c = torch.stack((wt.nnz, wt.n_rows, wt.n_cols)).tolist()
        if nv_nnz > 0:
            wv_rows.append(wv.row[:nv_nnz] + v_row_off)
            wv_cols.append(wv.col[:nv_nnz] + v_col_off)
            wv_vals.append(wv.val[:nv_nnz])
        if nt_nnz > 0:
            wt_rows.append(wt.row[:nt_nnz] + t_row_off)
            wt_cols.append(wt.col[:nt_nnz] + t_col_off)
            wt_vals.append(wt.val[:nt_nnz])
        conn = tf.connectivity(TRI)
        if nt_r > 0:
            assert conn is not None
            tris_2d = conn[:nt_r] if conn.ndim == 2 else conn[: 3 * nt_r].reshape(nt_r, 3)
            tris_parts.append(tris_2d + v_row_off)
        v_row_off += nv_r
        v_col_off += nv_c
        t_row_off += nt_r
        t_col_off += nt_c

    empty_i = torch.empty((0,), dtype=gs.tc_int, device=gs.device)
    empty_f = torch.empty((0,), dtype=gs.tc_float, device=gs.device)
    g_wv_row = torch.cat(wv_rows) if wv_rows else empty_i
    g_wv_col = torch.cat(wv_cols) if wv_cols else empty_i
    g_wv_val = torch.cat(wv_vals) if wv_vals else empty_f
    g_wt_row = torch.cat(wt_rows) if wt_rows else empty_i
    g_wt_col = torch.cat(wt_cols) if wt_cols else empty_i
    g_wt_val = torch.cat(wt_vals) if wt_vals else empty_f
    g_tris = torch.cat(tris_parts, dim=0) if tris_parts else torch.empty((0, 3), dtype=gs.tc_int, device=gs.device)

    W_v = CooMatrix(
        row=g_wv_row.contiguous(),
        col=g_wv_col.contiguous(),
        val=g_wv_val.contiguous(),
        nnz=_i32(int(g_wv_row.shape[0])),
        n_rows=_i32(v_row_off),
        n_cols=_i32(v_col_off),
    )
    W_t = CooMatrix(
        row=g_wt_row.contiguous(),
        col=g_wt_col.contiguous(),
        val=g_wt_val.contiguous(),
        nnz=_i32(int(g_wt_row.shape[0])),
        n_rows=_i32(t_row_off),
        n_cols=_i32(t_col_off),
    )
    return TopoTransform().register(VERT, W_v).register(TRI, W_t, g_tris.contiguous())


def _export_grid(path, nx: int, ny: int, span_x: float, span_y: float):
    xs = np.linspace(-0.5 * span_x, 0.5 * span_x, nx)
    ys = np.linspace(-0.5 * span_y, 0.5 * span_y, ny)
    verts = np.array([[x, y, 0.0] for y in ys for x in xs], dtype=np.float64)
    faces = []
    for j in range(ny - 1):
        for i in range(nx - 1):
            v00 = j * nx + i
            faces.append([v00, v00 + 1, v00 + nx + 1])
            faces.append([v00, v00 + nx + 1, v00 + nx])
    trimesh.Trimesh(vertices=verts, faces=np.array(faces, dtype=np.int64)).export(str(path))
    return verts, np.array(faces, dtype=np.int32)


def _export_ring_grid(path, span: float = 0.30):
    """Export a 4x4 grid with its center quad removed (leaving a clear square opening in the middle)."""
    xs = np.linspace(-0.5 * span, 0.5 * span, 4)
    ys = np.linspace(-0.5 * span, 0.5 * span, 4)
    verts = np.array([[x, y, 0.0] for y in ys for x in xs], dtype=np.float64)
    faces = []
    for j in range(3):
        for i in range(3):
            if i == 1 and j == 1:
                continue
            v00 = j * 4 + i
            faces.append([v00, v00 + 1, v00 + 5])
            faces.append([v00, v00 + 5, v00 + 4])
    trimesh.Trimesh(vertices=verts, faces=np.array(faces, dtype=np.int64)).export(str(path))
    return verts, np.array(faces, dtype=np.int32)


@pytest.mark.no_init
def test_rev10_workspace_static_zero_numpy_and_hygiene_gates():
    """Static gate enforcing zero NumPy in all 10 retopo files + coupler runtime methods, zero hasattr/except Exception,
    zero genesis.* monkeypatches, pure ASCII, and Rev 10 public exports."""
    repo_root = pathlib.Path(__file__).resolve().parents[1]
    numpy_pat = re.compile(r"\bnumpy\b|\bnp\.|\bqd_to_numpy\b|\bfrom_numpy\b|\btensor_to_array\b")
    forbidden_pat = re.compile(r"\bhasattr\b|except\s+Exception\b")

    # 1. Zero NumPy across all 10 runtime retopo files
    zero_numpy_files = [
        "gs_ipc/topo/__init__.py",
        "gs_ipc/topo/transform.py",
        "gs_ipc/topo/storage.py",
        "gs_ipc/topo/registry.py",
        "gs_ipc/topo/manager.py",
        "gs_ipc/ipc/region_bvh.py",
        "gs_ipc/coupler/fem_cow.py",
        "gs_ipc/coupler/contact_cow.py",
        "gs_ipc/coupler/adhesion_cow.py",
        "gs_ipc/coupler/render_context.py",
    ]
    for rel in zero_numpy_files:
        path = repo_root / rel
        src = path.read_text(encoding="utf-8")
        assert numpy_pat.search(src) is None, f"NumPy reference found in {rel}"
        tree = ast.parse(src, filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                assert all(alias.name != "numpy" for alias in node.names), f"import numpy found in {rel}"
            elif isinstance(node, ast.ImportFrom):
                assert node.module != "numpy", f"from numpy import found in {rel}"

    # 2. Zero NumPy in all runtime retopo methods of gs_ipc/coupler/coupler.py
    coupler_path = repo_root / "gs_ipc/coupler/coupler.py"
    coupler_src = coupler_path.read_text(encoding="utf-8")
    coupler_lines = coupler_src.splitlines()
    coupler_tree = ast.parse(coupler_src, filename=str(coupler_path))
    runtime_methods = {
        "_absorb_external_geometry_mask",
        "_prepare_fem_render_visibility",
        "_sync_fem_render_visibility",
        "_sync_fem_skip_post_coupling",
        "_sync_pending_geometry_before_commit",
        "_clear_consumed_precommit_geometry",
        "_publish_topology_state",
        "find_intersections",
        "_check_intersections",
        "preprocess",
        "couple",
        "reset",
    }
    found_methods: set[str] = set()
    for node in ast.walk(coupler_tree):
        if isinstance(node, ast.ClassDef) and node.name == "IPCCoupler":
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name in runtime_methods:
                    found_methods.add(item.name)
                    method_src = "\n".join(coupler_lines[item.lineno - 1 : item.end_lineno])
                    assert numpy_pat.search(method_src) is None, f"NumPy reference found in IPCCoupler.{item.name}"
    assert found_methods == runtime_methods

    # 3. Zero hasattr / except Exception and pure ASCII across all gs_ipc/ files
    for py_path in (repo_root / "gs_ipc").rglob("*.py"):
        src = py_path.read_text(encoding="utf-8")
        assert forbidden_pat.search(src) is None, f"Forbidden pattern (hasattr / except Exception) in {py_path}"
        assert all(ord(ch) < 128 for ch in src), f"Non-ASCII character found in {py_path}"

    # 4. Zero monkeypatch.setattr targeting any genesis.* object across tests/
    genesis_targets = {"gs", "genesis", "scene", "sim", "fem_rc", "fem_solver", "rigid_solver"}
    for test_path in (repo_root / "tests").rglob("*.py"):
        src = test_path.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(test_path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "setattr":
                if node.args:
                    first = node.args[0]
                    root = first
                    while isinstance(root, ast.Attribute):
                        root = root.value
                    if isinstance(root, ast.Name):
                        assert root.id not in genesis_targets, (
                            f"Runtime setattr targeting Genesis object {root.id!r} in {test_path}:{node.lineno}"
                        )
                    if isinstance(first, ast.Constant) and isinstance(first.value, str):
                        assert not first.value.startswith("genesis."), (
                            f"Runtime setattr targeting {first.value!r} in {test_path}:{node.lineno}"
                        )

    # 5. Rev 10 exports and removal of transitional shims
    expected_exports = {
        "VERT",
        "EDGE",
        "TRI",
        "TET",
        "CooMatrix",
        "TopoChannelRegistry",
        "TopoTransform",
        "EntityTopology",
        "TopoManager",
        "BatchTopoManager",
    }
    assert expected_exports.issubset(set(gs_ipc.__all__))
    assert "TopologyManager" not in gs_ipc.__all__
    assert "TopologyManager" not in gs_ipc.topo.__all__
    assert "apply_csr_dense" not in gs_ipc.topo.__all__
    assert all(ord(ch) < 128 for ch in pathlib.Path(__file__).read_text(encoding="utf-8"))


def test_rev10_unbatched_topo_manager_contract(show_viewer, tmp_path):
    """CGQ Rev 10 contract test for unbatched `TopoManager` (`n_envs=0`), global splitting, immutable shift-only guard,
    cross-entity ownership rejection, and device constraint / stranded-vertex checks."""
    mesh_path = tmp_path / "cloth_3x3_unbatched.obj"
    _export_grid(mesh_path, nx=3, ny=3, span_x=0.20, span_y=0.20)

    scene = gs.Scene(
        sim_options=gs.options.SimOptions(dt=1e-2, gravity=(0.0, 0.0, -9.81)),
        coupler_options=IPCCouplerOptions(kappa=1e4),
        show_viewer=show_viewer,
    )
    plane = scene.add_entity(morph=gs.morphs.Plane())
    # Put mutable cloth FIRST and immutable cloth SECOND so splitting cloth_mut1 shifts cloth_imm's global indices!
    cloth_mut1 = scene.add_entity(
        morph=gs.morphs.Mesh(pos=(0.0, 0.0, 0.25), file=str(mesh_path)),
        material=IPCCloth(mutable_topology=True),
    )
    cloth_imm = scene.add_entity(
        morph=gs.morphs.Mesh(pos=(0.5, 0.0, 0.25), file=str(mesh_path)),
        material=IPCCloth(mutable_topology=False),
    )
    cloth_mut2 = scene.add_entity(
        morph=gs.morphs.Mesh(pos=(1.0, 0.0, 0.25), file=str(mesh_path)),
        material=IPCCloth(mutable_topology=True),
    )
    scene.build(n_envs=0)

    topo = scene.sim.coupler.topo
    assert isinstance(topo, TopoManager)
    assert topo.channels() == (VERT, EDGE, TRI, TET)
    assert topo.mutable_regions() == (1, 2)
    assert topo.region_of(cloth_mut1) == 1
    assert topo.region_of(cloth_imm) == 0
    assert topo.region_of(cloth_mut2) == 2
    assert topo.mutable_index(cloth_mut1) == 0
    assert topo.mutable_index(cloth_mut2) == 1
    with pytest.raises(ValueError, match="Geometry is immutable"):
        topo.mutable_index(cloth_imm)
    with pytest.raises(ValueError):
        topo.region_of(plane)

    assert topo.version == 0
    assert topo.epoch() == 0
    assert not topo.is_mutated()
    assert topo.is_shared(cloth_mut1) and topo.is_shared(cloth_imm) and topo.is_shared(cloth_mut2)

    # Unbatched queries must reject an explicit env argument
    with pytest.raises(TypeError):
        topo.epoch(0)  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        topo.is_mutated(0)  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        topo.is_shared(cloth_mut1, 0)  # type: ignore[call-arg]

    # No-op commits keep epoch and version unchanged
    topo.commit(None)
    topo.commit_regions([None, None])
    assert topo.version == 0 and topo.epoch() == 0 and not topo.is_mutated()

    t_m1 = topo.get_topology(cloth_mut1)
    t_imm = topo.get_topology(cloth_imm)
    t_m2 = topo.get_topology(cloth_mut2)
    split_m1 = _make_centroid_split_transform(t_m1, split_tri_idx=0)
    id_imm = _make_identity_transform(t_imm)
    id_m2 = _make_identity_transform(t_m2)

    # Reject dict, list, tuple, (env_indices, ...) on commit; reject dict, wrong length, 2D on commit_regions
    for bad_arg in ({0: split_m1}, [split_m1], (split_m1,), (_i32([0]), [split_m1])):
        with pytest.raises(TypeError):
            topo.commit(bad_arg)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        topo.commit(_i32([0]), [split_m1])  # type: ignore[misc]
    for bad_reg in ({0: split_m1}, [[split_m1], [None]], "ab", split_m1):
        with pytest.raises(TypeError):
            topo.commit_regions(bad_reg)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        topo.commit_regions([split_m1])
    with pytest.raises(ValueError):
        topo.commit_regions([[split_m1, None]])  # type: ignore[list-item]

    # Global commit: splitting cloth_mut1 shifts cloth_imm by +1 vert / +2 tris; cloth_mut2 stays shared!
    global_split = _concat_global_transform([split_m1, id_imm, id_m2])
    topo.commit(global_split)
    assert topo.version == 1 and topo.epoch() == 1 and topo.is_mutated()
    assert not topo.is_shared(cloth_mut1)
    assert topo.is_shared(cloth_imm)
    assert topo.is_shared(cloth_mut2)
    assert topo.get_topology(cloth_mut1).n_verts == 10
    assert topo.get_topology(cloth_imm).n_verts == 9
    assert topo.get_topology(cloth_mut2).n_verts == 9

    # Global commit attempting to mutate immutable cloth raises "Immutable topology block permits only a shift"
    t_m1_now = topo.get_topology(cloth_mut1)
    id_m1_now = _make_identity_transform(t_m1_now)
    split_imm = _make_centroid_split_transform(t_imm, split_tri_idx=0)
    with pytest.raises(ValueError, match="Immutable topology block permits only a shift"):
        topo.commit(_concat_global_transform([id_m1_now, split_imm, id_m2]))
    assert topo.epoch() == 1

    # Global commit with cross-entity triangle connectivity raises ownership error
    bad_global = _concat_global_transform([id_m1_now, id_imm, id_m2])
    bad_tris = bad_global.connectivity(TRI).clone()
    bad_tris[0, 2] = t_m1_now.n_verts  # vertex owned by cloth_imm inside cloth_mut1's triangle 0
    bad_cross_tri = (
        TopoTransform().register(VERT, bad_global.matrix(VERT)).register(TRI, bad_global.matrix(TRI), bad_tris)
    )
    with pytest.raises(ValueError, match="Invalid vertex index or connectivity crosses geometry ownership"):
        topo.commit(bad_cross_tri)
    assert topo.epoch() == 1

    # Global commit with cross-entity vertex lineage raises ownership error
    wv_base = bad_global.matrix(VERT)
    n_gv = int(wv_base.n_rows.item())
    cross_rows = [0, 0] + list(range(1, n_gv))
    cross_cols = [0, t_m1_now.n_verts] + list(range(1, n_gv))
    cross_vals = [0.5, 0.5] + [1.0] * (n_gv - 1)
    W_v_cross = _make_coo(cross_rows, cross_cols, cross_vals, n_gv, n_gv)
    bad_cross_v = (
        TopoTransform().register(VERT, W_v_cross).register(TRI, bad_global.matrix(TRI), bad_global.connectivity(TRI))
    )
    with pytest.raises(ValueError, match="Invalid vertex index or connectivity crosses geometry ownership"):
        topo.commit(bad_cross_v)
    assert topo.epoch() == 1

    # Unbatched device constraints: set/remove without env arg, reject non-device inputs
    pos_m2 = topo.get_positions(cloth_mut2)
    with pytest.raises(TypeError):
        topo.set_vertex_constraints(cloth_mut2, [0], pos_m2[:1])  # type: ignore[arg-type]
    topo.set_vertex_constraints(cloth_mut2, _i32([0]), pos_m2[:1])
    # Deleting all triangles incident to vertex 0 (keeping vertex 0) succeeds because vertex 0 is constrained!
    t_m2_cur = topo.get_topology(cloth_mut2)
    tris_m2 = t_m2_cur.tris
    keep_no_v0 = (tris_m2[:, 0] != 0) & (tris_m2[:, 1] != 0) & (tris_m2[:, 2] != 0)
    kept_idx = torch.nonzero(keep_no_v0, as_tuple=False).reshape(-1).to(dtype=gs.tc_int)
    n_kt = int(kept_idx.shape[0])
    W_t_no_v0 = CooMatrix(
        row=torch.arange(n_kt, dtype=gs.tc_int, device=gs.device),
        col=kept_idx.contiguous(),
        val=torch.ones((n_kt,), dtype=gs.tc_float, device=gs.device),
        nnz=_i32(n_kt),
        n_rows=_i32(n_kt),
        n_cols=_i32(t_m2_cur.n_tris),
    )
    stranded_v0_tf = (
        TopoTransform()
        .register(VERT, _make_identity_coo(t_m2_cur.n_verts))
        .register(TRI, W_t_no_v0, tris_m2[kept_idx.to(torch.int64)].contiguous())
    )
    # Without constraint on v0 -> rejected in Phase 1 as stranded non-fixed vertex
    topo.remove_vertex_constraints(cloth_mut2, _i32([0]))
    with pytest.raises(ValueError, match="Stranded non-fixed vertex without incident elements"):
        topo.commit_regions([None, stranded_v0_tf])
    assert topo.epoch() == 1
    # With constraint on v0 -> passes Phase 1 old_is_fixed check, then atomically rejected by shell derivation (0-mass)
    topo.set_vertex_constraints(cloth_mut2, _i32([0]), pos_m2[:1])
    with pytest.raises(ValueError, match="belong to a triangle"):
        topo.commit_regions([None, stranded_v0_tf])
    assert topo.epoch() == 1 and not scene.sim.coupler._region_registry.is_batch_pending
    # Compacted deletion removing v0 alongside its incident tris commits and steps cleanly
    topo.commit_regions([None, _make_delete_tris_transform(t_m2_cur, keep_no_v0)])
    assert topo.epoch() == 2 and topo.get_topology(cloth_mut2).n_tris == n_kt
    scene.step()


def test_rev10_batched_topo_manager_contract_and_slack_reuse(show_viewer, tmp_path):
    """CGQ Rev 10 contract test for `BatchTopoManager` (`n_envs=1` and `n_envs=2`), strict `env_indices` validation,
    DLPack acceptance, empty/all-None no-ops, and fixed-capacity slack buffer reuse across consecutive commits."""
    mesh_path = tmp_path / "cloth_3x3_batched_contract.obj"
    _export_grid(mesh_path, nx=3, ny=3, span_x=0.20, span_y=0.20)

    # Part A: n_envs == 1 MUST still expose BatchTopoManager (num_envs == 1)
    scene1 = gs.Scene(
        sim_options=gs.options.SimOptions(dt=1e-2, gravity=(0.0, 0.0, -9.81)),
        coupler_options=IPCCouplerOptions(kappa=1e4),
        show_viewer=show_viewer,
    )
    scene1.add_entity(morph=gs.morphs.Plane())
    cloth1 = scene1.add_entity(
        morph=gs.morphs.Mesh(pos=(0.0, 0.0, 0.25), file=str(mesh_path)),
        material=IPCCloth(mutable_topology=True),
    )
    scene1.build(n_envs=1)
    topo1 = scene1.sim.coupler.topo
    assert isinstance(topo1, BatchTopoManager)
    assert topo1.num_envs == 1
    with pytest.raises(TypeError):
        topo1.epoch()  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        topo1.is_mutated()  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        topo1.is_shared(cloth1)  # type: ignore[call-arg]
    split1 = _make_centroid_split_transform(topo1.get_topology(cloth1, 0), split_tri_idx=0)
    with pytest.raises(TypeError):
        topo1.commit(split1)  # type: ignore[call-arg]
    topo1.commit(_i32([0]), [split1])
    assert topo1.epoch(0) == 1 and topo1.is_mutated(0) and topo1.get_topology(cloth1, 0).n_verts == 10
    scene1.step()

    # Part B: n_envs == 2 with 2 mutable cloths
    scene = gs.Scene(
        sim_options=gs.options.SimOptions(dt=1e-2, gravity=(0.0, 0.0, -9.81)),
        coupler_options=IPCCouplerOptions(kappa=1e4),
        show_viewer=show_viewer,
    )
    scene.add_entity(morph=gs.morphs.Plane())
    cloth_a = scene.add_entity(
        morph=gs.morphs.Mesh(pos=(0.0, 0.0, 0.25), file=str(mesh_path)),
        material=IPCCloth(mutable_topology=True),
    )
    cloth_b = scene.add_entity(
        morph=gs.morphs.Mesh(pos=(0.5, 0.0, 0.25), file=str(mesh_path)),
        material=IPCCloth(mutable_topology=True),
    )
    scene.build(n_envs=2)
    topo = scene.sim.coupler.topo
    assert isinstance(topo, BatchTopoManager)
    assert topo.num_envs == 2
    assert topo.mutable_regions() == (1, 2)

    with pytest.raises(ValueError):
        topo.epoch(-1)
    with pytest.raises(ValueError):
        topo.epoch(2)
    with pytest.raises(TypeError):
        topo.epoch(True)

    # Empty env_indices no-op and all-None no-op
    topo.commit(_i32([]), [])
    topo.commit_regions(_i32([]), [])
    topo.commit(_i32([0, 1]), [None, None])
    topo.commit_regions(_i32([0]), [[None, None]])
    assert topo.version == 0 and topo.epoch(0) == 0 and topo.epoch(1) == 0

    tf_a = _make_centroid_split_transform(topo.get_topology(cloth_a, 0), split_tri_idx=0)
    tf_id_b = _make_identity_transform(topo.get_topology(cloth_b, 0))
    global_tf = _concat_global_transform([tf_a, tf_id_b])

    # Reject host/NumPy/list/wrong-dtype/wrong-device env_indices with TypeError
    bad_env_types = [
        [0],
        np.array([0], dtype=np.int32),
        torch.tensor([0], dtype=torch.int64, device=gs.device),
        _DLPackWrapper(_i32([0]), override_device=(1, 0) if gs.device.type == "cuda" else (2, 0)),
    ]
    if gs.device.type == "cuda":
        bad_env_types.append(torch.tensor([0], dtype=gs.tc_int, device="cpu"))
    for bad_envs in bad_env_types:
        with pytest.raises(TypeError):
            topo.commit(bad_envs, [global_tf])  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            topo.commit_regions(bad_envs, [[tf_a, None]])  # type: ignore[arg-type]

    # Reject out-of-range and duplicate env_indices with exact ValueError message
    for bad_vals in (_i32([-1]), _i32([2]), _i32([0, 0])):
        with pytest.raises(ValueError, match="Invalid or duplicate topology environment"):
            topo.commit(bad_vals, [None] * len(bad_vals))
        with pytest.raises(ValueError, match="Invalid or duplicate topology environment"):
            topo.commit_regions(bad_vals, [[None, None]] * len(bad_vals))

    # Reject dict, scalar, wrong rank, length mismatch
    with pytest.raises(TypeError):
        topo.commit(_i32([0]), {0: global_tf})  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        topo.commit(_i32([0]), global_tf)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        topo.commit(_i32([0]), [[global_tf]])  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        topo.commit(_i32([0]), [global_tf, global_tf])
    with pytest.raises(TypeError):
        topo.commit_regions(_i32([0]), [tf_a])  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        topo.commit_regions(_i32([0]), [tf_a, None])  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        topo.commit_regions(_i32([0]), {0: [tf_a, None]})  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        topo.commit_regions(_i32([0]), [[tf_a]])

    # Same-device DLPack env_indices accepted
    topo.commit_regions(_DLPackWrapper(_i32([1])), [[tf_a, None]])  # type: ignore[arg-type]
    assert topo.epoch(1) == 1 and topo.is_mutated(1) and not topo.is_mutated(0)
    assert topo.is_shared(cloth_b, 1) and not topo.is_shared(cloth_a, 1)

    # Slack-capacity buffer reuse across two consecutive commits on env 0
    CAP = 64
    wv_row = torch.full((CAP,), -1, dtype=gs.tc_int, device=gs.device)
    wv_col = torch.full((CAP,), -1, dtype=gs.tc_int, device=gs.device)
    wv_val = torch.full((CAP,), -99.0, dtype=gs.tc_float, device=gs.device)
    wv_nnz = _i32(0)
    wv_nr = _i32(0)
    wv_nc = _i32(0)

    wt_row = torch.full((CAP,), -1, dtype=gs.tc_int, device=gs.device)
    wt_col = torch.full((CAP,), -1, dtype=gs.tc_int, device=gs.device)
    wt_val = torch.full((CAP,), -99.0, dtype=gs.tc_float, device=gs.device)
    wt_nnz = _i32(0)
    wt_nr = _i32(0)
    wt_nc = _i32(0)
    tris_buf = torch.full((CAP, 3), -1, dtype=gs.tc_int, device=gs.device)

    W_v_reused = CooMatrix(row=wv_row, col=wv_col, val=wv_val, nnz=wv_nnz, n_rows=wv_nr, n_cols=wv_nc)
    W_t_reused = CooMatrix(row=wt_row, col=wt_col, val=wt_val, nnz=wt_nnz, n_rows=wt_nr, n_cols=wt_nc)
    tf_reused = TopoTransform().register(VERT, W_v_reused).register(TRI, W_t_reused, tris_buf)

    def load_into_reused(src_tf: TopoTransform) -> None:
        sv = src_tf.matrix(VERT)
        st = src_tf.matrix(TRI)
        sv_nnz = int(sv.nnz.item())
        st_nnz = int(st.nnz.item())
        st_nr = int(st.n_rows.item())
        wv_row[:sv_nnz].copy_(sv.row[:sv_nnz])
        wv_col[:sv_nnz].copy_(sv.col[:sv_nnz])
        wv_val[:sv_nnz].copy_(sv.val[:sv_nnz])
        wv_nnz.copy_(sv.nnz)
        wv_nr.copy_(sv.n_rows)
        wv_nc.copy_(sv.n_cols)
        wt_row[:st_nnz].copy_(st.row[:st_nnz])
        wt_col[:st_nnz].copy_(st.col[:st_nnz])
        wt_val[:st_nnz].copy_(st.val[:st_nnz])
        wt_nnz.copy_(st.nnz)
        wt_nr.copy_(st.n_rows)
        wt_nc.copy_(st.n_cols)
        src_tris = src_tf.connectivity(TRI)
        assert src_tris is not None
        tris_buf[:st_nr].copy_(src_tris[:st_nr])

    # Commit 1 using slack buffers: 9 -> 10 verts, 8 -> 10 tris
    load_into_reused(_make_centroid_split_transform(topo.get_topology(cloth_a, 0), split_tri_idx=0))
    topo.commit_regions(_i32([0]), [[tf_reused, None]])
    snap1 = topo.get_topology(cloth_a, 0)
    assert snap1.n_verts == 10 and snap1.n_tris == 10 and topo.epoch(0) == 1

    # Commit 2 overwriting the EXACT SAME slack buffers in place: 10 -> 11 verts, 10 -> 12 tris
    load_into_reused(_make_centroid_split_transform(snap1, split_tri_idx=1))
    topo.commit_regions(_i32([0]), [[tf_reused, None]])
    snap2 = topo.get_topology(cloth_a, 0)
    assert snap1.n_verts == 10 and snap1.n_tris == 10
    assert snap2.n_verts == 11 and snap2.n_tris == 12 and topo.epoch(0) == 2
    assert topo.is_shared(cloth_b, 0)
    scene.step()


def test_batched_cloth_retopo_mixed_clean_mutated_and_reset(show_viewer, tmp_path):
    N_ENVS = 4
    N_PRE = 3
    N_MID = 6
    N_POST = 4

    mesh_path = tmp_path / "cloth_5x5.obj"
    _export_grid(mesh_path, nx=5, ny=5, span_x=0.24, span_y=0.24)

    def build_scene(n_envs: int):
        scene = gs.Scene(
            sim_options=gs.options.SimOptions(dt=1e-2, gravity=(0.0, 0.0, -9.81)),
            coupler_options=IPCCouplerOptions(kappa=1e4),
            show_viewer=show_viewer,
        )
        scene.add_entity(morph=gs.morphs.Plane())
        cloth_a = scene.add_entity(
            morph=gs.morphs.Mesh(pos=(0.0, 0.0, 0.25), file=str(mesh_path)),
            material=IPCCloth(bending="quadratic", mutable_topology=True),
        )
        cloth_b = scene.add_entity(
            morph=gs.morphs.Mesh(pos=(0.5, 0.0, 0.25), file=str(mesh_path)),
            material=IPCCloth(bending="hinge", mutable_topology=True),
        )
        scene.build(n_envs=n_envs)
        for cloth in (cloth_a, cloth_b):
            init_pos = cloth.get_verts_pos()
            pin_idx = [20, 24]
            target = init_pos[..., pin_idx, :].clone()
            cloth.set_vertex_constraints(verts_idx_local=pin_idx, target_poss=target)
        return scene, cloth_a, cloth_b

    scene, cloth_a, cloth_b = build_scene(N_ENVS)
    coupler = scene.sim.coupler
    topo = coupler.topo
    assert isinstance(topo, BatchTopoManager)

    assert topo.version == 0
    for i_b in range(N_ENVS):
        assert not topo.is_mutated(i_b)
        assert topo.epoch(i_b) == 0
        assert topo.is_shared(cloth_a, i_b)
        assert topo.is_shared(cloth_b, i_b)

    for _ in range(N_PRE):
        scene.step()

    topo_a1 = topo.get_topology(cloth_a, 1)
    tri_cx_a = topo_a1.rest_pos[topo_a1.tris.to(torch.int64), 0].mean(dim=1)
    cut_a_transform = _make_delete_tris_transform(topo_a1, torch.abs(tri_cx_a) > 0.05)
    split_a_transform = _make_centroid_split_transform(topo.get_topology(cloth_a, 2), split_tri_idx=0)

    topo_b2 = topo.get_topology(cloth_b, 2)
    tri_cx_b = topo_b2.rest_pos[topo_b2.tris.to(torch.int64), 0].mean(dim=1)
    cut_b_transform = _make_delete_tris_transform(topo_b2, torch.abs(tri_cx_b - 0.5) > 0.05)

    topo.commit_regions(
        _i32([1, 2]),
        [
            [cut_a_transform, None],
            [split_a_transform, cut_b_transform],
        ],
    )

    assert topo.version == 1
    assert not topo.is_mutated(0)
    assert topo.is_mutated(1)
    assert topo.is_mutated(2)
    assert not topo.is_mutated(3)
    assert topo.is_shared(cloth_b, 1)
    assert not topo.is_shared(cloth_a, 1)
    assert not topo.is_shared(cloth_a, 2)
    assert not topo.is_shared(cloth_b, 2)
    assert topo.epoch(0) == 0 and topo.epoch(1) == 1 and topo.epoch(2) == 1 and topo.epoch(3) == 0
    assert topo.get_topology(cloth_a, 1).n_verts == 20
    assert topo.get_topology(cloth_a, 2).n_verts == 26
    assert topo.get_topology(cloth_b, 2).n_verts == 20

    for _ in range(N_MID):
        scene.step()

    pos_a0 = topo.get_positions(cloth_a, 0)
    pos_a3 = topo.get_positions(cloth_a, 3)
    pos_b0 = topo.get_positions(cloth_b, 0)
    pos_b3 = topo.get_positions(cloth_b, 3)
    assert_allclose(pos_a0, pos_a3, atol=1e-12)
    assert_allclose(pos_b0, pos_b3, atol=1e-12)

    for i_b in range(N_ENVS):
        for cloth in (cloth_a, cloth_b):
            pos = topo.get_positions(cloth, i_b)
            assert torch.isfinite(pos).all()
            assert (pos[:, 2] > 0.0).all()

    pos_a1_mid = topo.get_positions(cloth_a, 1).clone()
    pos_b1_mid = topo.get_positions(cloth_b, 1).clone()
    pos_a2_mid = topo.get_positions(cloth_a, 2).clone()
    pos_b2_mid = topo.get_positions(cloth_b, 2).clone()

    # Single-env reference parity for mutated env 1 and env 2 (reusing one 1-env BatchTopoManager scene via reset)
    ref_scene, ref_a, ref_b = build_scene(1)
    for _ in range(N_PRE):
        ref_scene.step()
    ref_scene.sim.coupler.topo.commit_regions(_i32([0]), [[cut_a_transform, None]])
    for _ in range(N_MID):
        ref_scene.step()
    assert_allclose(pos_a1_mid, ref_scene.sim.coupler.topo.get_positions(ref_a, 0), atol=1e-8)
    assert_allclose(pos_b1_mid, ref_scene.sim.coupler.topo.get_positions(ref_b, 0), atol=1e-8)

    ref_scene.reset()
    for _ in range(N_PRE):
        ref_scene.step()
    ref_scene.sim.coupler.topo.commit_regions(_i32([0]), [[split_a_transform, cut_b_transform]])
    for _ in range(N_MID):
        ref_scene.step()
    assert_allclose(pos_a2_mid, ref_scene.sim.coupler.topo.get_positions(ref_a, 0), atol=1e-8)
    assert_allclose(pos_b2_mid, ref_scene.sim.coupler.topo.get_positions(ref_b, 0), atol=1e-8)

    # Selective reset of env 1 restores env 1 to clean while env 2 remains mutated
    scene.reset(envs_idx=[1])
    assert not topo.is_mutated(1)
    assert topo.is_shared(cloth_a, 1)
    assert topo.epoch(1) == 0
    assert topo.is_mutated(2)
    assert topo.epoch(2) == 1
    assert topo.get_topology(cloth_a, 1).n_tris == topo.get_topology(cloth_a, 0).n_tris

    for _ in range(N_POST):
        scene.step()

    for i_b in range(N_ENVS):
        for cloth in (cloth_a, cloth_b):
            pos = topo.get_positions(cloth, i_b)
            assert torch.isfinite(pos).all()
            assert (pos[:, 2] > 0.0).all()
    assert len(coupler.find_intersections()) == 0
    assert len(coupler._cow_contact_system.find_intersections_mutated()) == 0


def test_batched_retopo_atomic_rollback_and_intersection_check(show_viewer, tmp_path):
    mesh_path = tmp_path / "ring_cloth.obj"
    _export_ring_grid(mesh_path, span=0.30)

    scene = gs.Scene(
        sim_options=gs.options.SimOptions(dt=1e-2, gravity=(0.0, 0.0, -9.81)),
        coupler_options=IPCCouplerOptions(kappa=1e4, intersection_check=True),
        show_viewer=show_viewer,
    )
    scene.add_entity(morph=gs.morphs.Plane())
    # Fixed vertical pillar standing straight through the center opening [-0.05, 0.05]^2 of the ring cloth
    scene.add_entity(
        morph=gs.morphs.Box(pos=(0.0, 0.0, 0.25), size=(0.04, 0.04, 0.24), fixed=True),
    )
    cloth = scene.add_entity(
        morph=gs.morphs.Mesh(pos=(0.0, 0.0, 0.25), file=str(mesh_path)),
        material=IPCCloth(mutable_topology=True),
    )
    scene.build(n_envs=2)
    for _ in range(2):
        scene.step()

    topo = scene.sim.coupler.topo
    pos0_before = topo.get_positions(cloth, 0).clone()
    pos1_before = topo.get_positions(cloth, 1).clone()
    ver_before = topo.version

    valid_split = _make_centroid_split_transform(topo.get_topology(cloth, 0), split_tri_idx=0)

    # 1. Invalid transform in env 1 (weights do not sum to 1) rolls back entire 2-env batch atomically
    t1 = topo.get_topology(cloth, 1)
    bad_wv = _make_coo(list(range(t1.n_verts)), list(range(t1.n_verts)), [0.5] * t1.n_verts, t1.n_verts, t1.n_verts)
    bad_transform = TopoTransform().register(VERT, bad_wv).register(TRI, _make_identity_coo(t1.n_tris), t1.tris.clone())
    with pytest.raises(ValueError):
        topo.commit(_i32([0, 1]), [valid_split, bad_transform])

    assert topo.version == ver_before
    assert topo.epoch(0) == 0 and topo.epoch(1) == 0
    assert not topo.is_mutated(0) and not topo.is_mutated(1)
    assert topo.is_shared(cloth, 0) and topo.is_shared(cloth, 1)
    assert_allclose(topo.get_positions(cloth, 0), pos0_before, atol=0.0)
    assert_allclose(topo.get_positions(cloth, 1), pos1_before, atol=0.0)

    # 2. Valid transform on env 1 that bridges triangles across the center opening (cutting straight through the pillar)
    old_tris = t1.tris.tolist()
    bridge_tris = old_tris + [[5, 6, 10], [5, 10, 9]]
    n_t_old = len(old_tris)
    wt_rows = list(range(len(bridge_tris)))
    wt_cols = list(range(n_t_old)) + [0, 1]
    wt_vals = [0.5, 0.5] + [1.0] * (n_t_old - 2) + [0.5, 0.5]
    intersecting_transform = (
        TopoTransform()
        .register(VERT, _make_identity_coo(t1.n_verts))
        .register(TRI, _make_coo(wt_rows, wt_cols, wt_vals, len(bridge_tris), n_t_old), _i32(bridge_tris))
    )

    with pytest.raises(gs.GenesisException, match="intersection"):
        topo.commit(_i32([0, 1]), [valid_split, intersecting_transform], check_intersections=True)

    assert topo.version == ver_before
    assert topo.epoch(0) == 0 and topo.epoch(1) == 0
    assert not topo.is_mutated(0) and not topo.is_mutated(1)
    assert topo.is_shared(cloth, 0) and topo.is_shared(cloth, 1)
    assert_allclose(topo.get_positions(cloth, 0), pos0_before, atol=0.0)
    assert_allclose(topo.get_positions(cloth, 1), pos1_before, atol=0.0)

    # 3. Valid commit on env 0 alone succeeds and steps cleanly
    topo.commit(_i32([0]), [valid_split], check_intersections=True)
    assert topo.version == ver_before + 1
    assert topo.is_mutated(0) and not topo.is_mutated(1)
    for _ in range(3):
        scene.step()
    assert torch.isfinite(topo.get_positions(cloth, 0)).all()
    assert torch.isfinite(topo.get_positions(cloth, 1)).all()


def test_batched_retopo_moving_rigid_two_way_coupling(show_viewer, tmp_path):
    N_STEPS = 30
    CLOTH_Z = 0.38
    BOX_HALF = 0.04
    BOX_Z = 0.46

    mesh_path = tmp_path / "trampoline_9x9.obj"
    _export_grid(mesh_path, nx=9, ny=9, span_x=0.40, span_y=0.40)

    scene = gs.Scene(
        sim_options=gs.options.SimOptions(dt=1e-2, gravity=(0.0, 0.0, -9.81)),
        coupler_options=IPCCouplerOptions(kappa=1e4),
        show_viewer=show_viewer,
    )
    scene.add_entity(morph=gs.morphs.Plane())
    cloth = scene.add_entity(
        morph=gs.morphs.Mesh(pos=(0.0, 0.0, CLOTH_Z), file=str(mesh_path)),
        material=IPCCloth(bending="hinge", bending_E=1e6, mutable_topology=True),
    )
    box = scene.add_entity(
        morph=gs.morphs.Box(pos=(0.0, 0.0, BOX_Z), size=(2.0 * BOX_HALF, 2.0 * BOX_HALF, 2.0 * BOX_HALF)),
        material=IPCRigid(rho=500.0),
    )
    scene.build(n_envs=3)
    assert scene.sim.coupler.has_moving_rigid_coupling

    corners = [0, 8, 72, 80]
    corner_pos = cloth.get_verts_pos()[:, corners, :].clone()
    cloth.set_vertex_constraints(verts_idx_local=corners, target_poss=corner_pos)

    scene.step()

    topo = scene.sim.coupler.topo
    split_trampoline = _make_centroid_split_transform(topo.get_topology(cloth, 1), split_tri_idx=0)
    t2 = topo.get_topology(cloth, 2)
    tri_centers = t2.rest_pos[t2.tris.to(torch.int64)].mean(dim=1)
    keep_rim = (torch.abs(tri_centers[:, 0]) > 0.10) | (torch.abs(tri_centers[:, 1]) > 0.10)
    hole_trampoline = _make_delete_tris_transform(t2, keep_rim)

    topo.commit(_i32([1, 2]), [split_trampoline, hole_trampoline])

    for _ in range(N_STEPS):
        scene.step()

    box_pos = box.get_pos()
    box_z0 = float(box_pos[0, 2])
    box_z1 = float(box_pos[1, 2])
    box_z2 = float(box_pos[2, 2])

    cloth_z0_min = float(topo.get_positions(cloth, 0)[:, 2].min())
    cloth_z1_min = float(topo.get_positions(cloth, 1)[:, 2].min())

    assert box_z0 - BOX_HALF > cloth_z0_min
    assert box_z1 - BOX_HALF > cloth_z1_min
    assert box_z0 > 0.20
    assert box_z1 > 0.20
    assert abs(box_z1 - box_z0) < 0.02

    assert box_z2 < box_z0 - 0.10
    assert box_z2 < 0.12
    assert torch.isfinite(topo.get_positions(cloth, 2)).all()
    assert len(scene.sim.coupler.find_intersections()) == 0
    assert len(scene.sim.coupler._cow_contact_system.find_intersections_mutated()) == 0


def test_batched_retopo_rcc_adhesion_peel_with_cut(show_viewer, tmp_path):
    BOX_BOTTOM = 0.30
    CONTACT_THICKNESS = 1e-3
    D_HAT = 1e-3
    N_BOND_STEPS = 5
    N_PEEL_STEPS = 18

    strip_path = tmp_path / "adhesion_strip.obj"
    _export_grid(strip_path, nx=11, ny=3, span_x=0.10, span_y=0.02)

    tabular = ContactTabular()
    tape_elem, ceiling_elem = tabular.create("tape"), tabular.create("ceiling")
    tabular.insert(
        tape_elem,
        ceiling_elem,
        friction_rate=0.1,
        resistance=1e4,
        adhesion=Adhesion(
            Cn=0.5,
            Ct=0.5,
            W=1.0,
            eta=100.0,
            bonding_rate=1.0,
            beta0=1.0,
        ),
    )

    scene = gs.Scene(
        sim_options=gs.options.SimOptions(dt=1e-2, gravity=(0.0, 0.0, -9.81)),
        coupler_options=IPCCouplerOptions(d_hat=D_HAT, contact_tabular=tabular),
        show_viewer=show_viewer,
    )
    scene.add_entity(morph=gs.morphs.Plane())
    scene.add_entity(
        morph=gs.morphs.Box(
            pos=(0.0, 0.0, BOX_BOTTOM + 0.025),
            size=(0.14, 0.04, 0.05),
            fixed=True,
        ),
        material=IPCRigid(contact_element=ceiling_elem),
    )
    tape = scene.add_entity(
        morph=gs.morphs.Mesh(
            pos=(0.0, 0.0, BOX_BOTTOM - CONTACT_THICKNESS - 0.5 * D_HAT),
            file=str(strip_path),
        ),
        material=IPCCloth(
            thickness=CONTACT_THICKNESS,
            contact_element=tape_elem,
            mutable_topology=True,
        ),
    )
    scene.build(n_envs=2)

    for _ in range(N_BOND_STEPS):
        scene.step()

    topo = scene.sim.coupler.topo
    t1 = topo.get_topology(tape, 1)
    tri_cx = t1.rest_pos[t1.tris.to(torch.int64), 0].mean(dim=1)
    cut_transform = _make_delete_tris_transform(t1, torch.abs(tri_cx) > 0.01)
    topo.commit(_i32([1]), [cut_transform])

    cow_adh = scene.sim.coupler._cow_contact_system.adhesion_model
    assert cow_adh is not None
    keys_a, _keys_b, betas, _ttls = cow_adh.read_live_entries()
    assert len(keys_a) > 0 and bool((betas > 0.0).any().item())

    pos1_after_cut = topo.get_positions(tape, 1)
    right_tip_idx = torch.nonzero(pos1_after_cut[:, 0] > pos1_after_cut[:, 0].max() - 1e-4, as_tuple=False)[..., 0]
    pull_target = pos1_after_cut[right_tip_idx].clone()
    pull_target[:, 2] -= 0.05
    topo.set_vertex_constraints(
        tape,
        1,
        right_tip_idx,
        pull_target,
        is_soft_constraint=True,
        stiffness=50.0,
    )

    for _ in range(N_PEEL_STEPS):
        scene.step()

    pos0 = topo.get_positions(tape, 0)
    gaps0 = BOX_BOTTOM - pos0[:, 2]
    assert ((gaps0 > CONTACT_THICKNESS) & (gaps0 < CONTACT_THICKNESS + D_HAT)).all()

    pos1 = topo.get_positions(tape, 1)
    left_mask = pos1[:, 0] < 0.0
    right_mask = pos1[:, 0] > 0.0
    assert left_mask.any() and right_mask.any()
    gaps1_left = BOX_BOTTOM - pos1[left_mask, 2]
    assert ((gaps1_left > CONTACT_THICKNESS) & (gaps1_left < CONTACT_THICKNESS + D_HAT)).all()
    assert float(pos1[right_tip_idx, 2].mean()) < BOX_BOTTOM - 0.025


def test_batched_retopo_dynamic_mesh_offscreen_render(show_viewer, tmp_path):
    mesh_path = tmp_path / "render_cloth_5x5.obj"
    _export_grid(mesh_path, nx=5, ny=5, span_x=0.30, span_y=0.30)

    scene = gs.Scene(
        sim_options=gs.options.SimOptions(dt=1e-2, gravity=(0.0, 0.0, -9.81)),
        coupler_options=IPCCouplerOptions(kappa=1e4),
        show_viewer=show_viewer,
    )
    cloth = scene.add_entity(
        morph=gs.morphs.Mesh(pos=(0.0, 0.0, 0.50), euler=(90.0, 0.0, 0.0), file=str(mesh_path)),
        material=IPCCloth(mutable_topology=True),
    )
    camera = scene.add_camera(
        res=(64, 64),
        pos=(0.0, -1.0, 0.50),
        lookat=(0.0, 0.0, 0.50),
        fov=40,
    )
    scene.build(n_envs=3)
    coupler = scene.sim.coupler
    assert isinstance(coupler.render_context, IPCScopedRenderContext)

    # Pin top corner so F-12 constraint markers visibility is also exercised when envs mutate
    cloth.set_vertex_constraints(verts_idx_local=[20], target_poss=cloth.get_verts_pos()[:, [20], :].clone())

    def render_masks():
        _, _, segmentation, _ = camera.render(rgb=False, segmentation=True)
        return segmentation > 0

    masks_init = render_masks()
    assert masks_init[0].any()
    assert (masks_init == masks_init[0]).all()
    init_pixels = int(masks_init[0].sum())

    topo = coupler.topo
    t1 = topo.get_topology(cloth, 1)
    keep_left = t1.rest_pos[t1.tris.to(torch.int64), 0].mean(dim=1) < 0.0
    half_transform = _make_delete_tris_transform(t1, keep_left)
    split_transform = _make_centroid_split_transform(topo.get_topology(cloth, 2), split_tri_idx=0)

    topo.commit(_i32([1, 2]), [half_transform, split_transform])

    # F-12: FEMScopedRenderContext visibility mask hides static cloth + constraint markers on mutated envs [1, 2]
    fem_rc = coupler._fem_solver.render_context
    assert fem_rc is not None
    assert fem_rc._entities_is_active[cloth].tolist() == [True, False, False]

    masks_after_commit = render_masks()
    assert (masks_after_commit[0] == masks_init[0]).all()
    pixels_env1 = int(masks_after_commit[1].sum())
    pixels_env2 = int(masks_after_commit[2].sum())
    assert 0.25 * init_pixels < pixels_env1 < 0.70 * init_pixels
    assert abs(pixels_env2 - init_pixels) <= 0.15 * init_pixels

    for _ in range(10):
        scene.step()
    masks_stepped = render_masks()
    row_before_env2 = float(masks_after_commit[2].nonzero()[0].mean())
    row_after_env2 = float(masks_stepped[2].nonzero()[0].mean())
    assert row_after_env2 > row_before_env2 + 2.0

    # Selective reset of env 1 restores env 1 while env 2 stays stepped & mutated
    scene.reset(envs_idx=[1])
    assert fem_rc._entities_is_active[cloth].tolist() == [True, True, False]
    masks_partial_reset = render_masks()
    assert (masks_partial_reset[1] == masks_init[0]).all()
    assert (masks_partial_reset[2] == masks_stepped[2]).all()

    # Full reset restores all 3 envs to initial cloth
    scene.reset()
    masks_full_reset = render_masks()
    assert (masks_full_reset == masks_init[0]).all()


def test_batched_retopo_unbatched_reset_clears_stale_pairs(show_viewer, tmp_path):
    """F-1 regression: resetting the last mutated environment clears stale CoW contact pair counts."""
    mesh_path = tmp_path / "cloth_3x3.obj"
    _export_grid(mesh_path, nx=3, ny=3, span_x=0.20, span_y=0.20)

    scene = gs.Scene(
        sim_options=gs.options.SimOptions(dt=1e-2, gravity=(0.0, 0.0, -9.81)),
        coupler_options=IPCCouplerOptions(d_hat=5e-3, kappa=1e4),
        show_viewer=show_viewer,
    )
    scene.add_entity(morph=gs.morphs.Plane())
    scene.add_entity(
        morph=gs.morphs.Mesh(pos=(0.0, 0.0, 0.25), file=str(mesh_path)),
        material=IPCCloth(thickness=1e-3, mutable_topology=False),
    )
    cloth_mut = scene.add_entity(
        morph=gs.morphs.Mesh(pos=(0.0, 0.0, 0.254), file=str(mesh_path)),
        material=IPCCloth(thickness=1e-3, mutable_topology=True),
    )
    scene.build(n_envs=0)

    coupler = scene.sim.coupler
    topo = coupler.topo
    assert isinstance(topo, TopoManager)
    cc = coupler._cow_contact_system

    topo.commit_regions([_make_identity_transform(topo.get_topology(cloth_mut))])
    pos_mut = topo.get_positions(cloth_mut)
    topo.set_vertex_constraints(cloth_mut, _i32([0]), pos_mut[:1])
    scene.step()
    scene.sim.check_errno()
    assert int(qd_to_torch(cc.pairs.n_pairs, copy=False).sum().item()) > 0

    scene.reset()
    assert not topo.is_mutated()
    assert bool((qd_to_torch(cc.pairs.n_pairs, copy=False) == 0).all().item())
    assert bool((qd_to_torch(cc.lagged_pairs.n_pairs, copy=False) == 0).all().item())

    scene.step()
    scene.sim.check_errno()
    assert bool((qd_to_torch(cc.pairs.n_pairs, copy=False) == 0).all().item())
    assert bool((qd_to_torch(coupler._errno_data.errno, copy=False) == 0).all().item())


def test_batched_retopo_fault_injection_gravity_aliasing_and_validation(show_viewer, tmp_path, monkeypatch):
    """Regressions for F-2, F-3, F-4, F-5, F-7, F-8, F-9, F-13 on a 2-env mutable cloth scene."""
    mesh_path = tmp_path / "cloth_3x3_rework.obj"
    _export_grid(mesh_path, nx=3, ny=3, span_x=0.20, span_y=0.20)

    scene = gs.Scene(
        sim_options=gs.options.SimOptions(dt=1e-2, gravity=(0.0, 0.0, -9.81)),
        coupler_options=IPCCouplerOptions(kappa=1e4),
        show_viewer=show_viewer,
    )
    scene.add_entity(morph=gs.morphs.Plane())
    cloth = scene.add_entity(
        morph=gs.morphs.Mesh(pos=(0.0, 0.0, 0.25), file=str(mesh_path)),
        material=IPCCloth(mutable_topology=True),
    )
    scene.build(n_envs=2)

    coupler = scene.sim.coupler
    topo = coupler.topo
    registry = coupler._region_registry
    fem_cow = coupler._fem_cow_state
    cc = coupler._cow_contact_system

    # F-8a: W_v collapsing all vertices to parent 0 must raise ValueError (degenerate rest geometry)
    t0 = topo.get_topology(cloth, 0)
    collapse_wv = _make_coo(list(range(t0.n_verts)), [0] * t0.n_verts, [1.0] * t0.n_verts, t0.n_verts, t0.n_verts)
    id_wt = _make_identity_coo(t0.n_tris)
    collapse_tf = TopoTransform().register(VERT, collapse_wv).register(TRI, id_wt, t0.tris.clone())
    with pytest.raises(ValueError, match="Degenerate"):
        topo.commit(_i32([0]), [collapse_tf], check_intersections=True)
    assert topo.version == 0 and not topo.is_mutated(0)

    # F-8b: non-degenerate rest geometry with collapsed live positions must raise ValueError ("positive area")
    collapsed_live = torch.full((1, t0.n_verts, 3), 0.25, dtype=gs.tc_float, device=gs.device)
    cloth.set_verts_pos(collapsed_live, envs_idx=[0])
    with pytest.raises(ValueError, match="positive area"):
        topo.commit(_i32([0]), [_make_identity_transform(t0)], check_intersections=True)
    assert topo.version == 0 and not topo.is_mutated(0)
    scene.reset()

    # F-13: validate=False skips convexity check while still rejecting out-of-range indices
    t0 = topo.get_topology(cloth, 0)
    nonconvex_wv = _make_coo(
        list(range(t0.n_verts)), list(range(t0.n_verts)), [0.9] * t0.n_verts, t0.n_verts, t0.n_verts
    )
    nonconvex_tf = (
        TopoTransform().register(VERT, nonconvex_wv).register(TRI, _make_identity_coo(t0.n_tris), t0.tris.clone())
    )
    with pytest.raises(ValueError):
        topo.commit(_i32([0]), [nonconvex_tf], validate=True)
    oob_wv = _make_coo(
        list(range(t0.n_verts)),
        list(range(t0.n_verts - 1)) + [t0.n_verts],
        [1.0] * t0.n_verts,
        t0.n_verts,
        t0.n_verts,
    )
    oob_tf = TopoTransform().register(VERT, oob_wv).register(TRI, _make_identity_coo(t0.n_tris), t0.tris.clone())
    with pytest.raises(ValueError):
        topo.commit(_i32([0]), [oob_tf], validate=False)
    topo.commit(_i32([0]), [nonconvex_tf], validate=False)
    assert topo.is_mutated(0)
    scene.reset()
    ver_base = topo.version

    # F-2: mid-stage MemoryError in mutated_tris_schedule.stage leaves zero staged leases and env 0 clean
    split0 = _make_centroid_split_transform(topo.get_topology(cloth, 0), split_tri_idx=0)
    with monkeypatch.context() as mp:
        mp.setattr(cc.mutated_tris_schedule, "stage", lambda *_args, **_kwargs: (_ for _ in ()).throw(MemoryError()))
        with pytest.raises(MemoryError):
            topo.commit(_i32([0]), [split0])
    assert topo.version == ver_base
    assert not topo.is_mutated(0)
    assert cc.surface.pos._staging is None
    assert fem_cow._pos._staging is None
    assert not registry.is_batch_pending

    # Subsequent unrelated commit on env 1 must leave env 0 completely clean
    topo.commit(_i32([1]), [_make_identity_transform(topo.get_topology(cloth, 1))])
    assert not topo.is_mutated(0)
    assert topo.get_topology(cloth, 0).n_verts == 9
    assert len(cc.surface.pos.read_slice_torch(1, 0)) == 0
    assert topo.is_mutated(1)

    # F-3: MemoryError at broad_phase.bvh._make_pools rolls back atomically and allows retry
    ver_before_bvh = topo.version
    with monkeypatch.context() as mp:
        mp.setattr(
            cc.broad_phase.bvh,
            "_make_pools",
            lambda *_args, **_kwargs: (_ for _ in ()).throw(MemoryError()),
        )
        with pytest.raises(MemoryError):
            topo.commit(_i32([0]), [split0])
    assert topo.version == ver_before_bvh
    assert not topo.is_mutated(0)
    assert topo.is_mutated(1)
    assert not registry.is_batch_pending
    assert not fem_cow.is_staged
    assert cc._staged_meta is None

    topo.commit(_i32([0]), [split0])
    assert topo.is_mutated(0) and topo.get_topology(cloth, 0).n_verts == 10

    scene.reset()

    # F-5: caller buffer mutation & get_topology mutation do not alias committed rest geometry / tris
    t1_init = topo.get_topology(cloth, 1)
    orig_x0 = float(t1_init.rest_pos[0, 0].item())
    orig_tri00 = int(t1_init.tris[0, 0].item())
    id_tf_f5 = _make_identity_transform(t1_init)
    topo.commit(_i32([1]), [id_tf_f5])
    id_tf_f5.matrix(VERT).val[0] = 99.0
    id_tf_f5.connectivity(TRI)[0, 0] = 77
    t1_live = topo.get_topology(cloth, 1)
    assert float(t1_live.rest_pos[0, 0].item()) == orig_x0
    assert int(t1_live.tris[0, 0].item()) == orig_tri00
    t1_live.rest_pos[0, 0] = 88.0
    t1_live.tris[0, 0] = 66
    t1_check = topo.get_topology(cloth, 1)
    assert float(t1_check.rest_pos[0, 0].item()) == orig_x0
    assert int(t1_check.tris[0, 0].item()) == orig_tri00

    # F-9: 12 repeated constant-size commits accumulate 0 retired structs on FEM & contact CoW columns
    id_tf = _make_identity_transform(topo.get_topology(cloth, 1))
    fem_retired_before = len(fem_cow._pos._retired)
    cc_retired_before = len(cc.surface.pos._retired)
    for _ in range(12):
        topo.commit(_i32([1]), [id_tf])
    assert len(fem_cow._pos._retired) == fem_retired_before
    assert len(cc.surface.pos._retired) == cc_retired_before

    # F-7: runtime set_gravity applies identically to clean env 0 and mutated env 1
    scene.sim.set_gravity(torch.zeros((2, 3), dtype=gs.tc_float))
    scene.step()
    pos0 = topo.get_positions(cloth, 0)
    pos1 = topo.get_positions(cloth, 1)
    assert_allclose(pos0, pos1, atol=1e-12)
    assert_allclose(pos1[:, 2], torch.full_like(pos1[:, 2], 0.25), atol=1e-12)

    # F-4: pre-step external entity.set_verts_pos on a mutated env raises GenesisException on step()
    scene.reset()
    scene.sim.set_gravity(torch.tensor([[0.0, 0.0, -9.81], [0.0, 0.0, -9.81]], dtype=gs.tc_float))
    topo.commit(_i32([1]), [_make_identity_transform(topo.get_topology(cloth, 1))])
    raised_pos = cloth.get_verts_pos(envs_idx=[1]) + torch.tensor([0.0, 0.0, 1.0], dtype=gs.tc_float, device=gs.device)
    cloth.set_verts_pos(raised_pos, envs_idx=[1])
    with pytest.raises(gs.GenesisException, match="mutated topology"):
        scene.step()


def test_batched_retopo_precommit_geometry_and_zero_alloc_phase3(show_viewer, tmp_path, monkeypatch):
    """R2-1 & R2-2 regressions: pre-commit geometry edits succeed; Phase 3 never re-invokes _compute_root_pairs."""
    mesh_path = tmp_path / "cloth_3x3_r2_12.obj"
    _export_grid(mesh_path, nx=3, ny=3, span_x=0.20, span_y=0.20)

    scene = gs.Scene(
        sim_options=gs.options.SimOptions(dt=1e-2, gravity=(0.0, 0.0, -9.81)),
        coupler_options=IPCCouplerOptions(kappa=1e4),
        show_viewer=show_viewer,
    )
    scene.add_entity(morph=gs.morphs.Plane())
    cloth = scene.add_entity(
        morph=gs.morphs.Mesh(pos=(0.0, 0.0, 0.25), file=str(mesh_path)),
        material=IPCCloth(mutable_topology=True),
    )
    scene.build(n_envs=2)

    coupler = scene.sim.coupler
    topo = coupler.topo
    registry = coupler._region_registry
    fem_cow = coupler._fem_cow_state
    cc = coupler._cow_contact_system
    id_tf = _make_identity_transform(topo.get_topology(cloth, 0))

    # R2-1a: pre-commit set_verts_pos on unstarted env 1 (and env 0) -> commit env 1 -> step() succeeds
    pos0_up = cloth.get_verts_pos(envs_idx=[0]) + torch.tensor([0.0, 0.0, 0.20], dtype=gs.tc_float, device=gs.device)
    pos1_up = cloth.get_verts_pos(envs_idx=[1]) + torch.tensor([0.0, 0.0, 0.50], dtype=gs.tc_float, device=gs.device)
    cloth.set_verts_pos(pos0_up, envs_idx=[0])
    cloth.set_verts_pos(pos1_up, envs_idx=[1])
    topo.commit(_i32([1]), [id_tf])
    assert_allclose(topo.get_positions(cloth, 1)[:, 2], torch.full((9,), 0.75, dtype=gs.tc_float), atol=1e-12)
    assert bool(coupler._pending_geometry_mask[0].item()) and not bool(coupler._pending_geometry_mask[1].item())

    scene.step()
    assert float(topo.get_positions(cloth, 0)[:, 2].mean()) > 0.40
    assert float(topo.get_positions(cloth, 1)[:, 2].mean()) > 0.70

    # R2-1b: post-step (started env) set_verts_pos followed by commit still raises on step()
    cloth.set_verts_pos(pos0_up, envs_idx=[0])
    topo.commit(_i32([0]), [id_tf])
    with pytest.raises(gs.GenesisException, match="after stepping has started"):
        scene.step()

    # R2-1c: aborted commit preserves pending mask; post-commit setter on mutated env still raises on step()
    scene.reset()
    cloth.set_verts_pos(pos1_up, envs_idx=[1])
    t1 = topo.get_topology(cloth, 1)
    bad_wv = _make_coo(list(range(t1.n_verts)), list(range(t1.n_verts)), [0.5] * t1.n_verts, t1.n_verts, t1.n_verts)
    bad_tf = TopoTransform().register(VERT, bad_wv).register(TRI, _make_identity_coo(t1.n_tris), t1.tris.clone())
    with pytest.raises(ValueError):
        topo.commit(_i32([1]), [bad_tf])
    topo.commit(_i32([1]), [id_tf])
    cloth.set_verts_pos(pos1_up + torch.tensor([0.0, 0.0, 0.1], dtype=gs.tc_float, device=gs.device), envs_idx=[1])
    with pytest.raises(gs.GenesisException, match="mutated topology"):
        scene.step()

    # R2-2: _compute_root_pairs is called at most once (Phase 2 only) and never in Phase 3
    scene.reset()
    topo.commit(_i32([1]), [id_tf])
    split0 = _make_centroid_split_transform(topo.get_topology(cloth, 0), split_tri_idx=0)
    orig_compute_rp = cc.broad_phase._compute_root_pairs
    calls = 0

    def once_only_rp(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls >= 2:
            raise MemoryError("Phase 3 must not re-invoke _compute_root_pairs")
        return orig_compute_rp(*args, **kwargs)

    with monkeypatch.context() as mp:
        mp.setattr(cc.broad_phase, "_compute_root_pairs", once_only_rp)
        topo.commit(_i32([0]), [split0])
    assert calls == 1
    assert topo.is_mutated(0) and topo.get_topology(cloth, 0).n_verts == 10

    # R2-2b: Phase 2 failure in _compute_root_pairs rolls back cleanly with retry succeeding
    ver_before = topo.version
    split1 = _make_centroid_split_transform(topo.get_topology(cloth, 1), split_tri_idx=0)
    with monkeypatch.context() as mp:
        mp.setattr(
            cc.broad_phase,
            "_compute_root_pairs",
            lambda *_a, **_kw: (_ for _ in ()).throw(MemoryError("Phase 2 fault")),
        )
        with pytest.raises(MemoryError):
            topo.commit(_i32([1]), [split1])
    assert topo.version == ver_before
    assert not registry.is_batch_pending
    assert not fem_cow.is_staged
    assert cc._staged_meta is None
    assert topo.get_topology(cloth, 1).n_verts == 9

    topo.commit(_i32([1]), [split1])
    assert topo.get_topology(cloth, 1).n_verts == 10


def test_batched_retopo_identity_preserves_adaptive_kappa_gaps(show_viewer, tmp_path):
    """R2-3 regression: identity commit preserves kappa frame_min_gap and iter_min_gap across Clean->Mut and Mut->Mut."""
    mesh_path = tmp_path / "cloth_3x3_kappa.obj"
    _export_grid(mesh_path, nx=3, ny=3, span_x=0.20, span_y=0.20)

    scene = gs.Scene(
        sim_options=gs.options.SimOptions(dt=1e-2, gravity=(0.0, 0.0, -9.81)),
        coupler_options=IPCCouplerOptions(d_hat=5e-3, kappa=1e4),
        show_viewer=show_viewer,
    )
    scene.add_entity(morph=gs.morphs.Plane())
    cloth = scene.add_entity(
        morph=gs.morphs.Mesh(pos=(0.0, 0.0, 0.001005), file=str(mesh_path)),
        material=IPCCloth(thickness=1e-3, mutable_topology=True),
    )
    scene.build(n_envs=2)

    coupler = scene.sim.coupler
    topo = coupler.topo
    cs = coupler._contact_system
    cc = coupler._cow_contact_system

    scene.step()
    clean_frame_gap_0 = qd_to_torch(cs.contact_state.vertices_kappa.frame_min_gap, copy=False)[:9, 0].clone()
    clean_iter_gap_0 = qd_to_torch(cs.contact_state.vertices_kappa.iter_min_gap, copy=False)[:9, 0].clone()
    assert bool((clean_frame_gap_0 < 1e10).any().item())

    id_tf = _make_identity_transform(topo.get_topology(cloth, 1))
    topo.commit(_i32([1]), [id_tf])
    assert_allclose(cc.surface.kappa_frame_min_gap.read_slice_torch(1, 1), clean_frame_gap_0, atol=0.0)
    assert_allclose(cc.surface.kappa_iter_min_gap.read_slice_torch(1, 1), clean_iter_gap_0, atol=0.0)

    scene.step()
    assert_allclose(
        cc.surface.kappa_scale.read_slice_torch(1, 1),
        qd_to_torch(cs.contact_state.vertices_kappa.scale, copy=False)[:9, 0],
        atol=1e-10,
    )
    assert_allclose(
        cc.surface.kappa_calm.read_slice_torch(1, 1),
        qd_to_torch(cs.contact_state.vertices_kappa.calm, copy=False)[:9, 0],
        atol=0.0,
    )
    assert_allclose(topo.get_positions(cloth, 1), topo.get_positions(cloth, 0), atol=1e-10)

    mut_frame_gap_before = cc.surface.kappa_frame_min_gap.read_slice_torch(1, 1).clone()
    mut_iter_gap_before = cc.surface.kappa_iter_min_gap.read_slice_torch(1, 1).clone()
    topo.commit(_i32([1]), [id_tf])
    assert_allclose(cc.surface.kappa_frame_min_gap.read_slice_torch(1, 1), mut_frame_gap_before, atol=0.0)
    assert_allclose(cc.surface.kappa_iter_min_gap.read_slice_torch(1, 1), mut_iter_gap_before, atol=0.0)

    scene.step()
    assert_allclose(
        cc.surface.kappa_scale.read_slice_torch(1, 1),
        qd_to_torch(cs.contact_state.vertices_kappa.scale, copy=False)[:9, 0],
        atol=1e-10,
    )
    assert_allclose(topo.get_positions(cloth, 1), topo.get_positions(cloth, 0), atol=1e-10)


def test_batched_retopo_moving_rigid_reset_refreshes_proxy_pose(show_viewer, tmp_path):
    """R2-5 regression: _forward_vertices refreshes RigidSolver lazy FK on build, full reset, and partial reset."""
    mesh_path = tmp_path / "cloth_3x3_r2_5.obj"
    _export_grid(mesh_path, nx=3, ny=3, span_x=0.20, span_y=0.20)

    BOX_Z = 0.294
    scene = gs.Scene(
        sim_options=gs.options.SimOptions(dt=1e-2, gravity=(0.0, 0.0, -9.81)),
        coupler_options=IPCCouplerOptions(d_hat=5e-3, kappa=1e4, intersection_check=True),
        show_viewer=show_viewer,
    )
    scene.add_entity(morph=gs.morphs.Plane())
    cloth = scene.add_entity(
        morph=gs.morphs.Mesh(pos=(0.0, 0.0, 0.25), file=str(mesh_path)),
        material=IPCCloth(thickness=1e-3, mutable_topology=True),
    )
    box = scene.add_entity(
        morph=gs.morphs.Box(pos=(0.0, 0.0, BOX_Z), size=(0.06, 0.06, 0.06)),
        material=IPCRigid(rho=500.0),
    )
    scene.build(n_envs=2)

    coupler = scene.sim.coupler
    topo = coupler.topo
    cs = coupler._contact_system
    n_fem_verts = coupler._fem_solver.n_vertices

    def proxy_center_z(env: int) -> float:
        verts_pos = qd_to_torch(cs.contact_state.vertices.pos, copy=False)[n_fem_verts:, env]
        return float(verts_pos[:, 2].mean().item())

    corners = [0, 2, 6, 8]
    cloth.set_vertex_constraints(verts_idx_local=corners, target_poss=cloth.get_verts_pos()[:, corners, :].clone())

    box_pos_init = tensor_to_array(box.get_pos())
    assert abs(proxy_center_z(0) - float(box_pos_init[0, 2])) < 1e-12
    assert abs(proxy_center_z(1) - float(box_pos_init[1, 2])) < 1e-12
    assert abs(proxy_center_z(0) - BOX_Z) < 1e-12
    assert not coupler._pending_geometry_mask.any()

    for _ in range(4):
        scene.step()
    stepped_box_z = tensor_to_array(box.get_pos())[:, 2]
    assert stepped_box_z[0] < BOX_Z - 0.003
    assert stepped_box_z[1] < BOX_Z - 0.003

    scene.reset()
    assert not coupler._pending_geometry_mask.any()
    assert abs(proxy_center_z(0) - BOX_Z) < 1e-12
    assert abs(proxy_center_z(1) - BOX_Z) < 1e-12
    id0 = _make_identity_transform(topo.get_topology(cloth, 0))
    id1 = _make_identity_transform(topo.get_topology(cloth, 1))
    topo.commit(_i32([0, 1]), [id0, id1], check_intersections=True)

    for _ in range(4):
        scene.step()
    env1_z_before_partial = float(box.get_pos()[1, 2])
    assert env1_z_before_partial < BOX_Z - 0.003

    scene.reset(envs_idx=[0])
    assert not coupler._pending_geometry_mask.any()
    assert abs(proxy_center_z(0) - BOX_Z) < 1e-12
    assert abs(proxy_center_z(1) - env1_z_before_partial) < 1e-10


def test_batched_retopo_r3_persistent_bvh_oom_render_oom_and_external_et_check(show_viewer, tmp_path, monkeypatch):
    """R3-1, R3-2, R3-4 regressions: pure-staging BVH rollback under persistent OOM, render OOM, and external ET."""
    mesh_path = tmp_path / "cloth_3x3_r3.obj"
    _export_grid(mesh_path, nx=3, ny=3, span_x=0.20, span_y=0.20)

    scene = gs.Scene(
        sim_options=gs.options.SimOptions(dt=1e-2, gravity=(0.0, 0.0, -9.81)),
        coupler_options=IPCCouplerOptions(kappa=1e4),
        show_viewer=show_viewer,
    )
    scene.add_entity(morph=gs.morphs.Plane())
    cloth = scene.add_entity(
        morph=gs.morphs.Mesh(pos=(0.0, 0.0, 0.25), file=str(mesh_path)),
        material=IPCCloth(mutable_topology=True),
    )
    scene.build(n_envs=2)

    coupler = scene.sim.coupler
    topo = coupler.topo
    registry = coupler._region_registry
    cc = coupler._cow_contact_system
    rc = coupler._ipc_render_context()
    assert rc is not None

    # R3-1: env 1 mutated (live BVH leaves [0, 0, 0, 8], max_leaves == 8); persistent OOM during env 0 split growth
    id_tf = _make_identity_transform(topo.get_topology(cloth, 1))
    topo.commit(_i32([1]), [id_tf])
    bvh = cc.broad_phase.bvh
    cap_before = bvh.max_leaves
    leaves_before = qd_to_torch(bvh.spans.leaf_count, copy=False)[:4].tolist()
    assert leaves_before == [0, 0, 0, 8]

    split0 = _make_centroid_split_transform(topo.get_topology(cloth, 0), split_tri_idx=0)
    orig_full = torch.full

    def failing_full(size, fill_value, *args, **kwargs):
        if isinstance(size, tuple) and len(size) == 1 and size[0] > cap_before and fill_value == -1:
            raise MemoryError("persistent torch.full OOM")
        return orig_full(size, fill_value, *args, **kwargs)

    # Persistent OOM on torch.full inside prepare_tree_spans after new BVH pools are allocated
    with monkeypatch.context() as mp:
        mp.setattr(torch, "full", failing_full)
        with pytest.raises(MemoryError, match="persistent torch.full OOM"):
            topo.commit(_i32([0]), [split0])

    assert bvh.max_leaves == cap_before
    assert qd_to_torch(bvh.spans.leaf_count, copy=False)[:4].tolist() == [0, 0, 0, 8]
    assert not registry.is_batch_pending
    assert registry.env_is_mutated.tolist() == [False, True]

    # Persistent OOM on _prepare_tree_spans_validated directly also leaves live BVH intact
    with monkeypatch.context() as mp:
        mp.setattr(
            bvh,
            "_prepare_tree_spans_validated",
            lambda *_a, **_kw: (_ for _ in ()).throw(MemoryError("persistent prepare_tree_spans OOM")),
        )
        with pytest.raises(MemoryError, match="persistent prepare_tree_spans OOM"):
            topo.commit(_i32([0]), [split0])

    assert bvh.max_leaves == cap_before
    assert qd_to_torch(bvh.spans.leaf_count, copy=False)[:4].tolist() == [0, 0, 0, 8]
    assert not registry.is_batch_pending
    assert registry.env_is_mutated.tolist() == [False, True]

    topo.commit(_i32([0]), [split0])
    assert topo.is_mutated(0) and topo.get_topology(cloth, 0).n_verts == 10

    # R3-2: OOM during render mesh staging rolls back physics, version, skip mask, visibility, and dynamic meshes
    scene.reset()
    topo.commit(_i32([1]), [id_tf])
    ver_r2 = topo.version
    assert len(rc._meshes) == 1 and (cloth, 1) in rc._meshes
    fem_rc = coupler._fem_solver.render_context

    for target_obj, attr_name in ((rc, "_build_dynamic_mesh"), (topo, "get_topology")):
        with monkeypatch.context() as mp:
            mp.setattr(
                target_obj,
                attr_name,
                lambda *_a, **_kw: (_ for _ in ()).throw(MemoryError(f"render OOM in {attr_name}")),
            )
            with pytest.raises(MemoryError, match=f"render OOM in {attr_name}"):
                topo.commit(_i32([0]), [split0])
        assert topo.version == ver_r2
        assert registry.env_is_mutated.tolist() == [False, True]
        assert not registry.is_batch_pending
        assert qd_to_numpy(coupler._fem_solver.fem_state.envs_skip_post_coupling).tolist() == [False, True]
        assert len(rc._meshes) == 1 and (cloth, 1) in rc._meshes
        if fem_rc is not None:
            assert fem_rc._entities_is_active[cloth].tolist() == [True, False]

    topo.commit(_i32([0]), [split0])
    assert topo.version == ver_r2 + 1
    assert len(rc._meshes) == 2 and (cloth, 0) in rc._meshes and (cloth, 1) in rc._meshes

    # R3-4: pre-step external edit is always intersection-checked even when options.intersection_check=False
    scene2 = gs.Scene(
        sim_options=gs.options.SimOptions(dt=1e-2, gravity=(0.0, 0.0, -9.81)),
        coupler_options=IPCCouplerOptions(intersection_check=False, kappa=1e4),
        show_viewer=show_viewer,
    )
    scene2.add_entity(morph=gs.morphs.Plane())
    cloth2 = scene2.add_entity(
        morph=gs.morphs.Mesh(pos=(0.0, 0.0, 0.25), file=str(mesh_path)),
        material=IPCCloth(mutable_topology=True),
    )
    box2 = scene2.add_entity(
        morph=gs.morphs.Box(pos=(0.0, 0.0, 0.35), size=(0.08, 0.08, 0.08), fixed=True),
    )
    scene2.build(n_envs=2)
    coupler2 = scene2.sim.coupler
    topo2 = coupler2.topo
    id_tf2 = _make_identity_transform(topo2.get_topology(cloth2, 0))

    box2.set_pos(torch.tensor([[0.0, 0.0, 0.25]], dtype=gs.tc_float, device=gs.device), envs_idx=[0])
    with pytest.raises(gs.GenesisException, match="intersection"):
        topo2.commit(_i32([0]), [id_tf2])
    assert not topo2.is_mutated(0)
    assert bool(coupler2._pending_geometry_mask[0].item())

    box2.set_pos(torch.tensor([[0.0, 0.0, 0.35]], dtype=gs.tc_float, device=gs.device), envs_idx=[0])
    topo2.commit(_i32([0]), [id_tf2])
    assert topo2.is_mutated(0)
    assert not bool(coupler2._pending_geometry_mask[0].item())
    scene2.step()


def test_batched_retopo_r4_visibility_oom_rollback_and_bounded_bvh_retires(show_viewer, tmp_path, monkeypatch):
    """R4-1 & R4-2 regressions: visibility clone OOM rolls back in Phase 2; Phase 3 has 0 clones; 12 ET rejects 0 retires."""

    def _in_call_stack(func_name: str) -> bool:
        frame = sys._getframe(1)
        while frame is not None:
            if frame.f_code.co_name == func_name:
                return True
            frame = frame.f_back
        return False

    mesh_path = tmp_path / "cloth_3x3_r4.obj"
    _export_grid(mesh_path, nx=3, ny=3, span_x=0.20, span_y=0.20)

    scene = gs.Scene(
        sim_options=gs.options.SimOptions(dt=1e-2, gravity=(0.0, 0.0, -9.81)),
        coupler_options=IPCCouplerOptions(kappa=1e4),
        show_viewer=show_viewer,
    )
    scene.add_entity(morph=gs.morphs.Plane())
    cloth = scene.add_entity(
        morph=gs.morphs.Mesh(pos=(0.0, 0.0, 0.25), file=str(mesh_path)),
        material=IPCCloth(mutable_topology=True),
    )
    scene.build(n_envs=2)
    scene.reset()

    coupler = scene.sim.coupler
    topo = coupler.topo
    registry = coupler._region_registry
    rc = coupler._ipc_render_context()
    fem_rc = coupler._fem_solver.render_context
    assert rc is not None and fem_rc is not None

    split1 = _make_centroid_split_transform(topo.get_topology(cloth, 1), split_tri_idx=0)
    ver_before = topo.version

    class _FailVisibilityCloneMode(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            if func is torch.ops.aten.clone.default and _in_call_stack("set_entity_envs_active"):
                raise torch.OutOfMemoryError("injected visibility clone OOM")
            return func(*args, **(kwargs or {}))

    # R4-1a: aten.clone OOM inside set_entity_envs_active occurs in Phase 2 and rolls back atomically
    with _FailVisibilityCloneMode():
        with pytest.raises(torch.OutOfMemoryError, match="injected visibility clone OOM"):
            topo.commit(_i32([1]), [split1])

    assert topo.version == ver_before
    assert not topo.is_mutated(1)
    assert topo.get_topology(cloth, 1).n_verts == 9
    assert not registry.is_batch_pending
    assert qd_to_numpy(coupler._fem_solver.fem_state.envs_skip_post_coupling).tolist() == [False, False]
    assert len(rc._meshes) == 0 and rc._staged_meshes is None
    if cloth in fem_rc._entities_is_active:
        assert bool(fem_rc._entities_is_active[cloth].all().item())

    # R4-1b: Phase 3 (_publish_topology_state) performs zero aten.clone calls inside set_entity_envs_active
    phase3_clones = [0]
    in_phase3 = [False]
    orig_publish = coupler._publish_topology_state

    def tracked_publish(*args, **kwargs):
        in_phase3[0] = True
        try:
            return orig_publish(*args, **kwargs)
        finally:
            in_phase3[0] = False

    class _AssertNoPhase3CloneMode(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            if in_phase3[0] and func is torch.ops.aten.clone.default and _in_call_stack("set_entity_envs_active"):
                phase3_clones[0] += 1
            return func(*args, **(kwargs or {}))

    with monkeypatch.context() as mp:
        mp.setattr(coupler, "_publish_topology_state", tracked_publish)
        with _AssertNoPhase3CloneMode():
            topo.commit(_i32([1]), [split1])

    assert phase3_clones[0] == 0
    assert topo.version == ver_before + 1
    assert topo.is_mutated(1) and topo.get_topology(cloth, 1).n_verts == 10
    assert len(rc._meshes) == 1 and (cloth, 1) in rc._meshes

    # R4-2: 12 repeated ET-rejected identity commits retain 0 retired BVH structs on CowContactSystem
    scene2 = gs.Scene(
        sim_options=gs.options.SimOptions(dt=1e-2, gravity=(0.0, 0.0, -9.81)),
        coupler_options=IPCCouplerOptions(intersection_check=False, kappa=1e4),
        show_viewer=show_viewer,
    )
    scene2.add_entity(morph=gs.morphs.Plane())
    cloth2 = scene2.add_entity(
        morph=gs.morphs.Mesh(pos=(0.0, 0.0, 0.25), file=str(mesh_path)),
        material=IPCCloth(mutable_topology=True),
    )
    box2 = scene2.add_entity(
        morph=gs.morphs.Box(pos=(0.0, 0.0, 0.35), size=(0.08, 0.08, 0.08), fixed=True),
    )
    scene2.build(n_envs=2)
    coupler2 = scene2.sim.coupler
    topo2 = coupler2.topo
    cc2 = coupler2._cow_contact_system
    id0 = _make_identity_transform(topo2.get_topology(cloth2, 0))
    id1 = _make_identity_transform(topo2.get_topology(cloth2, 1))

    cap_before = cc2.broad_phase.bvh.max_leaves
    box2.set_pos(torch.tensor([[0.0, 0.0, 0.25]], dtype=gs.tc_float, device=gs.device), envs_idx=[0])
    for _ in range(12):
        with pytest.raises(gs.GenesisException, match="intersection"):
            topo2.commit(_i32([0, 1]), [id0, id1], check_intersections=False)
        assert cc2.broad_phase.bvh.max_leaves == cap_before
        assert len(cc2._retired) == 0

    box2.set_pos(torch.tensor([[0.0, 0.0, 0.33]], dtype=gs.tc_float, device=gs.device), envs_idx=[0])
    topo2.commit(_i32([0, 1]), [id0, id1], check_intersections=False)
    assert topo2.is_mutated(0) and topo2.is_mutated(1)
    scene2.step()


def test_batched_retopo_r5_inference_mode_commit_and_normal_step(show_viewer, tmp_path):
    """R5-4 regression: first commit inside torch.inference_mode() leaves normal-mode commit, step, and reset clean."""
    mesh_path = tmp_path / "cloth_3x3_r5.obj"
    _export_grid(mesh_path, nx=3, ny=3, span_x=0.20, span_y=0.20)

    scene = gs.Scene(
        sim_options=gs.options.SimOptions(dt=1e-2, gravity=(0.0, 0.0, -9.81)),
        coupler_options=IPCCouplerOptions(kappa=1e4),
        show_viewer=show_viewer,
    )
    scene.add_entity(morph=gs.morphs.Plane())
    cloth = scene.add_entity(
        morph=gs.morphs.Mesh(pos=(0.0, 0.0, 0.25), file=str(mesh_path)),
        material=IPCCloth(mutable_topology=True),
    )
    scene.build(n_envs=2)
    coupler = scene.sim.coupler
    topo = coupler.topo
    rc = coupler._ipc_render_context()
    assert rc is not None

    with torch.inference_mode():
        split1 = _make_centroid_split_transform(topo.get_topology(cloth, 1), split_tri_idx=0)
        topo.commit(_i32([1]), [split1])

    cached1 = rc._meshes[(cloth, 1)]
    assert not cached1.mesh.verts.is_inference()
    assert not cached1.mesh.faces.is_inference()
    assert not cached1.mesh.envs_idx.is_inference()
    snap1 = topo.get_topology(cloth, 1)
    assert not snap1.tris.is_inference() and not snap1.rest_pos.is_inference()

    id0 = _make_identity_transform(topo.get_topology(cloth, 0))
    topo.commit(_i32([0]), [id0])
    assert topo.is_mutated(0) and topo.is_mutated(1)
    scene.step()
    scene.reset(envs_idx=[0])
    assert not topo.is_mutated(0) and topo.is_mutated(1)
    scene.step()


def test_rev10_challenger_r1_f1_to_f6_regressions(show_viewer, tmp_path, monkeypatch):
    """Rev 10 Challenger Round 1 regressions (F1-F6): zero-alloc pending mask absorb & full Phase 3 zero-alloc,
    unconditional link_idx bounds, complex/int64 wraparound rejection, cached immutable topology, and zero-NumPy
    find_intersections."""
    mesh_path = tmp_path / "cloth_3x3_rev10_r1.obj"
    _export_grid(mesh_path, nx=3, ny=3, span_x=0.20, span_y=0.20)

    alloc_ops = frozenset(
        {
            torch.ops.aten.empty.memory_format,
            torch.ops.aten.empty_strided.default,
            torch.ops.aten.zeros.default,
            torch.ops.aten.ones.default,
            torch.ops.aten.full.default,
            torch.ops.aten.clone.default,
            torch.ops.aten.lift_fresh.default,
            torch.ops.aten._to_copy.default,
        }
    )

    # Scene with 1 immutable cloth + 1 mutable cloth + fixed box (for F1, F2, F3, F4, F5, F6)
    scene = gs.Scene(
        sim_options=gs.options.SimOptions(dt=1e-2, gravity=(0.0, 0.0, -9.81)),
        coupler_options=IPCCouplerOptions(intersection_check=False, kappa=1e4),
        show_viewer=show_viewer,
    )
    scene.add_entity(morph=gs.morphs.Plane())
    cloth_imm = scene.add_entity(
        morph=gs.morphs.Mesh(pos=(0.5, 0.0, 0.25), file=str(mesh_path)),
        material=IPCCloth(mutable_topology=False),
    )
    cloth_mut = scene.add_entity(
        morph=gs.morphs.Mesh(pos=(0.0, 0.0, 0.25), file=str(mesh_path)),
        material=IPCCloth(mutable_topology=True),
    )
    box = scene.add_entity(
        morph=gs.morphs.Box(pos=(0.0, 0.0, 0.35), size=(0.08, 0.08, 0.08), fixed=True),
    )
    scene.build(n_envs=2)

    coupler = scene.sim.coupler
    topo = coupler.topo
    fem_cow = coupler._fem_cow_state
    assert fem_cow is not None

    # F5: immutable cloth topology is pre-cached once on gs.device; global commit & render never re-read entity.elems
    cached_imm = topo._get_topology_internal(cloth_imm, 0)
    assert cached_imm is topo._immutable_topologies[cloth_imm]
    assert cached_imm.tris is topo._get_topology_internal(cloth_imm, 1).tris

    id_imm = _make_identity_transform(topo.get_topology(cloth_imm, 0))
    split_mut = _make_centroid_split_transform(topo.get_topology(cloth_mut, 0), split_tri_idx=0)
    global_split_0 = _concat_global_transform([id_imm, split_mut])

    orig_as_tensor = torch.as_tensor
    elems_reads = [0]

    def guarded_as_tensor(data, *args, **kwargs):
        if data is cloth_imm.elems:
            elems_reads[0] += 1
        return orig_as_tensor(data, *args, **kwargs)

    # F2: verify entire Phase 3 (from fem_cow.commit_staged through _publish_topology_state) performs ZERO allocating ops
    # Include a pre-step edit on env 0 so _clear_consumed_precommit_geometry actually executes in Phase 3!
    box.set_pos(torch.tensor([[0.0, 0.0, 0.36]], dtype=gs.tc_float, device=gs.device), envs_idx=[0])
    phase3_allocs: list[str] = []
    in_phase3 = [False]
    orig_fem_commit = fem_cow.commit_staged
    orig_publish = coupler._publish_topology_state

    def enter_phase3(*args, **kwargs):
        in_phase3[0] = True
        return orig_fem_commit(*args, **kwargs)

    def exit_phase3(*args, **kwargs):
        try:
            return orig_publish(*args, **kwargs)
        finally:
            in_phase3[0] = False

    class _ZeroAllocPhase3Mode(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            if in_phase3[0] and func in alloc_ops:
                phase3_allocs.append(str(func))
            return func(*args, **(kwargs or {}))

    with monkeypatch.context() as mp:
        mp.setattr(torch, "as_tensor", guarded_as_tensor)
        mp.setattr(fem_cow, "commit_staged", enter_phase3)
        mp.setattr(coupler, "_publish_topology_state", exit_phase3)
        with _ZeroAllocPhase3Mode():
            topo.commit(_i32([0]), [global_split_0])

    assert elems_reads[0] == 0, (
        f"Immutable cloth.elems was re-read {elems_reads[0]} time(s) during global commit/render"
    )
    assert phase3_allocs == [], f"Unexpected allocating aten ops in Phase 3: {phase3_allocs}"
    assert topo.is_mutated(0) and not bool(coupler._pending_geometry_mask[0].item())

    # F1: _absorb_external_geometry_mask dispatches 0 aten.clone / aten.ones ops and preserves pending edit across
    # both mid-absorb OOM (inside ChangeRecord.envs) and post-absorb OOM
    box.set_pos(torch.tensor([[0.0, 0.0, 0.25]], dtype=gs.tc_float, device=gs.device), envs_idx=[1])
    absorb_clone_or_ones: list[str] = []
    in_absorb = [False]
    fail_zeros_once = [True]
    orig_absorb = coupler._absorb_external_geometry_mask

    def tracked_absorb():
        in_absorb[0] = True
        try:
            return orig_absorb()
        finally:
            in_absorb[0] = False

    class _CheckAbsorbMode(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            if in_absorb[0]:
                if func in (torch.ops.aten.clone.default, torch.ops.aten.ones.default):
                    absorb_clone_or_ones.append(str(func))
                if fail_zeros_once[0] and func is torch.ops.aten.zeros.default:
                    fail_zeros_once[0] = False
                    raise torch.OutOfMemoryError("mid-absorb ChangeRecord.envs OOM")
            return func(*args, **(kwargs or {}))

    id_mut_1 = _make_identity_transform(topo.get_topology(cloth_mut, 1))
    with monkeypatch.context() as mp:
        mp.setattr(coupler, "_absorb_external_geometry_mask", tracked_absorb)
        with _CheckAbsorbMode():
            with pytest.raises(torch.OutOfMemoryError, match="mid-absorb ChangeRecord.envs OOM"):
                topo.commit_regions(_i32([1]), [[id_mut_1]])
        assert len(coupler._unabsorbed_geom_records) == 1
        mp.setattr(
            coupler,
            "_forward_vertices",
            lambda *_a, **_kw: (_ for _ in ()).throw(MemoryError("post-absorb OOM")),
        )
        with _CheckAbsorbMode():
            with pytest.raises(MemoryError, match="post-absorb OOM"):
                topo.commit_regions(_i32([1]), [[id_mut_1]])

    assert absorb_clone_or_ones == [], (
        f"Unexpected clone/ones ops in _absorb_external_geometry_mask: {absorb_clone_or_ones}"
    )
    assert len(coupler._unabsorbed_geom_records) == 0
    assert coupler._pending_geometry_mask.tolist() == [False, True]
    # Retry MUST still detect the intersecting box in env 1 and reject atomically!
    with pytest.raises(gs.GenesisException, match="intersection"):
        topo.commit_regions(_i32([1]), [[id_mut_1]])
    assert not topo.is_mutated(1) and coupler._pending_geometry_mask.tolist() == [False, True]

    # Move box back to safe z = 0.36 so env 1 stays valid
    box.set_pos(torch.tensor([[0.0, 0.0, 0.36]], dtype=gs.tc_float, device=gs.device), envs_idx=[1])

    # F3: link_idx out-of-range rejected unconditionally even with explicit link_local_pos (clean env 1 & mutated env 0)
    pos_m0 = topo.get_positions(cloth_mut, 0)
    pos_m1 = topo.get_positions(cloth_mut, 1)
    zeros_local = torch.zeros((1, 3), dtype=gs.tc_float, device=gs.device)
    with pytest.raises(ValueError, match="out of range"):
        topo.set_vertex_constraints(cloth_mut, 1, _i32([0]), pos_m1[:1], link_idx=999, link_local_pos=zeros_local)
    with pytest.raises(ValueError, match="out of range"):
        topo.set_vertex_constraints(cloth_mut, 0, _i32([0]), pos_m0[:1], link_idx=999, link_local_pos=zeros_local)
    with pytest.raises(ValueError, match="out of range"):
        topo.set_vertex_constraints(
            cloth_mut, 0, _i32([]), torch.empty((0, 3), dtype=gs.tc_float, device=gs.device), link_idx=999
        )

    # F4: complex dtype rejected with TypeError and int64 2**32 rejected with ValueError (never wrapping to vertex 0)
    wrap_idx = torch.tensor([1 << 32], dtype=torch.int64, device=gs.device)
    complex_idx = torch.tensor([1 + 2j], dtype=torch.complex64, device=gs.device)
    complex_pos = torch.zeros((1, 3), dtype=torch.complex64, device=gs.device)

    for env in (0, 1):
        p = pos_m0[:1] if env == 0 else pos_m1[:1]
        with pytest.raises(ValueError):
            topo.set_vertex_constraints(cloth_mut, env, wrap_idx, p)
        with pytest.raises(ValueError):
            topo.remove_vertex_constraints(cloth_mut, env, wrap_idx)
        with pytest.raises(TypeError):
            topo.set_vertex_constraints(cloth_mut, env, complex_idx, p)
        with pytest.raises(TypeError):
            topo.remove_vertex_constraints(cloth_mut, env, complex_idx)
        with pytest.raises(TypeError):
            topo.set_vertex_constraints(cloth_mut, env, _i32([0]), complex_pos)
    # Vertex 0 in mutated env 0 must NOT have been constrained by the rejected wraparound call
    assert not bool(fem_cow._has_constraint.read_slice_torch(1, 0)[0].item())

    # F6: find_intersections returns gs.device tensor and mixed clean/mutated pre-step + step triggers 0 qd_to_numpy calls
    qd_to_numpy_calls: list[str] = []

    def _profile_qd_to_numpy(frame, event, arg):
        if event == "call" and frame.f_code.co_name == "qd_to_numpy":
            caller = frame.f_back.f_code.co_name if frame.f_back is not None else "<root>"
            qd_to_numpy_calls.append(caller)

    prev_profile = sys.getprofile()
    sys.setprofile(_profile_qd_to_numpy)
    try:
        scene.step()
        hits = coupler.find_intersections()
        assert isinstance(hits, torch.Tensor) and hits.device == gs.device and len(hits) == 0
    finally:
        sys.setprofile(prev_profile)

    assert qd_to_numpy_calls == [], (
        f"Unexpected qd_to_numpy calls on runtime mixed clean/mutated path: {qd_to_numpy_calls}"
    )


def test_rev10_challenger_r2_narrow_integer_indices(show_viewer, tmp_path):
    """R2-1 regression: valid uint8/int8/int16/int32/int64 vertex and link indices succeed on 16x16 (256-vert) cloth."""
    mesh_path = tmp_path / "cloth_16x16_r2_narrow.obj"
    _export_grid(mesh_path, nx=16, ny=16, span_x=0.40, span_y=0.40)

    scene = gs.Scene(
        sim_options=gs.options.SimOptions(dt=1e-2, gravity=(0.0, 0.0, -9.81)),
        coupler_options=IPCCouplerOptions(kappa=1e4),
        show_viewer=show_viewer,
    )
    scene.add_entity(morph=gs.morphs.Plane())
    scene.add_entity(morph=gs.morphs.Box(pos=(0.0, 0.0, 0.45), size=(0.05, 0.05, 0.05), fixed=True))
    cloth = scene.add_entity(
        morph=gs.morphs.Mesh(pos=(0.0, 0.0, 0.25), file=str(mesh_path)),
        material=IPCCloth(mutable_topology=True),
    )
    scene.build(n_envs=2)
    assert cloth.n_vertices == 256
    assert scene.sim.rigid_solver.n_links == 2

    coupler = scene.sim.coupler
    topo = coupler.topo
    fem_cow = coupler._fem_cow_state
    assert fem_cow is not None

    # Identity-mutate env 1; keep env 0 clean
    topo.commit(_i32([1]), [_make_identity_transform(topo.get_topology(cloth, 1))])
    assert not topo.is_mutated(0) and topo.is_mutated(1)

    int_dtypes = (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64)
    pos0 = topo.get_positions(cloth, 0)[:1]
    pos1 = topo.get_positions(cloth, 1)[:1]
    zeros_local = torch.zeros((1, 3), dtype=gs.tc_float, device=gs.device)

    for dt in int_dtypes:
        idx0 = torch.tensor([0], dtype=dt, device=gs.device)
        for env, pos in ((0, pos0), (1, pos1)):
            topo.set_vertex_constraints(cloth, env, idx0, pos)
            topo.remove_vertex_constraints(cloth, env, idx0)

        # Direct FEMCowState vertex + link index checks on valid links 0 and 1
        for valid_link in (0, 1):
            link_t = torch.tensor([valid_link], dtype=dt, device=gs.device)
            fem_cow.set_vertex_constraints(1, 1, idx0, pos1, link_idx=link_t, link_local_pos=zeros_local)
            assert int(fem_cow._link_idx.read_slice_torch(1, 1)[0].item()) == valid_link
            fem_cow.remove_vertex_constraints(1, 1, idx0)

        # Out-of-range link_idx=2 must fail for every integer dtype
        bad_link_2 = torch.tensor([2], dtype=dt, device=gs.device)
        with pytest.raises(ValueError):
            fem_cow.set_vertex_constraints(1, 1, idx0, pos1, link_idx=bad_link_2, link_local_pos=zeros_local)

    # Signed narrow dtypes reject -2 for link_idx and -1 for verts_idx
    for dt in (torch.int8, torch.int16, torch.int32, torch.int64):
        idx0 = torch.tensor([0], dtype=dt, device=gs.device)
        with pytest.raises(ValueError):
            fem_cow.set_vertex_constraints(
                1, 1, idx0, pos1, link_idx=torch.tensor([-2], dtype=dt, device=gs.device), link_local_pos=zeros_local
            )
        with pytest.raises(ValueError):
            topo.set_vertex_constraints(cloth, 1, torch.tensor([-1], dtype=dt, device=gs.device), pos1)

    # int64 wraparound (2**32) and complex64 still rejected
    wrap_i64 = torch.tensor([1 << 32], dtype=torch.int64, device=gs.device)
    complex_t = torch.tensor([1 + 2j], dtype=torch.complex64, device=gs.device)
    for env, pos in ((0, pos0), (1, pos1)):
        with pytest.raises(ValueError):
            topo.set_vertex_constraints(cloth, env, wrap_i64, pos)
        with pytest.raises(ValueError):
            topo.remove_vertex_constraints(cloth, env, wrap_i64)
        with pytest.raises(TypeError):
            topo.set_vertex_constraints(cloth, env, complex_t, pos)
        with pytest.raises(TypeError):
            topo.remove_vertex_constraints(cloth, env, complex_t)
    with pytest.raises(ValueError):
        fem_cow.set_vertex_constraints(1, 1, _i32([0]), pos1, link_idx=wrap_i64, link_local_pos=zeros_local)


def test_mutable_cloth_rejects_volumetric_elastic_and_immutable_coexists(tmp_path):
    """Mutable cloth + volumetric FEM.Elastic fails fast; immutable cloth + IPCElastic works unchanged."""
    from gs_ipc import IPCElastic

    mesh_path = tmp_path / "retopo_vs_elastic.obj"
    _export_grid(mesh_path, nx=3, ny=3, span_x=0.3, span_y=0.3)

    # 1. Mixing mutable_topology=True cloth with volumetric IPCElastic fails fast at build()
    bad_scene = gs.Scene(coupler_options=IPCCouplerOptions(), show_viewer=False)
    bad_scene.add_entity(
        morph=gs.morphs.Mesh(pos=(0.0, 0.0, 0.25), file=str(mesh_path)),
        material=IPCCloth(E=1e4, rho=200.0, thickness=0.002, mutable_topology=True),
    )
    bad_scene.add_entity(
        morph=gs.morphs.Box(pos=(0.4, 0.0, 0.15), size=(0.08, 0.08, 0.08)),
        material=IPCElastic(E=5e4, nu=0.35, rho=1000.0),
    )
    with pytest.raises(gs.GenesisException, match=r"mutable_topology.*FEM\.Elastic"):
        bad_scene.build()

    # 2. Pure immutable IPCCloth + IPCElastic builds, exposes Region 0 surface topology, and steps cleanly
    ok_scene = gs.Scene(
        sim_options=gs.options.SimOptions(dt=1e-2, substeps=2),
        coupler_options=IPCCouplerOptions(),
        show_viewer=False,
    )
    ok_scene.add_entity(gs.morphs.Plane())
    cloth = ok_scene.add_entity(
        morph=gs.morphs.Mesh(pos=(0.0, 0.0, 0.25), file=str(mesh_path)),
        material=IPCCloth(E=1e4, rho=200.0, thickness=0.002, mutable_topology=False),
    )
    elastic = ok_scene.add_entity(
        morph=gs.morphs.Box(pos=(0.4, 0.0, 0.15), size=(0.08, 0.08, 0.08)),
        material=IPCElastic(E=5e4, nu=0.35, rho=1000.0),
    )
    ok_scene.build(n_envs=0)

    topo = ok_scene.sim.coupler.topo
    assert isinstance(topo, TopoManager)
    assert topo.region_of(cloth) == 0
    assert topo.region_of(elastic) == 0
    with pytest.raises(ValueError, match="Geometry is immutable"):
        topo.mutable_index(elastic)
    elastic_topo = topo.get_topology(elastic)
    assert elastic_topo.n_verts == elastic.n_vertices
    assert elastic_topo.n_tris == len(elastic.surface_triangles)
    assert elastic_topo.tris.shape == (len(elastic.surface_triangles), 3)

    for _ in range(2):
        ok_scene.step()
    assert torch.isfinite(cloth.get_verts_pos()).all()
    assert torch.isfinite(elastic.get_verts_pos()).all()
