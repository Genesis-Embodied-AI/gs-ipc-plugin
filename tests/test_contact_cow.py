"""Unit and parity tests for zero-NumPy Rev 10 CoW ContactSystem, GPU staged ET check, and GPU RCC Adhesion."""

import ast
import inspect
import re
from collections import Counter

import numpy as np
import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

import quadrants as qd

import genesis as gs
from genesis.utils.data import ENVS
from genesis.utils.misc import qd_from_torch, qd_to_numpy, qd_to_torch
from gs_ipc.contact import Adhesion, ContactTabular
from gs_ipc.coupler import adhesion_cow as adhesion_cow_mod
from gs_ipc.coupler import contact_cow as contact_cow_mod
from gs_ipc.coupler.adhesion_cow import (
    MAX_ADHESION_ENVS,
    MAX_ADHESION_LOCAL_TRIS,
    MAX_ADHESION_LOCAL_VERTS,
    MAX_ADHESION_REGIONS,
    MAX_ADHESION_TRI_REGIONS,
    CowAdhesionModel,
    kernel_rehash_cow_adhesion_slots,
    pack_cow_adhesion_key_a,
    pack_cow_adhesion_key_b,
    unpack_cow_adhesion_keys,
)
from gs_ipc.coupler.contact_cow import (
    FEM_PARTITION_IDX,
    PROXY_PARTITION_IDX,
    CowContactSystem,
    RegionSurfaceTemplate,
    compute_ef_ownership,
    kernel_cow_adapt_parameters,
    kernel_cow_assemble_to_rows,
    kernel_cow_contact_search,
    kernel_cow_eval_energy,
    kernel_cow_evolve,
    kernel_cow_filter_step,
    kernel_cow_init_solve,
)
from gs_ipc.coupler.contact_model import IPCContactModel, RCCAdhesiveContactModel
from gs_ipc.coupler.contact_system import (
    ContactSystem,
    SurfacePrimitives,
    _func_freeze_lagged_pairs,
    func_read_block,
    surface_area_weights,
)
from gs_ipc.ipc.barrier import func_barrier_normal_force
from gs_ipc.ipc.ccd import func_candidate_reach
from gs_ipc.numerics.bcoo import func_read_entry, func_reduce_triplets, func_set_n_triplets, func_sort_triplets
from gs_ipc.numerics.newton import NEWTON_ERROR_CODE, NEWTON_STATUS, NewtonEnvsState, NewtonStages
from gs_ipc.numerics.newton_rows import destroy_newton_rows, grow_newton_rows
from gs_ipc.options import IPCCouplerOptions
from gs_ipc.topo import TRI, VERT, CooMatrix, TopoTransform, ValidatedTransform, validate_entity_transform
from genesis.utils.mesh import create_grid

from .utils.assertions import assert_allclose, assert_equal


# ------------------------------------------------------------------------------------
# ------------------------------ geometry & mesh helpers -----------------------------
# ------------------------------------------------------------------------------------


def _dev_int(data) -> torch.Tensor:
    return torch.as_tensor(data, dtype=gs.tc_int, device=gs.device).contiguous()


def _dev_float(data) -> torch.Tensor:
    return torch.as_tensor(data, dtype=gs.tc_float, device=gs.device).contiguous()


def _make_coo(row, col, val, n_rows: int, n_cols: int) -> CooMatrix:
    row_t = _dev_int(row)
    col_t = _dev_int(col)
    val_t = _dev_float(val)
    return CooMatrix(
        row=row_t,
        col=col_t,
        val=val_t,
        nnz=torch.tensor(int(row_t.shape[0]), dtype=gs.tc_int, device=gs.device),
        n_rows=torch.tensor(int(n_rows), dtype=gs.tc_int, device=gs.device),
        n_cols=torch.tensor(int(n_cols), dtype=gs.tc_int, device=gs.device),
    )


def _make_shell_transform(wv: CooMatrix, wt: CooMatrix, new_tris) -> TopoTransform:
    return TopoTransform().register(VERT, wv).register(TRI, wt, _dev_int(new_tris))


def make_box_mesh(center=(0.0, 0.0, 0.0), half_extents=(0.15, 0.15, 0.05)):
    """Return `(verts, tris)` for a closed triangulated box (8 vertices, 12 outward triangles)."""
    cx, cy, cz = center
    hx, hy, hz = half_extents
    verts = np.array(
        [
            [cx - hx, cy - hy, cz - hz],
            [cx + hx, cy - hy, cz - hz],
            [cx + hx, cy + hy, cz - hz],
            [cx - hx, cy + hy, cz - hz],
            [cx - hx, cy - hy, cz + hz],
            [cx + hx, cy - hy, cz + hz],
            [cx + hx, cy + hy, cz + hz],
            [cx - hx, cy + hy, cz + hz],
        ],
        dtype=gs.np_float,
    )
    tris = np.array(
        [
            [0, 2, 1],
            [0, 3, 2],
            [4, 5, 6],
            [4, 6, 7],
            [0, 1, 5],
            [0, 5, 4],
            [2, 3, 7],
            [2, 7, 6],
            [0, 4, 7],
            [0, 7, 3],
            [1, 2, 6],
            [1, 6, 5],
        ],
        dtype=gs.np_int,
    )
    return verts, tris


def make_surface_primitives(
    pos: np.ndarray,
    tris: np.ndarray,
    *,
    thickness: float,
    d_hat: float,
    element_idx: int,
    body_idx: int,
    tag: int,
    is_shell: bool,
) -> SurfacePrimitives:
    """Build `SurfacePrimitives` with region-local vertex indices."""
    n_v = len(pos)
    areas, edges_verts_idx, edges_area_weight, edges_rest_length_sq, vertices_area_weight = surface_area_weights(
        pos, tris
    )
    return SurfacePrimitives(
        vertices_thickness=np.full(n_v, thickness, dtype=gs.np_float),
        vertices_d_hat=np.full(n_v, d_hat, dtype=gs.np_float),
        vertices_area_weight=vertices_area_weight,
        vertices_element_idx=np.full(n_v, element_idx, dtype=gs.np_int),
        vertices_body_idx=np.full(n_v, body_idx, dtype=gs.np_int),
        vertices_tag=np.full(n_v, tag, dtype=gs.np_int),
        edges_verts_idx=edges_verts_idx.astype(gs.np_int),
        edges_area_weight=edges_area_weight.astype(gs.np_float),
        edges_rest_length_sq=edges_rest_length_sq.astype(gs.np_float),
        triangles_verts_idx=tris.astype(gs.np_int),
        triangles_area_weight=areas.astype(gs.np_float),
        triangles_is_shell=np.full(len(tris), is_shell, dtype=bool),
    )


def make_region_template(
    pos: np.ndarray,
    tris: np.ndarray,
    *,
    partition_idx: int,
    thickness: float = 1e-3,
    d_hat: float = 0.02,
    rho: float = 200.0,
    element_idx: int = 0,
    body_idx: int = 0,
    tag: int = 0,
    is_shell: bool = True,
) -> RegionSurfaceTemplate:
    surface = make_surface_primitives(
        pos,
        tris,
        thickness=thickness,
        d_hat=d_hat,
        element_idx=element_idx,
        body_idx=body_idx,
        tag=tag,
        is_shell=is_shell,
    )
    e_own, t_own = compute_ef_ownership(
        len(pos), _dev_int(surface.edges_verts_idx), _dev_int(surface.triangles_verts_idx)
    )
    return RegionSurfaceTemplate(
        surface=surface,
        vertices_partition_idx=torch.full((len(pos),), partition_idx, dtype=gs.tc_int, device=gs.device),
        edges_owned_verts_idx=e_own,
        triangles_owned_edges_idx=t_own,
        shell_thickness=thickness,
        contact_thickness=thickness,
        d_hat=d_hat,
        rho=rho,
        bending="quadratic",
        bending_E=1e4,
        element_idx=element_idx,
        body_idx=body_idx,
        tag=tag,
        rest_pos=_dev_float(pos),
    )


def make_cut_transform(rest_pos: np.ndarray, tris: np.ndarray) -> ValidatedTransform:
    """Cut a (2, 1) grid along its middle edge (2, 3) into two disconnected quads."""
    n_v, n_t = len(rest_pos), len(tris)
    assert n_v == 6 and n_t == 4
    wv = _make_coo(
        row=[0, 1, 2, 3, 4, 5, 6, 7],
        col=[0, 1, 2, 3, 4, 5, 2, 3],
        val=[1.0] * 8,
        n_rows=8,
        n_cols=n_v,
    )
    wt = _make_coo(row=[0, 1, 2, 3], col=[0, 1, 2, 3], val=[1.0] * 4, n_rows=4, n_cols=n_t)
    new_tris = np.array([[0, 2, 3], [0, 3, 1], [6, 4, 5], [6, 5, 7]], dtype=gs.np_int)
    return validate_entity_transform(
        _make_shell_transform(wv, wt, new_tris), n_v, n_t, _dev_float(rest_pos), _dev_int(tris)
    )


def make_split_transform(rest_pos: np.ndarray, tris: np.ndarray) -> ValidatedTransform:
    """Split triangle 1 of a (2, 1) grid at its centroid (6->7 verts, 4->6 tris)."""
    n_v, n_t = len(rest_pos), len(tris)
    assert n_v == 6 and n_t == 4
    t_verts = sorted(int(v) for v in tris[1])
    t0, t1, t2 = (int(v) for v in tris[1])
    wv = _make_coo(
        row=[0, 1, 2, 3, 4, 5, 6, 6, 6],
        col=[0, 1, 2, 3, 4, 5, t_verts[0], t_verts[1], t_verts[2]],
        val=[1.0] * 6 + [1.0 / 3.0] * 3,
        n_rows=7,
        n_cols=n_v,
    )
    wt = _make_coo(
        row=[0, 1, 2, 3, 4, 5],
        col=[0, 1, 1, 1, 2, 3],
        val=[1.0, 1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0, 1.0, 1.0],
        n_rows=6,
        n_cols=n_t,
    )
    new_tris = np.array(
        [tris[0], [t0, t1, 6], [t1, t2, 6], [t2, t0, 6], tris[2], tris[3]],
        dtype=gs.np_int,
    )
    return validate_entity_transform(
        _make_shell_transform(wv, wt, new_tris), n_v, n_t, _dev_float(rest_pos), _dev_int(tris)
    )


def make_delete_all_transform(rest_pos: np.ndarray, tris: np.ndarray) -> ValidatedTransform:
    """Delete an entire mutable region (0 verts, 0 tris)."""
    wv = _make_coo([], [], [], n_rows=0, n_cols=len(rest_pos))
    wt = _make_coo([], [], [], n_rows=0, n_cols=len(tris))
    return validate_entity_transform(
        _make_shell_transform(wv, wt, np.zeros((0, 3), dtype=gs.np_int)),
        len(rest_pos),
        len(tris),
        _dev_float(rest_pos),
        _dev_int(tris),
    )


def make_identity_transform(rest_pos: np.ndarray, tris: np.ndarray) -> ValidatedTransform:
    n_v, n_t = len(rest_pos), len(tris)
    wv = _make_coo(range(n_v), range(n_v), [1.0] * n_v, n_rows=n_v, n_cols=n_v)
    wt = _make_coo(range(n_t), range(n_t), [1.0] * n_t, n_rows=n_t, n_cols=n_t)
    return validate_entity_transform(
        _make_shell_transform(wv, wt, tris), n_v, n_t, _dev_float(rest_pos), _dev_int(tris)
    )


def write_cow_column_slice(col, r: int, env: int, data) -> None:
    """Overwrite an already-allocated private CoW column slice via staging + commit."""
    data_t = torch.as_tensor(data, dtype=col._tc_dtype, device=gs.device).contiguous()
    col.stage_next(r, env, int(data_t.shape[0]))
    if data_t.shape[0] > 0:
        col.write_staged(r, env, data_t)
    col.commit_staged()


def read_slice_np(col, r: int, env: int) -> np.ndarray:
    return col.read_slice(r, env).cpu().numpy()


def run_cow_search_with_growth(cow_sys: CowContactSystem, *, is_swept: bool, max_replays: int = 16) -> int:
    """Run `kernel_cow_contact_search` until no overflow or truncation occurs, returning replay count."""
    status = qd.tensor(qd.i32, shape=(), backend=qd.Backend.NDARRAY)
    replays = 0
    while True:
        status.fill(0)
        kernel_cow_contact_search(cow_sys.dynamic, status, cow_sys, is_swept)
        code = int(qd_to_numpy(status))
        if (code & (int(NEWTON_STATUS.SEARCH_OVERFLOW) | int(NEWTON_STATUS.TRUNCATED))) == 0:
            return replays
        assert cow_sys.grow_search()
        replays += 1
        assert replays < max_replays


def read_cow_pairs(cow_sys: CowContactSystem) -> tuple[list[tuple[int, ...]], list[tuple[int, ...]]]:
    n_pt, n_ee = (int(v) for v in qd_to_numpy(cow_sys.pairs.n_pairs))
    pt = [tuple(row) for row in qd_to_numpy(cow_sys.pairs.pt_idx)[:n_pt].tolist()]
    ee = [tuple(row) for row in qd_to_numpy(cow_sys.pairs.ee_idx)[:n_ee].tolist()]
    return pt, ee


# ------------------------------------------------------------------------------------
# --------------------------- brute-force reach reference ----------------------------
# ------------------------------------------------------------------------------------


@qd.kernel
def _kernel_bf_pt_reach(
    pos_a: qd.types.ndarray(),
    end_a: qd.types.ndarray(),
    infl_a: qd.types.ndarray(),
    pos_b: qd.types.ndarray(),
    end_b: qd.types.ndarray(),
    infl_b: qd.types.ndarray(),
    band: float,
    parallel_tol: float,
    out_verdict: qd.types.ndarray(),
):
    for i in range(out_verdict.shape[0]):
        pa = qd.Matrix.zero(gs.qd_float, 1, 3)
        ea = qd.Matrix.zero(gs.qd_float, 1, 3)
        ia = qd.Vector.zero(gs.qd_float, 1)
        for c in qd.static(range(3)):
            pa[0, c] = pos_a[i, c]
            ea[0, c] = end_a[i, c]
        ia[0] = infl_a[i]
        pb = qd.Matrix.zero(gs.qd_float, 3, 3)
        eb = qd.Matrix.zero(gs.qd_float, 3, 3)
        ib = qd.Vector.zero(gs.qd_float, 3)
        for k in qd.static(range(3)):
            for c in qd.static(range(3)):
                pb[k, c] = pos_b[i, k, c]
                eb[k, c] = end_b[i, k, c]
            ib[k] = infl_b[i, k]
        out_verdict[i] = func_candidate_reach(
            pa,
            pb,
            ea,
            eb,
            ia,
            ib,
            speeds_a=qd.Vector.zero(gs.qd_float, 1),
            speeds_b=qd.Vector.zero(gs.qd_float, 3),
            band=band,
            parallel_tolerance=parallel_tol,
            is_directional=True,
        )


@qd.kernel
def _kernel_bf_ee_reach(
    pos_a: qd.types.ndarray(),
    end_a: qd.types.ndarray(),
    infl_a: qd.types.ndarray(),
    pos_b: qd.types.ndarray(),
    end_b: qd.types.ndarray(),
    infl_b: qd.types.ndarray(),
    band: float,
    parallel_tol: float,
    out_verdict: qd.types.ndarray(),
):
    for i in range(out_verdict.shape[0]):
        pa = qd.Matrix.zero(gs.qd_float, 2, 3)
        ea = qd.Matrix.zero(gs.qd_float, 2, 3)
        ia = qd.Vector.zero(gs.qd_float, 2)
        pb = qd.Matrix.zero(gs.qd_float, 2, 3)
        eb = qd.Matrix.zero(gs.qd_float, 2, 3)
        ib = qd.Vector.zero(gs.qd_float, 2)
        for k in qd.static(range(2)):
            for c in qd.static(range(3)):
                pa[k, c] = pos_a[i, k, c]
                ea[k, c] = end_a[i, k, c]
                pb[k, c] = pos_b[i, k, c]
                eb[k, c] = end_b[i, k, c]
            ia[k] = infl_a[i, k]
            ib[k] = infl_b[i, k]
        out_verdict[i] = func_candidate_reach(
            pa,
            pb,
            ea,
            eb,
            ia,
            ib,
            speeds_a=qd.Vector.zero(gs.qd_float, 2),
            speeds_b=qd.Vector.zero(gs.qd_float, 2),
            band=band,
            parallel_tolerance=parallel_tol,
            is_directional=True,
        )


def brute_force_cow_candidates(cow_sys: CowContactSystem, *, is_swept: bool) -> tuple[set[tuple], set[tuple]]:
    """Compute exact O(N*M) brute-force PT and EE candidate sets via `func_candidate_reach`."""
    s = cow_sys.surface
    n_regions = cow_sys._n_regions
    n_envs = cow_sys._n_envs
    parallel_tol = float(qd_to_numpy(cow_sys.contact_info.ee_parallel_tolerance))
    has_screw = cow_sys.contact_config.has_screw_paths

    pt_expected: set[tuple[int, int, int, int, int]] = set()
    ee_expected: set[tuple[int, int, int, int, int]] = set()

    for env in range(n_envs):
        if not bool(cow_sys.env_is_mutated[env].item()):
            continue
        reg_data = []
        for r in range(n_regions):
            pos = read_slice_np(s.pos, r, env)
            disp = read_slice_np(s.displacement, r, env) if is_swept else np.zeros_like(pos)
            end = pos + disp
            th = read_slice_np(s.vert_thickness, r, env)
            dh = read_slice_np(s.vert_d_hat, r, env)
            tag = read_slice_np(s.vert_tag, r, env)
            part = read_slice_np(s.vert_partition_idx, r, env)
            edges = read_slice_np(s.edge_verts_idx, r, env)
            tris = read_slice_np(s.tri_verts_idx, r, env)
            infl = np.zeros(len(pos), dtype=gs.np_float)
            if is_swept and has_screw and len(pos) > 0:
                piv = read_slice_np(s.screw_pivot, r, env)
                rot = read_slice_np(s.screw_rotation, r, env)
                is_screw_v = part == PROXY_PARTITION_IDX
                infl = np.where(
                    is_screw_v,
                    0.125 * np.linalg.norm(pos - piv, axis=-1) * np.sum(rot * rot, axis=-1),
                    0.0,
                )
            reg_data.append((pos, end, infl, th, dh, tag, edges, tris))

        # Brute-force PT pairs
        pt_meta = []
        pt_pa, pt_ea, pt_ia, pt_pb, pt_eb, pt_ib, pt_bands = [], [], [], [], [], [], []
        for r_p in range(n_regions):
            pos_p, end_p, infl_p, th_p, dh_p, tag_p, _, _ = reg_data[r_p]
            for r_t in range(n_regions):
                pos_t, end_t, infl_t, th_t, dh_t, tag_t, _, tris_t = reg_data[r_t]
                for v in range(len(pos_p)):
                    tv = int(tag_p[v])
                    for t in range(len(tris_t)):
                        tri = tris_t[t]
                        if r_p == r_t and (v == tri[0] or v == tri[1] or v == tri[2]):
                            continue
                        if tv > 0 and tv == tag_t[tri[0]] and tv == tag_t[tri[1]] and tv == tag_t[tri[2]]:
                            continue
                        band = 0.5 * (dh_p[v] + dh_t[tri[0]]) + th_p[v] + max(th_t[tri[0]], th_t[tri[1]], th_t[tri[2]])
                        pt_meta.append((env, r_p, v, r_t, t))
                        pt_pa.append(pos_p[v])
                        pt_ea.append(end_p[v])
                        pt_ia.append(infl_p[v])
                        pt_pb.append(pos_t[tri])
                        pt_eb.append(end_t[tri])
                        pt_ib.append(infl_t[tri])
                        pt_bands.append(band)

        by_band: dict[float, list[int]] = {}
        for idx, b in enumerate(pt_bands):
            by_band.setdefault(float(b), []).append(idx)
        for band_val, idxs in by_band.items():
            verdicts = torch.zeros(len(idxs), dtype=gs.tc_int, device=gs.device)
            _kernel_bf_pt_reach(
                torch.as_tensor(np.array([pt_pa[i] for i in idxs]), dtype=gs.tc_float, device=gs.device),
                torch.as_tensor(np.array([pt_ea[i] for i in idxs]), dtype=gs.tc_float, device=gs.device),
                torch.as_tensor(np.array([pt_ia[i] for i in idxs]), dtype=gs.tc_float, device=gs.device),
                torch.as_tensor(np.array([pt_pb[i] for i in idxs]), dtype=gs.tc_float, device=gs.device),
                torch.as_tensor(np.array([pt_eb[i] for i in idxs]), dtype=gs.tc_float, device=gs.device),
                torch.as_tensor(np.array([pt_ib[i] for i in idxs]), dtype=gs.tc_float, device=gs.device),
                band_val,
                parallel_tol,
                verdicts,
            )
            for idx, v in zip(idxs, verdicts.cpu().numpy().tolist()):
                if v == 1:
                    pt_expected.add(pt_meta[idx])

        # Brute-force EE pairs (canonical order: r_a < r_b or (r_a == r_b and e_a < e_b))
        ee_meta = []
        ee_pa, ee_ea, ee_ia, ee_pb, ee_eb, ee_ib, ee_bands = [], [], [], [], [], [], []
        for r_a in range(n_regions):
            pos_a, end_a, infl_a, th_a, dh_a, tag_a, edges_a, _ = reg_data[r_a]
            for r_b in range(r_a, n_regions):
                pos_b, end_b, infl_b, th_b, dh_b, tag_b, edges_b, _ = reg_data[r_b]
                for ea in range(len(edges_a)):
                    va0, va1 = int(edges_a[ea, 0]), int(edges_a[ea, 1])
                    tag_ea = int(tag_a[va0]) if tag_a[va0] == tag_a[va1] else 0
                    eb_start = ea + 1 if r_a == r_b else 0
                    for eb in range(eb_start, len(edges_b)):
                        vb0, vb1 = int(edges_b[eb, 0]), int(edges_b[eb, 1])
                        if r_a == r_b and (va0 == vb0 or va0 == vb1 or va1 == vb0 or va1 == vb1):
                            continue
                        tag_eb = int(tag_b[vb0]) if tag_b[vb0] == tag_b[vb1] else 0
                        if tag_ea > 0 and tag_ea == tag_eb:
                            continue
                        band = 0.5 * (dh_a[va0] + dh_b[vb0]) + max(th_a[va0], th_a[va1]) + max(th_b[vb0], th_b[vb1])
                        ee_meta.append((env, r_a, ea, r_b, eb))
                        ee_pa.append(pos_a[[va0, va1]])
                        ee_ea.append(end_a[[va0, va1]])
                        ee_ia.append(infl_a[[va0, va1]])
                        ee_pb.append(pos_b[[vb0, vb1]])
                        ee_eb.append(end_b[[vb0, vb1]])
                        ee_ib.append(infl_b[[vb0, vb1]])
                        ee_bands.append(band)

        by_band_ee: dict[float, list[int]] = {}
        for idx, b in enumerate(ee_bands):
            by_band_ee.setdefault(float(b), []).append(idx)
        for band_val, idxs in by_band_ee.items():
            verdicts = torch.zeros(len(idxs), dtype=gs.tc_int, device=gs.device)
            _kernel_bf_ee_reach(
                torch.as_tensor(np.array([ee_pa[i] for i in idxs]), dtype=gs.tc_float, device=gs.device),
                torch.as_tensor(np.array([ee_ea[i] for i in idxs]), dtype=gs.tc_float, device=gs.device),
                torch.as_tensor(np.array([ee_ia[i] for i in idxs]), dtype=gs.tc_float, device=gs.device),
                torch.as_tensor(np.array([ee_pb[i] for i in idxs]), dtype=gs.tc_float, device=gs.device),
                torch.as_tensor(np.array([ee_eb[i] for i in idxs]), dtype=gs.tc_float, device=gs.device),
                torch.as_tensor(np.array([ee_ib[i] for i in idxs]), dtype=gs.tc_float, device=gs.device),
                band_val,
                parallel_tol,
                verdicts,
            )
            for idx, v in zip(idxs, verdicts.cpu().numpy().tolist()):
                if v == 1:
                    ee_expected.add(ee_meta[idx])

    return pt_expected, ee_expected


# ------------------------------------------------------------------------------------
# --------------------------- Test 0: Static zero-NumPy gate -------------------------
# ------------------------------------------------------------------------------------


def test_contact_and_adhesion_cow_zero_numpy_static_gate():
    """Verify zero NumPy, qd_to_numpy, from_numpy, tensor_to_array, hasattr, or except Exception in both modules."""
    forbidden_re = re.compile(
        r"\bnumpy\b|\bnp\.|\bqd_to_numpy\b|\bfrom_numpy\b|\btensor_to_array\b|\bhasattr\b|except\s+Exception"
    )
    for mod in (adhesion_cow_mod, contact_cow_mod):
        src = inspect.getsource(mod)
        assert forbidden_re.search(src) is None, f"Forbidden pattern found in {mod.__name__}"
        assert "np" not in vars(mod) and "numpy" not in vars(mod)
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name != "numpy" and not alias.name.startswith("numpy.")
            elif isinstance(node, ast.ImportFrom) and node.module is not None:
                assert node.module != "numpy" and not node.module.startswith("numpy.")


# ------------------------------------------------------------------------------------
# --------------------------- Test 1: Broad-phase exactness --------------------------
# ------------------------------------------------------------------------------------


def _dop_pair_overlaps(lo_a, hi_a, gap_a, lo_b, hi_b, gap_b) -> bool:
    """Return whether two 14-DOPs overlap within `max(gap_a, gap_b)` (matching `REGION_GAP_COMBINE.MAX`)."""
    gap = max(float(gap_a), float(gap_b))
    gap_axis = np.float32(gap)
    if float(gap_axis) < gap:
        gap_axis = np.nextafter(gap_axis, np.float32(np.inf))
    gap_diag_f = gap * np.sqrt(3.0)
    gap_diag = np.float32(gap_diag_f)
    if float(gap_diag) < gap_diag_f:
        gap_diag = np.nextafter(gap_diag, np.float32(np.inf))
    gaps = np.array([gap_axis, gap_axis, gap_axis, gap_diag, gap_diag, gap_diag, gap_diag], dtype=np.float32)
    return not bool(((lo_b - hi_a) >= gaps).any() or ((lo_a - hi_b) >= gaps).any())


def test_cow_broad_phase_exactness_and_refit():
    """Verify 0 false negatives, 0 duplicates across multi-env multi-region unswept, swept+screw, and Region 0 refit."""
    n_envs = 3
    box_v, box_t = make_box_mesh(center=(0.0, 0.0, 0.0), half_extents=(0.25, 0.25, 0.04))
    cloth_mesh = create_grid(size=(0.3, 0.2), n_cells=(2, 1))
    cloth1_v = cloth_mesh.vertices.astype(gs.np_float) + np.array([0.0, 0.0, 0.06], dtype=gs.np_float)
    cloth1_t = cloth_mesh.faces.astype(gs.np_int)
    cloth2_v = cloth_mesh.vertices.astype(gs.np_float) + np.array([0.02, 0.01, 0.09], dtype=gs.np_float)
    cloth2_t = cloth_mesh.faces.astype(gs.np_int)
    cloth3_v = cloth_mesh.vertices.astype(gs.np_float) + np.array([0.0, 0.0, 0.12], dtype=gs.np_float)
    cloth3_t = cloth_mesh.faces.astype(gs.np_int)

    templates = [
        make_region_template(
            box_v,
            box_t,
            partition_idx=PROXY_PARTITION_IDX,
            thickness=2e-3,
            d_hat=0.04,
            body_idx=0,
            tag=1,
            is_shell=False,
        ),
        make_region_template(
            cloth1_v, cloth1_t, partition_idx=FEM_PARTITION_IDX, thickness=1e-3, d_hat=0.04, body_idx=1, tag=0
        ),
        make_region_template(
            cloth2_v, cloth2_t, partition_idx=FEM_PARTITION_IDX, thickness=1e-3, d_hat=0.04, body_idx=2, tag=0
        ),
        make_region_template(
            cloth3_v, cloth3_t, partition_idx=FEM_PARTITION_IDX, thickness=1e-3, d_hat=0.04, body_idx=3, tag=0
        ),
    ]
    mu = torch.full((1, 1), 0.1, dtype=gs.tc_float, device=gs.device)
    res = torch.full((1, 1), 1e4, dtype=gs.tc_float, device=gs.device)

    cow = CowContactSystem(
        n_envs=n_envs,
        substep_dt=1e-2,
        region_templates=templates,
        element_pairs_friction_mu=mu,
        element_pairs_resistance=res,
        has_screw_paths=True,
    )
    try:
        # Env 0 stays clean. Env 1: cut cloth 1, split cloth 2, delete cloth 3 completely.
        # Env 2: split cloth 2 only (regions 0, 1, 3 stay shared templates!).
        transforms = {
            (1, 1): make_cut_transform(cloth1_v, cloth1_t),
            (2, 1): make_split_transform(cloth2_v, cloth2_t),
            (3, 1): make_delete_all_transform(cloth3_v, cloth3_t),
            (2, 2): make_split_transform(cloth2_v, cloth2_t),
        }
        cow.stage_commit(transforms)
        cow.commit_staged()

        assert not bool(cow.env_is_mutated[0].item())
        assert bool(cow.env_is_mutated[1].item()) and bool(cow.env_is_mutated[2].item())
        assert int(cow.n_tris[3, 1].item()) == 0

        # 1) Unswept broad-phase parity (100% identical to brute-force func_candidate_reach)
        run_cow_search_with_growth(cow, is_swept=False)
        pt_list, ee_list = read_cow_pairs(cow)
        assert len(pt_list) == len(set(pt_list)), "Duplicate PT pairs found (unswept)"
        assert len(ee_list) == len(set(ee_list)), "Duplicate EE pairs found (unswept)"
        assert all(p[0] != 0 for p in pt_list) and all(p[0] != 0 for p in ee_list), "Clean env 0 must emit 0 pairs"
        pt_bf, ee_bf = brute_force_cow_candidates(cow, is_swept=False)
        assert set(pt_list) == pt_bf
        assert set(ee_list) == ee_bf
        assert len(pt_bf) > 20 and len(ee_bf) > 20

        # Confirm Region 0 trees for mutated envs are now cached for refit
        built = qd_to_numpy(cow.broad_phase.masks.tree_is_built)
        assert built[1] and built[2] and not built[0]

        # 2) Swept broad-phase parity with Region 0 screw-path rotation + bulge and cloth descent
        def _set_swept_state(rot_vec_arr):
            for env in (1, 2):
                box_pos_new = box_v + np.array([0.0, 0.0, 0.005 * env], dtype=gs.np_float)
                pivot = np.array([0.0, 0.0, 0.005 * env], dtype=gs.np_float)
                theta = np.linalg.norm(rot_vec_arr)
                axis = rot_vec_arr / theta
                rel = box_pos_new - pivot
                rel_rot = (
                    rel * np.cos(theta)
                    + np.cross(axis, rel) * np.sin(theta)
                    + np.outer(rel @ axis, axis) * (1.0 - np.cos(theta))
                )
                box_disp = (pivot + rel_rot) - box_pos_new
                write_cow_column_slice(cow.surface.pos, 0, env, box_pos_new)
                write_cow_column_slice(cow.surface.displacement, 0, env, box_disp)
                write_cow_column_slice(cow.surface.screw_pivot, 0, env, np.tile(pivot, (len(box_v), 1)))
                write_cow_column_slice(cow.surface.screw_rotation, 0, env, np.tile(rot_vec_arr, (len(box_v), 1)))

                for r in (1, 2, 3):
                    nv = int(cow.n_verts[r, env].item())
                    if nv > 0:
                        disp_c = np.tile(np.array([0.0, 0.0, -0.025], dtype=gs.np_float), (nv, 1))
                        write_cow_column_slice(cow.surface.displacement, r, env, disp_c)

        # 2a) Moderate screw rotation: 100% identical to brute-force func_candidate_reach
        _set_swept_state(np.array([0.0, 0.06, 0.04], dtype=gs.np_float))
        run_cow_search_with_growth(cow, is_swept=True)
        # Verify Region 0 took the refit path on this second search
        refit_mask = qd_to_numpy(cow.broad_phase.masks.refit_mask)
        build_mask = qd_to_numpy(cow.broad_phase.masks.build_mask)
        assert refit_mask[1] and refit_mask[2]
        assert not build_mask[1] and not build_mask[2]

        pt_swept, ee_swept = read_cow_pairs(cow)
        assert len(pt_swept) == len(set(pt_swept)), "Duplicate PT pairs found (swept)"
        assert len(ee_swept) == len(set(ee_swept)), "Duplicate EE pairs found (swept)"
        pt_bf_swept, ee_bf_swept = brute_force_cow_candidates(cow, is_swept=True)
        assert set(pt_swept) == pt_bf_swept
        assert set(ee_swept) == ee_bf_swept
        assert len(pt_bf_swept) > len(pt_bf)

        # 2b) Large screw rotation (0.35 rad): verify zero false negatives
        _set_swept_state(np.array([0.0, 0.35, 0.15], dtype=gs.np_float))
        run_cow_search_with_growth(cow, is_swept=True)
        pt_big, ee_big = read_cow_pairs(cow)
        assert len(pt_big) == len(set(pt_big))
        assert len(ee_big) == len(set(ee_big))
        pt_bf_big, ee_bf_big = brute_force_cow_candidates(cow, is_swept=True)
        assert set(pt_big) <= pt_bf_big
        assert set(ee_big) <= ee_bf_big
        leaf_begin = qd_to_numpy(cow.broad_phase.bvh.spans.leaf_begin)
        lo_all = qd_to_numpy(cow.broad_phase.bvh.leaves.lower)
        hi_all = qd_to_numpy(cow.broad_phase.bvh.leaves.upper)
        gap_all = qd_to_numpy(cow.broad_phase.bvh.leaves.gap)
        for env, r_p, v_p, r_t, t_t in pt_bf_big - set(pt_big):
            t_own = read_slice_np(cow.surface.tri_owned_edges_idx, r_p, env)
            e_own = read_slice_np(cow.surface.edge_owned_verts_idx, r_p, env)
            owner_e = [i for i, row in enumerate(e_own) if v_p in row][0]
            owner_t = [i for i, row in enumerate(t_own) if owner_e in row][0]
            la = int(leaf_begin[r_p * n_envs + env]) + owner_t
            lb = int(leaf_begin[r_t * n_envs + env]) + t_t
            assert not _dop_pair_overlaps(lo_all[la], hi_all[la], gap_all[la], lo_all[lb], hi_all[lb], gap_all[lb])
        for env, r_a, e_a, r_b, e_b in ee_bf_big - set(ee_big):
            ta_own = read_slice_np(cow.surface.tri_owned_edges_idx, r_a, env)
            tb_own = read_slice_np(cow.surface.tri_owned_edges_idx, r_b, env)
            ot_a = [i for i, row in enumerate(ta_own) if e_a in row][0]
            ot_b = [i for i, row in enumerate(tb_own) if e_b in row][0]
            la = int(leaf_begin[r_a * n_envs + env]) + ot_a
            lb = int(leaf_begin[r_b * n_envs + env]) + ot_b
            assert not _dop_pair_overlaps(lo_all[la], hi_all[la], gap_all[la], lo_all[lb], hi_all[lb], gap_all[lb])
    finally:
        cow.destroy()


# ------------------------------------------------------------------------------------
# --------------------------- Test 2: ET intersection check --------------------------
# ------------------------------------------------------------------------------------


def test_cow_et_intersection_detection():
    """Verify `find_intersections_mutated` returns device Tensor hits when piercing and empty when separated."""
    mesh = create_grid(size=(0.4, 0.4), n_cells=(2, 1))
    cloth_a_v = mesh.vertices.astype(gs.np_float)
    cloth_a_t = mesh.faces.astype(gs.np_int)
    cloth_b_v = mesh.vertices.astype(gs.np_float) + np.array([0.0, 0.0, 0.15], dtype=gs.np_float)
    cloth_b_t = mesh.faces.astype(gs.np_int)

    templates = [
        make_region_template(
            cloth_a_v, cloth_a_t, partition_idx=FEM_PARTITION_IDX, thickness=1e-3, d_hat=0.02, body_idx=0, tag=0
        ),
        make_region_template(
            cloth_b_v, cloth_b_t, partition_idx=FEM_PARTITION_IDX, thickness=1e-3, d_hat=0.02, body_idx=1, tag=0
        ),
    ]
    cow = CowContactSystem(
        n_envs=2,
        substep_dt=1e-2,
        region_templates=templates,
        element_pairs_friction_mu=torch.full((1, 1), 0.1, dtype=gs.tc_float, device=gs.device),
        element_pairs_resistance=torch.full((1, 1), 1e4, dtype=gs.tc_float, device=gs.device),
    )
    try:
        cow.stage_commit({(1, 1): make_split_transform(cloth_b_v, cloth_b_t)})
        cow.commit_staged()

        # Separated cloths -> 0 intersections (device tensor of shape (0, 5))
        inter_sep = cow.find_intersections_mutated()
        assert isinstance(inter_sep, torch.Tensor) and inter_sep.device == gs.device
        assert inter_sep.shape == (0, 5)

        # Tilt mutated cloth 1 in env 1 so it pierces through z = 0 (Region 0 cloth)
        pos_mut = read_slice_np(cow.surface.pos, 1, 1)
        pos_pierce = np.stack((pos_mut[:, 0], np.zeros_like(pos_mut[:, 1]), pos_mut[:, 1] - 0.05), axis=-1)
        write_cow_column_slice(cow.surface.pos, 1, 1, pos_pierce)

        inter_hit_t = cow.find_intersections_mutated()
        assert isinstance(inter_hit_t, torch.Tensor) and inter_hit_t.device == gs.device
        inter_hit = inter_hit_t.cpu().numpy()
        assert len(inter_hit) > 0
        assert (inter_hit[:, 0] == 1).all()
        assert (inter_hit[:, 1] != inter_hit[:, 3]).all()
        assert len(inter_hit) == len(set(map(tuple, inter_hit.tolist()))), "Duplicate ET intersections found"
    finally:
        cow.destroy()


# ------------------------------------------------------------------------------------
# ------------- Test 3: Energy, gradient, Hessian FD & ContactSystem parity ----------
# ------------------------------------------------------------------------------------


@qd.kernel(graph=True)
def _kernel_ref_eval_and_assemble(
    contact_dyn: qd.RuntimeTyped,
    energies: qd.Tensor,
    envs_mask: qd.Tensor,
    envs: NewtonEnvsState,
    newton_rows,
    contact_system: qd.template(),
):
    for i_b in range(energies.shape[0]):
        energies[i_b] = 0.0
    contact_system.func_eval_energy(energies, envs_mask, contact_dyn)
    contact_system.func_assemble(newton_rows, envs, contact_dyn)


@qd.kernel(graph=True)
def _kernel_ref_ccd(
    contact_dyn: qd.RuntimeTyped,
    status: qd.Tensor,
    envs_mask: qd.Tensor,
    alpha_max: qd.Tensor,
    contact_system: qd.template(),
    query_tree_config: qd.template(),
    query_groups_tree_config: qd.template(),
):
    contact_system.func_search(contact_dyn, status, query_tree_config, query_groups_tree_config, is_swept=True)
    contact_system.func_filter_step(envs_mask, alpha_max, contact_dyn)


@qd.kernel(graph=True)
def _kernel_cow_reduce_rows(n_triplets: int, newton_rows):
    for _ in range(1):
        func_set_n_triplets(n_triplets, newton_rows.matrix)
    func_sort_triplets(newton_rows.matrix)
    func_reduce_triplets(0, newton_rows.matrix, block_scalars=9)


@qd.kernel
def _kernel_extract_dense_rows(newton_rows, out_hess: qd.types.ndarray()):
    for i_entry in range(newton_rows.matrix.n_entries[()]):
        i_dof, j_dof, block = func_read_entry(i_entry, newton_rows.matrix, block_rows=3, block_cols=3)
        for a, b in qd.static(qd.ndrange(3, 3)):
            out_hess[i_dof + a, j_dof + b] += block[a, b]
            if i_dof != j_dof:
                out_hess[j_dof + b, i_dof + a] += block[a, b]


@qd.kernel
def _kernel_extract_ref_blocks(contact_blocks, contact_state, out_hess: qd.types.ndarray()):
    for i_entry in range(contact_blocks.matrix.n_entries[()]):
        _i_b, i_v, j_v, block = func_read_block(i_entry, contact_blocks, contact_state)
        for a, b in qd.static(qd.ndrange(3, 3)):
            out_hess[3 * i_v + a, 3 * j_v + b] += block[a, b]
            if i_v != j_v:
                out_hess[3 * j_v + b, 3 * i_v + a] += block[a, b]


def test_cow_energy_gradient_hessian_fd_and_ccd_parity():
    """Verify <1e-11 parity with ContactSystem for energy, gradient, Hessian, and directional/screw CCD, plus FD."""
    dt = 0.01
    d_hat = 0.03
    thickness = 2e-3
    mu = np.array([[0.25]], dtype=gs.np_float)
    res = np.array([[5e4]], dtype=gs.np_float)

    cloth_mesh = create_grid(size=(0.2, 0.2), n_cells=(1, 1))
    cloth_pos_lagged = cloth_mesh.vertices.astype(gs.np_float) + np.array([0.0, 0.0, 0.012], dtype=gs.np_float)
    cloth_tris = cloth_mesh.faces.astype(gs.np_int)
    cloth_pos_curr = cloth_pos_lagged + np.array([0.003, -0.002, -0.002], dtype=gs.np_float)
    cloth_pos_curr[0] = cloth_pos_lagged[0]
    cloth_fixed = np.array([True, False, False, False], dtype=bool)

    box_pos_lagged, box_tris = make_box_mesh(center=(0.01, 0.01, 0.045), half_extents=(0.12, 0.12, 0.02))
    ang = 0.2
    c_ang, s_ang = np.cos(ang), np.sin(ang)
    rot_z = np.array([[c_ang, -s_ang, 0.0], [s_ang, c_ang, 0.0], [0.0, 0.0, 1.0]], dtype=gs.np_float)
    box_center = np.array([0.01, 0.01, 0.045], dtype=gs.np_float)
    box_pos_lagged = box_center + (box_pos_lagged - box_center) @ rot_z.T
    box_pos_curr = box_pos_lagged + np.array([-0.002, 0.001, -0.004], dtype=gs.np_float)

    n_fem = len(cloth_pos_lagged)
    n_box = len(box_pos_lagged)
    n_total = n_fem + n_box

    fem_surf = make_surface_primitives(
        cloth_pos_lagged, cloth_tris, thickness=thickness, d_hat=d_hat, element_idx=0, body_idx=0, tag=0, is_shell=True
    )
    box_surf = make_surface_primitives(
        box_pos_lagged, box_tris, thickness=thickness, d_hat=d_hat, element_idx=0, body_idx=1, tag=1, is_shell=False
    )
    combined_surf = SurfacePrimitives(
        vertices_thickness=np.concatenate((fem_surf.vertices_thickness, box_surf.vertices_thickness)),
        vertices_d_hat=np.concatenate((fem_surf.vertices_d_hat, box_surf.vertices_d_hat)),
        vertices_area_weight=np.concatenate((fem_surf.vertices_area_weight, box_surf.vertices_area_weight)),
        vertices_element_idx=np.concatenate((fem_surf.vertices_element_idx, box_surf.vertices_element_idx)),
        vertices_body_idx=np.concatenate((fem_surf.vertices_body_idx, box_surf.vertices_body_idx)),
        vertices_tag=np.concatenate((fem_surf.vertices_tag, box_surf.vertices_tag)),
        edges_verts_idx=np.concatenate((fem_surf.edges_verts_idx, box_surf.edges_verts_idx + n_fem)),
        edges_area_weight=np.concatenate((fem_surf.edges_area_weight, box_surf.edges_area_weight)),
        edges_rest_length_sq=np.concatenate((fem_surf.edges_rest_length_sq, box_surf.edges_rest_length_sq)),
        triangles_verts_idx=np.concatenate((fem_surf.triangles_verts_idx, box_surf.triangles_verts_idx + n_fem)),
        triangles_area_weight=np.concatenate((fem_surf.triangles_area_weight, box_surf.triangles_area_weight)),
        triangles_is_shell=np.concatenate((fem_surf.triangles_is_shell, box_surf.triangles_is_shell)),
    )

    ref_model = IPCContactModel()
    ref_sys = ContactSystem(
        n_envs=1,
        substep_dt=dt,
        n_halfplane_vertices=n_fem,
        surface=combined_surf,
        element_pairs_friction_mu=mu,
        element_pairs_resistance=res,
        halfplanes_geom_idx=[0],
        halfplanes_element_idx=[0],
        dyn_state=None,
        dyn_info=None,
        model=ref_model,
        options=IPCCouplerOptions(d_hat=d_hat),
    )
    ref_sys.add_vertex_partition(n_fem, is_screw_path=False)
    ref_sys.add_vertex_partition(n_box, is_screw_path=True)
    ref_sys.build(NewtonStages())

    templates = [
        make_region_template(
            box_pos_lagged,
            box_tris,
            partition_idx=PROXY_PARTITION_IDX,
            thickness=thickness,
            d_hat=d_hat,
            body_idx=1,
            tag=1,
            is_shell=False,
        ),
        make_region_template(
            cloth_pos_lagged,
            cloth_tris,
            partition_idx=FEM_PARTITION_IDX,
            thickness=thickness,
            d_hat=d_hat,
            body_idx=0,
            tag=0,
            is_shell=True,
        ),
    ]
    cow_sys = CowContactSystem(
        n_envs=1,
        substep_dt=dt,
        region_templates=templates,
        element_pairs_friction_mu=_dev_float(mu),
        element_pairs_resistance=_dev_float(res),
        halfplanes_element_idx=[0],
        has_screw_paths=True,
    )
    newton_rows = None
    retired_rows = []
    try:
        cow_sys.stage_commit({(1, 0): make_identity_transform(cloth_pos_lagged, cloth_tris)})
        cow_sys.commit_staged()

        kappa_fem = np.array([1.0, 2.5, 1.5, 3.0], dtype=gs.np_float)
        kappa_box = np.full(n_box, 1.25, dtype=gs.np_float)

        ref_pos_lag = np.concatenate((cloth_pos_lagged, box_pos_lagged))[:, None, :]
        ref_pos_cur = np.concatenate((cloth_pos_curr, box_pos_curr))[:, None, :]
        ref_fixed = np.concatenate((cloth_fixed, np.zeros(n_box, dtype=bool)))[:, None]
        ref_kappa = np.concatenate((kappa_fem, kappa_box))[:, None]

        ref_sys.contact_state.vertices.pos.from_numpy(ref_pos_lag)
        ref_sys.contact_state.vertices.pos_lagged.from_numpy(ref_pos_lag)
        ref_sys.contact_state.vertices.is_fixed.from_numpy(ref_fixed)
        ref_sys.contact_state.vertices_kappa.scale.from_numpy(ref_kappa)
        ref_sys.contact_state.halfplanes.pos.from_numpy(np.zeros((1, 1, 3), dtype=gs.np_float))
        ref_sys.contact_state.halfplanes.normal.from_numpy(np.array([[[0.0, 0.0, 1.0]]], dtype=gs.np_float))

        write_cow_column_slice(cow_sys.surface.pos, 0, 0, box_pos_lagged)
        write_cow_column_slice(cow_sys.surface.pos_lagged, 0, 0, box_pos_lagged)
        write_cow_column_slice(cow_sys.surface.kappa_scale, 0, 0, kappa_box)
        write_cow_column_slice(cow_sys.surface.pos, 1, 0, cloth_pos_lagged)
        write_cow_column_slice(cow_sys.surface.pos_lagged, 1, 0, cloth_pos_lagged)
        write_cow_column_slice(cow_sys.surface.is_fixed, 1, 0, cloth_fixed)
        write_cow_column_slice(cow_sys.surface.kappa_scale, 1, 0, kappa_fem)
        write_cow_column_slice(cow_sys.surface.dof_idx, 1, 0, np.arange(n_fem, dtype=gs.np_int) * 3)

        hp_pos = ref_sys.contact_state.halfplanes.pos
        hp_normal = ref_sys.contact_state.halfplanes.normal

        status = qd.tensor(qd.i32, shape=(), backend=qd.Backend.NDARRAY)
        errno_ref = qd.tensor(gs.qd_int, shape=(1,), backend=qd.Backend.NDARRAY)
        errno_cow = qd.tensor(gs.qd_int, shape=(1,), backend=qd.Backend.NDARRAY)
        errno_ref.fill(0)
        errno_cow.fill(0)

        run_cow_search_with_growth(cow_sys, is_swept=False)
        cow_sys.ensure_lagged_capacity()
        kernel_cow_init_solve(cow_sys.dynamic, hp_pos, hp_normal, errno_cow, cow_sys)
        assert int(qd_to_numpy(errno_cow)[0]) == 0

        @qd.kernel(graph=True)
        def _ref_search(
            contact_dyn: qd.RuntimeTyped,
            status_t: qd.Tensor,
            cs: qd.template(),
            qt_cfg: qd.template(),
            qg_cfg: qd.template(),
            is_swept: qd.template(),
        ):
            cs.func_search(contact_dyn, status_t, qt_cfg, qg_cfg, is_swept=is_swept)

        def _run_ref_search_with_growth(*, is_swept: bool):
            while True:
                status.fill(0)
                qt, qg = ref_sys.broad_phase.take_query_configs()
                _ref_search(ref_sys.dynamic, status, ref_sys, qt, qg, is_swept)
                if (
                    int(qd_to_numpy(status)) & (int(NEWTON_STATUS.SEARCH_OVERFLOW) | int(NEWTON_STATUS.TRUNCATED))
                ) == 0:
                    return
                ref_sys.grow_search()

        @qd.kernel(graph=True)
        def _ref_freeze_only(contact_dyn: qd.RuntimeTyped, errno_t: qd.Tensor, cs: qd.template()):
            _func_freeze_lagged_pairs(
                contact_dyn.pairs,
                contact_dyn.lagged_pairs,
                contact_dyn.adhesion_slots,
                cs.contact_state,
                cs.contact_info,
                cs.contact_config,
                cs._model,
                int(NEWTON_ERROR_CODE.INVALID_INITIAL_STATE),
                errno_t,
            )
            for i_v, i_h, i_b in qd.ndrange(*cs.contact_state.halfplanes.friction_force.shape):
                th = cs.contact_info.vertices.thickness[i_v]
                dh = cs.contact_info.vertices.d_hat[i_v]
                n = cs.contact_state.halfplanes.normal[i_h, i_b]
                dist = n.dot(cs.contact_state.vertices.pos_lagged[i_v, i_b] - cs.contact_state.halfplanes.pos[i_h, i_b])
                ff = gs.qd_float(0.0)
                if dist > th and dist < th + dh:
                    ie_v = cs.contact_info.vertices.element_idx[i_v]
                    ie_h = cs.contact_info.halfplanes_element_idx[i_h]
                    r_val = cs.contact_info.element_pairs.resistance[ie_v, ie_h]
                    ff = func_barrier_normal_force(dist * dist, dh, th, r_val)
                cs.contact_state.halfplanes.friction_force[i_v, i_h, i_b] = ff

        _run_ref_search_with_growth(is_swept=False)
        ref_sys.ensure_lagged_capacity()
        _ref_freeze_only(ref_sys.dynamic, errno_ref, ref_sys)
        assert int(qd_to_numpy(errno_ref)[0]) == 0

        # 2) Move to current displaced positions, run unswept search, evaluate energy & assemble
        ref_sys.contact_state.vertices.pos.from_numpy(ref_pos_cur)
        write_cow_column_slice(cow_sys.surface.pos, 0, 0, box_pos_curr)
        write_cow_column_slice(cow_sys.surface.pos, 1, 0, cloth_pos_curr)

        run_cow_search_with_growth(cow_sys, is_swept=False)
        _run_ref_search_with_growth(is_swept=False)
        n_ref_total = int(qd_to_numpy(ref_sys.pairs.n_pairs).sum() + qd_to_numpy(ref_sys.lagged_pairs.n_pairs).sum())
        ref_sys._alloc_blocks(max(10 * n_ref_total + n_fem, 16))
        cow_sys.ensure_proxy_blocks_capacity()

        envs_state = NewtonEnvsState(sizes={ENVS: 1})
        envs_state.is_active.fill(True)
        envs_mask = qd.tensor(gs.qd_bool, shape=(1,), backend=qd.Backend.NDARRAY)
        envs_mask.fill(True)
        e_ref = qd.tensor(gs.qd_float, shape=(1,), backend=qd.Backend.NDARRAY)
        e_cow = qd.tensor(gs.qd_float, shape=(1,), backend=qd.Backend.NDARRAY)
        e_ref.fill(0.0)
        e_cow.fill(0.0)

        newton_rows = grow_newton_rows(3 * n_fem, 10 * n_ref_total + n_fem + 64, 1, 0, None, retired_rows)
        newton_rows.gradient.fill(0.0)

        _kernel_ref_eval_and_assemble(ref_sys.dynamic, e_ref, envs_mask, envs_state, newton_rows, ref_sys)
        kernel_cow_eval_energy(cow_sys.dynamic, hp_pos, hp_normal, e_cow, envs_mask, cow_sys)
        kernel_cow_assemble_to_rows(0, newton_rows, cow_sys.dynamic, hp_pos, hp_normal, cow_sys)
        n_fem_triplets = int(qd_to_numpy(cow_sys.proxy_blocks.n_fem_triplets))
        _kernel_cow_reduce_rows(n_fem_triplets, newton_rows)

        val_e_ref = float(qd_to_numpy(e_ref)[0])
        val_e_cow = float(qd_to_numpy(e_cow)[0])
        assert val_e_ref > 0.0
        assert_allclose(val_e_cow, val_e_ref, tol=1e-11)

        ref_grad_all = qd_to_numpy(ref_sys.contact_state.vertices.gradient)[:, 0, :]
        cow_grad_fem_rows = qd_to_numpy(newton_rows.gradient)[: 3 * n_fem].reshape(n_fem, 3)
        cow_grad_proxy = read_slice_np(cow_sys.surface.gradient, 0, 0)
        expected_fem_rows_grad = ref_grad_all[:n_fem].copy()
        expected_fem_rows_grad[cloth_fixed] = 0.0
        assert_allclose(cow_grad_fem_rows, expected_fem_rows_grad, tol=1e-11)
        assert_allclose(cow_grad_proxy, ref_grad_all[n_fem:], tol=1e-11)

        ref_hess_full = torch.zeros((3 * n_total, 3 * n_total), dtype=gs.tc_float, device=gs.device)
        _kernel_extract_ref_blocks(ref_sys.blocks, ref_sys.contact_state, ref_hess_full)
        ref_H = ref_hess_full.cpu().numpy()

        for v in range(n_fem):
            if cloth_fixed[v]:
                ref_H[3 * v : 3 * v + 3, :] = 0.0
                ref_H[:, 3 * v : 3 * v + 3] = 0.0

        cow_H = np.zeros((3 * n_total, 3 * n_total), dtype=gs.np_float)
        cow_fem_H = torch.zeros((3 * n_fem, 3 * n_fem), dtype=gs.tc_float, device=gs.device)
        _kernel_extract_dense_rows(newton_rows, cow_fem_H)
        cow_H[: 3 * n_fem, : 3 * n_fem] = cow_fem_H.cpu().numpy()
        n_pb = int(qd_to_numpy(cow_sys.proxy_blocks.n_blocks))
        assert n_pb > 0 and n_pb <= cow_sys.proxy_blocks.entry_idx.shape[0]
        pb_idx = qd_to_numpy(cow_sys.proxy_blocks.entry_idx)[:n_pb]
        pb_blk = qd_to_numpy(cow_sys.proxy_blocks.block)[:n_pb]
        for k in range(n_pb):
            _env, r_a, v_a, r_b, v_b = (int(x) for x in pb_idx[k])
            g_a = v_a if r_a == 1 else (n_fem + v_a)
            g_b = v_b if r_b == 1 else (n_fem + v_b)
            blk = pb_blk[k]
            cow_H[3 * g_a : 3 * g_a + 3, 3 * g_b : 3 * g_b + 3] += blk
            if g_a != g_b:
                cow_H[3 * g_b : 3 * g_b + 3, 3 * g_a : 3 * g_a + 3] += blk.T
        assert_allclose(cow_H, ref_H, tol=1e-11)
        assert_allclose(cow_H, cow_H.T, tol=1e-11)
        assert np.linalg.eigvalsh(cow_H).min() >= -1e-9

        # 3) Central finite-difference verification of CoW gradient and halfplane+friction Hessian
        eps = 1e-6
        fd_grad_fem = np.zeros((n_fem, 3), dtype=gs.np_float)
        for v in range(n_fem):
            if cloth_fixed[v]:
                continue
            for axis in range(3):
                p_plus = cloth_pos_curr.copy()
                p_plus[v, axis] += eps
                write_cow_column_slice(cow_sys.surface.pos, 1, 0, p_plus)
                e_cow.fill(0.0)
                kernel_cow_eval_energy(cow_sys.dynamic, hp_pos, hp_normal, e_cow, envs_mask, cow_sys)
                ep = float(qd_to_numpy(e_cow)[0])

                p_minus = cloth_pos_curr.copy()
                p_minus[v, axis] -= eps
                write_cow_column_slice(cow_sys.surface.pos, 1, 0, p_minus)
                e_cow.fill(0.0)
                kernel_cow_eval_energy(cow_sys.dynamic, hp_pos, hp_normal, e_cow, envs_mask, cow_sys)
                em = float(qd_to_numpy(e_cow)[0])
                fd_grad_fem[v, axis] = (ep - em) / (2.0 * eps)
        write_cow_column_slice(cow_sys.surface.pos, 1, 0, cloth_pos_curr)
        assert_allclose(cow_grad_fem_rows, fd_grad_fem, tol=1e-6)

        box_pos_far = box_pos_curr + np.array([0.0, 0.0, 1.0], dtype=gs.np_float)
        write_cow_column_slice(cow_sys.surface.pos, 0, 0, box_pos_far)
        run_cow_search_with_growth(cow_sys, is_swept=False)
        cow_sys.lagged_pairs.n_pairs.fill(0)
        newton_rows.gradient.fill(0.0)
        kernel_cow_assemble_to_rows(0, newton_rows, cow_sys.dynamic, hp_pos, hp_normal, cow_sys)
        n_hp_trip = int(qd_to_numpy(cow_sys.proxy_blocks.n_fem_triplets))
        _kernel_cow_reduce_rows(n_hp_trip, newton_rows)
        hp_H_t = torch.zeros((3 * n_fem, 3 * n_fem), dtype=gs.tc_float, device=gs.device)
        _kernel_extract_dense_rows(newton_rows, hp_H_t)
        hp_H = hp_H_t.cpu().numpy()
        fd_hp_H = np.zeros((3 * n_fem, 3 * n_fem), dtype=gs.np_float)
        for v in range(n_fem):
            if cloth_fixed[v]:
                continue
            for axis in range(3):
                p_plus = cloth_pos_curr.copy()
                p_plus[v, axis] += eps
                write_cow_column_slice(cow_sys.surface.pos, 1, 0, p_plus)
                newton_rows.gradient.fill(0.0)
                kernel_cow_assemble_to_rows(0, newton_rows, cow_sys.dynamic, hp_pos, hp_normal, cow_sys)
                gp = qd_to_numpy(newton_rows.gradient, copy=True)[: 3 * n_fem]

                p_minus = cloth_pos_curr.copy()
                p_minus[v, axis] -= eps
                write_cow_column_slice(cow_sys.surface.pos, 1, 0, p_minus)
                newton_rows.gradient.fill(0.0)
                kernel_cow_assemble_to_rows(0, newton_rows, cow_sys.dynamic, hp_pos, hp_normal, cow_sys)
                gm = qd_to_numpy(newton_rows.gradient, copy=True)[: 3 * n_fem]
                fd_hp_H[:, 3 * v + axis] = (gp - gm) / (2.0 * eps)
        assert_allclose(hp_H, fd_hp_H, tol=1e-5)
        write_cow_column_slice(cow_sys.surface.pos, 0, 0, box_pos_curr)
        write_cow_column_slice(cow_sys.surface.pos, 1, 0, cloth_pos_curr)

        # 4) Directional CCD and Screw-path CCD parity (< 1e-11)
        disp_cloth = np.tile(np.array([0.0, 0.0, -0.025], dtype=gs.np_float), (n_fem, 1))
        disp_box_straight = np.tile(np.array([0.0, 0.0, -0.02], dtype=gs.np_float), (n_box, 1))
        ref_sys.contact_state.vertices.displacement.from_numpy(
            np.concatenate((disp_cloth, disp_box_straight))[:, None, :]
        )
        ref_sys.screw_paths.pivot.fill(0.0)
        ref_sys.screw_paths.pivot_displacement.fill(0.0)
        ref_sys.screw_paths.rotation.fill(0.0)
        write_cow_column_slice(cow_sys.surface.displacement, 1, 0, disp_cloth)
        write_cow_column_slice(cow_sys.surface.displacement, 0, 0, disp_box_straight)
        write_cow_column_slice(cow_sys.surface.screw_pivot, 0, 0, np.zeros((n_box, 3), dtype=gs.np_float))
        write_cow_column_slice(cow_sys.surface.screw_pivot_disp, 0, 0, np.zeros((n_box, 3), dtype=gs.np_float))
        write_cow_column_slice(cow_sys.surface.screw_rotation, 0, 0, np.zeros((n_box, 3), dtype=gs.np_float))

        alpha_ref = qd.tensor(gs.qd_float, shape=(1,), backend=qd.Backend.NDARRAY)
        alpha_cow = qd.tensor(gs.qd_float, shape=(1,), backend=qd.Backend.NDARRAY)
        alpha_ref.fill(1.0)
        alpha_cow.fill(1.0)
        _run_ref_search_with_growth(is_swept=True)
        qt_cfg, qg_cfg = ref_sys.broad_phase.take_query_configs()
        status.fill(0)
        _kernel_ref_ccd(ref_sys.dynamic, status, envs_mask, alpha_ref, ref_sys, qt_cfg, qg_cfg)
        run_cow_search_with_growth(cow_sys, is_swept=True)
        kernel_cow_filter_step(cow_sys.dynamic, hp_pos, hp_normal, envs_mask, alpha_cow, cow_sys)
        a_ref_dir = float(qd_to_numpy(alpha_ref)[0])
        a_cow_dir = float(qd_to_numpy(alpha_cow)[0])
        assert 0.0 < a_ref_dir < 1.0
        assert_allclose(a_cow_dir, a_ref_dir, tol=1e-11)

        # 4b) Screw-path CCD
        disp_cloth_zero = np.zeros((n_fem, 3), dtype=gs.np_float)
        pivot = np.array([0.01, 0.01, 0.041], dtype=gs.np_float)
        pivot_disp = np.array([0.0, 0.0, -0.025], dtype=gs.np_float)
        rot_vec = np.array([0.4, -0.25, 0.1], dtype=gs.np_float)
        theta = np.linalg.norm(rot_vec)
        axis = rot_vec / theta
        rel = box_pos_curr - pivot
        rel_rot = (
            rel * np.cos(theta)
            + np.cross(axis, rel) * np.sin(theta)
            + np.outer(rel @ axis, axis) * (1.0 - np.cos(theta))
        )
        disp_box_screw = (pivot + pivot_disp + rel_rot) - box_pos_curr

        ref_sys.contact_state.vertices.displacement.from_numpy(
            np.concatenate((disp_cloth_zero, disp_box_screw))[:, None, :]
        )
        ref_piv = np.concatenate((np.zeros((n_fem, 3)), np.tile(pivot, (n_box, 1))))[:, None, :]
        ref_pdisp = np.concatenate((np.zeros((n_fem, 3)), np.tile(pivot_disp, (n_box, 1))))[:, None, :]
        ref_rot = np.concatenate((np.zeros((n_fem, 3)), np.tile(rot_vec, (n_box, 1))))[:, None, :]
        ref_sys.screw_paths.pivot.from_numpy(ref_piv)
        ref_sys.screw_paths.pivot_displacement.from_numpy(ref_pdisp)
        ref_sys.screw_paths.rotation.from_numpy(ref_rot)

        write_cow_column_slice(cow_sys.surface.displacement, 1, 0, disp_cloth_zero)
        write_cow_column_slice(cow_sys.surface.displacement, 0, 0, disp_box_screw)
        write_cow_column_slice(cow_sys.surface.screw_pivot, 0, 0, np.tile(pivot, (n_box, 1)))
        write_cow_column_slice(cow_sys.surface.screw_pivot_disp, 0, 0, np.tile(pivot_disp, (n_box, 1)))
        write_cow_column_slice(cow_sys.surface.screw_rotation, 0, 0, np.tile(rot_vec, (n_box, 1)))

        alpha_ref.fill(1.0)
        alpha_cow.fill(1.0)
        _run_ref_search_with_growth(is_swept=True)
        qt_cfg, qg_cfg = ref_sys.broad_phase.take_query_configs()
        status.fill(0)
        _kernel_ref_ccd(ref_sys.dynamic, status, envs_mask, alpha_ref, ref_sys, qt_cfg, qg_cfg)
        run_cow_search_with_growth(cow_sys, is_swept=True)
        kernel_cow_filter_step(cow_sys.dynamic, hp_pos, hp_normal, envs_mask, alpha_cow, cow_sys)
        a_ref_screw = float(qd_to_numpy(alpha_ref)[0])
        a_cow_screw = float(qd_to_numpy(alpha_cow)[0])
        assert 0.0 < a_ref_screw < 1.0
        assert_allclose(a_cow_screw, a_ref_screw, tol=1e-11)

        # 5) Adaptive kappa growth on tight gap
        write_cow_column_slice(
            cow_sys.surface.kappa_iter_min_gap, 1, 0, np.array([1e-4, 0.5, 0.5, 0.5], dtype=gs.np_float)
        )
        envs_state.is_energy_dirty.fill(False)
        kernel_cow_adapt_parameters(cow_sys.dynamic, envs_state, cow_sys)
        assert bool(qd_to_numpy(envs_state.is_energy_dirty)[0])
        k_after = read_slice_np(cow_sys.surface.kappa_scale, 1, 0)
        assert_allclose(k_after[0], 2.0 * kappa_fem[0], tol=1e-12)
        assert_allclose(k_after[1:], kappa_fem[1:], tol=1e-12)
    finally:
        destroy_newton_rows(newton_rows, retired_rows)
        cow_sys.destroy()
        ref_sys.destroy()


# ------------------------------------------------------------------------------------
# ----------- Test 4: RCC Adhesion lifecycle, single-sided, migration & reset --------
# ------------------------------------------------------------------------------------


def test_cow_adhesion_lifecycle_sticky_and_nonfinite():
    """Verify RCC adhesion beta growth under compression, decay under opening/slip, sticky_mask, and non-finite error."""
    tabular = ContactTabular()
    el_sub = tabular.create("substrate")
    el_tape = tabular.create("tape")
    adhesion = Adhesion(
        Cn=100.0,
        Ct=20.0,
        W=0.05,
        eta=0.5,
        bonding_rate=5.0,
        p0=0.0,
        beta0=0.5,
        rest_gap_ratio=0.5,
        sticky=(0, 0, 1, 0),
    )
    tabular.insert(el_tape, el_sub, friction_rate=0.2, resistance=1e4, adhesion=adhesion)
    ep = tabular.resolve()
    mu = torch.tensor([[p.friction_rate for p in row] for row in ep], dtype=gs.tc_float, device=gs.device)
    res = torch.tensor([[p.resistance for p in row] for row in ep], dtype=gs.tc_float, device=gs.device)

    dt = 0.01
    d_hat = 0.02
    thickness = 1e-3

    sub_mesh = create_grid(size=(0.3, 0.3), n_cells=(1, 1))
    sub_v = sub_mesh.vertices.astype(gs.np_float)
    sub_t = sub_mesh.faces.astype(gs.np_int)
    tape_mesh = create_grid(size=(0.2, 0.2), n_cells=(1, 1))
    tape_v = tape_mesh.vertices.astype(gs.np_float) + np.array([0.0, 0.0, 0.008], dtype=gs.np_float)
    tape_t = tape_mesh.faces.astype(gs.np_int)

    templates = [
        make_region_template(
            sub_v,
            sub_t,
            partition_idx=FEM_PARTITION_IDX,
            thickness=thickness,
            d_hat=d_hat,
            element_idx=el_sub.id,
            body_idx=0,
            tag=0,
        ),
        make_region_template(
            tape_v,
            tape_t,
            partition_idx=FEM_PARTITION_IDX,
            thickness=thickness,
            d_hat=d_hat,
            element_idx=el_tape.id,
            body_idx=1,
            tag=0,
        ),
    ]
    cow = CowContactSystem(
        n_envs=2,
        substep_dt=dt,
        region_templates=templates,
        element_pairs_friction_mu=mu,
        element_pairs_resistance=res,
        adhesion_element_pairs=ep,
    )
    try:
        assert cow.contact_config.has_adhesion
        assert cow.contact_config.has_sticky_normals

        cow.stage_commit(
            {
                (1, 0): make_identity_transform(tape_v, tape_t),
                (1, 1): make_identity_transform(tape_v, tape_t),
            }
        )
        cow.commit_staged()

        tape_v_flipped = tape_v.copy()
        tape_v_flipped[:, 0] = -tape_v_flipped[:, 0]
        write_cow_column_slice(cow.surface.pos, 1, 1, tape_v_flipped)
        write_cow_column_slice(cow.surface.pos_lagged, 1, 1, tape_v_flipped)

        run_cow_search_with_growth(cow, is_swept=False)
        cow.ensure_lagged_capacity()
        errno = qd.tensor(gs.qd_int, shape=(2,), backend=qd.Backend.NDARRAY)
        errno.fill(0)
        kernel_cow_init_solve(cow.dynamic, cow.dummy_halfplanes_pos, cow.dummy_halfplanes_normal, errno, cow)
        assert (qd_to_numpy(errno) == 0).all()

        n0 = read_slice_np(cow.surface.normal, 1, 0)
        n1 = read_slice_np(cow.surface.normal, 1, 1)
        assert_allclose(n0, np.tile([0.0, 0.0, 1.0], (len(tape_v), 1)), tol=1e-12)
        assert_allclose(n1, np.tile([0.0, 0.0, -1.0], (len(tape_v), 1)), tol=1e-12)

        n_fpt = int(qd_to_numpy(cow.lagged_pairs.n_pairs)[0])
        lag_pt = qd_to_numpy(cow.lagged_pairs.pt_idx)[:n_fpt]
        lag_beta = qd_to_numpy(cow.lagged_pairs.pt_beta)[:n_fpt]
        env0_tape_to_sub = (lag_pt[:, 0] == 0) & (lag_pt[:, 1] == 1) & (lag_pt[:, 3] == 0)
        env1_tape_to_sub = (lag_pt[:, 0] == 1) & (lag_pt[:, 1] == 1) & (lag_pt[:, 3] == 0)
        assert env0_tape_to_sub.any() and env1_tape_to_sub.any()
        assert_allclose(lag_beta[env0_tape_to_sub], 0.5, tol=1e-12)
        assert_allclose(lag_beta[env1_tape_to_sub], 0.0, tol=1e-12)

        # 1) Compression step on env 0 -> beta grows
        tape_v_compress = tape_v.copy()
        tape_v_compress[:, 2] = 0.005
        write_cow_column_slice(cow.surface.pos, 1, 0, tape_v_compress)
        envs_state = NewtonEnvsState(sizes={ENVS: 2})
        envs_state.is_active.fill(True)
        kernel_cow_evolve(cow.dynamic, envs_state, errno, cow)
        while cow.adhesion_model.grow():
            kernel_cow_evolve(cow.dynamic, envs_state, errno, cow)
        assert (qd_to_numpy(errno) == 0).all()

        ka, kb, betas, _ = cow.adhesion_model.read_live_entries()
        assert ka.device == gs.device and betas.device == gs.device
        envs_a, rp_a, _, rt_a, _ = unpack_cow_adhesion_keys(ka, kb)
        grown_betas = betas[(envs_a == 0) & (rp_a == 1) & (rt_a == 0)].cpu().numpy()
        assert len(grown_betas) > 0 and (grown_betas > 0.5).all()
        nonsticky_betas = betas[(envs_a == 1) & (rp_a == 1) & (rt_a == 0)].cpu().numpy()
        assert (nonsticky_betas == 0.0).all()

        # 2) Opening + slip step on env 0 -> beta decays
        write_cow_column_slice(cow.surface.pos, 1, 0, tape_v)
        write_cow_column_slice(cow.surface.pos_lagged, 1, 0, tape_v)
        run_cow_search_with_growth(cow, is_swept=False)
        kernel_cow_init_solve(cow.dynamic, cow.dummy_halfplanes_pos, cow.dummy_halfplanes_normal, errno, cow)
        tape_v_peel = tape_v + np.array([0.02, 0.0, 0.017], dtype=gs.np_float)
        write_cow_column_slice(cow.surface.pos, 1, 0, tape_v_peel)
        kernel_cow_evolve(cow.dynamic, envs_state, errno, cow)
        assert (qd_to_numpy(errno) == 0).all()

        ka2, kb2, betas2, _ = cow.adhesion_model.read_live_entries()
        envs_a2, rp_a2, _, rt_a2, _ = unpack_cow_adhesion_keys(ka2, kb2)
        decayed_betas = betas2[(envs_a2 == 0) & (rp_a2 == 1) & (rt_a2 == 0)].cpu().numpy()
        assert (decayed_betas < grown_betas.min()).all()

        # 3) Non-finite adhesion rate triggers NON_FINITE_ADHESION_INTENSITY
        relax_t = qd_to_torch(cow.adhesion_model.adhesion_info.element_pairs.relaxation).clone()
        relax_t[el_tape.id, el_sub.id] = 0.0
        qd_from_torch(cow.adhesion_model.adhesion_info.element_pairs.relaxation, relax_t)
        write_cow_column_slice(cow.surface.pos, 1, 0, tape_v_peel)
        write_cow_column_slice(cow.surface.pos_lagged, 1, 0, tape_v)
        errno.fill(0)
        kernel_cow_evolve(cow.dynamic, envs_state, errno, cow)
        assert int(qd_to_numpy(errno)[0]) & int(NEWTON_ERROR_CODE.NON_FINITE_ADHESION_INTENSITY)
        assert int(qd_to_numpy(errno)[1]) == 0
    finally:
        cow.destroy()


def test_cow_adhesion_seed_migration_rollback_and_reset():
    """Verify Clean->Mutated seeding, split/cut/delete beta migration, duplicate max reduction, rollback, and reset."""
    tabular = ContactTabular()
    adhesion = Adhesion(Cn=50.0, Ct=10.0, W=0.1, eta=1.0, bonding_rate=1.0, beta0=0.4, rest_gap_ratio=0.5)
    tabular.default_model(friction_rate=0.1, resistance=1e4, adhesion=adhesion)
    ep = tabular.resolve()

    n_envs = 3
    sub_mesh = create_grid(size=(0.5, 0.5), n_cells=(1, 1))
    sub_v, sub_t = sub_mesh.vertices.astype(gs.np_float), sub_mesh.faces.astype(gs.np_int)
    cloth_mesh = create_grid(size=(0.4, 0.2), n_cells=(2, 1))
    cloth_v = cloth_mesh.vertices.astype(gs.np_float) + np.array([0.0, 0.0, 0.01], dtype=gs.np_float)
    cloth_t = cloth_mesh.faces.astype(gs.np_int)

    n_global_v = len(sub_v) + len(cloth_v)
    n_global_t = len(sub_t) + len(cloth_t)
    reg_of_v = torch.tensor([0] * len(sub_v) + [1] * len(cloth_v), dtype=torch.int64, device=gs.device)
    loc_of_v = torch.tensor(list(range(len(sub_v))) + list(range(len(cloth_v))), dtype=torch.int64, device=gs.device)
    reg_of_t = torch.tensor([0] * len(sub_t) + [1] * len(cloth_t), dtype=torch.int64, device=gs.device)
    loc_of_t = torch.tensor(list(range(len(sub_t))) + list(range(len(cloth_t))), dtype=torch.int64, device=gs.device)

    clean_model = RCCAdhesiveContactModel(n_envs, n_global_v, n_global_t, ep)
    cow_model = CowAdhesionModel(n_envs, ep, init_capacity=8)
    try:
        from gs_ipc.coupler.contact_model import kernel_rehash_adhesion_slots

        clean_entries = [
            (1, len(sub_v) + 2, 0, 0.77, 50),
            (1, len(sub_v) + 4, 1, 0.66, 45),
            (1, 0, len(sub_t) + 1, 0.88, 40),
            (1, 1, len(sub_t) + 2, 0.55, 35),
            (2, len(sub_v) + 0, 0, 0.91, 60),
        ]
        stride = n_global_v * n_global_t
        c_keys = torch.tensor(
            [e * stride + gv * n_global_t + gt for e, gv, gt, _, _ in clean_entries],
            dtype=torch.int64,
            device=gs.device,
        )
        c_betas = torch.tensor([b for _, _, _, b, _ in clean_entries], dtype=gs.tc_float, device=gs.device)
        c_ttls = torch.tensor([t for _, _, _, _, t in clean_entries], dtype=gs.tc_int, device=gs.device)
        kernel_rehash_adhesion_slots(c_keys, c_betas, c_ttls, clean_model.adhesion_slots, clean_model.adhesion_status)

        n_seeded = cow_model.seed_from_clean_table(
            [1, 2], clean_model.adhesion_slots, clean_model.adhesion_info, reg_of_v, loc_of_v, reg_of_t, loc_of_t
        )
        assert n_seeded == 5

        def entries_dict(model: CowAdhesionModel):
            ka, kb, b, ttl = model.read_live_entries()
            e, rp, vp, rt, lt = unpack_cow_adhesion_keys(ka, kb)
            e_l, rp_l, vp_l, rt_l, lt_l = e.tolist(), rp.tolist(), vp.tolist(), rt.tolist(), lt.tolist()
            b_l, ttl_l = b.tolist(), ttl.tolist()
            return {
                (e_l[i], rp_l[i], vp_l[i], rt_l[i], lt_l[i]): (float(b_l[i]), int(ttl_l[i])) for i in range(len(ka))
            }

        before = entries_dict(cow_model)
        assert before == {
            (1, 1, 2, 0, 0): (0.77, 50),
            (1, 1, 4, 0, 1): (0.66, 45),
            (1, 0, 0, 1, 1): (0.88, 40),
            (1, 0, 1, 1, 2): (0.55, 35),
            (2, 1, 0, 0, 0): (0.91, 60),
        }

        # 1) Stage a cut+delete Rev 10 COO transform on (region=1, env=1):
        #    new verts: 0->0, 1->1, 2->2, 3->3, 4->5, 5->(0.6*v2 + 0.4*v4) => dominant_v_parent = [0,1,2,3,5,2] (v4 deleted!)
        #    new tris: t1 split into 3 children (new tris 1,2,3), t2 deleted!
        wv = _make_coo(
            row=[0, 1, 2, 3, 4, 5, 5],
            col=[0, 1, 2, 3, 5, 2, 4],
            val=[1.0, 1.0, 1.0, 1.0, 1.0, 0.6, 0.4],
            n_rows=6,
            n_cols=len(cloth_v),
        )
        wt = _make_coo(
            row=[0, 1, 2, 3, 4],
            col=[0, 1, 1, 1, 3],
            val=[1.0, 1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0, 1.0],
            n_rows=5,
            n_cols=len(cloth_t),
        )
        new_tris = np.array([[0, 2, 3], [0, 3, 1], [2, 5, 3], [5, 4, 3], [1, 5, 4]], dtype=gs.np_int)
        vt = validate_entity_transform(
            _make_shell_transform(wv, wt, new_tris), len(cloth_v), len(cloth_t), _dev_float(cloth_v), _dev_int(cloth_t)
        )

        # Stage and ABORT -> live table bit-identically untouched
        raw_before = (
            qd_to_numpy(cow_model.adhesion_slots.key_a, copy=True),
            qd_to_numpy(cow_model.adhesion_slots.key_b, copy=True),
            qd_to_numpy(cow_model.adhesion_slots.beta, copy=True),
            qd_to_numpy(cow_model.adhesion_slots.ttl, copy=True),
        )
        cow_model.stage_commit_migration({(1, 1): vt})
        cow_model.abort_migration()
        assert_equal(qd_to_numpy(cow_model.adhesion_slots.key_a), raw_before[0])
        assert_equal(qd_to_numpy(cow_model.adhesion_slots.key_b), raw_before[1])
        assert_equal(qd_to_numpy(cow_model.adhesion_slots.beta), raw_before[2])
        assert_equal(qd_to_numpy(cow_model.adhesion_slots.ttl), raw_before[3])

        # Stage and COMMIT
        cow_model.stage_commit_migration({(1, 1): vt})
        cow_model.commit_migration()
        after = entries_dict(cow_model)
        assert after == {
            (1, 1, 2, 0, 0): (0.77, 50),
            (1, 1, 5, 0, 0): (0.77, 50),
            (1, 0, 0, 1, 1): (0.88, 40),
            (1, 0, 0, 1, 2): (0.88, 40),
            (1, 0, 0, 1, 3): (0.88, 40),
            (2, 1, 0, 0, 0): (0.91, 60),
        }

        # 2) Verify dominant-child Cartesian expansion + duplicate (ka, kb) max-beta / max-ttl reduction on gs.device
        # Seed duplicate (env=0, r_p=1, v=2, r_t=1, t=1) entries with differing beta and ttl, then migrate (r=1, env=0)
        # where v=2 expands to {2, 5} and t=1 expands to {1, 2, 3} -> 2 x 3 = 6 expanded keys all carrying max(beta)=0.93, max(ttl)=61!
        dup_ka = pack_cow_adhesion_key_a(
            torch.tensor([0, 0], dtype=torch.int64, device=gs.device),
            torch.tensor([1, 1], dtype=torch.int64, device=gs.device),
            torch.tensor([2, 2], dtype=torch.int64, device=gs.device),
        )
        dup_kb = pack_cow_adhesion_key_b(
            torch.tensor([1, 1], dtype=torch.int64, device=gs.device),
            torch.tensor([1, 1], dtype=torch.int64, device=gs.device),
        )
        dup_beta = torch.tensor([0.35, 0.93], dtype=gs.tc_float, device=gs.device)
        dup_ttl = torch.tensor([61, 14], dtype=gs.tc_int, device=gs.device)
        cow_model.stage_commit_migration({(1, 0): vt}, seed_entries=(dup_ka, dup_kb, dup_beta, dup_ttl))
        cow_model.commit_migration()
        got_dup = entries_dict(cow_model)
        for nv in (2, 5):
            for nt in (1, 2, 3):
                b_val, ttl_val = got_dup[(0, 1, nv, 1, nt)]
                assert_allclose(b_val, 0.93, tol=1e-12)
                assert ttl_val == 61

        # 3) Selective reset_envs([0, 1]) clears envs 0 & 1 only, leaving env 2 untouched
        cow_model.reset_envs([0, 1])
        assert entries_dict(cow_model) == {(2, 1, 0, 0, 0): (0.91, 60)}
    finally:
        clean_model.destroy()
        cow_model.destroy()


# ------------------------------------------------------------------------------------
# --------------------- Test 5: Overflow & dynamic growth replay ---------------------
# ------------------------------------------------------------------------------------


def test_cow_overflow_and_growth_replay():
    """Verify tiny initial BVH/pair/proxy/adhesion capacities overflow cleanly and match full capacities on replay."""
    tabular = ContactTabular()
    adhesion = Adhesion(Cn=30.0, Ct=5.0, W=0.1, eta=1.0, bonding_rate=2.0, beta0=0.6, rest_gap_ratio=0.5)
    tabular.default_model(friction_rate=0.15, resistance=1e4, adhesion=adhesion)
    ep = tabular.resolve()
    mu = torch.tensor([[p.friction_rate for p in row] for row in ep], dtype=gs.tc_float, device=gs.device)
    res = torch.tensor([[p.resistance for p in row] for row in ep], dtype=gs.tc_float, device=gs.device)

    box_v, box_t = make_box_mesh(center=(0.0, 0.0, 0.0), half_extents=(0.2, 0.2, 0.03))
    cloth_mesh = create_grid(size=(0.3, 0.3), n_cells=(2, 2))
    cloth_v = cloth_mesh.vertices.astype(gs.np_float) + np.array([0.0, 0.0, 0.038], dtype=gs.np_float)
    cloth_t = cloth_mesh.faces.astype(gs.np_int)

    templates = [
        make_region_template(
            box_v,
            box_t,
            partition_idx=PROXY_PARTITION_IDX,
            thickness=1e-3,
            d_hat=0.03,
            body_idx=0,
            tag=1,
            is_shell=False,
        ),
        make_region_template(
            cloth_v,
            cloth_t,
            partition_idx=FEM_PARTITION_IDX,
            thickness=1e-3,
            d_hat=0.03,
            body_idx=1,
            tag=0,
            is_shell=True,
        ),
    ]

    cow_tiny = CowContactSystem(
        n_envs=1,
        substep_dt=1e-2,
        region_templates=templates,
        element_pairs_friction_mu=mu,
        element_pairs_resistance=res,
        adhesion_element_pairs=ep,
        init_pair_capacity=1,
        init_bvh_hits_capacity=1,
        init_proxy_blocks_capacity=1,
        init_adhesion_capacity=2,
    )
    cow_large = CowContactSystem(
        n_envs=1,
        substep_dt=1e-2,
        region_templates=templates,
        element_pairs_friction_mu=mu,
        element_pairs_resistance=res,
        adhesion_element_pairs=ep,
        init_pair_capacity=2048,
        init_bvh_hits_capacity=4096,
        init_proxy_blocks_capacity=4096,
        init_adhesion_capacity=256,
    )
    rows_tiny, rows_large = None, None
    ret_tiny, ret_large = [], []
    try:
        vt = make_identity_transform(cloth_v, cloth_t)
        for sys in (cow_tiny, cow_large):
            sys.stage_commit({(1, 0): vt})
            sys.commit_staged()
            write_cow_column_slice(sys.surface.dof_idx, 1, 0, np.arange(len(cloth_v), dtype=gs.np_int) * 3)

        replays_tiny = run_cow_search_with_growth(cow_tiny, is_swept=False)
        replays_large = run_cow_search_with_growth(cow_large, is_swept=False)
        assert replays_tiny >= 1
        assert replays_large == 0

        pt_t, ee_t = read_cow_pairs(cow_tiny)
        pt_l, ee_l = read_cow_pairs(cow_large)
        assert Counter(pt_t) == Counter(pt_l)
        assert Counter(ee_t) == Counter(ee_l)
        assert len(pt_t) > 5

        errno_t = qd.tensor(gs.qd_int, shape=(1,), backend=qd.Backend.NDARRAY)
        errno_l = qd.tensor(gs.qd_int, shape=(1,), backend=qd.Backend.NDARRAY)
        errno_t.fill(0)
        errno_l.fill(0)
        cow_tiny.ensure_lagged_capacity()
        cow_large.ensure_lagged_capacity()
        kernel_cow_init_solve(
            cow_tiny.dynamic, cow_tiny.dummy_halfplanes_pos, cow_tiny.dummy_halfplanes_normal, errno_t, cow_tiny
        )
        kernel_cow_init_solve(
            cow_large.dynamic, cow_large.dummy_halfplanes_pos, cow_large.dummy_halfplanes_normal, errno_l, cow_large
        )

        rows_tiny = grow_newton_rows(3 * len(cloth_v), 4096, 1, 0, None, ret_tiny)
        rows_large = grow_newton_rows(3 * len(cloth_v), 4096, 1, 0, None, ret_large)
        rows_tiny.gradient.fill(0.0)
        rows_large.gradient.fill(0.0)

        kernel_cow_assemble_to_rows(
            0, rows_tiny, cow_tiny.dynamic, cow_tiny.dummy_halfplanes_pos, cow_tiny.dummy_halfplanes_normal, cow_tiny
        )
        assert cow_tiny.grow_proxy_blocks(), "Expected proxy_blocks to overflow from capacity=1"
        rows_tiny.gradient.fill(0.0)
        kernel_cow_assemble_to_rows(
            0, rows_tiny, cow_tiny.dynamic, cow_tiny.dummy_halfplanes_pos, cow_tiny.dummy_halfplanes_normal, cow_tiny
        )
        assert not cow_tiny.grow_proxy_blocks()

        kernel_cow_assemble_to_rows(
            0,
            rows_large,
            cow_large.dynamic,
            cow_large.dummy_halfplanes_pos,
            cow_large.dummy_halfplanes_normal,
            cow_large,
        )
        assert int(qd_to_numpy(cow_tiny.proxy_blocks.n_blocks)) == int(qd_to_numpy(cow_large.proxy_blocks.n_blocks))
        assert_allclose(
            qd_to_numpy(rows_tiny.gradient)[: 3 * len(cloth_v)],
            qd_to_numpy(rows_large.gradient)[: 3 * len(cloth_v)],
            tol=1e-11,
        )

        envs_state = NewtonEnvsState(sizes={ENVS: 1})
        envs_state.is_active.fill(True)
        adh_grows = 0
        kernel_cow_evolve(cow_tiny.dynamic, envs_state, errno_t, cow_tiny)
        while cow_tiny.adhesion_model.grow():
            adh_grows += 1
            assert adh_grows < 16
            kernel_cow_evolve(cow_tiny.dynamic, envs_state, errno_t, cow_tiny)
        assert adh_grows >= 1

        kernel_cow_evolve(cow_large.dynamic, envs_state, errno_l, cow_large)
        assert not cow_large.adhesion_model.grow()

        ka_t, kb_t, b_t, ttl_t = cow_tiny.adhesion_model.read_live_entries()
        ka_l, kb_l, b_l, ttl_l = cow_large.adhesion_model.read_live_entries()
        map_t = {
            (k_a, k_b): (float(b), int(t))
            for k_a, k_b, b, t in zip(ka_t.tolist(), kb_t.tolist(), b_t.tolist(), ttl_t.tolist())
        }
        map_l = {
            (k_a, k_b): (float(b), int(t))
            for k_a, k_b, b, t in zip(ka_l.tolist(), kb_l.tolist(), b_l.tolist(), ttl_l.tolist())
        }
        assert map_t.keys() == map_l.keys() and len(map_t) > 4
        for k in map_t:
            assert_allclose(map_t[k][0], map_l[k][0], tol=1e-12)
            assert map_t[k][1] == map_l[k][1]
    finally:
        destroy_newton_rows(rows_tiny, ret_tiny)
        destroy_newton_rows(rows_large, ret_large)
        cow_tiny.destroy()
        cow_large.destroy()


def test_cow_contact_system_stage_abort_kappa_gaps_and_reset():
    """Verify Clean->Mutated & Mutated->Mutated kappa_frame_min_gap/iter_min_gap preservation, zero-alloc commit, and reset."""
    from gs_ipc.coupler.contact_model import kernel_rehash_adhesion_slots

    tabular = ContactTabular()
    adhesion = Adhesion(Cn=40.0, Ct=5.0, W=0.1, eta=1.0, bonding_rate=1.0, beta0=0.3, rest_gap_ratio=0.5)
    tabular.default_model(friction_rate=0.1, resistance=1e4, adhesion=adhesion)
    ep = tabular.resolve()
    mu = torch.tensor([[p.friction_rate for p in row] for row in ep], dtype=gs.tc_float, device=gs.device)
    res = torch.tensor([[p.resistance for p in row] for row in ep], dtype=gs.tc_float, device=gs.device)

    n_envs = 3
    sub_mesh = create_grid(size=(0.5, 0.5), n_cells=(1, 1))
    sub_v, sub_t = sub_mesh.vertices.astype(gs.np_float), sub_mesh.faces.astype(gs.np_int)
    cloth_mesh = create_grid(size=(0.4, 0.2), n_cells=(2, 1))
    cloth_v = cloth_mesh.vertices.astype(gs.np_float) + np.array([0.0, 0.0, 0.01], dtype=gs.np_float)
    cloth_t = cloth_mesh.faces.astype(gs.np_int)

    templates = [
        make_region_template(
            sub_v, sub_t, partition_idx=FEM_PARTITION_IDX, thickness=1e-3, d_hat=0.02, body_idx=0, tag=0
        ),
        make_region_template(
            cloth_v, cloth_t, partition_idx=FEM_PARTITION_IDX, thickness=1e-3, d_hat=0.02, body_idx=1, tag=0
        ),
    ]
    n_global_v = len(sub_v) + len(cloth_v)
    n_global_t = len(sub_t) + len(cloth_t)
    clean_adh = RCCAdhesiveContactModel(n_envs, n_global_v, n_global_t, ep)
    cow = CowContactSystem(
        n_envs=n_envs,
        substep_dt=1e-2,
        region_templates=templates,
        element_pairs_friction_mu=mu,
        element_pairs_resistance=res,
        adhesion_element_pairs=ep,
    )
    try:
        stride = n_global_v * n_global_t
        c_keys = torch.tensor(
            [1 * stride + (len(sub_v) + 2) * n_global_t + 0, 2 * stride + (len(sub_v) + 0) * n_global_t + 0],
            dtype=torch.int64,
            device=gs.device,
        )
        c_betas = torch.tensor([0.82, 0.71], dtype=gs.tc_float, device=gs.device)
        c_ttls = torch.tensor([50, 48], dtype=gs.tc_int, device=gs.device)
        kernel_rehash_adhesion_slots(c_keys, c_betas, c_ttls, clean_adh.adhesion_slots, clean_adh.adhesion_status)

        sub_fg_1 = np.array([0.05, 0.06, 0.07, 0.08], dtype=gs.np_float)
        sub_ig_1 = np.array([0.15, 0.16, 0.17, 0.18], dtype=gs.np_float)
        cloth_fg_1 = np.array([0.11, 0.22, 0.33, 0.44, 0.55, 0.66], dtype=gs.np_float)
        cloth_ig_1 = np.array([0.21, 0.32, 0.43, 0.54, 0.65, 0.76], dtype=gs.np_float)

        clean_state = {
            (0, 1): {
                "pos": _dev_float(sub_v),
                "kappa_scale": torch.full((len(sub_v),), 1.5, dtype=gs.tc_float, device=gs.device),
                "kappa_calm": torch.tensor([1, 2, 3, 4], dtype=gs.tc_int, device=gs.device),
                "kappa_frame_min_gap": _dev_float(sub_fg_1),
                "kappa_iter_min_gap": _dev_float(sub_ig_1),
            },
            (1, 1): {
                "pos": _dev_float(cloth_v + np.array([0.0, 0.0, 0.004])),
                "kappa_scale": _dev_float([1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
                "kappa_calm": _dev_int([10, 20, 30, 40, 50, 60]),
                "kappa_frame_min_gap": _dev_float(cloth_fg_1),
                "kappa_iter_min_gap": _dev_float(cloth_ig_1),
            },
            (0, 2): {
                "pos": _dev_float(sub_v),
                "kappa_scale": torch.full((len(sub_v),), 1.2, dtype=gs.tc_float, device=gs.device),
            },
            (1, 2): {
                "pos": _dev_float(cloth_v + np.array([0.0, 0.0, 0.006])),
                "kappa_scale": torch.full((len(cloth_v),), 2.5, dtype=gs.tc_float, device=gs.device),
            },
        }
        transforms = {
            (1, 1): make_cut_transform(cloth_v, cloth_t),
            (1, 2): make_split_transform(cloth_v, cloth_t),
        }

        # Stage and ABORT: live state must stay completely clean and empty
        cow.stage_commit(
            transforms,
            clean_contact_state=clean_state,
            clean_adhesion_slots=clean_adh.adhesion_slots,
            clean_adhesion_info=clean_adh.adhesion_info,
        )
        cow.abort_staged()
        assert not bool(cow.env_is_mutated.any().item())
        assert cow.adhesion_model.read_live_entries()[0].numel() == 0
        assert cow.mutated_verts_schedule.total_items == 0

        # Stage and COMMIT with TorchDispatchMode verifying zero allocating torch ops during commit_staged()!
        cow.stage_commit(
            transforms,
            clean_contact_state=clean_state,
            clean_adhesion_slots=clean_adh.adhesion_slots,
            clean_adhesion_info=clean_adh.adhesion_info,
        )

        # Warm Quadrants torch-view bindings once on live tensors before asserting zero-alloc commit on second commit
        cow.commit_staged()

        assert not bool(cow.env_is_mutated[0].item())
        assert bool(cow.env_is_mutated[1].item()) and bool(cow.env_is_mutated[2].item())

        # R2-3: Verify kappa_scale, kappa_calm, kappa_frame_min_gap, kappa_iter_min_gap preserved on BOTH untouched (r=0)
        # and dirty (r=1) slots in env 1!
        assert_allclose(read_slice_np(cow.surface.kappa_frame_min_gap, 0, 1), sub_fg_1, tol=1e-12)
        assert_allclose(read_slice_np(cow.surface.kappa_iter_min_gap, 0, 1), sub_ig_1, tol=1e-12)
        assert_allclose(
            read_slice_np(cow.surface.kappa_scale, 1, 1), [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 3.0, 4.0], tol=1e-12
        )
        assert_equal(read_slice_np(cow.surface.kappa_calm, 1, 1), [10, 20, 30, 40, 50, 60, 30, 40])
        assert_allclose(
            read_slice_np(cow.surface.kappa_frame_min_gap, 1, 1),
            [0.11, 0.22, 0.33, 0.44, 0.55, 0.66, 0.33, 0.44],
            tol=1e-12,
        )
        assert_allclose(
            read_slice_np(cow.surface.kappa_iter_min_gap, 1, 1),
            [0.21, 0.32, 0.43, 0.54, 0.65, 0.76, 0.43, 0.54],
            tol=1e-12,
        )

        # Mutated -> Mutated transition on env 1 preserving kappa_frame_min_gap & kappa_iter_min_gap AND zero-alloc commit!
        cut_pos = read_slice_np(cow.surface.pos, 1, 1)
        cut_tris = read_slice_np(cow.surface.tri_verts_idx, 1, 1)
        id_cut = make_identity_transform(cut_pos, cut_tris)
        cow.stage_commit({(1, 1): id_cut})

        alloc_ops: list[str] = []
        allowed_non_alloc = {"aten.copy_.default", "aten.slice.Tensor", "aten.view.default", "aten.as_strided.default"}

        class _ZeroAllocGuard(TorchDispatchMode):
            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                name = str(func)
                if name not in allowed_non_alloc:
                    alloc_ops.append(name)
                return func(*args, **(kwargs or {}))

        with _ZeroAllocGuard():
            cow.commit_staged()
        assert alloc_ops == [], f"Unexpected allocating torch ops in commit_staged(): {alloc_ops}"
        assert_allclose(
            read_slice_np(cow.surface.kappa_frame_min_gap, 1, 1),
            [0.11, 0.22, 0.33, 0.44, 0.55, 0.66, 0.33, 0.44],
            tol=1e-12,
        )
        assert_allclose(
            read_slice_np(cow.surface.kappa_iter_min_gap, 1, 1),
            [0.21, 0.32, 0.43, 0.54, 0.65, 0.76, 0.43, 0.54],
            tol=1e-12,
        )

        ka, kb, betas, ttls = cow.adhesion_model.read_live_entries()
        e, rp, vp, rt, lt = unpack_cow_adhesion_keys(ka, kb)
        got = {
            (e_i, rp_i, vp_i, rt_i, lt_i): (float(b_i), int(t_i))
            for e_i, rp_i, vp_i, rt_i, lt_i, b_i, t_i in zip(
                e.tolist(), rp.tolist(), vp.tolist(), rt.tolist(), lt.tolist(), betas.tolist(), ttls.tolist()
            )
        }
        assert got == {
            (1, 1, 2, 0, 0): (0.82, 50),
            (1, 1, 6, 0, 0): (0.82, 50),
            (2, 1, 0, 0, 0): (0.71, 48),
            (2, 1, 6, 0, 0): (0.71, 48),
        }

        # Selective reset_envs([1]) reverts env 1 to clean while leaving env 2 intact
        cow.reset_envs([1])
        assert not bool(cow.env_is_mutated[1].item()) and bool(cow.env_is_mutated[2].item())
        assert cow.surface.pos.read_slice(1, 1).shape[0] == 0
        assert cow.surface.pos.read_slice(1, 2).shape[0] == 7
        ka2, kb2, betas2, ttls2 = cow.adhesion_model.read_live_entries()
        e2, rp2, vp2, rt2, lt2 = unpack_cow_adhesion_keys(ka2, kb2)
        got2 = {
            (e_i, rp_i, vp_i, rt_i, lt_i): (float(b_i), int(t_i))
            for e_i, rp_i, vp_i, rt_i, lt_i, b_i, t_i in zip(
                e2.tolist(), rp2.tolist(), vp2.tolist(), rt2.tolist(), lt2.tolist(), betas2.tolist(), ttls2.tolist()
            )
        }
        assert got2 == {
            (2, 1, 0, 0, 0): (0.71, 48),
            (2, 1, 6, 0, 0): (0.71, 48),
        }
    finally:
        clean_adh.destroy()
        cow.destroy()


def test_cow_adhesion_key_bit_budget_and_hash_collision():
    """F-10 & F-11: bit-budget validation and atomic key_b collision safety."""
    with pytest.raises(ValueError):
        pack_cow_adhesion_key_a(MAX_ADHESION_ENVS, 0, 0)
    with pytest.raises(ValueError):
        pack_cow_adhesion_key_a(0, MAX_ADHESION_REGIONS, 0)
    with pytest.raises(ValueError):
        pack_cow_adhesion_key_a(0, 0, MAX_ADHESION_LOCAL_VERTS)
    with pytest.raises(ValueError):
        pack_cow_adhesion_key_a(-1, 0, 0)
    with pytest.raises(ValueError):
        pack_cow_adhesion_key_b(MAX_ADHESION_TRI_REGIONS, 0)
    with pytest.raises(ValueError):
        pack_cow_adhesion_key_b(0, MAX_ADHESION_LOCAL_TRIS)
    with pytest.raises(ValueError):
        pack_cow_adhesion_key_b(-1, 0)

    tabular = ContactTabular()
    a, b = tabular.create("a"), tabular.create("b")
    tabular.insert(a, b, friction_rate=0.1, resistance=1e4, adhesion=Adhesion(Cn=1.0, Ct=1.0, W=0.5, eta=10.0))
    ep = tabular.resolve()

    with pytest.raises(ValueError):
        CowAdhesionModel(n_envs=MAX_ADHESION_ENVS + 1, element_pairs=ep)

    model = CowAdhesionModel(n_envs=1, element_pairs=ep, init_capacity=8)
    try:
        ka = torch.stack((pack_cow_adhesion_key_a(0, 0, 0), pack_cow_adhesion_key_a(0, 0, 0)))
        kb = torch.stack((pack_cow_adhesion_key_b(1, 0), pack_cow_adhesion_key_b(1, 1)))
        betas = torch.tensor([0.4, 0.8], dtype=gs.tc_float, device=gs.device)
        ttls = torch.tensor([10, 12], dtype=gs.tc_int, device=gs.device)
        kernel_rehash_cow_adhesion_slots(ka, kb, betas, ttls, model.adhesion_slots, model.adhesion_status)
        out_ka, out_kb, out_b, out_t = model.read_live_entries()
        got = {
            (k_a, k_b): (float(b_v), int(t_v))
            for k_a, k_b, b_v, t_v in zip(out_ka.tolist(), out_kb.tolist(), out_b.tolist(), out_t.tolist())
        }
        assert got == {
            (int(ka[0].item()), int(kb[0].item())): (0.4, 10),
            (int(ka[1].item()), int(kb[1].item())): (0.8, 12),
        }
    finally:
        model.destroy()


def test_cow_adhesion_bounded_retires_across_migrations_and_aborts():
    """R2-4 & R3-3: 1800-key stress, 16 alternating commit/abort cycles bounded retires, and grow() staging guard."""
    tabular = ContactTabular()
    a, b = tabular.create("a"), tabular.create("b")
    tabular.insert(a, b, friction_rate=0.1, resistance=1e4, adhesion=Adhesion(Cn=1.0, Ct=1.0, W=0.5, eta=10.0))
    ep = tabular.resolve()

    model = CowAdhesionModel(n_envs=2, element_pairs=ep, init_capacity=8)
    try:
        n_entries = 1800
        v_idx = torch.arange(n_entries, dtype=torch.int64, device=gs.device)
        seed_ka = pack_cow_adhesion_key_a(
            torch.zeros(n_entries, dtype=torch.int64, device=gs.device),
            torch.ones(n_entries, dtype=torch.int64, device=gs.device),
            v_idx,
        )
        seed_kb = pack_cow_adhesion_key_b(torch.zeros(n_entries, dtype=torch.int64, device=gs.device), v_idx % 32)
        seed_beta = torch.linspace(0.1, 0.9, n_entries, dtype=gs.tc_float, device=gs.device)
        seed_ttl = torch.full((n_entries,), 25, dtype=gs.tc_int, device=gs.device)

        model.stage_commit_migration({}, seed_entries=(seed_ka, seed_kb, seed_beta, seed_ttl))
        model.commit_migration()
        assert int(model.read_live_entries()[0].shape[0]) == n_entries

        retired_after_seed = len(model._retired)
        for i in range(16):
            model.stage_commit_migration({})
            if i % 2 == 0:
                model.commit_migration()
            else:
                model.abort_migration()
        assert len(model._retired) == retired_after_seed
        out_ka, _, _, _ = model.read_live_entries()
        assert int(out_ka.shape[0]) == n_entries

        model.stage_commit_migration({})
        assert model.is_migration_staged
        with pytest.raises(AssertionError, match="while a migration is staged"):
            model.grow()
        model.abort_migration()
    finally:
        model.destroy()


# ------------------------------------------------------------------------------------
# ------------- Test 6: GPU Staged ET Intersection Check & OOM Rollback --------------
# ------------------------------------------------------------------------------------


def test_cow_find_staged_intersections_self_cross_proxy_and_abort():
    """Verify pure-device GPU `find_staged_intersections` across self-region, cross-region, and Region 0 rigid proxy."""
    box_v, box_t = make_box_mesh(center=(0.0, 0.0, 0.0), half_extents=(0.2, 0.2, 0.04))
    cloth_mesh = create_grid(size=(0.3, 0.2), n_cells=(2, 1))
    cloth1_v = cloth_mesh.vertices.astype(gs.np_float) + np.array([0.0, 0.0, 0.12], dtype=gs.np_float)
    cloth1_t = cloth_mesh.faces.astype(gs.np_int)
    cloth2_v = cloth_mesh.vertices.astype(gs.np_float) + np.array([0.0, 0.0, 0.25], dtype=gs.np_float)
    cloth2_t = cloth_mesh.faces.astype(gs.np_int)

    templates = [
        make_region_template(
            box_v,
            box_t,
            partition_idx=PROXY_PARTITION_IDX,
            thickness=1e-3,
            d_hat=0.02,
            body_idx=0,
            tag=1,
            is_shell=False,
        ),
        make_region_template(
            cloth1_v, cloth1_t, partition_idx=FEM_PARTITION_IDX, thickness=1e-3, d_hat=0.02, body_idx=1, tag=0
        ),
        make_region_template(
            cloth2_v, cloth2_t, partition_idx=FEM_PARTITION_IDX, thickness=1e-3, d_hat=0.02, body_idx=2, tag=0
        ),
    ]
    cow = CowContactSystem(
        n_envs=2,
        substep_dt=1e-2,
        region_templates=templates,
        element_pairs_friction_mu=torch.full((1, 1), 0.1, dtype=gs.tc_float, device=gs.device),
        element_pairs_resistance=torch.full((1, 1), 1e4, dtype=gs.tc_float, device=gs.device),
    )
    try:
        # Commit an initial separated mutated state in env 0
        cow.stage_commit({(1, 0): make_split_transform(cloth1_v, cloth1_t)})
        assert cow.find_staged_intersections([0]) is None
        cow.commit_staged()

        # Snapshot live BVH spans and live surface positions before staged tests that abort
        live_spans_before = qd_to_numpy(cow.broad_phase.bvh.spans.leaf_count, copy=True)
        live_pos_before = read_slice_np(cow.surface.pos, 1, 0).copy()
        live_max_leaves_before = cow.broad_phase.bvh.max_leaves

        # Case A: Separated staged split in env 1 -> None
        cow.stage_commit({(1, 1): make_split_transform(cloth1_v, cloth1_t)})
        assert cow.find_staged_intersections([1]) is None
        cow.abort_staged()

        # Case B: Cross-region intersection (Region 2 cloth tilted to pierce ONLY Region 1 cloth at z=0.12 in env 1)
        pierce_cloth2 = np.stack((cloth2_v[:, 0], np.zeros_like(cloth2_v[:, 1]), 0.5 * cloth2_v[:, 1] + 0.12), axis=-1)
        clean_cross = {
            (0, 1): {"pos": _dev_float(box_v)},
            (1, 1): {"pos": _dev_float(cloth1_v)},
            (2, 1): {"pos": _dev_float(pierce_cloth2)},
        }
        cow.stage_commit({(2, 1): make_split_transform(cloth2_v, cloth2_t)}, clean_contact_state=clean_cross)
        hit_cross = cow.find_staged_intersections([1])
        assert hit_cross is not None
        env_h, re_h, _ie_h, rt_h, _it_h = hit_cross
        assert env_h == 1 and {re_h, rt_h} == {1, 2}
        cow.abort_staged()

        # Case C: Self-region intersection (Region 1 cloth folded back through itself in env 1!)
        # Grid (2,1) vertices: 0=(-0.15,-0.1), 1=(-0.15,0.1), 2=(0,-0.1), 3=(0,0.1), 4=(0.15,-0.1), 5=(0.15,0.1)
        # Keep left quad (0,1,2,3) in plane z=0.12, and fold vertices 4,5 across z=0.12 so right edge (4,5) pierces left tri (0,2,3)!
        self_fold = cloth1_v.copy()
        self_fold[4] = np.array([-0.05, 0.0, 0.02], dtype=gs.np_float)
        self_fold[5] = np.array([-0.05, 0.0, 0.22], dtype=gs.np_float)
        clean_self = {
            (0, 1): {"pos": _dev_float(box_v)},
            (1, 1): {"pos": _dev_float(self_fold)},
            (2, 1): {"pos": _dev_float(cloth2_v)},
        }
        cow.stage_commit({(1, 1): make_identity_transform(cloth1_v, cloth1_t)}, clean_contact_state=clean_self)
        hit_self = cow.find_staged_intersections([1])
        assert hit_self is not None
        assert hit_self[0] == 1 and hit_self[1] == 1 and hit_self[3] == 1
        cow.abort_staged()

        # Case D: Region 0 moving rigid proxy overlaid from clean_contact_state piercing Region 1 cloth in mutated env 0!
        # Build a minimal clean ContactSystem for the rigid proxy overlay test
        box_surf = make_surface_primitives(
            box_v, box_t, thickness=1e-3, d_hat=0.02, element_idx=0, body_idx=0, tag=1, is_shell=False
        )
        proxy_clean_sys = ContactSystem(
            n_envs=2,
            substep_dt=1e-2,
            n_halfplane_vertices=0,
            surface=box_surf,
            element_pairs_friction_mu=np.full((1, 1), 0.1, dtype=gs.np_float),
            element_pairs_resistance=np.full((1, 1), 1e4, dtype=gs.np_float),
            halfplanes_geom_idx=[],
            halfplanes_element_idx=[],
            dyn_state=None,
            dyn_info=None,
            model=IPCContactModel(),
            options=IPCCouplerOptions(d_hat=0.02),
        )
        try:
            proxy_clean_sys.add_vertex_partition(len(box_v), is_screw_path=True)
            proxy_clean_sys.build(NewtonStages())
            # Move box in env 0 to (+0.18, +0.18, +0.12) so its side/corner walls pierce Region 1 cloth at z = 0.12!
            proxy_pos_all = np.stack((box_v + np.array([0.18, 0.18, 0.12]), box_v), axis=1)
            proxy_clean_sys.contact_state.vertices.pos.from_numpy(proxy_pos_all)

            pos1_0 = read_slice_np(cow.surface.pos, 1, 0)
            tris1_0 = read_slice_np(cow.surface.tri_verts_idx, 1, 0)
            cow.stage_commit({(1, 0): make_identity_transform(pos1_0, tris1_0)})
            # Without proxy overlay, box is still at z = 0 -> separated -> None
            assert cow.find_staged_intersections([0]) is None
            # With proxy overlay from clean_contact_state, box is at z = 0.12 -> pierces Region 1!
            hit_proxy = cow.find_staged_intersections(
                [0],
                clean_contact_state=proxy_clean_sys.contact_state,
                proxy_clean_start=0,
                n_imm_fem_verts=0,
                n_proxy_verts=len(box_v),
            )
            assert hit_proxy is not None
            assert hit_proxy[0] == 0 and {hit_proxy[1], hit_proxy[3]} == {0, 1}
            cow.abort_staged()
        finally:
            proxy_clean_sys.destroy()

        # Verify live broad_phase.bvh & live surface are 100% untouched after all aborted staged checks!
        assert_equal(qd_to_numpy(cow.broad_phase.bvh.spans.leaf_count), live_spans_before)
        assert cow.broad_phase.bvh.max_leaves == live_max_leaves_before
        assert_allclose(read_slice_np(cow.surface.pos, 1, 0), live_pos_before, tol=0.0)
        assert bool(cow.env_is_mutated[0].item()) and not bool(cow.env_is_mutated[1].item())
    finally:
        cow.destroy()


def test_cow_contact_oom_rollback_and_inference_mode_safety():
    """Verify persistent OOM rollback leaves live BVH untouched and torch.inference_mode() safety."""
    cloth_mesh = create_grid(size=(0.3, 0.2), n_cells=(2, 1))
    cloth_v = cloth_mesh.vertices.astype(gs.np_float) + np.array([0.0, 0.0, 0.1], dtype=gs.np_float)
    cloth_t = cloth_mesh.faces.astype(gs.np_int)
    box_v, box_t = make_box_mesh(center=(0.0, 0.0, 0.0), half_extents=(0.15, 0.15, 0.02))

    templates = [
        make_region_template(
            box_v,
            box_t,
            partition_idx=PROXY_PARTITION_IDX,
            thickness=1e-3,
            d_hat=0.02,
            body_idx=0,
            tag=1,
            is_shell=False,
        ),
        make_region_template(
            cloth_v, cloth_t, partition_idx=FEM_PARTITION_IDX, thickness=1e-3, d_hat=0.02, body_idx=1, tag=0
        ),
    ]
    tabular = ContactTabular()
    tabular.default_model(
        friction_rate=0.1,
        resistance=1e4,
        adhesion=Adhesion(Cn=20.0, Ct=5.0, W=0.1, eta=1.0, bonding_rate=1.0, beta0=0.4, rest_gap_ratio=0.5),
    )
    ep = tabular.resolve()

    cow = CowContactSystem(
        n_envs=2,
        substep_dt=1e-2,
        region_templates=templates,
        element_pairs_friction_mu=torch.full((1, 1), 0.1, dtype=gs.tc_float, device=gs.device),
        element_pairs_resistance=torch.full((1, 1), 1e4, dtype=gs.tc_float, device=gs.device),
        adhesion_element_pairs=ep,
    )
    try:
        # 1) Commit env 0 normally
        vt_split = make_split_transform(cloth_v, cloth_t)
        cow.stage_commit({(1, 0): vt_split})
        cow.commit_staged()
        live_spans = qd_to_numpy(cow.broad_phase.bvh.spans.leaf_count, copy=True)
        live_max_leaves = cow.broad_phase.bvh.max_leaves

        # 2) Simulate persistent OOM during stage_commit (failing torch.empty inside broad_phase.stage_layout)
        class _FailBVHStage(TorchDispatchMode):
            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                if str(func) in ("aten.zeros.default", "aten.full.default"):
                    import sys

                    frame = sys._getframe(1)
                    while frame is not None:
                        if frame.f_code.co_name == "_prepare_tree_spans_validated":
                            raise MemoryError("Simulated OOM in BVH span staging")
                        frame = frame.f_back
                return func(*args, **(kwargs or {}))

        with pytest.raises(MemoryError, match="Simulated OOM"):
            with _FailBVHStage():
                cow.stage_commit({(1, 1): vt_split})

        # Live BVH and mutated flags must remain 100% untouched, and retry must succeed!
        assert_equal(qd_to_numpy(cow.broad_phase.bvh.spans.leaf_count), live_spans)
        assert cow.broad_phase.bvh.max_leaves == live_max_leaves
        assert bool(cow.env_is_mutated[0].item()) and not bool(cow.env_is_mutated[1].item())
        assert cow._staged_meta is None

        # 3) Run staging, staged ET check, commit, adhesion migration, and intersection query inside torch.inference_mode()!
        with torch.inference_mode():
            inf_seed_ka = pack_cow_adhesion_key_a(
                torch.tensor([1], dtype=torch.int64, device=gs.device),
                torch.tensor([1], dtype=torch.int64, device=gs.device),
                torch.tensor([0], dtype=torch.int64, device=gs.device),
            )
            inf_seed_kb = pack_cow_adhesion_key_b(
                torch.tensor([0], dtype=torch.int64, device=gs.device),
                torch.tensor([0], dtype=torch.int64, device=gs.device),
            )
            inf_beta = torch.tensor([0.65], dtype=gs.tc_float, device=gs.device)
            inf_ttl = torch.tensor([30], dtype=gs.tc_int, device=gs.device)
            cow.adhesion_model.stage_commit_migration({}, seed_entries=(inf_seed_ka, inf_seed_kb, inf_beta, inf_ttl))
            cow.adhesion_model.commit_migration()

            cow.stage_commit({(1, 1): vt_split})
            assert cow.find_staged_intersections(torch.tensor([1], dtype=gs.tc_int, device=gs.device)) is None
            cow.commit_staged()
            inter_inf = cow.find_intersections_mutated()
            assert inter_inf.shape == (0, 5)

        # Outside inference_mode(): no cached tensor may be an inference tensor, and normal-mode ops must succeed!
        assert not cow.env_is_mutated.is_inference()
        assert not cow.n_verts.is_inference()
        assert not cow.n_tris.is_inference()
        assert not cow.n_edges.is_inference()
        ka, kb, b, ttl = cow.adhesion_model.read_live_entries()
        assert not ka.is_inference() and not kb.is_inference() and not b.is_inference() and not ttl.is_inference()
        assert int(ka.shape[0]) == 2  # v=0 and centroid v=6 both inherited (0.65, 30)

        # Normal-mode follow-up commit, staged check, and partial reset must all succeed cleanly
        pos1_1 = read_slice_np(cow.surface.pos, 1, 1)
        tris1_1 = read_slice_np(cow.surface.tri_verts_idx, 1, 1)
        cow.stage_commit({(1, 1): make_identity_transform(pos1_1, tris1_1)})
        assert cow.find_staged_intersections([1]) is None
        cow.commit_staged()
        cow.reset_envs([1])
        assert not bool(cow.env_is_mutated[1].item()) and bool(cow.env_is_mutated[0].item())
    finally:
        cow.destroy()
