#!/usr/bin/env python3
"""09_weyl_hodge_scale_eval.py
Card A: Discrete Weyl-Riemann 3-Component Hodge Decomposition + Adaptive Ground-Wheel Gauge
for GT-Free, Zero-Fusion Single-SLAM Scale & Rotation Consistency Diagnosis.

Theory:
  Given a single SLAM's multi-scale overlapping submap cover U = {U_0..U_{M-1}, B_0..}:
  - 0-simplices V: submaps & multi-scale bridges
  - 1-simplices E: overlapping pairs (i,j) with antisymmetric log-scale 1-cochain
        omega_ij = 0.5 * log(s_{i->j} / s_{j->i})   (Discrete Weyl Scale Connection)
        R_ij in SO(3)                                (Discrete Riemann Rotation Connection)
  - 2-simplices F: ONLY triples (i,j,k) with genuine triple overlap U_i ∩ U_j ∩ U_k != empty
        (Physical revisit loops remain unfilled holes -> beta_1 > 0!)

  Exact Weighted 3-Component Hodge Decomposition:
        omega = delta_0 phi* (Exact / Gauge)
              + delta_1^T psi* (Curl / Local Weyl Scale Curvature F = delta_1 omega)
              + h* (Harmonic H^1 / Global Weyl Loop Holonomy)

  Plus Adaptive Physical-Gauge Wheel Extension (Virtual Ground Node G):
        Detects open-loop systematic scale drift beta (%/submap) on flat floors while
        automatically attenuating edge weights w_{G,k} -> 0 on stairs/escalators!

Usage:
  # Run mathematical & synthetic 5-scenario self-test:
  python3 scripts/09_weyl_hodge_scale_eval.py --self-test --out-dir ./weyl_selftest

  # Run on real submap cover directory (JSON spec of submap traj + optional pcd):
  python3 scripts/09_weyl_hodge_scale_eval.py --cover-json cover_spec.json --out-dir ./weyl_eval
"""
import argparse
import json
import math
from pathlib import Path
import numpy as np

try:
    from scipy.spatial.transform import Rotation as _SciPyRot
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False


# ---- Lightweight SO(3) fallback when scipy is absent ----
class _NumpyRot:
    def __init__(self, R: np.ndarray):
        self._R = np.asarray(R, dtype=np.float64)

    @classmethod
    def from_matrix(cls, R):
        return cls(R)

    @classmethod
    def from_quat(cls, q):
        # [qx, qy, qz, qw] (single or (N,4))
        q = np.asarray(q, dtype=np.float64)
        single = q.ndim == 1
        if single:
            q = q[None, :]
        q = q / np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12)
        x, y, z, w = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
        R = np.empty((len(q), 3, 3), dtype=np.float64)
        R[:, 0, 0] = 1 - 2 * (y * y + z * z)
        R[:, 0, 1] = 2 * (x * y - z * w)
        R[:, 0, 2] = 2 * (x * z + y * w)
        R[:, 1, 0] = 2 * (x * y + z * w)
        R[:, 1, 1] = 1 - 2 * (x * x + z * z)
        R[:, 1, 2] = 2 * (y * z - x * w)
        R[:, 2, 0] = 2 * (x * z - y * w)
        R[:, 2, 1] = 2 * (y * z + x * w)
        R[:, 2, 2] = 1 - 2 * (x * x + y * y)
        return cls(R[0] if single else R)

    @classmethod
    def from_rotvec(cls, rv):
        rv = np.asarray(rv, dtype=np.float64)
        th = float(np.linalg.norm(rv))
        if th < 1e-12:
            return cls(np.eye(3))
        k = rv / th
        K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]], dtype=np.float64)
        return cls(np.eye(3) + math.sin(th) * K + (1 - math.cos(th)) * (K @ K))

    def as_matrix(self):
        return self._R.copy()

    def as_rotvec(self):
        R = self._R
        tr = float(np.clip((np.trace(R) - 1.0) * 0.5, -1.0, 1.0))
        th = math.acos(tr)
        if th < 1e-8:
            return 0.5 * np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
        v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / (2.0 * math.sin(th))
        return v * th


Rotation = _SciPyRot if HAS_SCIPY else _NumpyRot


def rot_angle_deg(R: np.ndarray) -> float:
    return float(np.degrees(np.linalg.norm(Rotation.from_matrix(R).as_rotvec())))


# =============================================================================
# 1. Sim(3) Edge Extraction between Overlapping Submap Trajectories (SLERP)
# =============================================================================
def slerp_matrix(R0: np.ndarray, R1: np.ndarray, alpha: float) -> np.ndarray:
    rv = Rotation.from_matrix(R0.T @ R1).as_rotvec()
    return R0 @ Rotation.from_rotvec(alpha * rv).as_matrix()


def interpolate_traj(t_src: np.ndarray, p_src: np.ndarray, R_src: np.ndarray, t_query: np.ndarray):
    """Exact time linear position + SLERP orientation interpolation."""
    idx = np.searchsorted(t_src, t_query)
    idx = np.clip(idx, 1, len(t_src) - 1)
    i0, i1 = idx - 1, idx
    dt = np.maximum(t_src[i1] - t_src[i0], 1e-9)
    alpha = np.clip((t_query - t_src[i0]) / dt, 0.0, 1.0)
    p_q = (1.0 - alpha[:, None]) * p_src[i0] + alpha[:, None] * p_src[i1]
    R_q = np.array([slerp_matrix(R_src[a], R_src[b], float(al)) for a, b, al in zip(i0, i1, alpha)])
    return p_q, R_q


def fit_sim3_6dof_closed(p_src: np.ndarray, R_src: np.ndarray, p_dst: np.ndarray, R_dst: np.ndarray):
    """Robust 6-DoF orientation-coupled Sim(3): dst ≈ s * R @ src + t."""
    n = len(p_src)
    # 1) IRLS Wahba SVD for R
    w = np.ones(n, dtype=np.float64)
    R = np.eye(3)
    for _ in range(5):
        M = np.einsum("n,nij,nkj->ik", w, R_dst, R_src)
        U, _, Vt = np.linalg.svd(M)
        D = np.eye(3)
        if np.linalg.det(U @ Vt) < 0:
            D[-1, -1] = -1.0
        R = U @ D @ Vt
        ang = np.array([np.linalg.norm(Rotation.from_matrix((R @ R_src[k]).T @ R_dst[k]).as_rotvec()) for k in range(n)])
        w = np.where(ang <= 0.08, 1.0, 0.08 / np.maximum(ang, 1e-6))

    # 2) IRLS closed-form scale & translation given R
    pr = (R @ p_src.T).T
    wp = np.ones(n, dtype=np.float64)
    s, t = 1.0, np.zeros(3)
    for _ in range(6):
        wn = wp / max(float(wp.sum()), 1e-12)
        ms = (wn[:, None] * pr).sum(axis=0)
        md = (wn[:, None] * p_dst).sum(axis=0)
        X, Y = pr - ms, p_dst - md
        denom = float(np.sum(wn * np.sum(X * X, axis=1)))
        s = max(float(np.sum(wn * np.sum(X * Y, axis=1)) / max(denom, 1e-12)), 1e-4)
        t = md - s * ms
        err = np.linalg.norm(s * pr + t - p_dst, axis=1)
        wp = np.where(err <= 0.25, 1.0, 0.25 / np.maximum(err, 1e-6))

    rmse = float(np.sqrt(np.mean(np.sum((s * pr + t - p_dst) ** 2, axis=1))))
    return s, R, t, rmse


def extract_symmetric_weyl_edge(ti, pi, Ri, tj, pj, Rj, trim_sec: float = 1.5, min_overlap_sec: float = 4.0):
    """Extract antisymmetric Weyl log-scale omega_ij and rotation R_ij on trimmed temporal overlap."""
    t0 = max(float(ti[0]), float(tj[0])) + trim_sec
    t1 = min(float(ti[-1]), float(tj[-1])) - trim_sec
    if t1 - t0 < min_overlap_sec:
        return None
    tq = np.linspace(t0, t1, max(20, int((t1 - t0) * 5)))
    pi_q, Ri_q = interpolate_traj(ti, pi, Ri, tq)
    pj_q, Rj_q = interpolate_traj(tj, pj, Rj, tq)

    s_fwd, R_fwd, _, rmse_fwd = fit_sim3_6dof_closed(pi_q, Ri_q, pj_q, Rj_q)  # i -> j
    s_bwd, R_bwd, _, rmse_bwd = fit_sim3_6dof_closed(pj_q, Rj_q, pi_q, Ri_q)  # j -> i
    # Exact scale- & rotation-invariant Sim(3) directional determination R^2 = s_fwd * s_bwd in [0, 1]
    # (1.0 on rigid/clean Sim(3) overlap; drops sharply on degenerate/stationary or locally warped overlaps!)
    r2_sim3 = float(np.clip(s_fwd * s_bwd, 0.0, 1.0))
    sim3_defect_pct = float(math.sqrt(max(0.0, 1.0 - r2_sim3)) * 100.0)
    # Symmetric geometric mean guarantees omega_ij = -omega_ji!
    s_sym = math.sqrt(s_fwd / max(s_bwd, 1e-9))
    omega_ij = math.log(max(s_sym, 1e-9))
    # Symmetric rotation average on SO(3): R_fwd maps i -> j, so R_ij = R_mid.T maps j -> i
    # This matches right-composition in hodge_decompose_weyl: R_ab @ R_bc @ R_ac.T = (Ra Rb^T)(Rb Rc^T)(Rc Ra^T) = I!
    R_mid = R_fwd @ Rotation.from_rotvec(0.5 * Rotation.from_matrix(R_fwd.T @ R_bwd.T).as_rotvec()).as_matrix()
    R_ji = R_mid.T
    # Scale-free normalized RMSE using each trajectory's own RMS spatial spread
    sp_i = float(np.sqrt(np.mean(np.sum((pi_q - pi_q.mean(axis=0)) ** 2, axis=1))))
    sp_j = float(np.sqrt(np.mean(np.sum((pj_q - pj_q.mean(axis=0)) ** 2, axis=1))))
    rmse_norm = 0.5 * (rmse_bwd / max(sp_i, 1e-4) + rmse_fwd / max(sp_j, 1e-4))
    weight = float(np.clip((r2_sim3 ** 2) / max(rmse_norm * 10.0, 0.25), 0.05, 4.0))
    return {
        "omega_ij": omega_ij,
        "s_sym": s_sym,
        "R_ij": R_ji,
        "weight": weight,
        "r2_sim3": r2_sim3,
        "sim3_defect_pct": sim3_defect_pct,
        "overlap_sec": float(t1 - t0),
        "rmse_fwd": rmse_fwd,
        "rmse_bwd": rmse_bwd,
    }


# =============================================================================
# 2. Exact Weighted 3-Component Hodge Decomposition on 2-Simplicial Complex
# =============================================================================
def build_coboundary_operators(num_nodes: int, edges: list, triangles: list):
    """Build exact incidence / coboundary matrices:
      delta_0: (|E|, |V|)   (delta_0 phi)_{(i,j)} = phi_j - phi_i
      delta_1: (|F|, |E|)   (delta_1 omega)_{(i,j,k)} = omega_{ij} + omega_{jk} - omega_{ik}
    Edges are stored canonically with i < j; triangles with i < j < k.
    """
    edge_idx = {}
    E = len(edges)
    delta_0 = np.zeros((E, num_nodes), dtype=np.float64)
    for e_id, (i, j) in enumerate(edges):
        assert i < j
        edge_idx[(i, j)] = e_id
        delta_0[e_id, i] = -1.0
        delta_0[e_id, j] = +1.0

    valid_tris = []
    rows = []
    for (i, j, k) in triangles:
        a, b, c = sorted((i, j, k))
        if (a, b) in edge_idx and (b, c) in edge_idx and (a, c) in edge_idx:
            row = np.zeros(E, dtype=np.float64)
            row[edge_idx[(a, b)]] = +1.0
            row[edge_idx[(b, c)]] = +1.0
            row[edge_idx[(a, c)]] = -1.0
            rows.append(row)
            valid_tris.append((a, b, c))
    delta_1 = np.vstack(rows) if rows else np.zeros((0, E), dtype=np.float64)
    # Verify exact cochain complex property: delta_1 @ delta_0 == 0
    if len(valid_tris) > 0:
        assert np.max(np.abs(delta_1 @ delta_0)) < 1e-12, "Chain complex bug: delta_1 @ delta_0 != 0"
    return delta_0, delta_1, valid_tris, edge_idx


def hodge_decompose_weyl(num_nodes: int, edges: list, triangles: list,
                         omega: np.ndarray, weights: np.ndarray = None,
                         R_edges: list = None):
    """Exact W-orthogonal 3-component Hodge decomposition of Discrete Weyl 1-cochain omega:
        omega = omega_exact (delta_0 phi*) + omega_curl (W^{-1} delta_1^T psi*) + omega_harm (h*)
    where:
      - omega_exact lies in Im(delta_0)           [harmless initial scale gauge]
      - omega_curl  lies in Im(W^{-1} delta_1^T)  [local Weyl scale curvature F = delta_1 omega]
      - omega_harm  lies in Ker(delta_0^T W) ∩ Ker(delta_1)  [global loop holonomy H^1]
    Also computes Discrete Riemann rotation curl on 2-simplices and Betti number beta_1!
    """
    E = len(edges)
    w = np.ones(E, dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64)
    w = np.maximum(w, 1e-9)
    W = np.diag(w)
    W_inv = np.diag(1.0 / w)

    delta_0, delta_1, valid_tris, edge_idx = build_coboundary_operators(num_nodes, edges, triangles)

    # 1) Exact (Gauge) component: min_phi (omega - delta_0 phi)^T W (omega - delta_0 phi)
    # Solve (delta_0^T W delta_0) phi = delta_0^T W omega via SVD pseudoinverse (fixes gauge mean=0)
    L0 = delta_0.T @ W @ delta_0
    rhs0 = delta_0.T @ W @ omega
    phi_star = np.linalg.pinv(L0, rcond=1e-10) @ rhs0
    omega_exact = delta_0 @ phi_star

    # 2) Co-exact (Curl / Local Weyl Curvature) component:
    # We want omega_curl = W^{-1} delta_1^T psi* minimizing ||omega - omega_curl||_W^2
    # Normal equations: (delta_1 W^{-1} delta_1^T) psi* = delta_1 omega = F (exact Weyl curvature 2-form!)
    F_curl_2form = delta_1 @ omega if len(valid_tris) > 0 else np.zeros(0)
    if len(valid_tris) > 0:
        L2 = delta_1 @ W_inv @ delta_1.T
        psi_star = np.linalg.pinv(L2, rcond=1e-10) @ F_curl_2form
        omega_curl = W_inv @ (delta_1.T @ psi_star)
    else:
        psi_star = np.zeros(0)
        omega_curl = np.zeros(E, dtype=np.float64)

    # 3) Harmonic (Global H^1 Loop Holonomy) component:
    omega_harm = omega - omega_exact - omega_curl

    # Verify exact W-orthogonality!
    orth_ec = abs(float(omega_exact @ W @ omega_curl))
    orth_eh = abs(float(omega_exact @ W @ omega_harm))
    orth_ch = abs(float(omega_curl @ W @ omega_harm))

    # Topological Betti numbers of the 2-complex:
    rank_d0 = int(np.linalg.matrix_rank(delta_0))
    rank_d1 = int(np.linalg.matrix_rank(delta_1)) if len(valid_tris) > 0 else 0
    beta_0 = num_nodes - rank_d0
    beta_1 = E - rank_d0 - rank_d1  # Number of independent unfilled topological loops!

    # Weighted RMS norms (expressed in % scale discrepancy)
    w_sum = float(np.sum(w))
    def w_rms_pct(v):
        return float(math.sqrt(float(v @ W @ v) / max(w_sum, 1e-12)) * 100.0)

    K_weyl_curl_pct = w_rms_pct(omega_curl)
    H_weyl_harm_pct = w_rms_pct(omega_harm)
    total_non_exact_pct = w_rms_pct(omega_curl + omega_harm)
    exact_gauge_pct = w_rms_pct(omega_exact)

    # Per-triangle Weyl 2-form curvature |F_ijk| (for failure localization!)
    tri_curvatures = [
        {"triangle": list(tri), "weyl_F_pct": float(abs(F_curl_2form[t_id]) * 100.0)}
        for t_id, tri in enumerate(valid_tris)
    ]

    # Discrete Riemann Rotation Curvature on 2-simplices: ||log(R_ij R_jk R_ik^T)||
    riem_tri_deg = []
    tri_weights = []
    if R_edges is not None and len(valid_tris) > 0:
        for t_id, (a, b, c) in enumerate(valid_tris):
            e_ab, e_bc, e_ac = edge_idx[(a, b)], edge_idx[(b, c)], edge_idx[(a, c)]
            R_loop = R_edges[e_ab] @ R_edges[e_bc] @ R_edges[e_ac].T
            ang = rot_angle_deg(R_loop)
            riem_tri_deg.append(ang)
            w_tri = float(min(w[e_ab], w[e_bc], w[e_ac]))
            tri_weights.append(w_tri)
            tri_curvatures[t_id]["riem_deg"] = round(float(ang), 3)
            tri_curvatures[t_id]["tri_weight"] = round(w_tri, 3)

    if riem_tri_deg:
        r_arr = np.asarray(riem_tri_deg, dtype=np.float64)
        tw_arr = np.asarray(tri_weights, dtype=np.float64)
        k_riem_rms = float(np.sqrt(np.mean(r_arr ** 2)))
        k_riem_wrms = float(np.sqrt(np.sum(tw_arr * (r_arr ** 2)) / max(float(np.sum(tw_arr)), 1e-12)))
        k_riem_max = float(np.max(r_arr))
    else:
        k_riem_rms = k_riem_wrms = k_riem_max = 0.0

    return {
        "topology": {"V": num_nodes, "E": E, "F_triangles": len(valid_tris), "beta_0": beta_0, "beta_1_loops": beta_1},
        "K_weyl_curl_pct": K_weyl_curl_pct,
        "H_weyl_harm_pct": H_weyl_harm_pct,
        "total_obstruction_pct": total_non_exact_pct,
        "exact_gauge_pct": exact_gauge_pct,
        "K_riem_curl_rms_deg": k_riem_rms,
        "K_riem_curl_wrms_deg": k_riem_wrms,
        "K_riem_curl_max_deg": k_riem_max,
        "orthogonality_check_max": max(orth_ec, orth_eh, orth_ch),
        "phi_gauge": phi_star.tolist(),
        "omega_exact": omega_exact.tolist(),
        "omega_curl": omega_curl.tolist(),
        "omega_harm": omega_harm.tolist(),
        "triangle_curvatures": tri_curvatures,
    }


# =============================================================================
# 3. Adaptive Ground-Wheel Extension (Null-Space Reduction + Escalator Guard!)
# =============================================================================
def adaptive_ground_wheel_beta(consecutive_log_scales: list, floor_heights: list,
                               floor_normals: list, floor_inlier_ratios: list,
                               max_normal_jump_deg: float = 4.0, min_inlier: float = 0.25,
                               R_edges_consec: list = None):
    """Extend an open-loop chain with Virtual Ground-Gauge Node G, automatically attenuating
    wheel edge weights on stairs/escalators where flat-floor assumption breaks!
      c_k = omega_{k, k+1} - log(h_{k+1} / h_k)
    Weighted median gives systematic scale drift beta_hat (%/submap) without false alarms on stairs.
    Supports None entries in consecutive_log_scales / floor_heights (e.g. trimmed turnaround gaps),
    and optional R_edges_consec (R_{k+1 -> k}) to compare floor normals in a shared coordinate frame.
    """
    assert len(consecutive_log_scales) == len(floor_heights) - 1
    c_vals, w_vals, active_flags = [], [], []
    for k, om_k in enumerate(consecutive_log_scales):
        hk, hk1 = floor_heights[k], floor_heights[k + 1]
        if (
            om_k is None or hk is None or hk1 is None
            or floor_normals[k] is None or floor_normals[k + 1] is None
            or floor_inlier_ratios[k] is None or floor_inlier_ratios[k + 1] is None
        ):
            c_vals.append(0.0)
            w_vals.append(0.0)
            active_flags.append(False)
            continue

        nk = np.asarray(floor_normals[k], dtype=np.float64)
        nk1 = np.asarray(floor_normals[k + 1], dtype=np.float64)
        if R_edges_consec is not None and R_edges_consec[k] is not None:
            # Rotate submap (k+1)'s local floor normal into submap k's frame before angle check!
            nk1 = np.asarray(R_edges_consec[k], dtype=np.float64) @ nk1
        nk /= max(np.linalg.norm(nk), 1e-12)
        nk1 /= max(np.linalg.norm(nk1), 1e-12)
        ang_deg = math.degrees(math.acos(float(np.clip(np.dot(nk, nk1), -1.0, 1.0))))
        inl_min = min(floor_inlier_ratios[k], floor_inlier_ratios[k + 1])

        # Smooth adaptive guard: drops to 0 when floor normal tilts (stairs/escalator) or poor plane fit
        w_norm = math.exp(-0.5 * (ang_deg / (0.5 * max_normal_jump_deg)) ** 2) if ang_deg <= 2.0 * max_normal_jump_deg else 0.0
        w_inl = float(np.clip((inl_min - min_inlier) / 0.25, 0.0, 1.0))
        w_k = w_norm * w_inl

        # Exact Wheel holonomy: p_{k+1} ≈ s_{k->k+1} * p_k => zero internal drift implies s_{k->k+1} = h_{k+1}/h_k!
        # Thus c_k = omega_{k, k+1} - log(h_{k+1} / h_k) is 100% invariant to arbitrary per-submap monocular scales!
        c_k = om_k - math.log(max(hk1, 1e-4) / max(hk, 1e-4))
        c_vals.append(c_k)
        w_vals.append(w_k)
        active_flags.append(bool(w_k > 0.15))

    c_arr = np.array(c_vals, dtype=np.float64)
    w_arr = np.array(w_vals, dtype=np.float64)
    w_tot = float(np.sum(w_arr))
    if w_tot < 1e-6:
        return {
            "active_edges": 0, "total_edges": len(c_vals),
            "beta_hat_pct_per_submap": 0.0, "wheel_rms_pct": 0.0,
            "guarded_out": True, "edge_weights": w_arr.tolist(), "c_k_pct": (c_arr * 100.0).tolist(),
        }

    # Weighted median for robust systematic drift beta_hat
    order = np.argsort(c_arr)
    cw = np.cumsum(w_arr[order]) / w_tot
    med_idx = int(np.searchsorted(cw, 0.5))
    beta_hat = float(c_arr[order[min(med_idx, len(order) - 1)]])
    wheel_rms = math.sqrt(float(np.sum(w_arr * (c_arr ** 2)) / w_tot))
    return {
        "active_edges": int(sum(active_flags)),
        "total_edges": len(c_vals),
        "beta_hat_pct_per_submap": beta_hat * 100.0,
        "wheel_rms_pct": wheel_rms * 100.0,
        "guarded_out": False,
        "edge_weights": [round(float(x), 3) for x in w_arr],
        "c_k_pct": [round(float(x * 100.0), 3) for x in c_arr],
    }


# =============================================================================
# 3B. Official V2 3-Overlap Sliding-Window Protocol & 2x2 Failure Taxonomy
# =============================================================================
def plan_3overlap_windows(t_start: float, t_end: float,
                          window_sec: float = 30.0, stride_sec: float = 10.0) -> list:
    """Official WeylTopo V2 Submap Protocol:
    With stride <= window / 3 (e.g. W=30s, S=10s), every consecutive triplet
    (sub_k, sub_{k+1}, sub_{k+2}) automatically shares (W - 2*S) = 10s of
    triple temporal overlap -> forming filled 2-simplex triangles (F = N - 2)
    for Card A Curl (K_weyl, K_riem) WITHOUT needing any separate FULL-sequence run!
    This avoids OOM on long sequences (e.g. MASt3R-SLAM on Renaissance1).
    """
    if stride_sec <= 0 or window_sec <= 2.0 * stride_sec:
        raise ValueError("3-overlap protocol requires window_sec > 2 * stride_sec")
    dur = float(t_end - t_start)
    if dur <= window_sec:
        return [(float(t_start), float(t_end))]
    windows = []
    cur = float(t_start)
    while cur + window_sec < t_end - 1e-6:
        windows.append((round(cur, 3), round(cur + window_sec, 3)))
        cur += stride_sec
    # Anchor final window cleanly to t_end
    last_start = max(float(t_start), float(t_end - window_sec))
    if not windows or last_start - windows[-1][0] >= 0.35 * stride_sec:
        windows.append((round(last_start, 3), round(float(t_end), 3)))
    else:
        windows[-1] = (windows[-1][0], round(float(t_end), 3))
    return windows


def classify_slam_failure_mode(k_weyl_curl_pct: float = 0.0,
                               h_weyl_harm_pct: float = 0.0,
                               k_riem_deg: float = 0.0,
                               ghost_ratio_pct: float = 0.0,
                               dynamic_blob_pct: float = 0.0,
                               ghost_auc_pct: float = None,
                               curl_thr: float = 2.0,
                               harm_thr: float = 2.5,
                               riem_thr_deg: float = 2.0,
                               ghost_elev_thr: float = 6.0,
                               ghost_severe_thr: float = 15.0,
                               dyn_thr: float = 3.0) -> dict:
    """Official WeylTopo V2.2 3-Core-Axis Failure Diagnosis Taxonomy:
      Core 1 (Card B Local 3D)    : ghost_auc_pct / ghost_ratio_pct
      Core 2 (Card A Local Gauge) : k_weyl_curl_pct & k_riem_deg (early-warning)
      Core 3 (Card A Global Loop) : h_weyl_harm_pct
      Compact Clutter/Dynamic Aux : dynamic_blob_pct (excluded from structural failure!)
    Calibrated 3-tier severity (OK / ELEVATED / SEVERE). Compact 3D blobs (0.35-2.6m)
    capture both pedestrians and static foreground clutter/occlusion, so dyn_thr=3.0%
    prevents empty static warehouses (e.g., EuRoC at 1-2.6%) from false dynamic-scene labels.
    """
    b_val = float(ghost_auc_pct) if ghost_auc_pct is not None else float(ghost_ratio_pct)
    a_curl_high = (k_weyl_curl_pct >= curl_thr) or (k_riem_deg >= riem_thr_deg)
    a_harm_high = h_weyl_harm_pct >= harm_thr
    a_high = a_curl_high or a_harm_high
    a_severe = (k_weyl_curl_pct >= 2.5 * curl_thr) or (h_weyl_harm_pct >= 2.5 * harm_thr) or (k_riem_deg >= 2.5 * riem_thr_deg)
    b_elev = b_val >= ghost_elev_thr
    b_severe = (b_val >= ghost_severe_thr) or (ghost_ratio_pct >= ghost_severe_thr)
    dyn_high = dynamic_blob_pct >= dyn_thr

    if (not a_high) and (not b_elev):
        mode = "Healthy_HighClutter" if dyn_high else "Healthy"
        severity = "OK"
    elif b_severe and a_high:
        mode = "Severe_Collapse"
        severity = "SEVERE"
    elif b_severe:
        mode = "Severe_Structural_Tear"
        severity = "SEVERE"
    elif a_severe and b_elev:
        mode = "Severe_Collapse"
        severity = "SEVERE"
    elif a_high and (not b_elev):
        mode = "Global_Loop_Drift" if (a_harm_high and not a_curl_high) else "Early_Smooth_Drift"
        severity = "ELEVATED"
    elif (not a_high) and b_elev:
        mode = "Moderate_Structural_Drift"
        severity = "ELEVATED"
    else:
        mode = "Moderate_Combined_Drift"
        severity = "ELEVATED"

    return {
        "failure_mode": mode,
        "severity": severity,
        "flags": {
            "card_a_curl_elevated": bool(a_curl_high),
            "card_a_harm_elevated": bool(a_harm_high),
            "card_b_ghost_elevated": bool(b_elev),
            "card_b_ghost_severe": bool(b_severe),
            "dynamic_scene_detected": bool(dyn_high),
        },
    }


# =============================================================================
# 4. Synthetic 5-Scenario Mathematical Self-Test
# =============================================================================
def run_self_test(out_dir: Path):
    print("================ CARD A: DISCRETE WEYL-RIEMANN HODGE SELF-TEST ================")
    # Build a 6-submap cover U0..U5 + 3 multi-scale bridges B0(0-1), B1(2-3), B2(4-5)
    # Nodes: 0..5 = sub0..sub5, 6 = B0, 7 = B1, 8 = B2
    V = 9
    chain_edges = [(k, k + 1) for k in range(5)]
    bridge_edges = [(0, 6), (1, 6), (2, 7), (3, 7), (4, 8), (5, 8)]
    filled_tris = [(0, 1, 6), (2, 3, 7), (4, 5, 8)]  # Genuine triple overlaps!

    # True arbitrary monocular initial gauges (harmless! must be 100% absorbed into Exact!)
    rng = np.random.default_rng(7)
    true_phi = rng.uniform(-0.8, 0.8, size=V)  # arbitrary unknown scales up to e^0.8 ≈ 2.2x!

    def make_exact_omega(edges_list):
        return np.array([true_phi[j] - true_phi[i] for (i, j) in edges_list], dtype=np.float64)

    def make_exact_rots(edges_list):
        R_nodes = [Rotation.from_rotvec(rng.normal(0, 0.5, 3)).as_matrix() for _ in range(V)]
        return [R_nodes[i].T @ R_nodes[j] for (i, j) in edges_list]

    report = {}

    # Scenario 1: Perfect Monocular SLAM (Huge arbitrary per-submap scales, ZERO drift!)
    edges_open = sorted(chain_edges + bridge_edges)
    om1 = make_exact_omega(edges_open)
    R1 = make_exact_rots(edges_open)
    res1 = hodge_decompose_weyl(V, edges_open, filled_tris, om1, R_edges=R1)
    report["01_Perfect_Mono_ArbitraryScales"] = res1

    # Scenario 2: Open-loop Local Scale Blowup at Bridge B1 (e.g. 180-deg turn blowup, NO loop!)
    om2 = om1.copy()
    R2 = [r.copy() for r in R1]
    e_idx = {e: idx for idx, e in enumerate(edges_open)}
    om2[e_idx[(3, 7)]] += math.log(1.12)  # +12% local scale blowup inside bridge B1!
    R2[e_idx[(3, 7)]] = R2[e_idx[(3, 7)]] @ Rotation.from_rotvec([0.0, 0.0, math.radians(6.0)]).as_matrix()
    res2 = hodge_decompose_weyl(V, edges_open, filled_tris, om2, R_edges=R2)
    report["02_OpenLoop_LocalTurnCurl"] = res2

    # Scenario 3: Closed Loop with Smooth Global Scale Drift (Local Curl == 0, Global Harmonic H^1 != 0!)
    edges_loop = sorted(edges_open + [(0, 5)])  # Revisit loop edge (0,5) -> NOT part of any 2-simplex!
    om3 = make_exact_omega(edges_loop)
    R3 = make_exact_rots(edges_loop)
    e_idx_l = {e: idx for idx, e in enumerate(edges_loop)}
    # Every step shrinks smoothly by -2% (locally exact on all bridges!), so loop closes with -10% holonomy!
    om3[e_idx_l[(0, 5)]] -= math.log(0.90)  # loop discrepancy = +10.5%
    res3 = hodge_decompose_weyl(V, edges_loop, filled_tris, om3, R_edges=R3)
    report["03_ClosedLoop_PureGlobalHolonomy"] = res3

    # Scenario 4: Open-Loop Uniform Contraction (-8%/submap like seoul_1 MASt3R!) -> Null-Space of Curl, Caught by Adaptive Wheel!
    # Suppose each submap shrinks internally by -8%: overlap sees scale ratio 0.92, floor heights h_k are constant in metric world
    consec_om = [math.log(0.92) for _ in range(5)]  # scale s_{k->k+1} = 0.92
    # In metric reality camera height is 1.4m; if each submap's own scale is normalized to start=1.0, median h_k stays ~1.4m
    wheel_flat = adaptive_ground_wheel_beta(
        consec_om,
        floor_heights=[1.40, 1.40, 1.40, 1.40, 1.40, 1.40],
        floor_normals=[[0, 0, 1]] * 6,
        floor_inlier_ratios=[0.65] * 6,
    )
    report["04_OpenLoop_Wheel_Flat_Shrink8pct"] = wheel_flat

    # Scenario 5: Escalator / Stairs Violation Guard (Floor tilts 28 deg -> Adaptive Wheel MUST guard out!)
    wheel_stairs = adaptive_ground_wheel_beta(
        [0.0, 0.0, 0.0, 0.0, 0.0],
        floor_heights=[1.40, 1.40, 2.20, 3.00, 1.40, 1.40],
        floor_normals=[[0, 0, 1], [0, 0, 1], [0.47, 0, 0.88], [0.47, 0, 0.88], [0, 0, 1], [0, 0, 1]],
        floor_inlier_ratios=[0.60, 0.60, 0.20, 0.20, 0.60, 0.60],
    )
    report["05_Escalator_Stairs_Guard"] = wheel_stairs

    # Print crisp verification summary
    for k in ["01_Perfect_Mono_ArbitraryScales", "02_OpenLoop_LocalTurnCurl", "03_ClosedLoop_PureGlobalHolonomy"]:
        r = report[k]
        print(
            f"  [{k:32s}] beta1={r['topology']['beta_1_loops']} | "
            f"Exact(gauge)={r['exact_gauge_pct']:5.2f}% | "
            f"K_weyl(Curl)={r['K_weyl_curl_pct']:5.2f}% | "
            f"H_weyl(Harm)={r['H_weyl_harm_pct']:5.2f}% | "
            f"K_riem={r['K_riem_curl_max_deg']:4.2f}deg | orth={r['orthogonality_check_max']:.1e}"
        )
    print(f"  [04_OpenLoop_Wheel_Flat_Shrink8pct] active={wheel_flat['active_edges']}/{wheel_flat['total_edges']}, "
          f"beta_hat={wheel_flat['beta_hat_pct_per_submap']:+.2f}%/submap (true=-8.34%)")
    print(f"  [05_Escalator_Stairs_Guard       ] active={wheel_stairs['active_edges']}/{wheel_stairs['total_edges']}, "
          f"beta_hat={wheel_stairs['beta_hat_pct_per_submap']:+.2f}%/submap (stairs edges guarded out: w={wheel_stairs['edge_weights']})")

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "weyl_selftest_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(f"[SAVED] {out_dir / 'weyl_selftest_report.json'}")


def run_cover_json(cover_json: Path, out_dir: Path):
    """Evaluate a real single-SLAM submap cover described in JSON:
    {
      "nodes": [{"id": "sub00", "traj": "path/to/traj.txt", "floor_height": 1.4, "floor_normal": [0,0,1], "floor_inlier": 0.6}, ...],
      "bridges": [{"id": "B0", "traj": "path/to/bridge.txt", "covers": ["sub00", "sub01"]}, ...],
      "revisit_edges": [{"u": "sub00", "v": "sub05", "s_sym": 1.02, "R_ij": [[...]], "weight": 1.0}]
    }
    Trajectories are TUM format: timestamp tx ty tz qx qy qz qw.
    """
    spec = json.loads(cover_json.read_text())
    all_nodes = spec["nodes"] + spec.get("bridges", [])
    id2idx = {n["id"]: idx for idx, n in enumerate(all_nodes)}
    trajs = {}
    for n in all_nodes:
        arr = np.loadtxt(n["traj"])
        trajs[n["id"]] = (arr[:, 0], arr[:, 1:4], Rotation.from_quat(arr[:, 4:8]).as_matrix())

    edges, omega_list, w_list, R_list = [], [], [], []
    seen = set()
    # Temporal overlap edges among all pairs
    for i in range(len(all_nodes)):
        for j in range(i + 1, len(all_nodes)):
            ni, nj = all_nodes[i]["id"], all_nodes[j]["id"]
            res = extract_symmetric_weyl_edge(*trajs[ni], *trajs[nj])
            if res is not None:
                edges.append((i, j))
                omega_list.append(res["omega_ij"])
                w_list.append(res["weight"])
                R_list.append(res["R_ij"])
                seen.add((i, j))

    # Optional spatial revisit loop edges (unfilled topological cycles!)
    for re in spec.get("revisit_edges", []):
        u, v = sorted((id2idx[re["u"]], id2idx[re["v"]]))
        if (u, v) not in seen:
            sign = 1.0 if id2idx[re["u"]] < id2idx[re["v"]] else -1.0
            edges.append((u, v))
            omega_list.append(sign * math.log(re["s_sym"]))
            w_list.append(float(re.get("weight", 1.0)))
            R_mat = np.array(re.get("R_ij", np.eye(3).tolist()), dtype=np.float64)
            R_list.append(R_mat if sign > 0 else R_mat.T)
            seen.add((u, v))

    # Genuine triple overlaps -> 2-simplices (triangles)
    triangles = []
    for i in range(len(all_nodes)):
        ti = trajs[all_nodes[i]["id"]][0]
        for j in range(i + 1, len(all_nodes)):
            if (i, j) not in seen:
                continue
            tj = trajs[all_nodes[j]["id"]][0]
            for k in range(j + 1, len(all_nodes)):
                if (i, k) not in seen or (j, k) not in seen:
                    continue
                tk = trajs[all_nodes[k]["id"]][0]
                t_ov = min(ti[-1], tj[-1], tk[-1]) - max(ti[0], tj[0], tk[0])
                if t_ov >= 4.0:
                    triangles.append((i, j, k))

    hodge = hodge_decompose_weyl(len(all_nodes), edges, triangles, np.array(omega_list), np.array(w_list), R_edges=R_list)

    # Optional Adaptive Ground-Wheel if floor stats are supplied on primary nodes
    prim = spec["nodes"]
    wheel = None
    if all("floor_height" in n for n in prim) and len(prim) >= 2:
        e_map = {e: idx for idx, e in enumerate(edges)}
        if all((k, k + 1) in e_map for k in range(len(prim) - 1)):
            consec_om = [omega_list[e_map[(k, k + 1)]] for k in range(len(prim) - 1)]
            wheel = adaptive_ground_wheel_beta(
                consec_om,
                [n["floor_height"] for n in prim],
                [n.get("floor_normal", [0, 0, 1]) for n in prim],
                [n.get("floor_inlier", 0.5) for n in prim],
            )

    out = {"hodge_weyl_riemann": hodge, "adaptive_ground_wheel": wheel}
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "weyl_hodge_report.json").write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(out, indent=2, ensure_ascii=False))


def main():
    ap = argparse.ArgumentParser(description="Card A: Discrete Weyl-Riemann 3-Component Hodge Scale Eval")
    ap.add_argument("--self-test", action="store_true", help="Run synthetic 5-scenario verification")
    ap.add_argument("--cover-json", type=Path, default=None, help="JSON spec of real submap cover")
    ap.add_argument("--out-dir", type=Path, default=Path("./weyl_eval"), help="Output directory")
    args = ap.parse_args()
    if args.self_test:
        run_self_test(args.out_dir)
    elif args.cover_json is not None:
        run_cover_json(args.cover_json, args.out_dir)
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
