#!/usr/bin/env python3
"""08_eval_scale_drift_metrics.py
Map-Centric Scale Drift Evaluation & Decomposition Suite for Heterogeneous SLAM
(Camera-only / LiDAR-only / Camera+LiDAR).

Metrics implemented:
  1. No-Reference (GT-Free) Cross-Sectional Scale Tapering Index (CSTI):
     - Slice-wise corridor width W(x), ceiling height H(x), dimensionless scale proxy s_perp(x)
     - CSTI_slope (%/10m), CSTI_span (P95/P05), CSTI_tv (total variation %/10m), W_cv, H_cv
     - Planarity_RMSE_cm (MOM-like baseline to contrast against CSTI)
  2. Reference-Based Local Scale-Field Decomposition (LSDF):
     - Corridor-core masking (removes asymmetric doorway/window LiDAR penetration rays)
     - Sliding-window local Sim(3) vs local SE(3) ICP along corridor axis X
     - Integrated Scale Drift (ISD, %/10m), Scale Span Ratio (max/min)
     - Error Decomposition: Rigid-Bending Share + Pure Scale-Drift Share (SRER) + Local Noise Share = 100%
     - Anisotropic Scale Index (ASI): longitudinal s_par vs transverse s_perp
  3. Inter-Submap Seam Consistency (overlap-region C2C error)
  4. Cross-Session Evaluation: loop (114.5m out-and-back) evaluated against independent 1116 FAST-LIVO2

Usage:
  # Run synthetic verification test (no dataset required):
  python3 scripts/08_eval_scale_drift_metrics.py --self-test --out-dir /tmp/scale_drift_selftest

  # Run full 1116 + loop benchmark on MAP TEST directory:
  python3 scripts/08_eval_scale_drift_metrics.py --map-root "/home/jiji/Desktop/MAP TEST" --out-dir "/home/jiji/Desktop/MAP TEST/scale_drift_eval"

  # Evaluate any single custom pair (e.g., LiDAR-only FAST-LIO2 vs Reference):
  python3 scripts/08_eval_scale_drift_metrics.py --test path/to/test.pcd --ref path/to/ref.pcd --label "LiDAR_only" --out-dir ./eval_out
"""
import argparse
import json
import math
from pathlib import Path
import numpy as np
try:
    from scipy.spatial import cKDTree as _SciPyKDTree
    from scipy.spatial.transform import Rotation as _SciPyRotation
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


# ---- Lightweight pure-NumPy fallbacks when scipy is unavailable ----
class _NumpyRotation:
    def __init__(self, R: np.ndarray):
        self._R = np.asarray(R, dtype=np.float64)

    @classmethod
    def from_rotvec(cls, rv):
        rv = np.asarray(rv, dtype=np.float64)
        theta = float(np.linalg.norm(rv))
        if theta < 1e-12:
            return cls(np.eye(3))
        k = rv / theta
        K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]], dtype=np.float64)
        R = np.eye(3) + math.sin(theta) * K + (1.0 - math.cos(theta)) * (K @ K)
        return cls(R)

    @classmethod
    def from_euler(cls, seq: str, angle: float, degrees: bool = False):
        if degrees:
            angle = math.radians(angle)
        c, s = math.cos(angle), math.sin(angle)
        if seq == "z":
            return cls(np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=np.float64))
        raise NotImplementedError(seq)

    @classmethod
    def from_matrix(cls, R: np.ndarray):
        return cls(R)

    def as_matrix(self) -> np.ndarray:
        return self._R.copy()

    def as_rotvec(self) -> np.ndarray:
        tr = float(np.clip((np.trace(self._R) - 1.0) * 0.5, -1.0, 1.0))
        theta = math.acos(tr)
        if theta < 1e-8:
            return 0.5 * np.array([
                self._R[2, 1] - self._R[1, 2],
                self._R[0, 2] - self._R[2, 0],
                self._R[1, 0] - self._R[0, 1],
            ])
        v = np.array([
            self._R[2, 1] - self._R[1, 2],
            self._R[0, 2] - self._R[2, 0],
            self._R[1, 0] - self._R[0, 1],
        ]) / (2.0 * math.sin(theta))
        return v * theta

    def as_euler(self, seq: str, degrees: bool = False) -> np.ndarray:
        assert seq == "xyz"
        R = self._R
        sy = float(np.clip(R[0, 2], -1.0, 1.0))
        pitch = math.asin(sy)
        roll = math.atan2(-R[1, 2], R[2, 2])
        yaw = math.atan2(-R[0, 1], R[0, 0])
        out = np.array([roll, pitch, yaw], dtype=np.float64)
        return np.degrees(out) if degrees else out


class _NumpyKDTree:
    """Fast chunked brute-force / subsampled NN fallback when scipy is absent."""
    def __init__(self, pts: np.ndarray):
        pts = np.asarray(pts, dtype=np.float32)
        if len(pts) > 8000:
            rng = np.random.default_rng(0)
            self._sub_idx = rng.choice(len(pts), 8000, replace=False)
            self._pts = pts[self._sub_idx]
        else:
            self._sub_idx = np.arange(len(pts))
            self._pts = pts
        self._p2 = np.sum(self._pts ** 2, axis=1)

    def query(self, q: np.ndarray, workers: int = -1):
        q = np.asarray(q, dtype=np.float32)
        n = len(q)
        d_out = np.empty(n, dtype=np.float64)
        i_out = np.empty(n, dtype=np.int64)
        bs = 1024
        for s in range(0, n, bs):
            qb = q[s:s + bs]
            q2 = np.sum(qb ** 2, axis=1, keepdims=True)
            dist2 = np.maximum(q2 + self._p2[None, :] - 2.0 * (qb @ self._pts.T), 0.0)
            idx = np.argmin(dist2, axis=1)
            d_out[s:s + bs] = np.sqrt(dist2[np.arange(len(qb)), idx])
            i_out[s:s + bs] = self._sub_idx[idx]
        return d_out, i_out


cKDTree = _SciPyKDTree if HAS_SCIPY else _NumpyKDTree
Rotation = _SciPyRotation if HAS_SCIPY else _NumpyRotation


# =============================================================================
# 1. Fast PCD I/O (Binary & ASCII) + Voxel Downsampling
# =============================================================================
def read_pcd(path: Path) -> np.ndarray:
    """Read binary or ASCII .pcd file and return finite (N, 3) float64 XYZ array."""
    with path.open("rb") as f:
        lines = []
        while True:
            line = f.readline()
            if not line:
                raise RuntimeError(f"Invalid PCD header: {path}")
            lines.append(line)
            if line.startswith(b"DATA"):
                break
        offset = f.tell()

    data_mode = next(x for x in lines if x.startswith(b"DATA")).decode().split()[1].lower()
    fields = next(x for x in lines if x.startswith(b"FIELDS")).decode().split()[1:]
    sizes = list(map(int, next(x for x in lines if x.startswith(b"SIZE")).decode().split()[1:]))
    types = next(x for x in lines if x.startswith(b"TYPE")).decode().split()[1:]
    counts = list(map(int, next(x for x in lines if x.startswith(b"COUNT")).decode().split()[1:]))
    points = int(next(x for x in lines if x.startswith(b"POINTS")).decode().split()[1])

    if data_mode == "ascii":
        arr = np.loadtxt(path, skiprows=len(lines))
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        ix, iy, iz = fields.index("x"), fields.index("y"), fields.index("z")
        xyz = arr[:, [ix, iy, iz]].astype(np.float64)
    elif data_mode == "binary":
        type_map = {("F", 4): "<f4", ("F", 8): "<f8", ("U", 4): "<u4", ("U", 2): "<u2",
                    ("U", 1): "u1", ("I", 4): "<i4", ("I", 2): "<i2", ("I", 1): "i1"}
        dtype = []
        for name, size, typ, count in zip(fields, sizes, types, counts):
            dt = type_map.get((typ, size))
            if dt is None:
                raise RuntimeError(f"Unsupported PCD field {name} ({typ}{size}) in {path}")
            dtype.append((name, dt) if count == 1 else (name, dt, (count,)))
        with path.open("rb") as f:
            f.seek(offset)
            arr = np.fromfile(f, dtype=np.dtype(dtype), count=points)
        xyz = np.column_stack([arr["x"], arr["y"], arr["z"]]).astype(np.float64)
    else:
        raise RuntimeError(f"Unsupported PCD DATA mode '{data_mode}' in {path} (only binary/ascii supported)")

    finite = np.isfinite(xyz).all(axis=1)
    return xyz[finite]


def voxel_downsample(xyz: np.ndarray, voxel_size: float = 0.05) -> np.ndarray:
    if len(xyz) == 0 or voxel_size <= 0:
        return xyz
    med = np.median(xyz, axis=0)
    keep = np.linalg.norm(xyz - med, axis=1) < 120.0
    xyz = xyz[keep]
    if len(xyz) == 0:
        return xyz
    keys = np.floor(xyz / voxel_size).astype(np.int64)
    mins = keys.min(axis=0)
    shifted = keys - mins
    dims = shifted.max(axis=0) + 1
    if int(dims[0]) * int(dims[1]) * int(dims[2]) < 2**62:
        flat = (shifted[:, 0] * dims[1] + shifted[:, 1]) * dims[2] + shifted[:, 2]
        _, idx = np.unique(flat, return_index=True)
    else:
        _, idx = np.unique(keys, axis=0, return_index=True)
    idx.sort()
    return xyz[idx]


# =============================================================================
# 2. Canonical Corridor Frame Alignment & Doorway-Ray Core Masking
# =============================================================================
def align_to_canonical_corridor(xyz: np.ndarray, seed: int = 42):
    """Align any corridor point cloud (arbitrary scale/orientation) into a canonical frame:
      - +X: corridor principal longitudinal axis (starting near 0)
      - +Z: upward floor normal (floor plane at Z = 0)
      -  Y: lateral cross-section axis (centered at 0)
    Returns (xyz_canon, R_canon, t_canon, meta).
    """
    pts = xyz
    if len(pts) > 80000:
        rng = np.random.default_rng(seed)
        pts = pts[rng.choice(len(pts), 80000, replace=False)]

    # 1) Rough principal axis via 3D PCA to identify elongated direction
    mu0 = np.median(pts, axis=0)
    centered = pts - mu0
    cov = (centered.T @ centered) / max(len(centered), 1)
    eigvals, eigvecs = np.linalg.eigh(cov)
    # Largest eigenvector is the corridor longitudinal axis
    axis_x0 = eigvecs[:, 2]
    axis_x0 /= np.linalg.norm(axis_x0)

    # Rotate temporarily so longitudinal axis is X, and the two smaller axes are Y, Z
    # Try to keep original +Z pointing upward if possible
    e_rem = eigvecs[:, :2]
    # Pick candidate vertical axis as the one closest to global [0, 0, 1]
    z_dots = np.abs(e_rem[2, :])
    z_idx = int(np.argmax(z_dots))
    axis_z0 = e_rem[:, z_idx].copy()
    if axis_z0[2] < 0:
        axis_z0 = -axis_z0
    axis_y0 = np.cross(axis_z0, axis_x0)
    axis_y0 /= max(np.linalg.norm(axis_y0), 1e-12)
    axis_z0 = np.cross(axis_x0, axis_y0)
    R_init = np.vstack([axis_x0, axis_y0, axis_z0])  # rows are new basis
    p_tmp = (R_init @ centered.T).T

    # 2) RANSAC dominant floor plane across longitudinal bins (scale-adaptive!)
    x_lo, x_hi = np.percentile(p_tmp[:, 0], [3, 97])
    span_x = max(x_hi - x_lo, 1e-3)
    z_span = max(float(np.percentile(p_tmp[:, 2], 95) - np.percentile(p_tmp[:, 2], 5)), 1e-3)
    inlier_tol = max(0.02, 0.025 * z_span)  # ~7.5cm for 3m ceiling, adapts to unscaled monocular!

    floor_pts = []
    n_bins = 20
    edges = np.linspace(x_lo, x_hi, n_bins + 1)
    for b in range(n_bins):
        m = (p_tmp[:, 0] >= edges[b]) & (p_tmp[:, 0] < edges[b + 1])
        if m.sum() > 80:
            sub = p_tmp[m]
            z_cut = np.percentile(sub[:, 2], 12)
            floor_pts.append(sub[sub[:, 2] <= z_cut + inlier_tol])
    fp = np.concatenate(floor_pts, axis=0) if floor_pts else p_tmp

    rng = np.random.default_rng(seed)
    best_cnt = -1
    best_n = np.array([0.0, 0.0, 1.0])
    best_d = 0.0
    if len(fp) >= 10:
        for _ in range(350):
            idx = rng.choice(len(fp), 3, replace=False)
            p0, p1, p2 = fp[idx]
            n = np.cross(p1 - p0, p2 - p0)
            norm = np.linalg.norm(n)
            if norm < 1e-9:
                continue
            n /= norm
            if n[2] < 0:
                n = -n
            if n[2] < 0.75:
                continue
            d = -float(np.dot(n, p0))
            cnt = int((np.abs(fp @ n + d) < inlier_tol).sum())
            if cnt > best_cnt:
                best_cnt = cnt
                best_n, best_d = n, d

        inliers = fp[np.abs(fp @ best_n + best_d) < 1.2 * inlier_tol]
        if len(inliers) >= 10:
            mu_f = inliers.mean(axis=0)
            _, _, Vt = np.linalg.svd(inliers - mu_f, full_matrices=False)
            n = Vt[-1]
            if n[2] < 0:
                n = -n
        else:
            n = best_n
            mu_f = fp.mean(axis=0)
    else:
        n = np.array([0.0, 0.0, 1.0])
        mu_f = np.zeros(3)

    # Minimal rotation aligning floor normal n -> [0, 0, 1]
    target_z = np.array([0.0, 0.0, 1.0])
    axis = np.cross(n, target_z)
    sin_a = np.linalg.norm(axis)
    cos_a = float(np.clip(np.dot(n, target_z), -1.0, 1.0))
    if sin_a < 1e-8:
        R_lvl = np.eye(3)
    else:
        R_lvl = Rotation.from_rotvec((axis / sin_a) * math.atan2(sin_a, cos_a)).as_matrix()

    p_lvl = (R_lvl @ p_tmp.T).T
    z_floor = float((R_lvl @ mu_f)[2])

    # 3) Refine XY yaw via 2D PCA on points near corridor core (suppress doorway rays!)
    y_med = float(np.median(p_lvl[:, 1]))
    y_mad = float(np.median(np.abs(p_lvl[:, 1] - y_med))) + 1e-6
    core_xy = np.abs(p_lvl[:, 1] - y_med) < 3.5 * y_mad
    xy = p_lvl[core_xy, :2]
    xy_c = xy - xy.mean(axis=0)
    _, _, Vt2 = np.linalg.svd(xy_c, full_matrices=False)
    dir_x = Vt2[0]
    if dir_x[0] < 0:
        dir_x = -dir_x
    yaw = math.atan2(dir_x[1], dir_x[0])
    R_yaw = Rotation.from_euler("z", -yaw).as_matrix()

    R_total = R_yaw @ R_lvl @ R_init
    p_all = (R_total @ (xyz - mu0).T).T

    # Shift so X starts at P02 = 0, Y centered at median, Z floor = 0
    x_shift = float(np.percentile(p_all[:, 0], 2))
    y_shift = float(np.median(p_all[:, 1]))
    z_shift = z_floor  # R_yaw leaves Z unchanged
    shift = np.array([x_shift, y_shift, z_shift], dtype=np.float64)
    p_all = p_all - shift
    t_total = -R_total @ mu0 - shift

    return p_all, R_total, t_total, {
        "corridor_length_raw": float(np.percentile(p_all[:, 0], 98) - np.percentile(p_all[:, 0], 2)),
        "floor_tilt_deg": float(math.degrees(math.acos(cos_a))),
    }


def dominant_peak_1d(vals: np.ndarray, bin_width: float, q_lo: float = 2.0, q_hi: float = 98.0) -> float:
    """Find robust 1D mode (dominant wall/floor/ceiling plane coordinate) via histogram + local median."""
    if len(vals) < 10:
        return float(np.median(vals)) if len(vals) > 0 else float("nan")
    lo, hi = np.percentile(vals, [q_lo, q_hi])
    if hi - lo < bin_width * 1.5:
        return float(np.median(vals))
    n_bins = int(np.clip(round((hi - lo) / bin_width), 8, 400))
    hist, edges = np.histogram(vals, bins=n_bins, range=(lo, hi))
    # Smooth histogram with [1, 2, 1] kernel to avoid binning artifacts
    if len(hist) >= 3:
        hist_s = np.convolve(hist, [0.25, 0.5, 0.25], mode="same")
    else:
        hist_s = hist
    pk = int(np.argmax(hist_s))
    center = 0.5 * (edges[pk] + edges[pk + 1])
    band = vals[np.abs(vals - center) <= 1.5 * bin_width]
    return float(np.median(band)) if len(band) >= 5 else float(center)


def filter_corridor_core(xyz_canon: np.ndarray, wall_margin_frac: float = 0.14):
    """Separate main corridor shell from open-doorway / glass classroom penetration rays.
    Works in canonical corridor frame (X=longitudinal, Y=lateral, Z=height with Z_floor=0).
    Returns boolean mask of corridor-core points and estimated (y_left, y_right, z_floor, z_ceil).
    """
    z_hi = float(np.percentile(xyz_canon[:, 2], 95))
    z_lo = float(np.percentile(xyz_canon[:, 2], 5))
    H_est = max(z_hi - z_lo, 0.2)
    bw = max(0.02, 0.015 * H_est)

    z_floor = dominant_peak_1d(xyz_canon[xyz_canon[:, 2] < z_lo + 0.35 * H_est, 2], bw)
    z_ceil = dominant_peak_1d(xyz_canon[xyz_canon[:, 2] > z_lo + 0.65 * H_est, 2], bw)
    H = max(z_ceil - z_floor, 0.2)

    mid = (xyz_canon[:, 2] > z_floor + 0.22 * H) & (xyz_canon[:, 2] < z_floor + 0.78 * H)
    y_mid = xyz_canon[mid, 1]
    # Use symmetric quantile midpoint (NOT median!) so a denser single wall cannot pull y_c onto itself!
    y_c = 0.5 * float(np.percentile(y_mid, 15) + np.percentile(y_mid, 85))
    y_gap = 0.15 * H
    left_c = y_mid[y_mid < y_c - y_gap]
    right_c = y_mid[y_mid > y_c + y_gap]
    y_left = dominant_peak_1d(left_c if len(left_c) >= 30 else y_mid[y_mid < y_c], bw, q_lo=10.0, q_hi=98.0)
    y_right = dominant_peak_1d(right_c if len(right_c) >= 30 else y_mid[y_mid > y_c], bw, q_lo=2.0, q_hi=90.0)
    W = max(y_right - y_left, 0.2)

    ym = wall_margin_frac * W
    zm = wall_margin_frac * H
    core = (
        (xyz_canon[:, 1] >= y_left - ym) & (xyz_canon[:, 1] <= y_right + ym)
        & (xyz_canon[:, 2] >= z_floor - zm) & (xyz_canon[:, 2] <= z_ceil + zm)
    )
    return core, {"y_left": y_left, "y_right": y_right, "W_est": W, "z_floor": z_floor, "z_ceil": z_ceil, "H_est": H}


# =============================================================================
# 3. Metric Suite 1: No-Reference Cross-Sectional Scale Tapering Index (CSTI)
# =============================================================================
def compute_no_reference_csti(xyz: np.ndarray, n_slices: int = 24, trim_frac: float = 0.08):
    """Compute GT-free Cross-Sectional Scale Tapering Index (CSTI) + Wall/Floor Planarity.
    Completely invariant to unknown initial monocular scale s_0!
    """
    p, _, _, canon_meta = align_to_canonical_corridor(xyz)
    x_min, x_max = np.percentile(p[:, 0], [100 * trim_frac, 100 * (1.0 - trim_frac)])
    L = max(float(x_max - x_min), 1e-3)
    # Estimate global corridor scale (for scale-adaptive bin widths)
    _, box = filter_corridor_core(p)
    H_glob, W_glob = box["H_est"], box["W_est"]
    bw = max(0.015, 0.014 * H_glob)

    centers = np.linspace(x_min + 0.5 * (L / n_slices), x_max - 0.5 * (L / n_slices), n_slices)
    half_win = max(L / n_slices, 0.04 * L)

    xs, Ws, Hs, planarity_errs = [], [], [], []
    for xc in centers:
        m = np.abs(p[:, 0] - xc) <= half_win
        if m.sum() < 250:
            continue
        sub = p[m]
        # Reject extreme doorway rays far outside +/- 1.15*W_glob from local slice corridor midpoint
        y_loc_c = 0.5 * float(np.percentile(sub[:, 1], 15) + np.percentile(sub[:, 1], 85))
        sub_c = sub[np.abs(sub[:, 1] - y_loc_c) < 1.15 * W_glob]
        if len(sub_c) < 150:
            continue

        z_lo_s, z_hi_s = np.percentile(sub_c[:, 2], [5, 95])
        z_mid_s = 0.5 * (z_lo_s + z_hi_s)
        low_z = sub_c[sub_c[:, 2] < z_mid_s, 2]
        high_z = sub_c[sub_c[:, 2] >= z_mid_s, 2]
        if len(low_z) < 30 or len(high_z) < 30:
            continue
        zf = dominant_peak_1d(low_z, bw)
        zc = dominant_peak_1d(high_z, bw)
        H_i = zc - zf
        if H_i <= 0.3 * H_glob or H_i >= 2.2 * H_glob:
            continue

        mid_band = (sub_c[:, 2] > zf + 0.22 * H_i) & (sub_c[:, 2] < zf + 0.78 * H_i)
        ym = sub_c[mid_band, 1]
        if len(ym) < 60:
            continue
        ym_c = 0.5 * float(np.percentile(ym, 15) + np.percentile(ym, 85))
        y_gap_s = 0.12 * H_i
        left_y = ym[ym < ym_c - y_gap_s]
        right_y = ym[ym > ym_c + y_gap_s]
        if len(left_y) < 25 or len(right_y) < 25:
            left_y = ym[ym < ym_c]
            right_y = ym[ym > ym_c]
        if len(left_y) < 25 or len(right_y) < 25:
            continue
        # Use inner-biased percentiles (q_lo=15 for left, q_hi=85 for right) to ignore open doorways
        yl = dominant_peak_1d(left_y, bw, q_lo=15.0, q_hi=98.0)
        yr = dominant_peak_1d(right_y, bw, q_lo=2.0, q_hi=85.0)
        W_i = yr - yl
        if W_i <= 0.3 * W_glob or W_i >= 2.2 * W_glob:
            continue

        xs.append(float(xc))
        Ws.append(float(W_i))
        Hs.append(float(H_i))

        # Local plane-fit residual (MOM-like baseline on floor + ceiling + walls)
        res_f = np.abs(low_z - zf)
        res_c = np.abs(high_z - zc)
        res_l = np.abs(left_y - yl)
        res_r = np.abs(right_y - yr)
        in_res = np.concatenate([
            res_f[res_f < 0.08 * H_i], res_c[res_c < 0.08 * H_i],
            res_l[res_l < 0.08 * W_i], res_r[res_r < 0.08 * W_i],
        ])
        if len(in_res) > 20:
            planarity_errs.append(float(np.sqrt(np.mean(in_res**2))))

    xs = np.array(xs, dtype=np.float64)
    Ws = np.array(Ws, dtype=np.float64)
    Hs = np.array(Hs, dtype=np.float64)

    if len(xs) < 4:
        return {"valid": False, "n_slices": int(len(xs))}

    # Dimensionless cross-sectional scale proxy s_perp(x), normalized to median = 1.0
    area_sqrt = np.sqrt(Ws * Hs)
    s_perp = area_sqrt / float(np.median(area_sqrt))
    log_s = np.log(s_perp)

    # Robust Theil-Sen slope of log(s_perp) vs x (in % per 10m; or per 10% of corridor length if unscaled)
    # Normalize x to real meters if corridor length is ~metric (10-150m), else express per 10% span too
    slopes = []
    for i in range(len(xs)):
        for j in range(i + 1, len(xs)):
            dx = xs[j] - xs[i]
            if dx > 0.15 * L:
                slopes.append((log_s[j] - log_s[i]) / dx)
    slope_per_unit = float(np.median(slopes)) if slopes else 0.0
    # Normalized slope over entire corridor length (100% scale-invariant!)
    csti_total_drift_pct = abs(slope_per_unit * L) * 100.0
    csti_slope_pct_per_10m = slope_per_unit * 10.0 * 100.0
    csti_span = float(np.percentile(s_perp, 95) / max(np.percentile(s_perp, 5), 1e-6))
    # Total variation of log(s_perp) over corridor (catches shrink-then-expand oscillation!)
    csti_tv_total_pct = float(np.sum(np.abs(np.diff(log_s))) * 100.0)
    csti_tv_pct_per_10m = float((10.0 / max(xs[-1] - xs[0], 1e-6)) * np.sum(np.abs(np.diff(log_s))) * 100.0)

    W_cv_pct = float((np.std(Ws) / np.median(Ws)) * 100.0)
    H_cv_pct = float((np.std(Hs) / np.median(Hs)) * 100.0)
    # Normalized planarity (relative to ceiling height, AND in cm assuming metric)
    planarity_m = float(np.median(planarity_errs)) if planarity_errs else float("nan")
    planarity_rel_pct = float((planarity_m / np.median(Hs)) * 100.0) if np.isfinite(planarity_m) else float("nan")

    return {
        "valid": True,
        "n_slices": int(len(xs)),
        "corridor_length_raw": canon_meta["corridor_length_raw"],
        "floor_tilt_deg": canon_meta["floor_tilt_deg"],
        "median_width": float(np.median(Ws)),
        "median_height": float(np.median(Hs)),
        "W_cv_pct": W_cv_pct,
        "H_cv_pct": H_cv_pct,
        "CSTI_slope_pct_per_10m": csti_slope_pct_per_10m,
        "CSTI_total_linear_drift_pct": csti_total_drift_pct,
        "CSTI_span_ratio": csti_span,
        "CSTI_tv_total_pct": csti_tv_total_pct,
        "CSTI_tv_pct_per_10m": csti_tv_pct_per_10m,
        "planarity_rmse_cm": planarity_m * 100.0,
        "planarity_rel_pct": planarity_rel_pct,
        "profile": {
            "x": xs.tolist(),
            "W": Ws.tolist(),
            "H": Hs.tolist(),
            "s_perp": s_perp.tolist(),
        },
    }


# =============================================================================
# 4. Metric Suite 2: Reference-Based Local Scale-Field Decomposition (LSDF)
# =============================================================================
def weighted_umeyama(src: np.ndarray, dst: np.ndarray, weights: np.ndarray, allow_scale: bool):
    w = weights / max(float(weights.sum()), 1e-12)
    mu_s = (w[:, None] * src).sum(axis=0)
    mu_d = (w[:, None] * dst).sum(axis=0)
    X = src - mu_s
    Y = dst - mu_d
    cov = (Y * w[:, None]).T @ X
    U, S, Vt = np.linalg.svd(cov)
    D = np.eye(3)
    if np.linalg.det(U @ Vt) < 0:
        D[-1, -1] = -1.0
    R = U @ D @ Vt
    if allow_scale:
        var_s = float(np.sum(w * np.sum(X * X, axis=1)))
        scale = float(np.sum(S * np.diag(D)) / max(var_s, 1e-12))
    else:
        scale = 1.0
    t = mu_d - scale * (R @ mu_s)
    return scale, R, t


def icp_register(src_pts: np.ndarray, dst_tree: cKDTree, dst_pts: np.ndarray,
                 allow_scale: bool = False, init_s: float = 1.0,
                 init_R: np.ndarray = None, init_t: np.ndarray = None,
                 schedule=(0.8, 0.4, 0.2, 0.12), iters: int = 8,
                 max_pts: int = 15000, scale_bounds=(0.65, 1.55),
                 max_rot_deg: float = 20.0, max_trans_m: float = 2.5):
    """Guarded point-to-point Huber ICP in SE(3) or Sim(3)."""
    s = float(init_s)
    R = np.eye(3) if init_R is None else init_R.copy()
    t = np.zeros(3) if init_t is None else init_t.copy()
    R0, t0 = R.copy(), t.copy()

    if len(src_pts) > max_pts:
        rng = np.random.default_rng(42)
        src = src_pts[rng.choice(len(src_pts), max_pts, replace=False)]
    else:
        src = src_pts

    for thresh in schedule:
        for it in range(iters):
            cur = (s * (R @ src.T).T) + t
            d, idx = dst_tree.query(cur, workers=-1)
            mask = d < thresh
            if mask.sum() < 120:
                break
            s_in = src[mask]
            d_in = dst_pts[idx[mask]]
            huber = max(0.05, thresh * 0.35)
            w = np.where(d[mask] < huber, 1.0, huber / np.maximum(d[mask], 1e-6))
            s_new, R_new, t_new = weighted_umeyama(s_in, d_in, w, allow_scale=allow_scale)
            rot_d = float(np.degrees(np.linalg.norm(Rotation.from_matrix(R0.T @ R_new).as_rotvec())))
            trans_d = float(np.linalg.norm(t_new - t0))
            if allow_scale and (s_new < scale_bounds[0] * init_s or s_new > scale_bounds[1] * init_s):
                break
            if rot_d > max_rot_deg or trans_d > max_trans_m:
                break
            step = np.linalg.norm(t_new - t) + abs(s_new - s)
            s, R, t = s_new, R_new, t_new
            if step < 1e-4 and it >= 2:
                break

    cur = (s * (R @ src.T).T) + t
    d_final, _ = dst_tree.query(cur, workers=-1)
    return s, R, t, {
        "median_m": float(np.median(d_final)),
        "mean_m": float(np.mean(d_final)),
        "rmse_m": float(np.sqrt(np.mean(d_final**2))),
        "p90_m": float(np.percentile(d_final, 90)),
        "frac_10cm": float((d_final < 0.10).mean()),
        "frac_15cm": float((d_final < 0.15).mean()),
    }


def compute_lsdf_against_ref(test_xyz: np.ndarray, ref_xyz: np.ndarray,
                             allow_global_scale: bool = True,
                             win_len_m: float = 10.0, step_m: float = 3.0,
                             mask_doorways: bool = True, already_aligned: bool = True):
    """Map-Centric Local Scale-Field Decomposition (LSDF) against a Reference point cloud.
    - Maps both clouds into Reference's canonical corridor frame.
    - Separates doorway penetration rays so C2C/P90 reflect true corridor geometry.
    - Estimates sliding-window local SE(3) vs local Sim(3) -> decomposes global error into:
        (1) Rigid-Bending Share, (2) Pure Scale-Drift Share (SRER), (3) Local Noise Share.
    - Estimates both transverse scale s_perp(x) and longitudinal scale s_par(x) -> Anisotropic Scale Index (ASI).
    """
    ref_c, R_ref, t_ref, _ = align_to_canonical_corridor(ref_xyz)
    if already_aligned:
        test_c = (R_ref @ test_xyz.T).T + t_ref
    else:
        # Bring unaligned / arbitrary-scale test cloud into approximate canonical frame first
        test_c, _, _, _ = align_to_canonical_corridor(test_xyz)
        # Match median corridor height/length roughly if global scale allowed
        if allow_global_scale:
            _, ref_box = filter_corridor_core(ref_c)
            _, tst_box = filter_corridor_core(test_c)
            s0 = ref_box["H_est"] / max(tst_box["H_est"], 1e-4)
            test_c = test_c * s0
        # Check X-direction flip (0 deg vs 180 deg yaw) via coarse ICP residual
        ref_tree_tmp = cKDTree(ref_c)
        _, _, _, st_fwd = icp_register(test_c, ref_tree_tmp, ref_c, allow_scale=allow_global_scale,
                                       schedule=(2.0, 1.0, 0.5), iters=5, max_trans_m=10.0, max_rot_deg=35.0)
        R_flip = Rotation.from_euler("z", math.pi).as_matrix()
        x_mid = float(np.median(ref_c[:, 0]))
        test_flip = (R_flip @ test_c.T).T + np.array([2 * x_mid, 0.0, 0.0])
        _, _, _, st_rev = icp_register(test_flip, ref_tree_tmp, ref_c, allow_scale=allow_global_scale,
                                       schedule=(2.0, 1.0, 0.5), iters=5, max_trans_m=10.0, max_rot_deg=35.0)
        if st_rev["median_m"] < st_fwd["median_m"]:
            test_c = test_flip

    # Corridor core masking (removes classroom doorway wedges)
    ref_core_mask, ref_box = filter_corridor_core(ref_c)
    ref_eval = ref_c[ref_core_mask] if mask_doorways else ref_c
    ref_tree_eval = cKDTree(ref_eval)
    ref_tree_raw = cKDTree(ref_c)

    # Global alignment (Sim(3) if monocular/allowed, else SE(3))
    s_g, R_g, t_g, _ = icp_register(
        test_c, ref_tree_eval, ref_eval, allow_scale=allow_global_scale,
        schedule=(1.5, 0.8, 0.4, 0.2), iters=8, max_pts=25000, max_trans_m=6.0, max_rot_deg=25.0
    )
    test_g = (s_g * (R_g @ test_c.T).T) + t_g

    # Evaluate raw vs corridor-core global C2C
    d_raw, _ = ref_tree_raw.query(test_g[::max(1, len(test_g) // 30000)], workers=-1)
    if mask_doorways:
        # Filter test cloud by same corridor cross-section box (generous 2.0x width so bent/tapered maps stay included!)
        W, H = ref_box["W_est"], ref_box["H_est"]
        tst_core_mask = (
            (test_g[:, 1] >= ref_box["y_left"] - 0.65 * W) & (test_g[:, 1] <= ref_box["y_right"] + 0.65 * W)
            & (test_g[:, 2] >= ref_box["z_floor"] - 0.65 * H) & (test_g[:, 2] <= ref_box["z_ceil"] + 0.65 * H)
        )
        test_eval = test_g[tst_core_mask] if tst_core_mask.sum() > 500 else test_g
    else:
        test_eval = test_g

    d_core, _ = ref_tree_eval.query(test_eval[::max(1, len(test_eval) // 30000)], workers=-1)
    global_stats_raw = {
        "median_m": float(np.median(d_raw)), "p90_m": float(np.percentile(d_raw, 90)),
        "frac_10cm": float((d_raw < 0.10).mean()), "frac_15cm": float((d_raw < 0.15).mean()),
    }
    global_stats_core = {
        "median_m": float(np.median(d_core)), "mean_m": float(np.mean(d_core)),
        "rmse_m": float(np.sqrt(np.mean(d_core**2))), "p90_m": float(np.percentile(d_core, 90)),
        "frac_10cm": float((d_core < 0.10).mean()), "frac_15cm": float((d_core < 0.15).mean()),
    }

    # Sliding-window local decomposition along corridor X
    x_lo = max(float(np.percentile(ref_eval[:, 0], 4)), float(np.percentile(test_eval[:, 0], 4)))
    x_hi = min(float(np.percentile(ref_eval[:, 0], 96)), float(np.percentile(test_eval[:, 0], 96)))
    half_w = 0.5 * win_len_m
    centers = np.arange(x_lo + half_w, x_hi - half_w + 1e-6, step_m)
    if len(centers) < 3:
        centers = np.linspace(x_lo + half_w * 0.5, x_hi - half_w * 0.5, 5)

    win_records = []
    bw = max(0.02, 0.015 * ref_box["H_est"])
    for xc in centers:
        mt = np.abs(test_eval[:, 0] - xc) <= half_w
        mr = np.abs(ref_eval[:, 0] - xc) <= (half_w + 2.5)
        if mt.sum() < 300 or mr.sum() < 300:
            continue
        pt_w = test_eval[mt]
        pr_w = ref_eval[mr]
        # Center around local window origin (xc, 0, H/2) so local scale acts around window center, not global origin!
        origin = np.array([xc, 0.5 * (ref_box["y_left"] + ref_box["y_right"]),
                           0.5 * (ref_box["z_floor"] + ref_box["z_ceil"])])
        pt_loc = pt_w - origin
        pr_loc = pr_w - origin
        pr_tree = cKDTree(pr_loc)

        # (a) Raw window error (before local refinement)
        d_glob_w, _ = pr_tree.query(pt_loc[::max(1, len(pt_loc) // 6000)], workers=-1)
        e_glob = float(np.mean(d_glob_w))

        # (b) Local SE(3) only (removes local rigid bending / roll / translation shift)
        _, R_se3, t_se3, st_se3 = icp_register(
            pt_loc, pr_tree, pr_loc, allow_scale=False,
            schedule=(0.8, 0.4, 0.2, 0.12), iters=7, max_pts=6000, max_rot_deg=20.0, max_trans_m=2.5
        )
        e_se3 = st_se3["mean_m"]
        euler_deg = Rotation.from_matrix(R_se3).as_euler("xyz", degrees=True)  # roll(x), pitch(y), yaw(z)

        # (c) Local Sim(3) (initialized from local SE(3) -> isolates PURE local scale drift!)
        s_loc, R_sim, t_sim, st_sim = icp_register(
            pt_loc, pr_tree, pr_loc, allow_scale=True,
            init_s=1.0, init_R=R_se3, init_t=t_se3,
            schedule=(0.4, 0.22, 0.12), iters=8, max_pts=6000, scale_bounds=(0.7, 1.45),
            max_rot_deg=12.0, max_trans_m=1.5
        )
        e_sim = min(st_sim["mean_m"], e_se3)  # Sim(3) is a superset of SE(3)

        # (d) Direct transverse cross-section scale ratio s_perp = sqrt((W_test*H_test)/(W_ref*H_ref))
        # Using SE(3)-leveled test window so roll/bend doesn't inflate W/H!
        pt_se3 = (R_se3 @ pt_loc.T).T + t_se3
        def _slice_wh(arr):
            zf = dominant_peak_1d(arr[arr[:, 2] < 0, 2], bw)
            zc = dominant_peak_1d(arr[arr[:, 2] >= 0, 2], bw)
            h = max(zc - zf, 0.2)
            mid = (arr[:, 2] > zf + 0.22 * h) & (arr[:, 2] < zf + 0.78 * h)
            ym = arr[mid, 1]
            if len(ym) < 40:
                return float("nan"), float("nan")
            yl = dominant_peak_1d(ym[ym < 0], bw, q_lo=12.0, q_hi=98.0)
            yr = dominant_peak_1d(ym[ym >= 0], bw, q_lo=2.0, q_hi=88.0)
            return max(yr - yl, 0.2), h

        wt, ht = _slice_wh(pt_se3)
        wr, hr = _slice_wh(pr_loc)
        # s_perp_map = test_size / ref_size (inverse of correction factor s_loc!)
        if np.isfinite(wt) and np.isfinite(wr) and wt > 0.2 and wr > 0.2:
            s_perp_map = float(math.sqrt((wt * ht) / (wr * hr)))
        else:
            s_perp_map = float(1.0 / max(s_loc, 1e-6))

        # Note: s_loc maps test -> ref (ref ≈ s_loc * test), so the map's own scale relative to ref is s_map = 1 / s_loc!
        s_map_iso = float(1.0 / max(s_loc, 1e-6))
        win_records.append({
            "x_m": float(xc),
            "s_map_iso": s_map_iso,
            "s_perp_map": s_perp_map,
            "dx_shift_m": float(t_se3[0]),
            "roll_deg": float(euler_deg[0]),
            "pitch_deg": float(euler_deg[1]),
            "yaw_deg": float(euler_deg[2]),
            "e_glob_m": e_glob,
            "e_se3_m": e_se3,
            "e_sim3_m": e_sim,
        })

    if len(win_records) < 2:
        return {"valid": False, "global_raw": global_stats_raw, "global_core": global_stats_core}

    xs = np.array([r["x_m"] for r in win_records])
    s_iso = np.array([r["s_map_iso"] for r in win_records])
    s_perp = np.array([r["s_perp_map"] for r in win_records])
    dx_shift = np.array([r["dx_shift_m"] for r in win_records])
    e_glob_arr = np.array([r["e_glob_m"] for r in win_records])
    e_se3_arr = np.array([r["e_se3_m"] for r in win_records])
    e_sim_arr = np.array([r["e_sim3_m"] for r in win_records])

    # Longitudinal scale s_par via 1D Architectural Lateral-Signature Cross-Correlation!
    # Standard 3D ICP slides along featureless corridor walls; doorways/alcoves/pillars create
    # sharp 1D peaks along X in lateral extent f(x) = P95(|Y - yc|) that lock longitudinal stretch s_par.
    def _arch_profile(pts_arr: np.ndarray, x_grid: np.ndarray, half_bin: float = 0.25):
        yc = 0.5 * (ref_box["y_left"] + ref_box["y_right"])
        W_nom = max(ref_box["W_est"], 0.2)
        prof = np.zeros(len(x_grid), dtype=np.float64)
        for bi, xg in enumerate(x_grid):
            m = np.abs(pts_arr[:, 0] - xg) <= half_bin
            if m.sum() >= 15:
                dy = np.abs(pts_arr[m, 1] - yc)
                # Cap at 0.35m so LiDAR classroom penetration rays and visual alcoves share identical bounded amplitude
                prof[bi] = float(np.clip(np.percentile(dy, 95) - 0.5 * W_nom, 0.0, 0.35))
        if len(prof) >= 5:
            prof = np.convolve(prof, [0.2, 0.6, 0.2], mode="same")
        return prof

    x_prof_lo = float(np.percentile(ref_c[:, 0], 4))
    x_prof_hi = float(np.percentile(ref_c[:, 0], 96))
    x_grid = np.arange(x_prof_lo, x_prof_hi, 0.25)
    f_ref = _arch_profile(ref_c, x_grid)
    f_ref_z = f_ref - f_ref.mean()
    f_ref_norm = float(np.linalg.norm(f_ref_z)) + 1e-9

    # Grid search optimal longitudinal stretch s_par_glob (test_x = s_par * ref_x + b)
    best_ncc = -2.0
    s_par_glob = 1.0
    if f_ref_norm > 1e-3 and len(x_grid) >= 20:
        x_mid_p = 0.5 * (x_prof_lo + x_prof_hi)
        f_tst_base = _arch_profile(test_g, x_grid)
        for cand_s in np.linspace(0.80, 1.25, 91):
            for shift_x in np.linspace(-2.5, 2.5, 21):
                x_q = x_mid_p + cand_s * (x_grid - x_mid_p) + shift_x
                f_q = np.interp(x_q, x_grid, f_tst_base, left=0.0, right=0.0)
                f_qz = f_q - f_q.mean()
                denom = f_ref_norm * (float(np.linalg.norm(f_qz)) + 1e-9)
                ncc = float(np.dot(f_ref_z, f_qz) / denom)
                if ncc > best_ncc:
                    best_ncc = ncc
                    s_par_glob = float(cand_s)

    # Also compute end-to-end corridor span ratio L_test / L_ref (robust when both cover full corridor)
    L_ref_span = max(float(np.percentile(ref_eval[:, 0], 98) - np.percentile(ref_eval[:, 0], 2)), 1e-3)
    L_tst_span = max(float(np.percentile(test_eval[:, 0], 98) - np.percentile(test_eval[:, 0], 2)), 1e-3)
    s_par_span = float(L_tst_span / L_ref_span)

    # Use architectural NCC s_par when confident (>0.50); otherwise fall back to corridor span ratio
    s_par_eff = float(s_par_glob) if best_ncc > 0.50 else s_par_span
    s_par = np.full_like(s_perp, s_par_eff)

    span_L = max(float(xs[-1] - xs[0]), 1e-3)
    log_s_iso = np.log(s_iso)
    log_s_perp = np.log(s_perp)

    isd_iso_pct_per_10m = float((10.0 / span_L) * np.sum(np.abs(np.diff(log_s_iso))) * 100.0)
    isd_perp_pct_per_10m = float((10.0 / span_L) * np.sum(np.abs(np.diff(log_s_perp))) * 100.0)
    scale_span_iso = float(s_iso.max() / max(s_iso.min(), 1e-6))
    scale_span_perp = float(s_perp.max() / max(s_perp.min(), 1e-6))
    # Anisotropic Scale Index: |log(s_par_eff / median(s_perp))| in %
    s_perp_med = float(np.median(s_perp))
    asi_pct = float(abs(math.log(max(s_par_eff, 1e-6) / max(s_perp_med, 1e-6))) * 100.0)

    # Global Error Decomposition (sums to 100%)
    E_g = max(float(np.mean(e_glob_arr)), 1e-6)
    E_se3 = min(float(np.mean(e_se3_arr)), E_g)
    E_sim = min(float(np.mean(e_sim_arr)), E_se3)
    rigid_share_pct = float(((E_g - E_se3) / E_g) * 100.0)
    scale_share_pct = float(((E_se3 - E_sim) / E_g) * 100.0)  # SRER!
    noise_share_pct = float((E_sim / E_g) * 100.0)

    return {
        "valid": True,
        "global_scale_to_ref": float(s_g),
        "global_raw": global_stats_raw,
        "global_core": global_stats_core,
        "ISD_iso_pct_per_10m": isd_iso_pct_per_10m,
        "ISD_perp_pct_per_10m": isd_perp_pct_per_10m,
        "scale_span_iso": scale_span_iso,
        "scale_span_perp": scale_span_perp,
        "s_par_arch": float(s_par_eff),
        "s_par_arch_ncc": float(best_ncc),
        "s_perp_median": s_perp_med,
        "ASI_anisotropic_pct": asi_pct,
        "max_abs_roll_deg": float(np.max(np.abs([r["roll_deg"] for r in win_records]))),
        "error_decomposition_pct": {
            "rigid_bending_pct": rigid_share_pct,
            "pure_scale_drift_SRER_pct": scale_share_pct,
            "local_noise_pct": noise_share_pct,
            "mean_e_glob_cm": E_g * 100.0,
            "mean_e_se3_cm": E_se3 * 100.0,
            "mean_e_sim3_cm": E_sim * 100.0,
        },
        "windows": {
            "x_m": xs.tolist(),
            "s_map_iso": s_iso.tolist(),
            "s_perp_map": s_perp.tolist(),
            "s_par_map": s_par.tolist(),
            "dx_shift_m": dx_shift.tolist(),
            "roll_deg": [r["roll_deg"] for r in win_records],
            "e_glob_cm": (e_glob_arr * 100.0).tolist(),
            "e_se3_cm": (e_se3_arr * 100.0).tolist(),
            "e_sim3_cm": (e_sim_arr * 100.0).tolist(),
        },
    }


# =============================================================================
# 5. Metric Suite 3: Inter-Submap Seam Consistency (Overlap Error)
# =============================================================================
def compute_submap_seam_consistency(submap_pcds: list, ref_R: np.ndarray, ref_t: np.ndarray, ref_box: dict):
    """Measure overlap-region C2C consistency between adjacent submaps (sub_k <-> sub_{k+1})."""
    if len(submap_pcds) < 2:
        return {"valid": False}
    clouds = []
    for p in submap_pcds:
        xyz = voxel_downsample(read_pcd(p), 0.05)
        xyz_c = (ref_R @ xyz.T).T + ref_t
        W, H = ref_box["W_est"], ref_box["H_est"]
        m = (
            (xyz_c[:, 1] >= ref_box["y_left"] - 0.25 * W) & (xyz_c[:, 1] <= ref_box["y_right"] + 0.25 * W)
            & (xyz_c[:, 2] >= ref_box["z_floor"] - 0.25 * H) & (xyz_c[:, 2] <= ref_box["z_ceil"] + 0.25 * H)
        )
        clouds.append((p.stem, xyz_c[m] if m.sum() > 200 else xyz_c))

    pairs = []
    for k in range(len(clouds) - 1):
        na, pa = clouds[k]
        nb, pb = clouds[k + 1]
        x_ov_lo = max(float(np.percentile(pa[:, 0], 2)), float(np.percentile(pb[:, 0], 2)))
        x_ov_hi = min(float(np.percentile(pa[:, 0], 98)), float(np.percentile(pb[:, 0], 98)))
        if x_ov_hi - x_ov_lo < 1.0:
            continue
        oa = pa[(pa[:, 0] >= x_ov_lo) & (pa[:, 0] <= x_ov_hi)]
        ob = pb[(pb[:, 0] >= x_ov_lo) & (pb[:, 0] <= x_ov_hi)]
        if len(oa) < 100 or len(ob) < 100:
            continue
        da, _ = cKDTree(ob).query(oa[::max(1, len(oa) // 15000)], workers=-1)
        db, _ = cKDTree(oa).query(ob[::max(1, len(ob) // 15000)], workers=-1)
        d_sym = np.concatenate([da, db])
        pairs.append({
            "pair": f"{na}<->{nb}",
            "overlap_x_m": float(x_ov_hi - x_ov_lo),
            "seam_median_cm": float(np.median(d_sym) * 100.0),
            "seam_p90_cm": float(np.percentile(d_sym, 90) * 100.0),
            "seam_frac_10cm": float((d_sym < 0.10).mean()),
        })
    if not pairs:
        return {"valid": False}
    return {
        "valid": True,
        "mean_seam_median_cm": float(np.mean([p["seam_median_cm"] for p in pairs])),
        "max_seam_median_cm": float(np.max([p["seam_median_cm"] for p in pairs])),
        "pairs": pairs,
    }


# =============================================================================
# 6. Publication-Ready 4-Panel Visualization & Markdown Report
# =============================================================================
def save_comparison_figure(results: dict, out_path: Path, title: str):
    if not HAS_MATPLOTLIB:
        print(f"  [SKIP PLOT] matplotlib not installed; JSON & Markdown saved instead of {out_path.name}")
        return
    names = list(results.keys())
    colors = plt.cm.tab10(np.linspace(0, 0.9, max(len(names), 1)))
    fig, axes = plt.subplots(2, 2, figsize=(16, 10))

    # Panel 1: No-Reference CSTI Cross-Section Scale Profile s_perp(x)
    ax = axes[0, 0]
    ax.axhline(1.0, color="black", ls="--", lw=1.0, alpha=0.6)
    for c, name in zip(colors, names):
        nr = results[name].get("no_ref_csti", {})
        if nr.get("valid"):
            prof = nr["profile"]
            x_norm = np.array(prof["x"])
            x_norm = x_norm - x_norm[0]
            ax.plot(x_norm, prof["s_perp"], "-o", ms=3, lw=1.8, color=c,
                    label=f"{name} (span={nr['CSTI_span_ratio']:.3f}, slope={nr['CSTI_slope_pct_per_10m']:+.1f}%/10m)")
    ax.set_title("1. No-Reference Cross-Section Scale Profile s_perp(x) [GT-Free]")
    ax.set_xlabel("Distance along Corridor (raw units / m)")
    ax.set_ylabel("Normalized Cross-Section Scale s_perp(x)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7.5)

    # Panel 2: Reference-Based Local Scale Field s(x) (Isotropic & Anisotropic)
    ax = axes[0, 1]
    ax.axhline(1.0, color="black", ls="--", lw=1.0, alpha=0.6)
    for c, name in zip(colors, names):
        lsdf = results[name].get("lsdf", {})
        if lsdf.get("valid"):
            w = lsdf["windows"]
            ax.plot(w["x_m"], w["s_perp_map"], "-o", ms=3.5, lw=1.8, color=c,
                    label=f"{name} s_perp (ISD={lsdf['ISD_perp_pct_per_10m']:.1f}%/10m, ASI={lsdf['ASI_anisotropic_pct']:.1f}%)")
            ax.plot(w["x_m"], w["s_par_map"], ":", lw=1.4, color=c, alpha=0.8)
    ax.set_title("2. Reference-Based Local Scale Field (Solid=s_perp, Dotted=s_par)")
    ax.set_xlabel("Corridor X (m)")
    ax.set_ylabel("Local Map Scale Relative to Ref")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7.5)

    # Panel 3: Error Decomposition Stacked Bar (Rigid vs Pure Scale Drift vs Local Noise)
    ax = axes[1, 0]
    valid_lsdf = [n for n in names if results[n].get("lsdf", {}).get("valid")]
    if valid_lsdf:
        x = np.arange(len(valid_lsdf))
        rigid_v = [results[n]["lsdf"]["error_decomposition_pct"]["rigid_bending_pct"] for n in valid_lsdf]
        scale_v = [results[n]["lsdf"]["error_decomposition_pct"]["pure_scale_drift_SRER_pct"] for n in valid_lsdf]
        noise_v = [results[n]["lsdf"]["error_decomposition_pct"]["local_noise_pct"] for n in valid_lsdf]
        ax.bar(x, scale_v, color="crimson", label="Pure Scale Drift (SRER %)")
        ax.bar(x, rigid_v, bottom=scale_v, color="steelblue", label="Rigid Bending / Roll (%)")
        ax.bar(x, noise_v, bottom=np.array(scale_v) + np.array(rigid_v), color="lightgray", label="Local Surface Noise (%)")
        for idx_i, n in enumerate(valid_lsdf):
            eg = results[n]["lsdf"]["error_decomposition_pct"]["mean_e_glob_cm"]
            ax.text(idx_i, 102, f"{eg:.1f}cm", ha="center", va="bottom", fontsize=8, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(valid_lsdf, rotation=20, ha="right", fontsize=8)
        ax.set_ylim(0, 114)
        ax.set_ylabel("Share of Total Map Error (%)")
        ax.legend(fontsize=8, loc="upper right")
    ax.set_title("3. Map Error Decomposition (Total Mean Error Annotated on Top)")
    ax.grid(True, axis="y", alpha=0.3)

    # Panel 4: CSTI vs Planarity (Demonstrates why MOM-like Planarity misses Scale Tapering!)
    ax = axes[1, 1]
    valid_nr = [n for n in names if results[n].get("no_ref_csti", {}).get("valid")]
    if valid_nr:
        x = np.arange(len(valid_nr))
        csti_tv = [results[n]["no_ref_csti"]["CSTI_total_linear_drift_pct"] for n in valid_nr]
        csti_sp = [(results[n]["no_ref_csti"]["CSTI_span_ratio"] - 1.0) * 100.0 for n in valid_nr]
        plan_rel = [results[n]["no_ref_csti"]["planarity_rel_pct"] for n in valid_nr]
        w_bar = 0.27
        ax.bar(x - w_bar, csti_tv, width=w_bar, color="darkorange", label="CSTI Linear Tapering (%)")
        ax.bar(x, csti_sp, width=w_bar, color="crimson", label="CSTI Span Excess (P95/P05 - 1, %)")
        ax.bar(x + w_bar, plan_rel, width=w_bar, color="slategray", label="Planarity RMSE / H (MOM-like, %)")
        ax.set_xticks(x)
        ax.set_xticklabels(valid_nr, rotation=20, ha="right", fontsize=8)
        ax.set_ylabel("Magnitude (%) - Lower is Better")
        ax.legend(fontsize=8)
    ax.set_title("4. No-Reference Diagnostics: CSTI vs MOM-like Planarity")
    ax.grid(True, axis="y", alpha=0.3)

    fig.suptitle(title, fontsize=13, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def write_markdown_summary(results: dict, out_path: Path, title: str):
    lines = [
        f"# {title}",
        "",
        "| Case | CSTI Drift (%) | CSTI Span (P95/P05) | CSTI TV (%) | Planarity (%H) | Core C2C Med / P90 (cm) | ISD_perp (%/10m) | s_par (NCC) | ASI (Aniso %) | Rigid % | **Scale SRER %** | Noise % |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for name, r in results.items():
        nr = r.get("no_ref_csti", {})
        ls = r.get("lsdf", {})
        c_dr = f"{nr['CSTI_total_linear_drift_pct']:.2f}%" if nr.get("valid") else "-"
        c_sp = f"{nr['CSTI_span_ratio']:.3f}" if nr.get("valid") else "-"
        c_tv = f"{nr['CSTI_tv_total_pct']:.2f}%" if nr.get("valid") else "-"
        pl = f"{nr['planarity_rel_pct']:.2f}%" if nr.get("valid") else "-"
        if ls.get("valid"):
            gc = ls["global_core"]
            ed = ls["error_decomposition_pct"]
            c2c = f"{gc['median_m']*100:.2f} / {gc['p90_m']*100:.2f}"
            isd = f"{ls['ISD_perp_pct_per_10m']:.2f}"
            spar = f"{ls.get('s_par_arch', 1.0):.3f} ({ls.get('s_par_arch_ncc', 0.0):.2f})"
            asi = f"{ls['ASI_anisotropic_pct']:.2f}%"
            rig = f"{ed['rigid_bending_pct']:.1f}%"
            srer = f"**{ed['pure_scale_drift_SRER_pct']:.1f}%**"
            noi = f"{ed['local_noise_pct']:.1f}%"
        else:
            c2c = isd = spar = asi = rig = srer = noi = "-"
        lines.append(f"| `{name}` | {c_dr} | {c_sp} | {c_tv} | {pl} | {c2c} | {isd} | {spar} | {asi} | {rig} | {srer} | {noi} |")
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# =============================================================================
# 7. Synthetic Corridor Self-Test (Mathematical Verification of All Metrics!)
# =============================================================================
def generate_synthetic_corridor(L: float = 55.0, W: float = 2.4, H: float = 3.15,
                                add_doorways: bool = True, seed: int = 0) -> np.ndarray:
    """Create realistic 55m corridor with floor, ceiling, walls, central alcove, and classroom doorway wedges."""
    rng = np.random.default_rng(seed)
    n_surf = 25000
    pts = []
    # Floor & Ceiling
    xf = rng.uniform(0, L, n_surf)
    yf = rng.uniform(-W / 2, W / 2, n_surf)
    pts.append(np.column_stack([xf, yf, rng.normal(0.0, 0.012, n_surf)]))
    pts.append(np.column_stack([xf, yf, H + rng.normal(0.0, 0.012, n_surf)]))
    # Left & Right walls
    xw = rng.uniform(0, L, n_surf)
    zw = rng.uniform(0, H, n_surf)
    pts.append(np.column_stack([xw, -W / 2 + rng.normal(0.0, 0.012, n_surf), zw]))
    pts.append(np.column_stack([xw, W / 2 + rng.normal(0.0, 0.012, n_surf), zw]))
    # Architectural landmarks along X (pillars/doorframes every 8m so longitudinal ICP locks X!)
    for xp in [8.0, 16.0, 27.0, 36.0, 46.0]:
        zp = rng.uniform(0, H, 1200)
        yp_side = rng.uniform(W / 2, W / 2 + 0.35, 1200)
        pts.append(np.column_stack([np.full(1200, xp) + rng.normal(0, 0.01, 1200), yp_side, zp]))
        pts.append(np.column_stack([np.full(1200, xp + 1.2) + rng.normal(0, 0.01, 1200), yp_side, zp]))
    # Classroom LiDAR penetration wedges (mimicking the red triangles seen in CloudCompare!)
    if add_doorways:
        for xd in [12.0, 22.0, 34.0, 44.0]:
            depth = rng.uniform(0.3, 4.5, 1500)
            xr = xd + rng.uniform(-0.4, 0.4, 1500) * (depth / 4.5)
            yr = W / 2 + depth
            zr = rng.uniform(0.0, 2.3, 1500)
            pts.append(np.column_stack([xr, yr, zr]))
    return np.concatenate(pts, axis=0)


def apply_synthetic_distortion(xyz: np.ndarray, mode: str, L: float = 55.0) -> np.ndarray:
    p = xyz.copy()
    u = np.clip(p[:, 0] / L, 0.0, 1.0)
    if mode == "clean":
        return p
    elif mode == "mono_taper_20pct":
        # Monocular isotropic scale tapering: 1.0 -> 0.80 along corridor (like 1116 DROID before!)
        # Also multiply by arbitrary unknown monocular scale 0.42 to verify scale-invariance!
        s_u = 1.0 - 0.20 * u
        # Integrate longitudinal coordinate ds/dx = s_u -> x' = L*(u - 0.10*u^2)
        p[:, 0] = L * (u - 0.10 * u**2)
        p[:, 1] = p[:, 1] * s_u
        p[:, 2] = p[:, 2] * s_u
        return 0.42 * p
    elif mode == "scale_oscillation":
        # Non-monotonic scale oscillation (like 1116 MASt3R: 1.0 -> 0.88 -> 1.04)
        s_u = 1.0 - 0.12 * np.sin(math.pi * u) + 0.04 * u
        p[:, 1] = p[:, 1] * s_u
        p[:, 2] = p[:, 2] * s_u
        return 0.75 * p
    elif mode == "pure_rigid_bend_roll":
        # ZERO scale drift, ONLY rigid corridor bending (0.6m) + 12 deg progressive roll twist!
        roll_rad = np.radians(12.0 * u)
        yc, zc = p[:, 1], p[:, 2] - 1.5
        p[:, 1] = yc * np.cos(roll_rad) - zc * np.sin(roll_rad) + 0.6 * (u**2)
        p[:, 2] = yc * np.sin(roll_rad) + zc * np.cos(roll_rad) + 1.5 + 0.35 * (u**2)
        return p
    elif mode == "lidar_aniso_x_compress":
        # LiDAR-like anisotropic degeneracy: cross-section W/H stays 100% metric, ONLY X compresses by 7%!
        p[:, 0] = p[:, 0] * 0.93
        return p
    raise ValueError(mode)


def run_self_test(out_dir: Path):
    print("================ RUNNING SYNTHETIC CORRIDOR SELF-TEST ================")
    ref = generate_synthetic_corridor(add_doorways=True, seed=0)
    base_clean = generate_synthetic_corridor(add_doorways=False, seed=1)

    cases = [
        ("01_Clean_NoDrift", "clean", False),
        ("02_Mono_IsoTaper_20pct", "mono_taper_20pct", True),
        ("03_Mono_ScaleOscillate", "scale_oscillation", True),
        ("04_Pure_RigidBendRoll", "pure_rigid_bend_roll", False),
        ("05_LiDAR_AnisoX_7pct", "lidar_aniso_x_compress", False),
    ]
    results = {}
    for label, mode, allow_gscale in cases:
        tst = apply_synthetic_distortion(base_clean, mode)
        nr = compute_no_reference_csti(tst)
        ls = compute_lsdf_against_ref(tst, ref, allow_global_scale=allow_gscale, already_aligned=(not allow_gscale))
        results[label] = {"no_ref_csti": nr, "lsdf": ls}
        ed = ls["error_decomposition_pct"]
        print(
            f"  [{label:24s}] CSTI_drift={nr['CSTI_total_linear_drift_pct']:5.2f}%, span={nr['CSTI_span_ratio']:.3f}, "
            f"planarity={nr['planarity_rel_pct']:.2f}%H | "
            f"ISD={ls['ISD_perp_pct_per_10m']:.2f}%/10m, s_par={ls['s_par_arch']:.3f}(ncc={ls['s_par_arch_ncc']:.2f}), ASI={ls['ASI_anisotropic_pct']:.2f}% | "
            f"Rigid={ed['rigid_bending_pct']:4.1f}%, Scale(SRER)={ed['pure_scale_drift_SRER_pct']:4.1f}%, Noise={ed['local_noise_pct']:4.1f}%"
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "selftest_report.json").write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n")
    write_markdown_summary(results, out_dir / "selftest_summary.md", "Synthetic Verification: Map-Centric Scale Drift Metrics")
    save_comparison_figure(results, out_dir / "selftest_analysis.png", "Synthetic Verification: CSTI & LSDF Scale Drift Decomposition")
    print(f"[SAVED] {out_dir / 'selftest_analysis.png'} & selftest_summary.md")


# =============================================================================
# 8. Real Benchmark Runner (1116 + loop + Cross-Session 1116 <-> loop)
# =============================================================================
def run_maptest_benchmark(map_root: Path, out_dir: Path, extra_specs: list):
    out_dir.mkdir(parents=True, exist_ok=True)

    # Independent Metric Reference: 1116 FAST-LIVO2 (straight corridor, zero 180-deg turn blowup!)
    ref_1116_path = map_root / "1116/FASTLIVO2/1116_FASTLIVO2_merged.pcd"
    if not ref_1116_path.exists():
        raise FileNotFoundError(f"Reference PCD not found: {ref_1116_path}")
    print(f"Loading independent reference: {ref_1116_path}")
    ref_1116 = voxel_downsample(read_pcd(ref_1116_path), 0.05)
    ref_1116_c, R_ref1116, t_ref1116, _ = align_to_canonical_corridor(ref_1116)
    _, ref_1116_box = filter_corridor_core(ref_1116_c)

    # Loop V3 FAST-LIVO2 reference (for within-session loop comparison)
    ref_loop_path = map_root / "루프/FASTLIVO2/루프_FASTLIVO2_merged.pcd"
    ref_loop = voxel_downsample(read_pcd(ref_loop_path), 0.05) if ref_loop_path.exists() else None

    # ---- Benchmark A: 1116 (Open-loop 57m Corridor) ----
    cases_1116 = [
        ("1116_FAST_Before", map_root / "1116/00_FULL_BEFORE/1116_FASTLIVO2_FULL_before.pcd", False, True),
        ("1116_FAST_After", map_root / "1116/FASTLIVO2/1116_FASTLIVO2_merged.pcd", False, True),
        ("1116_DROID_Before", map_root / "1116/00_FULL_BEFORE/1116_DROID_FULL_before.pcd", True, True),
        ("1116_DROID_After", map_root / "1116/DROID/1116_DROID_merged.pcd", True, True),
        ("1116_MASt3R_Before", map_root / "1116/00_FULL_BEFORE/1116_MASt3R_FULL_before.pcd", True, True),
        ("1116_MASt3R_After", map_root / "1116/MASt3R/1116_MASt3R_merged.pcd", True, True),
    ]
    # Add any user-supplied extra PCDs (e.g. LiDAR-only FAST-LIO2 / img_en=0!)
    for spec in extra_specs:
        lbl, pth = spec.split("=", 1)
        cases_1116.append((lbl, Path(pth), False, False))

    res_1116 = {}
    print("\n================ BENCHMARK 1: 1116 (57m Straight Corridor) ================")
    for label, pcd_path, allow_gscale, aligned in cases_1116:
        if not pcd_path.exists():
            print(f"  [SKIP] Missing {pcd_path}")
            continue
        pts = voxel_downsample(read_pcd(pcd_path), 0.05)
        nr = compute_no_reference_csti(pts)
        ls = compute_lsdf_against_ref(pts, ref_1116, allow_global_scale=allow_gscale, already_aligned=aligned)
        res_1116[label] = {"pcd": str(pcd_path), "no_ref_csti": nr, "lsdf": ls}
        print(f"  [{label:20s}] CSTI_span={nr.get('CSTI_span_ratio', 0):.3f}, slope={nr.get('CSTI_slope_pct_per_10m', 0):+.2f}%/10m | "
              f"Core_med={ls['global_core']['median_m']*100:.2f}cm, ISD={ls.get('ISD_perp_pct_per_10m', 0):.2f}%/10m, "
              f"SRER={ls.get('error_decomposition_pct', {}).get('pure_scale_drift_SRER_pct', 0):.1f}%")

    # Inter-Submap Seam Consistency for 1116
    seam_1116 = {}
    for algo in ["FASTLIVO2", "DROID", "MASt3R"]:
        subs = sorted((map_root / "1116" / algo).glob(f"1116_{algo}_sub*.pcd"))
        if subs:
            seam_1116[algo] = compute_submap_seam_consistency(subs, R_ref1116, t_ref1116, ref_1116_box)
            print(f"  [1116 SEAM {algo:9s}] mean_seam_med={seam_1116[algo].get('mean_seam_median_cm', -1):.2f}cm")

    (out_dir / "1116_scale_drift_report.json").write_text(json.dumps({"cases": res_1116, "seam": seam_1116}, indent=2, ensure_ascii=False) + "\n")
    write_markdown_summary(res_1116, out_dir / "1116_scale_drift_summary.md", "1116 Corridor: Map-Centric Scale Drift Evaluation")
    save_comparison_figure(res_1116, out_dir / "1116_scale_drift_analysis.png", "1116 (57m Corridor): Before vs After Scale Drift Decomposition")

    # ---- Benchmark B: loop (114.5m Out-and-Back) vs INDEPENDENT Cross-Session 1116 Reference! ----
    cases_loop = [
        ("Loop_FAST_Before", map_root / "루프/00_FULL_BEFORE/루프_FASTLIVO2_FULL_before.pcd", False, False),
        ("Loop_FAST_After", map_root / "루프/FASTLIVO2/루프_FASTLIVO2_merged.pcd", False, False),
        ("Loop_DROID_Before", map_root / "루프/00_FULL_BEFORE/루프_DROID_FULL_before.pcd", True, False),
        ("Loop_DROID_After", map_root / "루프/DROID/루프_DROID_merged.pcd", True, False),
        ("Loop_MASt3R_Before", map_root / "루프/00_FULL_BEFORE/루프_MASt3R_FULL_before.pcd", True, False),
        ("Loop_MASt3R_After", map_root / "루프/MASt3R/루프_MASt3R_merged.pcd", True, False),
    ]
    res_loop_xsession = {}
    print("\n================ BENCHMARK 2: LOOP vs INDEPENDENT CROSS-SESSION 1116 REF ================")
    for label, pcd_path, allow_gscale, aligned in cases_loop:
        if not pcd_path.exists():
            print(f"  [SKIP] Missing {pcd_path}")
            continue
        pts = voxel_downsample(read_pcd(pcd_path), 0.05)
        nr = compute_no_reference_csti(pts)
        ls_x = compute_lsdf_against_ref(pts, ref_1116, allow_global_scale=allow_gscale, already_aligned=aligned)
        ls_in = compute_lsdf_against_ref(pts, ref_loop, allow_global_scale=allow_gscale, already_aligned=True) if ref_loop is not None else None
        res_loop_xsession[label] = {"pcd": str(pcd_path), "no_ref_csti": nr, "lsdf": ls_x, "lsdf_within_loop": ls_in}
        print(f"  [{label:20s}] CSTI_span={nr.get('CSTI_span_ratio', 0):.3f} | "
              f"CrossSession(vs 1116) Core_med={ls_x['global_core']['median_m']*100:.2f}cm, P90={ls_x['global_core']['p90_m']*100:.2f}cm, "
              f"ISD={ls_x.get('ISD_perp_pct_per_10m', 0):.2f}%/10m, ASI={ls_x.get('ASI_anisotropic_pct', 0):.2f}%")

    # Loop Seam Consistency
    seam_loop = {}
    if ref_loop is not None:
        ref_loop_c, R_rl, t_rl, _ = align_to_canonical_corridor(ref_loop)
        _, ref_loop_box = filter_corridor_core(ref_loop_c)
        for algo in ["FASTLIVO2", "DROID", "MASt3R"]:
            subs = sorted((map_root / "루프" / algo).glob(f"루프_{algo}_sub*.pcd"))
            if subs:
                seam_loop[algo] = compute_submap_seam_consistency(subs, R_rl, t_rl, ref_loop_box)
                print(f"  [LOOP SEAM {algo:9s}] mean_seam_med={seam_loop[algo].get('mean_seam_median_cm', -1):.2f}cm")

    (out_dir / "loop_xsession_scale_drift_report.json").write_text(
        json.dumps({"cases": res_loop_xsession, "seam": seam_loop}, indent=2, ensure_ascii=False) + "\n"
    )
    write_markdown_summary(res_loop_xsession, out_dir / "loop_xsession_scale_drift_summary.md",
                           "Loop (114.5m) vs Independent Cross-Session 1116 Ref: Scale Drift Evaluation")
    save_comparison_figure(res_loop_xsession, out_dir / "loop_xsession_scale_drift_analysis.png",
                           "Loop (114.5m) vs Independent 1116 Ref: Scale Drift Decomposition")
    print(f"\n[DONE] All reports & plots saved to {out_dir}")


def main():
    ap = argparse.ArgumentParser(description="Map-Centric Scale Drift Evaluation Suite")
    ap.add_argument("--self-test", action="store_true", help="Run synthetic corridor verification test")
    default_map_root = Path("/home/jiji/Desktop/MAP test")
    if not default_map_root.exists() and Path("/home/jiji/Desktop/MAP TEST").exists():
        default_map_root = Path("/home/jiji/Desktop/MAP TEST")
    ap.add_argument("--map-root", type=Path, default=default_map_root, help="MAP test root folder")
    ap.add_argument("--out-dir", type=Path, default=Path("./scale_drift_eval"), help="Output folder")
    ap.add_argument("--extra", action="append", default=[], help="Extra PCD as Label=/path/to/map.pcd (repeatable)")
    ap.add_argument("--test", type=Path, default=None, help="Single custom test PCD")
    ap.add_argument("--ref", type=Path, default=None, help="Reference PCD for single custom test")
    ap.add_argument("--label", type=str, default="Custom_Test", help="Label for single custom test")
    ap.add_argument("--monocular", action="store_true", help="Allow global scale alignment in single custom test")
    args = ap.parse_args()

    if args.self_test:
        run_self_test(args.out_dir)
    elif args.test is not None:
        pts = voxel_downsample(read_pcd(args.test), 0.05)
        nr = compute_no_reference_csti(pts)
        res = {"no_ref_csti": nr}
        if args.ref is not None:
            ref = voxel_downsample(read_pcd(args.ref), 0.05)
            res["lsdf"] = compute_lsdf_against_ref(pts, ref, allow_global_scale=args.monocular, already_aligned=False)
        args.out_dir.mkdir(parents=True, exist_ok=True)
        out = {args.label: res}
        (args.out_dir / f"{args.label}_report.json").write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n")
        write_markdown_summary(out, args.out_dir / f"{args.label}_summary.md", f"Scale Drift Eval: {args.label}")
        save_comparison_figure(out, args.out_dir / f"{args.label}_analysis.png", f"Scale Drift Eval: {args.label}")
        print(json.dumps(res, indent=2, ensure_ascii=False))
    else:
        run_maptest_benchmark(args.map_root, args.out_dir, args.extra)


if __name__ == "__main__":
    main()
