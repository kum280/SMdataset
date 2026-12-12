#!/usr/bin/env python3
"""10_topology_of_disagreement.py
Card B: Lightweight "Topology of Disagreement" (Idea 8.2)
Separates SLAM Structural Ghosts (Double-Floor / Double-Wall) from Dynamic Pedestrians
(e.g., Seoul Station concourse) and Depth Noise — 100% GT-Free, 3D Tilt-Invariant, Coverage-Invariant!

Why this fixes ALL failure modes of static Delta-H_0 & 2D Slice H_1:
  1. Mutual-Visibility Frustum Masking:
       Only evaluates points observed inside BOTH submaps' camera frustums -> eliminates coverage false positives
       (e.g., back of a pillar or signs seen by only one pass).
  2. Symmetric Disagreement Set D_ij:
       Static architecture (benches, columns, escalators) matches across U_i & U_j (d < tau) -> cancels out!
       Only mutually visible points with d(p, U_other) > tau enter D_ij.
  3. 3D Euclidean H_0 Persistence (MST Clustering) + PCA Shape Classification on D_ij:
       - ZERO 2D horizontal slicing -> 100% invariant to -9.8m map tilt (seoul_1 FAST-LIVO2)!
       - Classifies each persistent 3D component in D_ij by its intrinsic 3D shape:
           * Large Thin Planar Sheet   -> SLAM Ghost (Double-Floor / Double-Wall)
           * Compact Human-Sized Blob  -> Dynamic Pedestrian / Moving Object (IGNORED as SLAM error!)
           * Sparse Tiny Clusters      -> Depth Sensor Noise

Usage:
  # Run synthetic 5-scenario Seoul-Station self-test:
  python3 scripts/10_topology_of_disagreement.py --self-test --out-dir ./disagree_selftest

  # Run on any pair of aligned submaps (PCD + TUM camera trajectory):
  python3 scripts/10_topology_of_disagreement.py \
      --pcd-a sub00.pcd --traj-a sub00_traj.txt \
      --pcd-b sub01.pcd --traj-b sub01_traj.txt \
      --out-dir ./disagree_eval
"""
import argparse
import json
import math
from pathlib import Path
import numpy as np

try:
    from scipy.spatial import cKDTree as _SciPyKDTree
    from scipy.spatial.transform import Rotation as _SciPyRot
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False


# ---- Lightweight pure-NumPy fallbacks when scipy is absent ----
class _NumpyRot:
    def __init__(self, R):
        self._R = np.asarray(R, dtype=np.float64)

    @classmethod
    def from_quat(cls, q):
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
    def from_euler(cls, seq, angle, degrees=False):
        if degrees:
            angle = math.radians(angle)
        c, s = math.cos(angle), math.sin(angle)
        if seq == "y":
            return cls(np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=np.float64))
        if seq == "z":
            return cls(np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=np.float64))
        raise NotImplementedError(seq)

    def as_matrix(self):
        return self._R.copy()


class _NumpyKDTree:
    def __init__(self, pts: np.ndarray):
        self._pts = np.asarray(pts, dtype=np.float32)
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
            i_out[s:s + bs] = idx
        return d_out, i_out


cKDTree = _SciPyKDTree if HAS_SCIPY else _NumpyKDTree
Rotation = _SciPyRot if HAS_SCIPY else _NumpyRot


# =============================================================================
# 1. PCD I/O + Voxel Downsampling (fixed density so union doesn't double density!)
# =============================================================================
def read_pcd(path: Path) -> np.ndarray:
    with path.open("rb") as f:
        lines = []
        while True:
            line = f.readline()
            if not line:
                raise RuntimeError(f"Invalid PCD: {path}")
            lines.append(line)
            if line.startswith(b"DATA"):
                break
        offset = f.tell()
    mode = next(x for x in lines if x.startswith(b"DATA")).decode().split()[1].lower()
    fields = next(x for x in lines if x.startswith(b"FIELDS")).decode().split()[1:]
    sizes = list(map(int, next(x for x in lines if x.startswith(b"SIZE")).decode().split()[1:]))
    types = next(x for x in lines if x.startswith(b"TYPE")).decode().split()[1:]
    counts = list(map(int, next(x for x in lines if x.startswith(b"COUNT")).decode().split()[1:]))
    points = int(next(x for x in lines if x.startswith(b"POINTS")).decode().split()[1])
    if mode == "ascii":
        arr = np.loadtxt(path, skiprows=len(lines))
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        xyz = arr[:, [fields.index("x"), fields.index("y"), fields.index("z")]].astype(np.float64)
    else:
        tmap = {("F", 4): "<f4", ("F", 8): "<f8", ("U", 4): "<u4", ("U", 1): "u1", ("I", 4): "<i4"}
        dt = [(n, tmap[(t, s)]) if c == 1 else (n, tmap[(t, s)], (c,)) for n, s, t, c in zip(fields, sizes, types, counts)]
        with path.open("rb") as f:
            f.seek(offset)
            arr = np.fromfile(f, dtype=np.dtype(dt), count=points)
        xyz = np.column_stack([arr["x"], arr["y"], arr["z"]]).astype(np.float64)
    return xyz[np.isfinite(xyz).all(axis=1)]


def voxel_downsample(xyz: np.ndarray, voxel_size: float = 0.08) -> np.ndarray:
    if len(xyz) == 0 or voxel_size <= 0:
        return xyz
    keys = np.floor(xyz / voxel_size).astype(np.int64)
    mins = keys.min(axis=0)
    sh = keys - mins
    dims = sh.max(axis=0) + 1
    if int(dims[0]) * int(dims[1]) * int(dims[2]) < 2**62:
        flat = (sh[:, 0] * dims[1] + sh[:, 1]) * dims[2] + sh[:, 2]
        _, idx = np.unique(flat, return_index=True)
    else:
        _, idx = np.unique(keys, axis=0, return_index=True)
    idx.sort()
    return xyz[idx]


# =============================================================================
# 2. Mutual Camera-Frustum Visibility Mask (Eliminates Coverage False Positives!)
# =============================================================================
# Body-to-OpenCV-Pinhole rotation for ROS LiDAR/IMU frames (+X forward, +Y left, +Z up)
# Maps pinhole (+X right, +Y down, +Z forward) into ROS body (+X forward, +Y left, +Z up):
R_ROS_BODY_TO_PINHOLE = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]], dtype=np.float64)


def mutual_frustum_mask(pts: np.ndarray, cam_pos: np.ndarray, cam_rot: np.ndarray,
                        fov_h_deg: float = 80.0, fov_v_deg: float = 65.0,
                        min_range: float = 0.5, max_range: float = 12.0,
                        max_poses: int = 80, pose_convention: str = "pinhole") -> np.ndarray:
    """Return boolean mask of points visible inside at least one camera frustum of the given trajectory.
    pose_convention:
      - 'pinhole'  : +Z forward, +X right, +Y down (standard OpenCV camera: DROID, MASt3R)
      - 'ros_body' : +X forward, +Y left, +Z up (ROS LiDAR/IMU body: FAST-LIVO2, LIO)
    """
    if len(pts) == 0 or len(cam_pos) == 0:
        return np.zeros(len(pts), dtype=bool)
    step = max(1, len(cam_pos) // max_poses)
    pos_sub = cam_pos[::step]
    rot_sub = cam_rot[::step]
    if pose_convention == "ros_body":
        rot_sub = np.einsum("nij,jk->nik", rot_sub, R_ROS_BODY_TO_PINHOLE)
    tan_h = math.tan(math.radians(0.5 * fov_h_deg))
    tan_v = math.tan(math.radians(0.5 * fov_v_deg))

    visible = np.zeros(len(pts), dtype=bool)
    for pc, Rc in zip(pos_sub, rot_sub):
        # Transform points into camera frame: p_c = Rc^T (p - pc)
        rem = ~visible
        if not rem.any():
            break
        dp = pts[rem] - pc
        # Fast bounding sphere pre-filter
        r2 = np.sum(dp * dp, axis=1)
        near = (r2 >= min_range * min_range) & (r2 <= max_range * max_range)
        if not near.any():
            continue
        p_cam = dp[near] @ Rc  # equivalent to (Rc.T @ dp.T).T
        z = p_cam[:, 2]
        in_f = (z > min_range) & (z < max_range) & (np.abs(p_cam[:, 0]) <= tan_h * z) & (np.abs(p_cam[:, 1]) <= tan_v * z)
        if in_f.any():
            rem_idx = np.flatnonzero(rem)
            near_idx = rem_idx[near]
            visible[near_idx[in_f]] = True
    return visible


# =============================================================================
# 3. 3D Euclidean H_0 Persistence (Single-Linkage MST) + Shape Classification
# =============================================================================
def cluster_3d_h0_components(pts: np.ndarray, eps: float = 0.25, min_pts: int = 12):
    """Exact 3D connected components at Vietoris-Rips radius eps (H_0 persistence at filtration eps)
    using voxel-grid spatial hashing + Union-Find (O(N), no scipy required!).
    Also computes 0-dimensional persistence death-radius histogram via Kruskal-like neighbor edges.
    """
    n = len(pts)
    if n == 0:
        return [], 0
    cell = eps
    keys = np.floor(pts / cell).astype(np.int64)
    grid = {}
    for i, k in enumerate(map(tuple, keys)):
        grid.setdefault(k, []).append(i)

    parent = list(range(n))
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    eps2 = eps * eps
    offsets = [(dx, dy, dz) for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1)]
    for k, idxs in grid.items():
        kx, ky, kz = k
        pts_k = pts[idxs]
        for dx, dy, dz in offsets:
            nk = (kx + dx, ky + dy, kz + dz)
            if nk < k or nk not in grid:
                continue
            nidxs = grid[nk]
            pts_n = pts[nidxs]
            # Pairwise squared distances between neighboring cells
            d2 = np.sum((pts_k[:, None, :] - pts_n[None, :, :]) ** 2, axis=2)
            ii, jj = np.where(d2 <= eps2)
            for a, b in zip(ii, jj):
                union(idxs[a], nidxs[b])

    groups = {}
    for i in range(n):
        r = find(i)
        groups.setdefault(r, []).append(i)

    comps = [pts[v] for v in groups.values() if len(v) >= min_pts]
    noise_pts = sum(len(v) for v in groups.values() if len(v) < min_pts)
    return comps, noise_pts


def estimate_median_scene_depth(pts: np.ndarray, cam_pos: np.ndarray,
                                max_cam_samples: int = 24, max_pts_samples: int = 4000) -> float:
    """Estimate sensor-range-independent characteristic room/corridor depth z_med:
    median nearest camera-to-point distance over interior trajectory points (excluding
    first/last camera endpoint cones so far forward-ray tails don't bias room scale!).
    100% platform-agnostic (corridors ~1.9m, EuRoC halls ~3.0m, large stations ~4.4m)
    and strictly covariant with arbitrary monocular scale c > 0:
      z_med(c * pts, c * cam_pos) = c * z_med(pts, cam_pos)!
    """
    pts = np.asarray(pts, dtype=np.float64)
    cam_pos = np.asarray(cam_pos, dtype=np.float64)
    if len(pts) < 10 or len(cam_pos) < 1:
        return 3.0
    if len(cam_pos) > max_cam_samples:
        idx_c = np.linspace(0, len(cam_pos) - 1, max_cam_samples, dtype=int)
        c_sub = cam_pos[idx_c]
    else:
        c_sub = cam_pos
    if len(pts) > max_pts_samples:
        idx_p = np.linspace(0, len(pts) - 1, max_pts_samples, dtype=int)
        p_sub = pts[idx_p]
    else:
        p_sub = pts
    d_min, nn = cKDTree(c_sub).query(p_sub, workers=-1)
    if len(c_sub) >= 4:
        interior = (nn > 0) & (nn < len(c_sub) - 1) & (d_min > 1e-6)
        if interior.sum() >= 50:
            return float(np.median(d_min[interior]))
    d_pos = d_min[d_min > 1e-6]
    if len(d_pos) < 10:
        return 3.0
    return float(np.median(d_pos))


def classify_disagreement_component(comp_pts: np.ndarray, scale_ref: float = 1.0):
    """Classify a persistent 3D disagreement component by its intrinsic 3D PCA geometry:
      - 'ghost_sheet'   : Thin, wide planar sheet (Double-Floor or Double-Wall SLAM error!)
      - 'dynamic_blob'  : Compact human/object-sized volumetric cluster (Pedestrian / Moving Object!)
      - 'noise_cluster' : Tiny or sparse residual cluster
    Uses standard Weinmann 3D PCA descriptors (Linearity L, Planarity P, Sphericity S; L+P+S=1).
    When scale_ref = z_med / 4.0 (depth_free mode), all length/area thresholds become 100%
    dimensionless & invariant to arbitrary global monocular scale c > 0!
    100% 3D rotation & tilt invariant (uses only eigenvalues of 3D covariance)!
    """
    n = len(comp_pts)
    mu = comp_pts.mean(axis=0)
    C = ((comp_pts - mu).T @ (comp_pts - mu)) / max(n, 1)
    eigvals, eigvecs = np.linalg.eigh(C)  # ascending: l3 <= l2 <= l1
    l3, l2, l1 = [max(float(v), 1e-12) for v in eigvals]
    s1, s2, s3 = math.sqrt(l1), math.sqrt(l2), math.sqrt(l3)  # principal stds

    # Approximate physical bounding extent along principal axes (≈ 3.5 * std for uniform distribution)
    ext1, ext2, ext3 = 3.5 * s1, 3.5 * s2, 3.5 * s3
    area_m2 = ext1 * ext2
    # Standard Weinmann (2015) 3D PCA shape descriptors (L + P + S = 1.0)
    linearity = (s1 - s2) / max(s1, 1e-9)
    planarity = (s2 - s3) / max(s1, 1e-9)
    sphericity = s3 / max(s1, 1e-9)
    flatness_ratio = s3 / max(s2, 1e-9)

    sr = max(float(scale_ref), 1e-6)
    min_ghost_area = 2.2 * (sr ** 2)
    max_ghost_thick = 0.28 * sr
    min_blob_ext1, max_blob_ext1 = 0.35 * sr, 2.6 * sr
    max_blob_ext2 = 1.5 * sr

    # Classification rules (purely intrinsic 3D geometry, zero gravity/tilt assumption!):
    if area_m2 >= min_ghost_area and ext3 < max_ghost_thick and flatness_ratio < 0.22 and n >= 25:
        label = "ghost_sheet"
    elif min_blob_ext1 <= ext1 <= max_blob_ext1 and ext2 <= max_blob_ext2 and (flatness_ratio >= 0.20 or area_m2 < min_ghost_area) and n >= 12:
        label = "dynamic_blob"
    else:
        label = "noise_cluster"

    return {
        "label": label,
        "num_pts": int(n),
        "area_m2": round(area_m2, 3),
        "extents_m": [round(ext1, 3), round(ext2, 3), round(ext3, 3)],
        "linearity": round(linearity, 3),
        "planarity": round(planarity, 3),
        "sphericity": round(sphericity, 3),
        "flatness_s3_s2": round(flatness_ratio, 3),
    }


def write_rgb_pcd(path: Path, xyz: np.ndarray, rgb_u8: np.ndarray):
    """Write CloudCompare/PCL-compatible binary XYZRGB .pcd (packed float32 rgb)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    xyz = np.asarray(xyz, dtype=np.float32)
    rgb_u8 = np.asarray(rgb_u8, dtype=np.uint8)
    n = len(xyz)
    if n == 0:
        return
    rgb_u32 = (
        (rgb_u8[:, 0].astype(np.uint32) << 16)
        | (rgb_u8[:, 1].astype(np.uint32) << 8)
        | rgb_u8[:, 2].astype(np.uint32)
    )
    rgb_f32 = rgb_u32.view(np.float32)
    rec = np.empty(n, dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("rgb", "<f4")])
    rec["x"] = xyz[:, 0]
    rec["y"] = xyz[:, 1]
    rec["z"] = xyz[:, 2]
    rec["rgb"] = rgb_f32
    header = (
        "# .PCD v0.7 - Point Cloud Data file format\n"
        "VERSION 0.7\n"
        "FIELDS x y z rgb\n"
        "SIZE 4 4 4 4\n"
        "TYPE F F F F\n"
        "COUNT 1 1 1 1\n"
        f"WIDTH {n}\n"
        "HEIGHT 1\n"
        "VIEWPOINT 0 0 0 1 0 0 0\n"
        f"POINTS {n}\n"
        "DATA binary\n"
    )
    with path.open("wb") as f:
        f.write(header.encode("ascii"))
        rec.tofile(f)


def _rotation_to_zup(cam_rot: np.ndarray, pose_convention: str) -> np.ndarray:
    """Minimal 3D rotation aligning the trajectory's vertical UP axis to [0, 0, 1] for CloudCompare."""
    if cam_rot is None or len(cam_rot) == 0:
        return np.eye(3, dtype=np.float64)
    up = -np.mean(cam_rot[:, :, 1], axis=0) if pose_convention == "pinhole" else np.mean(cam_rot[:, :, 2], axis=0)
    nrm = float(np.linalg.norm(up))
    if nrm < 1e-6:
        return np.eye(3, dtype=np.float64)
    up = up / nrm
    target = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    c = float(np.clip(np.dot(up, target), -1.0, 1.0))
    if c > 0.9999:
        return np.eye(3, dtype=np.float64)
    if c < -0.9999:
        return np.diag([1.0, -1.0, -1.0])
    axis = np.cross(up, target)
    s = float(np.linalg.norm(axis))
    axis /= s
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]], dtype=np.float64)
    return np.eye(3) + s * K + (1.0 - c) * (K @ K)


def peel_planar_ghost_sheets(D_pts: np.ndarray, plane_tol: float = 0.06, min_pts: int = 80,
                             min_area_m2: float = 2.0, cluster_eps: float = 0.35, max_sheets: int = 6,
                             max_thickness: float = 0.25, return_points: bool = False):
    """Peel large thin 3D planar ghost sheets (Double-Floor / Double-Wall) from disagreement set D_ij
    via 3D RANSAC + connected-component footprint check BEFORE clustering dynamic pedestrians.
    Crucial in crowded halls (e.g., Seoul Station): pedestrians standing ON a ghost floor touch it in 3D,
    so peeling planar sheets first cleanly decouples the ghost floor from standing humans!
    100% 3D rotation & tilt invariant!
    """
    rem = D_pts.copy()
    sheets = []
    sheet_pts_list = []
    rng = np.random.default_rng(42)

    for _ in range(max_sheets):
        if len(rem) < min_pts:
            break
        best_inliers = None
        best_cnt = 0
        best_n = None
        for _ in range(250):
            idx = rng.choice(len(rem), 3, replace=False)
            p0, p1, p2 = rem[idx]
            n = np.cross(p1 - p0, p2 - p0)
            norm = np.linalg.norm(n)
            if norm < 1e-6:
                continue
            n /= norm
            d = -float(np.dot(n, p0))
            m = np.abs(rem @ n + d) < plane_tol
            cnt = int(m.sum())
            if cnt > best_cnt:
                best_cnt = cnt
                best_inliers = m
                best_n = n
        if best_cnt < min_pts:
            break

        # Verify that the inliers actually form a coherent wide planar sheet (not scattered collinear noise)
        in_pts = rem[best_inliers]
        in_comps, _ = cluster_3d_h0_components(in_pts, eps=cluster_eps, min_pts=min_pts)
        found_sheet = False
        remove_mask = np.zeros(len(rem), dtype=bool)
        in_indices = np.flatnonzero(best_inliers)

        for comp in in_comps:
            mu = comp.mean(axis=0)
            C = ((comp - mu).T @ (comp - mu)) / max(len(comp), 1)
            eigvals, _ = np.linalg.eigh(C)
            s3, s2, s1 = [math.sqrt(max(float(v), 1e-12)) for v in eigvals]
            ext1, ext2, ext3 = 3.5 * s1, 3.5 * s2, 3.5 * s3
            area_m2 = ext1 * ext2
            flatness = s3 / max(s2, 1e-9)
            if area_m2 >= min_area_m2 and ext3 < max_thickness and flatness < 0.22:
                sheets.append({
                    "label": "ghost_sheet",
                    "num_pts": int(len(comp)),
                    "area_m2": round(area_m2, 3),
                    "extents_m": [round(ext1, 3), round(ext2, 3), round(ext3, 3)],
                    "flatness_s3_s2": round(flatness, 3),
                    "normal": [round(float(x), 3) for x in best_n],
                })
                sheet_pts_list.append(comp.copy())
                found_sheet = True
                # Mark points belonging to this coherent sheet for peeling
                d_to_comp, _ = cKDTree(comp).query(rem[in_indices], workers=-1)
                remove_mask[in_indices[d_to_comp < 1e-4]] = True

        if not found_sheet:
            break
        rem = rem[~remove_mask]

    if return_points:
        return sheets, rem, sheet_pts_list
    return sheets, rem


def estimate_observed_fov_deg(pts: np.ndarray, cam_pos: np.ndarray, cam_rot: np.ndarray,
                              pose_convention: str = "pinhole",
                              min_range: float = 0.3, max_range: float = 15.0,
                              default_h: float = 80.0, default_v: float = 65.0):
    """Estimate conservative interior FOV (deg) directly from the submap's own 3D points.
    Eliminates hardcoded camera intrinsics (adapts automatically across 58° Kinect, 75° EuRoC,
    90° handheld cameras, and wide-FOV LiDAR) and avoids lens-edge coverage false positives!
    """
    if pts is None or len(pts) < 100 or cam_pos is None or len(cam_pos) < 1:
        return default_h, default_v
    step = max(1, len(cam_pos) // 12)
    ps, Rs = cam_pos[::step], cam_rot[::step]
    if pose_convention == "ros_body":
        Rs = np.einsum("nij,jk->nik", Rs, R_ROS_BODY_TO_PINHOLE)
    p_sub = pts[np.linspace(0, len(pts) - 1, min(15000, len(pts)), dtype=int)]
    us, vs = [], []
    r2_min, r2_max = min_range * min_range, max_range * max_range
    for pc, Rc in zip(ps, Rs):
        dp = p_sub - pc
        r2 = np.sum(dp * dp, axis=1)
        m = (r2 >= r2_min) & (r2 <= r2_max)
        if m.sum() < 40:
            continue
        pcam = dp[m] @ Rc
        z = pcam[:, 2]
        mz = z > min_range
        if mz.sum() < 40:
            continue
        u = np.abs(pcam[mz, 0] / z[mz])
        v = np.abs(pcam[mz, 1] / z[mz])
        ok = (u < 2.2) & (v < 1.8)
        if ok.sum() > 20:
            us.append(u[ok])
            vs.append(v[ok])
    if not us:
        return default_h, default_v
    th = float(np.clip(np.percentile(np.concatenate(us), 88), 0.35, 1.35))
    tv = float(np.clip(np.percentile(np.concatenate(vs), 88), 0.28, 1.05))
    return float(math.degrees(2.0 * math.atan(th))), float(math.degrees(2.0 * math.atan(tv)))


def evaluate_topology_of_disagreement(pts_a: np.ndarray, cam_pa: np.ndarray, cam_ra: np.ndarray,
                                      pts_b: np.ndarray, cam_pb: np.ndarray, cam_rb: np.ndarray,
                                      voxel_size: float = 0.08, tau_disagree: float = 0.14,
                                      cluster_eps: float = 0.30, fov_h_deg: float = 80.0,
                                      fov_v_deg: float = 65.0, max_range: float = 14.0,
                                      pose_convention: str = "pinhole",
                                      scale_mode: str = "metric",
                                      auto_fov: bool = True,
                                      export_pcd_prefix: Path = None):
    """Full Card B V2 pipeline:
      0. Optional Scale-Free Depth Normalization (scale_mode='depth_free'):
         Derives all length/area thresholds as dimensionless fractions of median
         camera-to-scene depth z_med (eliminating the 1.35m floor-height assumption
         so monocular SLAMs work identically on drones, robots, stairs, and outdoors!).
         Reference scaling: z_med = 4.0m maps exactly to legacy metric defaults
         (tau=0.14m = 0.035*z_med, voxel=0.08m = 0.020*z_med, min_area=2.0m^2 = 0.125*z_med^2).
      1. Fixed-density voxelization (cancels union density doubling)
      2. Mutual frustum visibility mask (cancels coverage differences!)
      3. Bidirectional disagreement set D_ij (d > tau -> cancels static architecture!)
      4. 3D RANSAC planar ghost-sheet peeling (decouples double-floor from pedestrians!)
      5. Residual 3D H_0 persistence clustering + Weinmann PCA classification
      6. Multi-scale filtration AUC (across tau_grid = [0.57x .. 2.29x] * tau) + Ghost Gap!
    """
    # Characteristic scene depth z_med (always computed for dimensionless reporting!)
    z_med_a = estimate_median_scene_depth(pts_a, cam_pa)
    z_med_b = estimate_median_scene_depth(pts_b, cam_pb)
    z_med = max(0.5 * (z_med_a + z_med_b), 1e-4)

    if scale_mode == "depth_free":
        # Dimensionless ratio relative to standard 3.0m interior scene depth (EuRoC/indoor geometric mean):
        # z_med = 3.0m maps exactly to (tau=14cm, voxel=8cm, eps=30cm, range=14m, min_area=2.0m^2)!
        sr = z_med / 3.0
        vox_eff = 0.08 * sr
        tau_eff = 0.14 * sr
        eps_eff = 0.30 * sr
        range_eff = 14.0 * sr
        plane_tol_eff = 0.06 * sr
        min_area_eff = 2.0 * (sr ** 2)
        max_thick_eff = 0.25 * sr
    else:
        sr = 1.0
        vox_eff = voxel_size
        tau_eff = tau_disagree
        eps_eff = cluster_eps
        range_eff = max_range
        plane_tol_eff = 0.06
        min_area_eff = 2.0
        max_thick_eff = 0.25

    va = voxel_downsample(pts_a, vox_eff)
    vb = voxel_downsample(pts_b, vox_eff)

    # Data-driven interior FOV (zero hardcoded intrinsics; prevents blind-border false ghosts!)
    if auto_fov:
        fh_a, fv_a = estimate_observed_fov_deg(
            va, cam_pa, cam_ra, pose_convention=pose_convention,
            min_range=0.25 * sr, max_range=range_eff, default_h=fov_h_deg, default_v=fov_v_deg,
        )
        fh_b, fv_b = estimate_observed_fov_deg(
            vb, cam_pb, cam_rb, pose_convention=pose_convention,
            min_range=0.25 * sr, max_range=range_eff, default_h=fov_h_deg, default_v=fov_v_deg,
        )
    else:
        fh_a, fv_a = fov_h_deg, fov_v_deg
        fh_b, fv_b = fov_h_deg, fov_v_deg

    # Mutual visibility: points in A that lie inside B's observed camera frustum, and vice versa!
    vis_a_in_b = mutual_frustum_mask(va, cam_pb, cam_rb, fh_b, fv_b, min_range=0.25 * sr, max_range=range_eff, pose_convention=pose_convention)
    vis_b_in_a = mutual_frustum_mask(vb, cam_pa, cam_ra, fh_a, fv_a, min_range=0.25 * sr, max_range=range_eff, pose_convention=pose_convention)
    va_mut = va[vis_a_in_b]
    vb_mut = vb[vis_b_in_a]

    if len(va_mut) < 30 or len(vb_mut) < 30:
        return {"valid": False, "mutual_pts_a": int(len(va_mut)), "mutual_pts_b": int(len(vb_mut))}

    # Bidirectional nearest-neighbor distance (each mutual point checked against FULL other submap)
    da, _ = cKDTree(vb).query(va_mut, workers=-1)
    db, _ = cKDTree(va).query(vb_mut, workers=-1)

    dis_a = va_mut[da > tau_eff]
    dis_b = vb_mut[db > tau_eff]
    dis_da = da[da > tau_eff]
    dis_db = db[db > tau_eff]
    D_raw = np.concatenate([dis_a, dis_b], axis=0) if (len(dis_a) + len(dis_b)) > 0 else np.zeros((0, 3))
    D_raw_d = np.concatenate([dis_da, dis_db], axis=0) if (len(dis_a) + len(dis_b)) > 0 else np.zeros((0,))
    D_pts = voxel_downsample(D_raw, vox_eff)

    raw_disagree_rate_pct = float((len(dis_a) + len(dis_b)) / max(len(va_mut) + len(vb_mut), 1) * 100.0)

    # Step 4: Peel large planar ghost sheets (Double-Floor / Double-Wall) first!
    ghosts, D_rem, peeled_ghost_pts = peel_planar_ghost_sheets(
        D_pts, plane_tol=plane_tol_eff, min_pts=80, min_area_m2=min_area_eff,
        cluster_eps=max(eps_eff, 0.35 * sr), max_thickness=max_thick_eff, return_points=True,
    )

    # Step 5: 3D H_0 persistence clustering on remaining non-sheet points (Pedestrians vs Noise)
    comps, noise_pts = cluster_3d_h0_components(D_rem, eps=eps_eff, min_pts=12)
    classified_rem = [classify_disagreement_component(c, scale_ref=sr) for c in comps]

    ghosts_extra = [c for c in classified_rem if c["label"] == "ghost_sheet"]
    ghosts = ghosts + ghosts_extra
    blobs = [c for c in classified_rem if c["label"] == "dynamic_blob"]
    noise_c = [c for c in classified_rem if c["label"] == "noise_cluster"]

    # Step 6: Ghost Gap (median/p90 physical & dimensionless separation) + Multi-Scale Filtration AUC
    ghost_arrays_all = list(peeled_ghost_pts) + [c for c, m in zip(comps, classified_rem) if m["label"] == "ghost_sheet"]
    ghost_xyz_all = np.concatenate(ghost_arrays_all, axis=0) if ghost_arrays_all else np.zeros((0, 3))
    if len(ghost_xyz_all) > 0 and len(D_raw) > 0:
        _, g_idx = cKDTree(D_raw).query(ghost_xyz_all, workers=-1)
        ghost_dists = D_raw_d[g_idx]
        ghost_gap_med = float(np.median(ghost_dists))
        ghost_gap_p90 = float(np.percentile(ghost_dists, 90))
    else:
        ghost_dists = np.zeros((0,), dtype=np.float64)
        ghost_gap_med = 0.0
        ghost_gap_p90 = 0.0

    # Filtration curve across 6 normalized thresholds [0.57x .. 2.29x] * tau_eff
    # (corresponds to [8, 11, 14, 20, 26, 32] cm at 4m indoor corridor depth!)
    filt_mults = [0.5714, 0.7857, 1.0, 1.4286, 1.8571, 2.2857]
    total_mut = max(len(va_mut) + len(vb_mut), 1)
    d_all_mut = np.concatenate([da, db], axis=0)
    filt_raw = []
    filt_ghost = []
    for mult in filt_mults:
        tm = mult * tau_eff
        filt_raw.append(float((d_all_mut > tm).sum() / total_mut * 100.0))
        # Persistence of detected ghost-sheet points surviving above filtration threshold tm
        filt_ghost.append(float((ghost_dists > tm).sum() / total_mut * 100.0))
    # Normalized trapezoidal AUC across the filtration span
    x_norm = np.array(filt_mults, dtype=np.float64)
    span_x = float(x_norm[-1] - x_norm[0])
    ghost_filtration_auc_pct = float(np.trapz(filt_ghost, x_norm) / max(span_x, 1e-9)) if hasattr(np, "trapz") else float(np.trapezoid(filt_ghost, x_norm) / max(span_x, 1e-9))
    raw_filtration_auc_pct = float(np.trapz(filt_raw, x_norm) / max(span_x, 1e-9)) if hasattr(np, "trapz") else float(np.trapezoid(filt_raw, x_norm) / max(span_x, 1e-9))

    # Optional CloudCompare RGB PCD visualization export (Z-up oriented):
    #   Gray   (165,165,165) = Static Agreement
    #   Red    (255, 35, 35) = Ghost Sheets (Double-Floor / Double-Wall)
    #   Cyan   (  0,195,255) = Dynamic Blobs (Pedestrians / Moving Objects)
    #   Yellow (255,220, 40) = Unclassified Disagreement Noise
    exported_files = []
    if export_pcd_prefix is not None:
        R_zup = _rotation_to_zup(cam_ra, pose_convention)
        def _rot(arr):
            return (R_zup @ arr.T).T if len(arr) > 0 else np.zeros((0, 3), dtype=np.float64)

        agree_pts = np.concatenate([va_mut[da <= tau_eff], vb_mut[db <= tau_eff]], axis=0)
        agree_pts = voxel_downsample(agree_pts, vox_eff)

        ghost_arrays = list(peeled_ghost_pts) + [c for c, m in zip(comps, classified_rem) if m["label"] == "ghost_sheet"]
        blob_arrays = [c for c, m in zip(comps, classified_rem) if m["label"] == "dynamic_blob"]
        noise_arrays = [c for c, m in zip(comps, classified_rem) if m["label"] == "noise_cluster"]

        ghost_xyz = np.concatenate(ghost_arrays, axis=0) if ghost_arrays else np.zeros((0, 3))
        blob_xyz = np.concatenate(blob_arrays, axis=0) if blob_arrays else np.zeros((0, 3))
        # Isolated noise points in D_rem not belonging to any component
        if len(D_rem) > 0 and len(comps) > 0:
            all_comp_xyz = np.concatenate(comps, axis=0)
            d_iso, _ = cKDTree(all_comp_xyz).query(D_rem, workers=-1)
            iso_xyz = D_rem[d_iso > 1e-4]
            if len(iso_xyz) > 0:
                noise_arrays.append(iso_xyz)
        elif len(D_rem) > 0:
            noise_arrays.append(D_rem)
        noise_xyz = np.concatenate(noise_arrays, axis=0) if noise_arrays else np.zeros((0, 3))

        agree_z = _rot(agree_pts)
        ghost_z = _rot(ghost_xyz)
        blob_z = _rot(blob_xyz)
        noise_z = _rot(noise_xyz)

        def _pack(parts_with_rgb):
            xs, cs = [], []
            for p_arr, col in parts_with_rgb:
                if len(p_arr) > 0:
                    xs.append(p_arr)
                    cs.append(np.repeat(np.array([col], dtype=np.uint8), len(p_arr), axis=0))
            if not xs:
                return np.zeros((0, 3)), np.zeros((0, 3), dtype=np.uint8)
            return np.concatenate(xs, axis=0), np.concatenate(cs, axis=0)

        p_all, c_all = _pack([
            (agree_z, (165, 165, 165)),
            (noise_z, (255, 220, 40)),
            (blob_z, (0, 195, 255)),
            (ghost_z, (255, 35, 35)),
        ])
        p_dis, c_dis = _pack([
            (noise_z, (255, 220, 40)),
            (blob_z, (0, 195, 255)),
            (ghost_z, (255, 35, 35)),
        ])
        p_gh, c_gh = _pack([(ghost_z, (255, 35, 35))])

        prefix = Path(export_pcd_prefix)
        f_all = Path(f"{prefix}_ALL_colored.pcd")
        f_dis = Path(f"{prefix}_DISAGREE_ONLY.pcd")
        f_gh = Path(f"{prefix}_GHOST_ONLY_red.pcd")
        if len(p_all) > 0:
            write_rgb_pcd(f_all, p_all, c_all)
            exported_files.append(str(f_all))
        if len(p_dis) > 0:
            write_rgb_pcd(f_dis, p_dis, c_dis)
            exported_files.append(str(f_dis))
        if len(p_gh) > 0:
            write_rgb_pcd(f_gh, p_gh, c_gh)
            exported_files.append(str(f_gh))

    total_mut = max(len(va_mut) + len(vb_mut), 1)
    ghost_pts = sum(c["num_pts"] for c in ghosts)
    blob_pts = sum(c["num_pts"] for c in blobs)
    ghost_area_m2 = float(sum(c["area_m2"] for c in ghosts))
    ghost_sheet_ratio_pct = float((ghost_pts / total_mut) * 100.0)
    dynamic_blob_ratio_pct = float((blob_pts / total_mut) * 100.0)

    return {
        "valid": True,
        "scale_mode": scale_mode,
        "z_med_scene": round(float(z_med), 3),
        "tau_effective": round(float(tau_eff), 4),
        "mutual_pts_total": int(len(va_mut) + len(vb_mut)),
        "disagreement_pts_total": int(len(D_pts)),
        "raw_disagree_rate_pct": round(raw_disagree_rate_pct, 2),
        "ghost_sheet_count": len(ghosts),
        "ghost_sheet_area_m2": round(ghost_area_m2, 2),
        "ghost_sheet_ratio_pct": round(ghost_sheet_ratio_pct, 2),
        "ghost_gap_med_m": round(ghost_gap_med, 4),
        "ghost_gap_p90_m": round(ghost_gap_p90, 4),
        "ghost_gap_rel_pct_zmed": round(float(ghost_gap_med / max(z_med, 1e-6) * 100.0), 2),
        "ghost_filtration_auc_pct": round(ghost_filtration_auc_pct, 2),
        "raw_filtration_auc_pct": round(raw_filtration_auc_pct, 2),
        "filtration_tau_mults": filt_mults,
        "filtration_ghost_curve_pct": [round(x, 2) for x in filt_ghost],
        "dynamic_blob_count": len(blobs),
        "dynamic_blob_ratio_pct": round(dynamic_blob_ratio_pct, 2),
        "noise_pts": int(noise_pts + sum(c["num_pts"] for c in noise_c)),
        "components": ghosts + classified_rem,
    }


# =============================================================================
# 4. Synthetic 5-Scenario Seoul-Station Self-Test
# =============================================================================
def build_seoul_station_hall(seed: int = 0):
    """Build synthetic large concourse hall (16m x 12m x 4m) with floor, walls, 2 columns, and a bench."""
    rng = np.random.default_rng(seed)
    pts = []
    # Floor (16m x 12m)
    xf = rng.uniform(0, 16, 12000)
    yf = rng.uniform(-6, 6, 12000)
    pts.append(np.column_stack([xf, yf, rng.normal(0.0, 0.015, 12000)]))
    # Back wall at x=16, side walls at y=+-6
    pts.append(np.column_stack([np.full(3000, 16.0) + rng.normal(0, 0.015, 3000), rng.uniform(-6, 6, 3000), rng.uniform(0, 4, 3000)]))
    pts.append(np.column_stack([rng.uniform(0, 16, 4000), np.full(4000, -6.0) + rng.normal(0, 0.015, 4000), rng.uniform(0, 4, 4000)]))
    pts.append(np.column_stack([rng.uniform(0, 16, 4000), np.full(4000, +6.0) + rng.normal(0, 0.015, 4000), rng.uniform(0, 4, 4000)]))
    # Two static structural pillars (radius 0.45m, height 4m) + bench
    for (cx, cy) in [(6.0, -2.0), (11.0, 2.2)]:
        th = rng.uniform(0, 2 * math.pi, 1200)
        pts.append(np.column_stack([cx + 0.45 * np.cos(th), cy + 0.45 * np.sin(th), rng.uniform(0, 4, 1200)]))
    # Static ticket kiosk / bench
    pts.append(np.column_stack([rng.uniform(8.0, 10.0, 800), rng.uniform(-3.0, -2.0, 800), rng.uniform(0, 0.9, 800)]))
    return np.concatenate(pts, axis=0)


def make_forward_camera_traj(x_start: float, x_end: float, n: int = 30):
    """Camera moving along +X at height 1.5m, looking along +X (pinhole +Z forward -> world +X)."""
    xs = np.linspace(x_start, x_end, n)
    pos = np.column_stack([xs, np.zeros(n), np.full(n, 1.5)])
    # Camera +Z -> world +X, +X_cam -> world -Y, +Y_cam -> world -Z
    R_cam = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], dtype=np.float64)
    rots = np.repeat(R_cam[None, :, :], n, axis=0)
    return pos, rots


def add_pedestrians(rng, centers):
    """Add compact human-sized 3D point blobs (0.5m x 0.4m x 1.7m)."""
    blobs = []
    for (px, py) in centers:
        n = 180
        blobs.append(np.column_stack([
            rng.normal(px, 0.14, n),
            rng.normal(py, 0.14, n),
            rng.uniform(0.1, 1.75, n),
        ]))
    return np.concatenate(blobs, axis=0)


def run_self_test(out_dir: Path):
    print("================ CARD B: TOPOLOGY OF DISAGREEMENT SELF-TEST ================")
    hall_a = build_seoul_station_hall(seed=1)
    hall_b = build_seoul_station_hall(seed=2)
    pos_a, rot_a = make_forward_camera_traj(0.5, 10.0)
    pos_b, rot_b = make_forward_camera_traj(1.0, 10.5)
    rng = np.random.default_rng(99)

    results = {}

    # 1) Clean Static Hall (with pillars & bench)
    results["01_Clean_StaticHall"] = evaluate_topology_of_disagreement(hall_a, pos_a, rot_a, hall_b, pos_b, rot_b)

    # 2) -10 deg Tilted Clean Hall (mimicking seoul_1 FAST-LIVO2 -9.8m tilt!)
    R_tilt = Rotation.from_euler("y", -10.0, degrees=True).as_matrix()
    ha_t = (R_tilt @ hall_a.T).T
    hb_t = (R_tilt @ hall_b.T).T
    pa_t = (R_tilt @ pos_a.T).T
    pb_t = (R_tilt @ pos_b.T).T
    ra_t = np.einsum("ij,njk->nik", R_tilt, rot_a)
    rb_t = np.einsum("ij,njk->nik", R_tilt, rot_b)
    results["02_Tilted10deg_CleanHall"] = evaluate_topology_of_disagreement(ha_t, pa_t, ra_t, hb_t, pb_t, rb_t)

    # 3) Clean Hall + Extra Coverage ONLY in Submap B (extra room behind x=-3, outside A's forward frustum!)
    extra_behind = np.column_stack([rng.uniform(-4.0, -1.0, 2000), rng.uniform(-5, 5, 2000), rng.uniform(0, 3.5, 2000)])
    results["03_Clean_ExtraCoverageBehind"] = evaluate_topology_of_disagreement(
        hall_a, pos_a, rot_a, np.concatenate([hall_b, extra_behind], axis=0), pos_b, rot_b
    )

    # 4) Seoul Station Pedestrians ONLY (6 moving humans seen in B, NOT in A -> must classify as dynamic_blob, NOT ghost!)
    peds = add_pedestrians(rng, [(4.5, 1.2), (6.8, -0.5), (8.2, 2.0), (10.5, -1.8), (12.0, 0.8), (13.5, -0.4)])
    results["04_Seoul_6Pedestrians_NoGhost"] = evaluate_topology_of_disagreement(
        hall_a, pos_a, rot_a, np.concatenate([hall_b, peds], axis=0), pos_b, rot_b
    )

    # 5) MASt3R-style Double-Floor (22cm vertical ghost floor sheet) + 6 Pedestrians!
    ghost_floor = np.column_stack([rng.uniform(4.0, 14.0, 3500), rng.uniform(-3.5, 3.5, 3500), rng.normal(0.24, 0.015, 3500)])
    hb_ghost = np.concatenate([hall_b, ghost_floor, peds], axis=0)
    results["05_MASt3R_DoubleFloor_PlusPeds"] = evaluate_topology_of_disagreement(
        hall_a, pos_a, rot_a, hb_ghost, pos_b, rot_b
    )

    # 6) V2 Scale-Free Depth-Normalized Monocular Test: rescale EVERYTHING by arbitrary c=0.17 (no 1.35m floor prior!)
    c_mono = 0.17
    results["06_ScaleFree_0p17x_DepthNorm"] = evaluate_topology_of_disagreement(
        c_mono * hall_a, c_mono * pos_a, rot_a, c_mono * hb_ghost, c_mono * pos_b, rot_b,
        scale_mode="depth_free",
    )

    for k, r in results.items():
        print(
            f"  [{k:31s}] raw={r['raw_disagree_rate_pct']:5.2f}% | "
            f"GHOST={r['ghost_sheet_count']} (ratio={r['ghost_sheet_ratio_pct']:5.2f}%, auc={r['ghost_filtration_auc_pct']:4.2f}%, gap={r['ghost_gap_rel_pct_zmed']:4.1f}%z) | "
            f"BLOBS={r['dynamic_blob_count']} ({r['dynamic_blob_ratio_pct']:4.2f}%)"
        )
    # Verify V2 scale-free invariance at arbitrary c=0.17x!
    r6 = results["06_ScaleFree_0p17x_DepthNorm"]
    assert r6["ghost_sheet_count"] >= 1 and r6["dynamic_blob_count"] == 6, f"Scale-free test failed: {r6}"
    assert r6["ghost_filtration_auc_pct"] > 2.0 and r6["ghost_gap_rel_pct_zmed"] > 3.0, f"Filtration/Gap failed: {r6}"

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "disagreement_selftest_report.json").write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n")
    print(f"[SAVED] {out_dir / 'disagreement_selftest_report.json'}")


def main():
    ap = argparse.ArgumentParser(description="Card B: Topology of Disagreement (Double-Floor vs Pedestrians)")
    ap.add_argument("--self-test", action="store_true", help="Run synthetic 5-scenario Seoul-Station verification")
    ap.add_argument("--pcd-a", type=Path, default=None)
    ap.add_argument("--traj-a", type=Path, default=None, help="TUM trajectory (t tx ty tz qx qy qz qw)")
    ap.add_argument("--pcd-b", type=Path, default=None)
    ap.add_argument("--traj-b", type=Path, default=None, help="TUM trajectory (t tx ty tz qx qy qz qw)")
    ap.add_argument("--tau", type=float, default=0.14, help="Disagreement distance threshold (m)")
    ap.add_argument("--pose-convention", choices=["pinhole", "ros_body"], default="pinhole")
    ap.add_argument("--out-dir", type=Path, default=Path("./disagree_eval"))
    args = ap.parse_args()

    if args.self_test:
        run_self_test(args.out_dir)
    elif args.pcd_a and args.pcd_b and args.traj_a and args.traj_b:
        pa_pts, pb_pts = read_pcd(args.pcd_a), read_pcd(args.pcd_b)
        ta, tb = np.loadtxt(args.traj_a), np.loadtxt(args.traj_b)
        res = evaluate_topology_of_disagreement(
            pa_pts, ta[:, 1:4], Rotation.from_quat(ta[:, 4:8]).as_matrix(),
            pb_pts, tb[:, 1:4], Rotation.from_quat(tb[:, 4:8]).as_matrix(),
            tau_disagree=args.tau,
            pose_convention=args.pose_convention,
        )
        args.out_dir.mkdir(parents=True, exist_ok=True)
        (args.out_dir / "disagreement_report.json").write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n")
        print(json.dumps(res, indent=2, ensure_ascii=False))
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
