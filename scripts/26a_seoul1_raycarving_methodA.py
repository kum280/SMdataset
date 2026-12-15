#!/usr/bin/env python3
"""26a_seoul1_raycarving_methodA.py
Side-quest: Clean Dynamic Object (Pedestrian / Vehicle) Removal on seoul_1 TRUE-RGB Map.

Method A — Pure 3D Geometric Free-Space Ray-Carving (DUFOMap / Dynablox style, 0% Deep Learning):
  1. Reconstructs the exact Z-up global TRUE-RGB FAST-LIVO2 map (16.3M pts, 5 cm dedup)
     and exact per-timestamp global Z-up LiDAR poses (R_gw, t_gw) across all 10 submaps.
  2. Streams raw 10 Hz Livox Avia PointCloud2 scans from /home/jiji/seoul_1/seoul_1_0.db3.
  3. Runs Numba-accelerated 3D Amanatides-Woo DDA Ray-Tracing on a 10 cm voxel grid:
       - Records per-voxel hit_scans, free_scans (max 1 per scan!), first_hit_scan, last_hit_scan.
       - Applies distance-adaptive safety margin before hit endpoint so walls/floors are never eroded.
  4. Computes local ground elevation z_ground(x, y) (1 m grid + trajectory-guided filtering)
     to strictly protect sidewalks, roads, and stairs (h_ag < 0.12 m).
  5. Classifies Dynamic Core voxels via free-space penetration ratio & temporal transience,
     grows a conservative 1-voxel (10 cm) non-static-core halo to strip arms/ankles/streaks,
     and exports:
       - Method A clean TRUE-RGB map (03_seoul1_FASTLIVO2_A_광선투과_사람제거_RGB.pcd)
       - Removed dynamic points only for instant CloudCompare toggle verification
       - Compact cache (cache_seoul1_raycarving.npz) for Method C (Hybrid + 2D AI).
"""
import importlib.util
import sqlite3
import struct
import time
from pathlib import Path

import numba as nb
import numpy as np
from scipy.ndimage import median_filter
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

SEOUL_WORK = Path("/home/jiji/.gemini/antigravity/brain/55c9e373-3d5d-4db3-a759-6533b78b0ace/scratch/seoul1_work")
DB3_PATH = Path("/home/jiji/seoul_1/seoul_1_0.db3")
OUT_PCD_DIR = Path("/home/jiji/Desktop/MAP test/04_서울역_정제맵_PCD")
OUT_RES_DIR = Path("/home/jiji/SMdataset/results/phase4_seoul1_cleaned")
CACHE_NPZ = OUT_RES_DIR / "cache_seoul1_raycarving.npz"

EXT_T_IL = np.array([0.04165, 0.02326, -0.0284], dtype=np.float64)


def _load(name: str, path: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


snap = _load("snap", "/home/jiji/SMdataset/scripts/12_render_cardb_pcd_snapshots.py")
cardB = _load("cardB", "/home/jiji/SMdataset/scripts/10_topology_of_disagreement.py")
runner = _load("runner", "/home/jiji/SMdataset/scripts/run_card_ab_linux.py")
merger = _load("merger", "/home/jiji/SMdataset/scripts/11_build_full_cardb_merged_pcds.py")


def voxel_dedup_rgb(xyz: np.ndarray, rgb: np.ndarray, voxel_size: float = 0.05):
    keys = np.floor(xyz / voxel_size).astype(np.int64)
    mins = keys.min(axis=0)
    sh = keys - mins
    dims = sh.max(axis=0) + 1
    flat = (sh[:, 0] * dims[1] + sh[:, 1]) * dims[2] + sh[:, 2]
    _, idx = np.unique(flat, return_index=True)
    return xyz[idx], rgb[idx]


def build_global_map_and_poses(slam_dir: Path, voxel_size: float = 0.05):
    """Build exact Z-up TRUE-RGB map AND unified global Z-up IMU pose timeline."""
    prim, _ = runner.discover_submaps_in_dir(slam_dir)
    prim = [e for e in prim if e["pcd"] is not None and e["traj"] is not None]
    globals_T, trajs = merger.build_global_chain("seoul1_livo_ray", slam_dir, prim, is_metric=True)
    pts0, _ = snap.read_rgb_pcd(Path(prim[0]["pcd"]))
    pose_conv = runner.detect_pose_convention(trajs[0][1], trajs[0][2], is_metric_hint=True, pts=pts0)
    R_zup = cardB._rotation_to_zup(trajs[0][2], pose_conv)

    xyz_list, rgb_list = [], []
    # Also collect per-submap global poses; for overlapping timestamps choose pose from submap whose center is closest!
    sub_pose_records = []  # list of (ts, R_gw_3x3, t_gw_3, dist_to_center)
    for k, e in enumerate(prim):
        pxyz, prgb = snap.read_rgb_pcd(Path(e["pcd"]))
        Sk, Rk, tk = globals_T[k]
        pxyz_g = (Sk * (Rk @ pxyz.T).T) + tk
        pxyz_z = (R_zup @ pxyz_g.T).T
        xyz_list.append(pxyz_z.astype(np.float32))
        rgb_list.append(prgb)

        pdat = np.loadtxt(Path(e["traj"]))
        ts_k = pdat[:, 0]
        t_mid = 0.5 * (ts_k[0] + ts_k[-1])
        t_wi = pdat[:, 1:4]
        R_wi = Rotation.from_quat(pdat[:, 4:8]).as_matrix()  # (N, 3, 3)
        R_total = R_zup @ Rk  # Sk ~ 1.0 for metric FAST-LIVO2
        t_gw = (R_zup @ ((Sk * (Rk @ t_wi.T).T) + tk).T).T
        R_gw = np.einsum("ij,njk->nik", R_total, R_wi)
        d_mid = np.abs(ts_k - t_mid)
        sub_pose_records.append((ts_k, R_gw, t_gw, d_mid, float(Sk)))

    xyz_all = np.concatenate(xyz_list, axis=0)
    rgb_all = np.concatenate(rgb_list, axis=0)
    xyz_d, rgb_d = voxel_dedup_rgb(xyz_all, rgb_all, voxel_size=voxel_size)
    print(f"[MAP] Chained {len(prim)} submaps -> {len(xyz_all):,} raw -> {len(xyz_d):,} dedup TRUE-RGB pts", flush=True)

    # Merge submap poses by rounding timestamp to 10 ms bins, keeping pose closest to its submap center
    best_by_bin = {}
    for ts_k, R_gw, t_gw, d_mid, Sk in sub_pose_records:
        for i in range(len(ts_k)):
            b = int(round(ts_k[i] * 100.0))
            if (b not in best_by_bin) or (d_mid[i] < best_by_bin[b][0]):
                best_by_bin[b] = (d_mid[i], ts_k[i], R_gw[i], t_gw[i], Sk)

    bins_sorted = sorted(best_by_bin.keys())
    pose_ts = np.array([best_by_bin[b][1] for b in bins_sorted], dtype=np.float64)
    pose_R = np.stack([best_by_bin[b][2] for b in bins_sorted], axis=0).astype(np.float64)
    pose_t = np.stack([best_by_bin[b][3] for b in bins_sorted], axis=0).astype(np.float64)
    pose_S = np.array([best_by_bin[b][4] for b in bins_sorted], dtype=np.float64)
    print(f"[POSES] Unified global timeline: {len(pose_ts)} poses ({pose_ts[-1]-pose_ts[0]:.1f}s)", flush=True)
    return xyz_d, rgb_d, pose_ts, pose_R, pose_t, pose_S


def parse_pc2_xyz(blob: bytes):
    """Fast parser for Livox PointCloud2 CDR blob (22-byte point_step, x,y,z float32 at offset 0..12)."""
    off = 4
    sec, nsec = struct.unpack_from("<iI", blob, off); off += 8
    slen, = struct.unpack_from("<I", blob, off); off += 4
    off = ((off + slen + 3) & ~3)
    height, width = struct.unpack_from("<II", blob, off); off += 8
    nfields, = struct.unpack_from("<I", blob, off); off += 4
    for _ in range(nfields):
        off = (off + 3) & ~3
        fl, = struct.unpack_from("<I", blob, off); off += 4
        off = ((off + fl + 3) & ~3) + 12
    off = ((off + 1 + 3) & ~3)
    point_step, _ = struct.unpack_from("<II", blob, off); off += 8
    dlen, = struct.unpack_from("<I", blob, off); off += 4
    data = blob[off:off + dlen]
    npts = len(data) // point_step
    # Zero-copy strided view for x, y, z float32
    raw = np.frombuffer(data, dtype=np.uint8, count=npts * point_step).reshape(npts, point_step)
    xyz = np.ascontiguousarray(raw[:, :12]).view(np.float32).reshape(npts, 3)
    return sec + nsec * 1e-9, xyz


@nb.njit(cache=True)
def _bsearch(arr, val):
    lo = 0
    hi = arr.shape[0] - 1
    while lo <= hi:
        mid = (lo + hi) >> 1
        v = arr[mid]
        if v == val:
            return mid
        elif v < val:
            lo = mid + 1
        else:
            hi = mid - 1
    return -1


@nb.njit(cache=True)
def trace_scan_dda(
    ox, oy, oz,
    pts_w,
    scan_id,
    origin_x, origin_y, origin_z,
    inv_v,
    dy_dim, dz_dim,
    dx_dim,
    map_keys,
    hit_scans, free_scans,
    first_hit, last_hit,
    last_hit_id, last_free_id,
):
    """3D Amanatides-Woo DDA ray tracing from sensor origin to each unique scan endpoint."""
    n = pts_w.shape[0]
    for i in range(n):
        qx = pts_w[i, 0]
        qy = pts_w[i, 1]
        qz = pts_w[i, 2]
        vx = qx - ox
        vy = qy - oy
        vz = qz - oz
        dist = np.sqrt(vx * vx + vy * vy + vz * vz)
        if dist < 0.8 or dist > 42.0:
            continue

        # 1) Mark hit voxel (max once per scan)
        hx = int(np.floor((qx - origin_x) * inv_v))
        hy = int(np.floor((qy - origin_y) * inv_v))
        hz = int(np.floor((qz - origin_z) * inv_v))
        if 0 <= hx < dx_dim and 0 <= hy < dy_dim and 0 <= hz < dz_dim:
            hkey = (np.int64(hx) * dy_dim + np.int64(hy)) * dz_dim + np.int64(hz)
            hidx = _bsearch(map_keys, hkey)
            if hidx >= 0 and last_hit_id[hidx] != scan_id:
                last_hit_id[hidx] = scan_id
                hit_scans[hidx] += 1
                if first_hit[hidx] < 0:
                    first_hit[hidx] = scan_id
                last_hit[hidx] = scan_id

        # 2) Cast free-space ray from start_d to end_d = dist - safety_margin
        margin = 0.35 if (0.025 * dist) < 0.35 else (0.025 * dist)
        end_d = dist - margin
        start_d = 0.65
        if end_d <= start_d + 0.15:
            continue

        inv_d = 1.0 / dist
        dx_dir = vx * inv_d
        dy_dir = vy * inv_d
        dz_dir = vz * inv_d

        sx = ox + dx_dir * start_d
        sy = oy + dy_dir * start_d
        sz = oz + dz_dir * start_d

        ix = int(np.floor((sx - origin_x) * inv_v))
        iy = int(np.floor((sy - origin_y) * inv_v))
        iz = int(np.floor((sz - origin_z) * inv_v))

        # Step sizes and initial tMax in meters along ray (relative to start_d)
        step_x = 1 if dx_dir > 0.0 else (-1 if dx_dir < 0.0 else 0)
        step_y = 1 if dy_dir > 0.0 else (-1 if dy_dir < 0.0 else 0)
        step_z = 1 if dz_dir > 0.0 else (-1 if dz_dir < 0.0 else 0)

        vsize = 1.0 / inv_v
        if step_x != 0:
            next_x = origin_x + (ix + (1 if step_x > 0 else 0)) * vsize
            t_max_x = (next_x - sx) / dx_dir
            t_del_x = vsize / abs(dx_dir)
        else:
            t_max_x = 1e30
            t_del_x = 1e30

        if step_y != 0:
            next_y = origin_y + (iy + (1 if step_y > 0 else 0)) * vsize
            t_max_y = (next_y - sy) / dy_dir
            t_del_y = vsize / abs(dy_dir)
        else:
            t_max_y = 1e30
            t_del_y = 1e30

        if step_z != 0:
            next_z = origin_z + (iz + (1 if step_z > 0 else 0)) * vsize
            t_max_z = (next_z - sz) / dz_dir
            t_del_z = vsize / abs(dz_dir)
        else:
            t_max_z = 1e30
            t_del_z = 1e30

        max_len = end_d - start_d
        t_cur = 0.0
        while t_cur <= max_len:
            if 0 <= ix < dx_dim and 0 <= iy < dy_dim and 0 <= iz < dz_dim:
                fkey = (np.int64(ix) * dy_dim + np.int64(iy)) * dz_dim + np.int64(iz)
                fidx = _bsearch(map_keys, fkey)
                if fidx >= 0 and last_free_id[fidx] != scan_id and last_hit_id[fidx] != scan_id:
                    last_free_id[fidx] = scan_id
                    free_scans[fidx] += 1

            if t_max_x < t_max_y:
                if t_max_x < t_max_z:
                    t_cur = t_max_x
                    t_max_x += t_del_x
                    ix += step_x
                else:
                    t_cur = t_max_z
                    t_max_z += t_del_z
                    iz += step_z
            else:
                if t_max_y < t_max_z:
                    t_cur = t_max_y
                    t_max_y += t_del_y
                    iy += step_y
                else:
                    t_cur = t_max_z
                    t_max_z += t_del_z
                    iz += step_z


@nb.njit(cache=True)
def dilate_dynamic_halo(
    dyn_core, static_core, vox_hag,
    vx_arr, vy_arr, vz_arr,
    dx_dim, dy_dim, dz_dim,
    map_keys,
    free_scans, hit_scans,
    h_min, h_max,
):
    """Grow 1-voxel (10 cm) halo from Dynamic Core into adjacent non-static-core voxels
    to cleanly remove limbs, ankles, backpacks, and motion-blur shells without touching walls/ground."""
    out = dyn_core.copy()
    n = dyn_core.shape[0]
    for i in range(n):
        if not dyn_core[i]:
            continue
        cx, cy, cz = vx_arr[i], vy_arr[i], vz_arr[i]
        for dx in (-1, 0, 1):
            nx = cx + dx
            if nx < 0 or nx >= dx_dim:
                continue
            for dy in (-1, 0, 1):
                ny = cy + dy
                if ny < 0 or ny >= dy_dim:
                    continue
                for dz in (-1, 0, 1):
                    if dx == 0 and dy == 0 and dz == 0:
                        continue
                    nz = cz + dz
                    if nz < 0 or nz >= dz_dim:
                        continue
                    nkey = (np.int64(nx) * dy_dim + np.int64(ny)) * dz_dim + np.int64(nz)
                    nidx = _bsearch(map_keys, nkey)
                    if nidx >= 0 and (not out[nidx]) and (not static_core[nidx]):
                        h = vox_hag[nidx]
                        if h_min <= h <= h_max:
                            # Only absorb into dynamic if not strongly static
                            if free_scans[nidx] >= 1 or hit_scans[nidx] <= 6:
                                out[nidx] = True
    return out


def compute_local_ground_height(xyz: np.ndarray, pose_t: np.ndarray, cell_size: float = 1.0):
    """Estimate smooth local ground elevation z_ground(x, y) using 1 m grid 5th-percentile Z
    guided by handheld sensor height (~1.35 m above ground) so roofs/overpasses never corrupt ground."""
    xy_min = xyz[:, :2].min(axis=0) - cell_size
    xy_max = xyz[:, :2].max(axis=0) + cell_size
    nx = int(np.ceil((xy_max[0] - xy_min[0]) / cell_size)) + 1
    ny = int(np.ceil((xy_max[1] - xy_min[1]) / cell_size)) + 1

    # Estimate nearest sensor Z for each point (coarse via pose KDTree in XY)
    pose_tree = cKDTree(pose_t[:, :2])
    d_tr, idx_tr = pose_tree.query(xyz[:, :2], k=1, workers=-1)
    sensor_z = pose_t[idx_tr, 2]
    # Keep candidate ground points within [-3.5m, +0.3m] below nearest trajectory height
    cand = (xyz[:, 2] < sensor_z - 0.5) & (xyz[:, 2] > sensor_z - 4.0)
    gx = np.floor((xyz[cand, 0] - xy_min[0]) / cell_size).astype(np.int32)
    gy = np.floor((xyz[cand, 1] - xy_min[1]) / cell_size).astype(np.int32)
    gz = xyz[cand, 2]

    # Fast grid 5th-percentile using sorted flat cell indices
    flat = gx.astype(np.int64) * ny + gy.astype(np.int64)
    order = np.argsort(flat)
    flat_s = flat[order]
    gz_s = gz[order]
    uniq_cells, starts, counts = np.unique(flat_s, return_index=True, return_counts=True)

    grid = np.full((nx, ny), np.nan, dtype=np.float32)
    for uc, st, cnt in zip(uniq_cells, starts, counts):
        if cnt >= 5:
            cx, cy = int(uc // ny), int(uc % ny)
            grid[cx, cy] = np.percentile(gz_s[st:st + cnt], 5)

    # Fill missing cells via nearest known ground cell + 3x3 median smoothing
    known_x, known_y = np.where(np.isfinite(grid))
    miss_x, miss_y = np.where(~np.isfinite(grid))
    if len(miss_x) > 0 and len(known_x) > 0:
        ktree = cKDTree(np.column_stack([known_x, known_y]))
        _, nn = ktree.query(np.column_stack([miss_x, miss_y]), k=1, workers=-1)
        grid[miss_x, miss_y] = grid[known_x[nn], known_y[nn]]

    grid_smooth = median_filter(grid, size=3)

    # Query ground elevation for every point
    px = np.clip(np.floor((xyz[:, 0] - xy_min[0]) / cell_size).astype(np.int32), 0, nx - 1)
    py = np.clip(np.floor((xyz[:, 1] - xy_min[1]) / cell_size).astype(np.int32), 0, ny - 1)
    z_g = grid_smooth[px, py]
    return z_g, grid_smooth, xy_min, cell_size


def main():
    t0 = time.time()
    OUT_PCD_DIR.mkdir(parents=True, exist_ok=True)
    OUT_RES_DIR.mkdir(parents=True, exist_ok=True)

    # 1) Build TRUE-RGB global map + unified global pose timeline
    xyz_rgb, col_rgb, pose_ts, pose_R, pose_t, pose_S = build_global_map_and_poses(
        SEOUL_WORK / "fastlivo2_submaps", voxel_size=0.05
    )

    # 2) Build 10 cm voxel index over TRUE-RGB map points
    vox_size = 0.10
    inv_v = 1.0 / vox_size
    origin = xyz_rgb.min(axis=0).astype(np.float64) - 0.5
    vi = np.floor((xyz_rgb - origin) * inv_v).astype(np.int64)
    dims = vi.max(axis=0) + 2
    dx_dim, dy_dim, dz_dim = int(dims[0]), int(dims[1]), int(dims[2])
    pt_keys = (vi[:, 0] * dy_dim + vi[:, 1]) * dz_dim + vi[:, 2]
    map_keys, pt_to_vox = np.unique(pt_keys, return_inverse=True)
    n_vox = len(map_keys)
    print(f"[VOXEL] 10cm grid dims={dx_dim}x{dy_dim}x{dz_dim}, occupied voxels={n_vox:,}", flush=True)

    # Compute local ground height & per-voxel height above ground (h_ag)
    z_ground_pts, ground_grid, g_xy_min, g_cell = compute_local_ground_height(xyz_rgb, pose_t, cell_size=1.0)
    pt_hag = (xyz_rgb[:, 2] - z_ground_pts).astype(np.float32)

    # Decode voxel (vx, vy, vz) and compute mean voxel h_ag
    vz_arr = (map_keys % dz_dim).astype(np.int32)
    tmp = map_keys // dz_dim
    vy_arr = (tmp % dy_dim).astype(np.int32)
    vx_arr = (tmp // dy_dim).astype(np.int32)

    vox_z_sum = np.bincount(pt_to_vox, weights=pt_hag, minlength=n_vox)
    vox_pt_cnt = np.bincount(pt_to_vox, minlength=n_vox)
    vox_hag = (vox_z_sum / np.maximum(vox_pt_cnt, 1)).astype(np.float32)

    # 3) Stream LiDAR scans from seoul_1_0.db3 (stride=2 -> 5 Hz, 2,269 scans) and run Numba DDA Ray-Carving!
    hit_scans = np.zeros(n_vox, dtype=np.int32)
    free_scans = np.zeros(n_vox, dtype=np.int32)
    first_hit = np.full(n_vox, -1, dtype=np.int32)
    last_hit = np.full(n_vox, -1, dtype=np.int32)
    last_hit_id = np.full(n_vox, -1, dtype=np.int32)
    last_free_id = np.full(n_vox, -1, dtype=np.int32)

    con = sqlite3.connect(str(DB3_PATH))
    cur = con.cursor()
    cur.execute("SELECT id FROM topics WHERE name='/livox/lidar'")
    lidar_tid = cur.fetchone()[0]
    cur.execute("SELECT data FROM messages WHERE topic_id=? ORDER BY timestamp", (lidar_tid,))

    stride = 2
    n_processed = 0
    n_skipped = 0
    t_ray0 = time.time()
    # Sanity alignment check on 5 scans
    align_errs = []
    sample_tree = None

    scan_idx = 0
    row_i = 0
    while True:
        rows = cur.fetchmany(64)
        if not rows:
            break
        for (blob,) in rows:
            cur_i = row_i
            row_i += 1
            if cur_i % stride != 0:
                continue
            ts_s, xyz_l = parse_pc2_xyz(blob)
            # Match pose within 60 ms
            pi = int(np.searchsorted(pose_ts, ts_s))
            if pi >= len(pose_ts):
                pi = len(pose_ts) - 1
            elif pi > 0 and abs(pose_ts[pi - 1] - ts_s) < abs(pose_ts[pi] - ts_s):
                pi -= 1
            if abs(pose_ts[pi] - ts_s) > 0.06:
                n_skipped += 1
                continue

            # Filter valid LiDAR range
            m = np.isfinite(xyz_l).all(axis=1)
            xyz_l = xyz_l[m]
            r2 = (xyz_l * xyz_l).sum(axis=1)
            xyz_l = xyz_l[(r2 > 0.64) & (r2 < 1764.0)]  # 0.8m .. 42m
            if len(xyz_l) < 100:
                continue

            R_gw = pose_R[pi]
            t_gw = pose_t[pi]
            S_k = pose_S[pi]
            # Exact global Z-up LiDAR origin & endpoints: p_W = S_k * R_gw @ (p_L + ext_T) + t_gw
            origin_l = S_k * (R_gw @ EXT_T_IL) + t_gw
            pts_w = (S_k * (R_gw @ (xyz_l.astype(np.float64) + EXT_T_IL).T).T) + t_gw

            # Deduplicate endpoints to unique 10 cm voxels per scan (5x faster, exact same rays!)
            ev = np.floor((pts_w - origin) * inv_v).astype(np.int64)
            ok = (ev[:, 0] >= 0) & (ev[:, 0] < dx_dim) & (ev[:, 1] >= 0) & (ev[:, 1] < dy_dim) & (ev[:, 2] >= 0) & (ev[:, 2] < dz_dim)
            ev = ev[ok]
            pts_w_ok = pts_w[ok]
            ek = (ev[:, 0] * dy_dim + ev[:, 1]) * dz_dim + ev[:, 2]
            _, uidx = np.unique(ek, return_index=True)
            pts_u = np.ascontiguousarray(pts_w_ok[uidx], dtype=np.float64)

            if n_processed in (50, 400, 900, 1400, 1900):
                if sample_tree is None:
                    rng = np.random.default_rng(0)
                    sample_tree = cKDTree(xyz_rgb[rng.choice(len(xyz_rgb), 500000, replace=False)])
                dd, _ = sample_tree.query(pts_u[::4], k=1, workers=-1)
                align_errs.append(float(np.median(dd)))

            trace_scan_dda(
                float(origin_l[0]), float(origin_l[1]), float(origin_l[2]),
                pts_u,
                scan_idx,
                float(origin[0]), float(origin[1]), float(origin[2]),
                float(inv_v),
                np.int64(dy_dim), np.int64(dz_dim),
                np.int64(dx_dim),
                map_keys,
                hit_scans, free_scans,
                first_hit, last_hit,
                last_hit_id, last_free_id,
            )
            scan_idx += 1
            n_processed += 1
            if n_processed % 400 == 0:
                print(f"  [RAY-CARVING] {n_processed} scans traced in {time.time()-t_ray0:.1f}s ...", flush=True)

    con.close()
    print(f"[RAY-CARVING] DONE! {n_processed} scans traced (skipped {n_skipped}) in {time.time()-t_ray0:.1f}s | sample align medians (m): {np.round(align_errs, 3)}", flush=True)

    # 4) Classify Dynamic Voxels (Method A — Pure 3D Ray-Carving)
    total_obs = hit_scans + free_scans
    free_ratio = free_scans / np.maximum(total_obs, 1).astype(np.float32)
    span_scans = np.where(first_hit >= 0, last_hit - first_hit, 0)

    # Static Core: observed consistently as hit with very little free-space penetration
    static_core = (
        (vox_hag < 0.12)
        | ((hit_scans >= 8) & (free_ratio < 0.35))
        | ((span_scans >= 80) & (free_ratio < 0.75))  # persistent >16s thin poles/signs!
    )

    # Dynamic Core: clearly penetrated by free-space rays from >=4 different timestamps,
    # above protected ground (0.12 m) and below high building facades/canopies (3.2 m)
    in_dyn_height = (vox_hag >= 0.12) & (vox_hag <= 3.20)
    dyn_core_A = (
        in_dyn_height
        & (~static_core)
        & (
            ((free_scans >= 4) & (free_ratio >= 0.55))
            | ((free_scans >= 3) & (hit_scans <= 2))
            | ((free_scans >= 8) & (free_ratio >= 0.45) & (span_scans < 50))
        )
    )
    # Protect thin poles that got hit many times even if some grazing rays passed
    thin_pole_guard = (hit_scans >= 15) & (free_ratio < 0.78)
    dyn_core_A &= ~thin_pole_guard

    # Grow 1-voxel (10 cm) halo around Dynamic Core into non-static-core voxels (cleans arms/ankles/streaks!)
    dyn_vox_A = dilate_dynamic_halo(
        dyn_core_A, static_core, vox_hag,
        vx_arr, vy_arr, vz_arr,
        dx_dim, dy_dim, dz_dim,
        map_keys, free_scans, hit_scans,
        0.08, 2.80,
    )
    # Second mild halo pass ONLY into voxels that ALSO have free_scans >= 1 and low hit_scans <= 3
    dyn_vox_A = dilate_dynamic_halo(
        dyn_vox_A, static_core | (free_scans == 0) | (hit_scans > 3), vox_hag,
        vx_arr, vy_arr, vz_arr,
        dx_dim, dy_dim, dz_dim,
        map_keys, free_scans, hit_scans,
        0.08, 2.60,
    )

    pt_dyn_A = dyn_vox_A[pt_to_vox] & (pt_hag >= 0.08)
    keep_A = ~pt_dyn_A
    print(
        f"[METHOD A] Dynamic voxels: core={dyn_core_A.sum():,} -> halo={dyn_vox_A.sum():,} / {n_vox:,} "
        f"| Removed {pt_dyn_A.sum():,} pts ({pt_dyn_A.mean()*100:.2f}%) -> kept {keep_A.sum():,} pts",
        flush=True,
    )

    # 5) Export Method A TRUE-RGB PCDs
    p_clean_A = OUT_PCD_DIR / "03_seoul1_FASTLIVO2_A_광선투과_사람제거_RGB.pcd"
    p_rem_A = OUT_PCD_DIR / "03b_seoul1_FASTLIVO2_A_제거된동적객체만_RGB.pcd"
    cardB.write_rgb_pcd(p_clean_A, xyz_rgb[keep_A], col_rgb[keep_A])
    cardB.write_rgb_pcd(p_rem_A, xyz_rgb[pt_dyn_A], col_rgb[pt_dyn_A])
    print(
        f"[EXPORT A] Clean: {p_clean_A.name} ({p_clean_A.stat().st_size/1e6:.1f} MB) | "
        f"Removed-Only: {p_rem_A.name} ({p_rem_A.stat().st_size/1e6:.1f} MB)",
        flush=True,
    )

    # 6) Save cache for Method C (2D AI + 3D Hybrid) and visual comparisons!
    np.savez(
        CACHE_NPZ,
        xyz_rgb=xyz_rgb,
        col_rgb=col_rgb,
        pose_ts=pose_ts,
        pose_R=pose_R,
        pose_t=pose_t,
        pose_S=pose_S,
        origin=origin,
        dims=dims,
        vox_size=np.float64(vox_size),
        map_keys=map_keys,
        pt_to_vox=pt_to_vox.astype(np.int32),
        pt_hag=pt_hag,
        vox_hag=vox_hag,
        vx_arr=vx_arr,
        vy_arr=vy_arr,
        vz_arr=vz_arr,
        hit_scans=hit_scans,
        free_scans=free_scans,
        first_hit=first_hit,
        last_hit=last_hit,
        static_core=static_core,
        dyn_core_A=dyn_core_A,
        dyn_vox_A=dyn_vox_A,
        pt_dyn_A=pt_dyn_A,
    )
    print(f"[CACHE] Saved {CACHE_NPZ} ({CACHE_NPZ.stat().st_size/1e6:.1f} MB) | Total elapsed: {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
