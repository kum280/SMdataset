#!/usr/bin/env python3
"""26c_seoul1_driftfree_A_and_C.py
Per-Submap Drift-Free 3D Free-Space Ray-Carving (Method A v2) + 2D GPU AI Fusion (Method C v2)!

Fixes the cross-submap loop-closure drift artifact discovered during visual inspection:
  - Runs 3D Amanatides-Woo DDA Ray-Carving INSIDE EACH SUBMAP (sub00..sub09) independently,
    in that submap's own exact (<1 cm self-consistent, 0 loop-drift!) frame BEFORE merging!
  - Thus static building walls, curbs, railings, and sidewalks are NEVER carved by drifted rays
    from another submap across the 339 m closed loop!
  - Then merges all 10 drift-free dynamic masks into the global Z-up TRUE-RGB map (16.3M pts),
    fuses with the already-computed GPU DeepLabV3 2D AI dynamic votes (Method B),
    exports all clean TRUE-RGB CloudCompare PCDs + Removed-Only verification PCDs,
    and renders high-res zoomed street-level comparison figures!
"""
import importlib.util
import sqlite3
import struct
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numba as nb
import numpy as np
from scipy.ndimage import median_filter
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

SEOUL_WORK = Path("/home/jiji/.gemini/antigravity/brain/55c9e373-3d5d-4db3-a759-6533b78b0ace/scratch/seoul1_work")
DB3_PATH = Path("/home/jiji/seoul_1/seoul_1_0.db3")
OUT_PCD_DIR = Path("/home/jiji/Desktop/MAP test/04_서울역_정제맵_PCD")
OUT_RES_DIR = Path("/home/jiji/SMdataset/results/phase4_seoul1_cleaned")
CACHE_A_OLD = OUT_RES_DIR / "cache_seoul1_raycarving.npz"
CACHE_AI = OUT_RES_DIR / "cache_seoul1_hybrid_ai.npz"
CARDB_PCD = Path("/home/jiji/Desktop/MAP test/card_ab_seoul1_pcd/seoul_1_fastlivo2_raw_FULL_cardB_colored.pcd")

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


def parse_pc2_xyz(blob: bytes):
    off = 4
    sec, nsec = struct.unpack_from("<iI", blob, off); off += 8
    slen, = struct.unpack_from("<I", blob, off); off += 4
    off = (off + slen + 3) & ~3
    _, _ = struct.unpack_from("<II", blob, off); off += 8
    nfields, = struct.unpack_from("<I", blob, off); off += 4
    for _ in range(nfields):
        off = (off + 3) & ~3
        fl, = struct.unpack_from("<I", blob, off); off += 4
        off = ((off + fl + 3) & ~3) + 12
    off = (off + 1 + 3) & ~3
    point_step, _ = struct.unpack_from("<II", blob, off); off += 8
    dlen, = struct.unpack_from("<I", blob, off); off += 4
    data = blob[off:off + dlen]
    npts = len(data) // point_step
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
def trace_scan_dda_sub(
    ox, oy, oz,
    pts_w,
    scan_id,
    origin_x, origin_y, origin_z,
    inv_v,
    dx_dim, dy_dim, dz_dim,
    map_keys,
    hit_scans, free_scans,
    first_hit, last_hit,
    last_hit_id, last_free_id,
):
    n = pts_w.shape[0]
    for i in range(n):
        qx = pts_w[i, 0]
        qy = pts_w[i, 1]
        qz = pts_w[i, 2]
        vx = qx - ox
        vy = qy - oy
        vz = qz - oz
        dist = np.sqrt(vx * vx + vy * vy + vz * vz)
        if dist < 0.8 or dist > 38.0:
            continue

        # 1) Hit voxel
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

        # 2) Free-space ray with generous safety margin (0.45 m or 3% of dist) to strictly protect walls!
        margin = 0.45 if (0.030 * dist) < 0.45 else (0.030 * dist)
        end_d = dist - margin
        start_d = 0.70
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

        step_x = 1 if dx_dir > 0.0 else (-1 if dx_dir < 0.0 else 0)
        step_y = 1 if dy_dir > 0.0 else (-1 if dy_dir < 0.0 else 0)
        step_z = 1 if dz_dir > 0.0 else (-1 if dz_dir < 0.0 else 0)

        vsize = 1.0 / inv_v
        if step_x != 0:
            next_x = origin_x + (ix + (1 if step_x > 0 else 0)) * vsize
            t_max_x = (next_x - sx) / dx_dir
            t_del_x = vsize / abs(dx_dir)
        else:
            t_max_x = 1e30; t_del_x = 1e30

        if step_y != 0:
            next_y = origin_y + (iy + (1 if step_y > 0 else 0)) * vsize
            t_max_y = (next_y - sy) / dy_dir
            t_del_y = vsize / abs(dy_dir)
        else:
            t_max_y = 1e30; t_del_y = 1e30

        if step_z != 0:
            next_z = origin_z + (iz + (1 if step_z > 0 else 0)) * vsize
            t_max_z = (next_z - sz) / dz_dir
            t_del_z = vsize / abs(dz_dir)
        else:
            t_max_z = 1e30; t_del_z = 1e30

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
                    t_cur = t_max_x; t_max_x += t_del_x; ix += step_x
                else:
                    t_cur = t_max_z; t_max_z += t_del_z; iz += step_z
            else:
                if t_max_y < t_max_z:
                    t_cur = t_max_y; t_max_y += t_del_y; iy += step_y
                else:
                    t_cur = t_max_z; t_max_z += t_del_z; iz += step_z


@nb.njit(cache=True)
def dilate_sub_halo(dyn_core, static_core, vox_hag, vx, vy, vz, dx_dim, dy_dim, dz_dim, map_keys, free_scans, hit_scans, h_min, h_max):
    out = dyn_core.copy()
    for i in range(dyn_core.shape[0]):
        if not dyn_core[i]:
            continue
        cx, cy, cz = vx[i], vy[i], vz[i]
        for dx in (-1, 0, 1):
            nx = cx + dx
            if nx < 0 or nx >= dx_dim: continue
            for dy in (-1, 0, 1):
                ny = cy + dy
                if ny < 0 or ny >= dy_dim: continue
                for dz in (-1, 0, 1):
                    if dx == 0 and dy == 0 and dz == 0: continue
                    nz = cz + dz
                    if nz < 0 or nz >= dz_dim: continue
                    nkey = (np.int64(nx) * dy_dim + np.int64(ny)) * dz_dim + np.int64(nz)
                    nidx = _bsearch(map_keys, nkey)
                    if nidx >= 0 and (not out[nidx]) and (not static_core[nidx]):
                        if h_min <= vox_hag[nidx] <= h_max:
                            if free_scans[nidx] >= 1 or hit_scans[nidx] <= 4:
                                out[nidx] = True
    return out


def compute_submap_ground(xyz: np.ndarray, pose_t: np.ndarray, cell_size: float = 1.0):
    xy_min = xyz[:, :2].min(axis=0) - cell_size
    xy_max = xyz[:, :2].max(axis=0) + cell_size
    nx = int(np.ceil((xy_max[0] - xy_min[0]) / cell_size)) + 1
    ny = int(np.ceil((xy_max[1] - xy_min[1]) / cell_size)) + 1
    ptree = cKDTree(pose_t[:, :2])
    _, idx = ptree.query(xyz[:, :2], k=1, workers=-1)
    sz = pose_t[idx, 2]
    cand = (xyz[:, 2] < sz - 0.5) & (xyz[:, 2] > sz - 3.5)
    gx = np.floor((xyz[cand, 0] - xy_min[0]) / cell_size).astype(np.int32)
    gy = np.floor((xyz[cand, 1] - xy_min[1]) / cell_size).astype(np.int32)
    gz = xyz[cand, 2]
    flat = gx.astype(np.int64) * ny + gy.astype(np.int64)
    order = np.argsort(flat)
    flat_s, gz_s = flat[order], gz[order]
    uc, st, cnt = np.unique(flat_s, return_index=True, return_counts=True)
    grid = np.full((nx, ny), np.nan, dtype=np.float32)
    for c, s, n in zip(uc, st, cnt):
        if n >= 5:
            grid[int(c // ny), int(c % ny)] = np.percentile(gz_s[s:s + n], 5)
    kx, ky = np.where(np.isfinite(grid))
    mx, my = np.where(~np.isfinite(grid))
    if len(mx) > 0 and len(kx) > 0:
        _, nn = cKDTree(np.column_stack([kx, ky])).query(np.column_stack([mx, my]), k=1, workers=-1)
        grid[mx, my] = grid[kx[nn], ky[nn]]
    grid = median_filter(grid, size=3)
    px = np.clip(np.floor((xyz[:, 0] - xy_min[0]) / cell_size).astype(np.int32), 0, nx - 1)
    py = np.clip(np.floor((xyz[:, 1] - xy_min[1]) / cell_size).astype(np.int32), 0, ny - 1)
    return xyz[:, 2] - grid[px, py]


def voxel_dedup_with_mask(xyz: np.ndarray, rgb: np.ndarray, dyn: np.ndarray, voxel_size: float = 0.05):
    """Deduplicate to 5 cm grid; a 5 cm cell is dynamic only if majority of submaps observing it say dynamic."""
    keys = np.floor(xyz / voxel_size).astype(np.int64)
    mins = keys.min(axis=0)
    sh = keys - mins
    dims = sh.max(axis=0) + 1
    flat = (sh[:, 0] * dims[1] + sh[:, 1]) * dims[2] + sh[:, 2]
    uniq, first_idx, inv = np.unique(flat, return_index=True, return_inverse=True)
    n_u = len(uniq)
    tot_c = np.bincount(inv, minlength=n_u)
    dyn_c = np.bincount(inv, weights=dyn.astype(np.int32), minlength=n_u)
    # If ANY submap saw it as dynamic AND majority (>=50%) of observations are dynamic
    is_dyn = (dyn_c * 2 >= tot_c) & (dyn_c >= 1)
    return xyz[first_idx], rgb[first_idx], is_dyn


def main():
    t0 = time.time()
    slam_dir = SEOUL_WORK / "fastlivo2_submaps"
    prim, _ = runner.discover_submaps_in_dir(slam_dir)
    prim = [e for e in prim if e["pcd"] is not None and e["traj"] is not None]
    globals_T, trajs = merger.build_global_chain("seoul1_livo_df", slam_dir, prim, is_metric=True)
    pts0, _ = snap.read_rgb_pcd(Path(prim[0]["pcd"]))
    pose_conv = runner.detect_pose_convention(trajs[0][1], trajs[0][2], is_metric_hint=True, pts=pts0)
    R_zup = cardB._rotation_to_zup(trajs[0][2], pose_conv)

    vox_size = 0.10
    inv_v = 1.0 / vox_size

    # 1) Initialize all 10 submaps in their OWN drift-free Z-up-aligned global coordinates!
    #    (Rigid transform Sk, Rk, tk + R_zup applied identically to BOTH sub_k's cloud & sub_k's poses -> 0 internal drift!)
    subs = []
    for k, e in enumerate(prim):
        pxyz, prgb = snap.read_rgb_pcd(Path(e["pcd"]))
        Sk, Rk, tk = globals_T[k]
        pxyz_g = (R_zup @ ((Sk * (Rk @ pxyz.T).T) + tk).T).T.astype(np.float32)

        # Deduplicate each submap to 5 cm first to save memory & time
        kk = np.floor(pxyz_g / 0.05).astype(np.int64)
        kmin = kk.min(axis=0); ksh = kk - kmin; kdim = ksh.max(axis=0) + 1
        kflat = (ksh[:, 0] * kdim[1] + ksh[:, 1]) * kdim[2] + ksh[:, 2]
        _, uidx = np.unique(kflat, return_index=True)
        pxyz_g = pxyz_g[uidx]
        prgb = prgb[uidx]

        pdat = np.loadtxt(Path(e["traj"]))
        ts_k = pdat[:, 0]
        t_wi = pdat[:, 1:4]
        R_wi = Rotation.from_quat(pdat[:, 4:8]).as_matrix()
        R_tot = R_zup @ Rk
        t_gw = (R_zup @ ((Sk * (Rk @ t_wi.T).T) + tk).T).T
        R_gw = np.einsum("ij,njk->nik", R_tot, R_wi)

        # Submap-local 10 cm voxel grid
        origin = pxyz_g.min(axis=0).astype(np.float64) - 0.5
        vi = np.floor((pxyz_g - origin) * inv_v).astype(np.int64)
        dims = vi.max(axis=0) + 2
        dx_d, dy_d, dz_d = int(dims[0]), int(dims[1]), int(dims[2])
        pkeys = (vi[:, 0] * dy_d + vi[:, 1]) * dz_d + vi[:, 2]
        map_keys, pt_to_vox = np.unique(pkeys, return_inverse=True)
        n_vox = len(map_keys)

        pt_hag = compute_submap_ground(pxyz_g, t_gw, cell_size=1.0).astype(np.float32)
        vz_a = (map_keys % dz_d).astype(np.int32)
        tmp = map_keys // dz_d
        vy_a = (tmp % dy_d).astype(np.int32)
        vx_a = (tmp // dy_d).astype(np.int32)
        vox_hag = (np.bincount(pt_to_vox, weights=pt_hag, minlength=n_vox) / np.maximum(np.bincount(pt_to_vox, minlength=n_vox), 1)).astype(np.float32)

        subs.append({
            "id": k, "xyz": pxyz_g, "rgb": prgb, "pt_hag": pt_hag,
            "ts": ts_k, "t_min": float(ts_k[0]), "t_max": float(ts_k[-1]),
            "R_gw": R_gw, "t_gw": t_gw, "Sk": float(Sk),
            "origin": origin, "dims": (dx_d, dy_d, dz_d),
            "map_keys": map_keys, "pt_to_vox": pt_to_vox.astype(np.int32),
            "vx": vx_a, "vy": vy_a, "vz": vz_a, "vox_hag": vox_hag,
            "hit_scans": np.zeros(n_vox, dtype=np.int32),
            "free_scans": np.zeros(n_vox, dtype=np.int32),
            "first_hit": np.full(n_vox, -1, dtype=np.int32),
            "last_hit": np.full(n_vox, -1, dtype=np.int32),
            "last_hit_id": np.full(n_vox, -1, dtype=np.int32),
            "last_free_id": np.full(n_vox, -1, dtype=np.int32),
            "scan_cnt": 0,
        })
        print(f"  [SUB {k:02d}] {len(pxyz_g):,} pts | {n_vox:,} vox | t=[{ts_k[0]-subs[0]['t_min']:.1f}, {ts_k[-1]-subs[0]['t_min']:.1f}]s", flush=True)

    # 2) Single sequential pass over seoul_1_0.db3 LiDAR scans (stride=2 -> 5 Hz), tracing ONLY inside matching submaps!
    con = sqlite3.connect(str(DB3_PATH))
    cur = con.cursor()
    cur.execute("SELECT id FROM topics WHERE name='/livox/lidar'")
    lid_tid = cur.fetchone()[0]
    cur.execute("SELECT data FROM messages WHERE topic_id=? ORDER BY timestamp", (lid_tid,))

    t_ray0 = time.time()
    stride = 2
    row_i = 0
    traced_total = 0
    while True:
        rows = cur.fetchmany(64)
        if not rows:
            break
        for (blob,) in rows:
            ci = row_i
            row_i += 1
            if ci % stride != 0:
                continue
            ts_s, xyz_l = parse_pc2_xyz(blob)
            m = np.isfinite(xyz_l).all(axis=1)
            xyz_l = xyz_l[m]
            r2 = (xyz_l * xyz_l).sum(axis=1)
            xyz_l = xyz_l[(r2 > 0.64) & (r2 < 1444.0)]  # 0.8 .. 38 m
            if len(xyz_l) < 100:
                continue
            xyz_l64 = xyz_l.astype(np.float64) + EXT_T_IL

            for s in subs:
                if ts_s < s["t_min"] - 0.05 or ts_s > s["t_max"] + 0.05:
                    continue
                ts_k = s["ts"]
                pi = int(np.searchsorted(ts_k, ts_s))
                if pi >= len(ts_k): pi = len(ts_k) - 1
                elif pi > 0 and abs(ts_k[pi - 1] - ts_s) < abs(ts_k[pi] - ts_s): pi -= 1
                if abs(ts_k[pi] - ts_s) > 0.06:
                    continue

                R_gw = s["R_gw"][pi]
                t_gw = s["t_gw"][pi]
                Sk = s["Sk"]
                orig_l = Sk * (R_gw @ EXT_T_IL) + t_gw
                pts_w = (Sk * (R_gw @ xyz_l64.T).T) + t_gw

                dx_d, dy_d, dz_d = s["dims"]
                orig = s["origin"]
                ev = np.floor((pts_w - orig) * inv_v).astype(np.int64)
                ok = (ev[:, 0] >= 0) & (ev[:, 0] < dx_d) & (ev[:, 1] >= 0) & (ev[:, 1] < dy_d) & (ev[:, 2] >= 0) & (ev[:, 2] < dz_d)
                ev = ev[ok]
                pw_ok = pts_w[ok]
                ek = (ev[:, 0] * dy_d + ev[:, 1]) * dz_d + ev[:, 2]
                _, uidx = np.unique(ek, return_index=True)
                pts_u = np.ascontiguousarray(pw_ok[uidx], dtype=np.float64)

                sid = s["scan_cnt"]
                s["scan_cnt"] += 1
                trace_scan_dda_sub(
                    float(orig_l[0]), float(orig_l[1]), float(orig_l[2]),
                    pts_u, sid,
                    float(orig[0]), float(orig[1]), float(orig[2]),
                    float(inv_v),
                    np.int64(dx_d), np.int64(dy_d), np.int64(dz_d),
                    s["map_keys"],
                    s["hit_scans"], s["free_scans"],
                    s["first_hit"], s["last_hit"],
                    s["last_hit_id"], s["last_free_id"],
                )
                traced_total += 1
        if row_i % 800 < 64:
            print(f"  [PER-SUB RAY] row={row_i}/4538 | sub-traces={traced_total} ({time.time()-t_ray0:.1f}s)", flush=True)
    con.close()
    print(f"[PER-SUB RAY] DONE! {traced_total} submap scan traces in {time.time()-t_ray0:.1f}s", flush=True)

    # 3) Classify drift-free dynamic points INSIDE EACH SUBMAP, then merge!
    all_xyz, all_rgb, all_dynA = [], [], []
    for s in subs:
        hit = s["hit_scans"]
        free = s["free_scans"]
        tot = hit + free
        fr = free / np.maximum(tot, 1).astype(np.float32)
        span = np.where(s["first_hit"] >= 0, s["last_hit"] - s["first_hit"], 0)
        vh = s["vox_hag"]

        # Inside a single drift-free 58s submap:
        # Static walls/floors have hit >= 5 & low free_ratio; pedestrians/cars have free >= 4, fr >= 0.65, low hit!
        static_core = (
            (vh < 0.14)
            | ((hit >= 6) & (fr < 0.45))
            | ((span >= 50) & (fr < 0.80))  # persistent >10s static pole/sign
        )
        in_h = (vh >= 0.14) & (vh <= 2.80)
        dyn_core = (
            in_h
            & (~static_core)
            & (
                ((free >= 5) & (fr >= 0.65))
                | ((free >= 3) & (hit <= 2) & (fr >= 0.70))
            )
            & (~((hit >= 12) & (fr < 0.82)))
        )
        dx_d, dy_d, dz_d = s["dims"]
        dyn_vox = dilate_sub_halo(
            dyn_core, static_core, vh,
            s["vx"], s["vy"], s["vz"],
            dx_d, dy_d, dz_d,
            s["map_keys"], free, hit,
            0.09, 2.60,
        )
        pt_dyn = dyn_vox[s["pt_to_vox"]] & (s["pt_hag"] >= 0.09)
        print(
            f"  [SUB {s['id']:02d} CLEAN] scans={s['scan_cnt']} | core={dyn_core.sum():,} -> halo={dyn_vox.sum():,} vox "
            f"| removed={pt_dyn.sum():,} ({pt_dyn.mean()*100:.2f}%) | median_hit_of_dyn={np.median(hit[dyn_core]) if dyn_core.any() else 0:.1f}",
            flush=True,
        )
        all_xyz.append(s["xyz"])
        all_rgb.append(s["rgb"])
        all_dynA.append(pt_dyn)

    xyz_m, rgb_m, dyn_A_merged = voxel_dedup_with_mask(
        np.concatenate(all_xyz, axis=0),
        np.concatenate(all_rgb, axis=0),
        np.concatenate(all_dynA, axis=0),
        voxel_size=0.05,
    )
    print(f"\n[METHOD A v2 (DRIFT-FREE)] Total={len(xyz_m):,} | Removed={dyn_A_merged.sum():,} ({dyn_A_merged.mean()*100:.2f}%)", flush=True)

    # 4) Align Method B (2D GPU AI votes from cache_seoul1_hybrid_ai.npz) cleanly onto xyz_m!
    da_old = np.load(CACHE_A_OLD)
    db_ai = np.load(CACHE_AI)
    origin_g = da_old["origin"]
    dims_g = da_old["dims"]
    dx_g, dy_g, dz_g = int(dims_g[0]), int(dims_g[1]), int(dims_g[2])
    map_keys_g = da_old["map_keys"]
    vox_hag_g = da_old["vox_hag"]
    ai_dyn = db_ai["ai_dyn_votes"]
    ai_bg = db_ai["ai_bg_votes"]
    ai_per = db_ai["ai_person_votes"]
    pose_t = da_old["pose_t"]

    # Clean, high-precision 2D AI mask (>=2 votes so zero 1-frame wall noise!)
    ai_tot = ai_dyn + ai_bg
    ai_ratio = ai_dyn / np.maximum(ai_tot, 1).astype(np.float32)
    ai_core_clean = (
        (vox_hag_g >= 0.10) & (vox_hag_g <= 2.90)
        & (
            ((ai_dyn >= 2) & (ai_ratio >= 0.50))
            | ((ai_per >= 2) & (ai_ratio >= 0.40))
        )
    )
    # 1-voxel halo into non-bg voxels for crisp pedestrian limbs/shoes
    vx_g, vy_g, vz_g = da_old["vx_arr"], da_old["vy_arr"], da_old["vz_arr"]
    elig_ai = (vox_hag_g >= 0.07) & (vox_hag_g <= 2.80) & (~((ai_bg >= 5) & (ai_dyn == 0)))
    ai_vox_clean = ai_core_clean.copy()
    cidx = np.flatnonzero(ai_core_clean)
    cx, cy, cz = vx_g[cidx], vy_g[cidx], vz_g[cidx]
    for dx in (-1, 0, 1):
        nx = cx + dx; mx = (nx >= 0) & (nx < dx_g)
        for dy in (-1, 0, 1):
            ny = cy + dy; mxy = mx & (ny >= 0) & (ny < dy_g)
            for dz in (-1, 0, 1):
                if dx == 0 and dy == 0 and dz == 0: continue
                nz = cz + dz; mm = mxy & (nz >= 0) & (nz < dz_g)
                if not np.any(mm): continue
                nk = (nx[mm].astype(np.int64) * dy_g + ny[mm].astype(np.int64)) * dz_g + nz[mm].astype(np.int64)
                pos = np.searchsorted(map_keys_g, nk)
                ok = pos < len(map_keys_g)
                pv = pos[ok]
                hit_v = pv[map_keys_g[pv] == nk[ok]]
                ai_vox_clean[hit_v[elig_ai[hit_v]]] = True

    # Map xyz_m to global 10 cm voxels to look up ai_vox_clean & pt_hag
    vi_m = np.floor((xyz_m - origin_g) * inv_v).astype(np.int64)
    in_g = (vi_m[:, 0] >= 0) & (vi_m[:, 0] < dx_g) & (vi_m[:, 1] >= 0) & (vi_m[:, 1] < dy_g) & (vi_m[:, 2] >= 0) & (vi_m[:, 2] < dz_g)
    pt_dyn_B = np.zeros(len(xyz_m), dtype=bool)
    mk_m = (vi_m[in_g, 0] * dy_g + vi_m[in_g, 1]) * dz_g + vi_m[in_g, 2]
    pos_m = np.searchsorted(map_keys_g, mk_m)
    ok_m = pos_m < len(map_keys_g)
    pv_m = pos_m[ok_m]
    eq_m = (map_keys_g[pv_m] == mk_m[ok_m])
    idx_in_g = np.flatnonzero(in_g)[ok_m][eq_m]
    pt_dyn_B[idx_in_g] = ai_vox_clean[pv_m[eq_m]]

    # Hybrid Method C v2 = Drift-Free Method A UNION Clean Method B (2D AI)!
    pt_dyn_C = dyn_A_merged | pt_dyn_B
    extra_ai = pt_dyn_B & (~dyn_A_merged)
    extra_ray = dyn_A_merged & (~pt_dyn_B)
    overlap_ab = dyn_A_merged & pt_dyn_B

    print(
        f"[METHOD B v2 (2D AI Clean)] Removed={pt_dyn_B.sum():,} ({pt_dyn_B.mean()*100:.2f}%)",
        flush=True,
    )
    print(
        f"[METHOD C v2 (HYBRID DRIFT-FREE A + 2D AI)] Removed={pt_dyn_C.sum():,} ({pt_dyn_C.mean()*100:.2f}%) "
        f"| Both={overlap_ab.sum():,} | Ray-only(360deg/outside-cam)={extra_ray.sum():,} | AI-only(stationary)={extra_ai.sum():,}",
        flush=True,
    )

    # 5) Export updated Drift-Free TRUE-RGB PCDs (overwrite v1 cleanly!)
    p_A = OUT_PCD_DIR / "03_seoul1_FASTLIVO2_A_광선투과_사람제거_RGB.pcd"
    p_A_rem = OUT_PCD_DIR / "03b_seoul1_FASTLIVO2_A_제거된동적객체만_RGB.pcd"
    p_C = OUT_PCD_DIR / "04_seoul1_FASTLIVO2_C_광선+AI하이브리드_사람제거_RGB.pcd"
    p_C_rem = OUT_PCD_DIR / "04b_seoul1_FASTLIVO2_C_제거된동적객체만_RGB.pcd"

    cardB.write_rgb_pcd(p_A, xyz_m[~dyn_A_merged], rgb_m[~dyn_A_merged])
    cardB.write_rgb_pcd(p_A_rem, xyz_m[dyn_A_merged], rgb_m[dyn_A_merged])
    cardB.write_rgb_pcd(p_C, xyz_m[~pt_dyn_C], rgb_m[~pt_dyn_C])
    cardB.write_rgb_pcd(p_C_rem, xyz_m[pt_dyn_C], rgb_m[pt_dyn_C])
    print(
        f"[EXPORT] A={p_A.stat().st_size/1e6:.1f}MB (rem {p_A_rem.stat().st_size/1e6:.1f}MB) | "
        f"C={p_C.stat().st_size/1e6:.1f}MB (rem {p_C_rem.stat().st_size/1e6:.1f}MB)",
        flush=True,
    )

    # 6) Render Publication-Quality Zoomed Street-Level 4-Way Comparison Figure!
    #    Compare: 0. Original | 1. Method A (Drift-Free Ray-Carving) | 2. Method C (Hybrid Ray+AI) | 3. Removed People/Cars ONLY!
    c0 = np.median(pose_t[:, :2], axis=0)
    _, _, vt = np.linalg.svd(pose_t[:, :2] - c0, full_matrices=False)
    R2 = vt
    if np.linalg.det(R2) < 0: R2[1] *= -1
    def tf(p):
        o = p.copy(); o[:, :2] = (p[:, :2] - c0) @ R2.T; return o

    pt = tf(xyz_m); tr = tf(pose_t)
    pt_hag_m = compute_submap_ground(xyz_m, pose_t, cell_size=1.0)
    rng = np.random.default_rng(42)

    # Figure 1: Overview + 2 Busy Pedestrian Plaza Zoom Patches (4 columns!)
    BG, PBG, FG, SUB = "#0d1117", "#11161f", "#e6edf3", "#9ba3b0"
    fig, axes = plt.subplots(3, 4, figsize=(21.0, 14.5), dpi=165, facecolor=BG)
    fig.suptitle(
        "Seoul Station (seoul_1) TRUE-RGB Dynamic Object Removal — Drift-Free 3D Ray-Carving (A) vs Hybrid Ray+2D AI (C)",
        color=FG, fontsize=14.5, fontweight="bold", y=0.985,
    )
    fig.text(
        0.5, 0.960,
        f"Original: {len(xyz_m):,} pts  |  Method A (Pure 3D Ray-Carving, 0% DL): -{dyn_A_merged.sum():,} pts ({dyn_A_merged.mean()*100:.2f}%)  |  "
        f"Method C (Hybrid 3D Ray + 2D DeepLabV3): -{pt_dyn_C.sum():,} pts ({pt_dyn_C.mean()*100:.2f}%)",
        color=SUB, fontsize=10.2, ha="center",
    )

    # Row 0: Full street overview (x in [-75, 100], y in [-40, 45])
    # Row 1: Zoom Patch #1 (Busy pedestrian sidewalk, 34x26m)
    # Row 2: Zoom Patch #2 (Plaza intersection & crosswalk, 34x26m)
    ctr1 = tr[int(len(tr) * 0.28)]
    ctr2 = tr[int(len(tr) * 0.62)]
    row_specs = [
        ("Full Street Overview (339 m)", (-75, 100), (-38, 42), 140000, 0.35),
        ("Zoom #1: Busy Sidewalk & Pedestrians (34 x 26 m)", (ctr1[0]-17, ctr1[0]+17), (ctr1[1]-13, ctr1[1]+13), 85000, 0.9),
        ("Zoom #2: Station Plaza & Crosswalk (34 x 26 m)", (ctr2[0]-17, ctr2[0]+17), (ctr2[1]-13, ctr2[1]+13), 85000, 0.9),
    ]
    col_titles = [
        ("0. Original TRUE-RGB\n(Pedestrians & Cars Intact)", "#f87171"),
        (f"1. Method A: Pure 3D Ray-Carving\n(0% DL, -{dyn_A_merged.mean()*100:.2f}% removed)", "#38bdf8"),
        (f"2. Method C: Ray-Carving + 2D AI\n(Hybrid, -{pt_dyn_C.mean()*100:.2f}% removed)", "#4ade80"),
        ("3. Removed Objects ONLY\n(Cyan=Ray+AI, Blue=Ray-only, Magenta=AI-stationary)", "#f472b6"),
    ]

    for ri, (rname, (x0, x1), (y0, y1), nmax, psize) in enumerate(row_specs):
        mbox = (pt[:, 0] >= x0) & (pt[:, 0] <= x1) & (pt[:, 1] >= y0) & (pt[:, 1] <= y1) & (pt_hag_m > -0.3) & (pt_hag_m < 6.0)
        for ci in range(4):
            ax = axes[ri, ci]
            ax.set_facecolor(PBG)
            if ci == 0:
                idx = np.flatnonzero(mbox)
            elif ci == 1:
                idx = np.flatnonzero(mbox & (~dyn_A_merged))
            elif ci == 2:
                idx = np.flatnonzero(mbox & (~pt_dyn_C))
            else:
                idx = np.flatnonzero(mbox & pt_dyn_C)

            if len(idx) > nmax:
                idx = rng.choice(idx, nmax, replace=False)

            p_s = pt[idx]
            order = np.argsort(p_s[:, 2])
            if ci < 3:
                c_s = np.clip(rgb_m[idx].astype(np.float32) / 255.0 * 1.38 + 0.04, 0.0, 1.0)
                ax.scatter(p_s[order, 0], p_s[order, 1], c=c_s[order], s=psize, alpha=0.90, edgecolors="none", rasterized=True)
            else:
                # Background faint gray static context for orientation
                bg_idx = np.flatnonzero(mbox & (~pt_dyn_C))
                if len(bg_idx) > 40000:
                    bg_idx = rng.choice(bg_idx, 40000, replace=False)
                ax.scatter(pt[bg_idx, 0], pt[bg_idx, 1], c="#2a3240", s=psize * 0.55, alpha=0.45, edgecolors="none", rasterized=True)
                # Color removed points by source: Both=Cyan, Ray-only=RoyalBlue, AI-only(stationary)=Magenta
                is_a = dyn_A_merged[idx]
                is_b = pt_dyn_B[idx]
                cols_src = np.zeros((len(idx), 3), dtype=np.float32)
                cols_src[is_a & is_b] = [0.22, 0.90, 0.95]       # Cyan (Both agree!)
                cols_src[is_a & (~is_b)] = [0.25, 0.55, 1.00]    # Blue (3D Ray-only)
                cols_src[(~is_a) & is_b] = [0.96, 0.30, 0.72]    # Magenta (2D AI stationary!)
                ax.scatter(p_s[order, 0], p_s[order, 1], c=cols_src[order], s=psize * 1.15, alpha=0.92, edgecolors="none", rasterized=True)

            ax.plot(tr[:, 0], tr[:, 1], c="#facc15", lw=0.85, alpha=0.65)
            ax.set_xlim(x0, x1); ax.set_ylim(y0, y1)
            ax.set_aspect("equal")
            if ri == 0:
                ax.set_title(col_titles[ci][0], color=col_titles[ci][1], fontsize=9.8, fontweight="bold", pad=7)
            if ci == 0:
                ax.set_ylabel(rname, color=FG, fontsize=9.2, fontweight="bold")
            ax.tick_params(colors=SUB, labelsize=7.5)
            for sp in ax.spines.values():
                sp.set_color("#2e3a4e")

    plt.subplots_adjust(left=0.04, right=0.99, top=0.915, bottom=0.03, hspace=0.14, wspace=0.08)
    out_fig = OUT_RES_DIR / "seoul1_sidequest_raycarving_vs_hybrid_comparison.png"
    fig.savefig(out_fig, dpi=165, facecolor=BG)
    plt.close(fig)
    print(f"[FIG] Saved -> {out_fig} | Total elapsed: {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
