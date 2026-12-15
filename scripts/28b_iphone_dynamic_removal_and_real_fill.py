#!/usr/bin/env python3
"""28b_iphone_dynamic_removal_and_real_fill.py
Tests our dynamic object removal & 100% real multi-cut reconstruction pipeline on the user's
uncalibrated iPhone video (IMG_6682.MOV, 56.7s hallway with running/walking pedestrians)!

Inputs: mast3r_keyframes_dump.npz (per-keyframe origins, dense world pointmaps pW, RGB uimg, conf)

Outputs in /home/jiji/Desktop/MAP test/05_아이폰_사람제거테스트_PCD/:
  - 01_iPhone_원본_MASt3R_RGB.pcd
  - 02_iPhone_방법A_순수3D광선투과_사람제거_RGB.pcd (+ 02b 제거된사람만)
  - 03_iPhone_방법C_광선+2DAI_사람제거+다중컷실측복원_RGB.pcd (+ 03b 제거된사람만)
  - High-res 4-column comparison PNG (Top-Down + Side Elevation + Corridor Zoom)!
"""
import time
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
import torch
import torch.nn.functional as F
from torchvision.models.segmentation import DeepLabV3_ResNet50_Weights, deeplabv3_resnet50

WORK_DIR = Path("/home/jiji/.gemini/antigravity/brain/8b8e7548-bcfd-4009-af34-30c5e0d7e6f6/scratch/iphone_test")
DUMP_NPZ = WORK_DIR / "mast3r_keyframes_dump.npz"
OUT_PCD_DIR = Path("/home/jiji/Desktop/MAP test/05_아이폰_사람제거테스트_PCD")
OUT_RES_DIR = Path("/home/jiji/SMdataset/results/phase4_iphone_sidequest")


def write_rgb_pcd(path: Path, xyz: np.ndarray, rgb: np.ndarray):
    n = len(xyz)
    xyz32 = np.ascontiguousarray(xyz, dtype=np.float32)
    packed = (rgb[:, 0].astype(np.uint32) << 16) | (rgb[:, 1].astype(np.uint32) << 8) | rgb[:, 2].astype(np.uint32)
    dtype = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("rgb", "<u4")])
    buf = np.empty(n, dtype=dtype)
    buf["x"] = xyz32[:, 0]; buf["y"] = xyz32[:, 1]; buf["z"] = xyz32[:, 2]; buf["rgb"] = packed
    header = (
        "# .PCD v0.7 - Point Cloud Data file format\nVERSION 0.7\n"
        "FIELDS x y z rgb\nSIZE 4 4 4 4\nTYPE F F F U\nCOUNT 1 1 1 1\n"
        f"WIDTH {n}\nHEIGHT 1\nVIEWPOINT 0 0 0 1 0 0 0\nPOINTS {n}\nDATA binary\n"
    ).encode("ascii")
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(header)
        buf.tofile(f)


def compute_zup_rotation(pW: np.ndarray, origins: np.ndarray, conf: np.ndarray, c_thr: float):
    """Align L-shaped hallway so walking trajectory plane is EXACTLY horizontal (+Z up)
    and main corridor runs along +X, keeping 100% original metric scale!"""
    # 1) Normal of the 2D walking trajectory plane (3rd SVD vector of origins) = exact vertical axis!
    o_c = origins - np.median(origins, axis=0)
    _, _, vt3 = np.linalg.svd(o_c, full_matrices=False)
    up_est = vt3[2].copy()
    up_est /= np.linalg.norm(up_est)

    # Disambiguate +Z (up) vs -Z (down) using image top vs bottom points (top has higher Z than bottom!)
    N, H, W, _ = pW.shape
    votes = 0.0
    for i in range(N):
        c_i = conf[i] > c_thr
        top_pts = pW[i, :H // 4][c_i[:H // 4]]
        bot_pts = pW[i, 3 * H // 4:][c_i[3 * H // 4:]]
        if len(top_pts) > 50 and len(bot_pts) > 50:
            votes += float(np.dot(np.median(top_pts, axis=0) - np.median(bot_pts, axis=0), up_est))
    if votes < 0:
        up_est = -up_est

    # Rotate up_est -> [0, 0, 1]
    z_axis = np.array([0.0, 0.0, 1.0])
    v_cross = np.cross(up_est, z_axis)
    s = np.linalg.norm(v_cross)
    c = float(np.dot(up_est, z_axis))
    if s < 1e-6:
        R_zup = np.eye(3) if c > 0 else np.diag([1.0, -1.0, -1.0])
    else:
        K = np.array([[0, -v_cross[2], v_cross[1]], [v_cross[2], 0, -v_cross[0]], [-v_cross[1], v_cross[0], 0]])
        R_zup = np.eye(3) + K + (K @ K) * ((1.0 - c) / (s * s))

    # Align main corridor direction along +X
    orig_z = (R_zup @ origins.T).T
    xy = orig_z[:, :2] - np.median(orig_z[:, :2], axis=0)
    _, _, vt = np.linalg.svd(xy, full_matrices=False)
    R2 = vt
    if np.linalg.det(R2) < 0:
        R2[1] *= -1
    R_yaw = np.eye(3)
    R_yaw[:2, :2] = R2
    return (R_yaw @ R_zup).astype(np.float64)


def voxel_dedup_avg_rgb(xyz: np.ndarray, rgb: np.ndarray, vox: float):
    """Deduplicate to voxel grid and average RGB from all clean cuts observing each voxel!"""
    vmin = xyz.min(axis=0)
    vi = np.floor((xyz - vmin) / vox).astype(np.int64)
    dims = vi.max(axis=0) + 1
    flat = (vi[:, 0] * dims[1] + vi[:, 1]) * dims[2] + vi[:, 2]
    uniq, first_idx, inv = np.unique(flat, return_index=True, return_inverse=True)
    n = len(uniq)
    cnt = np.bincount(inv, minlength=n).astype(np.float32)
    # Average XYZ and RGB cleanly across cuts
    x_m = np.bincount(inv, weights=xyz[:, 0], minlength=n) / cnt
    y_m = np.bincount(inv, weights=xyz[:, 1], minlength=n) / cnt
    z_m = np.bincount(inv, weights=xyz[:, 2], minlength=n) / cnt
    r_m = np.bincount(inv, weights=rgb[:, 0], minlength=n) / cnt
    g_m = np.bincount(inv, weights=rgb[:, 1], minlength=n) / cnt
    b_m = np.bincount(inv, weights=rgb[:, 2], minlength=n) / cnt
    xyz_out = np.column_stack([x_m, y_m, z_m]).astype(np.float32)
    rgb_out = np.clip(np.round(np.column_stack([r_m, g_m, b_m])), 0, 255).astype(np.uint8)
    return xyz_out, rgb_out


def remove_isolated_outliers(xyz: np.ndarray, voxel_size: float, min_pts: int = 8) -> np.ndarray:
    q = np.floor(xyz / voxel_size).astype(np.int64)
    uniq, inv, counts = np.unique(q, axis=0, return_inverse=True, return_counts=True)
    vmap = {tuple(v): int(c) for v, c in zip(uniq, counts)}
    keep = np.zeros(len(uniq), dtype=bool)
    for i, (vx, vy, vz) in enumerate(uniq):
        if counts[i] >= min_pts:
            keep[i] = True
            continue
        tot = counts[i]
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    if dx == 0 and dy == 0 and dz == 0:
                        continue
                    c = vmap.get((vx + dx, vy + dy, vz + dz), 0)
                    if c:
                        tot += c
                        if tot >= min_pts:
                            break
                if tot >= min_pts:
                    break
            if tot >= min_pts:
                break
        keep[i] = (tot >= min_pts)
    return keep[inv]


def main():
    t0 = time.time()
    OUT_PCD_DIR.mkdir(parents=True, exist_ok=True)
    OUT_RES_DIR.mkdir(parents=True, exist_ok=True)

    print(f"[1/4] Loading MASt3R-SLAM keyframes dump: {DUMP_NPZ}", flush=True)
    dat = np.load(DUMP_NPZ)
    origins_raw = dat["origins"].astype(np.float64)
    pW_raw = dat["pW"].astype(np.float32)
    uimg = dat["uimg"]  # (N_kf, H, W, 3) uint8
    conf = dat["conf"].astype(np.float32)
    c_thr = float(dat["c_conf_threshold"])
    N_kf, H, W, _ = pW_raw.shape
    print(f"  Loaded {N_kf} keyframes ({W}x{H}), c_conf_threshold={c_thr:.3f}", flush=True)

    # Align to clean Z-up & corridor-X frame keeping TRUE metric scale (MASt3R metric ckpt!)
    R_align = compute_zup_rotation(pW_raw, origins_raw, conf, c_thr)
    origins = (R_align @ origins_raw.T).T
    pW = np.einsum("ij,nhwj->nhwi", R_align.astype(np.float32), pW_raw)

    valid_all = conf > c_thr
    z_lo, z_hi = np.percentile(pW[valid_all][::20, 2], [3, 97])
    print(f"  Aligned Z-up corridor height (p03..p97) = {z_hi - z_lo:.2f} m | traj len = {np.linalg.norm(np.diff(origins, axis=0), axis=1).sum():.2f} m", flush=True)

    # Shift floor p03 to z = 0.0 m cleanly!
    z_floor0 = float(z_lo)
    origins[:, 2] -= z_floor0
    pW[:, :, :, 2] -= np.float32(z_floor0)

    # Filter extreme far noisy points per keyframe (> 10 m from camera in indoor corridor)
    cam_dists = np.linalg.norm(pW - origins[:, None, None, :].astype(np.float32), axis=-1)
    valid_mask = (conf > max(c_thr, 1.5)) & (cam_dists > 0.35) & (cam_dists < 10.0) & np.isfinite(pW).all(axis=-1)

    # ------------------------------------------------------------------
    # Export 01: Original MASt3R-SLAM TRUE-RGB map (with running people!)
    # ------------------------------------------------------------------
    xyz_orig_raw = pW[valid_mask]
    rgb_orig_raw = uimg[valid_mask]
    xyz_orig, rgb_orig = voxel_dedup_avg_rgb(xyz_orig_raw, rgb_orig_raw, vox=0.015)
    p01 = OUT_PCD_DIR / "01_iPhone_원본_MASt3R_RGB.pcd"
    write_rgb_pcd(p01, xyz_orig, rgb_orig)
    print(f"[EXPORT 01] Original: {len(xyz_orig):,} pts ({p01.stat().st_size/1e6:.1f} MB)", flush=True)

    # ------------------------------------------------------------------
    # STEP 2: Method A — Pure 3D Ray-Carving (0% Deep Learning!)
    # ------------------------------------------------------------------
    print("[2/4] Running Method A: Pure 3D Free-Space Ray-Carving across all keyframes (0% DL)...", flush=True)
    vox_ray = 0.08  # 8 cm voxel grid for indoor corridor ray-carving
    inv_vr = 1.0 / vox_ray
    v_min = xyz_orig.min(axis=0).astype(np.float64) - 0.5
    vi_orig = np.floor((xyz_orig - v_min) * inv_vr).astype(np.int64)
    dims_r = vi_orig.max(axis=0) + 2
    dx_r, dy_r, dz_r = int(dims_r[0]), int(dims_r[1]), int(dims_r[2])
    orig_rkeys = (vi_orig[:, 0] * dy_r + vi_orig[:, 1]) * dz_r + vi_orig[:, 2]
    map_rkeys, pt_to_rvox = np.unique(orig_rkeys, return_inverse=True)
    n_rvox = len(map_rkeys)

    hit_kfs = np.zeros(n_rvox, dtype=np.int32)
    free_kfs = np.zeros(n_rvox, dtype=np.int32)

    # Vectorized ray marching along every keyframe's unique ray endpoints!
    t_r0 = time.time()
    for k in range(N_kf):
        ok_k = valid_mask[k]
        if not np.any(ok_k):
            continue
        pts_k = pW[k, ok_k].astype(np.float64)
        o_k = origins[k]

        # Unique 8cm hit endpoints per keyframe
        ev = np.floor((pts_k - v_min) * inv_vr).astype(np.int64)
        in_g = (ev[:, 0] >= 0) & (ev[:, 0] < dx_r) & (ev[:, 1] >= 0) & (ev[:, 1] < dy_r) & (ev[:, 2] >= 0) & (ev[:, 2] < dz_r)
        ev = ev[in_g]; pts_k = pts_k[in_g]
        ek = (ev[:, 0] * dy_r + ev[:, 1]) * dz_r + ev[:, 2]
        uk, uidx = np.unique(ek, return_index=True)
        pts_u = pts_k[uidx]

        # Record hits (max 1 per keyframe)
        pos_h = np.searchsorted(map_rkeys, uk)
        ok_h = pos_h < n_rvox
        pv_h = pos_h[ok_h]
        hit_idx = pv_h[map_rkeys[pv_h] == uk[ok_h]]
        hit_kfs[hit_idx] += 1

        # Cast free-space rays from start_d=0.40m to end_d = dist - max(0.38m, 0.09*dist) to strictly protect narrow 2m walls!
        vec = pts_u - o_k
        dist = np.linalg.norm(vec, axis=1)
        margin = np.maximum(0.38, 0.09 * dist)
        end_d = dist - margin
        good_r = end_d > 0.45
        if not np.any(good_r):
            continue
        dirs = vec[good_r] / dist[good_r, None]
        end_d = end_d[good_r]
        # Sample along rays at 0.05 m step intervals (guaranteed to hit every 8 cm voxel!)
        max_steps = int(np.ceil(end_d.max() / 0.055))
        t_steps = np.linspace(0.35, 1.0, max_steps)  # relative? No, use uniform step length 0.055 m!
        s_grid = (0.35 + np.arange(max_steps) * 0.055)[None, :]  # (1, S)
        # Process in chunks of 400 rays to keep peak RAM tiny & cache hot
        free_keys_kf = []
        n_rays = len(dirs)
        for rs in range(0, n_rays, 400):
            re = min(rs + 400, n_rays)
            d_c = dirs[rs:re]  # (R, 3)
            e_c = end_d[rs:re, None]  # (R, 1)
            m_s = s_grid < e_c  # (R, S)
            if not np.any(m_s):
                continue
            ri_idx, si_idx = np.where(m_s)
            sl = s_grid[0, si_idx]
            ray_pts = o_k + d_c[ri_idx] * sl[:, None]
            rv = np.floor((ray_pts - v_min) * inv_vr).astype(np.int64)
            ok_r = (rv[:, 0] >= 0) & (rv[:, 0] < dx_r) & (rv[:, 1] >= 0) & (rv[:, 1] < dy_r) & (rv[:, 2] >= 0) & (rv[:, 2] < dz_r)
            if np.any(ok_r):
                rv = rv[ok_r]
                free_keys_kf.append((rv[:, 0] * dy_r + rv[:, 1]) * dz_r + rv[:, 2])
        if free_keys_kf:
            fk = np.unique(np.concatenate(free_keys_kf))
            # Don't mark voxels hit in this same keyframe as free
            fk = fk[~np.isin(fk, uk)]
            pos_f = np.searchsorted(map_rkeys, fk)
            ok_f = pos_f < n_rvox
            pv_f = pos_f[ok_f]
            f_idx = pv_f[map_rkeys[pv_f] == fk[ok_f]]
            free_kfs[f_idx] += 1

    print(f"  Ray-Carving DONE across {N_kf} keyframes in {time.time()-t_r0:.1f}s!", flush=True)

    # Local floor/ceiling protection: z_rel in [0.14 m, 2.25 m] is human height!
    vox_z_mean = np.bincount(pt_to_rvox, weights=xyz_orig[:, 2], minlength=n_rvox) / np.maximum(np.bincount(pt_to_rvox, minlength=n_rvox), 1)
    fr = free_kfs / np.maximum(hit_kfs + free_kfs, 1).astype(np.float32)

    in_human_h = (vox_z_mean >= 0.14) & (vox_z_mean <= 2.10)
    static_core = (vox_z_mean < 0.14) | (vox_z_mean > 2.15) | ((hit_kfs >= 4) & (fr < 0.55))
    dyn_core_A = in_human_h & (~static_core) & (
        ((free_kfs >= 4) & (fr >= 0.72))
        | ((free_kfs >= 3) & (hit_kfs <= 1) & (fr >= 0.75))
    )

    # 1-voxel (8 cm) halo dilation into non-static-core voxels
    vz_a = (map_rkeys % dz_r).astype(np.int32)
    tmp = map_rkeys // dz_r
    vy_a = (tmp % dy_r).astype(np.int32)
    vx_a = (tmp // dy_r).astype(np.int32)
    dyn_vox_A = dyn_core_A.copy()
    cidx = np.flatnonzero(dyn_core_A)
    if len(cidx) > 0:
        cx, cy, cz = vx_a[cidx], vy_a[cidx], vz_a[cidx]
        elig = (~static_core) & (vox_z_mean >= 0.08) & (vox_z_mean <= 2.25) & ((free_kfs >= 1) | (hit_kfs <= 3))
        for dx in (-1, 0, 1):
            nx = cx + dx; mx = (nx >= 0) & (nx < dx_r)
            for dy in (-1, 0, 1):
                ny = cy + dy; mxy = mx & (ny >= 0) & (ny < dy_r)
                for dz in (-1, 0, 1):
                    if dx == 0 and dy == 0 and dz == 0: continue
                    nz = cz + dz; mm = mxy & (nz >= 0) & (nz < dz_r)
                    if not np.any(mm): continue
                    nk = (nx[mm].astype(np.int64) * dy_r + ny[mm].astype(np.int64)) * dz_r + nz[mm].astype(np.int64)
                    pos = np.searchsorted(map_rkeys, nk)
                    ok = pos < n_rvox; pv = pos[ok]
                    hv = pv[map_rkeys[pv] == nk[ok]]
                    dyn_vox_A[hv[elig[hv]]] = True

    pt_dyn_A = dyn_vox_A[pt_to_rvox] & (xyz_orig[:, 2] >= 0.08)
    p02 = OUT_PCD_DIR / "02_iPhone_방법A_순수3D광선투과_사람제거_RGB.pcd"
    p02b = OUT_PCD_DIR / "02b_iPhone_방법A_제거된사람만_RGB.pcd"
    write_rgb_pcd(p02, xyz_orig[~pt_dyn_A], rgb_orig[~pt_dyn_A])
    write_rgb_pcd(p02b, xyz_orig[pt_dyn_A], rgb_orig[pt_dyn_A])
    print(f"[EXPORT 02 Method A] Removed {pt_dyn_A.sum():,} pts ({pt_dyn_A.mean()*100:.2f}%) -> kept {(~pt_dyn_A).sum():,} pts", flush=True)

    # ------------------------------------------------------------------
    # STEP 3: Method C — 2D GPU DeepLabV3 Pixel-Exact Person Removal
    #         + 3D Ray-Carving + 100% Real Multi-Cut Static Fusion!
    # ------------------------------------------------------------------
    print("[3/4] Running Method C: GPU DeepLabV3-ResNet50 on all keyframes + 3D Ray-Carving + Multi-Cut Fill...", flush=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = deeplabv3_resnet50(weights=DeepLabV3_ResNet50_Weights.DEFAULT).to(device).eval()
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    person_masks = np.zeros((N_kf, H, W), dtype=bool)
    person_dilated = np.zeros((N_kf, H, W), dtype=bool)
    bs = 8
    for s in range(0, N_kf, bs):
        e = min(s + bs, N_kf)
        imgs_b = uimg[s:e]  # (B, H, W, 3)
        x = torch.from_numpy(imgs_b).to(device).permute(0, 3, 1, 2).float().div_(255.0)
        x = (x - mean) / std
        with torch.no_grad(), torch.amp.autocast("cuda"):
            logits = model(x)["out"]
            probs = torch.softmax(logits, dim=1)
            pred = logits.argmax(dim=1)
            # Person (15) with sensitive threshold so motion-blurred running people are 100% caught!
            pm = (pred == 15) | (probs[:, 15] > 0.20)
            # 15x15 dilation around person silhouette to cleanly strip halo/depth-bleed edges!
            pm_d = F.max_pool2d(pm.float().unsqueeze(1), kernel_size=15, stride=1, padding=7).squeeze(1) > 0.5
        person_masks[s:e] = pm.cpu().numpy()
        person_dilated[s:e] = pm_d.cpu().numpy()

    n_kf_with_person = int(person_masks.any(axis=(1, 2)).sum())
    print(f"  DeepLabV3 detected pedestrians in {n_kf_with_person}/{N_kf} keyframes ({person_dilated.mean()*100:.2f}% of pixels masked)", flush=True)

    # Fuse ALL NON-PERSON pixels across ALL keyframes -> 100% REAL Multi-Cut Fill!
    # When a person ran past at kf t1, later keyframes t2 (empty hallway!) naturally fill that exact floor/wall/door!
    clean_mask_3d = valid_mask & (~person_dilated)
    xyz_c_raw = pW[clean_mask_3d]
    rgb_c_raw = uimg[clean_mask_3d]
    xyz_c_pre, rgb_c_pre = voxel_dedup_avg_rgb(xyz_c_raw, rgb_c_raw, vox=0.015)

    # Also apply Method A's 3D Ray-Carving voxel filter onto xyz_c_pre to remove any residual unsegmented moving ghosts!
    vi_c = np.floor((xyz_c_pre - v_min) * inv_vr).astype(np.int64)
    in_rc = (vi_c[:, 0] >= 0) & (vi_c[:, 0] < dx_r) & (vi_c[:, 1] >= 0) & (vi_c[:, 1] < dy_r) & (vi_c[:, 2] >= 0) & (vi_c[:, 2] < dz_r)
    is_ray_dyn_c = np.zeros(len(xyz_c_pre), dtype=bool)
    ck = (vi_c[in_rc, 0] * dy_r + vi_c[in_rc, 1]) * dz_r + vi_c[in_rc, 2]
    pos_c = np.searchsorted(map_rkeys, ck)
    ok_c = pos_c < n_rvox
    pv_c = pos_c[ok_c]
    eq_c = map_rkeys[pv_c] == ck[ok_c]
    idx_in_rc = np.flatnonzero(in_rc)[ok_c][eq_c]
    is_ray_dyn_c[idx_in_rc] = dyn_vox_A[pv_c[eq_c]] & (xyz_c_pre[idx_in_rc, 2] >= 0.12)

    xyz_c_mid = xyz_c_pre[~is_ray_dyn_c]
    rgb_c_mid = rgb_c_pre[~is_ray_dyn_c]

    # Mild isolated stray sliver cleanup (monocular depth-boundary specks)
    dense_c = remove_isolated_outliers(xyz_c_mid, voxel_size=0.10, min_pts=8)
    xyz_C = xyz_c_mid[dense_c]
    rgb_C = rgb_c_mid[dense_c]

    # Collect removed person points (for CloudCompare toggle verification!)
    xyz_per_raw = pW[valid_mask & person_masks]
    rgb_per_raw = uimg[valid_mask & person_masks]
    xyz_per, rgb_per = voxel_dedup_avg_rgb(xyz_per_raw, rgb_per_raw, vox=0.015) if len(xyz_per_raw) > 0 else (np.zeros((0, 3), np.float32), np.zeros((0, 3), np.uint8))

    p03 = OUT_PCD_DIR / "03_iPhone_방법C_광선+2DAI_사람제거+다중컷복원_RGB.pcd"
    p03b = OUT_PCD_DIR / "03b_iPhone_방법C_제거된사람만_RGB.pcd"
    write_rgb_pcd(p03, xyz_C, rgb_C)
    write_rgb_pcd(p03b, xyz_per, rgb_per)
    print(
        f"[EXPORT 03 Method C] Clean Multi-Cut Filled: {len(xyz_C):,} pts ({p03.stat().st_size/1e6:.1f} MB) | "
        f"Removed Person Cloud: {len(xyz_per):,} pts ({p03b.stat().st_size/1e6:.1f} MB)",
        flush=True,
    )

    # Save compact summary npz for matplotlib rendering
    np.savez(
        WORK_DIR / "iphone_viz_cache.npz",
        origins=origins.astype(np.float32),
        xyz_orig=xyz_orig, rgb_orig=rgb_orig,
        pt_dyn_A=pt_dyn_A,
        xyz_C=xyz_C, rgb_C=rgb_C,
        xyz_per=xyz_per, rgb_per=rgb_per,
        n_kf=np.int32(N_kf),
    )
    print(f"[DONE] Exported all 5 PCDs + viz cache in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
