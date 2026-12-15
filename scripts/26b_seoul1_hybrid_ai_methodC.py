#!/usr/bin/env python3
"""26b_seoul1_hybrid_ai_methodC.py
Side-quest: Hybrid 3D Free-Space Ray-Carving + 2D Camera Semantic Segmentation (DeepLabV3-ResNet50 on RTX 3060)
for ultra-clean TRUE-RGB pedestrian/vehicle removal on seoul_1!

Key innovation against background wall erosion:
  Instead of projecting the entire static map into the 2D person mask (which punches holes in walls
  behind pedestrians!), we project EACH FRAME'S ACTUAL RAW LIDAR SCAN points p_L(t_f) into frame f's
  eroded DeepLabV3 person/vehicle mask. Because LiDAR rays at time t_f physically terminate ON the
  pedestrian's body, walls behind them are occluded and NEVER get marked as dynamic!

Exports:
  - 04_seoul1_FASTLIVO2_C_광선+AI하이브리드_사람제거_RGB.pcd
  - 04b_seoul1_FASTLIVO2_C_제거된동적객체만_RGB.pcd
  - High-resolution street-level zoom-in comparison PNGs (Original vs CardB vs Method A vs Method C)
"""
import sqlite3
import struct
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torchvision.models.segmentation import DeepLabV3_ResNet50_Weights, deeplabv3_resnet50

DB3_PATH = Path("/home/jiji/seoul_1/seoul_1_0.db3")
OUT_PCD_DIR = Path("/home/jiji/Desktop/MAP test/04_서울역_정제맵_PCD")
OUT_RES_DIR = Path("/home/jiji/SMdataset/results/phase4_seoul1_cleaned")
CACHE_NPZ = OUT_RES_DIR / "cache_seoul1_raycarving.npz"
OUT_AI_CACHE = OUT_RES_DIR / "cache_seoul1_hybrid_ai.npz"

EXT_T_IL = np.array([0.04165, 0.02326, -0.0284], dtype=np.float64)
R_CL = np.array([
    [0.001270339841, -0.999877656496, 0.015590326356],
    [-0.018821158620, -0.015611483738, -0.999700978075],
    [0.999822059281, 0.000976531976, -0.018838687863],
], dtype=np.float64)
P_CL = np.array([-0.004163170479, 0.059047552837, 0.008175010005], dtype=np.float64)
FX, FY, CX, CY = 760.243114, 758.222330, 627.103694, 515.409714
K1, K2, P1, P2 = -0.040835587, 0.058647315, 0.000056718, -0.000119693

# COCO/VOC 21-class dynamic indices: bicycle(2), bus(6), car(7), motorbike(14), person(15)
DYN_CLASSES = [2, 6, 7, 14, 15]


def write_rgb_pcd(path: Path, xyz: np.ndarray, rgb: np.ndarray):
    n = len(xyz)
    xyz32 = np.ascontiguousarray(xyz, dtype=np.float32)
    r = rgb[:, 0].astype(np.uint32)
    g = rgb[:, 1].astype(np.uint32)
    b = rgb[:, 2].astype(np.uint32)
    rgb_packed = (r << 16) | (g << 8) | b
    dtype = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("rgb", "<u4")])
    buf = np.empty(n, dtype=dtype)
    buf["x"] = xyz32[:, 0]
    buf["y"] = xyz32[:, 1]
    buf["z"] = xyz32[:, 2]
    buf["rgb"] = rgb_packed
    header = (
        "# .PCD v0.7 - Point Cloud Data file format\n"
        "VERSION 0.7\n"
        "FIELDS x y z rgb\n"
        "SIZE 4 4 4 4\n"
        "TYPE F F F U\n"
        "COUNT 1 1 1 1\n"
        f"WIDTH {n}\n"
        "HEIGHT 1\n"
        "VIEWPOINT 0 0 0 1 0 0 0\n"
        f"POINTS {n}\n"
        "DATA binary\n"
    ).encode("ascii")
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(header)
        buf.tofile(f)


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


def parse_img_bayer_half_rgb(blob: bytes):
    """Fast 2x2 RGGB Bayer demosaic directly to 640x512 RGB float32 tensor-ready uint8."""
    off = 4
    sec, nsec = struct.unpack_from("<iI", blob, off); off += 8
    slen, = struct.unpack_from("<I", blob, off); off += 4
    off = (off + slen + 3) & ~3
    h, w = struct.unpack_from("<II", blob, off); off += 8
    elen, = struct.unpack_from("<I", blob, off); off += 4
    off = (off + elen + 3) & ~3
    off = (off + 1 + 3) & ~3
    _, = struct.unpack_from("<I", blob, off); off += 4
    dlen, = struct.unpack_from("<I", blob, off); off += 4
    raw = np.frombuffer(blob[off:off + dlen], dtype=np.uint8).reshape(h, w)
    # ROS bayer_rggb8 (OpenCV BAYER_BG2BGR): R=(0,0), G1=(0,1), G2=(1,0), B=(1,1)
    r = raw[0::2, 0::2]
    g = ((raw[0::2, 1::2].astype(np.uint16) + raw[1::2, 0::2].astype(np.uint16)) >> 1).astype(np.uint8)
    b = raw[1::2, 1::2]
    rgb = np.stack([r, g, b], axis=-1)  # (512, 640, 3)
    return sec + nsec * 1e-9, rgb


def project_lidar_to_half_img(xyz_l: np.ndarray, w_half: int = 640, h_half: int = 512):
    """Exact radtan camera projection from LiDAR frame to 640x512 half-res image coordinates."""
    p_c = (R_CL @ xyz_l.T).T + P_CL
    z = p_c[:, 2]
    m_z = (z > 0.8) & (z < 30.0)
    idx_z = np.flatnonzero(m_z)
    if len(idx_z) == 0:
        return idx_z, np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32)
    pc = p_c[idx_z]
    xn = pc[:, 0] / pc[:, 2]
    yn = pc[:, 1] / pc[:, 2]
    r2 = xn * xn + yn * yn
    rad = 1.0 + K1 * r2 + K2 * r2 * r2
    xd = xn * rad + 2.0 * P1 * xn * yn + P2 * (r2 + 2.0 * xn * xn)
    yd = yn * rad + P1 * (r2 + 2.0 * yn * yn) + 2.0 * P2 * xn * yn
    u = np.round((FX * xd + CX) * 0.5).astype(np.int32)
    v = np.round((FY * yd + CY) * 0.5).astype(np.int32)
    in_b = (u >= 0) & (u < w_half) & (v >= 0) & (v < h_half)
    return idx_z[in_b], u[in_b], v[in_b]


def dilate_voxels_numpy(core_mask: np.ndarray, eligible_mask: np.ndarray,
                        vx: np.ndarray, vy: np.ndarray, vz: np.ndarray,
                        dims: np.ndarray, map_keys: np.ndarray) -> np.ndarray:
    """Fast vectorized 26-neighbor 1-voxel dilation restricted to eligible_mask."""
    dx_dim, dy_dim, dz_dim = int(dims[0]), int(dims[1]), int(dims[2])
    cidx = np.flatnonzero(core_mask)
    if len(cidx) == 0:
        return core_mask.copy()
    out = core_mask.copy()
    cx, cy, cz = vx[cidx], vy[cidx], vz[cidx]
    for dx in (-1, 0, 1):
        nx = cx + dx
        mx = (nx >= 0) & (nx < dx_dim)
        for dy in (-1, 0, 1):
            ny = cy + dy
            mxy = mx & (ny >= 0) & (ny < dy_dim)
            for dz in (-1, 0, 1):
                if dx == 0 and dy == 0 and dz == 0:
                    continue
                nz = cz + dz
                m = mxy & (nz >= 0) & (nz < dz_dim)
                if not np.any(m):
                    continue
                nkeys = (nx[m].astype(np.int64) * dy_dim + ny[m].astype(np.int64)) * dz_dim + nz[m].astype(np.int64)
                pos = np.searchsorted(map_keys, nkeys)
                valid = (pos < len(map_keys))
                pos_v = pos[valid]
                matched = pos_v[map_keys[pos_v] == nkeys[valid]]
                matched = matched[eligible_mask[matched]]
                out[matched] = True
    return out


def main():
    t0 = time.time()
    print(f"[INIT] Loading Method A ray-carving cache: {CACHE_NPZ}", flush=True)
    dat = np.load(CACHE_NPZ)
    xyz_rgb = dat["xyz_rgb"]
    col_rgb = dat["col_rgb"]
    pose_ts = dat["pose_ts"]
    pose_R = dat["pose_R"]
    pose_t = dat["pose_t"]
    pose_S = dat["pose_S"]
    origin = dat["origin"]
    dims = dat["dims"]
    vox_size = float(dat["vox_size"])
    inv_v = 1.0 / vox_size
    dx_dim, dy_dim, dz_dim = int(dims[0]), int(dims[1]), int(dims[2])
    map_keys = dat["map_keys"]
    pt_to_vox = dat["pt_to_vox"]
    pt_hag = dat["pt_hag"]
    vox_hag = dat["vox_hag"]
    vx_arr = dat["vx_arr"]
    vy_arr = dat["vy_arr"]
    vz_arr = dat["vz_arr"]
    hit_scans = dat["hit_scans"]
    free_scans = dat["free_scans"]
    static_core = dat["static_core"]
    dyn_vox_A = dat["dyn_vox_A"]
    pt_dyn_A = dat["pt_dyn_A"]
    n_vox = len(map_keys)

    # 1) Load DeepLabV3-ResNet50 on RTX 3060 GPU
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = deeplabv3_resnet50(weights=DeepLabV3_ResNet50_Weights.DEFAULT).to(device).eval()
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    dyn_cls_t = torch.tensor(DYN_CLASSES, device=device, dtype=torch.long)
    print(f"[GPU] DeepLabV3-ResNet50 loaded on {device}", flush=True)

    # 2) Build index of synchronized (image_rowid, lidar_rowid) pairs from seoul_1_0.db3 (stride=2 -> 5 Hz)
    con = sqlite3.connect(str(DB3_PATH))
    cur = con.cursor()
    cur.execute("SELECT id FROM topics WHERE name='/camera/color/image_raw'")
    img_tid = cur.fetchone()[0]
    cur.execute("SELECT id FROM topics WHERE name='/livox/lidar'")
    lid_tid = cur.fetchone()[0]

    cur.execute("SELECT id, timestamp FROM messages WHERE topic_id=? ORDER BY timestamp", (img_tid,))
    img_meta = cur.fetchall()
    cur.execute("SELECT id, timestamp FROM messages WHERE topic_id=? ORDER BY timestamp", (lid_tid,))
    lid_meta = cur.fetchall()
    lid_ids = np.array([r[0] for r in lid_meta], dtype=np.int64)
    lid_ts_ns = np.array([r[1] for r in lid_meta], dtype=np.int64)

    stride = 2
    pairs = []
    for i in range(0, len(img_meta), stride):
        iid, its = img_meta[i]
        j = int(np.searchsorted(lid_ts_ns, its))
        if j >= len(lid_ts_ns):
            j = len(lid_ts_ns) - 1
        elif j > 0 and abs(lid_ts_ns[j - 1] - its) < abs(lid_ts_ns[j] - its):
            j -= 1
        if abs(lid_ts_ns[j] - its) < 60_000_000:  # < 60 ms sync
            pairs.append((iid, int(lid_ids[j])))
    print(f"[SYNC] Paired {len(pairs)} synchronized (image, lidar) frames at 5 Hz", flush=True)

    ai_dyn_votes = np.zeros(n_vox, dtype=np.int32)
    ai_bg_votes = np.zeros(n_vox, dtype=np.int32)
    ai_person_votes = np.zeros(n_vox, dtype=np.int32)

    batch_size = 8
    t_gpu0 = time.time()
    n_done = 0
    total_dyn_hits = 0

    for b_start in range(0, len(pairs), batch_size):
        batch = pairs[b_start:b_start + batch_size]
        imgs_np = []
        scans_info = []
        for iid, lid_id in batch:
            cur.execute("SELECT data FROM messages WHERE id=?", (iid,))
            iblob = cur.fetchone()[0]
            ts_i, rgb_half = parse_img_bayer_half_rgb(iblob)

            cur.execute("SELECT data FROM messages WHERE id=?", (lid_id,))
            lblob = cur.fetchone()[0]
            ts_l, xyz_l = parse_pc2_xyz(lblob)

            # Match global pose
            pi = int(np.searchsorted(pose_ts, ts_l))
            if pi >= len(pose_ts):
                pi = len(pose_ts) - 1
            elif pi > 0 and abs(pose_ts[pi - 1] - ts_l) < abs(pose_ts[pi] - ts_l):
                pi -= 1
            if abs(pose_ts[pi] - ts_l) > 0.06:
                continue
            imgs_np.append(rgb_half)
            scans_info.append((pi, xyz_l))

        if not imgs_np:
            continue

        # Run GPU DeepLabV3 batch inference
        x = torch.from_numpy(np.stack(imgs_np, axis=0)).to(device, non_blocking=True)  # (B, H, W, 3)
        x = x.permute(0, 3, 1, 2).float().div_(255.0)
        x = (x - mean) / std
        with torch.no_grad(), torch.amp.autocast("cuda"):
            logits = model(x)["out"]  # (B, 21, 512, 640)
            probs = torch.softmax(logits, dim=1)
            pred = logits.argmax(dim=1)
            dyn_prob = probs[:, dyn_cls_t].sum(dim=1)
            person_mask = (pred == 15) | (probs[:, 15] > 0.35)
            dyn_mask = (dyn_prob > 0.35) | person_mask
            # 2-level morphological safety margins on GPU!
            dm_f = dyn_mask.float().unsqueeze(1)
            # Inner eroded mask (3x3 erosion at 640x512 = 2px safety margin at full-res -> protects background walls!)
            dyn_inner = (1.0 - F.max_pool2d(1.0 - dm_f, kernel_size=3, stride=1, padding=1)).squeeze(1) > 0.5
            # Outer bg mask (9x9 dilation outside -> pure static background)
            bg_outer = (F.max_pool2d(dm_f, kernel_size=9, stride=1, padding=4).squeeze(1) < 0.5)

            pm_f = person_mask.float().unsqueeze(1)
            person_inner = (1.0 - F.max_pool2d(1.0 - pm_f, kernel_size=3, stride=1, padding=1)).squeeze(1) > 0.5

        dyn_inner_np = dyn_inner.cpu().numpy()
        bg_outer_np = bg_outer.cpu().numpy()
        person_inner_np = person_inner.cpu().numpy()

        # Project each frame's ACTUAL LiDAR scan into its semantic masks & vote into 10 cm global map voxels!
        for bi, (pi, xyz_l) in enumerate(scans_info):
            m = np.isfinite(xyz_l).all(axis=1)
            xyz_l = xyz_l[m]
            r2 = (xyz_l * xyz_l).sum(axis=1)
            xyz_l = xyz_l[(r2 > 0.64) & (r2 < 900.0)]  # 0.8m .. 30m
            if len(xyz_l) == 0:
                continue

            idx_in, u, v = project_lidar_to_half_img(xyz_l)
            if len(idx_in) == 0:
                continue

            is_dyn_pt = dyn_inner_np[bi, v, u]
            is_per_pt = person_inner_np[bi, v, u]
            is_bg_pt = bg_outer_np[bi, v, u]

            R_gw, t_gw, S_k = pose_R[pi], pose_t[pi], pose_S[pi]
            # Transform only relevant points to global Z-up 10 cm voxels
            pts_sel = xyz_l[idx_in].astype(np.float64)
            pts_w = (S_k * (R_gw @ (pts_sel + EXT_T_IL).T).T) + t_gw
            ev = np.floor((pts_w - origin) * inv_v).astype(np.int64)
            in_grid = (
                (ev[:, 0] >= 0) & (ev[:, 0] < dx_dim)
                & (ev[:, 1] >= 0) & (ev[:, 1] < dy_dim)
                & (ev[:, 2] >= 0) & (ev[:, 2] < dz_dim)
            )
            if not np.any(in_grid):
                continue

            ek = (ev[in_grid, 0] * dy_dim + ev[in_grid, 1]) * dz_dim + ev[in_grid, 2]
            d_m = is_dyn_pt[in_grid]
            p_m = is_per_pt[in_grid]
            b_m = is_bg_pt[in_grid]

            if np.any(d_m):
                dk = np.unique(ek[d_m])
                pos = np.searchsorted(map_keys, dk)
                ok = pos < n_vox
                pos_v = pos[ok]
                hit_v = pos_v[map_keys[pos_v] == dk[ok]]
                ai_dyn_votes[hit_v] += 1
                total_dyn_hits += len(hit_v)

            if np.any(p_m):
                pk = np.unique(ek[p_m])
                pos = np.searchsorted(map_keys, pk)
                ok = pos < n_vox
                pos_v = pos[ok]
                hit_v = pos_v[map_keys[pos_v] == pk[ok]]
                ai_person_votes[hit_v] += 1

            if np.any(b_m):
                bk = np.unique(ek[b_m])
                pos = np.searchsorted(map_keys, bk)
                ok = pos < n_vox
                pos_v = pos[ok]
                hit_v = pos_v[map_keys[pos_v] == bk[ok]]
                ai_bg_votes[hit_v] += 1

        n_done += len(imgs_np)
        if n_done % 400 < batch_size:
            dt = time.time() - t_gpu0
            print(f"  [GPU AI] {n_done}/{len(pairs)} frames ({n_done/dt:.1f} fps) | dyn voxel votes={total_dyn_hits:,}", flush=True)

    con.close()
    print(f"[GPU AI] DONE! {n_done} frames in {time.time()-t_gpu0:.1f}s ({n_done/(time.time()-t_gpu0):.1f} fps)", flush=True)

    # 3) Combine Method A (3D Ray-Carving) + Method B (2D AI Semantic Masks) -> Method C (Hybrid!)
    ai_tot = ai_dyn_votes + ai_bg_votes
    ai_ratio = ai_dyn_votes / np.maximum(ai_tot, 1).astype(np.float32)

    # AI Dynamic Core: catches BOTH stationary standing pedestrians AND parked/slow cars/bikes!
    # Strictly protects ground (h_ag < 0.09 m) and walls predominantly seen as background!
    ai_core = (
        (vox_hag >= 0.09)
        & (vox_hag <= 3.00)
        & (
            ((ai_dyn_votes >= 2) & (ai_ratio >= 0.45))
            | ((ai_person_votes >= 2) & (ai_ratio >= 0.35))
            | ((ai_dyn_votes >= 1) & (ai_bg_votes == 0) & (hit_scans <= 6))
        )
    )
    # 1-voxel (10 cm) halo around AI Dynamic Core into non-strong-bg voxels (cleans shoes/edges/shadows!)
    eligible_ai_halo = (
        (vox_hag >= 0.06)
        & (vox_hag <= 2.90)
        & (~((ai_bg_votes >= 6) & (ai_dyn_votes == 0)))
        & (~((hit_scans >= 15) & (free_scans == 0) & (ai_dyn_votes == 0)))
    )
    ai_vox = dilate_voxels_numpy(ai_core, eligible_ai_halo, vx_arr, vy_arr, vz_arr, dims, map_keys)

    # Hybrid Method C = Method A (3D Ray-Carving) UNION Method B (2D AI)
    dyn_vox_C = dyn_vox_A | ai_vox
    pt_dyn_B = ai_vox[pt_to_vox] & (pt_hag >= 0.06)
    pt_dyn_C = pt_dyn_A | pt_dyn_B
    keep_C = ~pt_dyn_C

    extra_by_ai = pt_dyn_B & (~pt_dyn_A)
    print(
        f"[METHOD B (2D AI only)] core={ai_core.sum():,} -> halo={ai_vox.sum():,} vox | pts={pt_dyn_B.sum():,} ({pt_dyn_B.mean()*100:.2f}%)",
        flush=True,
    )
    print(
        f"[METHOD C (HYBRID A+AI)] total dyn vox={dyn_vox_C.sum():,} | Removed {pt_dyn_C.sum():,} pts ({pt_dyn_C.mean()*100:.2f}%) "
        f"[Ray-Carving={pt_dyn_A.sum():,} + AI-extra(stationary)={extra_by_ai.sum():,}] -> kept {keep_C.sum():,} pts",
        flush=True,
    )

    # 4) Export Method C TRUE-RGB PCDs
    p_clean_C = OUT_PCD_DIR / "04_seoul1_FASTLIVO2_C_광선+AI하이브리드_사람제거_RGB.pcd"
    p_rem_C = OUT_PCD_DIR / "04b_seoul1_FASTLIVO2_C_제거된동적객체만_RGB.pcd"
    write_rgb_pcd(p_clean_C, xyz_rgb[keep_C], col_rgb[keep_C])
    write_rgb_pcd(p_rem_C, xyz_rgb[pt_dyn_C], col_rgb[pt_dyn_C])
    print(
        f"[EXPORT C] Clean: {p_clean_C.name} ({p_clean_C.stat().st_size/1e6:.1f} MB) | "
        f"Removed-Only: {p_rem_C.name} ({p_rem_C.stat().st_size/1e6:.1f} MB)",
        flush=True,
    )

    np.savez(
        OUT_AI_CACHE,
        ai_dyn_votes=ai_dyn_votes,
        ai_bg_votes=ai_bg_votes,
        ai_person_votes=ai_person_votes,
        ai_core=ai_core,
        ai_vox=ai_vox,
        dyn_vox_C=dyn_vox_C,
        pt_dyn_B=pt_dyn_B,
        pt_dyn_C=pt_dyn_C,
    )
    print(f"[DONE] Saved {OUT_AI_CACHE} | Total elapsed: {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
