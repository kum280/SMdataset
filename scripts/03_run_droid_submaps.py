#!/usr/bin/env python3
"""Run DROID-SLAM and filtered PCD + timestamped trajectory export across all submaps."""
import json
import subprocess
import sys
import time
from pathlib import Path
import numpy as np

WORK_ROOT = Path("/home/jiji/Desktop/SMdataset/data_2611/map_test_work")
SM_ROOT = Path("/home/jiji/Desktop/SMdataset")
DROID_PY = SM_ROOT / ".venv-droid/bin/python"
DROID_REPO = SM_ROOT / "third_party/DROID-SLAM"
FILTER_PCD = SM_ROOT / "scripts/make_droid_filtered_pcd.py"


def export_droid_trajectory(recon_path: Path, ts_file: Path, out_traj: Path):
    code = f"""
import sys, torch, numpy as np
sys.path.insert(0, '{DROID_REPO / "droid_slam"}')
from lietorch import SE3
b = torch.load('{recon_path}', map_location='cpu', weights_only=False)
# SE3(poses).inv() gives T_wc (camera-to-world) in [tx, ty, tz, qx, qy, qz, qw]
twc = SE3(b['poses'].float()).inv().data.numpy()
st = b['tstamps'].numpy().astype(int)
ts_tbl = np.loadtxt('{ts_file}', comments='#')
if ts_tbl.ndim == 1: ts_tbl = ts_tbl.reshape(1, -1)
epochs = ts_tbl[st, 2]
out = np.column_stack([epochs, twc])
np.savetxt('{out_traj}', out, fmt='%.9f')
print(f'exported {{len(out)}} DROID poses -> {out_traj}')
"""
    subprocess.run([str(DROID_PY), "-c", code], check=True)


def main():
    master = json.loads((WORK_ROOT / "master_plan.json").read_text())
    target_maps = sys.argv[1:] if len(sys.argv) > 1 else list(master.keys())

    for name in target_maps:
        plan = master[name]
        tag = plan["tag"]
        calib = plan["calib_droid"]
        print(f"\n================ DROID-SLAM: {name} ({tag}) ================", flush=True)

        for sm in plan["submaps"]:
            sid = sm["id"]
            out_dir = WORK_ROOT / tag / "droid" / sid
            out_dir.mkdir(parents=True, exist_ok=True)
            recon = out_dir / "reconstruction.pth"
            pcd = out_dir / "raw_filtered.pcd"
            traj = out_dir / "traj_epoch.txt"

            if pcd.exists() and pcd.stat().st_size > 10000 and traj.exists() and traj.stat().st_size > 100:
                print(f"[SKIP] DROID {tag}/{sid} already complete", flush=True)
                continue

            t0 = time.time()
            if not recon.exists():
                cmd = [
                    str(DROID_PY), str(DROID_REPO / "demo.py"),
                    "--imagedir", sm["work_image_dir"],
                    "--calib", calib,
                    "--stride", "1",
                    "--disable_vis",
                    "--reconstruction_path", str(recon),
                ]
                print(f"[CMD] {' '.join(cmd)}", flush=True)
                subprocess.run(cmd, cwd=str(DROID_REPO), check=True)

            if not pcd.exists():
                subprocess.run([
                    str(DROID_PY), str(FILTER_PCD),
                    str(recon), str(pcd),
                    "--filter-count", "2",
                    "--filter-threshold", "0.02",
                ], check=True)

            export_droid_trajectory(recon, Path(sm["work_timestamps_file"]), traj)
            elapsed = time.time() - t0
            pcd_mb = pcd.stat().st_size / 1e6 if pcd.exists() else 0
            print(f"[DONE] DROID {tag}/{sid}: {elapsed:.1f}s, pcd={pcd_mb:.1f}MB", flush=True)


if __name__ == "__main__":
    main()
