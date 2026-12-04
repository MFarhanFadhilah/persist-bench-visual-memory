"""Phase 4, step 3c (extra): an independent depth check, s x Depth Pro, on the Phase 3 Time-to-Move guide cases.

For each guide (<ttm>/<uid>/warp.json) whose depth-scale fit is not at the edge of its search range:
  - Depth Pro on input frame 0 (<prepared>/<uid>/source.mp4), through depth_check.load_depth_pro, rescaled to the
    case's fx exactly as warp_guide.build did when it fitted s (depth * fx / f_est);
  - Depth Pro gives z-depth (warp_guide.lift multiplies inv(K) [u, v, 1] by it), so per pixel
    radial = z * |inv(K) [u + 0.5, v + 0.5, 1]|;
  - the median radial depth inside the INPUT frame-0 object mask (source_mask.npz[0]); input and requested frame 0
    share the camera centre (pure rotation), so the radial distance from C_0 is the same as object_depth's depth0;
  - times s (warp.json depth_scale) -> pose units.
Input frames, input masks and cameras only; no score is read.

    python experiments/08_scaling_ablations/scripts/p4/scripts/depth_pro_check.py --ttm <dir>/ttm --prepared <dir>/static \\
        --checkpoint <ml-depth-pro>/checkpoints/depth_pro.pt --device mps --out $E3M_RESULTS/p4/depthpro_check.csv
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

HANS_E1 = Path(__file__).resolve().parents[2]


def _load(name: str):
    spec = importlib.util.spec_from_file_location(f"hans_e1_{name}", next(p for p in (HANS_E1 / f"{name}.py", HANS_E1.parents[1] / "_shared" / f"{name}.py") if p.exists()))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def radial_from_z(z: np.ndarray, K: np.ndarray) -> np.ndarray:
    """Distance from the camera centre for a z-depth map (pixel centres at +0.5, as warp_guide.lift)."""
    h, w = z.shape
    ys, xs = np.mgrid[0:h, 0:w]
    x = (xs + 0.5 - K[0, 2]) / K[0, 0]
    y = (ys + 0.5 - K[1, 2]) / K[1, 1]
    return z * np.sqrt(x * x + y * y + 1.0)


def first_frame(path: Path) -> np.ndarray:
    import imageio.v2 as imageio

    r = imageio.get_reader(str(path))
    try:
        return np.asarray(r.get_data(0))[..., :3]
    finally:
        r.close()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ttm", type=Path, required=True, help="folder of <uid>/warp.json")
    ap.add_argument("--prepared", type=Path, nargs="+", required=True,
                    help="folders of prepared <uid>/ case folders (first match wins)")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    from PIL import Image

    t0 = time.time()
    model = _load("depth_check").load_depth_pro(a.checkpoint, a.device)
    print(f"model loaded on {a.device} in {time.time() - t0:.1f} s")
    rows = []
    guides = sorted(a.ttm.glob("*/warp.json"))
    for g in guides:
        w = json.loads(g.read_text())
        uid = g.parent.name
        if w["scale_at_edge"]:
            print(f"skip {uid}: depth-scale fit at the edge ({w['depth_scale']:.3g})")
            continue
        if a.limit is not None and len(rows) >= a.limit:
            break
        hits = [p / uid for p in a.prepared if (p / uid / "case.json").is_file()]
        if not hits:
            raise SystemExit(f"{uid}: no prepared case folder under {a.prepared}")
        case = hits[0]
        K = np.asarray(json.loads((case / "case.json").read_text())["intrinsic"], dtype=np.float64)
        frame = first_frame(case / "source.mp4")
        with np.load(case / "source_mask.npz") as z:
            mask = z[z.files[0]][0].astype(bool)
        if mask.shape != frame.shape[:2]:
            raise ValueError(f"{uid}: mask {mask.shape} vs frame {frame.shape[:2]}")
        t1 = time.time()
        depth, f_est = model(Image.fromarray(frame))
        secs = time.time() - t1
        z = np.asarray(depth, dtype=np.float64) * (K[0, 0] / f_est)
        rad = radial_from_z(z, K)
        s = float(w["depth_scale"])
        rows.append({"uid": uid, "prepared": str(case.parent), "s": s, "scale_sharpness": w["scale_sharpness"],
                     "fx": K[0, 0], "f_est": f_est,
                     "mask_frac": float(mask.mean()), "dp_z_median": float(np.median(z[mask])),
                     "dp_radial_median": float(np.median(rad[mask])),
                     "s_dp_radial": s * float(np.median(rad[mask])), "seconds": secs})
        print(f"{uid}: s {s:.3g}  radial {rows[-1]['dp_radial_median']:.3g}  -> {rows[-1]['s_dp_radial']:.4g}  "
              f"({secs:.1f} s)", flush=True)
    t = pd.DataFrame(rows)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        t.to_csv(a.out, index=False)
        print(f"wrote {len(t)} rows to {a.out}")


if __name__ == "__main__":
    main()
