"""EXPLORATORY, after Phase 4 outcomes: input-only object depth for every static case of the distance-limit table.

Per case (p4/analysis/distance_limit_cases.csv, subset and uid only), from INPUT information only:
  - s = warp_guide.fit_depth_scale(...) exactly as Phase 0/3 built it (warp_guide.build): the input view resampled to
    81 frames with vmem.data.matching.model_indices, as vmem.data.prepare writes source.mp4 (the frames are passed
    through the same lossless H.264 yuv420p encode and read back, so the pixels match the prepared video), input
    cameras (input_c2w), K = the case's intrinsic, Depth Pro on input frame 0 rescaled by fx / f_est;
    with the fit's sharpness and at_edge;
  - Z_input = s x median Depth Pro radial depth inside the INPUT frame-0 mask (depth_pro_check.py's method);
  - flags: s in [0.5, 15], at_edge, frame-0 mask state (case_geometry.mask_state: empty / border / tiny / ok).
No reference-view pixel, mask or camera is used, and no score is read. Media are read from $ARCHIVE through
vmem.data.archive; the only file written besides the output table is a temporary 4-frame clip under $E3M_RESULTS.

Resumable: one row per case is appended to --out (default $E3M_RESULTS/p4/input_depth_all.csv); uids already in it
are skipped. A case that fails gets a row with `error` set (delete that row to retry it).

    ARCHIVE=~/pb_archive/motion_persistence_v7_sampled_2k E3M_RESULTS=~/e3m_results \\
        python experiments/08_scaling_ablations/scripts/p4/scripts/input_depth_all.py \\
        --checkpoint ~/e3m_results/p4/tools/ml-depth-pro/checkpoints/depth_pro.pt --device mps \\
        [--uid <uid> ...] [--limit N] [--check-ttm ~/hans_e1_runpod/p3/data/ttm]
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import os
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

from vmem.data.archive import ArchiveCase, read_video
from vmem.data.matching import model_indices
from vmem.data.prepare import write_video

HANS_E1 = Path(__file__).resolve().parents[2]
TABLE = HANS_E1 / "p4" / "analysis" / "distance_limit_cases.csv"
LABEL = "exploratory, after Phase 4 outcomes"
S_RANGE = (0.5, 15.0)
SUBSET = "static"
COLUMNS = ["uid", "s", "scale_sharpness", "scale_at_edge", "s_in_range", "fx", "f_est", "mask_frac",
           "frame0_state", "dp_radial_median", "Z_input", "usable", "seconds", "error", "label"]


def _load(name: str, sub: str = ""):
    path = HANS_E1 / sub / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"hans_e1_{name}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


wg = _load("warp_guide")
dpc = _load("depth_pro_check", "p4/scripts")
cg = _load("case_geometry", "p4/scripts")


def prepared_like(frames: np.ndarray, keep: list[int], tmp: Path) -> np.ndarray:
    """The frames ``keep`` as vmem.data.prepare's source.mp4 holds them: write_video (H.264 CRF 0, yuv420p, lossless
    per frame) and read back. Returns a (max(keep) + 1, H, W, 3) array with only ``keep`` filled."""
    with tempfile.TemporaryDirectory(dir=tmp) as d:
        p = Path(d) / "f.mp4"
        write_video(p, frames[keep], 30.0)
        back, _ = read_video(p)
    out = np.zeros((max(keep) + 1, *frames.shape[1:]), dtype=np.uint8)
    out[keep] = back[:, : frames.shape[1], : frames.shape[2], :3]
    return out


def case_row(archive: Path, uid: str, model, tmp: Path) -> dict:
    case = ArchiveCase.open(archive, SUBSET, uid)
    m_in = case.masks("input")
    c_in, c_ref = case.camera("input"), case.camera("reference")
    idx = model_indices(len(m_in))
    k = np.asarray(c_ref["cam_intrinsic"], dtype=np.float64)    # prepare.py's case.json intrinsic
    inp = c_in["cam_poses"][idx]                                 # prepare.py's input_c2w.npy
    video, _ = case.video("input")
    if len(video) != len(m_in):
        raise ValueError(f"input video has {len(video)} frames, masks {len(m_in)}")
    keep = [0, *[f for f in wg.CHECK_FRAMES if f < len(idx)]]
    frames = prepared_like(video[idx], keep, tmp)
    mask0 = m_in[idx[0]]
    if mask0.shape != frames.shape[1:3]:
        raise ValueError(f"mask {mask0.shape} vs frame {frames.shape[1:3]}")
    from PIL import Image

    t1 = time.time()
    depth, f_est = model(Image.fromarray(frames[0]))
    secs = time.time() - t1
    z = np.asarray(depth, dtype=np.float64) * (k[0, 0] / f_est)  # as warp_guide.build's depth_fn
    s, fit = wg.fit_depth_scale(frames, z, k, inp)
    state = cg.mask_state(mask0)
    rad = float(np.median(dpc.radial_from_z(z, k)[mask0])) if mask0.any() else float("nan")
    in_range = S_RANGE[0] <= s <= S_RANGE[1]
    return {"uid": uid, "s": s, "scale_sharpness": fit["sharpness"], "scale_at_edge": fit["at_edge"],
            "s_in_range": in_range, "fx": k[0, 0], "f_est": f_est, "mask_frac": float(mask0.mean()),
            "frame0_state": state, "dp_radial_median": rad, "Z_input": s * rad,
            "usable": bool(in_range and not fit["at_edge"] and state == "ok"), "seconds": secs, "error": "",
            "label": LABEL}


def compare_ttm(out: Path, ttm: Path) -> None:
    """Recomputed s against the Phase 0/3 guides' warp.json depth_scale (the 5% check)."""
    t = pd.read_csv(out, dtype={"uid": str})
    rows = []
    for g in sorted(ttm.glob("*/warp.json")):
        w = json.loads(g.read_text())
        r = t[t.uid == g.parent.name]
        if len(r) and pd.notna(r.s.iloc[0]):
            ratio = float(r.s.iloc[0]) / float(w["depth_scale"])
            rows.append((g.parent.name, float(w["depth_scale"]), float(r.s.iloc[0]), ratio))
    if not rows:
        print("check: no Phase 3 guide case done yet")
        return
    ok = sum(abs(x[3] - 1) <= 0.05 for x in rows)
    print(f"check vs {ttm}: {ok}/{len(rows)} within 5%")
    for u, a, b, r in rows:
        print(f"  {u[:48]:48s} warp.json {a:8.4g}  now {b:8.4g}  ratio {r:.3f}{'' if abs(r - 1) <= 0.05 else '  <--'}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--archive", type=Path, default=os.environ.get("ARCHIVE"))
    ap.add_argument("--results", type=Path, default=os.environ.get("E3M_RESULTS"))
    ap.add_argument("--table", type=Path, default=TABLE)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--uid", nargs="*")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--every", type=int, default=25)
    ap.add_argument("--check-ttm", type=Path, help="folder of <uid>/warp.json to compare s against")
    a = ap.parse_args()
    if not a.archive or not a.results:
        raise SystemExit("set ARCHIVE and E3M_RESULTS (or pass --archive / --results)")
    out = a.out or a.results / "p4" / "input_depth_all.csv"
    tmp = a.results / "p4" / "tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    uids = pd.read_csv(a.table, usecols=["subset", "uid"]).query("subset == @SUBSET").uid.tolist()
    if a.uid:
        missing = set(a.uid) - set(uids)
        if missing:
            raise SystemExit(f"not static rows of {a.table.name}: {sorted(missing)}")
        uids = [u for u in uids if u in set(a.uid)]
    done = set(pd.read_csv(out, usecols=["uid"], dtype=str).uid) if out.exists() else set()
    todo = [u for u in uids if u not in done]
    if a.limit is not None:
        todo = todo[: a.limit]
    print(f"[{LABEL}] {len(uids)} cases, {len(done & set(uids))} done, {len(todo)} to do -> {out}", flush=True)
    if todo:
        t0 = time.time()
        model = _load("depth_check", "../../_shared").load_depth_pro(a.checkpoint, a.device)
        print(f"Depth Pro loaded on {a.device} in {time.time() - t0:.1f} s", flush=True)
        t0 = time.time()
        new = not out.exists()
        with out.open("a", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=COLUMNS)
            if new:
                w.writeheader()
            for i, uid in enumerate(todo, 1):
                try:
                    row = case_row(a.archive, uid, model, tmp)
                except Exception as e:                          # noqa: BLE001 - recorded, run continues
                    row = {**dict.fromkeys(COLUMNS, ""), "uid": uid, "error": f"{type(e).__name__}: {e}",
                           "label": LABEL}
                    print(f"  ERROR {uid}: {row['error']}", flush=True)
                w.writerow(row)
                fh.flush()
                if i % a.every == 0 or i == len(todo) or len(todo) <= 5:
                    el = time.time() - t0
                    print(f"{i}/{len(todo)} done, {el / 60:.1f} min, {el / i:.1f} s/case, "
                          f"~{el / i * (len(todo) - i) / 60:.0f} min left", flush=True)
    if a.check_ttm:
        compare_ttm(out, a.check_ttm)


if __name__ == "__main__":
    main()
