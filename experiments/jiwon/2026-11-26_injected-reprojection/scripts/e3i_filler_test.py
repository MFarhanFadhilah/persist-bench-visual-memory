"""E3I amendment 9c: does the target's filler reach the latent cells hooks.inject holds?

The target's unknown pixels are filled by inpainting (streaks) only so the VAE sees no hard edge; they are never held.
But a latent cell is computed from pixels beyond its own 8 x 8 block and, through the causal VAE, from earlier frames,
while hooks.inject trims only `erode` cells (1) off the known region's edge. So each target is encoded by the pipeline's
own VAE (vmem.models.seams.encode_video, as hooks.inject does) in versions that are identical on the known pixels:

    fill        the injected video (e3i_target.mp4, as the run reads it)
    fill_again  the same, encoded again (the floor: 0 if the encoding is deterministic)
    grey        unknown pixels mid-grey (0 in [-1, 1])
    noise       unknown pixels uniform noise in [-1, 1] (seed 0)

Per latent cell: the larger RMS difference over the 16 channels between fill and grey / noise, divided by the RMS of
the fill latent over the cells held at erode 1. Contaminated: > 0.1. Reported per case by each known cell's distance in
cells to the nearest unknown cell (1 = on the edge; erode e holds the cells at distance > e), and per erode width.
Decision (prereg/E3I.md 9c): erode e is enough if, at every distance > e, <= 1 % of the cells are contaminated; judged
ring by ring because a leak sits at the edge, and a whole contaminated ring is only ~1 % of the held cells. Checked on
a fake encoder that leaks exactly 2 cells: it finds rings 1-2 contaminated, none beyond, and erode 2 enough.

On the GPU machine, after the run (paths as for vmem.experiments.run):
    python experiments/jiwon/2026-11-26_injected-reprojection/scripts/e3i_filler_test.py \
        --config configs/e3i_control.yaml --out <persist_root>/analysis/e3i_filler_test.json --set paths.x=...
On a laptop, the code path only: add --set model.loader=vmem.models.tiny_recammaster:load_pipeline
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO))

from vmem.config import load_config  # noqa: E402
from vmem.data.cases import load_cases  # noqa: E402

CASES = {"kept": "People_Blogs_4AEMa_Zt4_4_0000007_obj_0000", "lost": "Film_Animation_vwTFMeeFads_0000017_obj_0003",
         "neg4": "Science_Technology_NCV9Zaha1uY_0000035_obj_0016", "neg6": "Travel_Events_yd5rmt7dn0s_0000035_obj_0001"}
ERODES = list(range(7))
THRESHOLD, SHARE = 0.1, 0.01
INJECT = {"video": "e3i_target.mp4", "mask": "e3i_mask.npz"}


def eroded(m, e):
    """hooks.inject's held cells: known cells with `e` more cells taken off the known region's edge (as hooks.py)."""
    import torch

    if not e:
        return m
    gone = torch.nn.functional.max_pool3d((~m).float(), kernel_size=(1, 2 * e + 1, 2 * e + 1), stride=1,
                                          padding=(0, e, e)) > 0
    return m & ~gone


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--set", nargs="*", default=[])
    args = ap.parse_args(argv)
    import torch

    from vmem.models import seams
    from vmem.models.recammaster import grid_from_cfg, inject_target, load_pipeline

    cfg = load_config(args.config, args.set)
    grid = grid_from_cfg(cfg)
    cases = {c.uid: c for c in load_cases(REPO / cfg["cases"]["table"], cfg["paths"]["data_root"],
                                          list(CASES.values()))}
    pipe, info = load_pipeline(cfg)
    print("loaded:", info)
    report = {"threshold": THRESHOLD, "share": SHARE, "cases": {}}
    for role, uid in CASES.items():
        case = cases.get(uid)
        try:
            t = inject_target(case, INJECT, grid)
        except (FileNotFoundError, AttributeError, ValueError) as e:
            print(f"{role}: skipped ({e})")
            report["cases"][role] = {"skipped": str(e)}
            continue
        v = t["video"].float()                                                    # (1, C, T, H, W) in [-1, 1]
        unknown = torch.as_tensor(~t["known"])[None, None].expand_as(v)
        g = torch.Generator().manual_seed(0)
        versions = {"fill": v, "fill_again": v, "grey": torch.where(unknown, torch.zeros_like(v), v),
                    "noise": torch.where(unknown, torch.rand(v.shape, generator=g) * 2 - 1, v)}
        z = {}
        with torch.inference_mode():
            for name, x in versions.items():
                z[name] = seams.encode_video(pipe, x).float().cpu()[0]            # (16, F, h, w)
        cells = seams.latent_known_mask(t["known"], (1,) + tuple(z["fill"].shape)).cpu()   # (1, 1, F, h, w)
        rms = lambda a: a.pow(2).mean(0).sqrt()                                   # noqa: E731  over channels
        floor = rms(z["fill_again"] - z["fill"])
        diff = torch.maximum(rms(z["grey"] - z["fill"]), rms(z["noise"] - z["fill"]))
        held1 = eroded(cells, 1)[0, 0]
        scale = float(z["fill"].pow(2).mean(0)[held1].mean().sqrt()) if held1.any() else float("nan")
        rel = (diff / scale).numpy()
        dist = np.zeros(rel.shape, int)                                           # cells to the nearest unknown cell
        for e in range(1, 9):
            dist += eroded(cells, e)[0, 0].numpy()
        dist = np.where(cells[0, 0].numpy(), dist + 1, 0)
        r = {"uid": uid, "target_sha256": t["sha256"], "latent_rms": scale,
             "floor_max_rel": float((floor / scale).max()), "known_cells": int(cells.sum()), "by_erode": {},
             "by_distance": {}}
        for e in ERODES:
            h = eroded(cells, e)[0, 0].numpy()
            x = rel[h]
            r["by_erode"][e] = {"held_cells": int(h.sum()), "contaminated_share": float((x > THRESHOLD).mean()) if
                                x.size else None, "median_rel": float(np.median(x)) if x.size else None,
                                "max_rel": float(x.max()) if x.size else None}
        for d in range(1, 10):
            x = rel[dist == d] if d < 9 else rel[dist >= 9]
            if x.size:
                r["by_distance"][d] = {"cells": int(x.size), "contaminated_share": float((x > THRESHOLD).mean()),
                                       "median_rel": float(np.median(x))}
        bd = r["by_distance"]
        ok = [e for e in ERODES if all(x["contaminated_share"] <= SHARE for d, x in bd.items() if d > e)]
        r["smallest_erode_ok"] = min(ok) if ok else None
        report["cases"][role] = r
        b = r["by_erode"]
        print(f"{role}: floor {r['floor_max_rel']:.3g}; contaminated share by distance from the edge "
              + " ".join(f"{d}:{x['contaminated_share']:.3f}" for d, x in bd.items())
              + f"; held share at erode 1 {b[1]['contaminated_share']:.3f}; smallest erode enough: {r['smallest_erode_ok']}")
    done = {k: v for k, v in report["cases"].items() if "skipped" not in v}
    report["erode1_suffices"] = bool(done) and all(v["smallest_erode_ok"] is not None and v["smallest_erode_ok"] <= 1
                                                   for v in done.values())
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=1))
    print("erode 1 suffices:", report["erode1_suffices"], "| wrote", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
