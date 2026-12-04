"""hans_e1 depth check: does camera path / scene depth predict ReCamMaster's failures better than path alone?

ReCamMaster was trained on camera moves of 1/4 to 1x the camera-to-subject distance, with subjects within 10 m
(its ICCV 2025 supplement), and it never sees depth. If it reads camera moves relative to the scene, the archive's
failures should follow path / depth more closely than path length (Spearman -0.449 with rcm_inv, 1,903 cases,
archive_check_summary.txt). Pre-registration: PREREG.md, section of 2026-11-16. Three subcommands:

  export-masks  (Mac, repo installed) each case's frame-0 INPUT object mask -> <out>/masks/<subset>/<uid>.png
  estimate      (Colab GPU) Depth Pro on each case's first input frame (frames/<subset>/<uid>.jpg), metric depth
                set by the case's own focal length (intrinsics.csv) -> depth_stats.csv; resumes after a disconnect
  compare       (anywhere, seconds) Spearman of rcm_inv with path vs path / depth, paired bootstrap, the verdict

    python experiments/_shared/depth_check.py export-masks --archive ~/pb_archive/motion_persistence_v7_sampled_2k \\
        --out ~/pb_archive_frames
    python experiments/_shared/depth_check.py estimate --frames <dir>/frames --intrinsics <dir>/intrinsics.csv \\
        --masks <dir>/masks --checkpoint depth_pro.pt --out depth_stats.csv
    python experiments/_shared/depth_check.py compare --depth depth_stats.csv --out depth_check_result.txt

Depth per case is taken inside the band of frame 0 that ReCamMaster actually sees (cover-resize to 832x480, centre
crop): 20th percentile (primary, as ZeroNVS), median (as ParaScale), and the median inside the object's frame-0
mask. Depth Pro runs once per image without a focal length; its depth is then rescaled to the case's fx (Depth Pro's
depth is proportional to the focal length used), so its own focal estimate is kept as a sanity column for free.
Tests: tests/experiments/test_shared_depth_check.py.
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

if str(Path(__file__).resolve().parent) not in sys.path:      # archive_scores.py sits next to this file
    sys.path.insert(0, str(Path(__file__).resolve().parent))
from archive_scores import SCORES, with_scores  # noqa: E402

HERE = Path(__file__).resolve().parent
GEN_W, GEN_H = 832, 480       # what ReCamMaster generates and sees
MIN_OBJECT_PX = 50            # fewer object pixels inside the band than this: no object depth
N_BOOT = 2000
SEED = 0
BETTER_BY = 0.05              # pre-registered: |rho| at least this much stronger, and the CI excludes 0
COLUMNS = ["subset", "uid", "fx_px", "est_focal_px", "depth_p20", "depth_median", "depth_object_median",
           "object_px", "seconds"]


# ------------------------------------------------------------------ the band of frame 0 the model sees
def model_band(width: int, height: int) -> tuple[slice, slice]:
    """Rows and columns of a (height x width) frame that survive ReCamMaster's cover-resize + centre crop."""
    s = max(GEN_W / width, GEN_H / height)
    nw, nh = round(width * s), round(height * s)
    left, top = (nw - GEN_W) // 2, (nh - GEN_H) // 2
    r0, r1 = max(0, math.floor(top / s)), min(height, math.ceil((top + GEN_H) / s))
    c0, c1 = max(0, math.floor(left / s)), min(width, math.ceil((left + GEN_W) / s))
    return slice(r0, r1), slice(c0, c1)


def depth_stats(depth: np.ndarray, mask: np.ndarray | None = None) -> dict:
    """The per-case depth numbers, all inside the model's band. ``mask``: frame-0 object mask, any size."""
    h, w = depth.shape
    rows, cols = model_band(w, h)
    inside = np.zeros((h, w), bool)
    inside[rows, cols] = True
    valid = inside & np.isfinite(depth) & (depth > 0)
    d = depth[valid]
    out = {"depth_p20": float(np.percentile(d, 20)) if d.size else math.nan,
           "depth_median": float(np.median(d)) if d.size else math.nan,
           "depth_object_median": math.nan, "object_px": 0}
    if mask is not None:
        m = resize_mask(mask, w, h) & valid
        out["object_px"] = int(m.sum())
        if out["object_px"] >= MIN_OBJECT_PX:
            out["depth_object_median"] = float(np.median(depth[m]))
    return out


def resize_mask(mask: np.ndarray, width: int, height: int) -> np.ndarray:
    mask = np.asarray(mask, bool)
    if mask.shape == (height, width):
        return mask
    from PIL import Image
    return np.asarray(Image.fromarray(mask.astype(np.uint8) * 255).resize((width, height), Image.NEAREST)) > 127


# ------------------------------------------------------------------ Mac: frame-0 object masks
def export_masks(archive: Path, paths_csv: Path, out: Path) -> tuple[int, list[str], list[str]]:
    from PIL import Image

    from vmem.data.archive import load_masks  # the team's reader for the archive's masks.npz

    cases = pd.read_csv(paths_csv, dtype=str)[["subset", "uid"]]
    written, missing, empty = 0, [], []
    for subset, uid in cases.itertuples(index=False):
        src = Path(archive).expanduser() / subset / uid / "input" / "masks.npz"
        if not src.is_file():
            missing.append(f"{subset}/{uid}")
            continue
        m0 = load_masks(src)[0]
        if not m0.any():
            empty.append(f"{subset}/{uid}")
        dest = out / "masks" / subset / f"{uid}.png"
        dest.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(m0.astype(np.uint8) * 255).save(dest, optimize=True)
        written += 1
    return written, missing, empty


# ------------------------------------------------------------------ Colab: Depth Pro
def load_depth_pro(checkpoint: str | None, device: str = "cuda"):
    """Returns fn(PIL RGB image) -> (depth in metres from Depth Pro's own focal estimate, that focal in px)."""
    import dataclasses

    import torch
    from depth_pro.depth_pro import DEFAULT_MONODEPTH_CONFIG_DICT, create_model_and_transforms

    dev = torch.device(device)
    config = dataclasses.replace(DEFAULT_MONODEPTH_CONFIG_DICT, checkpoint_uri=checkpoint)
    model, transform = create_model_and_transforms(config, device=dev,
                                                   precision=torch.half if dev.type == "cuda" else torch.float32)
    model.eval()

    def fn(image):
        with torch.no_grad():
            out = model.infer(transform(image))
        return out["depth"].float().cpu().numpy(), float(out["focallength_px"])
    return fn


def estimate(frames: Path, intrinsics_csv: Path, out_csv: Path, masks: Path | None = None,
             checkpoint: str | None = None, device: str = "cuda", limit: int | None = None,
             model_fn=None) -> pd.DataFrame:
    """Depth Pro over every case in intrinsics.csv; appends to out_csv every 50 cases and skips cases already in it."""
    from PIL import Image

    intr = pd.read_csv(intrinsics_csv, dtype={"subset": str, "uid": str})
    done = set()
    if out_csv.exists():
        done = set(pd.read_csv(out_csv, dtype=str)["uid"])
    todo = intr[~intr["uid"].isin(done)]
    if limit is not None:
        todo = todo.head(limit)
    fn = model_fn or load_depth_pro(checkpoint, device)
    rows, start = [], time.time()

    def flush():
        if rows:
            pd.DataFrame(rows, columns=COLUMNS).to_csv(out_csv, mode="a", header=not out_csv.exists(), index=False)
            rows.clear()

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    for i, r in enumerate(todo.itertuples(index=False), 1):
        t0 = time.time()
        img = Image.open(Path(frames) / r.subset / f"{r.uid}.jpg").convert("RGB")
        fx = float(r.fx) * img.width / float(r.width)          # the case's focal length at this image's size
        depth_est, f_est = fn(img)
        depth = depth_est * (fx / f_est)                       # Depth Pro's metric depth is proportional to focal
        mask = None
        if masks is not None and (Path(masks) / r.subset / f"{r.uid}.png").exists():
            mask = np.asarray(Image.open(Path(masks) / r.subset / f"{r.uid}.png").convert("L")) > 127
        rows.append({"subset": r.subset, "uid": r.uid, "fx_px": round(fx, 2), "est_focal_px": round(f_est, 2),
                     **depth_stats(depth, mask), "seconds": round(time.time() - t0, 3)})
        if i % 50 == 0:
            flush()
        if i % 100 == 0 or i == len(todo):
            rate = i / (time.time() - start)
            print(f"{i}/{len(todo)} new cases ({len(done)} earlier), {rate:.2f}/s, "
                  f"~{(len(todo) - i) / max(rate, 1e-9) / 60:.1f} min left", flush=True)
    flush()
    return pd.read_csv(out_csv) if out_csv.exists() else pd.DataFrame(columns=COLUMNS)


# ------------------------------------------------------------------ the comparison
def spearman(x, y) -> float:
    x, y = pd.Series(np.asarray(x, float)), pd.Series(np.asarray(y, float))
    return float(x.rank().corr(y.rank()))


def bootstrap_gain(ratio, path, outcome, n_boot: int = N_BOOT, seed: int = SEED) -> dict:
    """|rho(ratio, outcome)| - |rho(path, outcome)|, with a paired bootstrap 95% interval (same rows each draw)."""
    ratio, path, outcome = (np.asarray(a, float) for a in (ratio, path, outcome))
    gain = abs(spearman(ratio, outcome)) - abs(spearman(path, outcome))
    rng = np.random.default_rng(seed)
    n = len(outcome)
    draws = np.empty(n_boot)
    for b in range(n_boot):
        i = rng.integers(0, n, n)
        draws[b] = abs(spearman(ratio[i], outcome[i])) - abs(spearman(path[i], outcome[i]))
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return {"gain": gain, "ci_low": float(lo), "ci_high": float(hi), "n": n}


MEASURES = {"path / depth_p20 (primary)": "depth_p20", "path / depth_median": "depth_median",
            "path / object depth": "depth_object_median"}


def compare(paths_csv: Path, depth_csv: Path, n_boot: int = N_BOOT, scores_csv: Path | None = SCORES
            ) -> tuple[str, dict]:
    paths = with_scores(pd.read_csv(paths_csv, dtype={"subset": str, "uid": str}), scores_csv)
    depth = pd.read_csv(depth_csv, dtype={"subset": str, "uid": str})
    t = paths.merge(depth, on=["subset", "uid"], how="inner")
    lines = [f"hans_e1 depth check: {len(t)} of {len(paths)} archive cases have a depth row "
             f"({len(depth)} rows in {Path(depth_csv).name}); Depth Pro focal estimate / given fx: median "
             f"{np.nanmedian(t['est_focal_px'] / t['fx_px']):.2f}", ""]
    lines.append("Spearman correlation (negative = larger value, lower score):")
    header = f"  {'predictor':28s} {'subset':8s} {'n':>5s} {'rcm_inv':>8s} {'rcm_vis':>8s} {'gen3c_inv':>9s}"
    lines.append(header)
    for name, col in [("path", None), *MEASURES.items()]:
        for subset in ("all", "static", "dynamic"):
            s = t if subset == "all" else t[t["subset"] == subset]
            x = s["path"] if col is None else s["path"] / s[col]
            ok = np.isfinite(x)
            lines.append(f"  {name:28s} {subset:8s} {int(ok.sum()):5d} {spearman(x[ok], s['rcm_inv'][ok]):+8.3f} "
                         f"{spearman(x[ok], s['rcm_vis'][ok]):+8.3f} {spearman(x[ok], s['gen3c_inv'][ok]):+9.3f}")
    lines += ["", f"Gain = |rho(path/depth, rcm_inv)| - |rho(path, rcm_inv)| on the same cases, paired bootstrap "
                  f"({n_boot} resamples, seed {SEED}), 95% interval:"]
    results = {}
    for name, col in MEASURES.items():
        for subset in ("all", "static", "dynamic"):
            s = t if subset == "all" else t[t["subset"] == subset]
            ratio = s["path"] / s[col]
            ok = np.isfinite(ratio).to_numpy()
            r = bootstrap_gain(ratio[ok], s["path"][ok], s["rcm_inv"][ok], n_boot)
            results[(name, subset)] = r
            lines.append(f"  {name:28s} {subset:8s} n={r['n']:5d}  gain {r['gain']:+.3f}  "
                         f"[{r['ci_low']:+.3f}, {r['ci_high']:+.3f}]")
    p = results[("path / depth_p20 (primary)", "all")]
    better = p["gain"] >= BETTER_BY and p["ci_low"] > 0
    lines += ["", "Pre-registered verdict (primary measure, all cases): "
              + ("BETTER: path / depth predicts ReCamMaster's failures better than path alone"
                 if better else "NOT BETTER: path / depth does not beat path alone by the registered margin")
              + f" (gain {p['gain']:+.3f}, needs >= {BETTER_BY} with the interval above 0)."]
    return "\n".join(lines), {"better": better, **p}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export-masks", help="Mac: frame-0 input object masks")
    e.add_argument("--archive", type=Path, required=True)
    e.add_argument("--paths", type=Path, default=HERE.parent / "06_path_length_archive" / "scripts" / "archive_camera_paths.csv")
    e.add_argument("--out", type=Path, required=True)
    s = sub.add_parser("estimate", help="Colab: Depth Pro on the first frames")
    s.add_argument("--frames", type=Path, required=True)
    s.add_argument("--intrinsics", type=Path, required=True)
    s.add_argument("--masks", type=Path)
    s.add_argument("--checkpoint", required=True)
    s.add_argument("--out", type=Path, required=True)
    s.add_argument("--device", default="cuda")
    s.add_argument("--limit", type=int)
    c = sub.add_parser("compare", help="the pre-registered comparison")
    c.add_argument("--paths", type=Path, default=HERE.parent / "06_path_length_archive" / "scripts" / "archive_camera_paths.csv")
    c.add_argument("--depth", type=Path, required=True)
    c.add_argument("--out", type=Path)
    c.add_argument("--n-boot", type=int, default=N_BOOT)
    c.add_argument("--scores", type=Path, default=SCORES, help="per_case_scores.csv (gitignored)")
    a = ap.parse_args(argv)
    if a.cmd == "export-masks":
        written, missing, empty = export_masks(a.archive, a.paths, a.out.expanduser())
        print(f"masks written: {written}; missing masks.npz: {len(missing)}; empty frame-0 mask: {len(empty)}")
        for name, items in (("missing", missing), ("empty", empty)):
            for item in items:
                print(f"  {name}: {item}")
        return 0
    if a.cmd == "estimate":
        df = estimate(a.frames, a.intrinsics, a.out, a.masks, a.checkpoint, a.device, a.limit)
        print(f"{len(df)} cases in {a.out}")
        return 0
    text, _ = compare(a.paths, a.depth, a.n_boot, a.scores)
    print(text)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(text + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
