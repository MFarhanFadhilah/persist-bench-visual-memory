"""Phase 4, part G1: geometry on the E3O / E3P step-10 previews, exactly as the G1 protocol in PREREG.md
("Phase 4 — Amendments", 25 Nov 2026, committed at a2d74d0 before any clip was tracked).

  track   SAM2.1 hiera-small through experiments/_shared/tower.py's track, one video frame per latent frame (0, 4, ..., 80),
          prompted with frame 0 of reference_mask.npz (E3O: generated from the reference view) or source_mask.npz
          (E3P), loaded with vmem.data.inputs.load_mask (crop to 832x480). Masks -> $E3M_RESULTS/p4/g1_masks/.
  sheet   a 6-frame contact sheet of a tracked clip -> $E3M_RESULTS/p4/g1_sheets/ (for the eye check).
  frames  per clip: the tracked frames whose mask is non-empty, and those that touch an image edge.
  stats   full (u, v) centroids -> world rays with the case's K (tower.generated_intrinsic, 832x480) and the clip's
          offset-free reference poses (target_c2w.npy); the registered G1 statistics, with the G1 amendment
          (359c376): frames 20-80, both masks non-empty and off the image edge, >= 3 frames per shift. Tracks listed
          with --track-failed are excluded and reported.

Positions only (step-10 previews): never presence or kept/lost. No score is read. Writes only under
$E3M_RESULTS/p4/ (outside the repo). Media: $E3M_MEDIA (the tree scenes) and ~/pb_prepared (vwTFM), or --media.

    python experiments/08_scaling_ablations/scripts/p4/scripts/g1_track.py track --only E3O/off0/Film_Animation_vwTFMeeFads_0000017_obj_0003/0
    python experiments/08_scaling_ablations/scripts/p4/scripts/g1_track.py sheet --only E3O/off0/Film_Animation_vwTFMeeFads_0000017_obj_0003/0
    python experiments/08_scaling_ablations/scripts/p4/scripts/g1_track.py stats [--track-failed <clip id> ...]
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
from pathlib import Path

import numpy as np

HANS_E1 = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("hans_e1_tower", HANS_E1.parents[1] / "_shared" / "tower.py")
tower = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tower)

DAM = "Film_Animation_vwTFMeeFads_0000017_obj_0003"
NEAR_TREE = "Autos_Vehicles_w4-_aKB8W7s_0000001_obj_0001"
MID_TREE = "Travel_Events_R_rM_y5P9KY_0000001_obj_0025"
SIDEWAYS = ("side0p5", "side1", "side4")
FORWARD = ("fwd1", "fwd4")
RATIO_AT = ("side1", "side4")
# G1 amendment (25 Nov 2026, 359c376): window = model frames 20-80; a frame counts only if both masks are non-empty
# and touch no image edge; a shift needs >= MIN_FRAMES counting frames, else "not computable".
FRAMES_PRIMARY = range(20, 81)
MIN_FRAMES = 3
SUPPORTS_H1, SUPPORTS_GEOMETRY = 0.3, 0.1       # ratio >= 0.3: H1; <= 0.1: correct geometry; between: inconclusive
STRIDE = 4


def env_path(name: str, default: str | None = None) -> Path:
    v = os.environ.get(name, default)
    if not v:
        raise SystemExit(f"set {name}")
    return Path(v).expanduser()


# ------------------------------------------------------------------ clips and media
def clips(outputs: Path) -> list[dict]:
    """Every clip folder under outputs/E3O/<cond>/ and outputs/E3P/{baseline,units}/, from its meta.json."""
    found = []
    for meta in sorted(outputs.glob("E3*/*/*/meta.json")):
        m = json.loads(meta.read_text())
        rec = m["record"]
        found.append({"id": f"{rec['experiment']}/{rec['condition']}/{rec['case_uid']}/{rec['seed']}",
                      "experiment": rec["experiment"], "condition": rec["condition"], "uid": rec["case_uid"],
                      "seed": int(rec["seed"]), "subset": rec["subset"], "dir": meta.parent,
                      "hidden_frames": m["case"].get("hidden_frames")})
    return found


def media_dir(roots: list[Path], subset: str, uid: str) -> Path:
    for r in roots:
        if (r / subset / uid / "case.json").is_file():
            return r / subset / uid
    raise SystemExit(f"no prepared media for {subset}/{uid} under {roots}")


def prompt_name(experiment: str) -> str:
    return "reference_mask.npz" if experiment == "E3O" else "source_mask.npz"


def mask_file(root: Path, c: dict) -> Path:
    return root / f"{c['experiment']}_{c['condition']}_{c['uid']}_s{c['seed']}.npz"


# ------------------------------------------------------------------ geometry
def centroid_uv(mask: np.ndarray) -> np.ndarray | None:
    v, u = np.nonzero(mask)
    return np.array([u.mean(), v.mean()]) if len(u) >= tower.MIN_PIXELS else None


def ray(k: np.ndarray, c2w: np.ndarray, uv) -> np.ndarray:
    r = c2w[:3, :3] @ (np.linalg.inv(k) @ np.array([uv[0], uv[1], 1.0]))
    return r / np.linalg.norm(r)


def angle_deg(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.degrees(np.arccos(np.clip(a @ b, -1.0, 1.0))))


def touches_edge(mask: np.ndarray) -> bool:
    return bool(mask[0].any() or mask[-1].any() or mask[:, 0].any() or mask[:, -1].any())


def mean_shift(rays_a: dict, rays_b: dict, frames, min_frames: int = MIN_FRAMES) -> tuple[float, int]:
    """Mean angle between two clips' centroid rays over the counting frames both have (and that are in `frames`);
    NaN ("not computable") with fewer than `min_frames` of them. Pass edge-free rays (clip_rays' first dict)."""
    common = sorted(set(rays_a) & set(rays_b) & set(frames))
    if len(common) < min_frames:
        return math.nan, len(common)
    return float(np.mean([angle_deg(rays_a[f], rays_b[f]) for f in common])), len(common)


def reading(ratio: float) -> str:
    if not np.isfinite(ratio):
        return "not computable"
    if ratio >= SUPPORTS_H1:
        return "supports H1 (fixed implied depth)"
    if ratio <= SUPPORTS_GEOMETRY:
        return "supports correct geometry"
    return "inconclusive"


def mean_hshift(dir_a: dict, dir_b: dict, frames, min_frames: int = MIN_FRAMES) -> tuple[float, int]:
    """EXPLORATORY variant: mean |difference of horizontal directions| (degrees) over the frames both clips have."""
    common = sorted(set(dir_a) & set(dir_b) & set(frames))
    if len(common) < min_frames:
        return math.nan, len(common)
    return float(np.mean([abs(dir_a[f] - dir_b[f]) for f in common])), len(common)


def g1_statistics(rays: dict[str, dict], meta: dict[str, dict], failed: set[str], shift=None) -> dict:
    """rays: clip id -> {video frame: unit world ray} (or, with shift=mean_hshift, horizontal directions).
    With the default shift these are exactly the registered G1 statistics."""
    shift = shift or mean_shift
    def key(exp, cond, uid, seed=0):
        return f"{exp}/{cond}/{uid}/{seed}"

    out = {"excluded_track_failed": sorted(failed), "primary": {}, "secondary_forward": {}, "E3P": {}}
    shifts = {}
    for uid in (DAM, NEAR_TREE, MID_TREE):
        base = key("E3O", "off0", uid)
        for cond in SIDEWAYS + FORWARD:
            k = key("E3O", cond, uid)
            if base in failed or k in failed or base not in rays or k not in rays:
                shifts[(uid, cond)] = (math.nan, 0)
                continue
            shifts[(uid, cond)] = shift(rays[k], rays[base], FRAMES_PRIMARY)
    for cond in RATIO_AT:
        dam, near, mid = (shifts[(u, cond)][0] for u in (DAM, NEAR_TREE, MID_TREE))
        ratio = dam / near if (np.isfinite(dam) and np.isfinite(near) and near) else math.nan
        out["primary"][cond] = {"shift_dam_deg": dam, "shift_near_tree_deg": near, "shift_mid_tree_deg": mid,
                                "ratio_dam_to_near_tree": ratio, "reading": reading(ratio),
                                "frames_dam_near_mid": [shifts[(u, cond)][1] for u in (DAM, NEAR_TREE, MID_TREE)],
                                "ratio_dam_to_mid_tree (reported alongside)":
                                    dam / mid if (np.isfinite(dam) and np.isfinite(mid) and mid) else math.nan}
    out["primary"]["shift_by_offset"] = {f"{u} {c}": {"deg": s, "frames": n}
                                         for (u, c), (s, n) in shifts.items() if c in SIDEWAYS}
    out["secondary_forward"] = {f"{u} {c}": {"deg": s, "frames": n}
                                for (u, c), (s, n) in shifts.items() if c in FORWARD}
    for cid in rays:
        m = meta.get(cid, {})
        if m.get("experiment") != "E3P" or cid in failed or "requested_rays" not in m:
            continue
        r = m["rays_nonempty"]                    # E3P (descriptive): every non-empty tracked frame, as registered
        hidden = tower.parse_hidden(m["hidden_frames"])
        err = [angle_deg(r[f], m["requested_rays"][f]) for f in sorted(set(r) & set(m["requested_rays"]) & hidden)]
        out["E3P"][f"{m['condition']} s{m['seed']}"] = {"mean_error_deg": float(np.mean(err)) if err else math.nan,
                                                         "frames": len(err)}
    return out


# ------------------------------------------------------------------ track / sheet / stats
def run_track(c: dict, media: Path, checkpoint: Path, out_root: Path, device: str) -> Path:
    import imageio.v2 as imageio

    from vmem.data.inputs import load_mask
    from vmem.data.tokens import TokenGrid

    grid = TokenGrid()
    r = imageio.get_reader(str(c["dir"] / "video.mp4"))
    every = [np.asarray(f) for f in r]
    r.close()
    if every[0].shape[:2] != (grid.height, grid.width):
        raise SystemExit(f"{c['id']}: frames {every[0].shape[:2]}, expected 480x832")
    picked = list(range(0, len(every), STRIDE))
    prompt = load_mask(str(media / prompt_name(c["experiment"])), grid)[0]
    frames = [every[i] for i in picked]
    used = device
    try:
        masks = tower.track(frames, prompt, str(checkpoint), device)
    except Exception as ex:                       # MPS unsupported op etc.: fall back to CPU
        if device == "cpu":
            raise
        print(f"  {device} failed ({type(ex).__name__}: {str(ex)[:80]}); falling back to cpu")
        used = "cpu"
        masks = tower.track(frames, prompt, str(checkpoint), "cpu")
    out_root.mkdir(parents=True, exist_ok=True)
    f = mask_file(out_root, c)
    np.savez_compressed(f, masks=np.packbits(np.stack(masks), axis=None),
                        shape=np.array((len(masks), *masks[0].shape)), video_frames=np.array(picked),
                        prompt=np.packbits(prompt, axis=None), device=np.array(used))
    return f


def load_masks(f: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    with np.load(f) as z:
        shape = tuple(z["shape"])
        masks = np.unpackbits(z["masks"])[: int(np.prod(shape))].reshape(shape)
        prompt = np.unpackbits(z["prompt"])[: shape[1] * shape[2]].reshape(shape[1:])
        return masks.astype(bool), z["video_frames"], prompt.astype(bool)


def run_sheet(c: dict, mask_root: Path, out_root: Path, n: int = 6) -> Path:
    import imageio.v2 as imageio
    from PIL import Image, ImageDraw

    masks, vf, prompt = load_masks(mask_file(mask_root, c))
    r = imageio.get_reader(str(c["dir"] / "video.mp4"))
    every = [np.asarray(f) for f in r]
    r.close()
    picks = np.round(np.linspace(0, len(vf) - 1, n)).astype(int)
    tiles = []
    for j in picks:
        img = every[vf[j]].astype(float).copy()
        m = masks[j]
        img[m] = 0.45 * img[m] + 0.55 * np.array([255, 40, 40])
        if j == 0:                                # frame 0: the prompt's outline in yellow
            edge = prompt ^ np.pad(prompt, 1)[1:-1, 2:] | prompt ^ np.pad(prompt, 1)[2:, 1:-1]
            img[edge] = [255, 255, 0]
        t = Image.fromarray(img.astype(np.uint8)).resize((416, 240))
        uv = centroid_uv(m)
        label = f"frame {vf[j]}  area {int(m.sum())}" + ("" if uv is not None else "  (no centroid)")
        ImageDraw.Draw(t).text((5, 5), label, fill=(255, 255, 0))
        tiles.append(t)
    sheet = Image.new("RGB", (416 * 3, 240 * 2))
    for k, t in enumerate(tiles):
        sheet.paste(t, ((k % 3) * 416, (k // 3) * 240))
    out_root.mkdir(parents=True, exist_ok=True)
    f = out_root / (mask_file(out_root, c).stem + ".png")
    sheet.save(f)
    return f


def clip_rays(c: dict, media: Path, mask_root: Path) -> tuple[dict, dict, dict, dict]:
    """Centroid rays of the tracked clip on counting frames (non-empty, off the edge), on every non-empty frame,
    (E3P) the requested object rays from the reference mask, and (EXPLORATORY) the horizontal direction (degrees)
    on frames whose mask is non-empty and touches neither the left nor the right edge."""
    import imageio.v2 as imageio

    from vmem.data.inputs import load_mask
    from vmem.data.tokens import TokenGrid

    masks, vf, _ = load_masks(mask_file(mask_root, c))
    case = json.loads((media / "case.json").read_text())
    r = imageio.get_reader(str(media / "reference.mp4"))
    h, w = np.asarray(r.get_data(0)).shape[:2]
    r.close()
    k = tower.generated_intrinsic(case["intrinsic"], (w, h))
    poses = np.load(media / "target_c2w.npy")               # the clip's offset-free reference (requested) poses
    every = {int(f): ray(k, poses[f], uv) for f, m in zip(vf, masks) if (uv := centroid_uv(m)) is not None}
    clean = {f: r for f, r in every.items() if not touches_edge(masks[list(vf).index(f)])}
    requested = {}
    if c["experiment"] == "E3P":
        ref = load_mask(str(media / "reference_mask.npz"), TokenGrid())
        requested = {int(f): ray(k, poses[f], uv) for f in vf if (uv := centroid_uv(ref[f])) is not None}
    horiz = {int(f): tower.direction_deg(uv[0], k) for f, m in zip(vf, masks)
             if (uv := centroid_uv(m)) is not None and not (m[:, 0].any() or m[:, -1].any())}
    return clean, every, requested, horiz


def fmt_frames(fs: list[int]) -> str:
    """[0, 4, 8, 20] -> '0-8, 20' (tracked frames step 4)."""
    if not fs:
        return "none"
    runs, start, prev = [], fs[0], fs[0]
    for f in fs[1:]:
        if f != prev + STRIDE:
            runs.append(f"{start}-{prev}" if start != prev else f"{start}")
            start = f
        prev = f
    runs.append(f"{start}-{prev}" if start != prev else f"{start}")
    return ", ".join(runs)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("track", "sheet", "frames", "stats"))
    ap.add_argument("--only", nargs="*", help="clip ids <experiment>/<condition>/<uid>/<seed>")
    ap.add_argument("--device", default="mps")
    ap.add_argument("--track-failed", nargs="*", default=[], help="clip ids marked track_failed after the eye check")
    ap.add_argument("--media", nargs="+", type=Path,
                    default=[env_path("E3M_MEDIA", "~/e3m_results/media"), Path("~/pb_prepared").expanduser()],
                    help="roots of prepared <subset>/<uid>/ media, first match wins")
    a = ap.parse_args()
    results = env_path("E3M_RESULTS")
    ckpt = results / "p4" / "tools" / "sam2.1_hiera_small.pt"
    mask_root, sheet_root = results / "p4" / "g1_masks", results / "p4" / "g1_sheets"
    todo = clips(results / "outputs")
    if a.only:
        todo = [c for c in todo if c["id"] in set(a.only)]
        if len(todo) != len(a.only):
            raise SystemExit(f"unknown clip ids; known: {[c['id'] for c in clips(results / 'outputs')]}")
    for c in todo:
        c["media"] = media_dir(a.media, c["subset"], c["uid"])
    if a.cmd == "track":
        import time
        for c in todo:
            t0 = time.time()
            f = run_track(c, c["media"], ckpt, mask_root, a.device)
            print(f"{c['id']}: tracked in {time.time() - t0:.0f} s -> {f}")
    elif a.cmd == "sheet":
        for c in todo:
            print(f"{c['id']}: {run_sheet(c, mask_root, sheet_root)}")
    elif a.cmd == "frames":
        for c in todo:
            masks, vf, _ = load_masks(mask_file(mask_root, c))
            nonempty = [int(f) for f, m in zip(vf, masks) if m.any()]
            edge = [int(f) for f, m in zip(vf, masks) if m.any() and touches_edge(m)]
            clean = [f for f in nonempty if f not in edge]
            print(f"{c['id']}\n  non-empty: {fmt_frames(nonempty)}\n  edge-touching: {fmt_frames(edge)}\n"
                  f"  counting (non-empty, off edge) in 20-80: {len([f for f in clean if 20 <= f <= 80])}")
    else:
        rays, horiz, meta = {}, {}, {}
        for c in todo:
            if not mask_file(mask_root, c).is_file():
                print(f"not tracked yet: {c['id']}")
                continue
            clean, every, req, hz = clip_rays(c, c["media"], mask_root)
            rays[c["id"]], horiz[c["id"]] = clean, hz
            meta[c["id"]] = {**c, "requested_rays": req, "rays_nonempty": every}
        failed = set(a.track_failed)
        res = {"registered": g1_statistics(rays, meta, failed),
               "EXPLORATORY_horizontal_only (decided after the frame counts were seen)":
                   {k: v for k, v in g1_statistics(horiz, {i: {**m, "experiment": "skip"} for i, m in meta.items()},
                                                   failed, shift=mean_hshift).items() if k != "E3P"}}
        f = results / "p4" / "g1_results.json"
        f.write_text(json.dumps(res, indent=1, default=str))
        print(json.dumps(res, indent=1, default=str))


if __name__ == "__main__":
    main()
