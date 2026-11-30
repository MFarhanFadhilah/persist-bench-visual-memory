"""E3P readout (prereg/E3P.md): the minimal pair's two ends and the camera-prefix patches, each a step-10 preview of
the lost case, tracked with SAM2 and read on the tower's position.

Per clip: IoU of the tracked tower with the requested footprint per latent frame; iou_visible (mean over latent 1-14),
iou_hidden (mean over latent 15-20, video frames 60-80), present_hidden (share of latent 15-20 where the track covers
>= 30 tokens), first_off (first latent frame >= 1 with IoU < 0.2), and "in place" = present_hidden >= 0.5 and
iou_hidden >= 0.15 (Hans's E2 rule); PSNR per latent frame against the pair's two ends; a "broken?" flag for a swap
clip whose mean PSNR over latent 0-3 is below min(15 dB, the two ends' own PSNR over latent 0-3) against both ends,
and "image broken" only where the eye confirms a flag or calls a not-in-place swap clip a collapse (amendment 1;
--eye-broken pre_b00-14_s1,..., looking at figures/e3p_strip.png, frames 0 8 16 32 48 64 80); the tracked size over the
hidden frames against the requested footprint's (secondary: an IoU rule can pass an object that is too big). Then the
registered reading: gate 1 (the pair holds on this machine), gate 2 (pre_b00-29 reproduces `units` exactly), b* (the
smallest prefix in place, also shown ignoring every flag and excluding every flag), and the converse (suf_b09-29,
suf_b15-29). Tracks missing previews first (track_output_object.py, CPU, ~2.5 min each). Writes
analysis/e3p_results.json.
"""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import _paths  # noqa: E402  (puts the repository on sys.path; locations come from the environment)
import imageio.v2 as imageio
import numpy as np

from vmem.analysis.e3m import Clip  # noqa: E402

UID = "Film_Animation_vwTFMeeFads_0000017_obj_0003"
PREFIX = [2, 5, 8, 11, 14, 17, 23, 29]
RUNS = ([(c, 1) for c in ["baseline", "units"] + [f"pre_b00-{b:02d}" for b in PREFIX] + ["suf_b09-29", "suf_b15-29"]]
        + [("baseline", 2), ("units", 2)]
        + [(c, s) for c in ["win_b09-14", "win_b09-11", "win_b12-14", "ex_b09-14"] for s in (1, 2)]   # amendment 2
        + [(c, s) for c in ["ex_b15-20", "ex_b18", "win_b09-20", "win_b09-14_b18"] for s in (1, 2)]   # amendment 3
        + [("pre_b00-14", 2)])                                                                    # amendment 3
WINDOW = ["win_b09-14", "win_b09-11", "win_b12-14", "ex_b09-14"]
H3 = ["ex_b15-20", "ex_b18", "win_b09-20", "win_b09-14_b18", "pre_b00-14"]
TRACKER = Path(__file__).resolve().parents[2] / "2026-10-29_e3k-cut-e3s-screen" / "scripts" / "track_output_object.py"
OFF, VISIBLE, HIDDEN, PRESENT_TOKENS = 0.2, list(range(1, 15)), list(range(15, 21)), 30
IN_PRESENT, IN_IOU, BROKEN_DB = 0.5, 0.15, 15.0
EYE_BROKEN = set(sys.argv[sys.argv.index("--eye-broken") + 1].split(",")) if "--eye-broken" in sys.argv else set()


def frames(p, every=4):
    """The video frames that line up with the latent frames (0, 4, ..., 80): what the readout compares."""
    r = imageio.get_reader(p)
    out = np.stack([np.asarray(f, np.float32) for i, f in enumerate(r) if i % every == 0])
    r.close()
    return out


def psnr(a, b):
    m = float(((a - b) ** 2).mean())
    return 99.0 if m == 0 else float(10 * np.log10(255 ** 2 / m))


def iou(a, b):
    return float((a & b).sum() / max(1, (a | b).sum()))


ref_clip = Clip.load(str(_paths.RESULTS / "outputs" / "E3R" / "baseline" / f"{UID}_s0"))
ref, _ = ref_clip.object_grids()          # the requested footprint per latent frame (the case's, not the seed's)
out = {"runs": {}, "rule": {"off": OFF, "inPlace": {"presentHidden": IN_PRESENT, "iouHidden": IN_IOU}}}
videos = {}
for cond, seed in RUNS:
    clip_dir = _paths.RESULTS / "outputs" / "E3P" / cond / f"{UID}_s{seed}"
    key = f"{cond}_s{seed}"
    if not (clip_dir / "video.mp4").exists():
        print(f"{key}: no clip yet")
        continue
    name = f"e3p_{key}"
    if not (_paths.MASKS / f"{name}.npz").exists():
        subprocess.run([sys.executable, str(TRACKER), name, "--run", f"E3P/{cond}", "--uid", UID, "--subset", "static",
                        "--seed", str(seed)], check=True, stdout=subprocess.DEVNULL)
    drawn = np.load(_paths.MASKS / f"{name}.npz")["grid"]
    videos[key] = frames(clip_dir / "video.mp4")
    per = [iou(drawn[f], ref[f]) for f in range(ref_clip.frames)]
    area = drawn.reshape(ref_clip.frames, -1).sum(1)
    present = float(np.mean([area[f] >= PRESENT_TOKENS for f in HIDDEN]))
    iou_hidden = float(np.mean([per[f] for f in HIDDEN]))
    out["runs"][key] = {
        "condition": cond, "seed": seed, "iouPerFrame": per, "areaPerFrame": area.tolist(),
        "iouVisible": float(np.mean([per[f] for f in VISIBLE])), "iouHidden": iou_hidden, "presentHidden": present,
        "firstOff": next((f for f in range(1, ref_clip.frames) if per[f] < OFF), None),
        "inPlace": bool(present >= IN_PRESENT and iou_hidden >= IN_IOU),
        "sizeRatioHidden": float(np.mean([area[f] for f in HIDDEN]) / max(1, np.mean([ref[f].sum() for f in HIDDEN]))),
        "sha256": hashlib.sha256((clip_dir / "video.mp4").read_bytes()).hexdigest()}

for key, r in out["runs"].items():           # first pass: PSNR against both ends of the clip's own seed
    for end in ("baseline", "units"):
        e = videos.get(f"{end}_s{r['seed']}")
        if e is not None:
            r[f"psnrVs_{end}"] = [psnr(e[f], videos[key][f]) for f in range(min(len(e), len(videos[key])))]
for key, r in out["runs"].items():           # second pass: the flags (they need the ends' own PSNR)
    early = [float(np.mean(r[f"psnrVs_{e}"][:4])) for e in ("baseline", "units") if f"psnrVs_{e}" in r]
    ends = out["runs"].get(f"units_s{r['seed']}", {}).get("psnrVs_baseline")
    limit = min(BROKEN_DB, float(np.mean(ends[:4]))) if ends else BROKEN_DB
    r["psnrEarly"], r["brokenLimit"] = early, limit
    r["brokenFlag"] = bool(r["condition"] not in ("baseline", "units") and len(early) == 2 and max(early) < limit)
    # the eye confirms a flag, or calls a not-in-place swap clip a collapse (amendment 1); it cannot remove a clip that
    # is in place and unflagged
    swap = r["condition"] not in ("baseline", "units")
    r["imageBroken"] = bool(key in EYE_BROKEN and (r["brokenFlag"] or (swap and not r["inPlace"])))
    print(f"{key:<17} in place {'yes' if r['inPlace'] else 'no ':<3}  iou_hidden {r['iouHidden']:.2f}  present "
          f"{r['presentHidden']:.2f}  iou_visible {r['iouVisible']:.2f}  first_off {r['firstOff']!s:>4}  size "
          f"{r['sizeRatioHidden']:.2f}x" + (f"  PSNR(0-3) vs base/units {early[0]:.1f}/{early[1]:.1f}"
                                            if len(early) == 2 else "")
          + ("  IMAGE BROKEN (eye)" if r["imageBroken"] else "  BROKEN? (eye check)" if r["brokenFlag"] else ""))

R = out["runs"]
reading = {}
if "baseline_s1" in R and "units_s1" in R:
    reading["gate1_pairHolds"] = (not R["baseline_s1"]["inPlace"]) and R["units_s1"]["inPlace"]
if "pre_b00-29_s1" in R and "units_s1" in R:
    same = R["pre_b00-29_s1"]["sha256"] == R["units_s1"]["sha256"]
    reading["gate2_modeCheck"] = {"identicalFile": same,
                                  "minPsnr": float(min(psnr(a, b) for a, b in zip(videos["pre_b00-29_s1"],
                                                                                 videos["units_s1"])))}
if reading.get("gate1_pairHolds") and reading.get("gate2_modeCheck", {}).get("identicalFile"):
    def prefix_calls(excluded):
        return {b: R[f"pre_b00-{b:02d}_s1"]["inPlace"] and not excluded(R[f"pre_b00-{b:02d}_s1"])
                for b in PREFIX if f"pre_b00-{b:02d}_s1" in R}

    placed = prefix_calls(lambda r: r["imageBroken"])
    b_star = next((b for b in PREFIX if placed.get(b)), None)
    reading["prefixInPlace"] = placed
    reading["brokenFlags"] = sorted(k for k, r in R.items() if r["brokenFlag"])
    reading["imageBroken"] = sorted(k for k, r in R.items() if r["imageBroken"])
    reading["eyeCheckPending"] = sorted(set(reading["brokenFlags"]) - EYE_BROKEN)
    reading["eyeCheckList"] = sorted(k for k, r in R.items() if r["brokenFlag"] or (
        r["condition"] not in ("baseline", "units") and not r["inPlace"]))      # amendment 1: look at these
    for name, excluded in (("bStarIgnoringFlags", lambda r: False), ("bStarExcludingFlags", lambda r: r["brokenFlag"])):
        calls = prefix_calls(excluded)
        reading[name] = next((b for b in PREFIX if calls.get(b)), None)
    reading["bStar"] = b_star
    reading["monotone"] = b_star is None or all(placed.get(b, True) for b in PREFIX if b >= b_star)
    reading["depth"] = ("early (blocks 0-8)" if b_star is not None and b_star <= 8 else
                        "middle (blocks 0-11 to 0-17)" if b_star is not None and b_star <= 17 else
                        "late or only the whole stack")
    reading["converse"] = {s: R[f"{s}_s1"]["inPlace"] and not R[f"{s}_s1"]["imageBroken"]
                           for s in ("suf_b09-29", "suf_b15-29") if f"{s}_s1" in R}
if "baseline_s2" in R and "units_s2" in R:
    reading["seed2_pairHolds"] = (not R["baseline_s2"]["inPlace"]) and R["units_s2"]["inPlace"]
for seed in (1, 2):                          # amendment 2: the x0.1794 camera in a window of blocks only
    w = {c: R[f"{c}_s{seed}"] for c in WINDOW if f"{c}_s{seed}" in R}
    if not w:
        continue
    call = {c: r["inPlace"] and not r["imageBroken"] for c, r in w.items()}
    pair = reading.get("gate1_pairHolds") if seed == 1 else reading.get("seed2_pairHolds")
    rd = {"pairHolds": pair, "inPlace": call, "halvesCarrying": [c for c in ("win_b09-11", "win_b12-14") if call.get(c)],
          "eyeCheckList": sorted(f"{c}_s{seed}" for c, r in w.items() if r["brokenFlag"] or not r["inPlace"])}
    if pair and "win_b09-14" in call and "ex_b09-14" in call:
        win, ex = call["win_b09-14"], call["ex_b09-14"]
        rd["reading"] = ("blocks 9-14 are enough and needed" if win and not ex else
                         "the window is enough, and other blocks can do it too" if win and ex else
                         "the window works only together with blocks 0-8" if not win and not ex else
                         "the sweep's switch was a boundary effect, not a window")
    reading.setdefault("window", {})[f"s{seed}"] = rd
for seed in (1, 2):                          # amendment 3: H2 and H3, what blocks 9-14 need besides themselves
    h = {c: R[f"{c}_s{seed}"] for c in H3 if f"{c}_s{seed}" in R}
    if not h:
        continue
    call = {c: r["inPlace"] and not r["imageBroken"] for c, r in h.items()}
    rd = {"inPlace": call,
          "needed": {blk: not call[c] for blk, c in (("15-20", "ex_b15-20"), ("18", "ex_b18")) if c in call},
          "imageBroken": sorted(f"{c}_s{seed}" for c, r in h.items() if r["imageBroken"]),
          "eyeCheckList": sorted(f"{c}_s{seed}" for c, r in h.items() if r["brokenFlag"] or not r["inPlace"])}
    if "win_b09-20" in call and "pre_b00-14" in call:      # seed 2: where 9-14 alone is not enough
        late, early = call["win_b09-20"], call["pre_b00-14"]
        rd["completes9to14"] = ("blocks 15-20 (H3)" if late and not early else
                                "blocks 0-8 (H2 with the early blocks, not H3)" if early and not late else
                                "either side" if late and early else "neither: a wider stretch is needed")
    reading.setdefault("h3", {})[f"s{seed}"] = rd
out["reading"] = reading
print(json.dumps(reading, indent=1))
if videos:                                   # the frame strip for the eye check (amendment 1): frames 0 8 16 32 48 64 80
    from PIL import Image, ImageDraw
    rows = []
    for key in out["runs"]:
        tiles = [Image.fromarray(videos[key][i].astype(np.uint8)).resize((208, 120)) for i in (0, 2, 4, 8, 12, 16, 20)]
        lab = Image.new("RGB", (130, 120), "white")
        ImageDraw.Draw(lab).text((4, 52), key, fill="black")
        rows.append(np.concatenate([np.asarray(lab)] + [np.asarray(t) for t in tiles], axis=1))
    _paths.FIGURES.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.concatenate(rows, axis=0)).save(_paths.FIGURES / "e3p_strip.png")
    print("wrote", _paths.FIGURES / "e3p_strip.png")
(_paths.ANALYSIS / "e3p_results.json").write_text(json.dumps(out, separators=(",", ":")))
print("wrote", _paths.ANALYSIS / "e3p_results.json")
