"""E3I readout (prereg/E3I.md), against the real reference footage (the truth of PersistBench's task).

    python e3i_results.py          # the step-10 run: kept/lost x free/inject10/inject10_rotonly
    python e3i_results.py full     # amendment 7a: inject10_rotonly to 50 steps against the E3M full baseline
    python e3i_results.py more     # amendment 7b: two more bad cases, free/inject10_rotonly at step 10
    python e3i_results.py control  # amendment 9b: the rotation-only camera without the injection, against 7a's clips
    python e3i_results.py highrise       # amendment 10a: the high-rise's camera-only clip at step 10, beside 7b's two
    python e3i_results.py highrise_full  # amendment 10b: the high-rise's injection to 50 steps, beside 7b's step-10 one
    python e3i_results.py more --prompt reprojected   # amendment 8 (withdrawn, 9a): SAM2 prompted with the input's
                                   # frame-0 mask turned into the requested view (outputs and masks get an _rp suffix)

Tracks each clip (SAM2, CPU), reads it, draws the frame strip.

Per clip:
- the object: tracked by SAM2 from the input's frame-0 mask (track_output_object.py, as E3P), one video frame per
  latent frame; IoU with the reference mask per latent frame; in place in the hidden frames (Hans's E2 rule: present in
  >= half of them and mean IoU >= 0.15). Primary.
- the picture: PSNR against the reference footage per video frame, separately where the target was known (the
  injected layout: did the model take it up?) and where it was not (what the model had to supply), mean over video
  frames 20-80; for the clip (the step-10 estimate: the run stops after step 10) and the decoded step-9 estimate.
Writes $E3M_RESULTS/analysis/e3i_results[_<set>].json and $E3M_RESULTS/figures/e3i_strip[_<set>].jpg. Hidden frames
come from data/cases/dev.csv.
"""
import csv
import json
import subprocess
import sys
from pathlib import Path

import _paths  # noqa: E402  (puts the repository on sys.path; locations come from the environment)
import cv2
import numpy as np

from vmem.data.inputs import load_mask
from vmem.data.tokens import TokenGrid, latent_frames_from_video_frames, parse_frame_ranges

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "2026-11-19_offset-cameras" / "scripts"))
import e3o_measure as m  # noqa: E402

PAIR = {"kept": "People_Blogs_4AEMa_Zt4_4_0000007_obj_0000", "lost": "Film_Animation_vwTFMeeFads_0000017_obj_0003"}
MORE = {"neg4": "Science_Technology_NCV9Zaha1uY_0000035_obj_0016", "neg6": "Travel_Events_yd5rmt7dn0s_0000035_obj_0001"}
# per set: cases, conditions as (label, run folder under outputs/), the decoded estimates to read, the comparison
# condition for reading 2, the conditions compared with it, and optionally the words for the reading (>= 3 dB, <= 1 dB,
# between). video.mp4 is the step-10 estimate in the step-10 runs
# (stop_after 10, step 9 decoded beside it) and the finished clip in "full".
SETS = {
    "": dict(cases=PAIR, conds=[("free", "E3I/free"), ("inject10", "E3I/inject10"),
                                ("inject10_rotonly", "E3I/inject10_rotonly")],
             steps=[9], base="free", compared=["inject10", "inject10_rotonly"]),
    "full": dict(cases=PAIR, conds=[("baseline", "E3M/baseline"), ("inject10_rotonly_full", "E3I/inject10_rotonly_full")],
                 steps=[10, 25, 40], base="baseline", compared=["inject10_rotonly_full"]),
    "more": dict(cases=MORE, conds=[("free", "E3I/free"), ("inject10_rotonly", "E3I/inject10_rotonly")],
                 steps=[9], base="free", compared=["inject10_rotonly"]),
    "control": dict(cases=PAIR, conds=[("baseline", "E3M/baseline"), ("rotonly_full", "E3I/rotonly_full"),
                                       ("inject10_rotonly_full", "E3I/inject10_rotonly_full")],
                    steps=[10, 25, 40], base="rotonly_full", compared=["inject10_rotonly_full"],
                    words=("adds layout beyond the camera", "adds nothing measurable", "adds partly")),
    # amendment 10: reading 2 is 7b's inject10_rotonly against the camera-only clip, in 9b's words; the 50-step clip
    # against 7b's step-10 one is descriptive, so it is reported without words (compared=[])
    "highrise": dict(cases={"neg6": MORE["neg6"]},
                     conds=[("free", "E3I/free"), ("inject10_rotonly", "E3I/inject10_rotonly"), ("rotonly", "E3I/rotonly")],
                     steps=[9], base="rotonly", compared=["inject10_rotonly"],
                     words=("adds layout beyond the camera", "adds nothing measurable", "adds partly")),
    "highrise_full": dict(cases={"neg6": MORE["neg6"]},
                          conds=[("inject10_rotonly", "E3I/inject10_rotonly"),
                                 ("inject10_rotonly_full", "E3I/inject10_rotonly_full")],
                          steps=[10, 25, 40], base="inject10_rotonly", compared=[]),
}
LATE = range(20, 81)
G = TokenGrid()
TRACKER = Path(__file__).resolve().parents[2] / "2026-10-29_e3k-cut-e3s-screen" / "scripts" / "track_output_object.py"


def psnr(a, b, sel):
    if not sel.any():
        return float("nan")
    mse = np.mean((a[sel].astype(float) - b[sel].astype(float)) ** 2)
    return float(10 * np.log10(255.0 ** 2 / max(mse, 1e-9)))


def tracked(name, run, uid, prompt="input"):
    f = _paths.MASKS / f"{name}.npz"
    if not f.exists():
        subprocess.run([sys.executable, str(TRACKER), name, "--run", run, "--uid", uid, "--subset", "static",
                        "--seed", "0", "--prompt", prompt], check=True, stdout=subprocess.DEVNULL)
    z = np.load(f)
    masks = np.unpackbits(z["masks"])[: int(np.prod(z["shape"]))].reshape(z["shape"]).astype(bool)
    return masks[[4 * k for k in range(G.f)]]


def hidden_frames(uid):
    rows = {r["uid"]: r for r in csv.DictReader(open(_paths.REPO / "data" / "cases" / "dev.csv"))}
    return rows[uid]["hidden_frames"]


def main(argv=None) -> int:
    args = list(argv if argv is not None else sys.argv[1:])
    prompt = "input"
    if "--prompt" in args:
        i = args.index("--prompt")
        prompt = args[i + 1]
        del args[i:i + 2]
    if prompt not in ("input", "reprojected"):
        raise SystemExit(f"--prompt {prompt!r}: use input (default) or reprojected")
    rp = "_rp" if prompt == "reprojected" else ""
    name = args[0] if args else ""
    if name not in SETS:
        raise SystemExit(f"unknown set {name!r}; known: {[k for k in SETS if k]} (or none, the step-10 run)")
    S = SETS[name]
    tag = (f"_{name}" if name else "") + rp
    res, sheet = {}, []
    for role, uid in S["cases"].items():
        hidden = hidden_frames(uid)
        d = _paths.MEDIA / "static" / uid
        ref = m.input_rgb(d / "reference.mp4")
        known = np.load(d / "e3i_mask.npz")["known"]
        refm = load_mask(str(d / "reference_mask.npz"), G)[[4 * k for k in range(G.f)]] > 0
        hid = latent_frames_from_video_frames(parse_frame_ranges(hidden), G)
        rows = [("reference", ref)]
        for c, run in S["conds"]:
            clip = _paths.RESULTS / "outputs" / run / f"{uid}_s0"
            final = m.clip_frames(clip / "video.mp4")
            r = {"psnrKnownLate": float(np.nanmean([psnr(final[f], ref[f], known[f]) for f in LATE])),
                 "psnrUnknownLate": float(np.nanmean([psnr(final[f], ref[f], ~known[f]) for f in LATE]))}
            for s in S["steps"]:
                p = clip / f"tweedie_s{s:02d}.mp4"
                if p.exists():
                    tw = m.clip_frames(p)
                    r[f"psnrKnownLate_s{s}"] = float(np.nanmean([psnr(tw[f], ref[f], known[f]) for f in LATE]))
            base_name = f"e3i_{c}_{role}" if run.startswith("E3I/") else f"e3i_{run.replace('/', '_')}_{role}"
            tr = tracked(base_name + rp, run, uid, prompt)
            iou = [float((t & g).sum() / max((t | g).sum(), 1)) for t, g in zip(tr, refm)]
            present = float(np.mean([tr[k].any() for k in hid]))
            iou_h = float(np.mean([iou[k] for k in hid]))
            r.update({"iouPerLatent": iou, "presentHidden": present, "iouHidden": iou_h,
                      "inPlace": present >= 0.5 and iou_h >= 0.15, "hiddenLatents": hid})
            meta = json.loads((clip / "meta.json").read_text())
            r["inject"] = (meta.get("record") or meta).get("hooks", {}).get("inject") if isinstance(meta, dict) else None
            res[f"{role}/{c}"] = r
            rows.append((c, final))
            print(f"{role:<4} {c:<17} object in place {r['inPlace']!s:<5} (present {present:.2f}, IoU hidden {iou_h:.2f}) | "
                  f"PSNR vs reference, frames 20-80: known {r['psnrKnownLate']:5.1f} dB, unknown {r['psnrUnknownLate']:5.1f} | "
                  + " ".join(f"s{s} {r.get(f'psnrKnownLate_s{s}', float('nan')):5.1f}" for s in S["steps"]))
        words = S.get("words", ("kept", "snapped back", "partly kept"))
        for c in S["compared"]:
            delta = res[f"{role}/{c}"]["psnrKnownLate"] - res[f"{role}/{S['base']}"]["psnrKnownLate"]
            res[f"{role}/{c}"].update({f"deltaKnownVs_{S['base']}": delta,
                                       "reading": words[0] if delta >= 3 else words[1] if delta <= 1 else words[2]})
            if name == "":                                   # the step-10 run's file keeps its original key
                res[f"{role}/{c}"]["deltaKnownVsFree"] = delta
            print(f"{role:<4} {c:<21} reading 2: {delta:+.1f} dB vs {S['base']} -> {res[f'{role}/{c}']['reading']}")
        for label, video in rows:
            tiles = []
            for f in (0, 20, 40, 60, 72, 80):
                im = video[f].copy()
                edge = cv2.morphologyEx(known[f].astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0
                im[edge] = (255, 255, 0)
                big = cv2.resize(refm[f // 4].astype(np.uint8), (im.shape[1], im.shape[0]), interpolation=cv2.INTER_NEAREST)
                cnts, _ = cv2.findContours(big, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(im, cnts, -1, (255, 255, 255), 2)
                for th, col in ((5, (0, 0, 0)), (2, (255, 255, 0))):
                    cv2.putText(im, f"{role} {label} f{f}", (10, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.9, col, th)
                tiles.append(cv2.resize(im, (320, 185)))
            sheet.append(np.concatenate(tiles, 1))
    out_json, out_fig = _paths.ANALYSIS / f"e3i_results{tag}.json", _paths.FIGURES / f"e3i_strip{tag}.jpg"
    out_json.write_text(json.dumps(res, indent=1, default=float))
    _paths.FIGURES.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_fig), cv2.cvtColor(np.concatenate(sheet, 0), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 84])
    print("wrote", out_json, "and", out_fig)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
