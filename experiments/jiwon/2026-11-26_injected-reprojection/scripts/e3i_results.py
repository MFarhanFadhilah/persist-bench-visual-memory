"""E3I readout (prereg/E3I.md), against the real reference footage (the truth of PersistBench's task).

    python e3i_results.py      # tracks the six clips (SAM2, CPU), reads them, draws the frame strip

Per clip:
- the object: tracked by SAM2 from the input's frame-0 mask (track_output_object.py, as E3P), one video frame per
  latent frame; IoU with the reference mask per latent frame; in place in the hidden frames (Hans's E2 rule: present in
  >= half of them and mean IoU >= 0.15). Primary.
- the picture: PSNR against the reference footage per video frame, separately where the target was known (the
  injected layout: did the model take it up?) and where it was not (what the model had to supply), mean over video
  frames 20-80; for the clip (the step-10 estimate: the run stops after step 10) and the decoded step-9 estimate.
Writes $E3M_RESULTS/analysis/e3i_results.json and $E3M_RESULTS/figures/e3i_strip.jpg.
"""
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

CASES = {"kept": ("People_Blogs_4AEMa_Zt4_4_0000007_obj_0000", "64-80"),
         "lost": ("Film_Animation_vwTFMeeFads_0000017_obj_0003", "60-80")}
CONDS = ["free", "inject10", "inject10_rotonly"]
STEPS = [9]                     # video.mp4 is the step-10 estimate (stop_after 10); step 9 decoded beside it
LATE = range(20, 81)
G = TokenGrid()
TRACKER = Path(__file__).resolve().parents[2] / "2026-10-29_e3k-cut-e3s-screen" / "scripts" / "track_output_object.py"


def psnr(a, b, sel):
    if not sel.any():
        return float("nan")
    mse = np.mean((a[sel].astype(float) - b[sel].astype(float)) ** 2)
    return float(10 * np.log10(255.0 ** 2 / max(mse, 1e-9)))


def tracked(name, cond, uid):
    f = _paths.MASKS / f"{name}.npz"
    if not f.exists():
        subprocess.run([sys.executable, str(TRACKER), name, "--run", f"E3I/{cond}", "--uid", uid, "--subset", "static",
                        "--seed", "0"], check=True, stdout=subprocess.DEVNULL)
    z = np.load(f)
    masks = np.unpackbits(z["masks"])[: int(np.prod(z["shape"]))].reshape(z["shape"]).astype(bool)
    return masks[[4 * k for k in range(G.f)]]


def main() -> int:
    res, sheet = {}, []
    for role, (uid, hidden) in CASES.items():
        d = _paths.MEDIA / "static" / uid
        ref = m.input_rgb(d / "reference.mp4")
        known = np.load(d / "e3i_mask.npz")["known"]
        refm = load_mask(str(d / "reference_mask.npz"), G)[[4 * k for k in range(G.f)]] > 0
        hid = latent_frames_from_video_frames(parse_frame_ranges(hidden), G)
        rows = [("reference", ref)]
        for c in CONDS:
            clip = _paths.RESULTS / "outputs" / "E3I" / c / f"{uid}_s0"
            final = m.clip_frames(clip / "video.mp4")
            r = {"psnrKnownLate": float(np.nanmean([psnr(final[f], ref[f], known[f]) for f in LATE])),
                 "psnrUnknownLate": float(np.nanmean([psnr(final[f], ref[f], ~known[f]) for f in LATE]))}
            for s in STEPS:
                p = clip / f"tweedie_s{s:02d}.mp4"
                if p.exists():
                    tw = m.clip_frames(p)
                    r[f"psnrKnownLate_s{s}"] = float(np.nanmean([psnr(tw[f], ref[f], known[f]) for f in LATE]))
            tr = tracked(f"e3i_{c}_{role}", c, uid)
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
                  + " ".join(f"s{s} {r.get(f'psnrKnownLate_s{s}', float('nan')):5.1f}" for s in STEPS))
        for c in ("inject10", "inject10_rotonly"):
            delta = res[f"{role}/{c}"]["psnrKnownLate"] - res[f"{role}/free"]["psnrKnownLate"]
            res[f"{role}/{c}"].update({"deltaKnownVsFree": delta,
                                       "reading": "kept" if delta >= 3 else "snapped back" if delta <= 1 else "partly kept"})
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
    (_paths.ANALYSIS / "e3i_results.json").write_text(json.dumps(res, indent=1, default=float))
    _paths.FIGURES.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(_paths.FIGURES / "e3i_strip.jpg"), cv2.cvtColor(np.concatenate(sheet, 0), cv2.COLOR_RGB2BGR),
                [cv2.IMWRITE_JPEG_QUALITY, 84])
    print("wrote", _paths.ANALYSIS / "e3i_results.json", "and", _paths.FIGURES / "e3i_strip.jpg")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
