"""E3I readout (prereg/E3I.md): does the injected layout survive the free steps?

    python e3i_results.py

Per clip, against its target (the input reprojected to the requested camera; only where the target is known):
PSNR per video frame of the finished clip (video.mp4) and of the decoded clean-video estimates at steps 9, 10, 15 and
25 (tweedie_sNN.mp4). Primary: the finished clip's mean PSNR over video frames 20-80 (after the shift has ramped in).
Writes $E3M_RESULTS/analysis/e3i_results.json and $E3M_RESULTS/figures/e3i_strip.jpg (rows: target with holes greyed,
then each condition; columns: video frames 0, 20, 40, 60, 80; the holes' edge outlined).
"""
import json

import _paths  # noqa: E402  (puts the repository on sys.path; locations come from the environment)
import cv2
import imageio.v2 as imageio
import numpy as np

SCENES = {"near": "Autos_Vehicles_w4-_aKB8W7s_0000001_obj_0001", "far": "Film_Animation_vwTFMeeFads_0000017_obj_0003"}
CONDS = ["free", "inject10", "inject10_inputcam"]
STEPS = [9, 10, 15, 25]
LATE = range(20, 81)
NAME = "e3i_side1"


def frames_of(path):
    r = imageio.get_reader(str(path))
    out = np.stack([np.asarray(f) for f in r])
    r.close()
    return out


def psnr(a, b, known):
    if not known.any():
        return float("nan")
    mse = np.mean((a[known].astype(float) - b[known].astype(float)) ** 2)
    return float(10 * np.log10(255.0 ** 2 / max(mse, 1e-9)))


def main() -> int:
    res, sheet = {}, []
    for role, uid in SCENES.items():
        d = _paths.MEDIA / "static" / uid
        target = frames_of(d / f"{NAME}_target.mp4")
        known = np.load(d / f"{NAME}_mask.npz")["known"]
        rows = []
        grey = target.copy()
        for f in range(len(grey)):
            grey[f][~known[f]] = (0.4 * grey[f][~known[f]] + 0.6 * 128).astype(np.uint8)
        rows.append(("target", grey))
        for c in CONDS:
            clip = _paths.RESULTS / "outputs" / "E3I" / c / f"{uid}_s0"
            final = frames_of(clip / "video.mp4")
            per = [psnr(final[f], target[f], known[f]) for f in range(len(final))]
            r = {"psnrPerFrame": per, "psnrLate": float(np.nanmean([per[f] for f in LATE]))}
            for s in STEPS:
                p = clip / f"tweedie_s{s:02d}.mp4"
                if p.exists():
                    tw = frames_of(p)
                    r[f"psnrLate_s{s}"] = float(np.nanmean([psnr(tw[f], target[f], known[f]) for f in LATE]))
            res[f"{role}/{c}"] = r
            rows.append((c, final))
            print(f"{role:<5} {c:<18} PSNR vs target, frames 20-80: final {r['psnrLate']:5.1f} dB | "
                  + " ".join(f"s{s} {r.get(f'psnrLate_s{s}', float('nan')):5.1f}" for s in STEPS))
        for c in ("inject10", "inject10_inputcam"):
            delta = res[f"{role}/{c}"]["psnrLate"] - res[f"{role}/free"]["psnrLate"]
            reading = "kept" if delta >= 3 else "snapped back" if delta <= 1 else "partly kept"
            res[f"{role}/{c}"].update({"deltaVsFree": delta, "reading": reading})
            print(f"{role:<5} {c:<18} minus free: {delta:+.1f} dB -> {reading}")
        for label, video in rows:
            tiles = []
            for f in (0, 20, 40, 60, 80):
                im = video[f].copy()
                edge = cv2.morphologyEx(known[f].astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0
                im[edge] = (255, 255, 0)
                for th, col in ((5, (0, 0, 0)), (2, (255, 255, 0))):
                    cv2.putText(im, f"{role} {label} f{f}", (10, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.9, col, th)
                tiles.append(cv2.resize(im, (320, 185)))
            sheet.append(np.concatenate(tiles, 1))
    (_paths.ANALYSIS / "e3i_results.json").write_text(json.dumps(res, indent=1))
    _paths.FIGURES.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(_paths.FIGURES / "e3i_strip.jpg"), cv2.cvtColor(np.concatenate(sheet, 0), cv2.COLOR_RGB2BGR),
                [cv2.IMWRITE_JPEG_QUALITY, 84])
    print("wrote", _paths.ANALYSIS / "e3i_results.json", "and", _paths.FIGURES / "e3i_strip.jpg")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
