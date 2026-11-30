"""E3I amendment 9e: does ReCamMaster always render the input's frame 0 as the clip's frame 0?

Every clip under $E3M_RESULTS/outputs whose case media is under $E3M_MEDIA: PSNR of the clip's frame 0 against the
frame 0 of the video it was given (its record's case.source_video) and against the reference footage's frame 0 (the
requested view), both at the model's 832 x 480 frames; and the angle between the given camera's reference pose
(case.camera_reference) and the requested pose (case.camera) at frame 0.

Decision (prereg/E3I.md 9e): general if, in every clip whose cameras differ by >= 3 deg at frame 0, frame 0 is >= 5 dB
closer to the input's; not general if any such clip is >= 5 dB closer to the reference footage's. Clips under 3 deg
are listed, not counted. E3I's own clips were seen when this was registered (9a); the test is the other experiments.

    E3M_RESULTS=~/e3m_results E3M_MEDIA=~/e3m_media python e3i_frame0.py
Writes $E3M_RESULTS/analysis/e3i_frame0.json.
"""
import json
import sys
from pathlib import Path

import _paths  # noqa: E402  (puts the repository on sys.path; locations come from the environment)
import imageio.v2 as imageio
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "2026-11-19_offset-cameras" / "scripts"))
import e3o_measure as m  # noqa: E402  (input_rgb: a video at the model's frames)

GAP_DEG, MARGIN_DB = 3.0, 5.0


def first_frame(path):
    r = imageio.get_reader(str(path))
    f = np.asarray(r.get_data(0))
    r.close()
    return f


def angle(a, b):
    r = a[:3, :3].T @ b[:3, :3]
    return float(np.degrees(np.arccos(np.clip((np.trace(r) - 1) / 2, -1, 1))))


def main() -> int:
    cache, rows = {}, []
    f0 = lambda p: cache.setdefault(p, m.input_rgb(p)[0])          # noqa: E731
    for clip in sorted((_paths.RESULTS / "outputs").glob("*/*/*_s*")):
        meta_f, video = clip / "meta.json", clip / "video.mp4"
        if not (meta_f.exists() and video.exists()):
            continue
        case = json.loads(meta_f.read_text()).get("case") or {}
        media = _paths.MEDIA / case.get("subset", "static") / case.get("uid", "")
        names = {k: Path(case.get(k) or "").name for k in ("source_video", "camera", "camera_reference")}
        need = [media / names["source_video"], media / "reference.mp4", media / names["camera"]]
        if not all(p.is_file() for p in need):
            continue
        ref_pose = np.load(media / names["camera_reference"])[0] if names["camera_reference"] else np.load(need[2])[0]
        gap = angle(ref_pose, np.load(need[2])[0])
        out0 = first_frame(video)
        rows.append({"clip": str(clip.relative_to(_paths.RESULTS / "outputs")), "experiment": clip.parts[-3],
                     "uid": case["uid"], "given_video": names["source_video"], "gap_deg": gap,
                     "psnr_vs_input": m.psnr(out0, f0(need[0])), "psnr_vs_requested": m.psnr(out0, f0(need[1]))})
    for r in rows:
        r["counted"] = r["gap_deg"] >= GAP_DEG and r["experiment"] != "E3I"
        d = r["psnr_vs_input"] - r["psnr_vs_requested"]
        r["call"] = "input" if d >= MARGIN_DB else "requested" if -d >= MARGIN_DB else "neither"
    counted = [r for r in rows if r["counted"]]
    verdict = ("not general" if any(r["call"] == "requested" for r in counted) else
               "general" if counted and all(r["call"] == "input" for r in counted) else
               "no counted clip" if not counted else "undecided (some clips close to neither)")
    by_case = {}
    for r in rows:
        k = (r["uid"], round(r["gap_deg"], 1))
        by_case.setdefault(k, []).append(r)
    for (uid, gap), rs in sorted(by_case.items(), key=lambda kv: -kv[0][1]):
        di = [r["psnr_vs_input"] - r["psnr_vs_requested"] for r in rs]
        exps = sorted({r["experiment"] for r in rs})
        print(f"{uid[:44]:<44} gap {gap:5.1f} deg | {len(rs):2d} clips ({', '.join(exps)}) | frame 0 closer to the input by "
              f"{min(di):+.1f} to {max(di):+.1f} dB | calls {sorted({r['call'] for r in rs})}"
              + ("" if gap >= GAP_DEG else "  (under 3 deg: listed only)"))
    print(f"counted clips (gap >= {GAP_DEG:.0f} deg, not E3I): {len(counted)} -> {verdict}")
    f = _paths.ANALYSIS / "e3i_frame0.json"
    f.write_text(json.dumps({"verdict": verdict, "counted": len(counted), "rows": rows}, indent=1))
    print("wrote", f)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
