"""E3I amendment 9b eye check: input / reference / baseline / rotonly_full / inject10_rotonly_full, side by side.

    E3M_RESULTS=~/e3m_results E3M_MEDIA=~/e3m_media python e3i_control_sheet.py <uid> <out.jpg> 16,24,32,40,48
"""
import json
import sys
from pathlib import Path

import _paths  # noqa: E402  (puts the repository on sys.path; locations come from the environment)
import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "2026-11-19_offset-cameras" / "scripts"))
import e3o_measure as m  # noqa: E402

RUNS = [("baseline", "E3M/baseline"), ("rotonly_full", "E3I/rotonly_full"),
        ("inject10_rotonly_full", "E3I/inject10_rotonly_full")]


def main(argv=None) -> int:
    uid, out, frames = argv if argv is not None else sys.argv[1:4]
    d = _paths.MEDIA / "static" / uid
    meta = json.loads((_paths.RESULTS / "outputs" / RUNS[1][1] / f"{uid}_s0" / "meta.json").read_text())
    rows = [("input", m.input_rgb(d / Path(meta["case"]["source_video"]).name)),
            ("reference", m.input_rgb(d / "reference.mp4"))]
    rows += [(c, m.clip_frames(_paths.RESULTS / "outputs" / run / f"{uid}_s0" / "video.mp4")) for c, run in RUNS]
    sheet = []
    for label, video in rows:
        tiles = []
        for f in (int(x) for x in frames.split(",")):
            im = cv2.resize(video[f], (416, 240))
            for th, col in ((4, (0, 0, 0)), (1, (255, 255, 0))):
                cv2.putText(im, f"{label} f{f}", (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, th)
            tiles.append(im)
        sheet.append(np.concatenate(tiles, 1))
    cv2.imwrite(out, cv2.cvtColor(np.concatenate(sheet, 0), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 85])
    print("wrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
