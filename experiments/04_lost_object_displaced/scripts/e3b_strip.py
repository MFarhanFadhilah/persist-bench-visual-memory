"""A frame strip of the lost case: baseline, test 1, test 2 at selected latent frames, plus per-frame PSNR against
the baseline (the evidence that the boosted clips differ in pixels even where the tracked placement does not).
Writes site/ledger/e3b_strip.jpg and analysis/e3b_psnr.json."""
import json

import _paths  # noqa: E402  (puts the repository on sys.path; locations come from the environment)
import imageio.v2 as imageio
import numpy as np

LOST = "Film_Animation_vwTFMeeFads_0000017_obj_0003_s0"
CLIPS = {"baseline": "E3R/baseline", "test 1": "E3B/boost_b1_t3.5", "test 2": "E3B/localize_b23_t7"}
FRAMES = (0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20)


def frames(p):
    r = imageio.get_reader(p)
    out = np.stack([np.asarray(f) for f in r])
    r.close()
    return out


vids = {k: frames(_paths.RESULTS / "outputs" / v / LOST / "video.mp4") for k, v in CLIPS.items()}
rows = []
for v in vids.values():
    rows.append(np.concatenate([v[min(4 * f, 80)][::2, ::2] for f in FRAMES], 1))     # half-size thumbnails
strip = np.concatenate(rows, 0)
(_paths.SITE / "ledger").mkdir(parents=True, exist_ok=True)
imageio.imwrite(_paths.SITE / "ledger" / "e3b_strip.jpg", strip, quality=82)
psnr = {}
base = vids["baseline"].astype(np.float32)
for name in ("test 1", "test 2"):
    x = vids[name].astype(np.float32)
    per = []
    for f in range(21):
        m = ((base[min(4 * f, 80)] - x[min(4 * f, 80)]) ** 2).mean()
        per.append(99.0 if m == 0 else float(10 * np.log10(255 ** 2 / m)))
    psnr[name] = per
json.dump({"frames": list(FRAMES), "psnr": psnr}, open(_paths.ANALYSIS / "e3b_psnr.json", "w"))
print("strip", strip.shape, "psnr test1/test2 at frames 2,6,10:", [round(psnr["test 1"][f], 1) for f in (2, 6, 10)], [round(psnr["test 2"][f], 1) for f in (2, 6, 10)])
