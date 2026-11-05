"""Track the object through a generated video with SAM2, prompted by the input's object mask at frame 0 (the output's
frame 0 copies the input's frame 0). Tracks one video frame per latent frame (0, 4, ..., 80) to fit in this machine's
memory; the token grid then uses that one frame per latent frame (the requested-view grid takes the union of four).
Saves the masks and the token grid, and prints how the tracked object compares with where the requested view has it.

    python track_output_object.py <case: kept|lost|Ll9U|YMZw|lost_boost1|lost_boost2>

The four cases are read from the E3R run (byte-identical to the E3M / E3S clips); the E3B boosted clips from their run.
"""
import os
import sys
import tempfile
import time

import _paths  # noqa: E402  (puts the repository on sys.path; locations come from the environment)
import imageio.v2 as imageio
import numpy as np
import torch
from sam2.build_sam import build_sam2_video_predictor  # noqa: E402

from vmem.analysis.e3m import Clip  # noqa: E402
from vmem.data.inputs import load_mask  # noqa: E402
from vmem.data.tokens import TokenGrid, mask_to_token_grid  # noqa: E402

LOST = "Film_Animation_vwTFMeeFads_0000017_obj_0003"
CASES = {"kept": ("static", "People_Blogs_4AEMa_Zt4_4_0000007_obj_0000", "E3R/baseline"),
         "lost": ("static", LOST, "E3R/baseline"),
         "Ll9U": ("dynamic", "Entertainment_Ll9U_MyJ-fw_0000007_obj_0002", "E3R/baseline"),
         "YMZw": ("dynamic", "Howto_Style_YMZwrwxbEsA_0000002_obj_0001", "E3R/baseline"),
         "lost_boost1": ("static", LOST, "E3B/boost_b1_t3.5"),          # E3B test 1
         "lost_boost2": ("static", LOST, "E3B/localize_b23_t7")}        # E3B test 2
CKPT = os.environ["SAM2_CHECKPOINT"]           # e.g. sam2.1_hiera_small.pt
CFG = "configs/sam2.1/sam2.1_hiera_s.yaml"
G = TokenGrid()
name = sys.argv[1]
subset, uid, run = CASES[name]
OUT = str(_paths.RESULTS / "outputs" / run) + "/"
MEDIA = str(_paths.MEDIA / subset) + "/"
dest = _paths.MASKS
dest.mkdir(parents=True, exist_ok=True)

reader = imageio.get_reader(OUT + uid + "_s0/video.mp4")
every = [np.asarray(f) for f in reader]; reader.close()
picked = [0] + [4 * t for t in range(1, G.f)]                            # one video frame per latent frame
frames = [every[i] for i in picked]
assert frames[0].shape[:2] == (G.height, G.width), frames[0].shape
prompt = load_mask(MEDIA + uid + "/source_mask.npz", G)[0]          # input object at frame 0, model resolution
torch.set_num_threads(8)
predictor = build_sam2_video_predictor(CFG, CKPT, device="cpu")
t0 = time.time()
with tempfile.TemporaryDirectory() as tmp, torch.inference_mode():
    for i, f in enumerate(frames):
        imageio.imwrite(f"{tmp}/{i:05d}.jpg", f, quality=95)
    state = predictor.init_state(video_path=tmp, offload_video_to_cpu=True, offload_state_to_cpu=True)
    predictor.add_new_mask(state, frame_idx=0, obj_id=1, mask=prompt)
    masks = np.zeros((len(every), G.height, G.width), bool)
    for idx, _, logits in predictor.propagate_in_video(state):
        masks[picked[idx]] = (logits[0, 0] > 0).cpu().numpy()
print(f"{name}: tracked {len(frames)} frames in {(time.time() - t0) / 60:.1f} min")
grid = mask_to_token_grid(masks, G)                                   # (21, 30, 52)
np.savez_compressed(dest / f"{name}.npz", masks=np.packbits(masks, axis=None), shape=np.array(masks.shape), grid=grid,
                    tracked_video_frames=np.array(picked))

c = Clip.load(OUT + uid + "_s0")
req, _ = c.object_grids()
print(" latent | tracked object tokens | requested-view object tokens | overlap (IoU) | centre shift (tokens)")
yy, xx = np.mgrid[0:30, 0:52]
for t in range(21):
    a, b = grid[t], req[t]
    iou = (a & b).sum() / max(1, (a | b).sum())
    shift = (np.hypot(yy[a].mean() - yy[b].mean(), xx[a].mean() - xx[b].mean()) if a.any() and b.any() else float("nan"))
    print(f"   {t:2d}  | {int(a.sum()):4d} | {int(b.sum()):4d} | {iou:4.2f} | {shift:5.1f}" + ("   <- hidden" if t in c.hidden else ""))
