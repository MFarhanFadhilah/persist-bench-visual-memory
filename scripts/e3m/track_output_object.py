"""Track the object through a generated video with SAM2, prompted by the input's object mask at frame 0 (the output's
frame 0 copies the input's frame 0). Tracks one video frame per latent frame (0, 4, ..., 80) to fit in this machine's
memory; the token grid then uses that one frame per latent frame (the requested-view grid takes the union of four).
Saves the masks and the token grid, and prints how the tracked object compares with where the requested view has it.

    python track_output_object.py <case: kept|lost>
    python track_output_object.py kept --clip <clip folder> --name <out name>     # any clip, e.g. an E3U condition

With ``--clip`` the video is that folder's ``video.mp4`` and the masks are saved as ``<name>.npz``. The tracked area
(pixels) is printed per latent frame and summed over the case's hidden and visible latent frames (input-view
``hidden_frames``), which is the primary outcome of prereg/E3K.md and prereg/E3U.md. The requested-view comparison
needs an E3M clip's attention-group logs and is skipped for a clip without them.
"""
import argparse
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
from vmem.data.tokens import (  # noqa: E402
    TokenGrid,
    latent_frames_from_video_frames,
    mask_to_token_grid,
    parse_frame_ranges,
)

OUT = str(_paths.OUT) + "/"
MEDIA = str(_paths.MEDIA / "static") + "/"
CASES = {"kept": "People_Blogs_4AEMa_Zt4_4_0000007_obj_0000", "lost": "Film_Animation_vwTFMeeFads_0000017_obj_0003"}
HIDDEN = {"kept": "64-80", "lost": "60-80"}           # input-view hidden_frames, as in data/cases/dev.csv
CKPT = os.environ["SAM2_CHECKPOINT"]           # e.g. sam2.1_hiera_small.pt
CFG = "configs/sam2.1/sam2.1_hiera_s.yaml"
G = TokenGrid()
parser = argparse.ArgumentParser()
parser.add_argument("case", choices=sorted(CASES))
parser.add_argument("--clip", help="clip folder with video.mp4 (default: the E3M baseline clip of the case)")
parser.add_argument("--name", help="name of the saved masks (default: the case)")
parser.add_argument("--visible", default="0-13",
                    help="latent frames summed as 'visible' (default 0-13, the visible frames of prereg/E3K.md)")
args = parser.parse_args()
uid = CASES[args.case]
clip_dir = args.clip or (OUT + uid + "_s0")
name = args.name or args.case
dest = _paths.MASKS
dest.mkdir(parents=True, exist_ok=True)

reader = imageio.get_reader(os.path.join(clip_dir, "video.mp4"))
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

hidden = latent_frames_from_video_frames(parse_frame_ranges(HIDDEN[args.case]), G)
area = masks[picked].reshape(len(picked), -1).sum(1)                   # pixels, one video frame per latent frame
print(" latent | tracked area (px)")
for t in range(G.f):
    print(f"   {t:2d}  | {int(area[t]):7d}" + ("   <- hidden" if t in hidden else ""))
print(f"hidden latent frames {hidden}: summed area {int(area[hidden].sum())} px")
visible = parse_frame_ranges(args.visible)
print(f"visible latent frames {args.visible}: summed area {int(area[visible].sum())} px")
if not os.path.exists(os.path.join(clip_dir, "attn_groups_maps.npy")):
    sys.exit(0)                                                       # no E3M logs: no requested-view comparison

c = Clip.load(clip_dir)
req, _ = c.object_grids()
print(" latent | tracked object tokens | requested-view object tokens | overlap (IoU) | centre shift (tokens)")
yy, xx = np.mgrid[0:30, 0:52]
for t in range(21):
    a, b = grid[t], req[t]
    iou = (a & b).sum() / max(1, (a | b).sum())
    shift = (np.hypot(yy[a].mean() - yy[b].mean(), xx[a].mean() - xx[b].mean()) if a.any() and b.any() else float("nan"))
    print(f"   {t:2d}  | {int(a.sum()):4d} | {int(b.sum()):4d} | {iou:4.2f} | {shift:5.1f}" + ("   <- hidden" if t in c.hidden else ""))
