"""Track the object through any generated clip with SAM2, prompted by the input's object mask at frame 0 (the output's
frame 0 copies the input's). One video frame per latent frame (0, 4, ..., 80), which fits an 8 GB laptop; the token
grid then uses that one frame per latent frame.

    python experiments/jiwon/2026-10-29_e3k-cut-e3s-screen/scripts/track_clip.py --clip <folder with video.mp4> --media <subset>/<uid> --out <name>

Writes $E3M_RESULTS/output_masks/<name>.npz (masks, shape, token grid, tracked video frames) and prints the tracked
area per latent frame next to the requested-view and input object areas. Needs SAM2_CHECKPOINT.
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
from sam2.build_sam import build_sam2_video_predictor

from vmem.data.inputs import load_mask
from vmem.data.tokens import TokenGrid, mask_to_token_grid

CFG = "configs/sam2.1/sam2.1_hiera_s.yaml"
G = TokenGrid()


def track(video: str, prompt: np.ndarray) -> tuple[np.ndarray, list[int]]:
    """(81, H, W) masks with only the tracked frames filled, and the tracked video frames."""
    reader = imageio.get_reader(video)
    every = [np.asarray(f) for f in reader]
    reader.close()
    picked = [0] + [4 * t for t in range(1, G.f)]
    predictor = build_sam2_video_predictor(CFG, os.environ["SAM2_CHECKPOINT"], device="cpu")
    masks = np.zeros((len(every), G.height, G.width), bool)
    with tempfile.TemporaryDirectory() as tmp, torch.inference_mode():
        for i, f in enumerate(picked):
            imageio.imwrite(f"{tmp}/{i:05d}.jpg", every[f], quality=95)
        state = predictor.init_state(video_path=tmp, offload_video_to_cpu=True, offload_state_to_cpu=True)
        predictor.add_new_mask(state, frame_idx=0, obj_id=1, mask=prompt)
        for idx, _, logits in predictor.propagate_in_video(state):
            masks[picked[idx]] = (logits[0, 0] > 0).cpu().numpy()
    return masks, picked


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clip", required=True, help="folder holding the generated video.mp4")
    ap.add_argument("--media", required=True, help="<subset>/<uid> under $E3M_MEDIA")
    ap.add_argument("--out", required=True, help="name of the mask file under $E3M_RESULTS/output_masks/")
    a = ap.parse_args(argv)
    torch.set_num_threads(8)
    media = _paths.MEDIA / a.media
    t0 = time.time()
    masks, picked = track(os.path.join(a.clip, "video.mp4"), load_mask(str(media / "source_mask.npz"), G)[0])
    grid = mask_to_token_grid(masks, G)
    _paths.MASKS.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(_paths.MASKS / f"{a.out}.npz", masks=np.packbits(masks, axis=None), shape=np.array(masks.shape),
                        grid=grid, tracked_video_frames=np.array(picked))
    req = mask_to_token_grid(load_mask(str(media / "reference_mask.npz"), G), G)
    inp = mask_to_token_grid(load_mask(str(media / "source_mask.npz"), G), G)
    print(f"{a.out}: tracked in {(time.time() - t0) / 60:.1f} min")
    print(" latent | tracked tokens | requested-view tokens | input tokens | IoU with requested")
    for t in range(G.f):
        iou = (grid[t] & req[t]).sum() / max(1, (grid[t] | req[t]).sum())
        print(f"   {t:2d}   | {int(grid[t].sum()):4d} | {int(req[t].sum()):4d} | {int(inp[t].sum()):4d} | {iou:4.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
