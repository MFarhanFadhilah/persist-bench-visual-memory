"""One frame strip per E3P clip, for reading placement by eye: video frames 0, 32, 48, 64, 80 of the step-10 preview,
the requested footprint (reference mask) outlined in cyan and the SAM2-tracked tower tinted amber.

The reference mask is used only to read the outcome (AGENTS.md rule 12); nothing here feeds generation.

Inputs: $E3M_RESULTS/analysis/e3p_results.json (e3p_results.py), outputs/E3P/<condition>/<case>_s<seed>/video.mp4,
output_masks/e3p_<condition>_s<seed>.npz (e3p_results.py's tracks), media/static/<case>/{reference,source}.mp4 and
{reference,source}_mask.npz.
Writes: $E3M_RESULTS/figures/e3p_frames/<condition>_s<seed>.jpg, reference.jpg, source.jpg (1620 x 185 px each).
"""
import json

import imageio.v3 as iio
import numpy as np
from _paths import ANALYSIS, FIGURES, MASKS, MEDIA, RESULTS
from PIL import Image

CASE = "Film_Animation_vwTFMeeFads_0000017_obj_0003"
FRAMES = [0, 32, 48, 64, 80]                 # video frames; 60-80 (latent 15-20) are hidden from the input view
TILE = (320, 185)
OUT = FIGURES / "e3p_frames"
FOOTPRINT, TRACK = np.array([80, 220, 255]), np.array([255, 170, 40])


def _outline(m: np.ndarray) -> np.ndarray:
    e = np.zeros_like(m)
    e[1:-1, 1:-1] = m[1:-1, 1:-1] & ~(m[:-2, 1:-1] & m[2:, 1:-1] & m[1:-1, :-2] & m[1:-1, 2:])
    return e | np.roll(e, 1, 0) | np.roll(e, 1, 1) | np.roll(e, -1, 0) | np.roll(e, -1, 1)


def _resize(a: np.ndarray, hw: tuple[int, int], nearest: bool = False) -> np.ndarray:
    return np.asarray(Image.fromarray(a).resize((hw[1], hw[0]), Image.NEAREST if nearest else Image.BILINEAR))


def _tile(frame: np.ndarray, footprint: np.ndarray | None, track: np.ndarray | None) -> Image.Image:
    img = frame.astype(np.float32)
    if track is not None:
        img[track] = img[track] * 0.45 + TRACK * 0.55
    if footprint is not None:
        img[_outline(_resize(footprint, img.shape[:2], nearest=True))] = FOOTPRINT
    return Image.fromarray(img.clip(0, 255).astype(np.uint8)).resize(TILE, Image.LANCZOS)


def _save(tiles: list[Image.Image], name: str) -> None:
    strip = Image.new("RGB", (TILE[0] * len(tiles) + 4 * (len(tiles) - 1), TILE[1]))
    for i, t in enumerate(tiles):
        strip.paste(t, (i * (TILE[0] + 4), 0))
    strip.save(OUT / f"{name}.jpg", quality=82)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    media = MEDIA / "static" / CASE
    ref_mask = np.load(media / "reference_mask.npz")["masks"]
    runs = json.load(open(ANALYSIS / "e3p_results.json"))["runs"]
    for key, r in runs.items():
        video = iio.imread(RESULTS / "outputs" / "E3P" / r["condition"] / f"{CASE}_s{r['seed']}" / "video.mp4")
        z = np.load(MASKS / f"e3p_{key}.npz")
        n = int(np.prod(z["shape"]))
        track = np.unpackbits(z["masks"])[:n].reshape(z["shape"]).astype(bool)
        _save([_tile(video[f], ref_mask[f], track[f]) for f in FRAMES], key)
    ref = iio.imread(media / "reference.mp4")
    ref = np.stack([_resize(x, (480, 832)) for x in ref])
    _save([_tile(ref[f], ref_mask[f], None) for f in FRAMES], "reference")
    src = iio.imread(media / "source.mp4")
    src = np.stack([_resize(x, (480, 832)) for x in src])
    src_mask = np.load(media / "source_mask.npz")["masks"]
    _save([_tile(src[f], None, _resize(src_mask[f], (480, 832), nearest=True)) for f in FRAMES], "source")
    print(f"wrote {len(runs) + 2} strips to {OUT}")


if __name__ == "__main__":
    main()
