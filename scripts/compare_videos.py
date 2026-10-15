"""Compare two videos frame by frame (wrapper check, weekly drift check).

    python scripts/compare_videos.py A.mp4 B.mp4

Prints mean / max absolute pixel difference and PSNR. Identical settings on
the same GPU and library versions should give (near-)identical frames; mp4
re-encoding alone leaves a small non-zero difference.
"""
import sys

import imageio
import numpy as np


def frames(path):
    r = imageio.get_reader(path)
    try:
        return np.stack([f for f in r]).astype(np.float32)
    finally:
        r.close()


def main(a, b):
    A, B = frames(a), frames(b)
    if A.shape != B.shape:
        print(f"shape mismatch: {A.shape} vs {B.shape}")
        return 1
    d = np.abs(A - B)
    mse = (d ** 2).mean()
    psnr = float("inf") if mse == 0 else 10 * np.log10(255 ** 2 / mse)
    print(f"frames={len(A)} mean_abs={d.mean():.3f} max_abs={d.max():.0f} psnr={psnr:.2f} dB")
    per_frame = d.mean(axis=(1, 2, 3))
    print("worst frames:", np.argsort(per_frame)[-5:][::-1].tolist())
    return 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:3]))
