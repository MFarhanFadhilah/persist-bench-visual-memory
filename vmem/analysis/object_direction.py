"""The object as a direction in the residual stream: is it still there after the object leaves the input view?

    python -m vmem.analysis.object_direction --clip <clip folder> --out <folder>

A clip folder is ``<persist_root>/outputs/E3M/baseline/<uid>_s<seed>/`` as ``vmem.experiments.run`` wrote it with
``hooks.attention_log.states`` on (``configs/e3_maps.yaml``). Only ``logs.npz`` and ``attn_groups_residual.npy``
are read: the group mean of the residual stream after every block, at the logged steps (``(steps, blocks, G,
width)``, see :mod:`vmem.models.attention_groups`). Groups are (video, latent frame, kind) with video 0 the
generated one and 1 the input, kind object / near ring / background (:mod:`vmem.analysis.e3m`).

At each step s and block b (``docs/object_direction/``):

* **Object direction** ``u = mean(input object) - mean(input background)``, size-weighted over the input frames
  that show the object (:func:`direction`). Only the input video is used.
* **Strength** of ``u`` in a generated frame t, ``pi_t = (x[gen object, t] - x[gen background, t]) . u / |u|^2``:
  the share of the input's own object-minus-background contrast the generated region carries (:func:`strength`).
  Reported on the invisible frames (``Clip.hidden``) and, as the within-case control, on the generated frames
  where the input still shows the object (``Clip.generated_visible``); also for the near ring of the invisible
  frames (its contrast to the background, along the same ``u``).
* **Concentration**: participation ratio ``(sum u_i^2)^2 / sum u_i^4`` (:func:`participation_ratio`); a random
  isotropic direction in 1536 dimensions gives about 512.
* **Random control**: the same projection on a random unit direction, scaled by ``|u|`` like ``pi``.
* **Over denoising** (:func:`over_denoising`): directions fixed at one reference step, cosine with the generated
  contrast at every logged step, averaged over a block range; for the object direction and for a near-ring
  direction built the same way from the input's near ring, against a band of random directions.

Everything is descriptive: group means treat a group's tokens as exchangeable, and the generated-side masks come
from the reference view, which is fine for observing and not allowed for an ablation (AGENTS.md rule 12).
"""
from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from vmem.analysis.e3m import BACKGROUND, NEAR, OBJECT, Clip

GENERATED, INPUT = 0, 1
LATENT_GRID = (30, 52)          # latent tokens of an 832 x 480 frame (16 px per token)


def _mean(x: np.ndarray, clip: Clip, groups: list[int]) -> np.ndarray:
    """Size-weighted mean of the group means ``x[groups]`` (G, width) -> (width,)."""
    w = clip.sizes[groups].astype(np.float64)
    return (np.asarray(x[groups], np.float64) * w[:, None]).sum(0) / w.sum()


def direction(x: np.ndarray, clip: Clip, kind: int = OBJECT) -> np.ndarray:
    """Input ``kind`` minus input background over the input frames that show the object. ``x``: (G, width)."""
    frames = clip.input_visible
    return _mean(x, clip, clip.groups(INPUT, frames, kind)) - _mean(x, clip, clip.groups(INPUT, frames, BACKGROUND))


def contrasts(x: np.ndarray, clip: Clip, frames: Sequence[int], kind: int = OBJECT) -> np.ndarray:
    """Per generated frame, ``x[kind] - x[background]``, (n, width); frames with an empty group are skipped."""
    rows = [np.asarray(x[clip.gid(GENERATED, t, kind)], np.float64) - np.asarray(x[clip.gid(GENERATED, t, BACKGROUND)],
                                                                                   np.float64)
            for t in frames if clip.sizes[clip.gid(GENERATED, t, kind)] > 0
            and clip.sizes[clip.gid(GENERATED, t, BACKGROUND)] > 0]
    return np.array(rows).reshape(len(rows), x.shape[-1])


def strength(x: np.ndarray, clip: Clip, u: np.ndarray, frames: Sequence[int], kind: int = OBJECT) -> float:
    """Mean over ``frames`` of the share of the input's contrast carried along ``u``; NaN if no frame qualifies."""
    c = contrasts(x, clip, frames, kind)
    return float(np.mean(c @ u) / (u @ u)) if len(c) else float("nan")


def participation_ratio(u: np.ndarray) -> float:
    u2 = np.asarray(u, np.float64) ** 2
    return float(u2.sum() ** 2 / (u2 ** 2).sum())


def top_share(u: np.ndarray, k: int = 10) -> float:
    """Share of ``|u|^2`` held by its ``k`` largest channels; about k / width for a random direction."""
    u2 = np.sort(np.asarray(u, np.float64) ** 2)[::-1]
    return float(u2[:k].sum() / u2.sum())


def by_block(residual: np.ndarray, clip: Clip, steps: Sequence[int], blocks: Sequence[int],
             seed: int = 0) -> pd.DataFrame:
    """One row per (step, block): strengths, the random control and the concentration of ``u``."""
    rng = np.random.default_rng(seed)
    rows = []
    for i, step in enumerate(steps):
        for j, block in enumerate(blocks):
            x = np.asarray(residual[i, j], np.float64)
            u = direction(x, clip)
            r = rng.standard_normal(u.shape)
            r *= np.linalg.norm(u) / np.linalg.norm(r)       # a random direction with u's norm
            rows.append({"step": step, "block": block,
                         "hidden_object": strength(x, clip, u, clip.hidden),
                         "visible_object": strength(x, clip, u, clip.generated_visible),
                         "hidden_near": strength(x, clip, u, clip.hidden, NEAR),
                         "random": strength(x, clip, r, clip.hidden),
                         "participation_ratio": participation_ratio(u),
                         "top10_share": top_share(u),
                         "norm": float(np.linalg.norm(u))})
    return pd.DataFrame(rows)


def _cosines(c: np.ndarray, u: np.ndarray) -> np.ndarray:
    """Cosine of every row of ``c`` with every column of ``u`` (width, k) -> (n, k)."""
    return (c @ u) / (np.linalg.norm(c, axis=1, keepdims=True) * np.linalg.norm(u, axis=0, keepdims=True))


def over_denoising(residual: np.ndarray, clip: Clip, steps: Sequence[int], blocks: Sequence[int],
                   ref_step: int = 10, block_range: Sequence[int] = range(10, 30), n_random: int = 5000,
                   seed: int = 0) -> pd.DataFrame:
    """Directions fixed at ``ref_step``; per step, the cosine of the generated object-minus-background contrast,
    averaged over the frames, with them, then averaged over ``block_range``.

    Rows: step x frames ("hidden", "visible") x direction ("object", "near", and the random band "random_p05",
    "random_p50", "random_p95")."""
    ref = list(steps).index(ref_step)
    cols = [j for j, b in enumerate(blocks) if b in set(block_range)]
    rng = np.random.default_rng(seed)
    width = residual.shape[-1]
    rand = rng.standard_normal((width, n_random))
    fixed = {}
    for j in cols:
        x = np.asarray(residual[ref, j], np.float64)
        fixed[j] = np.stack([direction(x, clip), direction(x, clip, NEAR)], axis=1)      # (width, 2)
    rows = []
    for i, step in enumerate(steps):
        acc = {"hidden": [], "visible": []}
        for j in cols:
            x = np.asarray(residual[i, j], np.float64)
            for name, frames in (("hidden", clip.hidden), ("visible", clip.generated_visible)):
                c = contrasts(x, clip, frames).mean(0, keepdims=True)     # the frames' mean contrast
                acc[name].append(np.concatenate([_cosines(c, fixed[j]), _cosines(c, rand)], axis=1).mean(0))
        for name, a in acc.items():
            m = np.mean(a, axis=0)                        # (2 + n_random,)
            q = np.percentile(m[2:], [5, 50, 95])
            for d, v in zip(("object", "near", "random_p05", "random_p50", "random_p95"), (m[0], m[1], *q)):
                rows.append({"step": step, "frames": name, "direction": d, "cosine": float(v)})
    return pd.DataFrame(rows)


def figures(blocks_df: pd.DataFrame, denoise: pd.DataFrame, out: Path, step: int = 10) -> list[Path]:
    """The three figures of docs/object_direction/ (needs matplotlib)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    colours = {"hidden_object": "#2a78d6", "visible_object": "#1baf7a", "hidden_near": "#eda100", "random": "#9aa1a9"}
    labels = {"hidden_object": "invisible frames, object", "visible_object": "visible frames, object",
              "hidden_near": "invisible frames, near ring", "random": "random direction"}
    paths = []

    d = blocks_df[blocks_df.step == step]
    fig, ax = plt.subplots(figsize=(7, 3.4))
    for k, col in colours.items():
        ax.plot(d.block, d[k], "-" if k == "random" else "-o", ms=3, c=col, label=labels[k])
    ax.axhline(0, c="#c3c7cc", lw=0.8)
    ax.set(xlabel="block", ylabel=r"$\pi$ (share of the input's contrast)",
           title=f"Object direction in the generated video, step {step}")
    ax.legend(frameon=False, fontsize=8, ncol=2)
    fig.tight_layout()
    paths.append(out / "fig1_object_direction_by_block.png")
    fig.savefig(paths[-1], dpi=200)

    fig, ax = plt.subplots(figsize=(7, 3))
    for s in sorted(blocks_df.step.unique()):
        if s in (0, 10, 30):
            e = blocks_df[blocks_df.step == s]
            ax.plot(e.block, e.participation_ratio, "-o", ms=3, label=f"step {s}")
    width = 1536
    ax.axhline(width / 3, c="#9aa1a9", ls="--", lw=1)
    ax.text(blocks_df.block.max(), width / 3 * 1.1, f"random ≈ {width // 3}", ha="right", fontsize=8, color="#737a83")
    ax.set_yscale("log")
    ax.set(xlabel="block", ylabel="effective channels (PR)", title=f"How many of {width} channels hold the direction")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    paths.append(out / "fig2_participation_ratio.png")
    fig.savefig(paths[-1], dpi=200)

    fig, ax = plt.subplots(figsize=(7, 3))
    st = sorted(denoise.step.unique())
    x = range(len(st))

    def series(frames: str, direction_: str) -> list[float]:
        e = denoise[(denoise.frames == frames) & (denoise.direction == direction_)].set_index("step")
        return [e.cosine[s] for s in st]

    ax.fill_between(x, series("hidden", "random_p05"), series("hidden", "random_p95"), color="#9aa1a9", alpha=0.3,
                    label="random directions, 5–95%")
    ax.plot(x, series("hidden", "object"), "-o", ms=3, c="#2a78d6", label="object direction, invisible frames")
    ax.plot(x, series("visible", "object"), "--o", ms=3, c="#2a78d6", alpha=0.6,
            label="object direction, visible frames")
    ax.plot(x, series("hidden", "near"), "-o", ms=3, c="#eda100", label="near-ring direction, invisible frames")
    ax.set_xticks(list(x))
    ax.set_xticklabels(st)
    ax.set(xlabel="denoising step", ylabel="cosine (mean over blocks)",
           title="Over denoising, directions fixed at one step")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    paths.append(out / "fig3_denoising.png")
    fig.savefig(paths[-1], dpi=200)
    plt.close("all")
    return paths


def analyse(clip: Clip, out: Path, ref_step: int = 10, plots: bool = True) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    residual = clip.array("residual")
    steps = clip.steps["states"]
    blocks = clip.blocks.get("states", list(range(residual.shape[1])))
    blocks_df = by_block(residual, clip, steps, blocks)
    denoise = over_denoising(residual, clip, steps, blocks, ref_step=ref_step)
    blocks_df.to_csv(out / "object_direction_by_block.csv", index=False)
    denoise.to_csv(out / "object_direction_over_denoising.csv", index=False)
    ref = blocks_df[blocks_df.step == ref_step].set_index("block")
    summary = {"uid": clip.path.name, "hidden": clip.hidden, "generated_visible": clip.generated_visible,
               "ref_step": ref_step,
               "peak_block": int(ref.hidden_object.idxmax()), "peak": float(ref.hidden_object.max()),
               "near_peak_block": int(ref.hidden_near.idxmax()), "near_peak": float(ref.hidden_near.max()),
               "random_max_abs_ref_step": float(ref.random.abs().max()),
               "random_max_abs": float(blocks_df.random.abs().max()),
               "participation_ratio_range": [float(blocks_df.participation_ratio.min()),
                                             float(blocks_df.participation_ratio.max())]}
    if plots:
        summary["figures"] = [p.name for p in figures(blocks_df, denoise, out, step=ref_step)]
    (out / "object_direction_summary.json").write_text(json.dumps(summary, indent=1))
    return summary


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clip", required=True, type=Path, help="clip folder with logs.npz and attn_groups_residual.npy")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--ref-step", type=int, default=10, help="step the figures and the fixed directions use")
    ap.add_argument("--no-plots", action="store_true", help="tables only (no matplotlib needed)")
    a = ap.parse_args(argv)
    clip = Clip.load(a.clip, grid=LATENT_GRID)
    print(json.dumps(analyse(clip, a.out, ref_step=a.ref_step, plots=not a.no_plots), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
