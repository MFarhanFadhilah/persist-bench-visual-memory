"""fig5_boost_and_suppression: what the blocks 2-3 boost (E3B test 2, `localize_b23_t7`) does, and what comes out.

Top row, one boosted call (block 3, step 0, generated frame 14, conditional pass), on the boosted clip's own logged
key map (logging recomputes the attention from q and k, so it shows what the selection saw, before the boost):
    before    kappa over the frame
    selected  the region the boost raised and the tokens it capped, chosen with the run's own code
              (vmem.models.attention_scale.contiguous_queries_per_frame) and the run's settings (configs/e3b_boost.yaml:
              seeds >= 0.5 x peak and >= 1x, growth >= 0.2 x peak, region mean >= 1x, rest capped at 1x)
    after     kappa after the boost, head-averaged approximation: the run lifts each head separately (one factor per
              region and head, region mean to 7x); here one factor lifts the head-averaged region mean to 7x
Bottom rows: the finished clips without and with the boost at latent frames 12-18, with O_ref and the SAM2 track.

    E3M_RESULTS=~/e3m_results PYTHONPATH=<dir with matplotlib> python .../scripts/boost_figure.py
"""
import json
from pathlib import Path

import _paths  # noqa: F401  (puts the repository on sys.path; locations come from the environment)
import cv2
import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.patheffects as pe  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import ListedColormap, LogNorm  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from report_figures import FIG, INK, LOST, PX, RAMP, UID, F, H, W, read_frames, save  # noqa: E402

from vmem.models.attention_scale import contiguous_queries_per_frame  # noqa: E402

AQUA = "#1baf7a"
BLOCK, STEP, FRAME = 3, 0, 14
TARGET, REST = 7.0, 1.0
BOOST = _paths.RESULTS / "outputs" / "E3B" / "localize_b23_t7" / f"{UID['lost']}_s0"
BASE = _paths.RESULTS / "outputs" / "E3R" / "baseline" / f"{UID['lost']}_s0"
SHOWN = [12, 14, 16, 18]


def selection(kappa: np.ndarray):
    """The run's selection on one call's map (kappa units; every threshold scales with the share, so it cancels)."""
    cand = np.arange(H * W, F * H * W)                                  # generated frames 1-20, as in the run
    chosen, frame, rest = contiguous_queries_per_frame(
        torch.tensor(kappa.reshape(-1)[cand]), cand, H * W, H, W, high=0.5, low=0.2, floor=1.0, rest_above=REST,
        min_mean=1.0)
    lifted = np.zeros(F * H * W, bool)
    capped = np.zeros(F * H * W, bool)
    lifted[chosen.numpy()] = True
    capped[rest.numpy()] = True
    return lifted.reshape(F, H, W), capped.reshape(F, H, W)


def after(kappa: np.ndarray, lifted: np.ndarray, capped: np.ndarray, share: float) -> np.ndarray:
    """Head-averaged approximation of the boosted map for one frame: the region's mass p -> s p / (s p + 1 - p) with one
    s (bisection on log s) so its mean reaches TARGET x share; capped tokens to at most REST x share."""
    p = kappa * share
    out = p.copy()
    region = p[lifted]
    lo, hi = 0.0, np.log(1e6)
    for _ in range(80):
        s = np.exp((lo + hi) / 2)
        if (s * region / (s * region + 1 - region)).mean() < TARGET * share:
            lo = np.log(s)
        else:
            hi = np.log(s)
    s = np.exp(hi)
    out[lifted] = s * region / (s * region + 1 - region)
    out[capped] = np.minimum(p[capped], REST * share)
    return out / share


def read_rgb(video: Path, indices) -> dict[int, np.ndarray]:
    cap, out, i, wanted = cv2.VideoCapture(str(video)), {}, 0, set(int(t) for t in indices)
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i in wanted:
            out[i] = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        i += 1
    cap.release()
    return out


def outline(ax, grid, **kw):
    if grid.any():
        up = np.kron(grid.astype(float), np.ones((PX, PX)))
        cs = ax.contour(np.arange(W * PX) + 0.5, np.arange(H * PX) + 0.5, up, levels=[0.5], **kw)
        return cs
    return None


def clean(ax, title):
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(title, fontsize=7, pad=2)


def main() -> dict:
    with np.load(BOOST / "logs.npz") as z:
        si = list(z["attn_groups_key_maps_steps"]).index(STEP)
        bi = list(z["attn_groups_key_maps_blocks"]).index(BLOCK)
        share = float(z["attn_groups_key_set_sizes"][0]) / (2 * F * H * W)
        token_group = z["attn_groups_token_group"]
    kappa = np.asarray(np.load(BOOST / "attn_groups_key_maps.npy", mmap_mode="r")[si, bi, 0, :F], np.float32)
    lifted, capped = selection(kappa)
    k_after = after(kappa[FRAME], lifted[FRAME], capped[FRAME], share)
    ref = token_group[:F * H * W].reshape(F, H, W) == (np.arange(F)[:, None, None] * 3)

    tracks = {"no boost": np.load(_paths.MASKS / "lost.npz"), "boost at blocks 2–3": np.load(_paths.MASKS / "lost_boost2.npz")}
    videos = {"no boost": BASE / "video.mp4", "boost at blocks 2–3": BOOST / "video.mp4"}
    vf = tracks["no boost"]["tracked_video_frames"]
    frames = {name: read_rgb(videos[name], vf) for name in videos}

    fig = plt.figure(figsize=(6.9, 4.6))
    top = fig.add_gridspec(1, 3, left=0.06, right=0.86, top=0.93, bottom=0.6, wspace=0.05)
    bot = fig.add_gridspec(2, 4, left=0.06, right=0.86, top=0.47, bottom=0.04, wspace=0.05, hspace=0.22)
    norm = LogNorm(0.25, 32)
    gray = read_frames(videos["boost at blocks 2–3"], [vf[FRAME]])[int(vf[FRAME])].astype(np.float32)
    under = 255 - (255 - gray) * 0.5                                    # lightened, so the overlays read
    extent = (0, W * PX, H * PX, 0)

    ax = fig.add_subplot(top[0, 0])
    ax.imshow(under, cmap="gray", vmin=0, vmax=255, extent=extent)
    im = ax.imshow(np.clip(kappa[FRAME], 0.25, 32), cmap=RAMP, norm=norm, alpha=0.75, extent=extent,
                   interpolation="nearest")
    outline(ax, ref[FRAME], colors=[LOST], linewidths=1.3)
    clean(ax, "κ before the boost")
    ax.set_ylabel(f"block {BLOCK}, step {STEP},\nframe {FRAME}", fontsize=7.5)

    ax = fig.add_subplot(top[0, 1])
    ax.imshow(under, cmap="gray", vmin=0, vmax=255, extent=extent)
    sel = np.zeros((H, W))
    sel[capped[FRAME]] = 1
    sel[lifted[FRAME]] = 2
    ax.imshow(np.ma.masked_equal(sel, 0), cmap=ListedColormap([INK, AQUA]), vmin=0.5, vmax=2.5, alpha=0.85,
              extent=extent, interpolation="nearest")
    outline(ax, ref[FRAME], colors=[LOST], linewidths=1.3)
    clean(ax, f"selected: {int(lifted[FRAME].sum())} raised, {int(capped[FRAME].sum())} capped")

    ax = fig.add_subplot(top[0, 2])
    ax.imshow(under, cmap="gray", vmin=0, vmax=255, extent=extent)
    ax.imshow(np.clip(k_after, 0.25, 32), cmap=RAMP, norm=norm, alpha=0.75, extent=extent, interpolation="nearest")
    outline(ax, ref[FRAME], colors=[LOST], linewidths=1.3)
    clean(ax, "κ after (region mean 7, rest ≤ 1)")

    cax = fig.add_axes([0.875, 0.62, 0.012, 0.29])
    cbar = fig.colorbar(im, cax=cax, ticks=[0.25, 1, 4, 16, 32])
    cbar.ax.set_yticklabels(["≤0.25", "1", "4", "16", "32"], fontsize=7)
    cbar.set_label("κ (× uniform)", fontsize=7.5)
    cbar.outline.set_visible(False)
    fig.legend(handles=[Patch(color=AQUA, alpha=0.8, label="raised to mean κ = 7"),
                        Patch(color=INK, alpha=0.85, label="capped at κ = 1")],
               loc="upper left", bbox_to_anchor=(0.865, 0.56), fontsize=7)

    stats = {"frame": FRAME, "raised": int(lifted[FRAME].sum()), "capped": int(capped[FRAME].sum()),
             "raised_mean_before": round(float(kappa[FRAME][lifted[FRAME]].mean()), 2),
             "raised_mean_after": round(float(k_after[lifted[FRAME]].mean()), 2),
             "capped_mean_before": round(float(kappa[FRAME][capped[FRAME]].mean()), 2) if capped[FRAME].any() else None,
             "frames_selected_this_call": [int(f) for f in range(F) if lifted[f].any()], "drawn": {}}
    for name in frames:
        stats["drawn"][name] = {f: int(tracks[name]["grid"][f].sum()) for f in SHOWN}
    outcome_panels(fig, bot, frames, tracks, vf, ref, extent)
    fig.legend(handles=OUTLINES, loc="upper left", bbox_to_anchor=(0.865, 0.45), fontsize=7)
    fig.text(0.06, 0.965, "(a) one boosted call", fontsize=8, ha="left")
    fig.text(0.06, 0.505, "(b) the finished clips", fontsize=8, ha="left")
    save(fig, "fig5_boost_and_suppression")

    # panel (b) alone, full page width but short (the ACM milestone uses this one)
    fig = plt.figure(figsize=(6.9, 2.3))
    gs = fig.add_gridspec(2, 4, left=0.07, right=0.99, top=0.91, bottom=0.12, wspace=0.05, hspace=0.22)
    outcome_panels(fig, gs, frames, tracks, vf, ref, extent)
    fig.legend(handles=OUTLINES, loc="lower center", ncol=2, bbox_to_anchor=(0.53, -0.04), fontsize=7)
    save(fig, "fig5_boost_outcome")
    return stats


OUTLINES = [Line2D([], [], color=LOST, lw=1.3, label="O_ref: where o should be"),
            Line2D([], [], color=INK, lw=1.0, ls="--", label="Ô: the tower the model drew (SAM2)")]


def outcome_panels(fig, gs, frames, tracks, vf, ref, extent) -> None:
    """The finished clips (rows: no boost, boost) at SHOWN, with O_ref, the SAM2 track and its size."""
    for r, name in enumerate(frames):
        grid = tracks[name]["grid"]
        for c, f in enumerate(SHOWN):
            ax = fig.add_subplot(gs[r, c])
            ax.imshow(frames[name][int(vf[f])], extent=extent)
            outline(ax, ref[f], colors=[LOST], linewidths=1.3)
            ax.text(W * PX - 12, H * PX - 12, f"Ô: {int(grid[f].sum())} tokens", fontsize=6.5, ha="right", va="bottom",
                    color=INK, bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.85, "pad": 1.2})
            cs = outline(ax, grid[f], colors=[INK], linewidths=1.0, linestyles="--")
            if cs is not None:
                cs.set_path_effects([pe.Stroke(linewidth=2.2, foreground="white"), pe.Normal()])
            clean(ax, f"frame {f} ({'hidden' if f >= 15 else 'visible in input'})" if r == 0 else "")
            if c == 0:
                ax.set_ylabel(name, fontsize=7.5)


if __name__ == "__main__":
    out = main()
    (FIG / "numbers_fig5.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
