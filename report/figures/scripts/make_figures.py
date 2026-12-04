"""Figures for the final report, rebuilt from the underlying data (CPU only, no new generations).

    fig_downscale_qualitative   the lost dam tower at the requested camera (x1.0) and with the translation
                                downscaled (x0.1794, "ours", boxed), seed 1, step-10 previews (E3P baseline / units),
                                under the input video; O_ref and the SAM 2 track of the output outlined.
    fig_following_by_block      following ratio Phi per block, step 10 (data/following_by_block.json).
    fig_path_quartiles          share of archive cases with hidden permanence >= 0.5, by quartile of requested path
                                length (pooled quartiles), ReCamMaster vs GEN3C (p4/archive_camera_paths_scored.csv).
    fig_projection              how a camera motion moves near and far points on screen (rotation, sideways and forward
                                translation): the three panels of slide 15 of the final presentation.
    fig_rescued                 two balanced-screen failures that downscaling recovers: first frame, then a late frame at
                                x1.0, x0.1794 and the reference view. Frames come from the GIFs on slide 19 of the final
                                presentation (27 frames per clip, read straight from the .pptx).

Inputs come from the environment so the script runs on any machine that holds the results:
    PB_CASE_DIR   prepared case folder of Film_Animation_vwTFMeeFads_0000017_obj_0003
                  (source.mp4, reference.mp4, reference_mask.npz)          default ~/pb_prepared/static/<uid>
    E3M_RESULTS   results root with outputs/E3P and output_masks            default ~/e3m_results
    DECK_PPTX     the final presentation                                  default report/Final Project Presentation.pptx

    python report/figures/scripts/make_figures.py
"""
import json
import os
from pathlib import Path

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

UID = "Film_Animation_vwTFMeeFads_0000017_obj_0003"
SEED = 1
FRAMES = [0, 16, 32, 48, 64, 80]          # video frames; the tower is out of the input view from frame 59
HIDDEN_FROM = 59
H, W = 480, 832                           # model resolution
PANEL = (416, 240)                        # stored panel size (half resolution keeps the PDF small)

FIG = Path(__file__).resolve().parents[1]
CASE = Path(os.environ.get("PB_CASE_DIR", Path.home() / "pb_prepared" / "static" / UID))
RES = Path(os.environ.get("E3M_RESULTS", Path.home() / "e3m_results"))
E3M_ANALYSIS = Path(os.environ.get("E3M_ANALYSIS", Path.home() / "e3m" / "analysis"))

INK, INK2, GRID, BAND = "#0b0b0b", "#52514e", "#e1e0d9", "#f0efec"
BLUE, ORANGE = "#2a78d6", "#eb6834"       # validated pair (dataviz reference palette)
AQUA = "#1baf7a"
OURS, OURS_TEXT = "#1baf7a", "#0d7a52"    # Figure 1's highlight of our row                          # slot 3; with ORANGE passes CVD, low contrast -> direct labels + markers

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 7.5, "axes.labelsize": 7.5, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 300, "figure.facecolor": "white",
    "pdf.fonttype": 42, "ps.fonttype": 42,  # TrueType: ACM rejects Type 3 fonts
})


def read_video(path: Path) -> list[np.ndarray]:
    cap, out = cv2.VideoCapture(str(path)), []
    while True:
        ok, frame = cap.read()
        if not ok:
            return out
        out.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))


def to_model_view(img: np.ndarray) -> np.ndarray:
    """ReCamMaster's input transform: resize to cover 480x832, then centre-crop (vmem/data/inputs.py)."""
    h0, w0 = img.shape[:2]
    s = max(W / w0, H / h0)
    rh, rw = round(h0 * s), round(w0 * s)
    r = cv2.resize(img, (rw, rh), interpolation=cv2.INTER_AREA)
    top, left = int(round((rh - H) / 2)), int(round((rw - W) / 2))
    return r[top:top + H, left:left + W]


def crop_mask(mask: np.ndarray) -> np.ndarray:
    """Same index mapping as vmem.data.tokens.crop_resize_mask, for one (H0, W0) mask."""
    h0, w0 = mask.shape
    s = max(W / w0, H / h0)
    rh, rw = round(h0 * s), round(w0 * s)
    top, left = int(round((rh - H) / 2)), int(round((rw - W) / 2))
    ys = np.clip(((np.arange(H) + top + 0.5) * h0 / rh).astype(int), 0, h0 - 1)
    xs = np.clip(((np.arange(W) + left + 0.5) * w0 / rw).astype(int), 0, w0 - 1)
    return mask[ys][:, xs]


def sam_track(condition: str) -> np.ndarray:
    """SAM 2 track of the generated tower, all 81 video frames (the same files as the appendix figures)."""
    z = np.load(RES / "output_masks" / f"e3p_{condition}_s{SEED}.npz")
    shape = tuple(z["shape"])
    return np.unpackbits(z["masks"])[: np.prod(shape)].reshape(shape).astype(bool)


def iou(a: np.ndarray, b: np.ndarray) -> float:
    u = (a | b).sum()
    return float((a & b).sum() / u) if u else float("nan")


def outline(ax, mask: np.ndarray, color: str, ls: str) -> None:
    if mask.any():
        small = cv2.resize(mask.astype(np.uint8), PANEL, interpolation=cv2.INTER_NEAREST)
        ax.contour(small, levels=[0.5], colors=[color], linewidths=1.0, linestyles=[ls])


def fig_downscale() -> dict:
    src = read_video(CASE / "source.mp4")
    ref_mask = np.load(CASE / "reference_mask.npz")["masks"]
    gen = {c: read_video(RES / "outputs" / "E3P" / c / f"{UID}_s{SEED}" / "video.mp4") for c in ("baseline", "units")}
    track = {c: sam_track(c) for c in gen}

    rows = [("Input\nvideo", src, None),
            ("Requested\ncamera ×1.0", gen["baseline"], "baseline"),
            ("Ours:\ndownscaled\n×0.1794", gen["units"], "units")]
    numbers = {}
    fig, axes = plt.subplots(len(rows), len(FRAMES), figsize=(7.0, 2.35),
                             gridspec_kw={"wspace": 0.03, "hspace": 0.06, "left": 0.115, "right": 0.998,
                                          "top": 0.85, "bottom": 0.12})
    for r, (label, video, cond) in enumerate(rows):
        for c, f in enumerate(FRAMES):
            ax = axes[r, c]
            img = video[f] if video[f].shape[:2] == (H, W) else to_model_view(video[f])
            ax.imshow(cv2.resize(img, PANEL, interpolation=cv2.INTER_AREA), interpolation="none")
            ax.set_xticks([]), ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            o_ref = crop_mask(ref_mask[f])
            if cond is not None:
                outline(ax, o_ref, ORANGE, (0, (3, 1.5)))
            if cond is not None:
                outline(ax, track[cond][f], BLUE, "-")
                v = iou(track[cond][f], o_ref)
                numbers[f"{cond}_iou_f{f}"] = round(v, 2)
                ax.text(0.97, 0.06, f"IoU {v:.2f}", transform=ax.transAxes, ha="right", va="bottom", fontsize=6.5,
                        color=INK, bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none", alpha=0.85))
            if r == 0:
                ax.set_title(f"video frame {f}", fontsize=7, color=INK2, pad=2)
            if c == 0:
                ours = cond == "units"
                ax.text(-0.06, 0.5, label, transform=ax.transAxes, ha="right", va="center", fontsize=7,
                        color=OURS_TEXT if ours else INK, fontweight="bold" if ours else "normal")

    # Highlight our row: a thin green frame fitted around its six frames (green is free here: orange = O_ref,
    # blue = SAM 2 track), with the row label in green.
    p0, p1 = axes[-1, 0].get_position(), axes[-1, -1].get_position()
    pad_x, pad_y = 0.0025, 0.006
    fig.add_artist(plt.Rectangle((p0.x0 - pad_x, p0.y0 - pad_y), p1.x1 - p0.x0 + 2 * pad_x,
                                 p0.y1 - p0.y0 + 2 * pad_y, transform=fig.transFigure, fill=False,
                                 lw=1.6, ec=OURS, joinstyle="miter"))

    # Bracket over the frames in which the tower is no longer in the input view.
    hidden = [c for c, f in enumerate(FRAMES) if f >= HIDDEN_FROM]
    x0 = axes[0, hidden[0]].get_position().x0
    x1 = axes[0, hidden[-1]].get_position().x1
    y = axes[0, 0].get_position().y1 + 0.085
    fig.add_artist(plt.Line2D([x0, x1], [y, y], color=INK2, lw=0.8, transform=fig.transFigure))
    for x in (x0, x1):
        fig.add_artist(plt.Line2D([x, x], [y, y - 0.015], color=INK2, lw=0.8, transform=fig.transFigure))
    fig.text((x0 + x1) / 2, y + 0.01, "tower out of the input view", ha="center", va="bottom", fontsize=7,
             color=INK)

    handles = [plt.Line2D([], [], color=ORANGE, lw=1.0, ls=(0, (3, 1.5)), label="$O_\\mathrm{ref}$: where the tower should be"),
               plt.Line2D([], [], color=BLUE, lw=1.0, label="SAM 2 track of the generated tower")]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.54, -0.01),
               handlelength=2.2, columnspacing=2.0)
    fig.savefig(FIG / "fig_downscale_qualitative.pdf")
    fig.savefig(FIG / "fig_downscale_qualitative.png", dpi=200)
    plt.close(fig)
    return numbers


def fig_following() -> dict:
    d = json.load(open(FIG / "data" / "following_by_block.json"))
    b = np.array(d["blocks"])
    kept, bg, lost = (np.array(d[k]) for k in ("kept_object", "kept_background", "lost_object"))

    fig, ax = plt.subplots(figsize=(3.33, 1.9))
    ax.axhline(1, color=INK2, lw=0.7, ls=":", zorder=1)
    ax.text(1.01, 1.0, "Φ = 1", transform=ax.get_yaxis_transform(), ha="left", va="center", fontsize=6.5, color=INK2)
    ax.plot(b, bg, color=BLUE, lw=1.0, ls=(0, (3, 1.5)), zorder=2)
    ax.plot(b, kept, color=BLUE, lw=1.8, marker="o", ms=2.6, zorder=3)
    ax.plot(b, lost, color=ORANGE, lw=1.8, marker="o", ms=2.6, zorder=3,
            markeredgecolor="white", markeredgewidth=0.4)
    # Legend (identity) plus short direct labels next to each line; text stays in ink.
    handles = [plt.Line2D([], [], color=BLUE, lw=1.8, marker="o", ms=2.6, label="retained case: hidden object's attention"),
               plt.Line2D([], [], color=BLUE, lw=1.0, ls=(0, (3, 1.5)), label="retained case: background tokens' attention"),
               plt.Line2D([], [], color=ORANGE, lw=1.8, marker="o", ms=2.6, label="lost case: attention at the tower's expected position")]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.55, -0.36), ncol=1, frameon=False,
               handlelength=1.8, columnspacing=1.0, handletextpad=0.4, fontsize=6.3)
    ax.text(9.6, 6.6, "retained: object", fontsize=6.5, color=INK, ha="right", va="center")
    ax.text(3.5, 0.55, "lost: $O_\\mathrm{ref}$", fontsize=6.5, color=INK, ha="center", va="center")
    ax.text(23.8, 0.205, "retained: background", fontsize=6.5, color=INK, ha="center", va="center")
    ax.annotate("10.0", (18, kept[18]), xytext=(0, 3), textcoords="offset points", ha="center", va="bottom",
                fontsize=6.5, color=INK)
    ax.set_yscale("log")
    ax.set_ylim(0.16, 17)
    ax.set_yticks([0.25, 0.5, 1, 2, 4, 8, 16])
    ax.set_yticklabels(["¼", "½", "1", "2", "4", "8", "16"])
    ax.minorticks_off()
    ax.grid(axis="y", color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    ax.set_xlim(-0.6, 29.6)
    ax.set_xticks(range(0, 30, 3))
    ax.set_xlabel("transformer block")
    ax.set_ylabel("following ratio Φ")
    fig.savefig(FIG / "fig_following_by_block.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(FIG / "fig_following_by_block.png", bbox_inches="tight", pad_inches=0.02, dpi=200)
    plt.close(fig)
    return {"kept_b18": float(kept[18]), "kept_median_15_25": float(np.median(kept[15:26])),
            "bg_median_15_25": float(np.median(bg[15:26])), "lost_median_15_25": float(np.median(lost[15:26]))}


def fig_quartiles() -> dict:
    import pandas as pd
    d = pd.read_csv(RES / "p4" / "archive_camera_paths_scored.csv")
    d["q"], edges = pd.qcut(d["path"], 4, labels=False, retbins=True)
    labels = [f"{edges[0]:.1f}–{edges[1]:.1f}", f"{edges[1]:.1f}–{edges[2]:.1f}", f"{edges[2]:.1f}–{edges[3]:.1f}",
              f"> {edges[3]:.1f}"]
    rate = {(m, sub): [float((g[f"{m}_inv"] >= 0.5).mean()) for _, g in d[d.subset == sub].groupby("q")]
            for m in ("rcm", "gen3c") for sub in ("static", "dynamic")}
    x = np.arange(4)
    fig, ax = plt.subplots(figsize=(3.33, 2.05))
    style = {("rcm", "static"): (ORANGE, "-", "o"), ("rcm", "dynamic"): (ORANGE, (0, (3, 1.5)), "o"),
             ("gen3c", "static"): (AQUA, "-", "s"), ("gen3c", "dynamic"): (AQUA, (0, (3, 1.5)), "s")}
    names = {"rcm": "ReCamMaster", "gen3c": "GEN3C"}
    for key, (c, ls, mk) in style.items():
        ax.plot(x, rate[key], color=c, ls=ls, lw=1.8, marker=mk, ms=3.6, markeredgecolor="white",
                markeredgewidth=0.5, label=f"{names[key[0]]}, {key[1]}")
    ax.text(3.08, rate[("rcm", "static")][3], "ReCamMaster,\nstatic", fontsize=6.3, va="center", color=INK)
    ax.text(3.08, rate[("rcm", "dynamic")][3], "ReCamMaster,\ndynamic", fontsize=6.3, va="center", color=INK)
    ax.text(3.08, 0.86, "GEN3C,\nboth", fontsize=6.3, va="center", color=INK)
    ax.set_xticks(x, labels)
    ax.set_xlim(-0.2, 3.75)
    ax.set_ylim(0, 1)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
    ax.grid(axis="y", color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    ax.set_xlabel("requested camera path length (pose units, quartiles)")
    ax.set_ylabel("share of cases retained")
    fig.legend(loc="lower center", bbox_to_anchor=(0.52, -0.3), ncol=2, frameon=False, fontsize=6.3,
               handlelength=2.0, columnspacing=1.2)
    fig.savefig(FIG / "fig_path_quartiles.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(FIG / "fig_path_quartiles.png", bbox_inches="tight", pad_inches=0.02, dpi=200)
    plt.close(fig)
    return {"edges": [round(float(e), 2) for e in edges],
            "rate": {f"{m}_{sub}": [round(v, 2) for v in r] for (m, sub), r in rate.items()}}


TRACK_CASES = [("Retained\n(building)", "People_Blogs_4AEMa_Zt4_4_0000007_obj_0000", range(16, 21)),
               ("Lost\n(tower)", "Film_Animation_vwTFMeeFads_0000017_obj_0003", range(15, 21))]
TRACK_FRAMES = [0, 3, 6, 9, 12]           # input latent frames shown
TRACK_STEP, TRACK_BLOCK = 10, 18
MEDIA = Path(os.environ.get("PB_MEDIA_DIR", Path.home() / "e3m_media" / "static"))


def fig_tracking_maps() -> None:
    """Attention from the hidden frames' O_ref tokens to five input frames (block 18, step 10), drawn from the E3M
    baseline's logged maps (outputs/E3M/baseline/<uid>_s0/attn_groups_maps.npy, (steps, blocks, generated groups,
    2 x 21 frames, 30, 52); key frames 0-20 are the generated video, 21-41 the input; generated group 3f is frame f's
    object). Each panel: the input frame (video frame 4t, model view), dimmed; attention as a heat overlay, one colour
    scale per row; the input object's token mask outlined."""
    from matplotlib import cm
    fig, axes = plt.subplots(2, len(TRACK_FRAMES), figsize=(7.0, 2.05),
                             gridspec_kw={"wspace": 0.03, "hspace": 0.06, "left": 0.085, "right": 0.93,
                                          "top": 0.86, "bottom": 0.02})
    cmap = cm.get_cmap("inferno")
    for r, (label, uid, hidden) in enumerate(TRACK_CASES):
        run = RES / "outputs" / "E3M" / "baseline" / f"{uid}_s0"
        logs = np.load(run / "logs.npz")
        si = list(logs["attn_groups_maps_steps"]).index(TRACK_STEP)
        maps = np.load(run / "attn_groups_maps.npy", mmap_mode="r")
        att = np.mean([np.asarray(maps[si, TRACK_BLOCK, 3 * f, 21:], dtype=np.float64) for f in hidden], axis=0)
        tg = logs["attn_groups_token_group"].reshape(2, 21, 30, 52)
        obj = tg[1] == (np.arange(21)[:, None, None] * 3 + 63)
        frames = read_video(MEDIA / uid / "source.mp4")
        vmax = max(np.quantile(att[t], 0.995) for t in TRACK_FRAMES)
        for c, t in enumerate(TRACK_FRAMES):
            ax = axes[r, c]
            img = to_model_view(frames[min(4 * t, len(frames) - 1)]).astype(np.float64) / 255
            base = 0.35 * img.mean(-1, keepdims=True).repeat(3, -1)
            heat = np.clip(att[t] / vmax, 0, 1)
            heat_px = cv2.resize(heat, (W, H), interpolation=cv2.INTER_CUBIC).clip(0, 1)
            rgb = cmap(heat_px)[..., :3]
            alpha = (0.25 + 0.75 * heat_px)[..., None]
            out = base * (1 - alpha) + rgb * alpha
            ax.imshow(cv2.resize(out, PANEL, interpolation=cv2.INTER_AREA), interpolation="none")
            m = cv2.resize(obj[t].astype(np.uint8), PANEL, interpolation=cv2.INTER_NEAREST)
            if m.any():
                ax.contour(m, levels=[0.5], colors=["white"], linewidths=1.0)
            ax.set_xticks([]), ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
            if r == 0:
                ax.set_title(f"input latent frame {t}", fontsize=7, color=INK2, pad=2)
            if c == 0:
                ax.text(-0.06, 0.5, label, transform=ax.transAxes, ha="right", va="center", fontsize=7, color=INK)
    cax = fig.add_axes([0.945, 0.1, 0.012, 0.7])
    cb = fig.colorbar(cm.ScalarMappable(cmap=cmap), cax=cax, ticks=[0, 1])
    cb.ax.set_yticklabels(["low", "high"], fontsize=6.5)
    cb.outline.set_visible(False)
    fig.savefig(FIG / "fig_tracking_maps.pdf", dpi=300)
    fig.savefig(FIG / "fig_tracking_maps.png", dpi=200)
    plt.close(fig)


DECK = Path(os.environ.get("DECK_PPTX", FIG.parent / "Final Project Presentation.pptx"))
# slide 19: top row curved-roof building, bottom row apartment block; columns x1.0, x0.1794, reference
RESCUED = {"curved-roof\nbuilding": ("image-19-1.gif", "image-19-2.gif", "image-19-3.gif"),
           "apartment\nblock": ("image-19-4.gif", "image-19-5.gif", "image-19-6.gif")}
RESCUED_LATE = 20                         # of 27 GIF frames


def gif_frame(zf, name: str, idx: int) -> np.ndarray:
    import io

    from PIL import Image
    im = Image.open(io.BytesIO(zf.read(f"ppt/media/{name}")))
    im.seek(idx)
    return np.asarray(im.convert("RGB"))


def fig_rescued() -> None:
    import zipfile
    zf = zipfile.ZipFile(DECK)
    titles = ["first frame", "requested\n$\\times$1.0", "downscaled\n$\\times$0.1794", "reference\nview"]
    fig, axes = plt.subplots(2, 4, figsize=(3.33, 1.3),
                             gridspec_kw={"wspace": 0.04, "hspace": 0.06, "left": 0.16, "right": 0.995,
                                          "top": 0.76, "bottom": 0.01})
    for r, (label, (full, scaled, ref)) in enumerate(RESCUED.items()):
        panels = [gif_frame(zf, ref, 0)] + [gif_frame(zf, n, RESCUED_LATE) for n in (full, scaled, ref)]
        for c, img in enumerate(panels):
            ax = axes[r, c]
            ax.imshow(img, interpolation="lanczos")
            ax.set_xticks([]), ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(c == 2)
                sp.set_color(BLUE), sp.set_linewidth(1.0)
            if r == 0:
                ax.set_title(titles[c], fontsize=5.6, color=INK if c == 2 else INK2, pad=1.5)
            if c == 0:
                ax.text(-0.08, 0.5, label, transform=ax.transAxes, ha="right", va="center", fontsize=6.3,
                        color=INK)
    x0, x1 = axes[0, 1].get_position().x0, axes[0, 3].get_position().x1
    fig.text((x0 + x1) / 2, 0.995, "late frame", ha="center", va="top",
             fontsize=6.3, color=INK)
    fig.add_artist(plt.Line2D([x0 + 0.01, x1 - 0.01], [0.9, 0.9], color=INK2, lw=0.5))
    fig.savefig(FIG / "fig_rescued.pdf", dpi=400)
    fig.savefig(FIG / "fig_rescued.png", dpi=250)
    plt.close(fig)


def fig_projection() -> None:
    import io
    import zipfile

    from PIL import Image
    zf = zipfile.ZipFile(DECK)
    titles = ["rotation $\\Delta\\theta$: near and far\nshift alike",
              "sideways translation $T$:\nnear shifts more",
              "forward translation $T_z$:\noff-centre points move out"]
    fig, axes = plt.subplots(1, 3, figsize=(3.33, 1.02),
                             gridspec_kw={"wspace": 0.05, "left": 0.0, "right": 1.0, "top": 0.78, "bottom": 0.0})
    for ax, i, t in zip(axes, (3, 4, 5), titles):
        ax.imshow(np.asarray(Image.open(io.BytesIO(zf.read(f"ppt/media/image-15-{i}.png"))).convert("RGB")),
                  interpolation="lanczos")
        ax.set_axis_off()
        ax.set_title(t, fontsize=5.8, color=INK, pad=2)
    fig.savefig(FIG / "fig_projection.pdf", dpi=400)
    fig.savefig(FIG / "fig_projection.png", dpi=250)
    plt.close(fig)


if __name__ == "__main__":
    fig_projection()
    fig_rescued()
    fig_tracking_maps()
    out = {"downscale": fig_downscale(), "following": fig_following(), "quartiles": fig_quartiles()}
    json.dump(out, open(FIG / "data" / "figure_numbers.json", "w"), indent=1)
    print(json.dumps(out, indent=1))
