"""Appendix figures for the final report: qualitative results, rebuilt from existing clips (CPU only, no generation).
Saved as 300 dpi JPEG: the video frames dominate, and a lossless PDF of them is ~10 MB.

    fig_app_downscale   the lost dam tower at x1.0 and x0.1794, seeds 1 and 2 (E3P baseline / units; step-10
                        previews), with the input video and the reference view. Same layout as Figure 1.
    fig_app_blocks      every block-wise camera substitution of E3P on the lost tower, one row per condition: which
                        blocks get the x0.1794 camera, then frames 48 and 72 at seed 1 and seed 2 (6 conditions
                        were run at seed 2), with the registered hidden IoU and in-place verdict.
    fig_app_depth       the depth test (E3O): each of the three scenes at video frame 32 under every camera offset,
                        next to the input footage, with the object's input position outlined (step-10 previews).

Outlines: dashed orange = where the object should be (O_ref for the tower; the object's position in the input footage
for E3O, whose right answer under an offset is a shift); solid blue = SAM 2 track of the generated object
(output_masks/e3p_<condition>_s<seed>.npz). IoU labels are pixel IoU of the two, as in Figure 1.

Inputs:
    E3M_RESULTS   results root with outputs/E3P, outputs/E3O, output_masks and analysis/e3p_results.json
                  default ~/e3m_results
    PB_MEDIA_DIR  prepared case folders (<uid>/source.mp4, reference.mp4, reference_mask.npz)
                  default ~/e3m_media/static

    python report/figures/scripts/appendix_figures.py
"""
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_figures import (BLUE, FIG, H, HIDDEN_FROM, INK, INK2, ORANGE, PANEL, UID, W,  # noqa: E402
                          crop_mask, iou, outline, plt, read_video, to_model_view)

RES = Path(os.environ.get("E3M_RESULTS", Path.home() / "e3m_results"))
MEDIA = Path(os.environ.get("PB_MEDIA_DIR", Path.home() / "e3m_media" / "static"))
TOWER = MEDIA / UID

DEPTH_SCENES = [("Near: tree\n(depth ~4.5)", "Autos_Vehicles_w4-_aKB8W7s_0000001_obj_0001"),
                ("Middle: park\n(depth ~22)", "Travel_Events_R_rM_y5P9KY_0000001_obj_0025"),
                ("Far: dam tower\n(depth ~620)", UID)]
DEPTH_CONDS = [("Input", None), ("No offset", "off0"), ("Side 0.5", "side0p5"), ("Side 1", "side1"),
               ("Side 4", "side4"), ("Forward 1", "fwd1"), ("Forward 4", "fwd4")]
DEPTH_FRAME = 32
SCALED = "#4a5568"                        # blocks given the x0.1794 camera (neutral: blue/orange are track/O_ref)


def out_track(condition: str, seed: int) -> np.ndarray:
    z = np.load(RES / "output_masks" / f"e3p_{condition}_s{seed}.npz")
    shape = tuple(z["shape"])
    return np.unpackbits(z["masks"])[: np.prod(shape)].reshape(shape).astype(bool)


def panel(ax, img: np.ndarray) -> None:
    img = img if img.shape[:2] == (H, W) else to_model_view(img)
    ax.imshow(cv2.resize(img, PANEL, interpolation=cv2.INTER_AREA), interpolation="none")
    ax.set_xticks([]), ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def iou_label(ax, v: float) -> None:
    ax.text(0.97, 0.06, f"IoU {v:.2f}", transform=ax.transAxes, ha="right", va="bottom", fontsize=6, color=INK,
            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))


def legend(fig, y: float, first: str) -> None:
    handles = [plt.Line2D([], [], color=ORANGE, lw=1.0, ls=(0, (3, 1.5)), label=first),
               plt.Line2D([], [], color=BLUE, lw=1.0, label="SAM 2 track of the generated object")]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.54, y),
               handlelength=2.2, columnspacing=2.0)


def fig_app_downscale() -> dict:
    frames = [0, 16, 32, 48, 64, 80]
    src, ref = read_video(TOWER / "source.mp4"), read_video(TOWER / "reference.mp4")
    ref_mask = np.load(TOWER / "reference_mask.npz")["masks"]
    rows = [("Input\nvideo", src, None, None), ("Reference\n(ground truth)", ref, None, None)]
    for label, cond in (("×1.0", "baseline"), ("×0.1794", "units")):     # grouped by camera, then seed
        for seed in (1, 2):
            video = read_video(RES / "outputs" / "E3P" / cond / f"{UID}_s{seed}" / "video.mp4")
            rows.append((f"{label}\nseed {seed}", video, cond, seed))
    numbers = {}
    fig, axes = plt.subplots(len(rows), len(frames), figsize=(7.0, 4.2),
                             gridspec_kw={"wspace": 0.03, "hspace": 0.06, "left": 0.105, "right": 0.998,
                                          "top": 0.94, "bottom": 0.055})
    for r, (label, video, cond, seed) in enumerate(rows):
        track = out_track(cond, seed) if cond else None
        for c, f in enumerate(frames):
            ax = axes[r, c]
            panel(ax, video[f])
            o_ref = crop_mask(ref_mask[f])
            if r >= 1:
                outline(ax, o_ref, ORANGE, (0, (3, 1.5)))
            if track is not None:
                outline(ax, track[f], BLUE, "-")
                v = iou(track[f], o_ref)
                numbers[f"{cond}_s{seed}_iou_f{f}"] = round(v, 2)
                iou_label(ax, v)
            if r == 0:
                ax.set_title(f"video frame {f}" + (" (hidden)" if f >= HIDDEN_FROM else ""), fontsize=7, color=INK2,
                             pad=2)
            if c == 0:
                ax.text(-0.06, 0.5, label, transform=ax.transAxes, ha="right", va="center", fontsize=7)
    legend(fig, -0.005, "$O_\\mathrm{ref}$: where the tower should be")
    fig.savefig(FIG / "fig_app_downscale.jpg", dpi=300, pil_kwargs={"quality": 90})
    plt.close(fig)
    return numbers


BLOCK_ROWS = [  # (label, condition, scaled blocks); grouped as in Section 7.4
    ("None (×1.0)", "baseline", ()), ("All 30 blocks", "units", range(0, 30)),
    ("Blocks 0–2", "pre_b00-02", range(0, 3)), ("Blocks 0–5", "pre_b00-05", range(0, 6)),
    ("Blocks 0–8", "pre_b00-08", range(0, 9)), ("Blocks 0–11", "pre_b00-11", range(0, 12)),
    ("Blocks 0–14", "pre_b00-14", range(0, 15)), ("Blocks 0–17", "pre_b00-17", range(0, 18)),
    ("Blocks 0–23", "pre_b00-23", range(0, 24)), ("Blocks 0–29", "pre_b00-29", range(0, 30)),
    ("Blocks 9–29", "suf_b09-29", range(9, 30)), ("Blocks 15–29", "suf_b15-29", range(15, 30)),
    ("Blocks 9–11", "win_b09-11", range(9, 12)), ("Blocks 12–14", "win_b12-14", range(12, 15)),
    ("Blocks 9–14", "win_b09-14", range(9, 15)), ("All except 9–14", "ex_b09-14", [*range(0, 9), *range(15, 30)]),
]
GROUP_BREAKS = {2, 10, 12, 15}          # a small gap before these rows
STRIP_FRAMES = [48, 72]


def block_strip(ax, scaled, last: bool) -> None:
    for b in range(30):
        ax.add_patch(plt.Rectangle((b + 0.06, 0.12), 0.88, 0.76, lw=0,
                                   color=SCALED if b in scaled else "#dcdbd6"))
    ax.add_patch(plt.Rectangle((9, 0.0), 6, 1.0, fill=False, lw=0.8, ls=(0, (2, 1.5)), ec=INK2))
    ax.plot([18.5], [1.12], marker="v", ms=2.6, color=INK, clip_on=False)
    ax.set_xlim(0, 30), ax.set_ylim(0, 1.25)
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    if last:
        ax.set_xticks([0.5, 9.5, 14.5, 18.5, 29.5], ["0", "9", "14", "18", "29"], fontsize=6)
        ax.tick_params(length=0, pad=1)
    else:
        ax.set_xticks([])


def fig_app_blocks() -> dict:
    ref_mask = np.load(TOWER / "reference_mask.npz")["masks"]
    o_ref = {f: crop_mask(ref_mask[f]) for f in STRIP_FRAMES}
    reg = json.load(open(RES / "analysis" / "e3p_results.json"))["runs"]
    heights, row_of = [], {}
    for i in range(len(BLOCK_ROWS)):
        if i in GROUP_BREAKS:
            heights.append(0.22)
        row_of[i] = len(heights)
        heights.append(1)
    widths = [2.25, 0.08, 1, 1, 0.08, 1, 1]
    fig = plt.figure(figsize=(7.0, 7.3))
    gs = fig.add_gridspec(len(heights), len(widths), height_ratios=heights, width_ratios=widths, wspace=0.03,
                          hspace=0.05, left=0.125, right=0.995, top=0.935, bottom=0.055)
    numbers = {}
    for i, (label, cond, scaled) in enumerate(BLOCK_ROWS):
        r = row_of[i]
        ax = fig.add_subplot(gs[r, 0])
        block_strip(ax, set(scaled), last=(i == len(BLOCK_ROWS) - 1))
        ax.text(-0.03, 0.5, label, transform=ax.transAxes, ha="right", va="center", fontsize=7)
        for seed, c0 in ((1, 2), (2, 5)):
            key = f"{cond}_s{seed}"
            run = reg.get(key)
            video = read_video(RES / "outputs" / "E3P" / cond / f"{UID}_s{seed}" / "video.mp4") if run else None
            track = out_track(cond, seed) if run else None
            for j, f in enumerate(STRIP_FRAMES):
                ax = fig.add_subplot(gs[r, c0 + j])
                if run is None:
                    ax.axis("off")
                    if j == 0:
                        ax.text(1.0, 0.5, "not run at this seed", transform=ax.transAxes, ha="center",
                                va="center", fontsize=6.5, color=INK2)
                    continue
                panel(ax, video[f])
                outline(ax, o_ref[f], ORANGE, (0, (3, 1.5)))
                outline(ax, track[f], BLUE, "-")
                if j == 1:
                    ok = run["inPlace"]
                    ax.text(0.97, 0.06, f"IoU {run['iouHidden']:.2f}" + (" ✓" if ok else " ✗"),
                            transform=ax.transAxes, ha="right", va="bottom", fontsize=6,
                            color="#1a7f4b" if ok else "#b3261e", fontweight="bold", fontfamily="DejaVu Sans",
                            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.9))
                    numbers[key] = {"iou_hidden": round(run["iouHidden"], 2), "in_place": ok}
    # column headers
    top = gs[0, 0].get_position(fig).y1
    def head(c0, c1, text, y):
        x0 = gs[0, c0].get_position(fig).x0
        x1 = gs[0, c1].get_position(fig).x1
        fig.text((x0 + x1) / 2, y, text, ha="center", va="bottom", fontsize=7.5)
    head(0, 0, "Blocks given the ×0.1794 camera (dark)", top + 0.006)
    head(2, 3, "Seed 1", top + 0.034)
    head(5, 6, "Seed 2", top + 0.034)
    for c0 in (2, 5):
        for j, f in enumerate(STRIP_FRAMES):
            head(c0 + j, c0 + j, f"video frame {f}" + ("\n(hidden)" if f >= HIDDEN_FROM else ""), top + 0.004)
    handles = [plt.Rectangle((0, 0), 1, 1, color=SCALED, label="×0.1794 camera"),
               plt.Rectangle((0, 0), 1, 1, color="#dcdbd6", label="requested camera"),
               plt.Line2D([], [], color=INK2, lw=0.8, ls=(0, (2, 1.5)), label="blocks 9–14"),
               plt.Line2D([], [], color=INK, marker="v", ls="none", ms=4, label="block 18"),
               plt.Line2D([], [], color=ORANGE, lw=1.0, ls=(0, (3, 1.5)), label="$O_\\mathrm{ref}$"),
               plt.Line2D([], [], color=BLUE, lw=1.0, label="SAM 2 track")]
    fig.legend(handles=handles, loc="lower center", ncol=6, frameon=False, bbox_to_anchor=(0.55, 0.0),
               handlelength=1.6, columnspacing=1.4)
    fig.savefig(FIG / "fig_app_blocks.jpg", dpi=300, pil_kwargs={"quality": 90})
    plt.close(fig)
    return numbers


def fig_app_depth() -> None:
    f = DEPTH_FRAME
    fig, axes = plt.subplots(len(DEPTH_SCENES), len(DEPTH_CONDS), figsize=(7.0, 2.25),
                             gridspec_kw={"wspace": 0.03, "hspace": 0.06, "left": 0.115, "right": 0.998,
                                          "top": 0.9, "bottom": 0.1})
    for r, (label, uid) in enumerate(DEPTH_SCENES):
        footage = read_video(MEDIA / uid / "reference.mp4")       # E3O's input is each scene's reference footage
        pos = crop_mask(np.load(MEDIA / uid / "reference_mask.npz")["masks"][f])
        for c, (title, cond) in enumerate(DEPTH_CONDS):
            ax = axes[r, c]
            video = footage if cond is None else read_video(RES / "outputs" / "E3O" / cond / f"{uid}_s0" / "video.mp4")
            panel(ax, video[f])
            outline(ax, pos, ORANGE, (0, (3, 1.5)))
            if r == 0:
                ax.set_title(title, fontsize=7, color=INK2, pad=2)
            if c == 0:
                ax.text(-0.06, 0.5, label, transform=ax.transAxes, ha="right", va="center", fontsize=7)
    handles = [plt.Line2D([], [], color=ORANGE, lw=1.0, ls=(0, (3, 1.5)),
                          label="object position in the input footage")]
    fig.legend(handles=handles, loc="lower center", frameon=False, bbox_to_anchor=(0.54, -0.02), handlelength=2.2)
    fig.savefig(FIG / "fig_app_depth.jpg", dpi=300, pil_kwargs={"quality": 90})
    plt.close(fig)


if __name__ == "__main__":
    out = {"downscale": fig_app_downscale(), "blocks": fig_app_blocks()}
    fig_app_depth()
    json.dump(out, open(FIG / "data" / "appendix_numbers.json", "w"), indent=1)
    print(json.dumps(out["downscale"], indent=1))
