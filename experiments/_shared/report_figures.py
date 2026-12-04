"""Figures for the report's preliminary results (Direction 1), from data already on disk: no GPU, no new run.

    fig1_kappa_by_block      mean kappa on O_ref in the hidden frames, per block, step 10 (E3R key maps, read
                             from analysis/e3r_flow.json, which e3r_flow.py computed from them)
    fig2_kappa_maps_b18      kappa heatmaps at block 18, step 10, over generated frames, with O_ref (reference-view
                             mask) and O-hat (SAM2 track of the output) outlined (E3R key maps, output_masks/)
    fig3_following_by_block  following ratio Phi per block, step 10 (E3M maps; the same computation as
                             2026-10-28_e3m-attention-maps/scripts/verify_pass2.py, V2, which printed only block 18
                             and the median of blocks 15-25)
    fig4_boost_tracks        E3B: IoU of the tracked object with O_ref, and its size in tokens, per latent frame
                             (analysis/e3b_results.json)

kappa = head-averaged attention on the input object's tokens (all input frames), as a multiple of uniform
(1.0 = the share the object's keys would get if attention were spread evenly over all 65,520 keys).

matplotlib is not a repository dependency; put it on PYTHONPATH:
    E3M_RESULTS=~/e3m_results PYTHONPATH=<dir with matplotlib> python experiments/jiwon/2026-11-16_report-figures/scripts/report_figures.py
"""
import json
from pathlib import Path

import _paths  # noqa: F401  (puts the repository on sys.path; locations come from the environment)
import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.patheffects as pe  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, LogNorm  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from vmem.analysis.e3m import BACKGROUND, OBJECT, Clip  # noqa: E402

FIG = Path(__file__).resolve().parents[1] / "02_attention_tracking" / "results"
UID = {"kept": "People_Blogs_4AEMa_Zt4_4_0000007_obj_0000", "lost": "Film_Animation_vwTFMeeFads_0000017_obj_0003"}
E3R = _paths.RESULTS / "outputs" / "E3R" / "baseline"
F, H, W, PX = 21, 30, 52, 16
STEP, BLOCK = 10, 18

# Light-mode reference palette (dataviz skill): blue/orange validated as a pair; aqua is slot 3.
INK, INK2, GRID, BAND = "#0b0b0b", "#52514e", "#e1e0d9", "#f0efec"
KEPT, LOST, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
RAMP = LinearSegmentedColormap.from_list("blue", ["#f7f9fc", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf",
                                                  "#184f95", "#0d366b"])

plt.rcParams.update({
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "legend.fontsize": 7.5, "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5, "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": INK2, "xtick.color": INK2,
    "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.6, "savefig.dpi": 300, "savefig.bbox": "tight",
    "figure.facecolor": "white", "axes.facecolor": "white", "legend.frameon": False,
    "pdf.fonttype": 42, "ps.fonttype": 42,     # TrueType, not Type 3: ACM's PDF checks reject Type 3 fonts
})


def save(fig, name: str) -> None:
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"{name}.{ext}")
    plt.close(fig)
    print(f"wrote {FIG / name}.png / .pdf")


def uniform_line(ax, label: str, x: float | None) -> None:
    """The y = 1 reference line; its label above the line at data x, or in the right margin when x is None."""
    ax.axhline(1, color=INK2, lw=0.8, ls=":", zorder=1)
    if x is None:
        ax.text(1.01, 1, label, color=INK2, fontsize=7, ha="left", va="center", transform=ax.get_yaxis_transform())
    else:
        ax.text(x, 1.06, label, color=INK2, fontsize=7, ha="left", va="bottom")


def block_axis(ax) -> None:
    ax.set_xlim(-0.6, 29.6)
    ax.set_xticks(range(0, 30, 3))
    ax.set_xlabel("block i")


# ------------------------------------------------------------------ fig 1: kappa on O_ref by block
def fig1() -> dict:
    flow = json.load(open(_paths.ANALYSIS / "e3r_flow.json"))

    def series(case, region):
        return np.array([row[region] for row in flow["cases"][case]["byStep"][str(STEP)]["one_hop"]])

    kept_o, kept_r, lost_o = series("kept", "hid obj"), series("kept", "hid rest"), series("lost", "hid obj")
    for column in (False, True):                       # page width, and one column of a two-column (ACM) page
        fig, ax = plt.subplots(figsize=(3.4, 2.3) if column else (6.5, 2.5))
        uniform_line(ax, "uniform" if column else "uniform (κ = 1)", None if column else 15.6)
        ax.plot(range(30), kept_o, color=KEPT, lw=2, marker="o", ms=3.2,
                label="kept clip: O_ref in the hidden frames", zorder=3)
        ax.plot(range(30), kept_r, color=KEPT, lw=1.1, ls="--", label="kept clip: rest of the hidden frames", zorder=2)
        ax.plot(range(30), lost_o, color=LOST, lw=2, marker="o", ms=3.2,
                label="lost clip: O_ref in the hidden frames (no object drawn there)", zorder=3)
        ax.set_yscale("log")
        ax.set_ylim(0.04, 25)
        ax.set_yticks([0.0625, 0.25, 1, 4, 16])
        ax.set_yticklabels(["1/16", "1/4", "1", "4", "16"])
        ax.minorticks_off()
        ax.set_ylabel("mean κ (× uniform)")
        block_axis(ax)
        ax.annotate(f"{kept_o[BLOCK]:.1f}×", (BLOCK, kept_o[BLOCK]), xytext=(0, 6), textcoords="offset points",
                    ha="center", fontsize=7.5, color=INK)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.3 if column else -0.24), ncol=1 if column else 2)
        save(fig, "fig1_kappa_by_block" + ("_col" if column else ""))
    order = np.argsort(-kept_o)
    return {"kept_top": [(int(b), round(float(kept_o[b]), 1)) for b in order[:8]],
            "kept_rest_at_18": round(float(kept_r[BLOCK]), 2), "lost_max": round(float(np.nanmax(lost_o)), 2),
            "kept_blocks_ge_2": int((kept_o >= 2).sum())}


# ------------------------------------------------------------------ fig 2: kappa heatmaps at block 18
def read_frames(video: Path, indices) -> dict[int, np.ndarray]:
    cap, out, i = cv2.VideoCapture(str(video)), {}, 0
    wanted = set(int(t) for t in indices)
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i in wanted:
            out[i] = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        i += 1
    cap.release()
    return out


def case_maps(case: str):
    d = E3R / f"{UID[case]}_s0"
    with np.load(d / "logs.npz") as z:
        token_group = z["attn_groups_token_group"]
        si = list(z["attn_groups_key_maps_steps"]).index(STEP)
        bi = list(z["attn_groups_key_maps_blocks"]).index(BLOCK)
        hidden = [int(f) for f in z["attn_groups_hidden_frames"]]
    km = np.load(d / "attn_groups_key_maps.npy", mmap_mode="r")
    kappa = np.asarray(km[si, bi, 0, :F], np.float32)                 # key set 0: input object, all frames
    ref = token_group[:F * H * W].reshape(F, H, W) == (np.arange(F)[:, None, None] * 3)
    m = np.load(_paths.MASKS / f"{case}.npz")
    frames = read_frames(d / "video.mp4", m["tracked_video_frames"])
    return kappa, ref, m["grid"], m["tracked_video_frames"], frames, hidden


def outline(ax, grid: np.ndarray, **kw) -> None:
    if grid.any():
        up = np.kron(grid.astype(float), np.ones((PX, PX)))
        ax.contour(np.arange(W * PX) + 0.5, np.arange(H * PX) + 0.5, up, levels=[0.5], **kw)


def fig2() -> dict:
    rows = {"kept": [8, 16, 18, 20], "lost": [4, 8, 12, 16]}
    norm = LogNorm(0.25, 32)
    fig, axes = plt.subplots(2, 4, figsize=(6.9, 2.75), gridspec_kw={"wspace": 0.04, "hspace": 0.28})
    stats = {}
    for r, (case, frames_shown) in enumerate(rows.items()):
        kappa, ref, drawn, video_frames, frames, hidden = case_maps(case)
        stats[case] = {f: {"O_ref": round(float(kappa[f][ref[f]].mean()), 1) if ref[f].any() else None,
                           "O_hat": round(float(kappa[f][drawn[f]].mean()), 1) if drawn[f].any() else None,
                           "rest": round(float(kappa[f][~(ref[f] | drawn[f])].mean()), 2)} for f in frames_shown}
        for c, f in enumerate(frames_shown):
            ax = axes[r, c]
            ax.imshow(frames[int(video_frames[f])], cmap="gray", vmin=0, vmax=255, extent=(0, W * PX, H * PX, 0))
            im = ax.imshow(np.clip(kappa[f], 0.25, 32), cmap=RAMP, norm=norm, alpha=0.72,
                           extent=(0, W * PX, H * PX, 0), interpolation="nearest")
            outline(ax, ref[f], colors=[LOST], linewidths=1.4)
            outline(ax, drawn[f], colors=[INK], linewidths=1.0, linestyles="--")
            for coll in ax.collections[-1:]:
                coll.set_path_effects([pe.Stroke(linewidth=2.2, foreground="white"), pe.Normal()])
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(False)
            for s in ax.spines.values():
                s.set_visible(False)
            ax.set_title(f"frame {f} ({'hidden' if f in hidden else 'visible in input'})", fontsize=7, pad=2)
        axes[r, 0].set_ylabel(f"{case} clip", fontsize=8)
    cbar = fig.colorbar(im, ax=axes, fraction=0.025, pad=0.015, ticks=[0.25, 1, 4, 16, 32])
    cbar.ax.set_yticklabels(["≤0.25", "1", "4", "16", "32"])
    cbar.set_label("κ at block 18 (× uniform)", fontsize=7.5)
    cbar.outline.set_visible(False)
    handles = [Line2D([], [], color=LOST, lw=1.4, label="O_ref: where o should be (reference-view mask)"),
               Line2D([], [], color=INK, lw=1.0, ls="--", label="Ô: where the model drew o (SAM2 track of the output)")]
    fig.legend(handles=handles, loc="lower center", ncol=2, bbox_to_anchor=(0.45, -0.07))
    save(fig, "fig2_kappa_maps_b18")
    return stats


# ------------------------------------------------------------------ fig 3: following ratio by block
def following(case: str, kind: int) -> np.ndarray:
    c = Clip.load(_paths.OUT / f"{UID[case]}_s0")
    _, inp_obj = c.object_grids()
    vis = [t for t in c.input_visible if inp_obj[t].sum() >= 4]

    def iou(a, b):
        return (a & b).sum() / (a | b).sum()

    pairs = [(t, u) for t in vis for u in vis if t != u and iou(inp_obj[t], inp_obj[u]) < 0.2]
    maps = c.array("maps")
    si = c.steps["maps"].index(STEP)
    out = np.full(30, np.nan)
    for b in range(30):
        rr = []
        for f in c.hidden:
            g = c.gid(0, f, kind)
            if c.sizes[g] == 0:
                continue
            x = np.asarray(maps[si, b, g, F:], np.float64)
            a = x / x.reshape(F, -1).sum(1)[:, None, None]                # within-frame distribution

            def enr(t, m, a=a):
                return a[t][m].sum() / (m.sum() / (H * W))
            rr.append(np.mean([enr(t, inp_obj[t]) for t, _ in pairs]) / np.mean([enr(t, inp_obj[u]) for t, u in pairs]))
        out[b] = np.nanmean(rr) if rr else np.nan
    return out


def fig3() -> dict:
    kept_o, kept_b, lost_o = following("kept", OBJECT), following("kept", BACKGROUND), following("lost", OBJECT)
    for column in (False, True):                       # page width, and one column of a two-column (ACM) page
        fig, ax = plt.subplots(figsize=(3.4, 2.3) if column else (6.5, 2.4))
        uniform_line(ax, "Φ = 1" if column else "no following (Φ = 1)", None if column else 10.2)
        ax.plot(range(30), kept_o, color=KEPT, lw=2, marker="o", ms=3.2,
                label="kept clip: O_ref in the hidden frames", zorder=3)
        ax.plot(range(30), kept_b, color=KEPT, lw=1.1, ls="--", label="kept clip: background of the hidden frames",
                zorder=2)
        ax.plot(range(30), lost_o, color=LOST, lw=2, marker="o", ms=3.2,
                label="lost clip: O_ref in the hidden frames (no object drawn there)", zorder=3)
        ax.set_yscale("log")
        ax.set_ylim(0.1, 30)
        ax.set_yticks([0.25, 0.5, 1, 2, 4, 8, 16])
        ax.set_yticklabels(["0.25", "0.5", "1", "2", "4", "8", "16"])
        ax.minorticks_off()
        ax.set_ylabel("following ratio Φ")
        block_axis(ax)
        ax.axvspan(14.5, 25.5, color=BAND, zorder=0, lw=0)
        ax.text(20, 0.12, "blocks 15–25", color=INK2, fontsize=7, ha="center")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.3 if column else -0.24), ncol=1 if column else 2)
        save(fig, "fig3_following_by_block" + ("_col" if column else ""))
    mid = list(range(15, 26))
    return {"kept_obj_b18": round(float(kept_o[BLOCK]), 2), "kept_obj_median_15_25": round(float(np.median(kept_o[mid])), 2),
            "kept_obj_blocks_0_9": [round(float(v), 2) for v in kept_o[:10]],
            "kept_bg_median_15_25": round(float(np.median(kept_b[mid])), 2),
            "lost_obj_median_15_25": round(float(np.median(lost_o[mid])), 2),
            "kept_obj_ge_2": [int(b) for b in range(30) if kept_o[b] >= 2]}


# ------------------------------------------------------------------ fig 4: the two boosts (E3B)
def fig4() -> dict:
    e = json.load(open(_paths.ANALYSIS / "e3b_results.json"))
    clips = [("baseline", "no boost", INK2, "--"), ("boost1", "boost at block 1", KEPT, "-"),
             ("boost2", "boost at blocks 2–3, steps 0–9", AQUA, "-")]
    hidden = e["clips"]["baseline"]["hidden"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.9, 2.3), gridspec_kw={"wspace": 0.3})
    for ax in (a1, a2):
        ax.axvspan(min(hidden) - 0.5, max(hidden) + 0.5, color=BAND, zorder=0, lw=0)
        ax.set_xlim(-0.5, 20.5)
        ax.set_xticks(range(0, 21, 4))
        ax.set_xlabel("latent frame")
    for key, label, color, ls in clips:
        tr = e["clips"][key]["track"]
        fr = [r["frame"] for r in tr]
        a1.plot(fr, [r["iouRequested"] for r in tr], color=color, ls=ls, lw=1.8 if ls == "-" else 1.2, label=label)
        a2.plot(fr, [r["drawn"] for r in tr], color=color, ls=ls, lw=1.8 if ls == "-" else 1.2, label=label)
    a1.set_ylabel("IoU of tracked o with O_ref")
    a1.set_ylim(0, 1)
    a2.set_ylabel("tracked o (tokens)")
    a2.set_ylim(0, None)
    for ax in (a1, a2):
        ax.text((min(hidden) + max(hidden)) / 2, ax.get_ylim()[1] * 0.93, "hidden", color=INK2, fontsize=7,
                ha="center")
    a1.set_title("placement", fontsize=8, loc="left")
    a2.set_title("persistence", fontsize=8, loc="left")
    a1.text(7, 0.5, "all three clips overlap", color=INK2, fontsize=7)
    fig.legend(*a2.get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=3)
    save(fig, "fig4_boost_tracks")
    return {k: e["clips"][k]["outcome"] for k, *_ in clips}


if __name__ == "__main__":
    FIG.mkdir(exist_ok=True)
    out = {"fig1": fig1(), "fig2": fig2(), "fig3": fig3(), "fig4": fig4()}
    (FIG / "numbers.json").write_text(json.dumps(out, indent=1, default=str))
    print(json.dumps(out, indent=1, default=str))
