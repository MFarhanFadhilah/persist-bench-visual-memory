"""fig6_hops: how X_vo's information reaches the hidden frames in one, two and three hops (E3R hop maps).

E3R's hop maps (`vmem.models.attention_groups.HopTracer`): a marker starts on X_vo (the input object's tokens, every
input frame) and is carried through the 30 blocks of one forward pass. A k-hop path uses k blocks b1 < ... < bk, one
attention edge per block (head-averaged, both videos' tokens as keys); between hops the marker stays in the token's
residual stream. h_k(n) is the mean over the C(30, k) choices of blocks of (A^bk ... A^b1 1_Xvo)(n), times
K / |X_vo|: 1 is uniform mixing, and h_1 is kappa averaged over the 30 blocks. The two-hop amount is also split by the
region the first hop landed in (O_ref in visible / hidden frames, the rest of the generated video, X_vo itself, the
rest of the input). Conditional pass, step 10, after block 29 (the last).

    (a) per-token maps, one hidden frame per clip: 1 hop; 2 hops whose first hop stayed inside X_vo; 2 hops through
        a token Q outside X_vo; 3 hops
    (b) mean h_k over O_ref in the hidden frames, k = 1..15 (analysis/e3r_hops.json, which e3r_hops.py computed from
        the same maps)
    (c) the two-hop amount on O_ref in the hidden frames, by where the first hop landed (e3r_hops.json)

    E3M_RESULTS=~/e3m_results PYTHONPATH=<dir with matplotlib> python .../scripts/hop_figure.py
"""
import json

import _paths  # noqa: F401  (puts the repository on sys.path; locations come from the environment)
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.patheffects as pe  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LogNorm  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from report_figures import (  # noqa: E402
    E3R,
    FIG,
    INK,
    KEPT,
    LOST,
    PX,
    RAMP,
    STEP,
    UID,
    F,
    H,
    W,
    outline,
    read_frames,
    save,
    uniform_line,
)

FRAME = {"kept": 18, "lost": 17}            # one hidden latent frame per clip
LAST = 29                                   # after the last block: every path of the pass
VIA_XVO = 30 + 3                            # hop-map row: "2 hops via input object"
COLUMNS = ["1 hop\nX_vo → n", "2 hops, first inside X_vo\nX_vo → X_vo → n", "2 hops through Q ∉ X_vo\nX_vo → Q → n",
           "3 hops"]
VIA = ["X_vo itself", "O_ref, visible frames", "O_ref, hidden frames", "rest of generated video", "rest of input video"]
VIA_ORDER = [3, 0, 1, 2, 4]                 # e3r_hops.json's "via" order -> VIA's
KMAX = 15


def case_maps(case: str):
    d = E3R / f"{UID[case]}_s0"
    with np.load(d / "logs.npz") as z:
        si = list(z["attn_groups_hop_maps_steps"]).index(STEP)
        assert list(z["attn_groups_hop_maps_blocks"])[LAST] == LAST
        token_group = z["attn_groups_token_group"]
        hidden = [int(f) for f in z["attn_groups_hidden_frames"]]
    f = FRAME[case]
    assert f in hidden
    x = np.asarray(np.load(d / "attn_groups_hop_maps.npy", mmap_mode="r")[si, LAST, :, f], np.float32)
    maps = [x[0], x[VIA_XVO], x[1] - x[VIA_XVO], x[2]]
    ref = token_group[:F * H * W].reshape(F, H, W)[f] == f * 3
    m = np.load(_paths.MASKS / f"{case}.npz")
    vf = int(m["tracked_video_frames"][f])
    gray = read_frames(d / "video.mp4", [vf])[vf]
    return maps, ref, m["grid"][f], gray


def main() -> dict:
    hops = json.load(open(_paths.ANALYSIS / "e3r_hops.json"))
    res = {c: hops["cases"][c]["byStep"][str(STEP)] for c in ("kept", "lost")}

    fig = plt.figure(figsize=(6.9, 5.3))
    top = fig.add_gridspec(2, 4, left=0.1, right=0.88, top=0.92, bottom=0.5, wspace=0.04, hspace=0.12)
    bot = fig.add_gridspec(1, 2, left=0.1, right=0.97, top=0.37, bottom=0.08, wspace=0.62, width_ratios=[1, 1.05])
    norm = LogNorm(1 / 8, 8)
    extent = (0, W * PX, H * PX, 0)
    stats = {"frame": FRAME, "a": {}}
    for r, case in enumerate(("kept", "lost")):
        maps, ref, drawn, gray = case_maps(case)
        under = 255 - (255 - gray.astype(np.float32)) * 0.5
        stats["a"][case] = {COLUMNS[c].split("\n")[0]: {"O_ref": round(float(v[ref].mean()), 2),
                                                        "rest": round(float(v[~(ref | drawn)].mean()), 2)}
                            for c, v in enumerate(maps)}
        for c, v in enumerate(maps):
            ax = fig.add_subplot(top[r, c])
            ax.imshow(under, cmap="gray", vmin=0, vmax=255, extent=extent)
            im = ax.imshow(np.clip(v, 1 / 8, 8), cmap=RAMP, norm=norm, alpha=0.8, extent=extent,
                           interpolation="nearest")
            outline(ax, ref, colors=[LOST], linewidths=1.3)
            if drawn.any():
                outline(ax, drawn, colors=[INK], linewidths=1.0, linestyles="--")
                ax.collections[-1].set_path_effects([pe.Stroke(linewidth=2.2, foreground="white"), pe.Normal()])
            ax.text(W * PX - 12, H * PX - 12, f"O_ref {v[ref].mean():.2f}", fontsize=6.5, ha="right", va="bottom",
                    color=INK, bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.85, "pad": 1.2})
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(False)
            for s in ax.spines.values():
                s.set_visible(False)
            if r == 0:
                ax.set_title(COLUMNS[c], fontsize=7, pad=3)
            if c == 0:
                ax.set_ylabel(f"{case} clip\nframe {FRAME[case]} (hidden)", fontsize=7.5)
    cax = fig.add_axes([0.895, 0.53, 0.012, 0.36])
    cbar = fig.colorbar(im, cax=cax, ticks=[1 / 8, 1 / 4, 1 / 2, 1, 2, 4, 8])
    cbar.ax.set_yticklabels(["≤1/8", "1/4", "1/2", "1", "2", "4", "≥8"], fontsize=7)
    cbar.set_label("h (× uniform)", fontsize=7.5)
    cbar.ax.minorticks_off()
    cbar.outline.set_visible(False)
    fig.legend(handles=[Line2D([], [], color=LOST, lw=1.3, label="O_ref: where o should be"),
                        Line2D([], [], color=INK, lw=1.0, ls="--", label="Ô: where the model drew o (SAM2)")],
               loc="lower center", ncol=2, bbox_to_anchor=(0.49, 0.43), fontsize=7)

    # (b) h_k on O_ref in the hidden frames
    ax = fig.add_subplot(bot[0, 0])
    k = np.arange(1, KMAX + 1)
    kept_o = np.array(res["kept"]["hops"]["reference, hidden"][:KMAX])
    kept_r = np.array(res["kept"]["hops"]["generated rest"][:KMAX])
    lost_o = np.array(res["lost"]["hops"]["reference, hidden"][:KMAX])
    uniform_line(ax, "uniform", 11.2)
    ax.plot(k, kept_o, color=KEPT, lw=2, marker="o", ms=3.2, label="kept: O_ref, hidden frames", zorder=3)
    ax.plot(k, kept_r, color=KEPT, lw=1.1, ls="--", label="kept: rest of generated video", zorder=2)
    ax.plot(k, lost_o, color=LOST, lw=2, marker="o", ms=3.2, label="lost: O_ref, hidden frames", zorder=3)
    ax.set_xlim(0.5, KMAX + 0.5)
    ax.set_xticks([1, 2, 3, 5, 10, 15])
    ax.set_ylim(0, 3.2)
    ax.set_xlabel("hops k")
    ax.set_ylabel("mean h_k (× uniform)")
    for i, off in ((0, (7, -9)), (1, (0, 5))):
        ax.annotate(f"{kept_o[i]:.2f}", (k[i], kept_o[i]), xytext=off, textcoords="offset points",
                    ha="left" if i == 0 else "center", fontsize=7, color=INK)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=1, fontsize=7)

    # (c) where the first hop of the two-hop paths landed, O_ref in the hidden frames
    ax = fig.add_subplot(bot[0, 1])
    y = np.arange(len(VIA))
    vals = {c: np.array(res[c]["via"]["reference, hidden"])[VIA_ORDER] for c in ("kept", "lost")}
    ax.barh(y - 0.19, vals["kept"], height=0.36, color=KEPT, label="kept", zorder=3)
    ax.barh(y + 0.19, vals["lost"], height=0.36, color=LOST, label="lost", zorder=3)
    for i, v in enumerate(vals["kept"]):
        ax.text(v + 0.03, i - 0.19, f"{v:.2f}", va="center", fontsize=6.5, color=INK)
    ax.set_yticks(y)
    ax.set_yticklabels(VIA, fontsize=7)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.5)
    ax.grid(axis="x")
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("2-hop amount on O_ref, hidden frames (× uniform)")
    ax.legend(loc="lower right", fontsize=7)

    fig.text(0.02, 0.965, "(a) where X_vo's information arrives, by number of hops (step 10, all 30 blocks)",
             fontsize=8, ha="left")
    fig.text(0.02, 0.405, "(b) by hop count", fontsize=8, ha="left")
    fig.text(0.47, 0.405, "(c) two-hop paths, by where the first hop landed", fontsize=8, ha="left")
    save(fig, "fig6_hops")
    hop_count_column(k, kept_o, kept_r, lost_o)

    stats["b"] = {"kept_O_ref": [round(float(v), 2) for v in kept_o],
                  "kept_generated_rest": [round(float(v), 2) for v in kept_r],
                  "lost_O_ref": [round(float(v), 2) for v in lost_o]}
    stats["c"] = {c: dict(zip(VIA, [round(float(v), 2) for v in vals[c]])) for c in vals}
    for c in vals:
        h1, h2 = res[c]["hops"]["reference, hidden"][:2]
        stats["c"][c]["direct (1 hop + 2 hops inside X_vo)"] = round(h1 + float(vals[c][0]), 2)
        stats["c"][c]["through Q (2 hops, first hop outside X_vo)"] = round(h2 - float(vals[c][0]), 2)
    return stats


def hop_count_column(k, kept_o, kept_r, lost_o) -> None:
    """Panel (b) alone, one column of a two-column (ACM) page: fig6_hops_count_col."""
    fig, ax = plt.subplots(figsize=(3.4, 2.3))
    uniform_line(ax, "uniform", None)
    ax.plot(k, kept_o, color=KEPT, lw=2, marker="o", ms=3.2, label="kept clip: O_ref in the hidden frames", zorder=3)
    ax.plot(k, kept_r, color=KEPT, lw=1.1, ls="--", label="kept clip: rest of the generated video", zorder=2)
    ax.plot(k, lost_o, color=LOST, lw=2, marker="o", ms=3.2, label="lost clip: O_ref in the hidden frames", zorder=3)
    ax.set_xlim(0.5, KMAX + 0.5)
    ax.set_xticks([1, 2, 3, 5, 10, 15])
    ax.set_ylim(0, 3.2)
    ax.set_xlabel("hops k")
    ax.set_ylabel("mean h_k (× uniform)")
    for i, off in ((0, (7, -9)), (1, (0, 5))):
        ax.annotate(f"{kept_o[i]:.2f}", (k[i], kept_o[i]), xytext=off, textcoords="offset points",
                    ha="left" if i == 0 else "center", fontsize=7, color=INK)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.3), ncol=1)
    save(fig, "fig6_hops_count_col")


if __name__ == "__main__":
    out = main()
    (FIG / "numbers_fig6.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
