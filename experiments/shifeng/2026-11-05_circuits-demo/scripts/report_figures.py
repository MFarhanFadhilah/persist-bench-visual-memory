"""Static figures of the circuits reading for the summary report (2 Dec 2026), from the page's own data.

Inputs (both written by this folder's scripts, and also published with the page):
    $CIRCUITS_WORK/work/data.json       export.py, export2.py, export3.py
    $CIRCUITS_WORK/work/wts_data.json   headwrite.py, export_wts.py
Writes to $CIRCUITS_WORK/work/figures/:
    a1_gate_variance.png   what sets a head's share of attention on the input video (head / frame / region kind)
    a2_direct_heads.png    direct route per head (hidden object -> input object), kept case, step 10
    a3_qk_from_weights.png measured vs QK-from-weights predicted direct reading, 348 heads, steps 0 / 10 / 30
    a4_block18_copy.png    block-18 heads: cosine between what a head writes when it reads the input object and the
                           object direction entering the block (copy score), steps 0 / 10 / 30
Run from scripts/:  python report_figures.py
"""
import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

WORK = Path(os.environ.get("CIRCUITS_WORK", ".")) / "work"
OUT = WORK / "figures"
OUT.mkdir(parents=True, exist_ok=True)
D = json.load(open(WORK / "data.json"))
WTS = json.load(open(WORK / "wts_data.json"))

INK, MUTED, GRID = "#1d2a31", "#6b7a83", "#dfe5e8"
C_HEAD, C_FRAME, C_KIND = "#2f5f8a", "#e0a43a", "#8fb9a8"
plt.rcParams.update({"font.family": "Helvetica", "font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.dpi": 200})


def arr(x):
    return np.array([[np.nan if v is None else v for v in row] for row in x], dtype=float)


# a1 ------------------------------------------------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.6), sharey=True)
for ax, case, title in zip(axes, ["kept", "lost"], ["kept case", "former lost case"]):
    sp = D["cases"][case]["gate"]["split"]
    st = [s["step"] for s in sp]
    h, f, k = (np.array([s[key] for s in sp]) for key in ("head", "frame", "kind"))
    x = np.arange(len(st))
    ax.bar(x, h, color=C_HEAD, width=0.72, label="head")
    ax.bar(x, f, bottom=h, color=C_FRAME, width=0.72, label="frame, within head")
    ax.bar(x, k, bottom=h + f, color=C_KIND, width=0.72, label="region kind, within head and frame")
    ax.set_xticks(x, st)
    ax.set_xlabel("denoising step")
    ax.set_title(title, color=INK, fontsize=9, loc="left")
    ax.set_ylim(0, 1)
axes[0].set_ylabel("share of variance of log gate")
fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, fontsize=7.5, ncol=3, loc="lower center",
           bbox_to_anchor=(0.5, -0.04))
fig.tight_layout(rect=(0, 0.07, 1, 1))
fig.savefig(OUT / "a1_gate_variance.png", bbox_inches="tight")
plt.close(fig)

# a2 ------------------------------------------------------------------------------------------------------------
r = D["cases"]["kept"]["routes"]
si = r["steps"].index(10)
M = arr(r["direct"][si])                                               # (30 blocks, 12 heads), enrichment
fig, ax = plt.subplots(figsize=(3.6, 5.6))
im = ax.imshow(np.log10(np.maximum(M, 0.1)), cmap="cividis", aspect="auto", vmin=-1, vmax=np.log10(np.nanmax(M)))
ax.set_xticks(range(12))
ax.set_yticks(range(0, 30, 3))
ax.set_xlabel("head")
ax.set_ylabel("block")
for b, h in [(18, 5), (18, 11), (18, 8)]:
    ax.add_patch(plt.Rectangle((h - 0.5, b - 0.5), 1, 1, fill=False, ec="#f05a28", lw=1.2))
cb = fig.colorbar(im, ax=ax, shrink=0.7, pad=0.03)
cb.set_label("log10 enrichment (1 = uniform)", color=INK)
ax.set_title("direct route, kept case, step 10", color=INK, fontsize=9, loc="left")
fig.tight_layout()
fig.savefig(OUT / "a2_direct_heads.png", bbox_inches="tight")
plt.close(fig)

# a3 ------------------------------------------------------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.6), sharex=True, sharey=True)
for i, ax in enumerate(axes):
    me, pr = arr(WTS["meas"][i])[1:], arr(WTS["pred"][i])[1:]
    ok = np.isfinite(me) & np.isfinite(pr)
    ax.scatter(np.maximum(pr[ok], 1e-2), np.maximum(me[ok], 1e-2), s=5, color=C_HEAD, alpha=0.55, lw=0)
    for h in (5, 11):
        ax.scatter(max(pr[17, h], 1e-2), max(me[17, h], 1e-2), s=22, facecolor="none", edgecolor="#f05a28", lw=1.1)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_title(f"step {WTS['steps'][i]}   Spearman {WTS['rho'][i]:.2f}", color=INK, fontsize=9, loc="left")
    ax.set_xlabel("predicted from weights")
    ax.grid(color=GRID, lw=0.5)
axes[0].set_ylabel("measured (E3M)")
fig.tight_layout()
fig.savefig(OUT / "a3_qk_from_weights.png", bbox_inches="tight")
plt.close(fig)

# a4 ------------------------------------------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(6.4, 2.5))
w = 0.26
for i, (st, col) in enumerate(zip(WTS["steps"], ["#9db7cc", C_HEAD, INK])):
    cp = np.array([np.nan if v is None else v for v in WTS["copy"][i][18]], dtype=float)
    ax.bar(np.arange(12) + (i - 1) * w, cp, width=w, color=col, label=f"step {st}")
ax.axhline(0, color=MUTED, lw=0.6)
ax.set_xticks(range(12))
ax.set_xlabel("block-18 head")
ax.set_ylabel("copy score\ncos(write, u entering block)")
ax.legend(frameon=False, fontsize=7.5, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0))
ax.grid(axis="y", color=GRID, lw=0.5)
fig.tight_layout()
fig.savefig(OUT / "a4_block18_copy.png", bbox_inches="tight")
plt.close(fig)
print("wrote", sorted(p.name for p in OUT.glob("*.png")))
