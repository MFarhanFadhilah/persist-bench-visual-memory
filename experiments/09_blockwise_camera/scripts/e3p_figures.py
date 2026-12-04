"""Static figures of E3P (sweep, amendment 2, amendment 3) for the summary report.

Inputs: $E3M_RESULTS/analysis/e3p_results.json (e3p_results.py) and the strips of frame_strips.py.
Writes to $E3M_RESULTS/figures/:
    e3p_block_map.png      which blocks get the x0.1794 camera in every condition, and the in-place call per seed
    e3p_seed2_failures.png seed 2: baseline, the two kinds of failure, and units, as frame strips
"""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from _paths import ANALYSIS, FIGURES  # noqa: E402
from PIL import Image  # noqa: E402

INK, MUTED, OFF, ON = "#1d2a31", "#6b7a83", "#e3e9ec", "#23404f"
YES, NO = "#1f7a4d", "#a8402f"
plt.rcParams.update({"font.family": "Helvetica", "font.size": 9, "figure.dpi": 200})

ALL = list(range(30))
rng = lambda a, b: list(range(a, b + 1))        # noqa: E731
GROUPS = [
    ("ends", [("baseline", []), ("units", ALL)]),
    ("sweep, 18 Nov", [(f"pre_b00-{b:02d}", rng(0, b)) for b in (2, 5, 8, 11, 14, 17, 23)]
     + [("suf_b09-29", rng(9, 29)), ("suf_b15-29", rng(15, 29))]),
    ("amendment 2, 19 Nov", [("win_b09-14", rng(9, 14)), ("win_b09-11", rng(9, 11)), ("win_b12-14", rng(12, 14)),
                             ("ex_b09-14", [b for b in ALL if b not in rng(9, 14)])]),
    ("amendment 3, 29 Nov", [("ex_b15-20", [b for b in ALL if b not in rng(15, 20)]),
                             ("ex_b18", [b for b in ALL if b != 18]), ("win_b09-20", rng(9, 20)),
                             ("win_b09-14_b18", rng(9, 14) + [18])]),
]


def block_map(runs: dict) -> None:
    rows = [(g, name, on) for g, items in GROUPS for name, on in items]
    fig, ax = plt.subplots(figsize=(8.2, 0.24 * (len(rows) + 2 * len(GROUPS)) + 0.6))
    y = 0
    for gi, (g, items) in enumerate(GROUPS):
        if gi:
            y += 0.6
        ax.text(-12.3, y, g.upper(), fontsize=7, color=MUTED, fontweight="bold", va="center")
        y += 0.9
        for name, on in items:
            for b in ALL:
                ax.add_patch(plt.Rectangle((b + 0.06, y - 0.38), 0.88, 0.76, color=ON if b in on else OFF, lw=0))
            ax.text(-0.6, y, name, ha="right", va="center", fontsize=8, family="Menlo", color=INK)
            for si, seed in enumerate((1, 2)):
                r = runs.get(f"{name}_s{seed}")
                x = 33.6 + si * 5.4
                if r is None:
                    ax.text(x, y, "—", ha="center", va="center", color=MUTED, fontsize=8)
                    continue
                ax.text(x, y, f"{'in' if r['inPlace'] else 'out'} {r['iouHidden']:.2f}", ha="center", va="center",
                        fontsize=7.5, family="Menlo", color=YES if r["inPlace"] else NO, fontweight="bold")
            y += 1
    for b in range(0, 30, 3):
        ax.text(b + 0.5, -0.5, str(b), ha="center", fontsize=7, color=MUTED)
    ax.text(33.6, -0.5, "seed 1", ha="center", fontsize=7.5, color=MUTED)
    ax.text(39.0, -0.5, "seed 2", ha="center", fontsize=7.5, color=MUTED)
    ax.set_xlim(-12.5, 41.6)
    ax.set_ylim(y, -1.2)
    ax.axis("off")
    fig.savefig(FIGURES / "e3p_block_map.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def seed2_failures() -> None:
    rows = [("baseline_s2", "baseline: x1.0 everywhere"), ("win_b09-20_s2", "win_b09-20: blocks 0-8 on x1.0"),
            ("pre_b00-14_s2", "pre_b00-14: blocks 15-29 on x1.0"), ("ex_b15-20_s2", "ex_b15-20: blocks 15-20 on x1.0"),
            ("units_s2", "units: x0.1794 everywhere")]
    ims = [np.asarray(Image.open(FIGURES / "e3p_frames" / f"{k}.jpg")) for k, _ in rows]
    fig, axes = plt.subplots(len(rows), 1, figsize=(8.2, 1.05 * len(rows) + 0.4))
    for ax, im, (_, label) in zip(axes, ims, rows):
        ax.imshow(im)
        ax.set_axis_off()
        ax.set_title(label, loc="left", fontsize=8, color=INK, pad=2)
    for i, f in enumerate([0, 32, 48, 64, 80]):
        label = f"frame {f}" + (" (hidden)" if f >= 60 else "")
        axes[-1].text((i + 0.5) / 5, -0.12, label, transform=axes[-1].transAxes, ha="center", va="top", fontsize=7.5,
                      color=MUTED)
    fig.tight_layout(h_pad=0.4)
    fig.savefig(FIGURES / "e3p_seed2_failures.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    runs = json.load(open(ANALYSIS / "e3p_results.json"))["runs"]
    block_map(runs)
    seed2_failures()
    print("wrote e3p_block_map.png, e3p_seed2_failures.png to", FIGURES)
