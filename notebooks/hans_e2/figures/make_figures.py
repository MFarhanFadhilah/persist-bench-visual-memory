"""Two report figures for the findings that had none. Data are read from committed files only (no score file opened):
  fig1_path_quartiles.png  hans_e1/archive_check_summary.txt (exploratory archive check, tier B, 15 Nov 2026):
                           hidden-object success (rcm / gen3c, inv >= 0.5) by path quartile, static and dynamic
  fig4_e2r_cells.png       hans_e2/t3/e2r_results.json (E2-R three-way, ReCamMaster, depth0 form, tier B)

    python notebooks/hans_e2/figures/make_figures.py
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
E2 = HERE.parent
E1 = E2.parent / "hans_e1"
BLUE, ORANGE = "#257de0", "#f47230"            # dataviz reference palette, slots 1-2 (validated, light mode)
INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"


def quartiles(text: str, subset: str) -> list[dict]:
    block = text.split(f"{subset}, by path quartile")[1].split("\n\n")[0]
    rows = []
    for line in block.splitlines():
        m = re.match(r"(Q\d)[^\d]*\s+(\d+)\s+([\d.]+)\s+([\d.]+)\s+[\d.]+\s+[\d.]+\s+([\d.]+)", line.strip())
        if m:
            rows.append({"q": m[1], "n": int(m[2]), "median_path": float(m[3]), "rcm": float(m[4]),
                         "gen3c": float(m[5])})
    assert len(rows) == 4, rows
    return rows


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.yaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def fig1() -> Path:
    text = (E1 / "archive_check_summary.txt").read_text()
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.4), sharey=True)
    for ax, subset in zip(axes, ("static", "dynamic")):
        rows = quartiles(text, subset)
        x = range(4)
        for key, color, name in (("gen3c", ORANGE, "GEN3C"), ("rcm", BLUE, "ReCamMaster")):
            y = [r[key] for r in rows]
            ax.plot(x, y, color=color, lw=2, marker="o", ms=7, mec="white", mew=2, zorder=3)
            ax.annotate(f"{name} {y[-1]:.2f}", (3, y[-1]), xytext=(8, 0), textcoords="offset points",
                        va="center", fontsize=8, color=INK)
            ax.annotate(f"{y[0]:.2f}", (0, y[0]), xytext=(-8, 0), textcoords="offset points", ha="right",
                        va="center", fontsize=8, color=INK2)
        ax.set_xticks(list(x), [f"{r['q']}\npath {r['median_path']:.1f}\nn {r['n']}" for r in rows])
        ax.set_xlim(-0.6, 3.9)
        ax.set_ylim(0, 1.05)
        ax.set_title(f"{subset} cases", fontsize=9, color=INK, loc="left")
        style(ax)
    axes[0].set_ylabel("share of cases with hidden object kept\n(object permanence, hidden frames >= 0.5)",
                       fontsize=8, color=INK2)
    fig.suptitle("ReCamMaster loses hidden objects as the camera path grows; GEN3C barely changes "
                 "(archive, 1,903 cases, tier B, exploratory)", fontsize=9, color=INK, x=0.01, ha="left")
    fig.tight_layout()
    out = HERE / "fig1_path_quartiles.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def fig4() -> Path:
    R = json.loads((E2 / "t3" / "e2r_results.json").read_text())
    tw = R["three_way_rcm"]["depth0"]
    order = ["LLL", "LLH", "LHL", "LHH", "HLL", "HLH", "HHL", "HHH"]
    cells = tw["cells"]
    fig, ax = plt.subplots(figsize=(7.6, 3.4))
    x = range(len(order))
    vals = [cells[k]["loss_rate"] for k in order]
    ax.bar(x, vals, width=0.6, color=BLUE, edgecolor="white", linewidth=2, zorder=3)
    for i in range(len(order)):
        ax.annotate(f"{vals[i]:.2f}", (i, vals[i]), xytext=(0, 3), textcoords="offset points", ha="center",
                    fontsize=8, color=INK)
    names = {"H": "high", "L": "low"}
    ax.set_xticks(list(x), [f"path {names[k[0]]}\nrot. {names[k[1]]}\ndepth {names[k[2]]}\nn {cells[k]['n']}"
                            for k in order], fontsize=7)
    ax.set_ylim(0, max(vals) * 1.18)
    ax.set_ylabel("share lost (hidden permanence < 0.5)", fontsize=8, color=INK2)
    ax.set_title(f"E2-R: loss by median splits of path, input-rotation motion and depth (ReCamMaster, reliable depth, "
                 f"n {tw['n']}, tier B)\nhighest cell: {tw['highest_cell']} (high path, LOW rotation, high depth); "
                 f"registered reading: {tw['reading']}", fontsize=8, color=INK, loc="left")
    style(ax)
    fig.tight_layout()
    out = HERE / "fig4_e2r_cells.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


if __name__ == "__main__":
    for p in (fig1(), fig4()):
        print("wrote", p)
