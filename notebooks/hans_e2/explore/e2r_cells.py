"""E2-R three-way cells, described (28 Nov 2026): the median cuts and each cell's path and depth. Cameras, depths and
the rotation measure only; no score is read (the registered cell loss rates are in t3/e2r_results.md).

    python notebooks/hans_e2/explore/e2r_cells.py   -> explore/e2r_cells.txt
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import e2r_analyse as ea  # noqa: E402

c, _ = ea.cohort(ea.assemble(None))
rel = c[c.reliable & c.depth0.gt(0)].copy()
md = {k: float(rel[k].median()) for k in ("path", "in_rot_mean_deg", "depth0")}
rel["cell"] = ["".join("H" if r[k] > md[k] else "L" for k in ("path", "in_rot_mean_deg", "depth0"))
               for _, r in rel.iterrows()]
g = rel.groupby("cell").agg(n=("uid", "size"), path_median=("path", "median"), depth0_median=("depth0", "median"),
                            share_depth0_below_15=("depth0", lambda z: float((z < 15).mean())))
lines = [f"E2-R three-way cells (reliable depth, n {len(rel)}); cuts = medians within this subset: path "
         f"{md['path']:.2f}, in_rot_mean_deg {md['in_rot_mean_deg']:.2f}, depth0 {md['depth0']:.2f}",
         f"Spearman(path, depth0) {rel[['path', 'depth0']].corr('spearman').iloc[0, 1]:+.2f}", g.round(2).to_string()]
text = "\n".join(lines)
print(text)
Path(__file__).with_name("e2r_cells.txt").write_text(text + "\n")
