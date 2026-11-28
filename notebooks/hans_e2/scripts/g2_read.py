"""E2-G2 (PREREG.md), step 4: read the labels, exactly as registered. Two stages, in order.

  stage1   labels + Phase 4 camera measures only (no score). Refuses to run until every assigned label (category
           and confidence) is filled in. Writes notebooks/hans_e2/g2_stage1.md (aggregates, with n), which must be
           committed before stage 2.
  stage2   Guangzhao's tier-B scores (per_case_scores.csv, judge Qwen/Qwen3.8-27B) against the human labels. Refuses
           to run unless g2_stage1.md is committed and unchanged, and --same-clips-confirmed is given (Guangzhao
           confirmed his clips are the ones he scored). Prints aggregates only; no per-case score is written.

    python notebooks/hans_e2/scripts/g2_read.py stage1 [--labels <folder of filled templates>]
    git add notebooks/hans_e2/g2_stage1.md && git commit -m "E2-G2 stage 1"
    python notebooks/hans_e2/scripts/g2_read.py stage2 --scores data/raw/per_case_scores.csv --same-clips-confirmed
"""
from __future__ import annotations

import argparse
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import g2_common as g2  # noqa: E402
from e1 import REPO, load  # noqa: E402

STAGE1 = g2.HERE / "g2_stage1.md"
USED = g2.HERE / "used_cases.csv"
N_BOOT, BOOT_SEED = 2000, 0
KAPPA_OK = 0.6
JUDGE = "Qwen/Qwen3.8-27B"


def md(df: pd.DataFrame, index: bool = True) -> str:
    """A markdown table without the optional tabulate package."""
    d = df.reset_index() if index else df
    cols = [str(c) for c in d.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(str(v) for v in r) + " |" for r in d.itertuples(index=False)]
    return "\n".join(lines)


# ------------------------------------------------------------------ labels
def read_labels(folder: Path, assign: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """(one row per anon_id with primary and second labels, problems). Every assigned label must be filled."""
    frames = [pd.read_csv(p, dtype=str, keep_default_na=False) for p in sorted(folder.glob("g2_label_template_*.csv"))]
    lab = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(
        columns=["anon_id", "labeller", "role", "category", "confidence", "note"])
    lab["category"] = lab.category.str.strip().str.lower()
    problems = []
    got = {(r.anon_id, r.labeller): r for r in lab.itertuples()}
    rows = []
    for a in assign.itertuples():
        row = {"anon_id": a.anon_id}
        for role, who in (("primary", a.primary), ("second", a.second)):
            if not who:
                continue
            r = got.get((a.anon_id, who))
            if r is None:
                problems.append(f"{a.anon_id}: no {role} row from {who}")
                continue
            if r.category not in g2.CATEGORIES:
                problems.append(f"{a.anon_id}: {who}'s category {r.category!r} is not one of {g2.CATEGORIES}")
            if r.confidence.strip() not in ("1", "2", "3"):
                problems.append(f"{a.anon_id}: {who}'s confidence {r.confidence!r} is not 1, 2 or 3")
            row[f"{role}_labeller"], row[f"{role}_category"] = who, r.category
        rows.append(row)
    return pd.DataFrame(rows), problems


def kappa(a, b) -> float:
    from sklearn.metrics import cohen_kappa_score
    a, b = list(a), list(b)
    if len(a) < 2 or len(set(a) | set(b)) < 2:
        return float("nan")
    return float(cohen_kappa_score(a, b))


def boot_ci(fn, n: int, n_boot: int = N_BOOT, seed: int = BOOT_SEED) -> list[float]:
    rng = np.random.default_rng(seed)
    vals = [fn(rng.integers(0, n, n)) for _ in range(n_boot)]
    vals = np.asarray([v for v in vals if np.isfinite(v)])
    return [float(np.quantile(vals, 0.025)), float(np.quantile(vals, 0.975))] if len(vals) else [np.nan, np.nan]


def rho(x, y) -> float:
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 3 or np.unique(y[ok]).size < 2 or np.unique(x[ok]).size < 2:
        return float("nan")
    return float(spearmanr(x[ok], y[ok]).statistic)


# ------------------------------------------------------------------ stage 1
def table(key: Path, features: Path, labels: pd.DataFrame) -> pd.DataFrame:
    k = pd.read_csv(key, keep_default_na=False)[["anon_id", "item_id", "uid", "model"]]
    f = pd.read_csv(features, keep_default_na=False).drop(columns=["uid"], errors="ignore")
    for c in ("path", "M_15_deg", "depth0", "abs_log_depth_minus_log15", "max_target_turn_deg"):
        if c in f:
            f[c] = pd.to_numeric(f[c], errors="coerce")
    t = labels.merge(k, on="anon_id").merge(f, on="item_id", how="left")
    t["team"] = t.primary_category.map(g2.TEAM)
    t["lost"] = t.team.map({"object_lost": 1.0, "object_kept": 0.0})
    used = set(pd.read_csv(USED, usecols=["uid"], keep_default_na=False).uid) if USED.is_file() else set()
    t["used_in_hans_e1"] = t.uid.isin(used - {""})
    for c in ("has_long_displacement", "has_drastic_rotation", "depth0_reliable"):
        t[c] = t.get(c, pd.Series(dtype=str)).astype(str).str.lower().map({"true": True, "false": False})
    return t


def stage1_report(t: pd.DataFrame) -> str:
    L = ["# E2-G2 stage 1 (labels and Phase 4 camera measures; no score opened)", "",
         f"Items: {len(t)} (cases {t.uid.nunique()}); labellers' primary counts: "
         + ", ".join(f"{k} {v}" for k, v in t.primary_labeller.value_counts().sort_index().items()), ""]
    d = t[t.get("second_category", pd.Series(index=t.index, dtype=str)).fillna("") != ""] \
        if "second_category" in t else t.iloc[0:0]
    k_team = kappa(d.primary_category.map(g2.TEAM), d.second_category.map(g2.TEAM))
    k_cat = kappa(d.primary_category, d.second_category)
    usable = np.isfinite(k_team) and k_team >= KAPPA_OK
    L += ["## 1. Agreement (double-labelled items)", "",
          f"n = {len(d)}; Cohen's kappa, team labels {k_team:+.3f}; 4 categories {k_cat:+.3f}. Reading (registered): "
          + ("labels used as they are (kappa >= 0.6)." if usable else "**labels unreliable** (kappa < 0.6 or not "
                                                                      "computable): every result below is read so."),
          ""]
    if len(d):
        conf = pd.crosstab(d.primary_category, d.second_category).reindex(index=g2.CATEGORIES, columns=g2.CATEGORIES,
                                                                          fill_value=0)
        L += ["Primary (rows) x second (columns):", "", md(conf), ""]
    L += ["## 2. Team labels by bucket (long = path > 10, rotation = max_target_turn_deg > 30)", ""]
    for name, sub in (("all items", t), ("without hans_e1 cases", t[~t.used_in_hans_e1])):
        rows = []
        for (lg, rot), g in sub.groupby(["has_long_displacement", "has_drastic_rotation"], dropna=False):
            n_kl = int(g.lost.notna().sum())
            rows.append({"long": lg, "rotation": rot, "n": len(g),
                         "camera_failure": int((g.team == "camera_failure").sum()),
                         "object_lost": int((g.team == "object_lost").sum()),
                         "object_kept": int((g.team == "object_kept").sum()),
                         "lost share (no camera failures)": f"{g.lost.mean():.2f} (n {n_kl})" if n_kl else "-",
                         "camera-failure share": f"{(g.team == 'camera_failure').mean():.2f}"})
        L += [f"{name}:", "", md(pd.DataFrame(rows), index=False), ""]
    s = t[t.lost.notna()]
    rel = s[s.depth0_reliable.fillna(False).astype(bool)]
    rp, rm = rho(s.path, s.lost), rho(s.M_15_deg, s.lost)
    g_val = abs(rp) - abs(rm) if np.isfinite(rp) and np.isfinite(rm) else float("nan")
    x = s[["path", "M_15_deg", "lost"]].to_numpy(float)

    def g_of(i):
        a, b = rho(x[i, 0], x[i, 2]), rho(x[i, 1], x[i, 2])
        return abs(a) - abs(b) if np.isfinite(a) and np.isfinite(b) else float("nan")

    ci = boot_ci(g_of, len(s)) if len(s) >= 3 else [np.nan, np.nan]
    L += ["## 3. Lost vs kept (camera failures excluded) against Phase 4's measures (descriptive, no rule)", "",
          f"n = {len(s)} ({int(s.lost.sum())} lost); Spearman with lost: path {rp:+.3f}, M(15) {rm:+.3f}; "
          f"depth0 {rho(rel.depth0, rel.lost):+.3f} and |log depth0 - log 15| "
          f"{rho(rel.abs_log_depth_minus_log15, rel.lost):+.3f} (reliable depth, n {len(rel)}). "
          f"G = |rho(path)| - |rho(M15)| = {g_val:+.3f}, case bootstrap 95% [{ci[0]:+.3f}, {ci[1]:+.3f}] "
          f"(2,000, seed 0).", ""]
    if "in_place" not in t:
        t["in_place"] = t.primary_category.map(g2.IN_PLACE)
    L += ["## 4. Secondary", "",
          f"in_place (correct vs misplaced or disappeared, camera failures excluded): "
          f"{t.in_place.mean():.2f} (n {int(t.in_place.notna().sum())}).",
          "Category counts: " + ", ".join(f"{c} {int((t.primary_category == c).sum())}" for c in g2.CATEGORIES), ""]
    return "\n".join(L) + "\n"


# ------------------------------------------------------------------ stage 2
def stage1_committed(path: Path = STAGE1) -> tuple[bool, str]:
    try:
        rel = Path(path).resolve().relative_to(REPO.resolve()).as_posix()
    except ValueError:
        return False, f"{path} is not inside the repo, so it cannot be committed"
    log = subprocess.run(["git", "-C", str(REPO), "log", "-1", "--format=%h", "--", rel], capture_output=True,
                         text=True).stdout.strip()
    if not log:
        return False, f"{rel} is not committed"
    dirty = subprocess.run(["git", "-C", str(REPO), "diff", "--quiet", "HEAD", "--", rel]).returncode != 0
    return (not dirty), (f"{rel} has uncommitted changes" if dirty else log)


def stage2_report(t: pd.DataFrame, scores_csv: Path) -> str:
    an = load("p4/scripts/analyse.py")
    sc = an.load_scores(scores_csv, JUDGE)[["subset", "uid", "rcm_op_inv", "rcm_mc_inv"]]
    rcm = t[t.model.str.lower().str.replace("_", "").isin({"", "recammaster"})]
    x = rcm.merge(sc.drop(columns="subset"), on="uid", how="inner")
    x = x[x.lost.notna() & x.rcm_op_inv.notna()]
    human, judge = x.lost.to_numpy(int), (x.rcm_op_inv < 0.5).to_numpy(int)
    k = kappa(human, judge)
    ci = boot_ci(lambda i: kappa(human[i], judge[i]), len(x)) if len(x) >= 3 else [np.nan, np.nan]
    read = ("not computable" if not np.isfinite(k) else "the judge agrees with people" if k >= 0.6
            else "partly" if k >= 0.2 else "does not agree")
    tab = pd.crosstab(pd.Series(human, name="human lost"), pd.Series(judge, name="judge lost"))
    hl, hk = human == 1, human == 0
    L = ["# E2-G2 stage 2 (tier B, judge Qwen/Qwen3.8-27B; never compared with tier A)", "",
         f"ReCamMaster items with a score and a human kept/lost label: n = {len(x)}.",
         f"Cohen's kappa (human lost vs judge lost = object_permanence_invisible < 0.5): {k:+.3f}, case bootstrap "
         f"95% [{ci[0]:+.3f}, {ci[1]:+.3f}] -> {read}.",
         f"Judge calls lost {judge[hl].mean() if hl.any() else math.nan:.2f} of human-lost (n {int(hl.sum())}); "
         f"calls kept {1 - judge[hk].mean() if hk.any() else math.nan:.2f} of human-kept (n {int(hk.sum())}).", "",
         md(tab), "", "Hidden motion continuity (no track = 0) by human category, mean (n):"]
    y = rcm.merge(sc.drop(columns="subset"), on="uid", how="inner")
    y["mc0"] = y.rcm_mc_inv.fillna(0.0)
    L += [f"- {c}: {g.mc0.mean():.3f} ({len(g)})" for c, g in y.groupby("primary_category")]
    return "\n".join(L) + "\n"


# ------------------------------------------------------------------ main
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["stage1", "stage2"])
    ap.add_argument("--work", type=Path, default=None, help="default: $E3M_RESULTS/hans_e2/g2")
    ap.add_argument("--labels", type=Path, default=None, help="folder of filled templates (default <work>/share)")
    ap.add_argument("--out", type=Path, default=STAGE1)
    ap.add_argument("--scores", type=Path, default=REPO / "data" / "raw" / "per_case_scores.csv")
    ap.add_argument("--same-clips-confirmed", action="store_true",
                    help="Guangzhao confirmed the clips are the ones scored in per_case_scores.csv")
    a = ap.parse_args(argv)
    work = a.work or g2.work_dir()
    labels_dir = a.labels or work / "share"
    assign = pd.read_csv(labels_dir / "g2_assignment.csv", dtype=str, keep_default_na=False)
    labels, problems = read_labels(labels_dir, assign)
    if problems:
        print(f"REFUSING: {len(problems)} assigned labels are missing or invalid:\n  - " + "\n  - ".join(problems))
        return 2
    t = table(work / "g2_key.csv", work / "g2_features.csv", labels)
    if a.stage == "stage1":
        text = stage1_report(t)
        a.out.write_text(text)
        print(text + f"\nwrote {a.out}: commit it before stage 2")
        return 0
    ok, why = stage1_committed(a.out)
    if not ok:
        print(f"REFUSING stage 2: {why}; run stage1 and commit its report first")
        return 2
    if not a.same_clips_confirmed:
        print("REFUSING stage 2: pass --same-clips-confirmed once Guangzhao confirms these are the scored clips")
        return 2
    print(f"stage 1 report committed at {why}")
    print(stage2_report(t, a.scores))
    return 0


if __name__ == "__main__":
    sys.exit(main())
