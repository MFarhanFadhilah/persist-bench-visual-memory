"""E2-G2 (PREREG.md), step 4: read the labels, exactly as registered. Two stages, in order.

  stage1   labels + Phase 4 camera measures only (no score). With every assigned label filled (category and
           confidence) it writes notebooks/hans_e2/g2_stage1.md. With a PARTIAL label set (amendment of 28 Nov 2026)
           it reads the items whose primary label is filled and valid, marks everything PRELIMINARY with n labelled of
           n assigned, lists what is missing, and writes g2_stage1_preliminary.md instead. Either file must be
           committed before stage 2 runs on the same label set.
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
D_ASSUMED = 15.0                                   # depth buckets for 3b: near < 15 <= far (H1's constant)
MC_IN_PLACE = 0.5                                  # stage 2: motion continuity >= 0.5 counts as in place (amendment)
# The two registered collapses (E2-G2 amendment, 28 Nov 2026); camera failures are left out of both.
# Each maps a category to 1 (lost / not in place), 0 (kept / in place) or NaN (camera failure).
COLLAPSES = {
    "permanence": ("lost", {"disappeared": 1.0, "misplaced": 0.0, "correct": 0.0}),
    "position": ("not_in_place", {"disappeared": 1.0, "misplaced": 1.0, "correct": 0.0}),
}


def collapse3(cats: pd.Series, name: str) -> pd.Series:
    """3-class labels for agreement: camera_failure, or the collapse's two classes."""
    m = COLLAPSES[name][1]
    return cats.map(lambda c: "camera_failure" if c == "camera_failure" else f"{name}_{int(m[c])}")


JUDGE = "Qwen/Qwen3.8-27B"
STAGE1_PRELIM = g2.HERE / "g2_stage1_preliminary.md"


def md(df: pd.DataFrame, index: bool = True) -> str:
    """A markdown table without the optional tabulate package."""
    d = df.reset_index() if index else df
    cols = [str(c) for c in d.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(str(v) for v in r) + " |" for r in d.itertuples(index=False)]
    return "\n".join(lines)


# ------------------------------------------------------------------ labels
def read_labels(folder: Path, assign: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """(one row per anon_id with its valid primary and second labels, problems). A label that is missing or invalid
    is left empty and listed in problems; the caller decides whether the read is final or preliminary."""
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
            bad = []
            if not r.category and not r.confidence.strip():
                problems.append(f"{a.anon_id}: {who}'s {role} label not filled yet")
                row[f"{role}_labeller"], row[f"{role}_category"] = who, ""
                continue
            if r.category not in g2.CATEGORIES:
                bad.append(f"{a.anon_id}: {who}'s category {r.category!r} is not one of {g2.CATEGORIES}")
            if r.confidence.strip() not in ("1", "2", "3"):
                bad.append(f"{a.anon_id}: {who}'s confidence {r.confidence!r} is not 1, 2 or 3")
            problems += bad
            row[f"{role}_labeller"] = who
            row[f"{role}_category"] = "" if bad else r.category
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
    for c in ("path", "M_15_deg", "depth0", "abs_log_depth_minus_log15", "max_target_turn_deg",
              "out_offcentre0_deg", "out_offcentre_hidden_deg", "out_present_hidden"):
        if c in f:
            f[c] = pd.to_numeric(f[c], errors="coerce")
    t = labels.merge(k, on="anon_id").merge(f, on="item_id", how="left")
    t["team"] = t.primary_category.map(g2.TEAM)
    for col, m in COLLAPSES.values():
        t[col] = t.primary_category.map(m)
    used = set(pd.read_csv(USED, usecols=["uid"], keep_default_na=False).uid) if USED.is_file() else set()
    t["used_in_hans_e1"] = t.uid.isin(used - {""})
    for c in ("has_long_displacement", "has_drastic_rotation", "depth0_reliable"):
        t[c] = t.get(c, pd.Series(dtype=str)).astype(str).str.lower().map({"true": True, "false": False})
    return t


def stage1_report(t: pd.DataFrame, status: str = "") -> str:
    L = ["# E2-G2 stage 1 (labels and Phase 4 camera measures; no score opened)", "", *([status, ""] if status else []),
         f"Items: {len(t)} (cases {t.uid.nunique()}); labellers' primary counts: "
         + ", ".join(f"{k} {v}" for k, v in t.primary_labeller.value_counts().sort_index().items()),
         "Category counts: " + ", ".join(f"{c} {int((t.primary_category == c).sum())}" for c in g2.CATEGORIES),
         "Collapses (registered, camera failures left out of both): permanence lost = disappeared, kept = correct + "
         "misplaced; position not in place = misplaced + disappeared, in place = correct.", ""]
    d = t[t["second_category"].fillna("").astype(str) != ""] if "second_category" in t else t.iloc[0:0]
    L += ["## 1. Agreement (double-labelled items)", "", f"n = {len(d)}; 4 categories: kappa "
          f"{kappa(d.primary_category, d.second_category):+.3f}."]
    for name in COLLAPSES:
        k = kappa(collapse3(d.primary_category, name), collapse3(d.second_category, name))
        read = ("not computable (too few double-labelled items)" if not np.isfinite(k)
                else "labels used as they are (>= 0.6)." if k >= KAPPA_OK else "**labels unreliable** (< 0.6)")
        L.append(f"- {name} collapse (with camera failure as a third class): kappa {k:+.3f} -> {read}")
    L.append("")
    if len(d):
        conf = pd.crosstab(d.primary_category, d.second_category).reindex(index=g2.CATEGORIES, columns=g2.CATEGORIES,
                                                                          fill_value=0)
        L += ["Primary (rows) x second (columns):", "", md(conf), ""]
    L += ["## 2. Labels by bucket (long = path > 10, rotation = max_target_turn_deg > 30)", ""]
    for name, sub in (("all items", t), ("without hans_e1 cases", t[~t.used_in_hans_e1])):
        rows = []
        for (lg, rot), g in sub.groupby(["has_long_displacement", "has_drastic_rotation"], dropna=False):
            row = {"long": lg, "rotation": rot, "n": len(g),
                   **{c: int((g.primary_category == c).sum()) for c in g2.CATEGORIES},
                   "camera-failure share": f"{(g.primary_category == 'camera_failure').mean():.2f}"}
            for cname, (col, _) in COLLAPSES.items():
                n = int(g[col].notna().sum())
                row[f"{cname}: {'lost' if cname == 'permanence' else 'not in place'} share"] = \
                    f"{g[col].mean():.2f} (n {n})" if n else "-"
            rows.append(row)
        L += [f"{name}:", "", md(pd.DataFrame(rows), index=False), ""]
    L += ["## 3. Against Phase 4's measures (camera failures excluded; descriptive, no rule)", ""]
    for cname, (col, _) in COLLAPSES.items():
        s = t[t[col].notna()]
        rel = s[s.depth0_reliable.fillna(False).astype(bool)]
        rp, rm = rho(s.path, s[col]), rho(s.M_15_deg, s[col])
        g_val = abs(rp) - abs(rm) if np.isfinite(rp) and np.isfinite(rm) else float("nan")
        x = s[["path", "M_15_deg", col]].to_numpy(float)

        def g_of(i, x=x):
            a, b = rho(x[i, 0], x[i, 2]), rho(x[i, 1], x[i, 2])
            return abs(a) - abs(b) if np.isfinite(a) and np.isfinite(b) else float("nan")

        ci = boot_ci(g_of, len(s)) if len(s) >= 3 else [np.nan, np.nan]
        L.append(f"- {cname} ({col}): n = {len(s)} ({int(s[col].sum())} = 1); Spearman with {col}: path {rp:+.3f}, "
                 f"M(15) {rm:+.3f}; depth0 {rho(rel.depth0, rel[col]):+.3f} and |log depth0 - log 15| "
                 f"{rho(rel.abs_log_depth_minus_log15, rel[col]):+.3f} (reliable depth, n {len(rel)}); "
                 f"G = |rho(path)| - |rho(M15)| = {g_val:+.3f}, case bootstrap 95% [{ci[0]:+.3f}, {ci[1]:+.3f}] "
                 f"(2,000, seed 0).")
    L += ["", *depth_by_path(t), "", *output_centre(t)]
    return "\n".join(L) + "\n"


def depth_by_path(t: pd.DataFrame) -> list[str]:
    """Registered (E2-G2 amendment, 28 Nov 2026, third): labels by depth WITH PATH HELD FIXED. Path and depth move
    together in the archive (Spearman +0.62, E2-R's reliable cohort), so an unstratified near-vs-far comparison is
    confounded by path; the stratified table is the one to read."""
    L = ["## 3b. Depth with path held fixed (registered; reliable depth only; camera failures excluded)", "",
         "Path and depth correlate (+0.62 in E2-R's reliable archive cohort), so near vs far without holding path "
         "fixed is confounded: far objects tend to come with longer paths. "
         "Depth buckets: depth0 < 15 (near) vs >= 15 (far).",
         ""]
    r = t[t.depth0_reliable.fillna(False).astype(bool) & t.depth0.notna() & t.path.notna()].copy()
    r["path_stratum"] = np.where(r.path > 10, "path > 10", "path <= 10")
    r["depth_bucket"] = np.where(r.depth0 < D_ASSUMED, "near (< 15)", "far (>= 15)")
    for cname, (col, _) in COLLAPSES.items():
        rows = []
        for (ps, db), g in r[r[col].notna()].groupby(["path_stratum", "depth_bucket"]):
            rows.append({"path stratum": ps, "depth": db, "n": len(g), f"{col} share": f"{g[col].mean():.2f}",
                         "median path": f"{g.path.median():.1f}", "median depth0": f"{g.depth0.median():.1f}"})
        un = r[r[col].notna()].groupby("depth_bucket")[col].agg(["size", "mean"])
        L += [f"{cname} collapse ({col}):", "", md(pd.DataFrame(rows), index=False) if rows else "(no item)", "",
              "Unstratified, CONFOUNDED by path (do not read alone): "
              + "; ".join(f"{k} {v['mean']:.2f} (n {int(v['size'])})" for k, v in un.iterrows()), ""]
    return L


def output_centre(t: pd.DataFrame) -> list[str]:
    """Descriptive (amendment, third): the generated object's off-centre angle in the hidden frames, by label, and with
    path."""
    L = ["## 5. Output object's centre (descriptive; SAM2 track on the generated clip from the input frame-0 mask)", ""]
    if "out_offcentre_hidden_deg" not in t or t.out_offcentre_hidden_deg.notna().sum() == 0:
        return L + ["Not computed (g2_features.py was run without --track-checkpoint, or no track in hidden frames)."]
    L.append("Mean off-centre angle over hidden frames with a track, by category (n): " + "; ".join(
        f"{c} {g.out_offcentre_hidden_deg.mean():.1f} deg (n {int(g.out_offcentre_hidden_deg.notna().sum())})"
        for c, g in t.groupby("primary_category")))
    L.append("Share of hidden frames with a track, by category: " + "; ".join(
        f"{c} {g.out_present_hidden.mean():.2f}" for c, g in t.groupby("primary_category")))
    for col, _ in COLLAPSES.values():
        s = t[t[col].notna()]
        n_tr = int(s.out_offcentre_hidden_deg.notna().sum())
        parts = [f"all {rho(s.out_offcentre_hidden_deg, s[col]):+.3f} (n {n_tr})"]
        for ps, g in s.groupby(np.where(s.path > 10, "path > 10", "path <= 10")):
            parts.append(f"{ps} {rho(g.out_offcentre_hidden_deg, g[col]):+.3f} (n {len(g)})")
        L.append(f"- Spearman(out_offcentre_hidden_deg, {col}): " + "; ".join(parts))
    s = t[t.out_offcentre_hidden_deg.notna()]
    L.append(f"- Spearman(out_offcentre_hidden_deg, path): {rho(s.path, s.out_offcentre_hidden_deg):+.3f} (n {len(s)})")
    return L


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
    z = y[y.not_in_place.notna()]
    hp = (1 - z.not_in_place).to_numpy(int)                  # human in place
    sp = (z.mc0 >= MC_IN_PLACE).to_numpy(int)                # scorer in place: motion continuity >= 0.5
    k2 = kappa(hp, sp)
    ci2 = boot_ci(lambda i: kappa(hp[i], sp[i]), len(z)) if len(z) >= 3 else [np.nan, np.nan]
    read2 = ("not computable" if not np.isfinite(k2) else "the scorer agrees with people" if k2 >= 0.6
             else "partly" if k2 >= 0.2 else "does not agree")
    L += ["", f"Position collapse vs hidden motion continuity (no track = 0), camera failures excluded: n = {len(z)}; "
              f"mean {z.mc0[hp == 1].mean() if (hp == 1).any() else math.nan:.3f} in place (n {int(hp.sum())}) vs "
              f"{z.mc0[hp == 0].mean() if (hp == 0).any() else math.nan:.3f} not (n {int((hp == 0).sum())}); "
              f"kappa (in place vs motion continuity >= {MC_IN_PLACE}) {k2:+.3f}, case bootstrap 95% "
              f"[{ci2[0]:+.3f}, {ci2[1]:+.3f}] -> {read2}."]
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
    labelled = labels[labels.primary_category.fillna("") != ""].copy()
    if labelled.empty:
        print(f"REFUSING: no valid primary label yet ({len(assign)} items assigned)")
        return 2
    final = not problems
    out = a.out if final else (a.out.with_name(STAGE1_PRELIM.name) if a.out != STAGE1 else STAGE1_PRELIM)
    n_both = int((labelled.get("second_category", pd.Series(dtype=str)).fillna("") != "").sum())
    status = "" if final else (
        f"**PRELIMINARY: {len(labelled)} of {len(assign)} assigned items labelled ({n_both} with both labels); "
        f"{len(problems)} assigned labels missing or invalid. Not the registered final read.**")
    if not final:
        print(status.replace("**", ""))
        print("  missing or invalid:\n  - " + "\n  - ".join(problems[:20]) + ("\n  ..." if len(problems) > 20 else ""))
    t = table(work / "g2_key.csv", work / "g2_features.csv", labelled)
    if a.stage == "stage1":
        text = stage1_report(t, status)
        out.write_text(text)
        print(text + f"\nwrote {out}: commit it before stage 2")
        return 0
    ok, why = stage1_committed(out)
    if not ok:
        print(f"REFUSING stage 2: {why}; run stage1 and commit its report first")
        return 2
    if not a.same_clips_confirmed:
        print("REFUSING stage 2: pass --same-clips-confirmed once Guangzhao confirms these are the scored clips")
        return 2
    print(f"stage 1 report ({out.name}) committed at {why}")
    print((status + "\n\n" if status else "") + stage2_report(t, a.scores))
    return 0


if __name__ == "__main__":
    sys.exit(main())
