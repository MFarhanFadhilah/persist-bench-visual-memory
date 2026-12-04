"""hans_e1 Phase 5 (registered: PREREG.md "Phase 5: depth-matched camera scale + masked-start guidance (screen)"):
the 12 cases, their case tables and the guide registry. No GPU, no score. Every piece reuses an earlier phase's code:

  select    the registered case rule, from input-only data: the 24 Phase 3 cases (p3_read.cases()) ranked by s-fit
            sharpness (warp.json scale_sharpness; ties by uid), s outside [0.5, 15] excluded, the top 12 kept;
            Z_input = s x Depth Pro radial depth in the input frame-0 mask (depth_pro_check.py's CSV), factor =
            15 / Z_input. Refuses a result that differs from the registered list (REGISTERED, factors to 3 dp).
            -> p5/p5_selection.csv
  table     p3_prepare.table on these 12 (dev rows: dev.csv + data/cases/captions.csv; spares: prepared media +
            p3_captions.csv), without the score-derived `pool` column. Paths stay relative to the data root.
            -> p5/p5_cases.csv
  scaled    camera_units.build_table with --scales-json semantics (factor per case, translations about the input
            camera's first pose, rotations unchanged), the scaled cameras written under <data-root>/p5_scaled/<uid>/
            and the table's camera column made relative to the data root again. -> p5/p5_cases_scaled.csv
  registry  p3_prepare.registry: sha256(prompt) -> the case's EXISTING Phase 3 guide (drawn at the true cameras).
            Both tables carry the same prompts, so one registry serves ttm_masked and ttm_masked_scale.
  check     12 rows, 12 different prompts, the same rows in both tables, factors equal to the registration,
            unscaled cameras untouched and scaled cameras = scale_translations(original, factor).

    python experiments/08_scaling_ablations/scripts/p5/p5_prepare.py select --ttm <data>/ttm --depthpro $E3M_RESULTS/p4/depthpro_check.csv
    python experiments/08_scaling_ablations/scripts/p5/p5_prepare.py table --data-root <data>
    python experiments/08_scaling_ablations/scripts/p5/p5_prepare.py scaled --data-root <data>
    python experiments/08_scaling_ablations/scripts/p5/p5_prepare.py registry --data-root <data> --out <stage>/ttm_registry_p5.json
    python experiments/08_scaling_ablations/scripts/p5/p5_prepare.py check --data-root <data>
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent                 # experiments/08_scaling_ablations/scripts/p5
HANS_E1 = HERE.parent
REPO = HANS_E1.parents[2]
SELECTION = HERE / "p5_selection.csv"
TABLE = HERE / "p5_cases.csv"
SCALED = HERE / "p5_cases_scaled.csv"
ELIGIBLE = HANS_E1 / "p4" / "analysis" / "eligible.csv"
SCALED_DIR = "p5_scaled"                               # under the data root
D_ASSUMED = 15.0
S_RANGE = (0.5, 15.0)
N_CASES = 12
SCORE_DERIVED = ["pool"]                               # positive/negative from Guangzhao's scores: not written here
# The registration's table (PREREG.md, Phase 5): uid -> factor 15 / Z_input, to 3 decimals.
REGISTERED = {
    "Autos_Vehicles_s14H0wow6WU_0000042_obj_0001": 2.170, "Travel_Events_ySWQRS2EZZY_0000032_obj_0000": 0.645,
    "Travel_Events_mwKhOKCFnDA_0000010_obj_0014": 0.225, "Film_Animation_-z6sQledZC0_0000022_obj_0022": 0.320,
    "Travel_Events_2CSiJw4a0-Y_0000048_obj_0000": 2.351, "Travel_Events_oDbMaqPZBi4_0000033_obj_0001": 2.291,
    "People_Blogs_3Ah4URMXhes_0000022_obj_0000": 0.218, "Film_Animation_WdsXZqv1Rrg_0000009_obj_0002": 1.608,
    "People_Blogs_RNCziV-EDH4_0000023_obj_0007": 0.758, "Science_Technology_oTYuVJg758o_0000007_obj_0006": 1.679,
    "Science_Technology_ZliGc5gke4A_0000002_obj_0000": 0.939, "People_Blogs_EHAor8lbnuc_0000007_obj_0022": 0.462,
}


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def p3_cases() -> pd.DataFrame:
    return _load(HANS_E1 / "p3_read.py", "hans_e1_p3_read").cases()


# ------------------------------------------------------------------ select
def select(guides: pd.DataFrame, depthpro: pd.DataFrame, cases: pd.DataFrame, n: int = N_CASES) -> pd.DataFrame:
    """guides: uid, depth_scale, scale_sharpness (warp.json); depthpro: uid, s_dp_radial; cases: uid, source."""
    t = cases[["uid", "source"]].merge(guides, on="uid", how="left").merge(depthpro, on="uid", how="left")
    missing = t.loc[t["scale_sharpness"].isna() | t["s_dp_radial"].isna(), "uid"].tolist()
    if missing:
        raise ValueError(f"no guide or no Z_input for {missing}")
    t = t.sort_values(["scale_sharpness", "uid"], ascending=[False, True]).reset_index(drop=True)
    t["rank"] = np.arange(1, len(t) + 1)
    t["in_range"] = t["depth_scale"].between(*S_RANGE)
    out = t[t["in_range"]].head(n).copy()
    out["z_input"] = out["s_dp_radial"]
    out["factor"] = D_ASSUMED / out["z_input"]
    return out[["rank", "uid", "source", "depth_scale", "scale_sharpness", "z_input", "factor"]]


def check_registered(sel: pd.DataFrame) -> list[str]:
    problems = []
    if set(sel["uid"]) != set(REGISTERED):
        problems.append(f"cases differ from the registration: {sorted(set(sel.uid) ^ set(REGISTERED))}")
    for r in sel.itertuples():
        if r.uid in REGISTERED and round(float(r.factor), 3) != REGISTERED[r.uid]:
            problems.append(f"{r.uid}: factor {r.factor:.4f} vs registered {REGISTERED[r.uid]}")
    return problems


def read_guides(ttm: Path, uids) -> pd.DataFrame:
    rows = []
    for u in uids:
        f = Path(ttm) / u / "warp.json"
        if f.is_file():
            w = json.loads(f.read_text())
            rows.append({"uid": u, "depth_scale": w["depth_scale"], "scale_sharpness": w["scale_sharpness"]})
    return pd.DataFrame(rows, columns=["uid", "depth_scale", "scale_sharpness"])


# ------------------------------------------------------------------ tables
def build_table(data_root: Path, sel: pd.DataFrame) -> pd.DataFrame:
    p3p = _load(HANS_E1 / "p3_prepare.py", "hans_e1_p3_prepare")
    cases = p3_cases()
    t = p3p.table(data_root, cases[cases["uid"].isin(sel["uid"])])
    return t.drop(columns=[c for c in SCORE_DERIVED if c in t.columns])


def relative_to(path: str, root: Path) -> str:
    p = Path(path)
    return str(p.resolve().relative_to(Path(root).resolve())) if p.is_absolute() else path


def build_scaled(table: Path, data_root: Path, sel: pd.DataFrame, out_table: Path) -> pd.DataFrame:
    cu = _load(HANS_E1.parents[1] / "_shared" / "camera_units.py", "hans_e1_camera_units")
    scales = {r.uid: float(r.factor) for r in sel.itertuples()}
    with tempfile.TemporaryDirectory() as tmp:
        df = cu.build_table(table, data_root, 1.0, Path(data_root) / SCALED_DIR, Path(tmp) / "scaled.csv",
                            scales=scales)
    df["camera"] = [relative_to(c, data_root) for c in df["camera"]]
    out_table.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_table, index=False)
    return df


# ------------------------------------------------------------------ check
def check(data_root: Path, sel: pd.DataFrame, table: pd.DataFrame, scaled: pd.DataFrame) -> list[str]:
    cu = _load(HANS_E1.parents[1] / "_shared" / "camera_units.py", "hans_e1_camera_units")
    problems = check_registered(sel)
    for name, t in (("table", table), ("scaled", scaled)):
        prompts = t["prompt"].astype(str).str.strip()
        if len(t) != N_CASES or prompts.nunique() != N_CASES or (prompts == "").any():
            problems.append(f"{name}: {len(t)} rows, {prompts.nunique()} different non-empty prompts")
        if set(t["uid"]) != set(sel["uid"]):
            problems.append(f"{name}: uids differ from the selection")
        bad = [c for c in t.columns if c in SCORE_DERIVED or c.startswith(("rcm_", "gen3c_", "object_permanence"))]
        if bad:
            problems.append(f"{name}: score-derived columns {bad}")
    if not table.drop(columns=["camera"]).equals(scaled.drop(columns=["camera", "scale"])):
        problems.append("the scaled table differs from the plain one in more than the camera")
    if set(table["prompt"]) != set(scaled["prompt"]):
        problems.append("prompts differ between the tables: one registry could not serve both TTM arms")
    f = sel.set_index("uid")["factor"]
    root = Path(data_root)
    for r in scaled.itertuples():
        if abs(float(r.scale) - f[r.uid]) > 1e-4 * f[r.uid]:
            problems.append(f"{r.uid}: table scale {r.scale} vs selection factor {f[r.uid]:.6g}")
        orig = table.set_index("uid").loc[r.uid]
        tgt, ref = np.load(root / orig["camera"]), np.load(root / orig["camera_reference"])
        want = cu.scale_translations(tgt, ref, f[r.uid])
        if not np.allclose(np.load(root / r.camera), want, atol=1e-9):
            problems.append(f"{r.uid}: scaled camera is not scale_translations(original, {f[r.uid]:.4g})")
    return problems


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s1 = sub.add_parser("select")
    s1.add_argument("--ttm", type=Path, required=True, help="folder of <uid>/warp.json (the Phase 3 guides)")
    s1.add_argument("--depthpro", type=Path, required=True, help="depth_pro_check.py's CSV (s_dp_radial)")
    s1.add_argument("--out", type=Path, default=SELECTION)
    for name in ("table", "scaled", "check"):
        p = sub.add_parser(name)
        p.add_argument("--data-root", type=Path, required=True)
    s4 = sub.add_parser("registry")
    s4.add_argument("--data-root", type=Path, required=True, help="holds ttm/<uid>/ (guides)")
    s4.add_argument("--table", type=Path, default=TABLE)
    s4.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    if a.cmd == "select":
        cases = p3_cases()
        sel = select(read_guides(a.ttm, cases["uid"]), pd.read_csv(a.depthpro)[["uid", "s_dp_radial"]], cases)
        problems = check_registered(sel)
        if problems:
            raise SystemExit("selection differs from the registration:\n  " + "\n  ".join(problems))
        dirs = pd.read_csv(ELIGIBLE, usecols=["uid", "dir_primary"])
        sel = sel.merge(dirs, on="uid", how="left")
        sel.to_csv(a.out, index=False)
        print(sel.round(4).to_string(index=False))
        print(f"wrote {a.out}: {len(sel)} cases, matches the registration")
        return 0
    sel = pd.read_csv(SELECTION)
    if a.cmd == "table":
        t = build_table(a.data_root, sel)
        t.to_csv(TABLE, index=False)
        print(f"wrote {TABLE}: {len(t)} rows, {t.prompt.str.strip().nunique()} different prompts")
    elif a.cmd == "scaled":
        df = build_scaled(TABLE, a.data_root, sel, SCALED)
        print(f"wrote {SCALED} and {len(df)} scaled cameras under {a.data_root / SCALED_DIR}")
    elif a.cmd == "registry":
        p3p = _load(HANS_E1 / "p3_prepare.py", "hans_e1_p3_prepare")
        t = pd.read_csv(a.table, dtype=str, keep_default_na=False)
        reg = p3p.registry(t, Path(a.data_root) / "ttm")
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(reg, indent=1) + "\n")
        print(f"registry {a.out}: {len(reg)} guides")
    else:
        problems = check(a.data_root, sel, pd.read_csv(TABLE, dtype=str, keep_default_na=False),
                         pd.read_csv(SCALED, dtype=str, keep_default_na=False))
        if problems:
            raise SystemExit("Phase 5 tables fail:\n  " + "\n  ".join(problems))
        print(f"ok: {N_CASES} rows, {N_CASES} different prompts in both tables; factors match the registration; "
              "scaled cameras = scale_translations(original, factor); no score-derived columns")
    return 0


if __name__ == "__main__":
    sys.exit(main())
