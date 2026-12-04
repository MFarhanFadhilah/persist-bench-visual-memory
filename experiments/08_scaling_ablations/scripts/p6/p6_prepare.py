"""hans_e1 Phase 6 (registered: PREREG.md "Phase 6: depth-matched camera scale + masked-start guidance, confirmation
on PersistBench"): the slots, the case tables, the scaled cameras, the check and the guide registry. No GPU, no
score. Every piece reuses an earlier phase's code (p5/p5_prepare.py's pattern):

  slots     the 20 cases in use, by slot: the drawn selection (p6_selection.csv) with each rule-(a/b/c) replacement
            (p6_replacements.csv) in the slot of the case it replaces, its own values (s, z_input, factor, path,
            stratum) from p6_spares.csv; the generation block by slot (1-7, 8-14, 15-20). With --all, the unused
            spares follow (slots 21-24, no block). -> p6/p6_slots.csv
  table     build_e2c_table.build on the prepared media (<data>/static/<uid>/) + p6_captions.csv (hidden_frames from
            each case's case.json), as Phase 3's spares; no score-derived column. -> p6/p6_cases.csv
  scaled    camera_units.build_table with per-case factors (15 / z_input from the draw), the scaled cameras written
            under <data>/p6_scaled/<uid>/, paths relative to the data root. -> p6/p6_cases_scaled.csv
  check     the rows are the slots' cases, one non-empty prompt each and all different, the same rows in both tables,
            factors = 15 / z_input of the draw, scaled cameras = scale_translations(original, factor), no score column.
  registry  p3_prepare.registry: sha256(prompt) -> the case's Mac-built guide (<data>/ttm/<uid>/), refused unless
            every case's guide passes replacement rule (b) (p6/check_guides.py: not at the edge, s within 5% of the
            draw's). Both tables carry the same prompts, so one registry serves ttm_masked_scale (and x1.0 has none).

    python experiments/08_scaling_ablations/scripts/p6/p6_prepare.py slots
    python experiments/08_scaling_ablations/scripts/p6/p6_prepare.py table --data-root <data>
    python experiments/08_scaling_ablations/scripts/p6/p6_prepare.py scaled --data-root <data>
    python experiments/08_scaling_ablations/scripts/p6/p6_prepare.py check --data-root <data>
    python experiments/08_scaling_ablations/scripts/p6/p6_prepare.py registry --data-root <data> --out <stage>/ttm_registry_p6.json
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

HERE = Path(__file__).resolve().parent                 # experiments/08_scaling_ablations/scripts/p6
HANS_E1 = HERE.parent
SELECTION = HERE / "p6_selection.csv"
SPARES = HERE / "p6_spares.csv"
REPLACEMENTS = HERE / "p6_replacements.csv"
CAPTIONS = HERE / "p6_captions.csv"
SLOTS = HERE / "p6_slots.csv"
TABLE = HERE / "p6_cases.csv"
SCALED = HERE / "p6_cases_scaled.csv"
SCALED_DIR = "p6_scaled"                               # under the data root
SUBSET = "static"
D_ASSUMED = 15.0
N_CASES = 20
BLOCKS = ((1, 7), (8, 14), (15, 20))                   # registered generation blocks, by slot
TOL_S = 0.05                                           # rule (b): guide s within 5% of the draw's s
SCORE_DERIVED = ["pool"]
PROMPT_SOURCE = "notebooks/hans_e1/p6/p6_captions.csv (drafted by Claude Code from input frames, reviewed by Hans)"
SLOT_COLUMNS = ["slot", "block", "uid", "role", "replaces", "category", "path", "path_stratum", "s", "z_input",
                "factor"]


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def block_of(slot: int) -> int | None:
    return next((i for i, (a, b) in enumerate(BLOCKS, 1) if a <= slot <= b), None)


# ------------------------------------------------------------------ slots
def slots(selection: pd.DataFrame, spares: pd.DataFrame, replacements: pd.DataFrame,
          include_unused: bool = False) -> pd.DataFrame:
    """The cases in use by slot (rank), replacements in the replaced case's slot; optionally the unused spares."""
    sel = selection.sort_values("rank").reset_index(drop=True)
    sp = spares.sort_values("rank").reset_index(drop=True)
    by_uid = pd.concat([sel, sp]).set_index("uid")
    swap = dict(zip(replacements["uid"], replacements["replaced_by"]))
    bad = [u for u in swap if u not in set(sel["uid"])]
    bad += [v for v in swap.values() if v not in set(sp["uid"])]
    if bad or len(set(swap.values())) != len(swap):
        raise ValueError(f"replacements must map selected cases to distinct spares: {bad or swap}")
    rows = []
    for r in sel.itertuples():
        uid = swap.get(r.uid, r.uid)
        rows.append({"slot": int(r.rank), "uid": uid, "role": "replacement" if uid != r.uid else "selection",
                     "replaces": r.uid if uid != r.uid else ""})
    if include_unused:
        unused = [u for u in sp["uid"] if u not in set(swap.values())]
        rows += [{"slot": N_CASES + i, "uid": u, "role": "unused spare", "replaces": ""}
                 for i, u in enumerate(unused, 1)]
    t = pd.DataFrame(rows)
    t["block"] = [block_of(s) if s <= N_CASES else None for s in t["slot"]]
    for c in ("category", "path", "path_stratum", "s", "z_input", "factor"):
        t[c] = [by_uid.loc[u, c] for u in t["uid"]]
    t["block"] = t["block"].astype("Int64")
    return t[SLOT_COLUMNS]


def in_use(slot_table: pd.DataFrame) -> pd.DataFrame:
    return slot_table[slot_table["slot"] <= N_CASES].reset_index(drop=True)


def read_slots(path: Path = SLOTS) -> pd.DataFrame:
    t = pd.read_csv(path, dtype={"uid": str, "replaces": str})
    t["replaces"] = t["replaces"].fillna("")
    return t


# ------------------------------------------------------------------ tables
def build_table(data_root: Path, uids: list[str], captions: Path = CAPTIONS) -> pd.DataFrame:
    e2c = _load(HANS_E1.parents[1] / "_shared" / "build_e2c_table.py", "hans_e1_build_e2c_table")
    with tempfile.TemporaryDirectory() as tmp:
        sel = Path(tmp) / "selection.csv"
        pd.DataFrame({"uid": uids, "subset": SUBSET, "pick": "chosen", "role": "", "cell": ""}).to_csv(sel, index=False)
        t = e2c.build(sel, data_root, captions)
    t["prompt_source"] = PROMPT_SOURCE
    t = t.drop(columns=[c for c in ("role", "cell", *SCORE_DERIVED) if c in t.columns])
    return t.set_index("uid").loc[uids].reset_index()            # slot order


def relative_to(path: str, root: Path) -> str:
    p = Path(path)
    return str(p.resolve().relative_to(Path(root).resolve())) if p.is_absolute() else path


def build_scaled(table: Path, data_root: Path, factors: dict[str, float], out_table: Path) -> pd.DataFrame:
    cu = _load(HANS_E1.parents[1] / "_shared" / "camera_units.py", "hans_e1_camera_units")
    with tempfile.TemporaryDirectory() as tmp:
        df = cu.build_table(table, data_root, 1.0, Path(data_root) / SCALED_DIR, Path(tmp) / "scaled.csv",
                            scales=factors)
    df["camera"] = [relative_to(c, data_root) for c in df["camera"]]
    out_table.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_table, index=False)
    return df


# ------------------------------------------------------------------ check
def check(data_root: Path, slot_table: pd.DataFrame, table: pd.DataFrame, scaled: pd.DataFrame) -> list[str]:
    cu = _load(HANS_E1.parents[1] / "_shared" / "camera_units.py", "hans_e1_camera_units")
    use = in_use(slot_table)
    problems = []
    if len(use) != N_CASES or use["uid"].duplicated().any() or sorted(use["slot"]) != list(range(1, N_CASES + 1)):
        problems.append(f"slots: {len(use)} cases in use, need slots 1-{N_CASES} with distinct uids")
    want_f = D_ASSUMED / use["z_input"].astype(float)
    if not np.allclose(use["factor"].astype(float), want_f, rtol=1e-5):   # the draw writes 6 significant figures
        problems.append("slots: factor is not 15 / z_input")
    for name, t in (("table", table), ("scaled", scaled)):
        prompts = t["prompt"].astype(str).str.strip()
        if len(t) != N_CASES or prompts.nunique() != N_CASES or (prompts == "").any():
            problems.append(f"{name}: {len(t)} rows, {prompts.nunique()} different non-empty prompts")
        if list(t["uid"]) != list(use["uid"]):
            problems.append(f"{name}: rows are not the 20 cases in use in slot order")
        bad = [c for c in t.columns if c in SCORE_DERIVED or c.startswith(("rcm_", "gen3c_", "object_permanence",
                                                                           "motion_continuity", "appearance"))]
        if bad:
            problems.append(f"{name}: score-derived columns {bad}")
    if not table.drop(columns=["camera"]).equals(scaled.drop(columns=["camera", "scale"])):
        problems.append("the scaled table differs from the plain one in more than the camera")
    f = use.set_index("uid")["factor"].astype(float)
    root = Path(data_root)
    plain = table.set_index("uid")
    for r in scaled.itertuples():
        if r.uid not in f:
            continue
        if abs(float(r.scale) - f[r.uid]) > 1e-4 * f[r.uid]:
            problems.append(f"{r.uid}: table scale {r.scale} vs factor {f[r.uid]:.6g}")
        orig = plain.loc[r.uid]
        tgt, ref = np.load(root / orig["camera"]), np.load(root / orig["camera_reference"])
        if not np.allclose(np.load(root / r.camera), cu.scale_translations(tgt, ref, f[r.uid]), atol=1e-9):
            problems.append(f"{r.uid}: scaled camera is not scale_translations(original, {f[r.uid]:.4g})")
    return problems


# ------------------------------------------------------------------ registry
def rule_b(guides: Path, slot_table: pd.DataFrame) -> list[str]:
    """Cases whose guide is missing or fails replacement rule (b), as registered."""
    bad = []
    for r in in_use(slot_table).itertuples():
        w = Path(guides) / r.uid / "warp.json"
        if not w.is_file():
            bad.append(f"{r.uid}: no guide")
            continue
        j = json.loads(w.read_text())
        ratio = float(j["depth_scale"]) / float(r.s)
        if bool(j["scale_at_edge"]) or abs(ratio - 1) > TOL_S:
            bad.append(f"{r.uid}: rule (b) fails (at_edge {j['scale_at_edge']}, guide s / draw s = {ratio:.3f})")
    return bad


def registry(table: pd.DataFrame, guides: Path, slot_table: pd.DataFrame) -> dict:
    bad = rule_b(guides, slot_table)
    if bad:
        raise SystemExit("no registry until every case's guide passes rule (b):\n  " + "\n  ".join(bad))
    p3p = _load(HANS_E1 / "p3_prepare.py", "hans_e1_p3_prepare")
    return p3p.registry(table, Path(guides))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s0 = sub.add_parser("slots")
    s0.add_argument("--all", action="store_true", help="also list the unused spares (slots 21-24)")
    for name in ("table", "scaled", "check"):
        sub.add_parser(name).add_argument("--data-root", type=Path, required=True)
    s4 = sub.add_parser("registry")
    s4.add_argument("--data-root", type=Path, required=True, help="holds ttm/<uid>/ (the Mac-built guides)")
    s4.add_argument("--table", type=Path, default=SCALED)
    s4.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    if a.cmd == "slots":
        rep = pd.read_csv(REPLACEMENTS) if REPLACEMENTS.is_file() else pd.DataFrame(columns=["uid", "replaced_by"])
        t = slots(pd.read_csv(SELECTION), pd.read_csv(SPARES), rep, include_unused=a.all)
        t.to_csv(SLOTS, index=False)
        print(t.round(3).to_string(index=False))
        blocks = {int(k): int(v) for k, v in in_use(t).block.value_counts().sort_index().items()}
        print(f"wrote {SLOTS}: {len(in_use(t))} cases in use, cases per block {blocks}")
        return 0
    st = read_slots()
    uids = in_use(st)["uid"].tolist()
    if a.cmd == "table":
        t = build_table(a.data_root, uids)
        t.to_csv(TABLE, index=False)
        print(f"wrote {TABLE}: {len(t)} rows, {t.prompt.str.strip().nunique()} different prompts")
    elif a.cmd == "scaled":
        f = dict(zip(in_use(st)["uid"], in_use(st)["factor"].astype(float)))
        df = build_scaled(TABLE, a.data_root, f, SCALED)
        print(f"wrote {SCALED} and {len(df)} scaled cameras under {a.data_root / SCALED_DIR}")
    elif a.cmd == "registry":
        t = pd.read_csv(a.table, dtype=str, keep_default_na=False)
        reg = registry(t, Path(a.data_root) / "ttm", st)
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(reg, indent=1) + "\n")
        print(f"registry {a.out}: {len(reg)} guides, all passing rule (b)")
    else:
        problems = check(a.data_root, st, pd.read_csv(TABLE, dtype=str, keep_default_na=False),
                         pd.read_csv(SCALED, dtype=str, keep_default_na=False))
        if problems:
            raise SystemExit("Phase 6 tables fail:\n  " + "\n  ".join(problems))
        print(f"ok: {N_CASES} cases in slot order, {N_CASES} different prompts in both tables; factors = 15 / z_input; "
              "scaled cameras = scale_translations(original, factor); no score-derived columns")
    return 0


if __name__ == "__main__":
    sys.exit(main())
