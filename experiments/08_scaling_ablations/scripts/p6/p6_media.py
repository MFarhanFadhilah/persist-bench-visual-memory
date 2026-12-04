"""hans_e1 Phase 6, checklist step 3: media + scoring dataset for the 20 drawn cases and 6 spares. CPU only, Mac.

As Phase 3's spares, with the same functions, case by case so that one failure does not stop the others:
  media    prepare_spare.py's rebuild_labels + prepare_media (vmem.data.prepare's own prepare_case) per uid,
           into <data>/static/<uid>/ (visibility files into --visibility, as Phase 3: ~/pb_visibility_spare);
  dataset  vmem.data.scoring_dataset.build_cases per uid, then write_index (the release data.db with only our
           rows) and check (PersistBench's own loader) on everything that built.
A case that fails either step is listed in <out>/p6_media_report.csv with the error; replacement rule (a) is then
applied by hand in p6/p6_replacements.csv. Nothing here reads a score.

    python experiments/08_scaling_ablations/scripts/p6/p6_media.py            # defaults below
"""
from __future__ import annotations

import argparse
import importlib.util
import sys
import traceback
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
HANS_E1 = HERE.parent
REPO = HANS_E1.parents[2]
SUBSET = "static"


def _prepare_spare():
    spec = importlib.util.spec_from_file_location("prepare_spare", HANS_E1.parents[1] / "_shared" / "prepare_spare.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def uids() -> list[str]:
    sel = pd.read_csv(HERE / "p6_selection.csv", dtype=str).sort_values("rank", key=lambda r: r.astype(int))
    sp = pd.read_csv(HERE / "p6_spares.csv", dtype=str).sort_values("rank", key=lambda r: r.astype(int))
    return [*sel.uid, *sp.uid]


def main(argv: list[str] | None = None) -> int:
    home = Path("~").expanduser()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=home / "hans_e1_runpod" / "p6" / "data")
    ap.add_argument("--visibility", type=Path, default=home / "pb_visibility_spare")
    ap.add_argument("--archive", type=Path, default=home / "pb_archive" / "motion_persistence_v7_sampled_2k")
    ap.add_argument("--v2", type=Path, default=home / "pb_archive_v2" / "persistbench_data")
    ap.add_argument("--metadata", type=Path, default=home / "pb_hf_meta")
    ap.add_argument("--out", type=Path, default=home / "pb_p6_dataset")
    a = ap.parse_args(argv)
    sys.path.insert(0, str(REPO))
    from vmem.data.scoring_dataset import build_cases, check, write_index

    ps = _prepare_spare()
    rows, ok = [], []
    for i, u in enumerate(uids(), 1):
        rec = {"uid": u, "media": "", "dataset": "", "error": ""}
        try:
            ps.rebuild_labels([u], a.metadata, a.v2, a.visibility)
            ps.prepare_media([u], a.archive, a.visibility, a.data)
            rec["media"] = "ok"
            one = pd.DataFrame({"subset": [SUBSET], "uid": [u]})
            src = build_cases(one, a.v2, a.archive, a.visibility, a.out)
            rec["dataset"] = "ok"
            rec["source"] = src.source.iloc[0] if "source" in src else ""
            ok.append(u)
        except (Exception, SystemExit) as e:                      # noqa: BLE001 -- one case must not stop the rest
            rec["error"] = f"{type(e).__name__}: {e}".splitlines()[0][:300]
            traceback.print_exc()
        rows.append(rec)
        print(f"[{i}/26] {u}: media {rec['media'] or 'FAIL'}, dataset {rec['dataset'] or 'FAIL'}")
    rep = pd.DataFrame(rows)
    a.out.mkdir(parents=True, exist_ok=True)
    rep.to_csv(a.out / "p6_media_report.csv", index=False)
    cases = pd.DataFrame({"subset": SUBSET, "uid": ok})
    n = write_index(a.metadata / "data.db", a.out, cases)
    rep[rep.dataset == "ok"][["uid", "source"]].assign(subset=SUBSET).to_csv(a.out / "sources.csv", index=False)
    problems = check(a.out)
    for p in problems:
        print("  PROBLEM:", p)
    print(f"media ok {int((rep.media == 'ok').sum())}/26, dataset ok {len(ok)}/26, data.db rows {n}, "
          f"check problems {len(problems)}")
    return 1 if problems or len(ok) < len(rep) else 0


if __name__ == "__main__":
    sys.exit(main())
