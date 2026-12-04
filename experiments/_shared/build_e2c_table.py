"""hans_e1: write e2c_cases.csv, the E2C case table, from the selection, the prepared media and the captions.

Same columns as step5_cases.csv (paths relative to paths.data_root), plus ``role`` (failure / kept) and ``cell``
(path bin x direction) from select_cases.py. ``hidden_frames`` comes from each case's case.json as written by
prepare_spare.py (vmem.data.prepare's features), so the table cannot disagree with the media.

    python experiments/_shared/build_e2c_table.py --selection ~/e3_candidates.csv --prepared ~/pb_prepared_spare \
        --captions experiments/07_translation_downscaling/scripts/e2c_captions.csv --out experiments/07_translation_downscaling/scripts/e2c_cases.csv
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

SUBSET = "static"
PROMPT_SOURCE = ("notebooks/hans_e1/e2c_captions.csv (drafted by Claude Code from the input video's frames only, "
                 "reviewed by Hans)")
COLUMNS = ["uid", "subset", "split", "prompt", "source_video", "camera", "source_mask", "reference_mask",
           "hidden_frames", "pool", "camera_reference", "prompt_source", "role", "cell"]


def build(selection: Path, prepared: Path, captions: Path) -> pd.DataFrame:
    sel = pd.read_csv(selection)
    sel = sel[sel["pick"] == "chosen"]
    caps = pd.read_csv(captions, dtype=str, keep_default_na=False).set_index("uid")["prompt"]
    problems, rows = [], []
    for r in sel.itertuples(index=False):
        if r.subset != SUBSET:
            problems.append(f"{r.uid}: subset {r.subset}, expected {SUBSET}")
            continue
        case_json = Path(prepared).expanduser() / SUBSET / r.uid / "case.json"
        prompt = caps.get(r.uid, "").strip()
        if not case_json.is_file():
            problems.append(f"{r.uid}: no {case_json} (run prepare_spare.py)")
            continue
        if not prompt:
            problems.append(f"{r.uid}: no caption in {captions}")
            continue
        hidden = json.loads(case_json.read_text()).get("hidden_frames", "")
        if not hidden:
            problems.append(f"{r.uid}: case.json has no hidden_frames")
            continue
        rel = f"{SUBSET}/{r.uid}"
        rows.append({"uid": r.uid, "subset": SUBSET, "split": "spare", "prompt": prompt,
                     "source_video": f"{rel}/source.mp4", "camera": f"{rel}/target_c2w.npy",
                     "source_mask": f"{rel}/source_mask.npz", "reference_mask": f"{rel}/reference_mask.npz",
                     "hidden_frames": hidden, "pool": "", "camera_reference": f"{rel}/input_c2w.npy",
                     "prompt_source": PROMPT_SOURCE, "role": r.role, "cell": r.cell})
    if problems:
        raise SystemExit("cannot build e2c_cases.csv:\n  " + "\n  ".join(problems))
    return pd.DataFrame(rows, columns=COLUMNS)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--selection", type=Path, required=True, help="select_cases.py's output")
    ap.add_argument("--prepared", type=Path, required=True, help="prepare_spare.py's --out")
    ap.add_argument("--captions", type=Path, required=True, help="uid,prompt")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    t = build(a.selection, a.prepared, a.captions)
    t.to_csv(a.out, index=False)
    print(f"wrote {len(t)} cases -> {a.out}: {t.role.value_counts().to_dict()}")
    print(t[["uid", "role", "cell", "hidden_frames"]].to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
