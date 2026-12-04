"""hans_e1 Time-to-Move Phase 3: the case table, the guide registry and the rule (b) gate. No GPU. Used by
p3_runpod.sh; each piece is the one an earlier phase used, pointed at the 24 Phase 3 cases (p3_read.cases()).

  table     dev rows: dev.csv's own rows with prompts from data/cases/captions.csv, through
            scripts/case_table_with_captions.py's with_captions (as ttm_p2.ipynb cell 6 does for its dev cases);
            spare rows: build_e2c_table.build on the prepared media and p3_captions.csv (hidden_frames from each
            case's case.json). Refuses anything but 24 rows with 24 different, non-empty prompts: the guide
            registry keys on the prompt.
  registry  sha256(prompt.strip()) -> that case's guide, as ttm_p2.ipynb cell 6 (ttm_loader.prompt_key). A clip
            whose prompt has no entry would run silently as plain ReCamMaster, so every case must have one.
  gate      rule (b): a case whose depth-scale fit is at the edge of its range (warp.json scale_at_edge) is
            replaced before any clip. Lists depth_scale / sharpness / at_edge per case; exit 1 names the edge cases.

    python experiments/08_scaling_ablations/scripts/p3_prepare.py table --data-root /workspace/p3/data --out /root/stage/p3_cases.csv
    python experiments/08_scaling_ablations/scripts/p3_prepare.py registry --table /root/stage/p3_cases.csv --guides /workspace/p3/data/ttm \
        --out /root/stage/ttm_registry_p3.json
    python experiments/08_scaling_ablations/scripts/p3_prepare.py gate --guides /workspace/p3/data/ttm
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import tempfile
from pathlib import Path

import pandas as pd

HERE = Path(__file__).parent
REPO = HERE.resolve().parents[2]
CAPTIONS = REPO / "data" / "cases" / "captions.csv"
DEV_TABLE = REPO / "data" / "cases" / "dev.csv"
P3_CAPTIONS = HERE / "p3_captions.csv"
SUBSET = "static"


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _p3_read():
    return _load(HERE / "p3_read.py", "hans_e1_p3_read")


def prompt_key(prompt: str) -> str:
    """The key ttm_loader looks a clip's guide up by (its own function; it imports only numpy at load)."""
    return _load(HERE / "ttm_loader.py", "hans_e1_ttm_loader").prompt_key(prompt)


def table(data_root: Path, cases: pd.DataFrame, dev_table: Path = DEV_TABLE, captions: Path = CAPTIONS,
          p3_captions: Path = P3_CAPTIONS) -> pd.DataFrame:
    dev_uids = cases.loc[cases["source"] == "dev", "uid"].tolist()
    spare = cases[cases["source"] == "spare"]
    ctc = _load(REPO / "scripts" / "case_table_with_captions.py", "case_table_with_captions")
    dev = ctc.with_captions(pd.read_csv(dev_table), pd.read_csv(captions), dev_uids)
    e2c = _load(HERE.resolve().parents[1] / "_shared" / "build_e2c_table.py", "hans_e1_build_e2c_table")
    with tempfile.TemporaryDirectory() as tmp:
        sel = Path(tmp) / "selection.csv"
        pd.DataFrame({"uid": spare["uid"], "subset": SUBSET, "pick": "chosen", "role": spare["stratum"],
                      "cell": ""}).to_csv(sel, index=False)
        sp = e2c.build(sel, data_root, p3_captions)
    sp["split"] = "spare"
    sp["prompt_source"] = ("notebooks/hans_e1/p3_captions.csv (drafted by Claude Code from the input video's "
                           "frames only, reviewed by Hans)")
    t = pd.concat([dev, sp.drop(columns=["role", "cell"])], ignore_index=True).fillna("")
    problems = []
    if sorted(t["uid"]) != sorted(cases["uid"]):
        problems.append(f"table uids differ from the Phase 3 cases: {sorted(set(t.uid) ^ set(cases.uid))}")
    prompts = t["prompt"].astype(str).str.strip()
    if (prompts == "").any():
        problems.append(f"empty prompt: {t.loc[prompts == '', 'uid'].tolist()}")
    if prompts.nunique() != len(t) or len(t) != len(cases):
        problems.append(f"{prompts.nunique()} different prompts for {len(t)} rows; need one per case")
    for r in t.itertuples():
        if not (Path(data_root) / r.source_video).is_file():
            problems.append(f"{r.uid}: no {r.source_video} under {data_root}")
    if problems:
        raise SystemExit("cannot build the Phase 3 table:\n  " + "\n  ".join(problems))
    return t


def registry(t: pd.DataFrame, guides: Path) -> dict:
    reg, missing = {}, []
    for r in t.itertuples():
        video, mask = Path(guides) / r.uid / "warp.mp4", Path(guides) / r.uid / "warp_mask.npz"
        if not (video.is_file() and mask.is_file()):
            missing.append(r.uid)
        reg[prompt_key(r.prompt)] = {"uid": r.uid, "video": str(video), "mask": str(mask)}
    if missing:
        raise SystemExit(f"guide missing for {missing}: run the guides step")
    if len(reg) != len(t):
        raise SystemExit(f"{len(reg)} registry keys for {len(t)} cases: prompts collide")
    return reg


def gate(guides: Path, uids: list[str]) -> tuple[pd.DataFrame, list[str]]:
    rows = []
    for u in uids:
        f = Path(guides) / u / "warp.json"
        rec = json.loads(f.read_text()) if f.is_file() else {}
        rows.append({"uid": u, "depth_scale": rec.get("depth_scale"), "sharpness": rec.get("scale_sharpness"),
                     "at_edge": rec.get("scale_at_edge"), "guide": "ok" if rec else "MISSING"})
    t = pd.DataFrame(rows)
    bad = t.loc[(t["guide"] != "ok") | (t["at_edge"] == True), "uid"].tolist()  # noqa: E712 (None-safe)
    return t, bad


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    a1 = sub.add_parser("table")
    a1.add_argument("--data-root", type=Path, required=True)
    a1.add_argument("--out", type=Path, required=True)
    a2 = sub.add_parser("registry")
    a2.add_argument("--table", type=Path, required=True)
    a2.add_argument("--guides", type=Path, required=True)
    a2.add_argument("--out", type=Path, required=True)
    a3 = sub.add_parser("gate")
    a3.add_argument("--guides", type=Path, required=True)
    a = ap.parse_args(argv)
    cases = _p3_read().cases()
    if a.cmd == "table":
        t = table(a.data_root, cases)
        a.out.parent.mkdir(parents=True, exist_ok=True)
        t.to_csv(a.out, index=False)
        print(f"wrote {a.out}: {len(t)} cases, {t.prompt.str.strip().nunique()} different prompts")
        print(t[["uid", "split", "hidden_frames"]].to_string(index=False))
    elif a.cmd == "registry":
        t = pd.read_csv(a.table, dtype=str, keep_default_na=False)
        reg = registry(t, a.guides)
        a.out.write_text(json.dumps(reg, indent=1) + "\n")
        print(f"registry {a.out}: {len(reg)} guides")
    else:
        t, bad = gate(a.guides, cases["uid"].tolist())
        print(t.to_string(index=False))
        if bad:
            print(f"\nRULE (b) STOP: {len(bad)} case(s) at the edge of the depth-scale range or without a guide: "
                  + ", ".join(bad) + "\nReplace each by the next alternate of its stratum (p3_replacements.csv) "
                  "before any clip.")
            return 1
        print(f"\nrule (b): all {len(t)} depth-scale fits inside their range")
    return 0


if __name__ == "__main__":
    sys.exit(main())
