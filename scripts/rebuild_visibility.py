"""Rebuild official visibility_dict.npy files from the public PersistBench metadata.

    pip install huggingface_hub pyarrow
    python scripts/rebuild_visibility.py --real ~/pb_archive_v2/persistbench_data \\
        --out ~/pb_visibility [--metadata ~/pb_hf_meta] [--download]

1. --download fetches only the annotation tables from Hugging Face
   (therealguangzhaohe/PersistBenchDataset, annotations/**: small, no videos, no YouTube).
2. For every case in data/cases/rebuild_list.csv, rebuild view_0_visibility from the
   case's window_ratio and window_move_ratio (vmem.data.visibility.schedule).
3. Check: every case that has a real file under --real must be reproduced exactly,
   frame for frame. If even one differs, nothing is written.
4. Write --out/<subset>/<uid>/visibility_dict.npy for all cases: real files copied as they
   are, the rest rebuilt. Plus --out/visibility_sources.csv saying which is which.
"""
import argparse
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from vmem.data.visibility import load, make_dict, schedule

REPO_ID = "therealguangzhaohe/PersistBenchDataset"
ID_COLS = ("id", "uid", "case_id")
NEED = ("subset", "window_ratio", "window_move_ratio", "frame_count")


def download(dest: Path) -> None:
    from huggingface_hub import snapshot_download

    snapshot_download(repo_id=REPO_ID, repo_type="dataset", local_dir=str(dest),
                      allow_patterns=["annotations/**", "README.md"])


def load_annotations(meta: Path) -> pd.DataFrame:
    files = sorted(meta.glob("annotations/**/*.parquet"))
    if not files:
        raise SystemExit(f"no annotations/**/*.parquet under {meta} (use --download)")
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    idc = next((c for c in ID_COLS if c in df.columns), None)
    missing = [c for c in NEED if c not in df.columns]
    if idc is None or missing:
        raise SystemExit(f"unexpected annotation columns {list(df.columns)}; need an id column and {NEED}")
    df = df.rename(columns={idc: "uid"})
    print(f"{len(df)} annotation rows from {len(files)} files; subsets {df.subset.value_counts().to_dict()}")
    if df.duplicated(["subset", "uid"]).any():
        raise SystemExit("duplicate (subset, id) rows in the annotations")
    return df.set_index(["subset", "uid"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", required=True, type=Path, help="Guangzhao's folders with visibility_dict.npy")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--metadata", type=Path, default=Path("~/pb_hf_meta").expanduser())
    ap.add_argument("--download", action="store_true")
    ap.add_argument("--cases", type=Path, default=Path("data/cases/rebuild_list.csv"))
    a = ap.parse_args()
    if a.download:
        download(a.metadata)
    ann = load_annotations(a.metadata)
    cases = pd.read_csv(a.cases)

    rows, built = [], {}
    for s, u in zip(cases.subset, cases.uid):
        if (s, u) not in ann.index:
            rows.append({"subset": s, "uid": u, "source": "missing", "note": "not in HF annotations"})
            continue
        r = ann.loc[(s, u)]
        n = int(r.frame_count)
        built[(s, u)] = make_dict(n, r.window_ratio, r.window_move_ratio)
        real = a.real / s / u / "visibility_dict.npy"
        if real.is_file():
            d = load(real)
            v = np.asarray(d["view_0_visibility"], dtype=np.float32)
            same = len(v) == n and np.array_equal(v, schedule(n, r.window_ratio, r.window_move_ratio))
            rows.append({"subset": s, "uid": u, "source": "real", "frames": n, "rebuild_matches_real": same,
                         "d_window_ratio": float(d["window_ratio"]) - float(r.window_ratio),
                         "d_window_move_ratio": float(d["window_move_ratio"]) - float(r.window_move_ratio)})
        else:
            rows.append({"subset": s, "uid": u, "source": "rebuilt", "frames": n})
    rep = pd.DataFrame(rows)
    print(rep.groupby("source").size().to_string())
    checked = rep[rep.source == "real"].copy()
    checked["rebuild_matches_real"] = checked["rebuild_matches_real"].astype(bool)
    ok = bool(checked.rebuild_matches_real.all()) if len(checked) else False
    print(f"rebuild reproduces real files exactly: {int(checked.rebuild_matches_real.sum())}/{len(checked)}")
    if len(checked):
        print(f"max |d window_ratio| {checked.d_window_ratio.abs().max():.2e}, "
              f"max |d window_move_ratio| {checked.d_window_move_ratio.abs().max():.2e}")
    if not ok:
        print(checked[~checked.rebuild_matches_real].to_string(index=False))
        raise SystemExit("rebuild does not match the real files: nothing written")
    if (rep.source == "missing").any():
        print(rep[rep.source == "missing"].to_string(index=False))

    for r in rep.itertuples():
        if r.source == "missing":
            continue
        dst = a.out / r.subset / r.uid / "visibility_dict.npy"
        dst.parent.mkdir(parents=True, exist_ok=True)
        if r.source == "real":
            shutil.copyfile(a.real / r.subset / r.uid / "visibility_dict.npy", dst)
        else:
            np.save(dst, built[(r.subset, r.uid)], allow_pickle=True)
    a.out.mkdir(parents=True, exist_ok=True)
    rep.to_csv(a.out / "visibility_sources.csv", index=False)
    print(f"wrote {int((rep.source != 'missing').sum())} visibility files under {a.out}")


if __name__ == "__main__":
    main()
