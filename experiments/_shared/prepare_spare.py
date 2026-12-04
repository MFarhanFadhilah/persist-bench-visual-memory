"""Prepare media for spare cases that are in neither dev.csv nor test_candidates.csv (hans_e1). CPU only.

    python experiments/_shared/prepare_spare.py --uids <uid> [<uid> ...]      # subset static

1. Official visibility labels for exactly these uids, rebuilt from the Hugging Face annotations with
   scripts/rebuild_visibility.py's functions (not its rebuild_list.csv), written to
   <visibility-out>/static/<uid>/visibility_dict.npy. As in that script: where a real file exists under --real it
   must be reproduced exactly (then the real file is copied), otherwise nothing is written.
2. Media for the same uids with vmem.data.prepare's own functions, from the first archive, into <out>. Identical to
   ``python -m vmem.data.prepare --archive ... --visibility ... --uids ...`` except that the dev/test table check is
   skipped (prepare.py:60, 145-151, 182-190): these cases are not in those tables, and no table is written or read
   for them (with --uids, prepare.py never writes the tables either).

Defaults: --archive ~/pb_archive/motion_persistence_v7_sampled_2k, --metadata ~/pb_hf_meta,
--real ~/pb_archive_v2/persistbench_data, --visibility-out ~/pb_visibility_spare, --out ~/pb_prepared_spare.
"""
from __future__ import annotations

import argparse
import importlib.util
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from vmem.data import captions as caps
from vmem.data.archive import ArchiveCase, missing_files
from vmem.data.prepare import prepare_case
from vmem.data.visibility import load, schedule

REPO = Path(__file__).resolve().parents[2]
SUBSET = "static"

# scripts/ is not a package: load rebuild_visibility.py by path (it only defines functions; main() is guarded).
_spec = importlib.util.spec_from_file_location("rebuild_visibility", REPO / "scripts" / "rebuild_visibility.py")
rebuild = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rebuild)


def rebuild_labels(uids: list[str], metadata: Path, real_root: Path, out: Path) -> pd.DataFrame:
    """Step 1. The per-case loop and the write are the body of rebuild_visibility.main(), which is not a function
    of its own: copied from scripts/rebuild_visibility.py lines 66-83 (rebuild, compare with real files),
    86-95 (refuse unless every real file is reproduced) and 99-110 (write), with the case list = ``uids``."""
    ann = rebuild.load_annotations(metadata)
    rows, built = [], {}
    for u in uids:
        s = SUBSET
        if (s, u) not in ann.index:
            raise SystemExit(f"{s}/{u}: not in the Hugging Face annotations under {metadata}")
        r = ann.loc[(s, u)]
        n = int(r.frame_count)
        built[(s, u)] = rebuild.make_dict(n, r.window_ratio, r.window_move_ratio)
        real = real_root / s / u / "visibility_dict.npy"
        if real.is_file():
            d = load(real)
            v = np.asarray(d["view_0_visibility"], dtype=np.float32)
            same = len(v) == n and np.array_equal(v, schedule(n, r.window_ratio, r.window_move_ratio))
            rows.append({"subset": s, "uid": u, "source": "real", "frames": n, "rebuild_matches_real": same})
        else:
            rows.append({"subset": s, "uid": u, "source": "rebuilt", "frames": n})
    rep = pd.DataFrame(rows)
    checked = rep[rep.source == "real"]
    if len(checked) and not checked.rebuild_matches_real.astype(bool).all():
        print(checked.to_string(index=False))
        raise SystemExit("rebuild does not match the real files: nothing written")
    for r in rep.itertuples():
        dst = out / r.subset / r.uid / "visibility_dict.npy"
        dst.parent.mkdir(parents=True, exist_ok=True)
        if r.source == "real":
            shutil.copyfile(real_root / r.subset / r.uid / "visibility_dict.npy", dst)
        else:
            np.save(dst, built[(r.subset, r.uid)], allow_pickle=True)
    out.mkdir(parents=True, exist_ok=True)
    rep.to_csv(out / "visibility_sources.csv", index=False)
    print(rep.to_string(index=False))
    print(f"wrote {len(rep)} visibility files under {out}")
    return rep


def prepare_media(uids: list[str], archive: Path, vis_root: Path, out: Path, overwrite: bool = False) -> pd.DataFrame:
    """Step 2: vmem.data.prepare.main()'s path for --uids, minus the table check (prepare.py:145-151, 182-190).
    The coverage check (prepare.py:152-158) and the per-case call (prepare.py:160-170) are kept as they are."""
    gaps = {(SUBSET, u): missing_files(archive, SUBSET, u) for u in uids}
    gaps = {k: v for k, v in gaps.items() if v}
    if gaps:
        for (s, u), files in gaps.items():
            print(f"  missing {s}/{u}: {files}")
        raise SystemExit("fix coverage first: these cases are incomplete in the archive")
    captions = caps.read_captions(REPO / caps.CAPTIONS)
    rows = []
    for i, u in enumerate(uids, 1):
        case = ArchiveCase.open(archive, SUBSET, u)
        feats = prepare_case(case, out, overwrite, vis_root, caps.caption_record(captions, SUBSET, u))
        rows.append({"subset": SUBSET, "uid": u, **feats})
        print(f"[{i}/{len(uids)}] {SUBSET}/{u}: hidden {feats['hidden_frames']} ({feats['visibility_source']}), "
              f"out of view {feats['out_of_view_frames']}, turn {feats['turn_away_max_deg']} deg")
    return pd.DataFrame(rows)


def main(argv: list[str] | None = None) -> int:
    home = Path("~").expanduser()
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--uids", nargs="+", required=True, help="static-subset uids")
    ap.add_argument("--archive", type=Path, default=home / "pb_archive" / "motion_persistence_v7_sampled_2k")
    ap.add_argument("--metadata", type=Path, default=home / "pb_hf_meta", help="Hugging Face annotations dir")
    ap.add_argument("--download", action="store_true", help="fetch the annotations first (small, no videos)")
    ap.add_argument("--real", type=Path, default=home / "pb_archive_v2" / "persistbench_data",
                    help="Guangzhao's folders with real visibility_dict.npy files, to check the rebuild against")
    ap.add_argument("--visibility-out", type=Path, default=home / "pb_visibility_spare")
    ap.add_argument("--out", type=Path, default=home / "pb_prepared_spare")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args(argv)
    a = argparse.Namespace(**{k: v.expanduser() if isinstance(v, Path) else v for k, v in vars(a).items()})
    if a.download:
        rebuild.download(a.metadata)
    rebuild_labels(a.uids, a.metadata, a.real, a.visibility_out)
    prepare_media(a.uids, a.archive, a.visibility_out, a.out, a.overwrite)
    print(f"media for {len(a.uids)} case(s) in {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
