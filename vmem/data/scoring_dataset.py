"""The scoring dataset (H8): our cases in PersistBench's own layout, so its evaluator can score our
clips. CPU only; build on a laptop, then copy to ``paths.dataset_root`` on the volume. Owner: Hans.

    python -m vmem.data.scoring_dataset \\
        --v2 ~/pb_archive_v2/persistbench_data \\
        --v7 ~/pb_archive/motion_persistence_v7_sampled_2k \\
        --visibility ~/pb_visibility --db ~/pb_hf_meta/data.db --out ~/pb_scoring_dataset

Why a second copy of the cases: generation reads our 81-frame media (``vmem.data.prepare``), but
``persistbench evaluate`` takes the reference frames, the masks and the visibility from its own
dataset, in its own layout (``extern/PersistBench/docs/data-format.md``):

    <root>/data.db                                   index; this one holds only our cases
    <root>/<subset>/<uid>/view_0/frames/frame_0000.png ...   input view, the case's own T frames
    <root>/<subset>/<uid>/view_0/masks/mask_0000.png ...
    <root>/<subset>/<uid>/view_0/camera_params.npy
    <root>/<subset>/<uid>/center/{frames,masks}/..., camera_params.npy   reference view
    <root>/<subset>/<uid>/visibility_dict.npy

Frames stay at the case's own frame count (60-76 for our cases); PersistBench samples them to the
model's 81 frames itself, with the same rounded-linspace rule `vmem.data.prepare` uses.

Where each case comes from:

* **Guangzhao's second archive** (``--v2``, already in this layout, original PNGs): copied as is.
  That covers the 6 E0 cases.
* **The first archive** (``--v7``, ``input/`` + ``reference/`` with mp4 + packed masks): converted.
  ``input`` is ``view_0`` and ``reference`` is ``center``; checked on the 45 cases both archives hold
  (19 Oct): identical masks and cameras, frames equal up to mp4 compression (mean 2-5 of 255). So
  for these cases the reference frames are decoded from mp4, i.e. lightly compressed. That does not
  touch permanence; it can shift appearance scores slightly. ``sources.csv`` says which is which.
* ``visibility_dict.npy`` from ``--visibility`` (scripts/rebuild_visibility.py: Guangzhao's real
  files where he sent them, the rest rebuilt and checked against them).
* ``data.db``: the Hugging Face release's own index (``--db``), with every row but ours deleted.
  Nothing in it is edited: its paths are already relative ``<subset>/<uid>``.

`check` then loads the result with PersistBench's own ``load_dataset`` (through
:mod:`vmem.metrics.persistbench`, the one door to upstream) and checks every file that
``persistbench dataset register`` checks, plus frame, mask and visibility counts against the index.
"""
from __future__ import annotations

import argparse
import shutil
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

from vmem.data.archive import ArchiveCase, load_masks

CASES = Path("data/cases")
TABLES = ("dev.csv", "test_candidates.csv")
VIEWS = {"view_0": "input", "center": "reference"}   # PersistBench name -> first-archive name
DONE = ".complete"


def our_cases(tables=TABLES) -> pd.DataFrame:
    t = pd.concat([pd.read_csv(CASES / n, dtype=str, keep_default_na=False) for n in tables])
    return t[["subset", "uid"]].drop_duplicates().reset_index(drop=True)


def _v2_complete(case_dir: Path) -> bool:
    return all((case_dir / v / d).is_dir() for v in VIEWS for d in ("frames", "masks")) and all(
        (case_dir / v / "camera_params.npy").is_file() for v in VIEWS) and (case_dir / "visibility_dict.npy").is_file()


def _write_png(path: Path, image: np.ndarray) -> None:
    import imageio.v2 as imageio

    imageio.imwrite(path, image)


def convert_v7(v7: Path, subset: str, uid: str, visibility: Path, dst: Path) -> None:
    """input/reference (mp4 + packed masks) -> view_0/center (PNG frames + PNG masks)."""
    case = ArchiveCase.open(v7, subset, uid)
    for pb_view, v7_view in VIEWS.items():
        frames, _ = case.video(v7_view)
        npz = case.root / v7_view / "masks.npz"
        masks = load_masks(npz)
        with np.load(npz) as z:
            names = ([str(n) for n in z["names"]] if "names" in z.files
                     else [f"mask_{i:04d}.png" for i in range(len(masks))])
        if not (len(frames) == len(masks) == len(names)):
            raise ValueError(f"{subset}/{uid} {v7_view}: {len(frames)} frames, {len(masks)} masks, {len(names)} names")
        (dst / pb_view / "frames").mkdir(parents=True, exist_ok=True)
        (dst / pb_view / "masks").mkdir(parents=True, exist_ok=True)
        for i, f in enumerate(frames):
            _write_png(dst / pb_view / "frames" / f"frame_{i:04d}.png", f)
        for name, m in zip(names, masks):
            _write_png(dst / pb_view / "masks" / name, (m.astype(np.uint8) * 255))
        shutil.copyfile(case.root / v7_view / "camera_params.npy", dst / pb_view / "camera_params.npy")
    shutil.copyfile(Path(visibility) / subset / uid / "visibility_dict.npy", dst / "visibility_dict.npy")


def build_cases(cases: pd.DataFrame, v2: Path, v7: Path, visibility: Path, out: Path,
                overwrite: bool = False) -> pd.DataFrame:
    rows = []
    for i, (s, u) in enumerate(zip(cases.subset, cases.uid), 1):
        dst = Path(out) / s / u
        src = Path(v2) / s / u
        source = "v2 (original PNGs)" if _v2_complete(src) else "v7 (converted from mp4)"
        if overwrite and dst.exists():
            shutil.rmtree(dst)
        if not (dst / DONE).is_file():
            if dst.exists():
                shutil.rmtree(dst)          # a half-written case from an interrupted run
            if source.startswith("v2"):
                shutil.copytree(src, dst, ignore=shutil.ignore_patterns(".DS_Store", "._*"))
            else:
                convert_v7(v7, s, u, visibility, dst)
            (dst / DONE).write_text(source + "\n")
        rows.append({"subset": s, "uid": u, "source": source})
        print(f"[{i}/{len(cases)}] {s}/{u}: {source}")
    return pd.DataFrame(rows)


def write_index(db: Path, out: Path, cases: pd.DataFrame) -> int:
    """<out>/data.db = the release index with only our (subset, uid) rows. Returns the row count."""
    dst = Path(out) / "data.db"
    Path(out).mkdir(parents=True, exist_ok=True)
    shutil.copyfile(db, dst)
    keep = set(zip(cases.subset, cases.uid))
    with sqlite3.connect(dst) as con:
        rows = con.execute("SELECT rowid, subset, uid FROM data").fetchall()
        missing = keep - {(s, u) for _, s, u in rows}
        if missing:
            raise SystemExit(f"{len(missing)} of our cases are not in {db}: {sorted(missing)[:3]}")
        drop = [(r,) for r, s, u in rows if (s, u) not in keep]
        con.executemany("DELETE FROM data WHERE rowid = ?", drop)
    with sqlite3.connect(dst) as con:
        con.execute("VACUUM")
        return con.execute("SELECT COUNT(*) FROM data WHERE success = 1").fetchone()[0]


def _images(d: Path) -> list[Path]:
    return sorted(p for p in d.iterdir() if p.is_file() and p.suffix.lower() in (".png", ".jpg", ".jpeg")) \
        if d.is_dir() else []


def check(out: Path) -> list[str]:
    """Every problem PersistBench's loader or `dataset register` would hit, plus count checks."""
    from vmem.metrics.persistbench import load_cases, load_visibility

    root = Path(out)
    rows, _ = load_cases(root)
    problems = []
    for r in rows:
        pair = Path(r["object_dir"])
        n = int(r["frame_count"]) if r.get("frame_count") not in (None, "") else None
        for view in VIEWS:
            frames, masks = _images(pair / view / "frames"), _images(pair / view / "masks")
            if not frames:
                problems.append(f"{r['uid']}: no images in {view}/frames")
            if view == "center" and not masks:
                problems.append(f"{r['uid']}: no images in center/masks")
            if n is not None and (len(frames) != n or (masks and len(masks) != n)):
                problems.append(f"{r['uid']}: {view} has {len(frames)} frames / {len(masks)} masks, index says {n}")
            if not (pair / view / "camera_params.npy").is_file():
                problems.append(f"{r['uid']}: missing {view}/camera_params.npy")
        vis = Path(r["visibility_dict_path"])
        if not vis.is_file():
            problems.append(f"{r['uid']}: missing {vis}")
        elif n is not None and len(load_visibility(vis)) != n:
            problems.append(f"{r['uid']}: visibility has {len(load_visibility(vis))} frames, index says {n}")
    print(f"PersistBench's loader found {len(rows)} cases under {root}; {len(problems)} problems")
    return problems


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Build the scoring dataset (PersistBench layout) for our cases")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--v2", type=Path, help="Guangzhao's archive already in PersistBench layout")
    ap.add_argument("--v7", type=Path, help="the first archive (input/reference, mp4)")
    ap.add_argument("--visibility", type=Path, help="scripts/rebuild_visibility.py output")
    ap.add_argument("--db", type=Path, help="the release's data.db (Hugging Face)")
    ap.add_argument("--overwrite", action="store_true", help="rebuild every case")
    ap.add_argument("--check-only", action="store_true", help="only check an existing build")
    a = ap.parse_args(argv)
    if not a.check_only:
        missing = [k for k in ("v2", "v7", "visibility", "db") if getattr(a, k) is None]
        if missing:
            raise SystemExit(f"need --{', --'.join(missing)} (or --check-only)")
        cases = our_cases()
        src = build_cases(cases, a.v2, a.v7, a.visibility, a.out, a.overwrite)
        n = write_index(a.db, a.out, cases)
        src.to_csv(a.out / "sources.csv", index=False)
        print(f"data.db: {n} cases; sources: {src.source.value_counts().to_dict()}")
    problems = check(a.out)
    for p in problems:
        print("  PROBLEM:", p)
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
