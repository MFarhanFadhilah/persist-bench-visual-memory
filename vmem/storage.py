"""Pod-disk staging and safe copies to the RunPod global volume.

The global volume (/workspace) cannot set permission bits, has no file
locking, is eventually consistent and charges per request. So:

* Every file is written to the pod disk (``stage_root``) first.
* Finished files are copied to the volume once, with ``shutil.copyfile``
  (``shutil.copy``/``copy2`` call chmod/copystat and fail there).
* Nothing on the volume is ever appended to by two writers: each run writes
  its own files under its own name.
"""
from __future__ import annotations

import json
import os
import shutil
from pathlib import Path


def ensure_dir(path: str | Path) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def copy_to_volume(local: str | Path, remote: str | Path) -> Path:
    """Copy one finished file to the volume. Returns the remote path."""
    local, remote = Path(local), Path(remote)
    ensure_dir(remote.parent)
    shutil.copyfile(local, remote)
    return remote


def finalize_dir(local_dir: str | Path, remote_dir: str | Path, cleanup: bool = True) -> list[Path]:
    """Copy every file in ``local_dir`` (flat) to ``remote_dir``."""
    local_dir, remote_dir = Path(local_dir), Path(remote_dir)
    out = []
    for p in sorted(local_dir.iterdir()):
        if p.is_file():
            out.append(copy_to_volume(p, remote_dir / p.name))
    if cleanup:
        shutil.rmtree(local_dir, ignore_errors=True)
    return out


def write_json(path: str | Path, obj) -> Path:
    path = Path(path)
    ensure_dir(path.parent)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2, sort_keys=True, default=str)
    os.replace(tmp, path)  # atomic on the pod disk
    return path


def write_json_to_volume(remote: str | Path, obj, stage_root: str | Path) -> Path:
    """Write JSON on the pod disk, then copy it to the volume in one request."""
    remote = Path(remote)
    local = Path(stage_root) / "_json" / remote.name
    write_json(local, obj)
    copy_to_volume(local, remote)
    local.unlink(missing_ok=True)
    return remote
