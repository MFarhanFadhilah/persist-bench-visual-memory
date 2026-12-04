"""First frames of the archive cases' INPUT videos, for the hans_e1 depth check.

For exactly the (subset, uid) rows of archive_camera_paths.csv this script:
  --inspect : prints what is stored under <subset>/<uid>/input/ (files, camera_params keys,
              any depth-like files) for the first case, and counts depth-like files overall;
  default   : writes frames/<subset>/<uid>.jpg (frame index 0, long side 1024, JPEG quality 90),
              README.txt with the counts, and packs everything into archive_frames.zip.
Nothing is skipped silently: every case without a readable input video is listed.
CPU only; no network; no paid APIs.

    python experiments/01_case_selection/scripts/extract_first_frames.py --inspect
    python experiments/01_case_selection/scripts/extract_first_frames.py
"""

from __future__ import annotations

import argparse
import csv
import io
import shutil
import subprocess
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
DEPTH_HINTS = ("depth", "disp")
DEPTH_SUFFIXES = {".exr", ".pfm"}


def read_cases(table: Path) -> list[tuple[str, str]]:
    with table.open(newline="") as f:
        rows = [(r["subset"], r["uid"]) for r in csv.DictReader(f)]
    if len(set(rows)) != len(rows):
        raise SystemExit(f"{table}: duplicate (subset, uid) rows")
    return rows


def input_video(archive: Path, subset: str, uid: str) -> Path | None:
    folder = archive / subset / uid / "input"
    video = folder / "video.mp4"
    if video.is_file():
        return video
    others = sorted(folder.glob("*.mp4")) if folder.is_dir() else []
    return others[0] if len(others) == 1 else None


def depth_like(folder: Path) -> list[Path]:
    if not folder.is_dir():
        return []
    return [
        p
        for p in folder.rglob("*")
        if p.is_file()
        and (any(h in p.name.lower() for h in DEPTH_HINTS) or p.suffix.lower() in DEPTH_SUFFIXES)
    ]


def describe(value: object) -> str:
    if isinstance(value, np.ndarray):
        return f"array {value.shape} {value.dtype}"
    return f"{type(value).__name__}: {str(value)[:80]}"


def inspect(archive: Path, cases: list[tuple[str, str]]) -> None:
    subset, uid = cases[0]
    case = archive / subset / uid
    print(f"first case: {case}")
    for p in sorted(case.rglob("*")):
        if p.is_file():
            print(f"  {p.relative_to(case)}  {p.stat().st_size:,} bytes")
    params = np.load(case / "input" / "camera_params.npy", allow_pickle=True)
    params = params.item() if params.dtype == object and params.shape == () else params
    if isinstance(params, dict):
        for key, value in params.items():
            print(f"  camera_params[{key!r}]: {describe(value)}")
    else:
        print(f"  camera_params: {describe(params)}")
    video = input_video(archive, subset, uid)
    if video is not None:
        image = Image.open(io.BytesIO(frame_png(video)))
        print(f"  input video frame 0: {image.width} x {image.height} (width x height)")
    with_depth = sum(bool(depth_like(archive / s / u)) for s, u in cases)
    print(f"cases with depth-like files: {with_depth} of {len(cases)}")


def ffmpeg_exe() -> str:
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    import imageio_ffmpeg  # the binary imageio already ships

    return imageio_ffmpeg.get_ffmpeg_exe()


def frame_png(video: Path) -> bytes:
    """Frame index 0 of the video, decoded by ffmpeg, as PNG bytes."""
    cmd = [ffmpeg_exe(), "-v", "error", "-i", str(video), "-frames:v", "1",
           "-f", "image2pipe", "-vcodec", "png", "-"]
    done = subprocess.run(cmd, capture_output=True, check=False)
    if done.returncode != 0 or not done.stdout:
        message = done.stderr.decode(errors="replace").strip().splitlines()
        raise RuntimeError(message[-1] if message else "no frame decoded")
    return done.stdout


def first_frame(video: Path, long_side: int) -> tuple[Image.Image, tuple[int, int]]:
    """Frame 0 resized to ``long_side``, and the video's ORIGINAL (width, height)."""
    image = Image.open(io.BytesIO(frame_png(video))).convert("RGB")
    original = image.size
    scale = long_side / max(image.size)
    size = (round(image.width * scale), round(image.height * scale))
    return image.resize(size, Image.LANCZOS), original


def input_intrinsics(archive: Path, subset: str, uid: str) -> np.ndarray:
    """The input camera's 3x3 intrinsic matrix (camera_params.npy holds one per camera, shared by every frame,
    so it is also frame 0's), in the pixels of the archive video (vmem.data.archive.load_camera reads the same)."""
    params = np.load(archive / subset / uid / "input" / "camera_params.npy", allow_pickle=True)
    params = params.item() if params.dtype == object and params.shape == () else params
    return np.asarray(params["cam_intrinsic"], dtype=np.float64)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--archive", type=Path,
                    default=Path("~/pb_archive/motion_persistence_v7_sampled_2k"))
    ap.add_argument("--cases", type=Path, default=HERE.parents[1] / "06_path_length_archive" / "scripts" / "archive_camera_paths.csv")
    ap.add_argument("--out", type=Path, default=Path("~/pb_archive_frames"))
    ap.add_argument("--long-side", type=int, default=1024)
    ap.add_argument("--quality", type=int, default=90)
    ap.add_argument("--inspect", action="store_true")
    args = ap.parse_args()
    archive, out = args.archive.expanduser(), args.out.expanduser()
    cases = read_cases(args.cases)
    print(f"{len(cases)} cases in {args.cases.name}")
    if args.inspect:
        inspect(archive, cases)
        return

    written, missing, sizes, intrinsics = [], [], [], []
    for subset, uid in cases:
        video = input_video(archive, subset, uid)
        if video is None:
            missing.append((subset, uid, "no input video"))
            continue
        try:
            image, (width, height) = first_frame(video, args.long_side)
            k = input_intrinsics(archive, subset, uid)
        except (RuntimeError, OSError, KeyError, ValueError) as err:  # reported below, never skipped silently
            missing.append((subset, uid, f"{type(err).__name__}: {err}"))
            continue
        target = out / "frames" / subset / f"{uid}.jpg"
        target.parent.mkdir(parents=True, exist_ok=True)
        image.save(target, "JPEG", quality=args.quality)
        written.append(target)
        sizes.append(image.size)
        intrinsics.append({"subset": subset, "uid": uid, "fx": k[0, 0], "fy": k[1, 1], "cx": k[0, 2], "cy": k[1, 2],
                           "width": width, "height": height})

    # intrinsics.csv: input camera, frame 0, at the ORIGINAL video resolution (not the resized JPEGs')
    out.mkdir(parents=True, exist_ok=True)
    with (out / "intrinsics.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["subset", "uid", "fx", "fy", "cx", "cy", "width", "height"])
        w.writeheader()
        w.writerows(intrinsics)
    off_centre = [r for r in intrinsics if (round(2 * r["cx"]), round(2 * r["cy"])) != (r["width"], r["height"])]

    readme = out / "README.txt"
    lines = [
        "First frames (index 0) of the INPUT videos of the hans_e1 archive cases.",
        f"case table: {args.cases.name} ({len(cases)} rows)",
        f"frames written: {len(written)}",
        f"missing: {len(missing)}",
        f"long side: {args.long_side} px, JPEG quality {args.quality}",
        f"output sizes (width x height): {sorted(set(sizes))}",
        "layout: frames/<subset>/<uid>.jpg",
        f"intrinsics.csv: {len(intrinsics)} rows (input camera, frame 0, original video resolution); "
        f"principal point not at the image centre: {len(off_centre)}",
    ]
    lines += [f"MISSING {s}/{u}: {why}" for s, u, why in missing]
    readme.write_text("\n".join(lines) + "\n")

    package = out / "archive_frames.zip"
    with zipfile.ZipFile(package, "w", zipfile.ZIP_STORED) as z:
        z.write(readme, "README.txt")
        for extra in ("intrinsics.csv",):
            if (out / extra).is_file():
                z.write(out / extra, extra)
        for folder in ("frames", "depth"):
            for p in sorted((out / folder).rglob("*")):
                if p.is_file():
                    z.write(p, p.relative_to(out).as_posix())
    print("\n".join(lines))
    print(f"zip: {package} ({package.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
