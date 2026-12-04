# hans_e1: camera path length per case, and across the archive vs ReCamMaster's scores.
# Self-contained (numpy, pandas only), for Colab. Put it in experiments/06_path_length_archive/scripts/ and run:
#
#   from hans_e1_camera_paths import prepared_paths, archive_check
#   prepared_paths("/content/drive/MyDrive/vmem_e3m/data")                      # step 2
#   archive_check("/content/archive_cams", "/content/drive/MyDrive/vmem_e3m/per_case_scores.csv",
#                 "/content/drive/MyDrive/vmem_e3m/test_candidates.csv")        # step 4
#
# Conventions match the model and the repo: 81 frames chosen with rounded linspace (PersistBench's
# rule), every 4th pose = the 21 latent poses ReCamMaster sees, poses relative to the first INPUT
# pose (its training convention, H1). OpenCV camera axes: x right, y down, z forward.
import re
from pathlib import Path

import numpy as np
import pandas as pd

SUFFIX = re.compile(r"_\d{7}_obj_\d{4}$")


def video_id(uid: str) -> str:
    return SUFFIX.sub("", uid)


def model_indices(n: int, frames: int = 81) -> np.ndarray:
    return np.round(np.linspace(0, n - 1, frames)).astype(int)


def parts(target_c2w: np.ndarray, input_c2w: np.ndarray) -> dict:
    """Path of the target camera over the 21 latent poses, relative to the first input pose."""
    rel = np.linalg.inv(input_c2w[0]) @ target_c2w[::4]
    t = rel[:, :3, 3]
    d = np.diff(t, axis=0)
    return {"path": float(np.linalg.norm(d, axis=1).sum()),
            "sideways": float(np.abs(d[:, 0]).sum()), "up": float(np.abs(d[:, 1]).sum()),
            "forward": float(np.abs(d[:, 2]).sum()),
            "net_right": float(t[-1, 0]), "net_up": float(-t[-1, 1]), "net_forward": float(t[-1, 2])}


def prepared_paths(root, out_csv=None) -> pd.DataFrame:
    """Step 2: every <root>/<subset>/<uid>/ with target_c2w.npy and input_c2w.npy (already 81 frames)."""
    root = Path(root)
    rows = []
    for d in sorted(root.glob("*/*")):
        if (d / "target_c2w.npy").exists() and (d / "input_c2w.npy").exists():
            rows.append({"subset": d.parent.name, "uid": d.name,
                         **parts(np.load(d / "target_c2w.npy"), np.load(d / "input_c2w.npy"))})
    df = pd.DataFrame(rows).sort_values("path").round(3)
    df.to_csv(out_csv or root / "camera_paths.csv", index=False)
    print(df.to_string(index=False))
    return df


def _poses(path: Path) -> np.ndarray:
    obj = np.load(path, allow_pickle=True)
    if obj.dtype == object:
        obj = obj.item()
    return np.asarray(obj["cam_poses"] if isinstance(obj, dict) else obj, dtype=np.float64)


def archive_check(archive, scores_csv, test_csv, out_csv=None) -> pd.DataFrame:
    """Step 4 (exploratory): path length vs ReCamMaster's and GEN3C's scores across the archive.
    archive = folder with <subset>/<uid>/{input,reference}/camera_params.npy. Test videos are dropped."""
    archive = Path(archive)
    rows = []
    for d in sorted(archive.glob("*/*")):
        try:
            ref, inp = _poses(d / "reference" / "camera_params.npy"), _poses(d / "input" / "camera_params.npy")
        except (FileNotFoundError, KeyError, ValueError):
            continue
        rows.append({"subset": d.parent.name, "uid": d.name,
                     **parts(ref[model_indices(len(ref))], inp[model_indices(len(inp))])})
    cams = pd.DataFrame(rows)
    test_videos = {video_id(u) for u in pd.read_csv(test_csv, dtype=str).uid}
    n_all = len(cams)
    cams = cams[~cams.uid.map(video_id).isin(test_videos)]
    raw = pd.read_csv(scores_csv)
    inv, vis = "object_permanence_invisible", "object_permanence_visible"

    def model(name, p):
        m = raw[raw.model == name][["subset", "uid", inv, vis]]
        return m.rename(columns={inv: f"{p}_inv", vis: f"{p}_vis"})

    t = cams.merge(model("ReCamMaster", "rcm"), on=["subset", "uid"]).merge(model("GEN3C", "gen3c"),
                                                                            on=["subset", "uid"])
    print(f"{n_all} archive cases with cameras; {n_all - len(cams)} dropped (Test videos); "
          f"{len(t)} joined to the scores")
    print(f"target path over 21 latent poses: median {t.path.median():.2f}, "
          f"5-95% {t.path.quantile(.05):.2f}-{t.path.quantile(.95):.2f} "
          "(ReCamMaster presets 1-2 m, training ~0.75-10 m)")
    print("\nSpearman correlation with path length (negative = longer path, lower score):")
    for col in ("rcm_inv", "rcm_vis", "gen3c_inv", "gen3c_vis"):
        per = "   ".join(f"{s} {g.path.corr(g[col], method='spearman'):+.3f}" for s, g in t.groupby("subset"))
        print(f"  {col:10s} all {t.path.corr(t[col], method='spearman'):+.3f}   {per}")

    def bins(g):
        g = g.assign(q=pd.qcut(g.path, 4, labels=["Q1 shortest", "Q2", "Q3", "Q4 longest"]))
        k = g.groupby("q", observed=True)
        return pd.DataFrame({
            "n": k.size(), "median_path": k.path.median().round(2),
            "rcm_success": k.rcm_inv.apply(lambda s: (s >= 0.5).mean()).round(3),
            "rcm_visible_mean": k.rcm_vis.mean().round(3),
            "rcm_visible_below_0.8": k.rcm_vis.apply(lambda s: (s < 0.8).mean()).round(3),
            "gen3c_success": k.gen3c_inv.apply(lambda s: (s >= 0.5).mean()).round(3)})

    print("\nSpearman correlation with net forward motion (+ = camera ends further forward):")
    for col in ("rcm_inv", "rcm_vis", "gen3c_inv"):
        per = "   ".join(f"{s} {g.net_forward.corr(g[col], method='spearman'):+.3f}" for s, g in t.groupby("subset"))
        print(f"  {col:10s} all {t.net_forward.corr(t[col], method='spearman'):+.3f}   {per}")
    t = t.assign(direction=np.where(t.net_forward > 0, "forward", "backward"))
    d = t.groupby(["subset", "direction"]).agg(n=("uid", "size"), median_path=("path", "median"),
                                               rcm_success=("rcm_inv", lambda s: (s >= 0.5).mean()),
                                               gen3c_success=("gen3c_inv", lambda s: (s >= 0.5).mean()))
    print("\nBy direction of the camera's net move:")
    print(d.round(3).to_string())
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        for s, g in t.groupby("subset"):
            print(f"\n{s}, by path quartile (within {s}):")
            print(bins(g).to_string())
    t.round(4).to_csv(out_csv or archive / "archive_camera_paths.csv", index=False)
    print("\nExploratory: path length moves with turn angle and hidden duration; a trend is a lead, not a cause.")
    return t
