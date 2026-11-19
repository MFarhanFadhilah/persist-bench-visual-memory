"""E3T (prereg/E3T.md): does the mismatch between the parallax ReCamMaster renders and the true parallax predict its
hidden-object permanence better than the camera path alone? Archive analysis, CPU, static cases only.

    python e3t_parallax.py geometry --root <persistbench_data> --uid <uid>            # one case, no scores
    python e3t_parallax.py run --root <persistbench_data> --table <archive_camera_paths.csv> --out <json>

Per case, on PersistBench's 81 sampled frames (vmem.data.matching.model_indices), in the reference (requested) view:
* the object's world ray in each frame, r_k = R_k K^-1 [u_k, v_k, 1] (normalised), from the centroid of the reference
  mask (frames with >= 50 mask pixels); R_k, K from the case's camera (OpenCV camera-to-world). Rotation is removed
  by working in world directions, so what is left is the translation parallax;
* true parallax P_k = angle(r_k, r_0): how far the object's direction moved because the camera travelled. Measured
  from the real footage: no depth model, no assumption on the pose units;
* rendered-at-depth-D misplacement M_k(D) = angle(normalise(C_0 + D r_0 - C_k), r_k): where the object would be if a
  renderer took it to sit at depth D along its first ray and moved the camera by the given translation, against where
  it truly is. M(inf) = P (a renderer that ignores translation); M(true depth) ~ 0;
* summaries: the mean over the hidden frames (input mask empty, vmem.data.matching.visibility == "I") with a centroid
  (primary), and over every frame with a centroid; T = the requested camera's path over the 21 latent poses.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from vmem.data.archive import DatasetCase, case_dir  # noqa: E402
from vmem.data.cameras import path_length  # noqa: E402
from vmem.data.matching import model_indices, visibility  # noqa: E402

DEPTHS = [1, 2, 3, 5, 7, 10, 15, 20, 30, 50, 100]
PRIMARY_D = 5.0
MIN_PIXELS = 50


def angle(a, b):
    a = a / np.linalg.norm(a, axis=-1, keepdims=True)
    b = b / np.linalg.norm(b, axis=-1, keepdims=True)
    return np.degrees(np.arccos(np.clip((a * b).sum(-1), -1, 1)))


def geometry(root: str, uid: str, subset: str = "static") -> dict:
    case = DatasetCase(subset, uid, case_dir(root, subset, uid))   # masks and cameras only: no frames needed
    ref, inp = case.masks("reference"), case.masks("input")
    cam = case.camera("reference")
    poses, K = np.asarray(cam["cam_poses"], float), np.asarray(cam["cam_intrinsic"], float)
    idx = model_indices(len(poses))
    poses, ref, inp = poses[idx], ref[idx], inp[idx]
    hidden = visibility(inp) == "I"
    rays, ok = np.zeros((len(idx), 3)), np.zeros(len(idx), bool)
    Kinv = np.linalg.inv(K)
    for k, m in enumerate(ref):
        if m.sum() >= MIN_PIXELS:
            v, u = np.nonzero(m)
            rays[k] = poses[k][:3, :3] @ Kinv @ np.array([u.mean(), v.mean(), 1.0])
            ok[k] = True
    if not ok[0]:
        return {"uid": uid, "valid": False, "why": "no reference mask in frame 0"}
    C = poses[:, :3, 3]
    r0 = rays[0] / np.linalg.norm(rays[0])
    P = angle(rays, np.broadcast_to(r0, rays.shape))
    M = {d: angle(C[0] + d * r0 - C, rays) for d in DEPTHS}
    sel_h, sel_a = ok & hidden, ok
    if not sel_h.any():
        return {"uid": uid, "valid": False, "why": "no hidden frame with a reference centroid"}
    return {"uid": uid, "valid": True, "frames": int(len(idx)), "hiddenFrames": int(hidden.sum()),
            "path": path_length(poses[::4]),
            "parallaxHidden": float(P[sel_h].mean()), "parallaxAll": float(P[sel_a].mean()),
            "misplacementHidden": {str(d): float(M[d][sel_h].mean()) for d in DEPTHS},
            "misplacementAll": {str(d): float(M[d][sel_a].mean()) for d in DEPTHS}}


def spearman(x, y):
    rx, ry = np.argsort(np.argsort(x)), np.argsort(np.argsort(y))
    return float(np.corrcoef(rx, ry)[0, 1])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["geometry", "run"])
    ap.add_argument("--root", required=True)
    ap.add_argument("--uid")
    ap.add_argument("--table")
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    if a.mode == "geometry":
        print(json.dumps(geometry(a.root, a.uid), indent=1))
        return 0
    scores = {r["uid"]: r for r in csv.DictReader(open(a.table)) if r["subset"] == "static"}
    uids = sorted(p.name for p in (Path(a.root) / "static").iterdir() if p.name in scores)
    rows = [geometry(a.root, u) for u in uids]
    for r in rows:
        if r["valid"]:
            s = scores[r["uid"]]
            r.update({k: float(s[k]) for k in ("rcm_inv", "rcm_vis", "gen3c_inv", "gen3c_vis", "path")
                      if s.get(k) not in (None, "")} | {"pathHans": float(s["path"])})
    valid = [r for r in rows if r["valid"] and "rcm_inv" in r]
    preds = {"path": [r["path"] for r in valid],
             "parallax (= misplacement at infinite depth)": [r["parallaxHidden"] for r in valid],
             **{f"misplacement at D={d}": [r["misplacementHidden"][str(d)] for r in valid] for d in DEPTHS}}
    outcomes = ("rcm_inv", "rcm_vis", "gen3c_inv", "gen3c_vis")
    rng = np.random.default_rng(0)
    boots = [rng.integers(0, len(valid), len(valid)) for _ in range(2000)]
    table = {}
    for name, x in preds.items():
        x = np.asarray(x)
        table[name] = {}
        for o in outcomes:
            y = np.asarray([r[o] for r in valid])
            bs = [spearman(x[b], y[b]) for b in boots if len(set(y[b])) > 1 and len(set(x[b])) > 1]
            table[name][o] = {"rho": spearman(x, y), "ci": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]}
    y = np.asarray([r["rcm_inv"] for r in valid])
    xm, xp = np.asarray(preds[f"misplacement at D={int(PRIMARY_D)}"]), np.asarray(preds["path"])
    gains = [abs(spearman(xm[b], y[b])) - abs(spearman(xp[b], y[b])) for b in boots
             if len(set(y[b])) > 1]
    gain = {"value": abs(spearman(xm, y)) - abs(spearman(xp, y)),
            "ci": [float(np.percentile(gains, 2.5)), float(np.percentile(gains, 97.5))]}
    best = max(DEPTHS, key=lambda d: abs(table[f"misplacement at D={d}"]["rcm_inv"]["rho"]))
    out = {"n": len(valid), "excluded": [r for r in rows if not r["valid"]], "cases": rows, "table": table,
           "primaryGain": gain, "bestDepth": best}
    print(f"n = {len(valid)} static cases (excluded {len(out['excluded'])})")
    print(f"{'predictor (mean over hidden frames)':<44} " + "  ".join(f"{o:>17}" for o in outcomes))
    for name, t in table.items():
        print(f"{name:<44} " + "  ".join(f"{t[o]['rho']:+.2f} [{t[o]['ci'][0]:+.2f},{t[o]['ci'][1]:+.2f}]"
                                         for o in outcomes))
    print(f"primary gain |rho(M({PRIMARY_D:g}))| - |rho(path)| with rcm_inv: {gain['value']:+.3f} "
          f"[{gain['ci'][0]:+.3f}, {gain['ci'][1]:+.3f}]; depth with the strongest |rho|: {best}")
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=1))
        print("wrote", a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
