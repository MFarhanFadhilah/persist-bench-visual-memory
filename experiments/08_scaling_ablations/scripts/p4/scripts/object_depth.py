"""Phase 4, steps 3a-3b: triangulate the object's depth from the requested (reference) camera and its masks.

The object centroid is treated as one 3D point X: the least-squares point closest to all rays C_k + t r_k
(r_k through the reference-mask centroid, as case_geometry.py builds them; poses relative to input frame 0). Frames
used (primary, guide 3a): all 81 model frames, skipping border-touching and tiny frames. Variants, one column block
each: `_incl_border` (all 81, keeping border/tiny nonempty frames), `_f0hidden` (frame 0 + hidden window, as for P
and M) and `_f0hidden_incl_border`. `reliability()` applies the step 3b rule with candidate cut-offs.

Columns (pose units for lengths):
  depth0                 |X - C_0|; empty when unconstrained
  status                 "triangulated", or "unconstrained" (fewer than 2 frames, or cond_A > SINGULAR_COND)
  max_ray_angle_deg      largest pairwise angle between the rays used
  perp_baseline          largest |C_k - C_0| component perpendicular to the mean object ray
  cond_A                 condition number of A = sum(I - r r^T). The guard SINGULAR_COND = 1e12 is a fixed
                         numerical guard; the reliability cut-off on cond_A (step 3b) is a separate, smaller number
  reproj_err_deg         mean angle between r_k and X - C_k
  ray_noise_deg          angle of a 2-px centroid shift through K at the image centre (atan(2 / fx))
  depth_sens_5px/10px    median depth0 over 20 draws (seed SEED) with every centroid moved 5 / 10 px in a random
                         direction; empty if fewer than half the draws are constrained
  in_front               X lies in front of every camera used ((X - C_k) . optical axis > 0)
  n_frames_used          frames used
  approx_far_indicator   APPROXIMATE: perp_baseline / tan(max_ray_angle + 3 ray_noise). Not a lower bound, and an
                         unconstrained case is not labelled "far" from it
No reliability rule is applied here. Cameras and masks only; no score is read.

    ARCHIVE=... E3M_RESULTS=... python experiments/08_scaling_ablations/scripts/p4/scripts/object_depth.py --uid <uid> ...
"""
from __future__ import annotations

import argparse
import importlib.util
import os
from pathlib import Path

import numpy as np
import pandas as pd

from vmem.data.cameras import relative_poses

_spec = importlib.util.spec_from_file_location("hans_e1_p4_case_geometry", Path(__file__).with_name("case_geometry.py"))
cg = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cg)

SINGULAR_COND = 1e12
NOISE_PX = 2.0
SENS_PX = (5, 10)
N_DRAWS = 20
SEED = 0
HERE = Path(__file__).resolve().parents[2]          # experiments/08_scaling_ablations/scripts


def triangulate(C: np.ndarray, r: np.ndarray) -> tuple[np.ndarray | None, float]:
    """Least-squares point closest to the lines C_k + t r_k (r_k unit). Returns (X or None, cond_A)."""
    if len(C) < 2:
        return None, np.inf
    P = np.eye(3)[None] - np.einsum("ki,kj->kij", r, r)
    A, b = P.sum(0), np.einsum("kij,kj->i", P, C)
    cond = float(np.linalg.cond(A))
    if not np.isfinite(cond) or cond > SINGULAR_COND:
        return None, cond
    return np.linalg.lstsq(A, b, rcond=None)[0], cond


def depth_stats(c2w: np.ndarray, uv: np.ndarray, K: np.ndarray, c0: np.ndarray,
                rng: np.random.Generator | None = None) -> dict:
    """c2w: (n, 4, 4) poses of the frames used (relative to input frame 0); uv: (n, 2) centroids; c0: C_0."""
    R, C = c2w[:, :3, :3], c2w[:, :3, 3]
    r = np.stack([cg.ray_uv(K, R[k], uv[k]) for k in range(len(uv))]) if len(uv) else np.zeros((0, 3))
    X, cond = triangulate(C, r)
    noise = float(np.degrees(np.arctan(NOISE_PX / K[0, 0])))
    out = {"depth0": np.nan, "status": "unconstrained", "max_ray_angle_deg": np.nan, "perp_baseline": np.nan,
           "cond_A": cond, "reproj_err_deg": np.nan, "ray_noise_deg": noise,
           **{f"depth_sens_{p}px": np.nan for p in SENS_PX}, "in_front": False, "n_frames_used": len(uv),
           "approx_far_indicator": np.nan}
    if len(uv) >= 2:
        out["max_ray_angle_deg"] = float(np.degrees(np.arccos(np.clip((r @ r.T).min(), -1, 1))))
        m = r.mean(0) / np.linalg.norm(r.mean(0))
        d = C - c0
        out["perp_baseline"] = float(np.linalg.norm(d - np.outer(d @ m, m), axis=1).max())
        out["approx_far_indicator"] = out["perp_baseline"] / np.tan(np.radians(out["max_ray_angle_deg"] + 3 * noise))
    if X is None:
        return out
    out.update(depth0=float(np.linalg.norm(X - c0)), status="triangulated",
               reproj_err_deg=float(np.mean([cg.ang(r[k], X - C[k]) for k in range(len(r))])),
               in_front=bool(np.all(np.einsum("ki,ki->k", X - C, R[:, :, 2]) > 0)))
    rng = rng if rng is not None else np.random.default_rng(SEED)
    for px in SENS_PX:
        depths = []
        for _ in range(N_DRAWS):
            a = rng.uniform(0, 2 * np.pi, len(uv))
            uv2 = uv + px * np.stack([np.cos(a), np.sin(a)], 1)
            r2 = np.stack([cg.ray_uv(K, R[k], uv2[k]) for k in range(len(uv2))])
            X2, _ = triangulate(C, r2)
            if X2 is not None:
                depths.append(np.linalg.norm(X2 - c0))
        out[f"depth_sens_{px}px"] = float(np.median(depths)) if len(depths) >= N_DRAWS / 2 else np.nan
    return out


VARIANTS = {                     # suffix: (frames, mask states kept)
    "": ("all", ("ok",)),                                   # primary (guide 3a): all 81 model frames
    "_incl_border": ("all", ("ok", "border", "tiny")),
    "_f0hidden": ("f0hidden", ("ok",)),                     # frame 0 + hidden window only (as P and M)
    "_f0hidden_incl_border": ("f0hidden", ("ok", "border", "tiny")),
}


def case_depth(d: dict, variants=VARIANTS) -> dict:
    """Depth columns for one case loaded by case_geometry.load_case, one block per variant."""
    rel = relative_poses(d["ref_c2w"], d["input_c2w"])
    sets = {"all": list(range(len(rel))), "f0hidden": [0, *[int(k) for k in d["hidden"] if k != 0]]}
    state = {k: cg.mask_state(d["ref_masks"][k]) for k in sets["all"]}
    row = {}
    for suffix, (which, keep) in variants.items():
        used = [k for k in sets[which] if state[k] in keep]
        uv = np.array([cg.centroid(d["ref_masks"][k]) for k in used]).reshape(-1, 2)
        s = depth_stats(rel[used], uv, d["K"], rel[0, :3, 3], np.random.default_rng(SEED))
        row.update({f"{k}{suffix}": v for k, v in s.items()})
    return row


def reliability(row: dict, reproj_max: float, cond_max: float, suffix: str = "") -> dict:
    """The guide's step 3b rule, condition by condition (cut-offs are candidates until registered)."""
    g = lambda k: row[f"{k}{suffix}"]                       # noqa: E731
    d0, d10 = g("depth0"), g("depth_sens_10px")
    c = {"constrained": g("status") == "triangulated",
         "in_front": bool(g("in_front")),
         "angle_ge_5_noise": bool(g("max_ray_angle_deg") >= 5 * g("ray_noise_deg")),
         f"reproj_lt_{reproj_max:g}": bool(g("reproj_err_deg") < reproj_max),
         f"cond_lt_{cond_max:g}": bool(g("cond_A") < cond_max),
         "stable_10px_x1.5": bool(np.isfinite(d10) and np.isfinite(d0) and 1 / 1.5 <= d10 / d0 <= 1.5)}
    c["reliable"] = all(c.values())
    return c


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--archive", default=os.environ.get("ARCHIVE"))
    ap.add_argument("--visibility", default=(Path(os.environ["E3M_RESULTS"]) / "p4" / "visibility")
                    if os.environ.get("E3M_RESULTS") else None)
    ap.add_argument("--uid", nargs="+")
    ap.add_argument("--cohort", type=Path, help="eligible.csv: run every case with eligible_incl_border")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--reproj-max", type=float, default=2.0, help="candidate cut-off (not registered)")
    ap.add_argument("--cond-max", type=float, default=1e6, help="candidate cut-off (not registered)")
    a = ap.parse_args()
    if not a.archive or not a.visibility:
        raise SystemExit("set ARCHIVE and E3M_RESULTS (or pass --archive / --visibility)")
    if a.cohort is not None:
        e = pd.read_csv(a.cohort, usecols=["subset", "uid", "eligible_incl_border"])
        todo = [(r.subset, r.uid) for r in e[e.eligible_incl_border].itertuples()]
    elif a.uid:
        todo = [(s, u) for u in a.uid for s in ("static", "dynamic") if (Path(a.archive) / s / u).is_dir()]
        missing = set(a.uid) - {u for _, u in todo}
        if missing:
            raise SystemExit(f"not in {a.archive}: {sorted(missing)}")
    else:
        raise SystemExit("pass --uid or --cohort")
    rows, errors = [], []
    for i, (s, u) in enumerate(todo, 1):
        try:
            d = cg.load_case(a.archive, a.visibility, s, u)
            rows.append({"subset": s, "uid": u, "hidden_frames": d["features"]["hidden_frames"], **case_depth(d)})
            for suffix in VARIANTS:
                rel = reliability(rows[-1], a.reproj_max, a.cond_max, suffix)
                rows[-1].update({f"{k}{suffix}": v for k, v in rel.items()})
        except Exception as ex:                     # record and carry on
            errors.append(f"{s}/{u}: {type(ex).__name__}: {ex}")
        if i % 100 == 0:
            print(f"[{i}/{len(todo)}]", flush=True)
    for x in errors:
        print("ERROR", x)
    t = pd.DataFrame(rows)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        t.to_csv(a.out, index=False)
        print(f"wrote {len(t)} rows to {a.out}")
    print(f"{len(t)} cases, {len(errors)} errors")
    if len(t) > 5:
        return
    with pd.option_context("display.width", 250, "display.max_rows", None, "display.float_format", "{:.4g}".format):
        print(t.set_index("uid").T.to_string())
        for suffix in VARIANTS:
            rel = pd.DataFrame({r["uid"]: reliability(r, a.reproj_max, a.cond_max, suffix) for r in rows})
            print(f"\nreliability{suffix or ' (primary)'}: reproj < {a.reproj_max:g}, cond_A < {a.cond_max:g}")
            print(rel.to_string())


if __name__ == "__main__":
    main()
