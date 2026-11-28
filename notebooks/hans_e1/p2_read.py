"""hans_e1 Time-to-Move Phase 2 read-out: does each training-free fix keep the lost object in place? (registered rule)

Reads tower.py's <name>.json (name = p2_<setting>_<uid>_s0) and applies PREREG.md "Time-to-Move Phase 2":
  - 6 cases (CASES), seed 0, step-10 previews; settings x1.0 (baseline), ttm_3_7 (Time-to-Move, tweak 3 / strong 7,
    the pilot's pick) and inv_s (requested camera translations times 1/s, s = the case's own depth scale from
    warp_guide.py, fitted on input frames and input cameras only);
  - an arm WORKS if its hidden-frame in-place count (present_hidden >= 0.5 and iou_hidden >= 0.15) is at least
    2 higher than x1.0's AND its mean iou_hidden gain over x1.0 (same case) is >= 0.10;
  - it does NO HARM if its mean iou_visible is >= 90% of x1.0's AND at most 1 case in place under x1.0 is not
    in place under the arm;
  - QUALITY (ttm_3_7 only; the pilot's finished clip smeared its late frames): finished 50-step clips of
    x1.0_full and ttm_3_7_full on FULL_CASES. Passes if, on both cases, the mean sharpness (variance of the
    Laplacian of the grey image) over the hidden frames of ttm_3_7_full is >= 0.7 x that of x1.0_full, AND Hans's
    eye call of ttm_3_7_full (made before reading the sharpness) is not "severe". Missing clips -> "not checked".
  - Verdict per arm: adopted for Phase 3 if it works and does no harm (and, for ttm_3_7, quality passes);
    ttm_3_7 that works and does no harm but fails quality -> "places but degrades": Phase 3 must fix the guide's
    hole filling first; quality not checked -> "places, quality unchecked".

    python notebooks/hans_e1/p2_read.py --checks <drive>/hans_e1_ttm_p2_checks [--outputs <drive>/outputs/hans_e1_ttm_p2
        --hidden <uid>=<spec> ... --eye <uid>=<none|minor|severe> ...]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

CASES = ["People_Blogs_4AEMa_Zt4_4_0000007_obj_0000", "Travel_Events_6qYUTQMay3Q_0000132_obj_0002",
         "People_Blogs_VmhpQ_F6k4Y_0000053_obj_0001", "Travel_Events_NUIUeDoy7SI_0000084_obj_0006",
         "Science_Technology_el2VkHe_wEI_0000014_obj_0005", "People_Blogs_XNrAkhdrODw_0000006_obj_0002"]
FULL_CASES = ["Science_Technology_el2VkHe_wEI_0000014_obj_0005", "Travel_Events_6qYUTQMay3Q_0000132_obj_0002"]
SETTINGS = ["x1.0", "ttm_3_7", "inv_s"]
FULL = {"x1.0_full": "x1.0", "ttm_3_7_full": "ttm_3_7"}
SEED = 0
PRESENT, IOU = 0.5, 0.15
MORE_IN_PLACE, MIN_GAIN = 2, 0.10
SLACK, VISIBLE_SHARE = 1, 0.9
SHARP_SHARE, EYE_CALLS = 0.7, ("none", "minor", "severe")


def check_name(setting: str, uid: str, seed: int = SEED) -> str:
    return f"p2_{setting}_{uid}_s{seed}"


def load(checks: Path, settings=SETTINGS, cases=CASES) -> pd.DataFrame:
    rows = []
    for setting in settings:
        for uid in cases:
            f = Path(checks) / f"{check_name(setting, uid)}.json"
            row = {"setting": setting, "uid": uid, "found": f.exists(),
                   "present_hidden": None, "iou_hidden": None, "iou_visible": None}
            if f.exists():
                s = json.loads(f.read_text())
                row.update({k: s.get(k) for k in ("present_hidden", "iou_hidden", "iou_visible")})
            rows.append(row)
    t = pd.DataFrame(rows)
    for k in ("present_hidden", "iou_hidden", "iou_visible"):
        t[k] = pd.to_numeric(t[k])
    t["in_place"] = (t["present_hidden"].fillna(0) >= PRESENT) & (t["iou_hidden"].fillna(0) >= IOU)
    return t


def sharpness(video: Path, frames) -> float:
    """Mean over ``frames`` of the variance of the Laplacian of the grey image (higher = sharper)."""
    import imageio.v3 as iio
    from scipy.ndimage import laplace

    want, vals = set(frames), []
    for i, f in enumerate(iio.imiter(video)):
        if i in want:
            vals.append(float(laplace(f[..., :3].astype(np.float32).mean(-1)).var()))
    if not vals:
        raise ValueError(f"{video}: none of the frames {sorted(want)[:3]}... exist")
    return float(np.mean(vals))


def quality(sharp: dict[tuple[str, str], float | None], eye: dict[str, str]) -> tuple[str, list[str]]:
    """sharp[(setting, uid)] for x1.0_full / ttm_3_7_full; eye[uid] for ttm_3_7_full. -> pass / fail / not checked."""
    lines, ok = [], True
    for uid in FULL_CASES:
        a, b, call = sharp.get(("ttm_3_7_full", uid)), sharp.get(("x1.0_full", uid)), eye.get(uid)
        if a is None or b is None or call is None:
            return "not checked", [f"quality: missing finished clip or eye call for {uid[:26]}"]
        if call not in EYE_CALLS:
            raise ValueError(f"eye call for {uid}: {call!r} is not one of {EYE_CALLS}")
        share = a / b if b > 0 else float("inf")
        good = share >= SHARP_SHARE and call != "severe"
        ok &= good
        lines.append(f"quality {uid[:26]}: hidden-frame sharpness ttm {a:.1f} vs x1.0 {b:.1f} ({share:.2f}x, needs "
                     f"{SHARP_SHARE}), eye '{call}' -> {'ok' if good else 'FAIL'}")
    return ("pass" if ok else "fail"), lines


def verdict(t: pd.DataFrame, quality_result: str = "not checked") -> tuple[str, dict]:
    lines, result = [], {}
    missing = t[~t["found"]]
    if len(missing):
        lines.append(f"MISSING {len(missing)} checks (verdict not final): "
                     + ", ".join(f"{r.setting}/{r.uid[:24]}" for r in missing.itertuples()))
    vis = t.pivot(index="uid", columns="setting", values="iou_visible")
    hid = t.pivot(index="uid", columns="setting", values="iou_hidden").fillna(0)
    place = t.pivot(index="uid", columns="setting", values="in_place")
    base_n = int(place["x1.0"].sum())
    for s in SETTINGS[1:]:
        n = int(place[s].sum())
        gain = float((hid[s] - hid["x1.0"]).mean())
        works = n >= base_n + MORE_IN_PLACE and gain >= MIN_GAIN
        lost = int((place["x1.0"] & ~place[s]).sum())
        share = float(vis[s].mean() / vis["x1.0"].mean()) if vis["x1.0"].mean() > 0 else float("inf")
        harmless = share >= VISIBLE_SHARE and lost <= SLACK
        if not (works and harmless):
            call = "not adopted"
        elif s != "ttm_3_7" or quality_result == "pass":
            call = "ADOPTED for Phase 3"
        elif quality_result == "fail":
            call = "places but degrades (fix the guide's hole filling before Phase 3)"
        else:
            call = "places, quality unchecked"
        result[s] = {"in_place": n, "gain": gain, "works": works, "no_harm": harmless, "call": call}
        lines.append(f"{s}: in place {n}/6 vs x1.0 {base_n}/6 (needs +{MORE_IN_PLACE}), mean iou_hidden gain "
                     f"{gain:+.3f} (needs +{MIN_GAIN}) -> {'WORKS' if works else 'does not work'}; iou_visible "
                     f"{share:.2f}x x1.0 (needs {VISIBLE_SHARE}), {lost} case(s) lost that x1.0 kept (max {SLACK}) "
                     f"-> {'no harm' if harmless else 'HARM'} => {call}")
    lines += ["", "Registered Phase 2 verdict: " + "; ".join(f"{s} {r['call']}" for s, r in result.items())
              + (". (Incomplete: see MISSING.)" if len(missing) else "."),
              "", "iou_visible:", vis.round(2).to_string(), "", "iou_hidden:", hid.round(2).to_string(),
              "", "in place:", place.astype("boolean").to_string()]
    return "\n".join(lines), result


def _pairs(items: list[str] | None) -> dict[str, str]:
    return dict(x.split("=", 1) for x in items or [])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--checks", type=Path, required=True)
    ap.add_argument("--outputs", type=Path, help="the run's outputs: <setting>/<uid>_s0/video.mp4 (for quality)")
    ap.add_argument("--hidden", nargs="+", help="<uid>=<hidden frames spec, e.g. 60-80> for FULL_CASES")
    ap.add_argument("--eye", nargs="+", help="<uid>=none|minor|severe: Hans's call on ttm_3_7_full")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args(argv)
    q, qlines = "not checked", []
    if a.outputs:
        sys.path.insert(0, str(Path(__file__).parent))
        from tower import parse_hidden

        hidden, sharp = _pairs(a.hidden), {}
        for setting in FULL:
            for uid in FULL_CASES:
                v = a.outputs / setting / f"{uid}_s{SEED}" / "video.mp4"
                if v.exists() and uid in hidden:
                    sharp[(setting, uid)] = sharpness(v, parse_hidden(hidden[uid]))
        q, qlines = quality(sharp, _pairs(a.eye))
    t = load(a.checks)
    text, _ = verdict(t, q)
    text = "\n".join([*qlines, f"quality: {q}", "", text])
    print(text)
    if a.out:
        a.out.write_text(text + "\n")
        t.to_csv(a.out.with_suffix(".csv"), index=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
