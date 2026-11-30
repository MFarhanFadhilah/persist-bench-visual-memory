"""E3J readout (prereg/E3J.md, amendment 1: every clip stops after step 25). Written before any E3J clip existed.

    E3M_RESULTS=~/e3m_results E3M_MEDIA=~/e3m_media SAM2_CHECKPOINT=... python e3j_results.py [kept neg6 lost neg4]

Per case and condition (slide10_rotonly, slide10_then_x1, slide10_then_x018):
- validity, from the clip's record: the injection (steps 0-9, gap 0, the registered target hashes), the camera
  (rotation-only, or swap_camera x0.001 in every block for steps 0-9 with the run's own scale), and the step-9
  estimates: the two switch clips must be identical there;
- reading 1: SAM2 from the input's frame-0 mask (track_output_object.py, one video frame per latent frame); IoU with
  the requested view's object per latent frame; the mean over the hidden latents; Hans's in-place rule. Read against
  the camera-only clip at the same step, tracked the same way: its step-25 estimate for the building and the tower
  (E3I's rotonly_full, tweedie_s25.mp4), its step-10 preview for the high-rise (the only one; E3I's rotonly);
- reading 2: in the hidden latents, the tracked object's IoU with the pasted footprint and with that camera-only
  clip's own footprint;
- reading 3: PSNR against the requested footage on E3I's known pixels, video frames 20-80, minus the camera-only
  clip's; the same at the decoded step 10; PSNR on the unknown pixels (descriptive);
- reading 5 (amendment 2, descriptive): the following ratio per block at steps 10 and 25, for the requested view's
  object region and its background in the hidden frames (as E3M: report_figures.py / verify_pass2.py), beside E3M's
  baseline at the same steps where it has maps (the building and the tower).
Writes $E3M_RESULTS/analysis/e3j_results.json and figures/e3j_strip_<case>.jpg. A case or clip that is not there yet
is skipped.
"""
import json
import subprocess
import sys
from pathlib import Path

import _paths  # noqa: E402  (puts the repository on sys.path; locations come from the environment)
import cv2
import numpy as np

from vmem.analysis.e3m import BACKGROUND, OBJECT, Clip
from vmem.data.inputs import load_mask
from vmem.data.tokens import TokenGrid, latent_frames_from_video_frames, parse_frame_ranges

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "2026-11-19_offset-cameras" / "scripts"))
import e3o_measure as m  # noqa: E402

CONDS = ("slide10_rotonly", "slide10_then_x1", "slide10_then_x018")
SWITCH = {"slide10_then_x1": 1.0, "slide10_then_x018": 0.1794}          # the run's own camera scale after step 9
# per case: the camera-only clip read against (run, video file: the same step as E3J's step-25 video where it exists)
CASES = {
    "kept": dict(uid="People_Blogs_4AEMa_Zt4_4_0000007_obj_0000", name="white building",
                 camera_only=("E3I/rotonly_full", "tweedie_s25.mp4", 25)),
    "lost": dict(uid="Film_Animation_vwTFMeeFads_0000017_obj_0003", name="dam tower",
                 camera_only=("E3I/rotonly_full", "tweedie_s25.mp4", 25)),
    "neg6": dict(uid="Travel_Events_yd5rmt7dn0s_0000035_obj_0001", name="high-rise",
                 camera_only=("E3I/rotonly", "video.mp4", 10)),               # only a step-10 preview exists
    "neg4": dict(uid="Science_Technology_NCV9Zaha1uY_0000035_obj_0016", name="tree", camera_only=None),
}
STEPS = (10,)
STOP_AFTER = 25
LATE = range(20, 81)
G = TokenGrid()
TRACKER = Path(__file__).resolve().parents[2] / "2026-10-29_e3k-cut-e3s-screen" / "scripts" / "track_output_object.py"
# reading 1's classes for the white building (the registered hypothesis case)
WORKS, PARTLY, HARM = 0.45, 0.375, 0.275


def psnr(a, b, sel):
    if not sel.any():
        return float("nan")
    mse = np.mean((a[sel].astype(float) - b[sel].astype(float)) ** 2)
    return float(10 * np.log10(255.0 ** 2 / max(mse, 1e-9)))


def unpack(path, key="masks"):
    z = np.load(path)
    return np.unpackbits(z[key])[: int(np.prod(z["shape"]))].reshape(z["shape"]).astype(bool)


def tracked(name, run, uid, video="video.mp4"):
    f = _paths.MASKS / f"{name}.npz"
    if not f.exists():
        subprocess.run([sys.executable, str(TRACKER), name, "--run", run, "--uid", uid, "--subset", "static",
                        "--seed", "0", "--prompt", "input", "--video", video], check=True, stdout=subprocess.DEVNULL)
    return unpack(f)[[4 * k for k in range(G.f)]]


def iou(a, b):
    return float((a & b).sum() / max((a | b).sum(), 1))


def following(c, kind, step):
    """E3M's following ratio, per block: for each hidden frame's generated region (kind), the region's attention over
    the input video as a distribution within each input frame; its enrichment on the input object's position in the
    same input frame, over its enrichment on the object's position taken from another frame, over every pair of
    visible input frames whose object footprints overlap by less than 0.2 IoU (1: no following). NaN without maps."""
    if "maps" not in c.steps or step not in c.steps["maps"]:
        return None
    _, inp_obj = c.object_grids()
    vis = [t for t in c.input_visible if inp_obj[t].sum() >= 4]
    pairs = [(t, u) for t in vis for u in vis if t != u and iou(inp_obj[t], inp_obj[u]) < 0.2]
    if not pairs:
        return None
    maps = c.array("maps")
    si = c.steps["maps"].index(step)
    out = []
    for j, _b in enumerate(c.blocks["maps"]):
        rr = []
        for f in c.hidden:
            g = c.gid(0, f, kind)
            if c.sizes[g] == 0:
                continue
            x = np.asarray(maps[si, j, g, c.frames:], np.float64)
            a = x / x.reshape(c.frames, -1).sum(1)[:, None, None]

            def enr(t, msk, a=a):
                return a[t][msk].sum() / (msk.sum() / (c.height * c.width))
            rr.append(np.mean([enr(t, inp_obj[t]) for t, _ in pairs]) / np.mean([enr(t, inp_obj[u]) for t, u in pairs]))
        out.append(float(np.nanmean(rr)) if rr else float("nan"))
    return out


def following_summary(path, steps=(10, 25)):
    """The following ratio of one logged clip: per step and region, every block, block 18 and the median of 15-25."""
    if not (Path(path) / "logs.npz").exists():
        return None
    try:
        c = Clip.load(path)
    except (KeyError, ValueError, StopIteration):
        return None
    res = {}
    for step in steps:
        for kind, name in ((OBJECT, "object"), (BACKGROUND, "background")):
            v = following(c, kind, step)
            if v is None:
                continue
            blocks = c.blocks["maps"]
            mid = [v[blocks.index(b)] for b in range(15, 26) if b in blocks]
            res.setdefault(str(step), {})[name] = {"perBlock": v, "block18": v[blocks.index(18)] if 18 in blocks else None,
                                                   "median15_25": float(np.nanmedian(mid)) if mid else None}
    return res or None


def building_class(v):
    return "works" if v >= WORKS else "partly" if v >= PARTLY else "no gain" if v >= HARM else "harm"


def validity(rec, cond, target):
    """The checks of prereg/E3J.md on one clip's record: (ok, what was recorded)."""
    hooks = rec.get("hooks") or {}
    inj, abl = hooks.get("inject") or {}, hooks.get("ablation") or {}
    cfg = (rec.get("config") or {}).get("sampling") or {}
    got = {"injectSteps": inj.get("applied_steps"), "gap": inj.get("into_model_max_gap"), "sha": inj.get("target_sha256"),
           "stepsTaken": hooks.get("steps_taken"), "rotationOnly": bool(cfg.get("camera_rotation_only")),
           "runScale": cfg.get("camera_translation_scale", 1.0),
           "swap": None if not abl else {"mode": abl.get("mode"), "steps": abl.get("steps"), "blocks": abl.get("blocks"),
                                         "branches": abl.get("branches"),
                                         "scale": (abl.get("camera") or {}).get("translation_scale")}}
    got["stopAfter"] = (hooks.get("tweedie") or {}).get("stop_after")
    ok = (got["injectSteps"] == list(range(10)) and got["gap"] == 0 and got["sha"] == target
          and got["stepsTaken"] == STOP_AFTER + 1 and got["stopAfter"] == STOP_AFTER)
    if cond == "slide10_rotonly":
        ok = ok and got["rotationOnly"] and got["swap"] is None
    else:
        s = got["swap"] or {}
        ok = (ok and not got["rotationOnly"] and abs(float(got["runScale"]) - SWITCH[cond]) < 1e-9
              and s.get("mode") == "swap_camera" and s.get("steps") == list(range(10)) and s.get("blocks") == list(range(30))
              and sorted(s.get("branches") or []) == ["cond", "uncond"] and s.get("scale") == 0.001)
    return bool(ok), got


def step9(clip):
    with np.load(clip / "logs.npz") as z:
        steps = [int(s) for s in z["tweedie_steps"]]
        return z["tweedie_x0"][steps.index(9)].astype(np.float32) if 9 in steps else None


def main(argv=None) -> int:
    roles = list(argv if argv is not None else sys.argv[1:]) or list(CASES)
    targets = json.loads((_paths.ANALYSIS / "e3j_target.json").read_text())
    out_f = _paths.ANALYSIS / "e3j_results.json"
    res = json.loads(out_f.read_text()) if out_f.exists() else {}
    for role in roles:
        c, t = CASES[role], targets[role]
        uid = c["uid"]
        clips = {cond: _paths.RESULTS / "outputs" / "E3J" / cond / f"{uid}_s0" for cond in CONDS}
        have = [cond for cond in CONDS if (clips[cond] / "video.mp4").exists()]
        if not have:
            print(f"{role}: no E3J clip yet")
            continue
        d = _paths.MEDIA / "static" / uid
        case = json.loads((d / "case.json").read_text())
        hid = latent_frames_from_video_frames(parse_frame_ranges(case["hidden_frames"]), G)
        lat = [4 * k for k in range(G.f)]
        ref = m.input_rgb(d / "reference.mp4")
        known = np.load(d / "e3i_mask.npz")["known"]                    # E3I's known pixels, for reading 3
        refm = load_mask(str(d / "reference_mask.npz"), G) > 0
        paste_f = _paths.ANALYSIS / f"e3j_paste_{role}.npz"
        slid = unpack(paste_f, "slid") if paste_f.exists() else None
        pasted = unpack(paste_f, "paste") if paste_f.exists() else None
        base = pass1 = None
        if c["camera_only"]:                                             # tracked and read exactly as the E3J clips
            run, vid, step = c["camera_only"]
            pass1 = tracked(f"e3j_cameraonly_s{step}_{role}", run, uid, vid)
            v0 = m.clip_frames(_paths.RESULTS / "outputs" / run / f"{uid}_s0" / vid)
            per0 = [iou(a, b) for a, b in zip(pass1, refm[lat])]
            pres0 = float(np.mean([pass1[k].any() for k in hid]))
            base = {"clip": f"{run}/{vid}", "step": step, "iouPerLatent": per0,
                    "iouHidden": float(np.mean([per0[k] for k in hid])), "presentHidden": pres0,
                    "psnrKnownLate": float(np.nanmean([psnr(v0[f], ref[f], known[f]) for f in LATE]))}
            base["inPlace"] = bool(pres0 >= 0.5 and base["iouHidden"] >= 0.15)
        ao = t.get("analysisOnly") or {}
        r = {"uid": uid, "name": c["name"], "hiddenLatents": hid, "pasted": t["pasted"], "depthRule": t.get("depthRule"),
             "ceiling": ao.get("mean"), "cameraOnly": base, "conditions": {}}
        x9, rows = {}, [("requested view", ref)]
        for cond in have:
            clip = clips[cond]
            meta = json.loads((clip / "meta.json").read_text())
            rec = meta.get("record") or meta
            rec = {**rec, "config": meta.get("config") or rec.get("config")}
            ok, got = validity(rec, cond, t["sha256"])
            x9[cond] = step9(clip)
            final = m.clip_frames(clip / "video.mp4")
            tr = tracked(f"e3j_{cond}_{role}", f"E3J/{cond}", uid)
            per = [iou(a, b) for a, b in zip(tr, refm[lat])]
            present = float(np.mean([tr[k].any() for k in hid]))
            iou_h = float(np.mean([per[k] for k in hid]))
            q = {"valid": ok, "recorded": got, "iouPerLatent": per, "iouHidden": iou_h, "presentHidden": present,
                 "inPlace": bool(present >= 0.5 and iou_h >= 0.15),
                 "psnrKnownLate": float(np.nanmean([psnr(final[f], ref[f], known[f]) for f in LATE])),
                 "psnrUnknownLate": float(np.nanmean([psnr(final[f], ref[f], ~known[f]) for f in LATE])),
                 "minutes": rec.get("minutes"), "commit": (rec.get("git_commit") or "")[:7]}
            for s in STEPS:
                p = clip / f"tweedie_s{s:02d}.mp4"
                if p.exists():
                    tw = m.clip_frames(p)
                    q[f"psnrKnownLate_s{s}"] = float(np.nanmean([psnr(tw[f], ref[f], known[f]) for f in LATE]))
            if base is not None:                                         # reading 1 against the camera-only clip
                q["gainOverCameraOnly"] = iou_h - base["iouHidden"]
                delta = q["psnrKnownLate"] - base["psnrKnownLate"]       # reading 3
                q.update({"deltaKnownVsCameraOnly": delta, "layout": "adds layout beyond the camera" if delta >= 3 else
                          "adds nothing measurable" if delta <= 1 else "adds partly"})
            if role == "kept":
                q["reading1"] = building_class(iou_h)
            if slid is not None and pass1 is not None:                   # reading 2
                a = float(np.mean([iou(tr[k], slid[lat[k]]) for k in hid]))
                b = float(np.mean([iou(tr[k], pass1[k]) for k in hid]))      # pass1: one mask per latent
                q.update({"iouWithPaste": a, "iouWithRotationOnlyFootprint": b,
                          "reading2": "kept where injected" if a >= 0.5 and a > b else "snapped back" if b > a else "elsewhere"})
                sel = [pasted[f] for f in range(len(pasted))]
                vals = [psnr(final[f], ref[f], sel[f]) for f in range(len(sel)) if sel[f].any()]
                q["psnrOnPaste"] = float(np.nanmean(vals)) if vals else None
            q["following"] = following_summary(clip)                    # reading 5
            r["conditions"][cond] = q
            rows.append((cond, final))
            print(f"{role:<4} {cond:<18} valid {ok!s:<5} IoU hidden {iou_h:.3f} (present {present:.2f}, in place "
                  f"{q['inPlace']})" + (f" | {q['reading1']}" if "reading1" in q else "")
                  + (f" | gain over camera only {q['gainOverCameraOnly']:+.3f}" if base is not None else "")
                  + (f" | paste {q['iouWithPaste']:.2f} / rotation-only footprint {q['iouWithRotationOnlyFootprint']:.2f} -> "
                     f"{q['reading2']}" if "reading2" in q else "")
                  + f" | known {q['psnrKnownLate']:.1f} dB" + (f" ({q['deltaKnownVsCameraOnly']:+.1f}: {q['layout']})"
                                                               if base is not None else ""))
            if not ok:
                print(f"     NOT VALID: {json.dumps(got)}")
        # the step-9 estimates: identical in the two switch clips; the rotation-only clip against them
        a, b, c0 = (x9.get(k) for k in ("slide10_then_x1", "slide10_then_x018", "slide10_rotonly"))
        chk = {}
        if a is not None and b is not None:
            chk["switchClipsMaxDiff"] = float(np.abs(a - b).max())
            chk["switchClipsIdentical"] = bool(chk["switchClipsMaxDiff"] == 0.0)
        if a is not None and c0 is not None:
            chk["x0001VsRotationOnlyRel"] = float(np.linalg.norm(a - c0) / max(np.linalg.norm(c0), 1e-12))
            chk["readAsRotationOnly"] = bool(chk["x0001VsRotationOnlyRel"] <= 0.01)
        r["step9"] = chk
        r["followingE3MBaseline"] = following_summary(_paths.RESULTS / "outputs" / "E3M" / "baseline" / f"{uid}_s0")
        for cond, q in r["conditions"].items():
            fo = q.get("following") or {}
            line = " | ".join(f"step {s}: object b18 {v['object']['block18']:.2f}, median 15-25 {v['object']['median15_25']:.2f}"
                              for s, v in fo.items() if "object" in v)
            if line:
                print(f"{role:<4} {cond:<18} following: {line}")
        if chk:
            print(f"{role:<4} step 9: {chk}")
        if "slide10_rotonly" in r["conditions"]:
            order = {"harm": 0, "no gain": 1, "partly": 2, "works": 3}
            c1 = r["conditions"]["slide10_rotonly"]
            if role == "kept":
                r["releaseCameraMatters"] = bool(any(order[r["conditions"][k]["reading1"]] > order[c1["reading1"]]
                                                     for k in SWITCH if k in r["conditions"]))
        res[role] = r
        out_f.write_text(json.dumps(res, indent=1, default=float))
        # strip: the requested view, then each clip; its object outlined white, the paste green
        sheet = []
        for label, video in rows:
            tiles = []
            for f in (0, 20, 40, 60, 72, 80):
                im = video[f].copy()
                for msk, col in ((refm[f], (255, 255, 255)),) + (((pasted[f], (0, 255, 0)),) if pasted is not None else ()):
                    cnts, _ = cv2.findContours(msk.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    cv2.drawContours(im, cnts, -1, col, 2)
                for th, col in ((5, (0, 0, 0)), (2, (255, 255, 0))):
                    cv2.putText(im, f"{c['name']} {label} f{f}", (10, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.8, col, th)
                tiles.append(cv2.resize(im, (320, 185)))
            sheet.append(np.concatenate(tiles, 1))
        _paths.FIGURES.mkdir(parents=True, exist_ok=True)
        fig = _paths.FIGURES / f"e3j_strip_{role}.jpg"
        cv2.imwrite(str(fig), cv2.cvtColor(np.concatenate(sheet, 0), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 84])
        print("wrote", fig)
    print("wrote", out_f) if res else print("no E3J clip to read yet")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
