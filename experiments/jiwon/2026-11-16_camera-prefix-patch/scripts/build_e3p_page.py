"""The camera-thread results page: one tab each for E3P (the camera-prefix patch and its window conditions), E3T (the
translation-parallax pilot: aggregate correlations only, never the per-case scores) and E3O (offset cameras).

E3P: 
Reads analysis/e3p_results.json (run e3p_results.py first), the
SAM2 tracks under output_masks/, the requested footprint (the case's reference mask on the token grid, from the
E3R clip) and the step-10 preview videos. Writes $E3M_RESULTS/site/e3p/: index.html (e3p_template.html with the data
inlined), strips/<clip>.jpg (video frames 0, 8, 16, 32, 48, 64, 80 = latent 0, 2, 4, 8, 12, 16, 20, with the
requested footprint outlined in white and the tracked tower tinted magenta) and videos/<clip>.mp4.
E3T: analysis/e3t_parallax.json (its "table", "primaryGain", "bestDepth" and "n"; the "cases" list is not read).
E3O: analysis/e3o/{e3o_results.json, e3o_amended.json, stereo_<scene>.npz} (e3o_measure.py run and amended), and the
clips under outputs/E3O, and the ground truth from e3o_truth.py (e3o_truth.json, truth/*.mp4, figures/e3o_truth_*);
writes e3o/<scene>.jpg (frame 28 of the input and of every condition), e3o/<scene>_truth.jpg, e3o/truth/*.mp4 and
e3o/videos/<scene>_<condition>.mp4 (each clip; "input" = the footage at the model's 832 x 480 frames).
E3I: analysis/e3i_results[_full|_more|_control][_rp].json (e3i_results.py; _rp: the withdrawn turned tracker start),
e3i_targets*.json, e3i_filler_test.json, e3i_rotonly_geometry.json, e3i_frame0.json, figures/e3i_control_kept_16_48.jpg,
the tracks under output_masks/e3i_*, the clips under outputs/E3I and outputs/E3M/baseline, each case's e3i_target.mp4;
writes e3i/.
"""
import json
import shutil
from pathlib import Path

import _paths  # noqa: E402  (puts the repository on sys.path; locations come from the environment)
import imageio.v2 as imageio
import numpy as np
from PIL import Image

from vmem.analysis.e3m import Clip  # noqa: E402

UID = "Film_Animation_vwTFMeeFads_0000017_obj_0003"
LATENT = [0, 2, 4, 8, 12, 16, 20]
TW, TH = 208, 120                       # 4 px per token on the 30 x 52 grid
SITE = _paths.SITE / "e3p"
HERE = Path(__file__).resolve().parent


def outline(mask):
    m = np.kron(mask.astype(np.uint8), np.ones((4, 4), np.uint8)).astype(bool)
    inner = m.copy()
    inner[1:-1, 1:-1] = m[1:-1, 1:-1] & m[:-2, 1:-1] & m[2:, 1:-1] & m[1:-1, :-2] & m[1:-1, 2:]
    return m & ~inner


def strip(video, track, ref, out, latents=LATENT):
    r = imageio.get_reader(video)
    frames = {i: np.asarray(f) for i, f in enumerate(r) if i in [4 * k for k in latents]}
    r.close()
    tiles = []
    for k in latents:
        im = np.asarray(Image.fromarray(frames[4 * k]).resize((TW, TH), Image.BILINEAR)).astype(np.float32)
        if track is not None:
            t = np.kron(track[k].astype(np.uint8), np.ones((4, 4), np.uint8)).astype(bool)
            im[t] = 0.55 * im[t] + 0.45 * np.array([232, 123, 164], np.float32)
        edge = outline(ref[k])
        halo = np.zeros_like(edge)
        halo[1:, :] |= edge[:-1, :]
        halo[:-1, :] |= edge[1:, :]
        halo[:, 1:] |= edge[:, :-1]
        halo[:, :-1] |= edge[:, 1:]
        im[halo & ~edge] = 0
        im[edge] = 255
        tiles.append(im.clip(0, 255).astype(np.uint8))
    gap = np.full((TH, 3, 3), 255, np.uint8)
    row = np.concatenate(sum(([t, gap] for t in tiles), [])[:-1], axis=1)
    Image.fromarray(row).save(out, quality=82)


def blocks_of(cond):
    if cond == "units":
        return list(range(30))
    if cond.startswith("pre_b00-"):
        return list(range(0, int(cond[-2:]) + 1))
    if cond.startswith("suf_b"):
        return list(range(int(cond[5:7]), 30))
    if cond.startswith("win_b"):
        return list(range(int(cond[5:7]), int(cond[8:10]) + 1))
    if cond.startswith("ex_b"):
        return [i for i in range(30) if not int(cond[4:6]) <= i <= int(cond[7:9])]
    return []


ref_clip = Clip.load(str(_paths.RESULTS / "outputs" / "E3R" / "baseline" / f"{UID}_s0"))
ref, _ = ref_clip.object_grids()
for d in ("strips", "videos"):
    (SITE / d).mkdir(parents=True, exist_ok=True)

e3p = json.loads((_paths.ANALYSIS / "e3p_results.json").read_text())
rows = []
for key, r in e3p["runs"].items():
    clip = _paths.RESULTS / "outputs" / "E3P" / r["condition"] / f"{UID}_s{r['seed']}"
    track = np.load(_paths.MASKS / f"e3p_{key}.npz")["grid"]
    strip(clip / "video.mp4", track, ref, SITE / "strips" / f"e3p_{key}.jpg")
    shutil.copy(clip / "video.mp4", SITE / "videos" / f"e3p_{key}.mp4")
    meta = json.loads((clip / "meta.json").read_text())["record"]
    rows.append({**{k: r[k] for k in ("condition", "seed", "inPlace", "iouHidden", "iouVisible", "presentHidden",
                                       "firstOff", "sizeRatioHidden", "iouPerFrame", "areaPerFrame", "psnrEarly",
                                       "brokenFlag", "imageBroken")},
                 "key": key, "blocks": blocks_of(r["condition"]), "sha": r["sha256"][:12],
                 "minutes": meta["minutes"], "strip": f"strips/e3p_{key}.jpg", "video": f"videos/e3p_{key}.mp4"})

data = {"e3p": {"rows": rows, "reading": e3p["reading"], "rule": e3p["rule"]},
        "footprintTokens": [int(ref[k].sum()) for k in range(ref_clip.frames)],
        "latentStrip": LATENT}

# E3D: zero_branch on each group of three blocks, lost case, seed 0, step-10 previews (run e3d_results.py first)
E3D_EYE = {"drop_b12-14", "drop_b18-20", "drop_b24-26"}       # finding 37: these dissolve after frame 0 by eye
e3d = json.loads((_paths.ANALYSIS / "e3d_results.json").read_text())
e3d_rows = []
for cond, r in e3d["conditions"].items():
    clip = _paths.RESULTS / "outputs" / "E3D" / cond / f"{UID}_s0"
    track = np.load(_paths.MASKS / f"e3d_{cond}.npz")["grid"]
    strip(clip / "video.mp4", track, ref, SITE / "strips" / f"e3d_{cond}.jpg")
    shutil.copy(clip / "video.mp4", SITE / "videos" / f"e3d_{cond}.mp4")
    e3d_rows.append({"condition": cond, "call": r["call"], "iouVisible": r["iouVisible"], "firstOff": r["firstOff"],
                     "psnrEarly": r["psnrEarly"],
                     "blocks": [] if cond == "baseline" else list(range(int(cond[6:8]), int(cond[9:11]) + 1)),
                     "iouPerFrame": [f["iouRequested"] for f in r["frames"]],
                     "areaPerFrame": [f["drawn"] for f in r["frames"]], "eyeDissolves": cond in E3D_EYE,
                     "strip": f"strips/e3d_{cond}.jpg", "video": f"videos/e3d_{cond}.mp4"})
data["e3d"] = {"rows": e3d_rows, "off": e3d["off"], "determinism": e3d.get("determinism")}
E3O_SCRIPTS = HERE.parents[1] / "2026-11-19_offset-cameras" / "scripts"


def e3t_data():
    f = _paths.ANALYSIS / "e3t_parallax.json"
    if not f.exists():
        return None
    d = json.loads(f.read_text())
    table = {k: {o: {"rho": v[o]["rho"], "ci": v[o]["ci"]} for o in ("rcm_inv", "gen3c_inv", "rcm_vis", "gen3c_vis")
                 if o in v} for k, v in d["table"].items()}
    return {"n": d["n"], "table": table, "primaryGain": d["primaryGain"], "bestDepth": d["bestDepth"]}


def e3o_data():
    a = _paths.ANALYSIS / "e3o"
    if not (a / "e3o_results.json").exists() or not (a / "e3o_amended.json").exists():
        return None
    import sys
    sys.path.insert(0, str(E3O_SCRIPTS))
    import e3o_measure as m

    res, am = json.loads((a / "e3o_results.json").read_text()), json.loads((a / "e3o_amended.json").read_text())
    stereo = {}
    for role in m.SCENES:
        z = np.load(a / f"stereo_{role}.npz")
        v = np.concatenate([z[f"rho_{k}"][z[f"valid_{k}"]] for k in m.FRAMES])
        stereo[role] = {"medianDepth": float(1 / np.median(v)),
                        "p10": float(1 / np.percentile(v, 90)), "p90": float(1 / np.percentile(v, 10)),
                        "valid": float(np.mean([z[f"valid_{k}"].mean() for k in m.FRAMES]))}
    (SITE / "e3o").mkdir(parents=True, exist_ok=True)
    conds = ["off0", "side0p5", "side1", "side4", "fwd1", "fwd4"]
    (SITE / "e3o" / "videos").mkdir(parents=True, exist_ok=True)
    for role, uid in m.SCENES.items():
        inp = m.input_rgb(_paths.MEDIA / "static" / uid / "reference.mp4")       # the model's own 832 x 480 frames
        imageio.mimwrite(SITE / "e3o" / "videos" / f"{role}_input.mp4", list(inp), fps=30, quality=7)
        for c in conds:
            shutil.copy(m.clip_dir(_paths.RESULTS, c, uid) / "video.mp4", SITE / "e3o" / "videos" / f"{role}_{c}.mp4")
        frames = [inp[28]]
        frames += [m.clip_frames(m.clip_dir(_paths.RESULTS, c, uid) / "video.mp4")[28] for c in conds]
        tiles = [np.asarray(Image.fromarray(f).resize((320, 185), Image.BILINEAR)) for f in frames]
        gap = np.full((185, 4, 3), 255, np.uint8)
        Image.fromarray(np.concatenate(sum(([tl, gap] for tl in tiles), [])[:-1], axis=1)).save(
            SITE / "e3o" / f"{role}.jpg", quality=84)

    def corr(c):
        out = {}
        for cond in ("side1", "side4"):
            for step, v in c.get(cond, {}).items():
                out[f"{cond}_{step}"] = {"onset": v["use_onset"], "maxB": v["max_b"], "blocks": [
                    {"block": r["block"], "b": r["avg"]["b"], "n": r["avg"]["n"], "a": r["avg"]["a"],
                     "scenes": {s: {"a": q["a"][0], "b": q["b"], "n": q["n"], "pred": q["median_pred_x"],
                                    "meas": q["median_meas_x"]}
                                for s, q in r["avg"]["per_scene"].items()}} for r in v["blocks"]]}
        return out

    truth, truth_videos = None, False
    if (a / "e3o_truth.json").exists():                          # e3o_truth.py frames (and render): the ground truth
        truth = json.loads((a / "e3o_truth.json").read_text())
        for role in m.SCENES:
            shutil.copy(_paths.FIGURES / f"e3o_truth_{role}.jpg", SITE / "e3o" / f"{role}_truth.jpg")
        vids = [a / "truth" / f"{role}_{c}.mp4" for role in m.SCENES for c in m.CONDITIONS]
        truth_videos = all(v.exists() for v in vids)
        if truth_videos:
            (SITE / "e3o" / "truth").mkdir(parents=True, exist_ok=True)
            for v in vids:
                shutil.copy(v, SITE / "e3o" / "truth" / v.name)

    return {"identity": res["identity"], "registered": {"matches": res["matches"], "readings": res["readings"]},
            "truth": truth, "truthVideos": truth_videos,
            "exploratory": am["exploratory_implied_all_matches"], "stereo": stereo,
            "corr": corr(am["correspondence_attended"]), "corrRegistered": corr(res["correspondence"]),
            "probes": res.get("probes"), "conds": ["input"] + conds, "scenes": m.SCENES,
            "fx": float(m.model_K(_paths.MEDIA / "static" / m.SCENES["near"])[0, 0])}


def poses_view(rel):
    """Per latent pose: the centre (x right, y down, z forward, in the origin pose's camera axes), |t|, the rotation
    from the origin pose (degrees) and the viewing direction (the pose's own z axis) in the same axes."""
    out = []
    for i, r in enumerate(rel):
        ang = float(np.degrees(np.arccos(np.clip((np.trace(r[:3, :3]) - 1) / 2, -1, 1))))
        c, f = r[:3, 3], r[:3, 2]
        out.append({"i": i, "x": float(c[0]), "y": float(c[1]), "z": float(c[2]), "t": float(np.linalg.norm(c)),
                    "rot": ang, "dx": float(f[0]), "dz": float(f[2])})
    return out


def path_of(rel):
    return float(np.linalg.norm(np.diff(rel[:, :3, 3], axis=0), axis=1).sum())


def camera_data():
    """What the model received as its camera: exactly vmem.data.cameras.relative_poses on the case's files, as
    vmem.data.inputs.load_camera builds them (21 latent poses = every 4th of 81)."""
    from vmem.data.cameras import LATENT_STRIDE, relative_poses

    d = _paths.MEDIA / "static" / UID
    tgt, inp = np.load(d / "target_c2w.npy")[::LATENT_STRIDE], np.load(d / "input_c2w.npy")[::LATENT_STRIDE]
    gap = [float(np.degrees(np.arccos(np.clip((np.trace(a[:3, :3].T @ b[:3, :3]) - 1) / 2, -1, 1))))
           for a, b in zip(inp, tgt)]
    r10, r018 = relative_poses(tgt, inp, 1.0), relative_poses(tgt, inp, 0.1794)
    e3p = {"x10": poses_view(r10), "x018": poses_view(r018), "input": poses_view(relative_poses(inp, inp, 1.0)),
           "gap": gap, "path10": path_of(r10), "path018": path_of(r018),
           "sharedCentres": float(np.abs(tgt[:, :3, 3] - inp[:, :3, 3]).max())}
    import sys
    sys.path.insert(0, str(E3O_SCRIPTS))
    import e3o_measure as m

    e3o = {}
    for role, uid in m.SCENES.items():
        c2w = np.load(_paths.MEDIA / "static" / uid / "target_c2w.npy")[::LATENT_STRIDE]
        base = relative_poses(c2w, c2w, 1.0, None)
        e3o[role] = {"base": poses_view(base), "path": path_of(base), "turn": poses_view(base)[-1]["rot"],
                     "shifted": {c: poses_view(relative_poses(c2w, c2w, 1.0, {"x": v[0], "y": v[1], "z": v[2],
                                                                               "ramp_latent": 5}))
                                 for c, v in m.CONDITIONS.items()}}
    inp_frames = m.input_rgb(_paths.MEDIA / "static" / UID / "source.mp4")
    imageio.mimwrite(SITE / "videos" / "e3p_input.mp4", list(inp_frames), fps=30, quality=7)
    return {"e3p": e3p, "e3o": e3o}


E3I_SCRIPTS = HERE.parents[1] / "2026-11-26_injected-reprojection" / "scripts"
E3I_LATENTS = [0, 4, 8, 12, 16, 18, 20]          # strip frames: video 0, 16, 32, 48, 64, 72, 80
E3I_NAMES = {"kept": "white building", "lost": "dam tower", "neg4": "tree in a snowy forest",
             "neg6": "high-rise by a city park"}
# The gate (target vs reference on its known pixels, frames 20-80; the same warp with the rotation inverted), as
# e3i_targets.py printed it: kept/lost when it was added (prereg/E3I.md amendment 7b; e3i_targets.json predates it),
# neg4/neg6 from e3i_targets_neg4_neg6.json.
E3I_GATE_FIRST = {"kept": {"psnrKnownVsReference": 36.2, "psnrInvertedControl": 9.0, "passed": True},
                  "lost": {"psnrKnownVsReference": 41.7, "psnrInvertedControl": 11.8, "passed": True}}


def e3i_data():
    """E3I's four sets as e3i_results.py wrote them (run it first for the step-10 run, `full`, `more` and `control`;
    the first three also with --prompt reprojected). Every set is read with the input-mask tracker start, as
    registered (amendment 9a withdrew amendment 8's turned start, which rides along where it was run). Also amendment
    9's checks: the filler test (c), the rotation-only geometry (d) and frame 0 (e). Writes
    e3i/videos/<case>_{input,reference,target}.mp4 (the model's 832 x 480 frames), e3i/videos/<set>_<case>_<cond>.mp4,
    and the matching strips under e3i/strips/."""
    a = _paths.ANALYSIS
    files = {s: (a / f"e3i_results{'_' + s if s else ''}.json", a / f"e3i_results{'_' + s if s else ''}_rp.json")
             for s in ("", "full", "more", "control", "highrise", "highrise_full")}
    checks = {k: a / f"e3i_{k}.json" for k in ("filler_test", "rotonly_geometry", "frame0")}
    if not all(pair[0].exists() for pair in files.values()) or not all(p.exists() for p in checks.values()):
        return None
    import sys
    sys.path.insert(0, str(E3I_SCRIPTS))
    import e3i_results as R
    import e3o_measure as m

    from vmem.data.cameras import LATENT_STRIDE, relative_poses
    from vmem.data.inputs import load_mask
    from vmem.data.tokens import TokenGrid, mask_to_token_grid

    G = TokenGrid()
    out = SITE / "e3i"
    for d in ("strips", "videos"):
        (out / d).mkdir(parents=True, exist_ok=True)
    targets = {**json.loads((a / "e3i_targets.json").read_text()),
               **json.loads((a / "e3i_targets_neg4_neg6.json").read_text())}
    clean = lambda xs: [None if x is None or not np.isfinite(x) else float(x) for x in xs]  # noqa: E731
    cases, refs = {}, {}
    for role, uid in {**R.PAIR, **R.MORE}.items():
        d = _paths.MEDIA / "static" / uid
        for name, f in (("input", "source.mp4"), ("reference", "reference.mp4")):
            imageio.mimwrite(out / "videos" / f"{role}_{name}.mp4", list(m.input_rgb(d / f)), fps=30, quality=7)
        shutil.copy(d / "e3i_target.mp4", out / "videos" / f"{role}_target.mp4")
        refs[role] = mask_to_token_grid(load_mask(str(d / "reference_mask.npz"), G), G)
        for name in ("reference", "target"):
            strip(out / "videos" / f"{role}_{name}.mp4", None, refs[role], out / "strips" / f"{role}_{name}.jpg",
                  E3I_LATENTS)
        tgt, inp = np.load(d / "target_c2w.npy")[::LATENT_STRIDE], np.load(d / "input_c2w.npy")[::LATENT_STRIDE]
        rel = relative_poses(tgt, inp, 1.0)
        gap = [float(np.degrees(np.arccos(np.clip((np.trace(p[:3, :3].T @ q[:3, :3]) - 1) / 2, -1, 1))))
               for p, q in zip(inp, tgt)]
        t = targets[role]
        cases[role] = {"uid": uid, "name": E3I_NAMES[role], "hidden": R.hidden_frames(uid),
                       "requested": poses_view(rel), "input": poses_view(relative_poses(inp, inp, 1.0)),
                       "end": float(np.linalg.norm(rel[-1, :3, 3])), "path": path_of(rel), "gap": gap,
                       "centreGap": t["centreGap"], "knownShare": t["knownShare"],
                       "known": clean([t["knownSharePerFrame"][f] for f in (0, 40, 60, 80)]),
                       "objectKnown": clean([t["objectInKnownRegion"][f] for f in (0, 40, 60, 80)]),
                       "gate": t.get("check") or E3I_GATE_FIRST.get(role)}
    rows = []
    for key, name in (("step10", ""), ("full", "full"), ("more", "more"), ("control", "control"),
                      ("highrise", "highrise"), ("highrise_full", "highrise_full")):
        S, (f_in, f_rp) = R.SETS[name], files[name]
        res, prompt = json.loads(f_in.read_text()), "input"
        alt = json.loads(f_rp.read_text()) if f_rp.exists() else {}
        for role, uid in S["cases"].items():
            for c, run in S["conds"]:
                r, o = res[f"{role}/{c}"], alt.get(f"{role}/{c}")
                clip = _paths.RESULTS / "outputs" / run / f"{uid}_s0"
                base = f"e3i_{c}_{role}" if run.startswith("E3I/") else f"e3i_{run.replace('/', '_')}_{role}"
                track = np.load(_paths.MASKS / f"{base}.npz")["grid"]
                stem = f"{key}_{role}_{c}"
                strip(clip / "video.mp4", track, refs[role], out / "strips" / f"{stem}.jpg", E3I_LATENTS)
                shutil.copy(clip / "video.mp4", out / "videos" / f"{stem}.mp4")
                meta = json.loads((clip / "meta.json").read_text())
                rec = meta["record"]
                hooks = rec.get("hooks") or {}
                inj = hooks.get("inject")
                rows.append({
                    "set": key, "role": role, "condition": c, "run": run, "base": S["base"],
                    **{k: r.get(k) for k in ("inPlace", "presentHidden", "iouHidden", "hiddenLatents", "psnrKnownLate",
                                             "psnrUnknownLate", "reading")},
                    "iouPerLatent": clean(r["iouPerLatent"]), "delta": r.get(f"deltaKnownVs_{S['base']}"),
                    "steps": {s: r.get(f"psnrKnownLate_s{s}") for s in S["steps"]},
                    "prompt": prompt, "alt": o and {k: o.get(k) for k in ("inPlace", "presentHidden", "iouHidden")},
                    "rotOnly": bool(((meta.get("config") or {}).get("sampling") or {}).get("camera_rotation_only")),
                    "inject": None if not inj else {"applied": inj["applied_steps"], "gap": inj["into_model_max_gap"],
                                                    "sigma": inj["sigma_at_release"], "known": inj["known_share"],
                                                    "sha": inj["target_sha256"]},
                    "stepsTaken": hooks.get("steps_taken"), "stopAfter": (hooks.get("tweedie") or {}).get("stop_after"),
                    "minutes": rec.get("minutes"), "cost": rec.get("cost_usd"), "commit": (rec.get("git_commit") or "")[:7],
                    "strip": f"e3i/strips/{stem}.jpg", "video": f"e3i/videos/{stem}.mp4"})
    clips = {(r["run"], r["role"]): r["cost"] or 0 for r in rows if r["run"].startswith("E3I/")}   # a clip read in two sets counts once
    filler = json.loads(checks["filler_test"].read_text())
    geometry = json.loads(checks["rotonly_geometry"].read_text())
    frame0 = json.loads(checks["frame0"].read_text())
    shutil.copy(_paths.FIGURES / "e3i_control_kept_16_48.jpg", out / "strips" / "control_kept_people.jpg")
    return {"cases": cases, "rows": rows, "latents": E3I_LATENTS, "cost": sum(clips.values()), "clips": len(clips),
            "filler": {"threshold": filler["threshold"], "share": filler["share"],
                       "cases": {k: {"rings": {d: v["contaminated_share"] for d, v in c["by_distance"].items()},
                                     "ring2Median": c["by_distance"]["2"]["median_rel"],
                                     "heldAtErode1": c["by_erode"]["1"]["contaminated_share"],
                                     "floor": c["floor_max_rel"], "smallest": c["smallest_erode_ok"],
                                     "tested": max(int(e) for e in c["by_erode"])}
                                 for k, c in filler["cases"].items()}},
            "geometry": {k: {f: g[f] for f in ("predicted_iou_hidden", "median_offset_px_hidden", "behind_camera_share_hidden",
                                               "median_parallax_deg_hidden", "median_depth_hidden", "travel_end", "explained")}
                         for k, g in geometry.items()},
            "frame0": {"verdict": frame0["verdict"], "counted": frame0["counted"],
                       "rows": [{f: x[f] for f in ("experiment", "uid", "gap_deg", "psnr_vs_input", "psnr_vs_requested",
                                                   "counted", "call")} for x in frame0["rows"]]}}


def e3w_data():
    """E3W (prereg/E3W.md): the slide on the white building and the dam tower (amendment 2: e3w_depth.json,
    e3w_carried.json) and on the high-rise (amendment 3: e3w_highrise.json). Strips are those scripts' own figures, one
    row per case (e3w_depth_strip.jpg holds the building's and the tower's); writes e3w/<case>.jpg and the track tiles."""
    a, fig = _paths.ANALYSIS, _paths.FIGURES
    need = [a / "e3w_depth.json", a / "e3w_carried.json", a / "e3w_highrise.json", fig / "e3w_depth_strip.jpg",
            fig / "e3w_highrise_strip.jpg", fig / "e3w_depth_tracks.jpg", fig / "e3w_highrise_tracks.jpg"]
    if not all(p.exists() for p in need):
        return None
    dep, car, hr = (json.loads(p.read_text()) for p in need[:3])
    out = SITE / "e3w"
    out.mkdir(parents=True, exist_ok=True)
    both = np.asarray(Image.open(fig / "e3w_depth_strip.jpg"))
    h = both.shape[0] // 2
    for i, role in enumerate(("kept", "lost")):                       # row order of e3w_depth.py's figure
        Image.fromarray(both[i * h:(i + 1) * h]).save(out / f"{role}.jpg", quality=82)
    shutil.copy(fig / "e3w_highrise_strip.jpg", out / "neg6.jpg")
    shutil.copy(fig / "e3w_depth_tracks.jpg", out / "tracks_kept_lost.jpg")
    shutil.copy(fig / "e3w_highrise_tracks.jpg", out / "tracks_neg6.jpg")

    def carried(role):
        hid = dep[role]["hiddenLatents"]
        fr = [x["fraction"] for x in car[role] if x and x["k"] in hid and x["fraction"] is not None]
        return float(np.median(fr)) if fr else None

    words = {"kept": dep["reading"]["building_e3w_rule"], "lost": dep["reading"]["primary_tower"]}
    rows = []
    for role, name in (("kept", "white building"), ("lost", "dam tower")):
        r, c = dep[role], dep[role]["rotonly_full"]
        rows.append({"role": role, "name": name, "clip": "rotonly_full", "steps": 50, "hidden": r["hiddenLatents"],
                     "depth": r["depthHidden"]["tracked"], "valid": r["tracked"]["valid"], "tracks": r["tracked"]["tracks"],
                     "scale": 1.0, "unslid": c["unslid"], "slid": c["slide_tracked"],
                     "turnSlid": c["turnSlide_tracked"]["iouHidden"], "carried": carried(role), "reading": words[role],
                     "strip": f"e3w/{role}.jpg"})
    p = hr["clips"]["rotonly"]
    rows.append({"role": "neg6", "name": "high-rise", "clip": "rotonly", "steps": 10, "hidden": hr["hiddenLatents"],
                 "depth": None, "valid": max(x["valid"] for x in hr["depthByScale"]), "tracks": None, "scale": None,
                 "unslid": p["unslid"], "slid": p["slide"], "turnSlid": p["turnSlide"]["iouHidden"], "carried": None,
                 "reading": hr["reading"]["primary"], "strip": "e3w/neg6.jpg",
                 "byScale": [{k: x[k] for k in ("scale", "tracks", "long", "valid")} for x in hr["depthByScale"]],
                 "gateAll": [[{k: g[k] for k in ("Z0", "depth", "valid", "pass")}            # in byScale's order
                              for g in hr["gateAllScales"].get(str(x["scale"]), [])] for x in hr["depthByScale"]],
                 "oracle": [{k: x[k] for k in ("scale", "valid")} for x in hr["oracleDepthByScale"]]})

    # every other E3W result: the first (mask-centroid depth, e3w_warp.py), amendment 1 (turn + slide, e3w_turn.py),
    # amendment 2's full tables (e3w_depth.py, e3w_carried.py) and the reassessment of the failing cases (e3w_reassess.py)
    more = [a / f"e3w_{n}.json" for n in ("warp", "turn", "reassess")]
    figs = {"first.jpg": fig / "e3w_strip.jpg", "turn.jpg": fig / "e3w_turn_strip.jpg", "reassess.jpg": fig / "e3w_reassess.jpg"}
    if not all(p.exists() for p in more) or not all(p.exists() for p in figs.values()):
        return {"rows": rows, "latents": [0, 8, 12, 16, 18, 20]}
    warp, turn, rea = (json.loads(p.read_text()) for p in more)
    for dst, src in figs.items():
        shutil.copy(src, out / dst)

    def ious(d):
        return {k: v["iouHidden"] for k, v in d.items() if isinstance(v, dict) and "iouHidden" in v}

    first, amend1, amend2 = {}, {}, {}
    for role in ("kept", "lost"):
        w, t, dp = warp[role], turn[role], dep[role]
        P0 = np.load(_paths.MEDIA / "static" / w["uid"] / "input_c2w.npy")[0][:3, 3]
        tri = w["triangulation"]
        first[role] = {"frames": tri["n"], "valid": tri["valid"], "parallaxDeg": tri.get("parallax_deg"),
                       "reprojPx": tri.get("median_reproj_px"), "d9": w["depthFrom9d"],
                       "distance": None if tri["W"] is None else float(np.linalg.norm(np.asarray(tri["W"]) - P0)),
                       "clips": {c: {"before": w[c]["before"]["iouHidden"], "after": w[c]["after"]["iouHidden"],
                                     "gain": w[c]["gain"], "oracle": (w[c].get("oracle") or {}).get("iouHidden")}
                                 for c in ("rotonly_full", "inject10_rotonly_full")}}
        r1 = t["rotonly_full"]
        amend1[role] = {"checkA": [x["psnrB"] - x["psnrA"] for x in r1["checkA"]], "checkAHidden": r1["checkAHiddenMeanDb"],
                        "H4": r1["H4"], "gain": r1["gainOverSlide"], "offsetPx": r1["centreOffsetHiddenPx"],
                        "frame0GapDeg": t["frame0GapDeg"], "frame0": r1["frame0"],
                        "clips": {c: ious(t[c]) for c in ("rotonly_full", "inject10_rotonly_full")}}
        keep = ("tracks", "valid", "depth0", "depth0_ci90", "resolved", "share_beyond_infinity", "enough")
        amend2[role] = {"tracked": {k: dp["tracked"].get(k) for k in keep},
                        "oracle": {k: dp["oracleTracked"].get(k) for k in keep}, "depthHidden": dp["depthHidden"],
                        "clips": {c: ious(dp[c]) for c in ("rotonly_full", "inject10_rotonly_full")},
                        "carried": [x for x in car[role] if x]}
    reassess = {}
    for role in ("neg4", "neg6"):
        x = rea[role]
        orc = x["oracleGeometry"]["hidden"]

        def med(key, rows=orc):
            v = [r[key] for r in rows if r.get(key) is not None]
            return float(np.median(v)) if v else None
        reassess[role] = {"name": x["name"], "visible": x["visible"], "hidden": x["hiddenLatents"],
                          "poses": {s: {"turn": x["poses"][s]["rotationDeg"][0], "heading": x["poses"][s]["headingDeg"][0]}
                                    for s in ("input", "requested")},
                          "turnFront": float(np.mean([r["turn_front"] for r in orc])) if orc else None,
                          "turnInFrame": float(np.mean([r["turn_inFrame"] for r in orc])) if orc else None,
                          "pivot": med("pivot"), "travel": med("travel"), "depthReq": med("depth_req"),
                          "tracked": {k: x["tracked"].get(k) for k in ("tracks", "valid")},
                          "slidePx": (x.get("hidden") or {}).get("slide_px"), "nineD": x.get("nineD"),
                          "depth9d": x.get("depthHidden_9d")}
    # the translation step frame by frame (amendment 2's tracked depth; the high-rise has none): the camera's travel
    # since frame 0, the slide's translation t = R_k^T (P0 - P_k) in the camera's axes (the slide's rotation is the
    # identity), the depth used, and where the clip's object centre moves (vmem.data.reproject, as the slide itself)
    import sys
    sys.path.insert(0, str(E3O_SCRIPTS))
    import e3o_measure as m3

    from vmem.data import reproject
    translation = {}
    for role, uid, z_used, track in (("kept", dep["kept"]["uid"], dep["kept"]["zPerLatent"]["tracked"], "e3i_rotonly_full_kept"),
                                     ("lost", dep["lost"]["uid"], dep["lost"]["zPerLatent"]["tracked"], "e3i_rotonly_full_lost"),
                                     ("neg6", hr["uid"], [None] * 21, "e3i_rotonly_neg6")):
        d = _paths.MEDIA / "static" / uid
        K, cin, creq = m3.model_K(d), np.load(d / "input_c2w.npy"), np.load(d / "target_c2w.npy")
        P0 = cin[0][:3, 3]
        zf = np.load(_paths.MASKS / f"{track}.npz")
        masks = np.unpackbits(zf["masks"])[: int(np.prod(zf["shape"]))].reshape(zf["shape"]).astype(bool)
        per = []
        for k in range(21):
            f = 4 * k
            src = np.eye(4)
            src[:3, :3], src[:3, 3] = creq[f][:3, :3], P0                  # the pure turn the clip was rendered from
            T = reproject.c2c(src, creq[f])
            z = z_used[k]
            row = {"k": k, "travel": float(np.linalg.norm(creq[f][:3, 3] - P0)), "t": [float(x) for x in T[:3, 3]],
                   "rotErr": float(np.abs(T[:3, :3] - np.eye(3)).max()), "z": z}
            if z and masks[f].any():
                ys, xs = np.nonzero(masks[f])
                cx, cy = xs.mean() + 0.5, ys.mean() + 0.5                      # pixel-centre convention, as K
                qx, qy, zt = reproject.project(np.array(cx), np.array(cy), np.array(1.0 / z), K, K, T)
                row.update({"du": float(qx) - cx, "dv": float(qy) - cy, "scale": 1.0 / float(zt)})
            per.append(row)
        translation[role] = {"focal": float(K[0, 0]), "rows": per}
    return {"rows": rows, "latents": [0, 8, 12, 16, 18, 20], "first": first, "firstReading": warp["reading"],
            "translation": translation,
            "amend1": amend1, "amend1Reading": turn["reading"], "amend2": amend2, "amend2Reading": dep["reading"],
            "reassess": reassess, "highrise": {"reading": hr["reading"]}}


E3J_SCRIPTS = HERE.parents[1] / "2026-11-29_slide-inject" / "scripts"


def faststart(src, dst):
    """Copy a clip with its index moved to the front, so the page starts playing it before it has all of it."""
    import subprocess

    import imageio_ffmpeg
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-y", "-i", str(src), "-c", "copy",
                    "-movflags", "+faststart", str(dst)], check=True)


def e3j_data():
    """E3J (prereg/E3J.md + amendments 1-4): analysis/e3j_results.json (run e3j_results.py first), each case's
    e3j_target.mp4 and figures/e3j_strip_<case>.jpg. Writes e3j/videos/<case>_{target,camera_only,<condition>,
    <condition>_s10}.mp4 (the held target; the camera-only clip it is read against; each clip's video, its step-25
    estimate, and its decoded step 10) and e3j/strips/<case>.jpg. The input and requested videos are E3I's
    (e3i/videos/<case>_{input,reference}.mp4). A clip that is not there yet is left out."""
    a = _paths.ANALYSIS
    f = a / "e3j_results.json"
    if not f.exists():
        return None
    import sys
    sys.path.insert(0, str(E3J_SCRIPTS))
    import e3j_results as J
    res, tg = json.loads(f.read_text()), json.loads((a / "e3j_target.json").read_text())
    out = SITE / "e3j"
    for d in ("strips", "videos"):
        (out / d).mkdir(parents=True, exist_ok=True)
    keep = ("valid", "iouHidden", "presentHidden", "inPlace", "iouPerLatent", "gainOverCameraOnly", "reading1",
            "iouWithPaste", "iouWithRotationOnlyFootprint", "reading2", "psnrKnownLate", "psnrKnownLate_s10",
            "deltaKnownVsCameraOnly", "layout", "minutes", "commit")
    cases = []
    for role, spec in J.CASES.items():
        r = res.get(role)
        if not r:
            continue
        uid, t = spec["uid"], tg[role]
        faststart(_paths.MEDIA / "static" / uid / "e3j_target.mp4", out / "videos" / f"{role}_target.mp4")
        cam = None
        if spec["camera_only"]:
            run, name, step = spec["camera_only"]
            faststart(_paths.RESULTS / "outputs" / run / f"{uid}_s0" / name, out / "videos" / f"{role}_camera_only.mp4")
            co = r.get("cameraOnly") or {}
            cam = {"run": run, "step": step, **{k: co.get(k) for k in ("iouHidden", "presentHidden", "inPlace", "iouPerLatent")}}
        conds = []
        for cond in J.CONDS:
            q = (r.get("conditions") or {}).get(cond)
            clip = _paths.RESULTS / "outputs" / "E3J" / cond / f"{uid}_s0"
            if not q or not (clip / "video.mp4").exists():
                continue
            faststart(clip / "video.mp4", out / "videos" / f"{role}_{cond}.mp4")
            faststart(clip / "tweedie_s10.mp4", out / "videos" / f"{role}_{cond}_s10.mp4")
            fo = (q.get("following") or {}).get("10") or {}
            conds.append({"condition": cond, **{k: q.get(k) for k in keep},
                          "following": {k: {"b18": v["block18"], "mid": v["median15_25"]} for k, v in fo.items()}})
        shutil.copy(_paths.FIGURES / f"e3j_strip_{role}.jpg", out / "strips" / f"{role}.jpg")
        base = ((r.get("followingE3MBaseline") or {}).get("10")) or {}
        cases.append({"role": role, "uid": uid, "name": r["name"], "hidden": r["hiddenLatents"], "pasted": r["pasted"],
                      "depthRule": r.get("depthRule"), "depthTracks": t.get("depthTracks"), "ceiling": r.get("ceiling"),
                      "cameraOnly": cam, "conditions": conds, "step9": r.get("step9"),
                      "releaseCameraMatters": r.get("releaseCameraMatters"),
                      "e3m": {k: {"b18": v["block18"], "mid": v["median15_25"]} for k, v in base.items()}})
    return {"cases": cases, "conds": list(J.CONDS)}


data["camera"] = camera_data()
data["e3j"] = e3j_data()
data["e3t"] = e3t_data()
data["e3o"] = e3o_data()
data["e3i"] = e3i_data()
data["e3w"] = e3w_data()
html = (HERE / "e3p_template.html").read_text().replace("/*__DATA__*/null", json.dumps(data, separators=(",", ":")))
(SITE / "index.html").write_text(html)
print("wrote", SITE / "index.html", f"({len(rows)} clips)")
