# 11 · Applying the translation by geometry (E3W)

| | |
|---|---|
| **Question** | If ReCamMaster renders only the turn (the rotation-only camera) and the camera's translation is applied by geometry, does the object land in its place in the requested view? |
| **Answer** | Future direction, preliminary. The report proposes to "let ReCamMaster render the requested rotation while applying the translation through explicit 3D reprojection", and gives its scope as "Early runs cover four cases at one seed", with no number. This folder holds E3W's CPU checks of the idea on existing clips. Their registered readings, at one seed: the white building's slide "partly" worked, and "works" with depth from tracked points; the dam tower was harmed in both; the high-rise was "not testing" (no valid depth). |
| **Report § / Slide** | §8.2, "Decomposing the camera" · slide 22 |
| **Pre-registration** | [`prereg/E3W.md`](../../prereg/E3W.md): [result](../../prereg/E3W.md#result-28-nov-2026-vmem-7186c44--e3w_warppy-e3m_resultsanalysise3w_warpjson-figurese3w_stripjpg), [amendment 1](../../prereg/E3W.md#amendment-1-28-nov-2026-after-the-first-result-before-any-turn-is-computed-turn-then-slide) and [its result](../../prereg/E3W.md#result-amendment-1-28-nov-2026-vmem-d7b3b74--e3w_turnpy-e3m_resultsanalysise3w_turnjson-figurese3w_turn_stripjpg), [amendment 2](../../prereg/E3W.md#amendment-2-28-nov-2026-after-amendment-1s-result-before-any-tracked-depth-is-computed-depth-from-tracked-points) and [its result](../../prereg/E3W.md#result-amendment-2-28-nov-2026-vmem-d21bfc7--e3w_depthpy-e3m_resultsanalysise3w_depthjson-e3w_depth_tracksnpz-figurese3w_depth_stripjpg-e3w_depth_tracksjpg), [amendment 3](../../prereg/E3W.md#amendment-3-28-nov-2026-jiwon-before-the-clip-the-slide-on-a-failing-case-the-high-rise) and [its result](../../prereg/E3W.md#result-amendment-3-29-nov-2026-e3w_highrisepy-e3w_depthpy-with-the-scale-e3m_resultsanalysise3w_highrisejson-figurese3w_highrise_stripjpg-e3w_highrise_tracksjpg) |
| **Registered?** | Pre-registered, with amendments 1–3 (descriptive: one seed, two cases, then the high-rise). `e3w_carried.py` and `e3w_reassess.py` are described, not registered |
| **Author** | Jiwon |
| **Source** | `origin/model/e3m-attention-maps` @ `b9c46bb`: `experiments/jiwon/2026-11-28_translation-warp/` |
| **Review** | pending (T54, Jiwon) |

## Run

No generation. The inputs are E3I's rotation-only clips (`rotonly_full`, `inject10_rotonly_full`; seed 0, 50 steps),
made by `configs/e3i_control.yaml` ([07](../07_translation_downscaling/README.md#run)), and the cases' input media. CPU:

```bash
cd experiments/11_geometry_translation/scripts
python e3w_warp.py        # the slide, depth from the mask centroid
python e3w_turn.py        # amendment 1: turn, then slide
python e3w_depth.py check # amendment 2's synthetic gate, before any real frame
python e3w_depth.py       # amendment 2: depth from points tracked on the object in the input
python e3w_highrise.py    # amendment 3: the slide on a failing case
python e3w_carried.py     # described: how much of the slide the clip already carries
python e3w_reassess.py    # described: the tree and the high-rise, no clip read
```

Locations come from the environment through [`scripts/_paths.py`](scripts/_paths.py) (`$E3M_RESULTS` and the media
folder). The slide uses [`vmem/data/reproject.py`](../../vmem/data/reproject.py), with input-view information only (rule 12).

## Analyse

The scripts above are the analysis. Run log: [`logs/2026-11-28_translation-warp.md`](logs/2026-11-28_translation-warp.md).

## Outputs

No new clips. The rotation-only clips are E3I's, in `gs://persistbench-e3m-outputs/vmem-e3m/outputs/E3I/`.

> **TODO T26 (all):** move the clips behind reported numbers to a permanent home and replace this `gs://` path.

## Results

| File | Origin | Matches report? |
|---|---|---|
| `e3w_warp.json`, `e3w_turn.json`, `e3w_depth.json`, `e3w_highrise.json` and their strips | the scripts above; not in git | no reported number; the readings are text in [`prereg/E3W.md`](../../prereg/E3W.md) |

## Known issues

- See [`TODO.md`](../../TODO.md) for T10 (Jiwon): §8.2's "Early runs cover four cases at one seed" describes injecting the
  geometry-built target into the latents (E3J), not this folder. E3J is not on any remote branch, so it is not here.
- See [`TODO.md`](../../TODO.md) for T30 (Jiwon): the `\todo{Add a one-line preliminary result}` in §8.2.
- See [`TODO.md`](../../TODO.md) for T20 (Jiwon): the `\todo` on the source of the rotation-only generation (E3I amendment 9b).
- See [`TODO.md`](../../TODO.md) for T18 (all): the report's Appendix A table has no E3W row.
