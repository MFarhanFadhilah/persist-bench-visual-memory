# 09 · Block-wise camera substitution (E3P)

| | |
|---|---|
| **Question** | Where in the network does the camera's scale act? |
| **Answer** | In blocks 9–14, not at block 18. Supplying the scaled camera (×0.1794) to blocks 0–b first kept the tower in place at b = 11; blocks 9–29 kept it in place, whereas blocks 15–29 did not. Blocks 9–14 alone keep the tower in place (hidden IoU 0.41, the same as scaling every block), whereas every block except 9–14 does not, and neither half of the window (blocks 9–11 or 12–14) suffices on its own. The scaled camera has no effect at block 18. |
| **Report § / Slide** | §7.4, Table 4 · slides 20–21 |
| **Pre-registration** | [`prereg/E3P.md`](../../prereg/E3P.md): [the sweep's result](../../prereg/E3P.md#result-of-the-registered-sweep-read-18-nov-2026-analysise3p_resultsjson), [amendment 2](../../prereg/E3P.md#2--19-nov-2026-0218-utc-the-x01794-camera-in-a-window-of-blocks-only) (the window) and [its result](../../prereg/E3P.md#result-of-amendment-2-read-19-nov-2026-analysise3p_resultsjson), [amendment 3](../../prereg/E3P.md#3--29-nov-2026-h2-and-h3-together-what-blocks-9-14-need-besides-themselves-shifeng-with-hans) (block 18 and blocks 15–20) and [its result](../../prereg/E3P.md#result-of-amendment-3-read-29-nov-2026-analysise3p_resultsjson-figurese3p_strippng) |
| **Registered?** | Pre-registered (16 Nov), with amendments 1–3, each before its clips. Seed 1 is the report's; the registered readings use seeds 1 and 2 (see Known issues) |
| **Author** | Jiwon (the sweep, amendments 1–2) · Shifeng, with Hans (amendment 3) |
| **Source** | `origin/model/e3m-attention-maps` @ `b9c46bb`: `experiments/jiwon/2026-11-16_camera-prefix-patch/`, `configs/e3p_{camera_patch,ends_s2,window}.yaml`; `origin/model/e3p-h2-h3` @ `9320664`: `experiments/shifeng/2026-11-29_e3p-h2-h3/`, `configs/e3p_h3{,_s2}.yaml` |
| **Review** | pending (T54, Jiwon); amendment 3: Shifeng, 4 Dec 2026 (T55) |

The patch is the `hooks.ablation` mode `swap_camera` ([`vmem/models/ablation.py`](../../vmem/models/ablation.py)): the chosen
blocks encode the ×0.1794 camera, every other block the requested one. Every clip is a step-10 preview of the lost case
(`Film_Animation_vwTFMeeFads_0000017_obj_0003`).

## Run

On a GPU (one L4 was used), with the lost case's table:

```bash
python -m vmem.experiments.run --config configs/e3p_camera_patch.yaml --yes   # the sweep, seed 1: pre_b00-b, suf_b09-29, suf_b15-29
python -m vmem.experiments.run --config configs/e3p_ends_s2.yaml --yes        # the pair's two ends at seed 2
python -m vmem.experiments.run --config configs/e3p_window.yaml --yes         # amendment 2: win_b09-14, its halves, ex_b09-14
python -m vmem.experiments.run --config configs/e3p_h3.yaml --yes             # amendment 3, seeds 1 and 2
python -m vmem.experiments.run --config configs/e3p_h3_s2.yaml --yes          # amendment 3, seed 2 only
```

[`scripts/vm/`](scripts/vm/) is the run record of amendment 3 on the GCP VM `vmem-e3m` (launch, dry run, and a config
with that machine's paths).

## Analyse

| Script | What it does |
|---|---|
| [`scripts/e3p_results.py`](scripts/e3p_results.py) | SAM 2 track of the tower in each preview; IoU with the requested footprint; the "in place" rule; the image-broken flag; the registered readings (gates, b*, the converse) |
| [`scripts/frame_strips.py`](scripts/frame_strips.py) | one frame strip per clip, for the eye check (amendment 1) |
| [`scripts/e3p_figures.py`](scripts/e3p_figures.py) | the block map and the seed-2 failure strips |
| [`_shared/track_output_object.py`](../_shared/track_output_object.py) | the SAM 2 tracker the readout calls |

Run logs: [`logs/2026-11-16_camera-prefix-patch.md`](logs/2026-11-16_camera-prefix-patch.md),
[`logs/2026-11-29_e3p-h2-h3.md`](logs/2026-11-29_e3p-h2-h3.md).

## Outputs

Clips: `gs://persistbench-e3m-outputs/vmem-e3m/outputs/E3P/<condition>/Film_Animation_vwTFMeeFads_0000017_obj_0003_s<seed>/`.

> **TODO T26 (all):** move the clips behind reported numbers to a permanent home and replace this `gs://` path.

## Results

| File | Origin | Matches report? |
|---|---|---|
| [`results/e3p_results.json`](results/e3p_results.json) | `e3p_results.py`, 18 Nov; Jiwon, from the bucket mirror `~/e3m_results/analysis/` (downloaded before billing closed on 30 Nov), 4 Dec 2026. 22 runs: the sweep and amendment 2 (seed 2, `win_*`, `ex_b09-14`) | yes: b* = 11; `units` iouHidden 0.407 and `win_b09-14` 0.411 at seed 1 (the report's 0.41); Table 4's zeros (`baseline`, `ex_b09-14`, `suf_b15-29`, `pre_b00-08`) are 0.0 at seed 1 |
| [`results/e3p_h3_results.json`](results/e3p_h3_results.json) | `e3p_results.py`, 29 Nov 2026 (US time; 30 Nov ~01:50 UTC), Shifeng's Mac, SAM2.1 hiera-small on CPU, from the bucket's clips. The 9 amendment-3 runs (`ex_b15-20`, `ex_b18`, `win_b09-20`, `win_b09-14_b18` at seeds 1 and 2; `pre_b00-14` at seed 2) and the reading `h3`. The same run re-tracked the 22 earlier runs: at most 0.005 from `e3p_results.json` in iouHidden, no in-place call changed | yes: `ex_b18` in place at both seeds (iouHidden 0.41, 0.25), §7.4 "Block 18 is not needed … at both seeds"; `ex_b15-20` not in place at seed 2 (0.02), §7.4 and §8.1 "blocks 15–20 were also needed" at seed 2 |
| `figures/e3p_strip.png` | TODO T03 — 5.2 MB, above the 5 MB rule: media home (T26) | |
| the result text | [`prereg/E3P.md`](../../prereg/E3P.md), results of the sweep and amendments 2–3 | yes: b* = 11; `suf_b09-29` in place, `suf_b15-29` not; `units` and `win_b09-14` iou_hidden 0.41 (seed 1); `ex_b09-14`, `win_b09-11`, `win_b12-14` not in place; `ex_b18` in place at both seeds |
| Table 4's zeros (none, all except 9–14, 15–29, 0–8) | the deck's notes to slide 21 ("0 for the other four"), from Jiwon's result page | yes: the in-place calls match the prereg, and [`results/e3p_results.json`](results/e3p_results.json) gives iouHidden 0.0 for all four at seed 1 |

## Known issues

- See [`TODO.md`](../../TODO.md) for T51 (Jiwon + Shifeng): §7.4 (through Table 4's caption, seed 1), §8.1 and §8.2
  state that blocks 9–14 are needed at both seeds but enough at seed 1 only, as amendment 2 registered. The abstract,
  §1, §2 and the conclusion claim blocks 9–14 without that caveat.
- See [`TODO.md`](../../TODO.md) for T17 (Jiwon): Table 4 says "tower fades" for 0–8 and all except 9–14; the eye checks
  in the prereg say the tower slides off.
- See [`TODO.md`](../../TODO.md) for T21 (all): the author contributions should credit Shifeng for amendment 3.
- See [`TODO.md`](../../TODO.md) for T46 (Jiwon + Shifeng): `prereg/E3P.md` was merged by hand from two branches.
  Shifeng's check (4 Dec): the merge is verbatim from both sources; amendment 3 was committed (`7bc56cb`, 30 Nov 00:13
  UTC) before its first clip (00:16 UTC). Its result table gives `ex_b15-20` seed 2 size 1.44×; the data give 1.43×
  (1.4346). The prereg text is left as registered.
- Amendment 3's result heading cites `analysis/e3p_results.json` (the bucket's path); on this branch that file is
  `results/e3p_results.json` (sweep, amendment 2) plus `results/e3p_h3_results.json` (amendment 3).
- [`scripts/vm/e3ph3_vm.yaml`](scripts/vm/e3ph3_vm.yaml) holds one machine's absolute paths; it is a run record,
  not a config to reuse.
