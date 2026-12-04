# 04 · The lost object is displaced, not forgotten (E3S, E3B, E0C)

| | |
|---|---|
| **Question** | In the lost case, is the dam tower forgotten, or drawn and then moved away? And which part of the camera move drives that motion? |
| **Answer** | Displaced. The tower is rendered, slides right "from frame 1 onward", and leaves O_ref by frame 6. It "has grown 2.3× (from 49.6k to 113.6k pixels)" by frame 11, while the requested camera turns by only 1.1–4.1°. The camera "translates by 11.2 pose units sideways and 10.6 forward". Boosting attention does not fix placement: IoU 0.017 with and without the block-1 boost; the blocks 2–3 boost keeps the tower drawn in 5 of 6 hidden frames instead of 2, at IoU 0.019. |
| **Report § / Slide** | §5.1, §5.2, Figure 5 · slides 13–16 |
| **Pre-registration** | Boosts: [`prereg/E3B.md`](../../prereg/E3B.md). Camera check: [`prereg/E0C.md` → 15 Nov amendment](../../prereg/E0C.md#2026-11-15-outcome-2-withdrawn-for-vwtfm-translation-not-rotation-hans). Tower size: [`prereg/hans_e1_PREREG.md` → 15 Nov (second)](../../prereg/hans_e1_PREREG.md#2026-11-15-second-check-c-and-the-camera-units-run-done-new-working-setup-for-step-3-hans). E3S: a screen under [`prereg/E3M.md`](../../prereg/E3M.md), amendment 5 |
| **Registered?** | E3B: pre-registered, with amendments 1–3. E0C: amendment. Tower track, size and rotation: descriptive. E3S: a screen, no registered outcome |
| **Author** | Jiwon (track, E3S, E3B) · Hans (camera geometry, E0C amendment, tower size) |
| **Source** | `origin/model/e3m-attention-maps` @ `b9c46bb`: `experiments/jiwon/2026-11-05_e3b-boost/`, E3S in `2026-10-29_e3k-cut-e3s-screen/`; `origin/main` @ `492d68f`: `prereg/E0C.md`, `scripts/camera_follow_check.py`; `origin/hans_e2` @ `6d4fb77`: `PREREG.md` |
| **Review** | pending (T54, Jiwon) |

## Run

On a GPU:

```bash
python -m vmem.experiments.run --config configs/e3b_boost.yaml --yes      # E3B: the two boosts on the lost case
python -m vmem.experiments.run --config configs/e3s_screen.yaml --yes     # E3S: the two replacement candidates
```

The boost is the `hooks.ablation` mode `boost_key_attention` ([`vmem/models/ablation.py`](../../vmem/models/ablation.py)).
The lost-case baseline is the E3R clip from [02](../02_attention_tracking/).

## Analyse

| Script | What it does |
|---|---|
| [`_shared/track_output_object.py`](../_shared/track_output_object.py) | SAM 2 track of the tower in each output (the slide out of O_ref, the growth) |
| [`scripts/e3b_plan.py`](scripts/e3b_plan.py) | what each boost would touch, computed on the E3R maps before any boosted clip |
| [`scripts/e3b_results.py`](scripts/e3b_results.py) | each boosted clip against the E3R baseline: IoU with O_ref over frames 4–14, hidden frames drawn |
| [`scripts/e3b_strip.py`](scripts/e3b_strip.py), [`scripts/boost_figure.py`](scripts/boost_figure.py) | frame strip and figure of the boosts |
| [`_shared/report_figures.py`](../_shared/report_figures.py) | the boost numbers in `02/results/numbers.json` (`fig4`) |
| [`scripts/camera_follow_check.py`](../../scripts/camera_follow_check.py) | E0C: does the generated camera follow the requested yaw? |
| [`_shared/camera_units.py`](../_shared/camera_units.py) | the requested camera's path and its length (camera-units run) |

Run log: [`logs/2026-11-05_e3b-boost.md`](logs/2026-11-05_e3b-boost.md). The E3S screen is in
[`03/logs/2026-10-29_e3k-cut-e3s-screen.md`](../03_block18_knockout/logs/2026-10-29_e3k-cut-e3s-screen.md).

## Outputs

Clips: `gs://persistbench-e3m-outputs/vmem-e3m/outputs/E3B/` and `outputs/E3S/` (and the baseline in `outputs/E3R/`).

> **TODO T26 (all):** move the clips behind reported numbers to a permanent home and replace this `gs://` path.

## Results

| File | Origin | Matches report? |
|---|---|---|
| [`02/results/numbers.json`](../02_attention_tracking/results/numbers.json) (`fig4`) | `_shared/report_figures.py`, from `e3b_results.json` | yes: IoU 0.0168 (no boost) and 0.0167 (block 1) round to the report's 0.017; 0.0186 (blocks 2–3) rounds to the report's 0.019; hidden frames with the tower 2 / 0 / 5 are the report's "5 of 6 hidden frames instead of 2" |
| [`results/e3b_results.json`](results/e3b_results.json) | `scripts/e3b_results.py`, 5 Nov; Jiwon, from the bucket mirror `~/e3m_results/analysis/` (downloaded before billing closed on 30 Nov), 4 Dec 2026 | yes: `clips.*.outcome` gives visible IoU 0.0168 / 0.0167 / 0.0186 and hidden frames with the tower 2 / 0 / 5 (no boost, block 1, blocks 2–3), the values `fig4` in `numbers.json` reads |
| tower growth 49.6k → 113.6k px; path 11.2 sideways, 10.6 forward | [`prereg/hans_e1_PREREG.md`](../../prereg/hans_e1_PREREG.md) (15 Nov, second amendment) | yes |
| rotation 1.1–4.1° | [`docs/e3m_notes.md`](../../docs/e3m_notes.md), finding 18 | yes |

## Known issues

- The report's "two further failure cases" are E3S's two candidates (`Entertainment_Ll9U_MyJ-fw_0000007_obj_0002`,
  `Howto_Style_YMZwrwxbEsA_0000002_obj_0001`), not E3S2 ([T40](../../TODO.md), answered).
- Figure 5a is cropped from the deck ([T36](../../TODO.md)).
