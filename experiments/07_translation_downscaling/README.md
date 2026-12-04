# 07 · Camera translation downscaling (camera-units run, Steps 4/5/5b, E2, E2C; E3I 9b)

| | |
|---|---|
| **Question** | If distant objects are lost because the model over-displaces them, does shrinking the requested translation recover them? |
| **Answer** | Partly. With one fixed factor, s = 2.0 / 11.146 = 0.1794, the balanced screen's correctly placed failure generations go from 4 / 24 to 8 / 24, but retained generations fall from 8 / 12 to 5 / 12 (Table 3). Counted per case (more, the same or fewer seeds in place at ×0.1794 than at ×1.0), downscaling improved 5 of the 18 cases, left 8 unchanged and worsened 5 (the report's §6.2 still prints 8 / 8 / 2; T60). Pilot: 1 / 15 → 6 / 15. Diagnostic: a rotation-only camera keeps the lost tower in place in a full 50-step generation (hidden IoU from 0.00 to 0.86). |
| **Report § / Slide** | §6.1, §6.2, Table 3, Figure 7; §8.2 (rotation-only) · slides 5, 19 |
| **Pre-registration** | [`prereg/hans_e1_PREREG.md`](../../prereg/hans_e1_PREREG.md): camera-units run ([15 Nov](../../prereg/hans_e1_PREREG.md#2026-11-15-free-checks-a-and-b-done-camera-units-run-added-before-any-attention-method-hans), [15 Nov, second](../../prereg/hans_e1_PREREG.md#2026-11-15-second-check-c-and-the-camera-units-run-done-new-working-setup-for-step-3-hans)), [Step 4](../../prereg/hans_e1_PREREG.md#step-4--a-static-failure-at-in-range-camera-size-registered-15-nov-2026-before-any-clip), [Step 5](../../prereg/hans_e1_PREREG.md#step-5--a-short-path-static-failure-camera-following-registered-15-nov-2026-before-any-clip), [E2](../../prereg/hans_e1_PREREG.md#e2--camera-scale-fix-on-six-clips-registered-16-nov-2026-before-any-e2-clip-hans) and [its result](../../prereg/hans_e1_PREREG.md#e2--result-16-nov-2026-hans), [E2C](../../prereg/hans_e1_PREREG.md#e2c--camera-size-on-clean-cases-registered-16-nov-2026-before-any-e2c-clip-hans) and [its result](../../prereg/hans_e1_PREREG.md#e2c--result-17-nov-2026-hans). Rotation-only: [`prereg/E3I.md` → amendment 9 (b)](../../prereg/E3I.md#result-amendment-9-b-and-c-28-nov-2026-run-0414-0542-utc-on-vmem-e3m-vmem-da24897-e3m_resultsanalysise3i_results_controljson-e3i_filler_testjson) |
| **Registered?** | Steps 4, 5, 5b, E2 and E2C: pre-registered. The factor 0.1794: an amendment, fixed before any scaled clip. The per-case count (5 / 8 / 5): exploratory, not in the prereg; counted by [`scripts/e2c_per_case.py`](scripts/e2c_per_case.py) after the result. E3I 9b: amendment, labelled diagnostic here |
| **Author** | Hans (downscaling) · Jiwon (E3I 9b) |
| **Source** | `origin/hans_e2` @ `6d4fb77`: `notebooks/hans_e1/`; `origin/model/e3m-attention-maps` @ `b9c46bb`: `experiments/jiwon/2026-11-26_injected-reprojection/` (E3I 9b readout), `configs/e3i_control.yaml` |
| **Review** | pending (T56, Hans; T54, Jiwon for E3I 9b) |

**Registered verdicts.** E2 and E2C both returned "no setting passes" under their registered rules. At ×0.1794, E2
helps the failures but harms the kept clip; E2C's gain (+4) is below the +6 the rule needed, and the kept cases are
harmed. The report's Table 3 gives these same counts.

## Run

On a GPU, with [`vmem.experiments.run`](../../vmem/experiments/run.py). The cameras are in each run's case table, built
by [`_shared/camera_units.py`](../_shared/camera_units.py) (`--build-table … --scale 0.1794`):

```bash
python -m vmem.experiments.run --config configs/units.yaml --set cases.table=<scaled table> --yes          # camera-units run
python -m vmem.experiments.run --config configs/seeds_units.yaml --set cases.table=<scaled lost-only table> --yes
python -m vmem.experiments.run --config configs/step4.yaml --yes                                              # Step 4
python -m vmem.experiments.run --config configs/step5.yaml \
    --set cases.table=experiments/07_translation_downscaling/scripts/step5_cases.csv --yes                    # Step 5
python -m vmem.experiments.run --config configs/step5b.yaml \
    --set cases.table=experiments/07_translation_downscaling/scripts/step5b_cases.csv --yes                   # Step 5b
python -m vmem.experiments.run --config configs/e2_x1.yaml --set cases.table=<e2_cases.csv> --yes             # E2, and e2_fixed.yaml
python -m vmem.experiments.run --config configs/e2c_x1.yaml \
    --set cases.table=experiments/07_translation_downscaling/scripts/e2c_cases.csv --yes                      # E2C, and e2c_fixed.yaml
python -m vmem.experiments.run --config configs/e3i_control.yaml --yes                                         # E3I 9b
```

The notebooks in [`notebooks/`](notebooks/) are how these runs were made on Colab (`step4_6qyut`, `step5_vmhpq`,
`step5b_nuiue`, `e2_colab`, `e2c_colab`).

> **Run record; reproduce at `origin/hans_e2` @ `6d4fb77`.** The notebooks are kept unmodified and expect the old
> `notebooks/hans_e1/` layout: `git worktree add ../at-src 6d4fb77`, then open `notebooks/hans_e1/<name>.ipynb`
> there ([docs/reproducibility.md](../../docs/reproducibility.md#ro-hans-notebooks)).

## Analyse

| Script | What it does |
|---|---|
| [`_shared/camera_units.py`](../_shared/camera_units.py) | the factor s = 2.0 / 11.146 and the scaled case tables |
| [`_shared/tower.py`](../_shared/tower.py) | SAM 2 track of the object in each clip, how much of its movement the camera explains, and the per-clip summary |
| [`_shared/step4.py`](../_shared/step4.py), [`_shared/side_by_side.py`](../_shared/side_by_side.py) | Steps 4/5/5b: clip layout, screen rows, side-by-side videos |
| [`_shared/e2_read.py`](../_shared/e2_read.py), [`scripts/e2c_read.py`](scripts/e2c_read.py) | the registered E2 and E2C rules on the tower-check results |
| [`_shared/e2_diag.py`](../_shared/e2_diag.py) | E2 diagnostic (exploratory): lost object or never placed? |
| [`_shared/select_cases.py`](../_shared/select_cases.py), [`_shared/build_e2c_table.py`](../_shared/build_e2c_table.py), [`_shared/prepare_spare.py`](../_shared/prepare_spare.py) | E2C's 18 clean cases, their case table and their media |
| [`scripts/e3i_results.py`](scripts/e3i_results.py) `control`, [`scripts/e3i_control_sheet.py`](scripts/e3i_control_sheet.py), [`scripts/e3i_rotonly_geometry.py`](scripts/e3i_rotonly_geometry.py) | E3I 9b readout, eye-check sheet, rotation-only geometry (9d) |

Data next to the scripts: `camera_paths.csv`, `e2c_selection.csv` (score columns redacted,
[`docs/redactions.md`](../../docs/redactions.md)), `e2c_captions.csv`, `e2c_cases.csv`, `step5_*`, `step5b_*`.
E3I log: [`logs/2026-11-26_injected-reprojection.md`](logs/2026-11-26_injected-reprojection.md).

## Outputs

Hans's clips (step-10 previews and full clips) are on the team Drive (`hans_e1_*` folders), not in the bucket. E3I 9b:
`gs://persistbench-e3m-outputs/vmem-e3m/outputs/E3I/rotonly_full/`.

> **TODO T26 (Jiwon):** E3I's clips: move them to a permanent home and replace these paths. Hans's clips stay where they are
> (T26, Hans's part handed off).

## Results

| File | Origin | Matches report? |
|---|---|---|
| E2 and E2C counts (1/15 → 6/15, 0.35 → 0.26; 4/24 → 8/24, 8/12 → 5/12, 0.26 → 0.22; fwd 5/24, 10/12, 0.31) | `e2_read.py`, `e2c_read.py`; text in the prereg's E2 and E2C results | yes |
| [`results/e2c_readout.csv`](results/e2c_readout.csv), [`results/e2c_readout.txt`](results/e2c_readout.txt) | Hans, from the team Drive (downloaded to `~/e3m_results/drive_results/`, 4 Dec 2026); the `e2c_read.py` output behind the prereg's E2C result (17 Nov). Per-clip SAM 2 IoUs and in-place calls for 18 cases × 2 seeds × 3 settings, no benchmark or judge scores | Table 3, yes: ×1.0 4/24, 8/12, 0.260; ×0.1794 8/24, 5/12, 0.216 (the report's 0.22); fwd-only 5/24, 10/12, 0.308 (0.31). §7.1, yes: long forward cells 0 → 6 of 8, backward 10–25 3 → 0 of 4, forward-only 1 of 8. §6.2 curved roof 0.00 → 0.78 and 0.69, yes. §6.2 per-case count, **no**: the report prints 8 / 8 / 2; this file gives 5 / 8 / 5 ([`scripts/e2c_per_case.py`](scripts/e2c_per_case.py) → [`results/e2c_per_case.csv`](results/e2c_per_case.csv)); TODO T60 |
| [`scripts/step5_results/step5b_screen.csv`](scripts/step5_results/step5b_screen.csv) | Step 5b screen, with eye calls | not checked ([T28](../../TODO.md)) |
| [`results/e3i_results_control.json`](results/e3i_results_control.json), [`results/e3i_rotonly_geometry.json`](results/e3i_rotonly_geometry.json) (hidden IoU 0.00 → 0.86) | `e3i_results.py control` (28 Nov), `e3i_rotonly_geometry.py` (27 Nov); Jiwon, from the bucket mirror `~/e3m_results/analysis/` (downloaded before billing closed on 30 Nov), 4 Dec 2026 | yes: `lost/baseline` iouHidden 0.00, `lost/rotonly_full` 0.86 (in place); kept 0.33 → 0.33 |

## Known issues

- See [`TODO.md`](../../TODO.md) for T24 (Hans): §6.2's case-study paragraph (departure frame 2–7 → 11, visible IoU
  0.09–0.27 → 0.38, retained 0.29 → 0.14) conflicted with the E3P runs behind Figure 1 and Table 4; the paragraph now
  splits by seed (Jiwon, 4 Dec), Hans to check.
- Figure 7 is cropped from the deck's slide 19 ([T36](../../TODO.md)).
- The per-case count was first given as 8 improved / 8 unchanged / 2 worse, tallied from per-cell totals before
  `e2c_readout.csv` was downloaded, with no stated rule. Under the in-place-seed rule it is 5 / 8 / 5
  ([`scripts/e2c_per_case.py`](scripts/e2c_per_case.py); T35). The report's §6.2 still prints 8 / 8 / 2 until it is fixed by hand ([T60](../../TODO.md)). The deck still says 8 / 8 / 2 ([T57](../../TODO.md)).
