# 05 · Depth test with offset cameras (E3O)

| | |
|---|---|
| **Question** | If ReCamMaster ignores depth, the same camera offset should move near and distant scenes by similar amounts. Does it? |
| **Answer** | Yes, it does not account for depth. Under the 4-unit sideways offset, geometry predicts 29 tokens for the Christmas tree and 0.5 for the dam tower; in the attention, all three scenes shifted by a similar 4–11 tokens (Table 2). The regression slope was at most 0.18 in every block, against 1 for a depth-correct renderer. In the output the dam moved 3, 5 and 199 pixels at offsets of 0.5, 1 and 4 units. |
| **Report § / Slide** | §5.3, Table 2; §8.1 (PSNR 13–20 dB) · slide 17 |
| **Pre-registration** | [`prereg/E3O.md`](../../prereg/E3O.md); primary outcome changed by [amendment 2](../../prereg/E3O.md#amendment-2-19-nov-2026-1111-est-after-the-output-measurement-before-any-correspondence-or-probe-result-was-read) (attention correspondence) before it was read; [result](../../prereg/E3O.md#result-19-nov-2026-e3m_resultsanalysise3oe3o_resultsjson-e3o_amendedjson) |
| **Registered?** | Pre-registered, with amendment 2 (the attention measure becomes primary, written after the output measurement and before any correspondence result). The output pixel shifts are exploratory |
| **Author** | Jiwon |
| **Source** | `origin/model/e3m-attention-maps` @ `b9c46bb`: `experiments/jiwon/2026-11-19_offset-cameras/`, `configs/e3o_offset.yaml`, `data/cases/e3o_offset.csv` |
| **Review** | pending (T54, Jiwon) |

## Run

Prepare the three scenes' media (CPU), then generate 18 step-10 previews (6 offsets × 3 scenes) on a GPU:

```bash
python experiments/05_depth_test/scripts/e3o_prepare.py --archive <persistbench_data> --out <media dir>
python -m vmem.experiments.run --config configs/e3o_offset.yaml --dry-run
python -m vmem.experiments.run --config configs/e3o_offset.yaml --yes
```

Case table: [`data/cases/e3o_offset.csv`](../../data/cases/e3o_offset.csv).

## Analyse

| Script | What it does |
|---|---|
| [`_shared/e3o_measure.py`](../_shared/e3o_measure.py) | true depth by plane-sweep stereo (`depth`, `stereo`) and the registered measurements (`run`): output shifts, attention correspondence, depth probes |
| [`scripts/e3o_truth.py`](scripts/e3o_truth.py) | what a correct renderer would show: plane-sweep depth for every frame, truth frames and videos, PSNR |

```bash
python experiments/_shared/e3o_measure.py stereo --media <media dir> --depth <npz dir> --out <dir>
python experiments/_shared/e3o_measure.py run --media <media dir> --results $E3M_RESULTS --depth <npz dir> --out <dir>
```

Run log: [`logs/2026-11-19_offset-cameras.md`](logs/2026-11-19_offset-cameras.md).

## Outputs

Clips: `gs://persistbench-e3m-outputs/vmem-e3m/outputs/E3O/<condition>/<uid>_s0/` (conditions `off0`, `side0p5`,
`side1`, `side4`, `fwd1`, `fwd4`).

> **TODO T26 (all):** move the clips behind reported numbers to a permanent home and replace this `gs://` path.

## Results

| File | Origin | Matches report? |
|---|---|---|
| [`results/e3o_results.json`](results/e3o_results.json), [`results/e3o_amended.json`](results/e3o_amended.json) | [`_shared/e3o_measure.py`](../_shared/e3o_measure.py) `run`, 19 Nov; Jiwon, from the bucket mirror `~/e3m_results/analysis/` (downloaded before billing closed on 30 Nov), 4 Dec 2026 | partly. Geometry column (side4, step 10, `correspondence_attended`): 29.9 / 10.4 / 0.6 tokens, the report's 29 / 11 / 0.5. RCM column, per-block medians from block 6 on: tree 2.4–8.4, park 1.3–4.8, dam 6.3–10.9. The dam's 7–11 matches (blocks 18 and 25); the tree's 4–8 and the park's 3.6–4.8 are tighter than the file and the rule behind them is not recorded (see T33). The output displacements 3 / 5 / 199 px: not re-derived here |
| `stereo_<scene>.npz` (dense true depth) | `e3o_measure.py stereo`; 85 MB in all, so not in git. Kept in Jiwon's bucket mirror (`~/e3m_results/analysis/e3o/`) until the media home exists ([T26](../../TODO.md)) | |
| the result tables | [`prereg/E3O.md` → Result](../../prereg/E3O.md#result-19-nov-2026-e3m_resultsanalysise3oe3o_resultsjson-e3o_amendedjson) (text) | Table 2's 4–8 / 3.6–4.8 / 7–11 and the 3, 5, 199 px: yes. See Known issues |

## Known issues

- See [`TODO.md`](../../TODO.md) for T15 (Jiwon): §5.3 gives the tree's depth as "about 5–6 pose units", but the
  plane-sweep median is 4.5 (5.6 is the mask-track triangulation).
- See [`TODO.md`](../../TODO.md) for T16 (Jiwon): "6–10 pixels at 1 unit" covers the 0.5- and 1-unit offsets
  (prereg: "near side0p5 / side1 … Moved 6-10 px").
- See [`TODO.md`](../../TODO.md) for T33 (Jiwon): slide 17 gives 28.6 / 10.6 / under 1 vs 4–7 tokens; Table 2 gives
  29 / 11 / 0.5 vs 4–8 / 3.6–4.8 / 7–11. Same experiment, different summaries.
