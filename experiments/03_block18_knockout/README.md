# 03 · Block-18 knockout (E3K)

| | |
|---|---|
| **Question** | Block 18 carries the strongest attention to the input object. Does the retained object need it? |
| **Answer** | No. "No knockout removed the object. In every run it kept at least 98% of its baseline tracked area in the hidden frames, its position shifted by only 2.5 pixels under the larger knockout". Within the object, SSIM against the baseline fell to 0.88 (block 18) and 0.70 (blocks 15–25), against 0.94 for the control. |
| **Report § / Slide** | §4.2; also §2 and Table 6 · slides 11, 23 |
| **Pre-registration** | [`prereg/E3K.md`](../../prereg/E3K.md) (committed 29 Oct 2026, before the first clip) |
| **Registered?** | Pre-registered: primary outcome (hidden-frame tracked area) and decision rule. SSIM is its registered secondary outcome. The 2.5-pixel shift is from the notes |
| **Author** | Jiwon |
| **Source** | `origin/model/e3m-attention-maps` @ `b9c46bb`: `experiments/jiwon/2026-10-29_e3k-cut-e3s-screen/` (E3K part), `configs/e3k_knockout.yaml` |
| **Review** | pending (T54, Jiwon) |

## Run

On a GPU (one L4, about 35 min per clip, 4 clips):

```bash
python -m vmem.experiments.run --config configs/e3k_knockout.yaml --dry-run
python -m vmem.experiments.run --config configs/e3k_knockout.yaml --yes
```

Conditions: `baseline`, `cut_b18`, `cut_b15_25`, `random_b15_25`. The intervention is the `hooks.ablation` mode
`mask_object_attention` ([`vmem/models/ablation.py`](../../vmem/models/ablation.py)).

## Analyse

| Script | What it does |
|---|---|
| [`scripts/e3k.py`](scripts/e3k.py) | the registered outcome: hidden-frame tracked area as a fraction of the baseline, and SSIM / PSNR |
| [`_shared/track_output_object.py`](../_shared/track_output_object.py) | SAM 2 track of the object in each output clip (needs `sam2`) |
| [`scripts/track_clip.py`](scripts/track_clip.py) | the same track for any clip folder |
| [`scripts/flow.py`](scripts/flow.py), [`scripts/flow_paths.py`](scripts/flow_paths.py), [`scripts/early_blocks.py`](scripts/early_blocks.py) | block-by-block flow and the early-block anchoring measure (notes, finding 22) |

Run log: [`logs/2026-10-29_e3k-cut-e3s-screen.md`](logs/2026-10-29_e3k-cut-e3s-screen.md). Findings 17–22 in
[`docs/e3m_notes.md`](../../docs/e3m_notes.md).

## Outputs

Clips: `gs://persistbench-e3m-outputs/vmem-e3m/outputs/E3K/<condition>/People_Blogs_4AEMa_Zt4_4_0000007_obj_0000_s0/`.

> **TODO T26 (all):** move the clips behind reported numbers to a permanent home and replace this `gs://` path.

## Results

| File | Origin | Matches report? |
|---|---|---|
| [`results/e3k.json`](results/e3k.json) (the file the TODO called `e3k_results.json`): tracked area 0.98, SSIM 0.70 / 0.88 / 0.94 | `scripts/e3k.py`, 29 Oct ([`logs/2026-10-29_e3k-cut-e3s-screen.md`](logs/2026-10-29_e3k-cut-e3s-screen.md)); Jiwon, from the bucket mirror `~/e3m_results/analysis/` (downloaded before billing closed on 30 Nov), 4 Dec 2026 | yes: tracked area 0.98 of the baseline is the report's "at least 98%"; SSIM 0.70 / 0.88 / 0.94 as reported |
| centre shift 2.5 px under the blocks 15–25 cut | [`docs/e3m_notes.md`](../../docs/e3m_notes.md) finding 22 | yes |

## Known issues

- The E3S screen in the same run log is reported in [04](../04_lost_object_displaced/).

> **TODO T05 (Jiwon):** if T12 puts E3D (the per-block attention dropout) into §4.2, its `e3d_results.json` and scripts come
> into this folder; until then E3D stays at `b9c46bb`.
