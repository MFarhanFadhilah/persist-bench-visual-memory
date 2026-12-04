# 02 · Attention tracking (E3M, E3R)

| | |
|---|---|
| **Question** | When ReCamMaster keeps a hidden object, does that object's attention follow the input object from frame to frame, and from which block? |
| **Answer** | Yes, in the retained case. The following ratio Φ "reaches about 6 at block 10" and stays high, "with a median of 6.5 over blocks 15–25 and a maximum of 10.0 at block 18". Background tokens of the same frames have Φ = 0.44; the lost case's Φ at O_ref is 0.74. Attention to the input object peaks at block 18 at 10.7× the uniform level. |
| **Report § / Slide** | §4.1, Figures 3 and 4; also §2 and §8 · slides 10, 12, 13 |
| **Pre-registration** | [`prereg/E3M.md`](../../prereg/E3M.md) (E3R is its amendment 6) |
| **Registered?** | E3M and E3R: pre-registered. The following ratio Φ and the per-head count: not assessed against the prereg ([T19](../../TODO.md)) |
| **Author** | Jiwon |
| **Source** | `origin/model/e3m-attention-maps` @ `b9c46bb`: `experiments/jiwon/2026-10-28_e3m-attention-maps/`, `2026-11-04_key-view/`, `2026-11-05_e3r-per-token/`, `2026-11-16_report-figures/` |
| **Review** | pending (T54, Jiwon) |

Cases (the two case studies of §3.4): kept `People_Blogs_4AEMa_Zt4_4_0000007_obj_0000`, lost
`Film_Animation_vwTFMeeFads_0000017_obj_0003`. Running notes for the whole attention analysis:
[`docs/e3m_notes.md`](../../docs/e3m_notes.md).

## Run

On a GPU (an L4 or an A100), from [`configs/`](../../configs/):

```bash
python -m vmem.experiments.run --config configs/e3_maps.yaml --dry-run       # E3M: plan, cost and disk (no GPU)
python -m vmem.experiments.run --config configs/e3_maps.yaml --yes           # E3M: attention groups and maps, both cases
python -m vmem.experiments.run --config configs/e3r_key_maps.yaml --yes      # E3R: per-token key maps
```

`configs/e3_attention.yaml` (E3 on six other Dev cases) is from the same branch and is not used by the report. On
Colab, [`notebooks/e3m_colab.ipynb`](notebooks/e3m_colab.ipynb) prepares the machine and runs E3M through the same
entry point.

## Analyse

CPU only. The scripts read `$E3M_RESULTS` (the clips as copied from the bucket) through
[`experiments/vmem_paths.py`](../vmem_paths.py).

| Script | What it does |
|---|---|
| [`_shared/report_figures.py`](../_shared/report_figures.py) | the figure set's numbers (κ by block, following ratio, boosts): writes `results/numbers.json` |
| `python -m vmem.analysis.e3m --kept <clip> --lost <clip> --out <dir>` | E3M's registered analysis (in the library: [`vmem/analysis/e3m.py`](../../vmem/analysis/e3m.py)) |
| [`scripts/verify_e3m.py`](scripts/verify_e3m.py), [`scripts/verify_pass2.py`](scripts/verify_pass2.py) | independent checks of E3M; `verify_pass2` recomputes Φ per block |
| [`scripts/breakdown.py`](scripts/breakdown.py) | where each region's attention goes, per frame (the lost tower's 58% / 20% / 2% shares) |
| [`scripts/looking_back.py`](scripts/looking_back.py), [`scripts/frame_matrix.py`](scripts/frame_matrix.py) | which input frames the hidden object reads (`looking_back.json`, `frame_matrix.json`) |
| [`scripts/e3r_flow.py`](scripts/e3r_flow.py), [`e3r_frames.py`](scripts/e3r_frames.py), [`e3r_hops.py`](scripts/e3r_hops.py), [`e3r_depth.py`](scripts/e3r_depth.py), [`e3r_compare.py`](scripts/e3r_compare.py), [`e3r_scenarios.py`](scripts/e3r_scenarios.py), [`e3m_scenarios_q.py`](scripts/e3m_scenarios_q.py) | E3R: where the input object's information goes, token by token |
| [`scripts/key_view.py`](scripts/key_view.py), [`scripts/hop_figure.py`](scripts/hop_figure.py), [`scripts/render.py`](scripts/render.py) | key-side view, hop figure, map montages |
| [`scripts/build_*.py`](scripts/) | data for the team's result pages; their HTML templates are not on this branch |
| [`report/figures/scripts/make_figures.py`](../../report/figures/scripts/make_figures.py) | Figure 4 of the report, from [`report/figures/data/following_by_block.json`](../../report/figures/data/following_by_block.json) |
| [`_shared/track_output_object.py`](../_shared/track_output_object.py) | SAM 2 track of the object in an output clip (needs `sam2`) |

## Outputs

Clips: `gs://persistbench-e3m-outputs/vmem-e3m/outputs/E3M/baseline/` and `outputs/E3R/baseline/`.

> **TODO T26 (all):** move the clips behind reported numbers to a permanent home and replace this `gs://` path.

## Results

| File | Origin | Matches report? |
|---|---|---|
| [`results/numbers.json`](results/numbers.json) | `_shared/report_figures.py`, 16 Nov (log: [`logs/2026-11-16_report-figures.md`](logs/2026-11-16_report-figures.md)) | yes. `fig3`: Φ 10.03 at block 18 rounds to the report's 10.0; median 6.52 over blocks 15–25 rounds to the report's 6.5; background 0.44 and lost 0.74 as reported. `fig1`: κ 10.7 at block 18 as reported |
| [`results/numbers_fig5.json`](results/numbers_fig5.json), [`results/numbers_fig6.json`](results/numbers_fig6.json) | `boost_figure.py` (04), `hop_figure.py`, 16 Nov | not quoted in the report |
| [`report/figures/data/following_by_block.json`](../../report/figures/data/following_by_block.json) | Figure 4's data | not checked ([T28](../../TODO.md)) |
| "152 of the 360 attention heads … only 85 of these lie in blocks 15–25" | TODO T41 — requested from Jiwon ([`docs/e3m_notes.md`](../../docs/e3m_notes.md) finding 11). No saved file holds it: `looking_back.json` (`scripts/looking_back.py`) has only the per-head attention half (kept, step 10: 305 heads above 2×, 115 in blocks 15–25); the per-head following score (> 2) was printed, not saved | |
| [`results/breakdown.json`](results/breakdown.json): lost tower 58% / 20% / 2% / about 1%, chance about 6% | `scripts/breakdown.py`, 29 Oct; Jiwon, from the bucket mirror `~/e3m_results/analysis/` (downloaded before billing closed on 30 Nov), 4 Dec 2026 | yes: `cases.lost.regions.object[step 10][block 18]`, summed over the three object parts, gives 58, 51, 42, 32, 20, 12, 7, 4, 2, 1 % at generated frames 0–9 (the report's 58 / 20 / 2 / about 1 at frames 0, 4, 8, 9+). Chance: `objectShare` 0.113 of the input tokens |

## Known issues

- The page builders (`build_site.py`, `build_explorer.py`, `build_findings.py`, `build_ledger*.py`, `build_data.py`)
  need the results-site HTML templates, which this branch leaves out. They stay at `b9c46bb`.
- See [`TODO.md`](../../TODO.md) for T36 (Jiwon): the inputs to rebuild Figure 3.
