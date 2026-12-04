<div align="center">

# Depth-Blind Camera Translation Displaces<br>Out-of-View Objects in ReCamMaster

Muhammad Farhan Fadhilah · Jiwon Jeong · Shifeng Hong<br>
Cornell Tech · CS5787 Deep Learning, Fall 2026

[📄 Report](report/main.pdf) · [🎞️ Slides (PDF pending, T08)](TODO.md) · [🧪 PersistBench](https://github.com/guangzhaohe/PersistBench) · [🎥 ReCamMaster](https://github.com/KwaiVGI/ReCamMaster)

<img src="report/figures/fig_downscale_qualitative.png" width="100%" alt="Figure 1: the dam tower under the requested camera and under downscaled translation">

<sub>Figure 1. Downscaling the camera translation keeps an object in place after it leaves the input view. With the
requested camera (×1.0), ReCamMaster renders the dam tower but carries it away from where it should be; scaling the
requested translation by 0.1794 (ours) keeps it there, including the hidden frames. Seed 1, step-10 previews.</sub>

</div>

## 📖 TL;DR

On PersistBench, ReCamMaster's object permanence falls from 93.5% while an object is visible to 57.6% once it is
hidden, and its motion continuity from 59.5% to 44.6%. We find that lost objects are mostly **displaced, not
forgotten**, because ReCamMaster renders camera translation without accounting for depth:

- **Block 18 not needed:** Φ about 6 at block 10, 10.0 at block 18; its knockout keeps at least 98% of the object.
- **Depth-blind:** 29 vs 0.5 tokens predicted, a similar 3.6–11 observed; ρ = −0.45 with path length (GEN3C: +0.006); doubling the path multiplies ReCamMaster's odds of losing the object by 6.9, GEN3C's by 0.99.
- **Downscaling, a simple intervention:** s = 0.1794 recovers many lost objects, most clearly on long forward trajectories (0 → 6 of 8), and lifts placed failures from 4 / 24 to 8 / 24; per case 5 improved, 8 unchanged, 5 worse ([`e2c_per_case.py`](experiments/07_translation_downscaling/scripts/e2c_per_case.py)). It is not a general fix.
- **Blocks 9–14:** the scaled camera acts mainly there (hidden IoU 0.41 with those blocks alone); block 18 is not needed.

## 🔎 Findings → code

The four headline claims (the TL;DR), each linked to its folder:

| Claim (number from the report) | § | Slide | Folder | Registered? | Author |
|---|---|---|---|---|---|
| Retained objects are tracked: Φ about 6 at block 10, 10.0 at block 18; the block-18 knockout keeps at least 98% of the object (SSIM 0.88 / 0.70 vs 0.94) | 4.1–4.2 | 10–13 | [02](experiments/02_attention_tracking/), [03](experiments/03_block18_knockout/) | pre-registered (E3M, E3K); Φ exploratory | Jiwon |
| No depth: predicted 29 / 0.5 tokens vs a similar 3.6–11 tokens; ρ = −0.45 (ReCamMaster) vs ρ = +0.006 (GEN3C) | 5.3–5.4 | 17 | [05](experiments/05_depth_test/), [06](experiments/06_path_length_archive/) | E3O pre-registered; path length exploratory | Jiwon, Hans |
| Downscaling: s = 2.0 / 11.146 = 0.1794; 4 / 24 → 8 / 24; 5 / 8 / 5 per case | 6 | 5, 19 | [07](experiments/07_translation_downscaling/) | pre-registered screens; per-case count exploratory | Hans |
| Placement in blocks 9–14: hidden IoU 0.41; block 18 not needed | 7.4 | 20, 21 | [09](experiments/09_blockwise_camera/) | pre-registered (E3P, amendments 1–3) | Jiwon, Shifeng |

<details><summary>All findings → code (18)</summary>

| Claim (number from the report) | § | Slide | Folder | Pre-registration | Registered? | Author |
|---|---|---|---|---|---|---|
| 34 cases drawn with seed 5787; permanence 93.50 → 57.55 and motion continuity 59.48 → 44.56, visible → hidden (Table 1) | 3.1 | 6 | [01](experiments/01_case_selection/) | [rules](data/cases/README.md) | rules fixed before generation | Hans |
| Φ about 6 at block 10, 10.0 at block 18; 152 of the 360 heads; 10.7× uniform at block 18 | 4.1 | 10, 12, 13 | [02](experiments/02_attention_tracking/) | [E3M](prereg/E3M.md) | pre-registered; Φ exploratory (T19) | Jiwon |
| Block-18 knockout keeps ≥ 98% of the object; SSIM 0.88 / 0.70 vs 0.94 | 4.2 | 11, 23 | [03](experiments/03_block18_knockout/) | [E3K](prereg/E3K.md) | pre-registered | Jiwon |
| The lost tower is rendered, then carried out; grows 2.3× (49.6k to 113.6k pixels); boosts: IoU 0.017 | 5.1–5.2 | 13–16 | [04](experiments/04_lost_object_displaced/) | [E3B](prereg/E3B.md), [E0C](prereg/E0C.md#2026-11-15-outcome-2-withdrawn-for-vwtfm-translation-not-rotation-hans) | pre-registered / amendment | Jiwon, Hans |
| Predicted 29 / 0.5 tokens vs a similar 3.6–11 tokens; slope at most 0.18 (Table 2) | 5.3 | 17 | [05](experiments/05_depth_test/) | [E3O](prereg/E3O.md) | pre-registered, amendment 2 | Jiwon |
| ρ = −0.45 (ReCamMaster) vs ρ = +0.006 (GEN3C) over 1,903 cases (Figure 6); hidden continuity ρ = −0.33 counting untracked objects as 0, +0.01 among the 1,414 tracked | 5.4 | — | [06](experiments/06_path_length_archive/) | none | exploratory | Hans |
| Odds of losing the object per doubling of path: ×6.9 (ReCamMaster) vs ×0.99 (GEN3C); per 30° of turn: ×1.8 vs ×1.5 (Figure 5b, [`depth_evidence.tex`](report/figures/depth_evidence.tex)) | 5.4 | — | [06](experiments/06_path_length_archive/) | E2-RT (`hans_e2` branch, `notebooks/hans_e2/`) | pre-registered | Hans |
| s = 2.0 / 11.146 = 0.1794; 1 / 15 → 6 / 15; 4 / 24 → 8 / 24; 5 / 8 / 5 per case (Table 3) | 6 | 5, 19 | [07](experiments/07_translation_downscaling/) | [hans_e1](prereg/hans_e1_PREREG.md#e2c--camera-size-on-clean-cases-registered-16-nov-2026-before-any-e2c-clip-hans) | pre-registered screens; per-case count exploratory | Hans |
| Rotation-only camera: hidden IoU from 0.00 to 0.86 | 8.2 | 5 | [07](experiments/07_translation_downscaling/) | [E3I 9b](prereg/E3I.md#result-amendment-9-b-and-c-28-nov-2026-run-0414-0542-utc-on-vmem-e3m-vmem-da24897-e3m_resultsanalysise3i_results_controljson-e3i_filler_testjson) | amendment; diagnostic | Jiwon |
| Length cap 2 of 15 vs 1 of 15; forward 0 to 6 of 8, backward 3 to 0 of 4 | 7.1 | — | [08](experiments/08_scaling_ablations/) | [E2](prereg/hans_e1_PREREG.md#e2-amendment-16-nov-2026-before-any-e2-clip-hans) | pre-registered; by-cell exploratory | Hans |
| ρ = −0.449 vs −0.484, gain +0.035; continuity gain +0.13 to +0.29 | 7.2 | — | [08](experiments/08_scaling_ablations/) | [depth check](prereg/hans_e1_PREREG.md#depth-check-registered-16-nov-2026-before-any-depth-is-computed-hans), [Phase 4](prereg/hans_e1_PREREG.md#phase-4-translation-distance-limit-registered-25-nov-2026-before-any-outcome-value-is-read-hans) | pre-registered; log-odds exploratory | Hans |
| 15/Z with guidance: 8 of 12 placed; +0.074, p = 0.19 | 7.3 | — | [08](experiments/08_scaling_ablations/) | [Phases 5–6](prereg/hans_e1_PREREG.md#phase-6--result-27-nov-2026-hans) | pre-registered; direction split exploratory | Hans |
| b = 11; blocks 9–14 alone: hidden IoU 0.41; block 18 not needed (Table 4) | 7.4 | 20, 21 | [09](experiments/09_blockwise_camera/) | [E3P](prereg/E3P.md) | pre-registered, amendments 1–3 | Jiwon, Shifeng |
| Object direction: 5–140 of the 1,536 channels, 0.48 at block 17; block-18 heads 5, 8 and 11 | 8.2 | — | [10](experiments/10_residual_stream/) | none | exploratory | Shifeng |
| Removing the direction at blocks 12–23 erased the whole scene | 8.2 | — | [10c](experiments/10_residual_stream/e3u_direction_removal/) | [E3U](prereg/E3U.md) | pre-registered | Shifeng |
| Future direction, preliminary: rotation by the model, translation by geometry; E3J's first 6 of 12 generations (four cases, one seed) | 8.2 | 22 | [11](experiments/11_geometry_translation/) | [E3W](prereg/E3W.md), [E3J](prereg/E3J.md) | pre-registered; E3J provisional | Jiwon |
| Qualitative results: the depth test, downscaling at seeds 1–2 and every block-wise condition (Appendix C, Figures 8–10) | App. C | — | [`appendix_figures.py`](report/figures/scripts/appendix_figures.py) | — | — | Jiwon |

</details>

Every pre-registration, with its anchors and report sections: [`prereg/README.md`](prereg/README.md).

## 🗂️ Repository map

```
report/          the report (LaTeX + PDF) and its figures
experiments/     one folder per finding (01–11), each with README, scripts/, logs/, results/; _shared/ for helpers
vmem/            the library: models/ (load, generate, hooks, ablations), data/ (cases, cameras, tokens),
                 experiments/run.py (the one entry point), metrics/ (PersistBench's scoring), analysis/, cloud/
configs/         one YAML per run, all inheriting base.yaml (index: configs/README.md)
prereg/          pre-registrations, committed before each experiment's first clip
data/cases/      the committed case tables (no media)
docs/            setup, reproducibility, evaluation, ablation plan, path map, redactions, GenAI use, code sources
scripts/         machine setup, session bookkeeping, import check
tests/           CPU tests (no GPU, no network, no real data)
extern/          pinned upstream submodules: PersistBench, ReCamMaster, sam2, dinov3 (read-only)
```

Paths inside the copied pre-registrations and logs are those of their source branches;
[`docs/path_map.md`](docs/path_map.md) maps each one to this branch.

## ⚙️ Quickstart

```bash
git clone --recurse-submodules <this repo> && cd <this repo>
make setup && make lint test                        # local env, no GPU: what CI runs
make rehearse                                       # the ablation sweep end to end with a weightless stand-in
# on a GPU machine with the Wan2.1 + ReCamMaster weights and the case media:
python -m vmem.experiments.run --config configs/smoke.yaml --dry-run   # plan, cost, disk
python -m vmem.experiments.run --config configs/smoke.yaml --yes       # one clip
```

RunPod, Colab and GCP setup, weights and case media: [`docs/setup.md`](docs/setup.md). Each experiment's README gives
its own run and analysis commands.

## 🔁 Reproducibility

1. **Check a number:** each folder README's Results table names the file behind it (many still `TODO T## — requested from …`).
2. **Re-analyse from the clips:** run the folder's `scripts/` on the generated clips (their permanent home is T26).
3. **Regenerate on a GPU:** `python -m vmem.experiments.run --config <the config the README names> --yes`.

Seeds, pins, judge tiers and the scripts that run only at their source commit: [`docs/reproducibility.md`](docs/reproducibility.md).
Generative AI use: [`docs/genai_use.md`](docs/genai_use.md). Code and models collected online: [`docs/code_sources.md`](docs/code_sources.md).
Report fixes the authors make by hand (no GenAI in report text): [`docs/report_fixes_for_hans.md`](docs/report_fixes_for_hans.md).

## 🚧 Status

**Submission snapshot, work in progress.** Hans's part complete; see [`TODO.md`](TODO.md#handoff-hans-4-dec) Handoff.
49 items are open in [`TODO.md`](TODO.md), grouped by owner: missing
result files, figure inputs, report fixes and questions. Every gap is marked where it occurs as `TODO T##`.

> **TODO T08 (Google Slides maintainer):** the deck is 101 MB and not committed; the Slides link points to `TODO.md` until a PDF export is in `report/`.
>
> **TODO T09 (Google Slides maintainer):** host the GIFs of slides 5, 19 and 20 and show them here.

> **T27 (decided):** the repository stays private; the report says it is available on request (it holds
> per-case scores in its history, T44).

## 🌿 Other branches

<details><summary>Where the unused experiments live</summary>

| Where | What | Why it is not here |
|---|---|---|
| `main` @ `492d68f` | E0 (baseline), E1 (per-block sweep), E3F (the former lost case) | not cited by the report (E0: T11) |
| `model/e3m-attention-maps` @ `b9c46bb` | Jiwon: E3D, E3G, E3T, E3I's injection runs, the results-site pages | not cited by the report |
| `hans_e2` @ `6d4fb77` | Hans: E2-G2, E2-R, E2-RT, S1, the Time-to-Move pilot and Phase 2 | not cited by the report |
| `model/e3d-direction-steer` @ `cd5e640` | Shifeng: E3U's `vmem/` code (here as a patch) | not merged into `vmem/` |
| `model/e3m-attention-maps` @ `a8a508c` | Jiwon: E3J's run folder `experiments/jiwon/2026-11-29_slide-inject/` (its prereg is here, [`prereg/E3J.md`](prereg/E3J.md)) | §8.2 (preliminary) |

</details>

## 👥 Contributions

All three authors contributed equally. Muhammad Farhan Fadhilah: the cases and evaluation, and the camera-geometry,
archive, depth and downscaling experiments (§3.1–3.2, 5.1–5.2, 5.4, 6, 7.1–7.3). Jiwon Jeong: the attention,
knockout, boosting, depth-test, block-wise, rotation-only and reprojection experiments (§4, 5.1, 5.3, 7.4, 8.2).
Shifeng Hong: the residual-stream and head-level analyses (§8.2) and the block-18 and blocks 15–20 conditions (§7.4).
All authors wrote the report. (As in the report's Author contributions.)

> **TODO T14:** Hans and Shifeng confirm this division.

## 🌟 Citation

<details><summary>BibTeX</summary>

```bibtex
@misc{fadhilah2026depthblind,
  title  = {Depth-Blind Camera Translation Displaces Out-of-View Objects in ReCamMaster},
  author = {Fadhilah, Muhammad Farhan and Jeong, Jiwon and Hong, Shifeng},
  year   = {2026},
  note   = {CS5787 Deep Learning final project, Cornell Tech}
}
```

</details>

## 🙏 Acknowledgements

We thank **Guangzhao He**, our project contact, for PersistBench (*Can 4D Foundation Models Remember?*), its archive
of cases and the tier-B judge. We build on [ReCamMaster](https://github.com/KwaiVGI/ReCamMaster) (Bai et al.,
2025), score with [PersistBench](https://github.com/guangzhaohe/PersistBench)'s own code, track objects with
[SAM 2](https://github.com/facebookresearch/sam2), and compare with MVTrack4Gen's account of cross-view matching at
block 18 (Lee et al., 2026). Upstream code in `extern/` keeps its own licenses; this repository's is [`LICENSE`](LICENSE).
