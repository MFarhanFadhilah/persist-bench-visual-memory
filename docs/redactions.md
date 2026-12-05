# Redactions

Guangzhao He's per-case PersistBench scores are not ours to publish until he agrees
([TODO T44](../TODO.md)). The files below are on this branch with those scores replaced in place by

    [redacted: per-case PersistBench score, pending permission (T44)]

Everything else in them is byte-identical to the source. To remove the redactions once permission is given
([TODO T45](../TODO.md)), restore each file from its source commit.

| File on this branch | Source (ref @ sha) | What is redacted |
|---|---|---|
| [`prereg/E3M.md`](../prereg/E3M.md) | `prereg/E3M.md` @ `b9c46bb` (`origin/model/e3m-attention-maps`) | source lines 19–22, 81–83, 121: tier-B permanence / continuity / appearance of the E3M cases (a header names them) |
| [`configs/e3_maps.yaml`](../configs/e3_maps.yaml) | `configs/e3_maps.yaml` @ `b9c46bb` | lines 18–19 (same in the source): the score part of the two case comments, now `# kept [redacted, T44]` and `# lost [redacted, T44]` |
| [`data/cases/contrast_cases.csv`](../data/cases/contrast_cases.csv) | @ `492d68f` (`origin/main`) | columns `rcm_perm_visible`, `rcm_perm_invisible`, `gen3c_perm_visible`, `gen3c_perm_invisible` |
| [`data/cases/human_check_40.csv`](../data/cases/human_check_40.csv) | @ `492d68f` | columns `object_permanence_visible`, `object_permanence_invisible` |
| [`data/cases/selection_manifest.csv`](../data/cases/selection_manifest.csv) | @ `492d68f` | columns `object_permanence_visible`, `object_permanence_invisible`, `motion_continuity_invisible`, `appearance_preservation_invisible` |
| [`experiments/07_translation_downscaling/scripts/e2c_selection.csv`](../experiments/07_translation_downscaling/scripts/e2c_selection.csv) | `notebooks/hans_e1/e2c_selection.csv` @ `6d4fb77` (`origin/hans_e2`) | columns `rcm_inv`, `gen3c_inv`, `rcm_vis` |
| [`experiments/06_path_length_archive/scripts/short_path_failures.csv`](../experiments/06_path_length_archive/scripts/short_path_failures.csv) | `notebooks/hans_e1/short_path_failures.csv` @ `6d4fb77` | columns `rcm_inv`, `rcm_vis`, `gen3c_inv`, `gen3c_vis` |

Not redacted, and part of the question put to Guangzhao under T44: classes derived from his scores. These are
`pool` (positive / negative / partial) in the case tables, `csv_success`, `other_models_succeeding`, and the
`why_not` labels such as "visible permanence < 0.8", along with the selection thresholds quoted in the
pre-registrations.

No code on this branch reads the redacted columns from these files. `vmem/data/splits.py` and `vmem/data/contrast.py`
write the three case tables, and `archive_scores.py` joins scores in at run time, all from `per_case_scores.csv`
(never committed). `scripts/fill_configs.py` reads only `subset` and `pool` from `selection_manifest.csv`.

## Per-case judge scores of our own clips

Per-case judge scores (our tier-A scoring of our own generations) are kept out of git as well. Only aggregates are
committed.

| File on this branch | Source | What is redacted |
|---|---|---|
| [`experiments/08_scaling_ablations/results/p6_verdict.txt`](../experiments/08_scaling_ablations/results/p6_verdict.txt) | Hans's Mac, `~/e3m_results/p6/pod/p6/p6_verdict.txt` (written 27 Nov 2026 on the RunPod pod) | the "per-case values" table (20 cases × 6 metrics × 2 arms), as `[redacted: per-case tier-A judge scores, …]`; the means of the two single-case categories (Comedy, Education), as `[redacted: single-case judge score difference]` |

Checked and copied unredacted, because they hold no benchmark or judge scores (only depths, or our own SAM 2 IoUs and
in-place calls): `experiments/08_scaling_ablations/results/depth_stats.csv`, `p5_verdict.txt`, `p5_verdict.csv`,
`p5_summary.csv`, and `experiments/07_translation_downscaling/results/e2c_readout.csv` / `.txt` (4 Dec 2026).

## Personal e-mail addresses

| File on this branch | Source (ref @ sha) | What is redacted |
|---|---|---|
| [`prereg/E3U.md`](../prereg/E3U.md) | `prereg/E3U.md` @ `cd5e640` (`origin/model/e3d-direction-steer`) | Shifeng's e-mail address, twice (*Open before the first clip* and amendment 1), as `[redacted: email address (T53)]`; Shifeng's decision (T53), not pending anyone's permission |
