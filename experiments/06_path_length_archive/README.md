# 06 · Failure rate and camera path length across the archive

| | |
|---|---|
| **Question** | If ReCamMaster over-displaces distant content in proportion to the translation, does its failure rate rise with the length of the requested path? |
| **Answer** | Yes. Across the 1,903 archive cases, ReCamMaster's hidden permanence decreases with path length (Spearman ρ = −0.45), whereas GEN3C, given the same cameras, shows no relationship (ρ = +0.006). In the longest quartile, visible permanence falls below 0.8 in 21% of static and 32% of dynamic cases. Static success is 0.63 forward versus 0.82 backward. |
| **Report § / Slide** | §5.4, Figure 6 · no slide |
| **Pre-registration** | none |
| **Registered?** | Exploratory: no pre-registration (the result file says "a trend is a lead, not a cause") |
| **Author** | Hans |
| **Source** | `origin/hans_e2` @ `6d4fb77`: `notebooks/hans_e1/hans_e1_camera_paths.py`, `archive_camera_paths.csv` (score-free, from `0b34ee3`), `archive_check_summary.txt`, `short_path_failures.csv` |
| **Review** | pending (T56, Hans) |

## Run

No generation. The analysis reads the archive's camera files and Guangzhao's per-case scores (CPU, Colab or laptop):

```python
from hans_e1_camera_paths import archive_check
archive_check("<archive cameras>", "data/raw/per_case_scores.csv", "data/cases/test_candidates.csv")
```

`per_case_scores.csv` is not committed ([T44](../../TODO.md)).

## Analyse

| Script | What it does |
|---|---|
| [`scripts/hans_e1_camera_paths.py`](scripts/hans_e1_camera_paths.py) | path length per case over the 21 latent poses, and `archive_check`: Spearman ρ, direction split, quartiles (writes `archive_check_summary.txt`) |
| [`_shared/archive_scores.py`](../_shared/archive_scores.py) | joins the scores onto the score-free `archive_camera_paths.csv`, in memory |
| [`report/figures/scripts/make_figures.py`](../../report/figures/scripts/make_figures.py) | Figure 6 (`fig_quartiles`), from `$E3M_RESULTS/p4/archive_camera_paths_scored.csv` |

Figure 6's input is the score-free table joined with the scores. It must not be committed:

```python
import sys; sys.path.insert(0, "experiments/_shared")
import pandas as pd
from archive_scores import with_scores
paths = pd.read_csv("experiments/06_path_length_archive/scripts/archive_camera_paths.csv")
with_scores(paths).to_csv("<E3M_RESULTS>/p4/archive_camera_paths_scored.csv", index=False)   # stays out of git
```

> **TODO T29 (Hans):** Figure 6 can be rebuilt only with Guangzhao's `per_case_scores.csv`; document the data request here once T44 is answered.

## Outputs

No clips. The tables below are the outputs.

## Results

| File | Origin | Matches report? |
|---|---|---|
| [`scripts/archive_check_summary.txt`](scripts/archive_check_summary.txt) | `archive_check`, 15 Nov 2026 (Colab) | yes: `rcm_inv all` −0.449 rounds to the report's ρ = −0.45; `gen3c_inv all` +0.006 as reported; longest quartile, visible below 0.8: 0.208 static and 0.317 dynamic round to the report's 21% and 32%; static success 0.631 forward and 0.819 backward round to the report's 0.63 and 0.82 |
| [`scripts/archive_camera_paths.csv`](scripts/archive_camera_paths.csv) | camera columns only (scores removed at `0b34ee3`) | input, not a reported number |
| [`scripts/short_path_failures.csv`](scripts/short_path_failures.csv) | short-path failures; Step 5's case was chosen from it ([07](../07_translation_downscaling/), prereg line 199); score columns redacted ([`docs/redactions.md`](../../docs/redactions.md)) | input, not a reported number |
| Figure 6's per-quartile rates | TODO T29 — requested from Hans (`make_figures.py` on the scored table) | |

## Known issues

- See [`TODO.md`](../../TODO.md) for T19 (all): the report's Appendix A has no registration for this section
  (`\todo{file}`); it should be marked exploratory.
