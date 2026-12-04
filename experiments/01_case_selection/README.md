# 01 · Case selection

| | |
|---|---|
| **Question** | Which PersistBench cases do we study, and how were they drawn? |
| **Answer** | With a fixed seed we drew 34 cases: a 20-case development set and 14 held-out test candidates, split by source video. ReCamMaster's object permanence falls from 93.50 (visible) to 57.55 (hidden) over all cases (Table 1). |
| **Report § / Slide** | §3.1, Table 1; Appendix B, Table 5 · slide 6 |
| **Pre-registration** | Selection rules: [`data/cases/README.md`](../../data/cases/README.md). Start check: [`prereg/hans_e1_PREREG.md` → Start check](../../prereg/hans_e1_PREREG.md#start-check-registered-16-nov-2026-before-any-start-offset-is-computed-hans) |
| **Registered?** | Case draw: rules and seed fixed in `data/cases/README.md` before any generation. Table 1: descriptive. Start check: pre-registered |
| **Author** | Hans |
| **Source** | `origin/main` @ `492d68f` (`data/cases/`, `vmem/data/splits.py`, `scripts/rebuild_visibility.py`); `origin/hans_e2` @ `6d4fb77` (`notebooks/hans_e1/`) |
| **Review** | pending (T56, Hans) |

## Run

No GPU. The case tables are committed. Rerunning reproduces them byte for byte, but only with Guangzhao's
`per_case_scores.csv`, which is not committed ([T44](../../TODO.md)):

```bash
python -m vmem.data.splits --csv data/raw/per_case_scores.csv           # writes data/cases/*.csv (seed 5787)
python -m vmem.data.splits --csv data/raw/per_case_scores.csv --check   # only print and verify the pools
python scripts/rebuild_visibility.py                                    # hidden windows from the public metadata
```

## Analyse

| Script | What it does |
|---|---|
| [`_shared/select_cases.py`](../_shared/select_cases.py) | the later draws from the remaining 1,903 cases (one case per source video, seed 5787), used by 07 and 08 |
| [`_shared/archive_scores.py`](../_shared/archive_scores.py) | joins Guangzhao's scores onto a camera table in memory, never to disk |
| [`scripts/start_check.py`](scripts/start_check.py) | the start check: does the requested first view overlap the input's object? Source of §6.2's initial-overlap filter. It also loads [`_shared/depth_check.py`](../_shared/depth_check.py) |
| [`scripts/start_fix.py`](scripts/start_fix.py) | S1, a start-view fix; not used by the report |
| [`scripts/extract_first_frames.py`](scripts/extract_first_frames.py) | first input frames of the archive cases, for the depth check in [08](../08_scaling_ablations/) |

```bash
python experiments/_shared/select_cases.py --starts experiments/01_case_selection/scripts/start_offsets.csv --out e3_cases.csv
python experiments/01_case_selection/scripts/start_check.py compare --starts experiments/01_case_selection/scripts/start_offsets.csv
```

## Outputs

The case tables in [`data/cases/`](../../data/cases/) (committed). No clips.

## Results

| File | Origin | Matches report? |
|---|---|---|
| [`data/cases/dev.csv`](../../data/cases/dev.csv), [`test_candidates.csv`](../../data/cases/test_candidates.csv) | `vmem.data.splits` @ `492d68f` | yes: 20 + 14 cases |
| [`data/cases/selection_manifest.csv`](../../data/cases/selection_manifest.csv) | same; score columns redacted ([`docs/redactions.md`](../../docs/redactions.md)) | not checked ([T28](../../TODO.md)) |
| [`scripts/start_offsets.csv`](scripts/start_offsets.csv), [`scripts/start_check_result.txt`](scripts/start_check_result.txt) | `start_check.py` @ `6d4fb77` | not quoted in the report |
| Table 1 and Table 5 (per-case scores) | TODO T44 — requested from Hans (permission from Guangzhao He) (Guangzhao's `per_case_scores.csv`) | |

## Known issues

- Table 1 and Table 5 can be recomputed only from Guangzhao's `per_case_scores.csv`. Until he agrees to its
  publication, the score columns of the case tables are redacted ([T44](../../TODO.md), [T45](../../TODO.md)).
- The blind human check (`vmem/analysis/human_check.py`) was prepared but never run; the report makes no claim from it (T22, won't do).
