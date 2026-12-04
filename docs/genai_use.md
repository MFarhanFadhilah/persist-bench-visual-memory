# Use of generative AI: the facts

The course asks for GenAI help with code to be acknowledged exactly in the report's appendix. This file gathers
the facts the team needs to write that appendix (TODO T63). It is not the appendix text.

## Tools

| Tool | Role | Where it shows |
|---|---|---|
| **Claude Code** (Anthropic; models recorded in commit trailers: Claude Opus 5.5 and Claude Opus 5 in this branch's history; Claude Fable 5.1 / 5.2 also appear on other branches) | coding assistant: writing code and tests, experiment scripts and configs, the repository restructure, READMEs and docs, checks of numbers against result files | `Co-Authored-By: Claude …` lines in commits (counts below); `AGENTS.md` / `CLAUDE.md` on `main` (instructions to coding agents) |
| **Claude / Claude Code** as a caption drafter | drafted the text prompts of cases added after the development set (Steps 5 and 5b, E2C, the Phase 3 / 5 / 6 spare cases), from the input video's frames; Hans reviewed each one | `prereg/hans_e1_PREREG.md` lines 208, 235, 542, 789, 1398 |
| **Gemini** (`gemini-3.6-flash`, temperature 0, Google `google-genai` SDK) | model input, not a writing aid: the fixed captioner of the 34 development and test cases | `data/cases/caption_settings.yaml`, `vmem/data/captions.py` |
| **Qwen3-VL-8B-Instruct** (local, through vLLM) and **Qwen3.8-27B** (PersistBench's own judge) | evaluation models, not writing aids: the vision-language judges of PersistBench's permanence metric (tier A and tier B) | `configs/judges/*.yaml`, `vmem/metrics/judges.py`, `docs/evaluation.md` |

Other models the project runs are research tools, not assistants: ReCamMaster on Wan2.1 (the model under study), and
SAM 2, DINOv3 / DINOv2 and Depth Pro (measurement). They are listed in [`code_sources.md`](code_sources.md).

## What the assistant was used for

- **Code and tests:** the `vmem/` package (hooks, ablation modes, attention logging, data layer, metrics
  wrappers), the experiment scripts under `experiments/`, `tests/`, and `configs/`. Commit trailers record this
  (counts below). No commit trailer separates human-written lines from assistant-written lines inside a commit.
- **Repository restructure for submission:** the `final-project-submission` branch (every commit after `main` @
  `492d68f`) was assembled in Claude Code sessions: copying each author's files from their branches, path fixes,
  redactions, the READMEs, `TODO.md`, `docs/`, and checks of README numbers against result files.
- **Shifeng's analysis (§8.2):** the report's Author contributions paragraph (`report/main.tex` lines 937–938) says
  the residual-stream and head-level analysis was carried out "with the assistance of Claude (Anthropic)". There
  is no footnote; that sentence is the report's only mention of GenAI.
- **Report text:** prose edits that AI-assisted sessions made to `report/main.tex` were reverted on 4 Dec 2026
  (commits `92efcaf` and `25f1a0c`; see [`report_fixes_for_hans.md`](report_fixes_for_hans.md)). Whether
  AI tools were used to draft `report/main.tex` before it was added in `c8d32eb` is not recorded in git; the
  authors must state it.

## Evidence: commits with a Claude co-author line

Non-merge commits, counted with `git log --no-merges` and the `Co-authored-by` trailer. Hans's identities
(`farhanfadhilahedts`, `Muhammad Farhan Fadhilah`, `Farhan Fadhilah`, `Farhan`, `hans`) are merged.

**On the authors' own branches** (`main` @ `492d68f` plus the source branches `b9c46bb`, `9320664`, `6d4fb77`,
`441e3bd`, `c1412c4`, `cd5e640`, deduplicated). This is the best record of each person's own use:

| Author | Commits with a Claude line | Of all commits |
|---|---|---|
| Hans | 115 | 140 |
| Jiwon | 53 | 55 |
| Shifeng | 12 | 12 |

**On this branch after `main`** (`492d68f..HEAD`): all 60 non-merge commits up to `38a77c3` carry a Claude line
(Hans 41, Jiwon 14, Shifeng 5), because this branch was built in Claude Code sessions. Commits authored as Jiwon or
Shifeng here are copies of their work made in those sessions, so they say nothing about their own use.

Top-level folders those commits touched (number of commits, all history reachable from `HEAD`):

| Author | Folders |
|---|---|
| Hans | `experiments` 18, `data` 17, `tests` 13, `configs` 11, `vmem` 11, `prereg` 9, `docs` 8, `scripts` 7, `report` 4, root files (`README.md`, `TODO.md`, `pyproject.toml`, `.github/`) |
| Jiwon | `prereg` 14, `configs` 14, `tests` 12, `experiments` 11, `vmem` 11, `scripts` 5, `notebooks` 3, `docs` 3, `data` 2, root files (`README.md`, `AGENTS.md`, `.github/`) |
| Shifeng | `experiments` 5, `configs` 2, `prereg` 1 |

To recount:

```bash
git log --no-merges --format='%an|%(trailers:key=Co-authored-by,valueonly,separator=;)' <refs> | grep -ci claude
```
