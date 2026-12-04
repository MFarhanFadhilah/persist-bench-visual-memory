# 10a · The object as a direction in the residual stream

| | |
|---|---|
| **Question** | After the object leaves the input view, does the residual stream of the hidden frames still carry it, and in how many channels? |
| **Answer** | Yes: in the retained case, the residual stream carries the input object through the hidden frames as a concentrated direction, occupying 5–140 of the 1,536 channels and reaching 0.48 of the input's own object-versus-background contrast at block 17. |
| **Report § / Slide** | §8.2 · no slide |
| **Pre-registration** | none |
| **Registered?** | Exploratory: descriptive, on one clip. [`prereg/E3U.md`](../../../prereg/E3U.md) builds its test on this result |
| **Author** | Shifeng |
| **Source** | `origin/docs/object-direction` @ `441e3bd`: `vmem/analysis/object_direction.py`, `tests/test_object_direction.py`, `docs/object_direction/` |
| **Review** | pending (T55, Shifeng) |

## Run

No generation: the input is E3M's kept-case clip with logged residual states (`logs.npz`,
`attn_groups_residual.npy`; [02](../../02_attention_tracking/)).

> **Runs only at its source commit.** The script is `vmem.analysis.object_direction` at `441e3bd`, and it needs the
> `grid` argument that commit adds to `Clip.load`, which conflicts with this branch's `Clip.load` (T47):
> `git worktree add ../od 441e3bd && cd ../od`, then
> `python -m vmem.analysis.object_direction --clip <E3M kept clip folder> --out <folder>` and
> `pytest tests/test_object_direction.py` ([docs/reproducibility.md](../../../docs/reproducibility.md#ro-object-direction)).

## Analyse

| File | What it is |
|---|---|
| [`scripts/object_direction.py`](scripts/object_direction.py) | the analysis, as at `441e3bd`: the direction u, its strength per generated frame, its participation ratio, the random and near-ring controls, the cosine over denoising |
| [`scripts/test_object_direction.py`](scripts/test_object_direction.py) | its tests, as at `441e3bd` |
| [`vmem.patch`](vmem.patch) | the `Clip.load` change, saved against `vmem @ 492d68f` |
| [`logs/milestone_d_e.md`](logs/milestone_d_e.md) | the method and results write-up |

## Outputs

No clips. The summary and figures below are the outputs.

## Results

| File | Origin | Matches report? |
|---|---|---|
| [`results/object_direction_summary.json`](results/object_direction_summary.json) | `object_direction.py` at `441e3bd` | yes: `peak` 0.4802 at `peak_block` 17 rounds to the report's 0.48 at block 17; `participation_ratio_range` 5.35–140.3 rounds to the report's 5–140 channels |
| [`results/figs/`](results/figs/) | the same run | figures, not in the report |

## Known issues

- See [`TODO.md`](../../../TODO.md) for T47 (Jiwon + Shifeng): reconcile the two `Clip.load` changes in `vmem/`;
  until then this folder's script and test run only at `441e3bd`.
- See [`TODO.md`](../../../TODO.md) for T19 (all): the report's Appendix A should mark §8.2's analyses as
  exploratory.
