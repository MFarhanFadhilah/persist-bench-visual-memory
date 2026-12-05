# 10a · The object as a direction in the residual stream

| | |
|---|---|
| **Question** | After the object leaves the input view, does the residual stream of the hidden frames still carry it, and in how many channels? |
| **Answer** | Yes: in the retained case, the residual stream carries the input object through the hidden frames as a concentrated direction, occupying 5–140 of the 1,536 channels and reaching 0.48 of the input's own object-versus-background contrast at block 17. |
| **Report § / Slide** | §8.2 · no slide |
| **Pre-registration** | none |
| **Registered?** | Exploratory: descriptive, on one clip. [`prereg/E3U.md`](../../../prereg/E3U.md) builds its test on this result |
| **Author** | Shifeng |
| **Source** | `origin/docs/object-direction` @ `441e3bd`: `vmem/analysis/object_direction.py`, `tests/test_object_direction.py`, `docs/object_direction/` (the module and its test are in this branch's `vmem/` and `tests/`, T47) |
| **Review** | Shifeng, 4 Dec 2026 (T55): numbers check against the summary file |

## Run

No generation: the input is E3M's kept-case clip with logged residual states (`logs.npz`,
`attn_groups_residual.npy`; [02](../../02_attention_tracking/)).

```bash
python -m vmem.analysis.object_direction --clip <E3M kept clip folder> --out <folder>
pytest tests/test_object_direction.py
```

Only `logs.npz` and `attn_groups_residual.npy` are read: the script passes the latent grid to `Clip.load`, so the
2.7 GB `attn_groups_maps.npy` is not needed.

## Analyse

| File | What it is |
|---|---|
| [`vmem/analysis/object_direction.py`](../../../vmem/analysis/object_direction.py) | the analysis, as at `441e3bd`: the direction u, its strength per generated frame, its participation ratio, the random and near-ring controls, the cosine over denoising |
| [`tests/test_object_direction.py`](../../../tests/test_object_direction.py) | its tests, as at `441e3bd` (a synthetic clip with known answers) |
| [`logs/milestone_d_e.md`](logs/milestone_d_e.md) | the method and results write-up |

## Outputs

No clips. The summary and figures below are the outputs.

## Results

| File | Origin | Matches report? |
|---|---|---|
| [`results/object_direction_summary.json`](results/object_direction_summary.json) | `object_direction.py` at `441e3bd`, 16 Nov 2026 | yes: `peak` 0.4802 at `peak_block` 17 rounds to the report's 0.48 at block 17; `participation_ratio_range` 5.35–140.3 rounds to the report's 5–140 channels |
| [`results/figs/`](results/figs/) | the same run | figures, not in the report |

## Known issues

- See [`TODO.md`](../../../TODO.md) for T19 (all): the report's Appendix A should mark §8.2's analyses as
  exploratory.
