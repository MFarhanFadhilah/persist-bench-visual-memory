# 10c · Removing the object direction (E3U)

| | |
|---|---|
| **Question** | If the object direction is removed from the hidden frames, does the object go with it? |
| **Answer** | No clean answer: removing the direction from the hidden frames at blocks 12–23 erased the whole scene, as did a control along the direction of the object's surroundings, while a random direction left the clip intact. |
| **Report § / Slide** | §8.2 · no slide |
| **Pre-registration** | [`prereg/E3U.md`](../../../prereg/E3U.md): [stage 1](../../../prereg/E3U.md#stage-1--blocks-12-23-together-configse3u_directionyaml), [amendments and result](../../../prereg/E3U.md#amendments) |
| **Registered?** | Pre-registered (stage 1). Registered decision: the rule is not met, because the near-ring control also fell below 50%; stage 2 was not run. The selective follow-up is proposed, not registered |
| **Author** | Shifeng |
| **Source** | `origin/model/e3d-direction-steer` @ `cd5e640`: `vmem/models/steering.py` and its hooks, `configs/e3u_{direction,windows}.yaml`, `tests/test_steering.py` (saved here as patches against `origin/main` @ `492d68f`) |
| **Review** | pending (T55, Shifeng) |

The intervention is the `hooks:` mode `steer_direction`. At each chosen block's output, it sets each hidden-frame
token's component along the input object's direction to the background's. It uses input-view information only
(rule 12).

## Reproduce

E3U's `vmem/` changes are not merged into this branch's `vmem/`
([docs/reproducibility.md](../../../docs/reproducibility.md#ro-e3u)). Apply them to `main @ 492d68f` in a separate
worktree. `<branch>` below is this branch's checkout:

```bash
git worktree add ../e3u 492d68f && cd ../e3u
E=<branch>/experiments/10_residual_stream/e3u_direction_removal
git apply $E/vmem.patch
git apply $E/tests.patch
cp $E/scripts/test_steering.py tests/
for c in $E/configs/*.yaml; do
  sed 's#^inherit: ../../../../configs/base.yaml#inherit: base.yaml#' $c > configs/$(basename $c)
done
pytest tests/test_steering.py tests/test_hooks.py            # rehearsed 4 Dec 2026: 33 passed
python -m vmem.experiments.run --config configs/e3u_direction.yaml --dry-run
python -m vmem.experiments.run --config configs/e3u_direction.yaml --yes    # stage 1, on a GPU
```

Only the steps up to `--dry-run` were rehearsed (no GPU). `configs/e3u_windows.yaml` is stage 2, which was not run.

## Analyse

The registered primary outcome (SAM 2 tracked area) was not computed: no hidden frame showed a scene to track (see the
prereg's result). The manipulation check is the run's own `steer_log` in `logs.npz`. The PSNR against the baseline is
from `vmem.analysis.run_diff`.

## Outputs

Clips: `gs://persistbench-e3m-outputs/vmem-e3m/outputs/E3U/<condition>/People_Blogs_4AEMa_Zt4_4_0000007_obj_0000_s0/`
(`baseline`, `mute_b12_23`, `mute_random_b12_23`, `mute_near_b12_23`).

> **TODO T26 (all):** move the clips behind reported numbers to a permanent home and replace this `gs://` path.

## Results

| File | Origin | Matches report? |
|---|---|---|
| stage-1 readout (PSNR table, `steer_log` summary) | TODO T04 — requested from Shifeng (text in [`prereg/E3U.md`](../../../prereg/E3U.md#amendments), amendment 2; no result file) | |
| the frames, by eye (object mute: flat blue field; near ring: flat orange; random: like the baseline) | the same amendment | yes ("erased the whole scene … a random direction left the clip intact") |

## Known issues

- See [`TODO.md`](../../../TODO.md) for T18 (all): the report's Appendix A table has no E3U row.
- The prereg's "Not yet checked" items (baseline against E3M's kept clip; the visible-frame tracked area) were never
  closed.
