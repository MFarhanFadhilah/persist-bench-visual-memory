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
| **Review** | Shifeng, 4 Dec 2026 (T55) |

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
prereg's result). [`scripts/e3u_readout.py`](scripts/e3u_readout.py) writes the stage-1 readout from the four clips
(`E3M_RESULTS` points at a folder with `outputs/E3U/`; no GPU): the PSNR against the baseline by latent frame
(`vmem.analysis.frames`, one video frame per latent frame, 4k) and the summary of each run's `steer_log` in
`logs.npz` (the manipulation check and the write-back).

## Outputs

Clips: `gs://persistbench-e3m-outputs/vmem-e3m/outputs/E3U/<condition>/People_Blogs_4AEMa_Zt4_4_0000007_obj_0000_s0/`
(`baseline`, `mute_b12_23`, `mute_random_b12_23`, `mute_near_b12_23`).

> **TODO T26 (all):** move the clips behind reported numbers to a permanent home and replace this `gs://` path.

## Results

| File | Origin | Matches report? |
|---|---|---|
| [`results/e3u_stage1_readout.json`](results/e3u_stage1_readout.json) (PSNR by latent frame, `steer_log` summary, provenance) | `e3u_readout.py`, 4 Dec 2026, from Shifeng's local copy of the bucket's `outputs/E3U/` (session `20261119-192800_vmem-e3m`, repo `b2979e3`, ReCamMaster `fcf98bc`) | yes: reproduces amendment 2's PSNR table to 0.1 dB, its manipulation check (1,200 calls, `|u|` 4.1–7.0 / 2.8–5.8 / 1, `s` after 0) and its write-back numbers. The report gives no numbers for E3U |
| the frames, by eye (object mute: flat blue field; near ring: flat orange; random: like the baseline) | the same amendment | yes ("erased the whole scene … a random direction left the clip intact") |

## Known issues

- See [`TODO.md`](../../../TODO.md) for T18 (all): the report's Appendix A table has no E3U row.
- The prereg's "Not yet checked" items (baseline against E3M's kept clip; the visible-frame tracked area) were never
  closed.
