# configs/

One YAML per run, flat, with its original name; every config inherits [`base.yaml`](base.yaml) (paths, model,
sampling defaults). Judges for scoring are in [`judges/`](judges/). Each experiment folder's README names the configs
it ran; a config's own header names its pre-registration.

Two groups here are not experiments of the report:

- `e0_baseline.yaml`, `e0s_seed_noise.yaml`, `e0t_steps.yaml`, `e1_ablation.yaml`, `e1_blocks.yaml`, plus
  `smoke.yaml`, `smoke_hooks.yaml` and `rehearse.yaml`, exist only because the library's tests load them
  (`tests/test_core.py`, `test_sweep.py`, `test_human_check.py`, `test_steps_check.py`) and because they are the smallest
  configs for trying the pipeline. E0, E0S, E0T and E1 themselves are on `main` @ `492d68f`, with their
  pre-registrations.
- The E3U configs are not here. They need `vmem/models/steering.py`, which is not merged into this branch's `vmem/`,
  so they live with their patch in
  [`experiments/10_residual_stream/e3u_direction_removal/configs/`](../experiments/10_residual_stream/e3u_direction_removal/configs/).

`configs/e3_maps.yaml` has two comments redacted (see [`docs/redactions.md`](../docs/redactions.md)).
