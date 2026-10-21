# Pinned upstream code

Every directory here is a git submodule at a fixed commit, never edited in place. Bump a pin in its
own commit so a result can always be traced to the code that produced it.

| Submodule | What we use it for | Pin |
|---|---|---|
| `PersistBench` | the benchmark: dataset format, model-adapter interface, the three metrics, the `persistbench` CLI. Reached only through `vmem/metrics/persistbench.py`. | `c888e25` (v0.1.7) |
| `ReCamMaster` | the model under study (`diffsynth`). The pod clones its own copy at `paths.recammaster_repo`; this pin is what the seams in `vmem/models/seams.py` were read against. | `fcf98bc` |
| `sam2` | object tracking inside PersistBench's metrics (`SAM2_CHECKPOINT`). | `2b90b9f` |
| `dinov3` | appearance features inside PersistBench's metrics (`DINOV3_REPO`). | `91ffb68` |

```bash
git submodule update --init extern/PersistBench          # all that tests and CI need
git submodule update --init --recursive                  # everything, on a GPU machine
```

Rules:

* **Never edit a submodule in place.** Wrap it in `vmem/`, or keep a patch under `extern/patches/`.
* **Only `vmem/metrics/persistbench.py` imports `persistbench`**, and only `vmem/models/` imports
  `diffsynth` (`tests/test_import_boundaries.py` fails otherwise). Add a re-export there rather than
  importing upstream elsewhere.
* The `persistbench` pin in `pyproject.toml` must equal the submodule's version
  (`tests/test_extern_pins.py`).
