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

## Fetching the pins without git (e.g. the Google Drive copy)

In a git clone these folders are submodules (`git submodule update --init --recursive`). In a copy made with
`git archive` (such as the Google Drive submission folder), they are empty. Fetch each one at its pinned commit:

| Folder | URL | Commit |
|---|---|---|
| `extern/PersistBench` | https://github.com/guangzhaohe/PersistBench | `c888e25bfcfc405b54dc1da46764ad9e85d277ce` (v0.1.7) |
| `extern/ReCamMaster` | https://github.com/KwaiVGI/ReCamMaster | `fcf98bc86e876bb534518cd99e8a65b282f0f16e` |
| `extern/sam2` | https://github.com/facebookresearch/sam2 | `2b90b9f5ceec907a1c18123530e92e794ad901a4` |
| `extern/dinov3` | https://github.com/facebookresearch/dinov3 | `91ffb6803c74aeb6927209b82560142743763dd7` |

```bash
cd extern
for spec in PersistBench=https://github.com/guangzhaohe/PersistBench@c888e25bfcfc405b54dc1da46764ad9e85d277ce \
            ReCamMaster=https://github.com/KwaiVGI/ReCamMaster@fcf98bc86e876bb534518cd99e8a65b282f0f16e \
            sam2=https://github.com/facebookresearch/sam2@2b90b9f5ceec907a1c18123530e92e794ad901a4 \
            dinov3=https://github.com/facebookresearch/dinov3@91ffb6803c74aeb6927209b82560142743763dd7; do
  dir=${spec%%=*}; rest=${spec#*=}; url=${rest%@*}; sha=${rest##*@}
  rm -rf "$dir" && git clone -q "$url" "$dir" && git -C "$dir" checkout -q "$sha"
done
```

Other external code and weights: [`../docs/code_sources.md`](../docs/code_sources.md).
