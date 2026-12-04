# Code and models collected online

Every external codebase and set of weights the project uses, where it comes from, the version, and what we added
on top. "Not pinned" means no commit or revision is recorded in this repository. Facts for the report's appendix
(TODO T63).

## Code

| Source | URL | Pinned at | How we use it | What we changed or added |
|---|---|---|---|---|
| **ReCamMaster** (incl. its DiffSynth-Studio fork, `diffsynth`) | https://github.com/KwaiVGI/ReCamMaster | `fcf98bc` (submodule `extern/ReCamMaster`) | the model under study: pipeline loading and generation | No edits to its files (`AGENTS.md` rule 4). Through reversible forward hooks and module swaps in `vmem/models/`, we added: attention logging and query/key maps (`hooks.py`, `attention_maps.py`), step-10 previews (Tweedie) and early stop, ablation modes in `ablation.py` (`zero_branch`, `zero_attn`, `identity_attention`, `skip_block`, `zero_camera`, `mask_source_attention`, `scale_source_attention`, the knockout `mask_object_attention`, `boost_key_attention`, and the per-block camera patch `swap_camera`), and the seams that name its modules (`seams.py`). Translation scaling of the requested camera is in `vmem/data/cameras.py` (`sampling.camera_translation_scale`) |
| **PersistBench** | https://github.com/guangzhaohe/PersistBench | `c888e25` (v0.1.7; submodule `extern/PersistBench`; `persistbench==0.1.7` in `pyproject.toml`) | dataset format, the three metrics and their CLI | Wrapped, not edited: one import door (`vmem/metrics/persistbench.py`), a replay model that hands our clips to its evaluator, judge configs (`configs/judges/`), and result tables (`vmem/metrics/`) |
| **SAM 2** | https://github.com/facebookresearch/sam2 | `2b90b9f` (submodule `extern/sam2`); checkpoint `sam2.1_hiera_large.pt` (`configs/base.yaml`) | tracking inside PersistBench's metrics; our own placement readouts (`experiments/_shared/tower.py` and the E2 / E2C / E3P readouts) | none |
| **DINOv3** | https://github.com/facebookresearch/dinov3 | `91ffb68` (submodule `extern/dinov3`); checkpoint `dinov3_vitl16_pretrain.pth` | appearance features inside PersistBench's metrics | none |
| **Depth Pro** | https://github.com/apple/ml-depth-pro | `9e65e4d` (cloned at run time; `experiments/08_scaling_ablations/notebooks/depth_check.ipynb`, `scripts/p4/log.md`); checkpoint `depth_pro.pt` | monocular depth for the depth check (§7.2), Phase 4 object depth, and the Time-to-Move guides | none; called from `experiments/_shared/depth_check.py`, `experiments/08_scaling_ablations/scripts/p4/scripts/`, `warp_guide.py` |
| **Time-to-Move** (Singer et al., arXiv 2511.08633) | https://github.com/time-to-move/TTM | not pinned (not vendored; nothing copied) | the method our per-case scaling with guidance builds on (§7.3) | Reimplemented for ReCamMaster as a `model.loader`: dual-clock guidance in the scheduler step (`experiments/08_scaling_ablations/scripts/ttm_loader.py`), with an added `masked_start` option. Depth-warped guides of the input video in the requested cameras (`warp_guide.py`) |
| **vLLM** | https://github.com/vllm-project/vllm | `vllm>=0.11.0`, not pinned exactly (`experiments/08_scaling_ablations/scripts/runpod_common.sh`) | serving the local judge | none |
| **google-genai** (Gemini SDK) | https://github.com/googleapis/python-genai | not pinned (`pyproject.toml` extra `captions`) | the fixed captioner of the development and test cases (`vmem/data/captions.py`) | none |
| Python packages | PyPI | `pyproject.toml` (unpinned except `persistbench`) | numpy, pandas, PyYAML, imageio, scikit-image, pyarrow, huggingface_hub, einops, safetensors, pytest, ruff | none |

## Weights and models

| Model | Source | Revision | Role |
|---|---|---|---|
| Wan2.1-T2V-1.3B | https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B | not pinned (`configs/base.yaml` `model.wan_dir`) | ReCamMaster's base model |
| ReCamMaster checkpoint | https://huggingface.co/KwaiVGI/ReCamMaster-Wan2.1 | file `step20000.ckpt` (`configs/base.yaml` `model.ckpt`) | the model under study |
| Qwen3-VL-8B-Instruct | https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct | `revision: null` (`configs/judges/qwen3vl-8b-local.yaml`) | tier-A judge |
| Qwen3.8-27B | PersistBench's own judge (self-hosted or DashScope) | "the pinned revision" (self-hosted config); unverified on DashScope | tier-B judge |
| Gemini `gemini-3.6-flash` | Google API | model id recorded per caption (`data/cases/caption_settings.yaml`) | captioner |

## Data

- **PersistBench cases and the archive** (videos, cameras, masks, visibility): from Guangzhao He. They are not in this
  repository; `data/cases/` holds only our case tables.
- **Guangzhao's per-case scores** (ReCamMaster, GEN3C): used for case selection and the archive analyses. They are
  redacted in this repository until he gives permission (`docs/redactions.md`, T44). We used no GEN3C code: GEN3C enters
  only through these scores.
