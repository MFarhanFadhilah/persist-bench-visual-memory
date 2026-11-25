"""hans_e1: ReCamMaster with Time-to-Move guidance, loaded through the config's ``model.loader`` (training-free).

Time-to-Move (Singer et al., arXiv 2511.08633; code github.com/time-to-move/TTM) changes only sampling. With a
rough video of the wanted result (here warp_guide.py's re-projection of the input into the requested cameras):
  - after step tweak_index - 1, the whole target latent is replaced by the guide noised to the next noise level;
  - after each step tweak_index .. tstrong_index - 1, the region the guide covers is replaced again by the guide
    noised to the next level, so that region follows the guide while the rest denoises freely;
  - from tstrong_index on, sampling is ordinary.
Option ``masked_start`` (default False = the TTM rule above, unchanged for existing configs): at the start step
(after step tweak_index - 1) only the region the guide's latent mask covers is replaced by the noised guide; the rest
keeps the model's own latent. Meant for guides with holes, so uncovered areas are not started from the hole fill.
The official defaults for camera control on Wan are tweak_index 2, tstrong_index 5 of 50 steps (TTM README).

Why a loader and not a hooks mode: the repo's extension point for a different pipeline is ``model.loader``
(vmem/models/recammaster.py), and this pilot changes files only in notebooks/. The loader loads ReCamMaster as usual,
then (1) gives the scheduler a step that applies the guidance when a guide is set, and (2) wraps the pipeline call so
a guide is looked up per clip. The clip is identified by its prompt (sha256), because ``generate`` passes no case id;
captions are unique per case. A clip without a guide in the registry runs exactly as plain ReCamMaster. Nothing in
ReCamMaster's files is edited, and vmem's own hooks (Tweedie, early stop) still wrap this step.

Config::

    model:
      loader: notebooks.hans_e1.ttm_loader:load_pipeline
      ttm: {registry: <guides.json>, tweak_index: 2, tstrong_index: 5, masked_start: false}

guides.json maps sha256(prompt) -> {"uid", "video": warp.mp4, "mask": warp_mask.npz}.
TODO: verify on a GPU (the real pipeline path is reviewed, not executed, here).
"""
from __future__ import annotations

import hashlib
import json

import numpy as np

TILE = {"tiled": True, "tile_size": (30, 52), "tile_stride": (15, 26)}   # as WanVideoReCamMasterPipeline.__call__


def prompt_key(prompt) -> str:
    text = prompt[0] if isinstance(prompt, (list, tuple)) else prompt
    return hashlib.sha256(str(text).strip().encode("utf-8")).hexdigest()


def latent_mask(mask: np.ndarray, height: int = 480, width: int = 832, temporal: int = 4, spatial: int = 8):
    """(T, H0, W0) bool in the source video's size -> (1, 1, T', H/8, W/8) float, as TTM's
    convert_rgb_mask_to_latent_mask: latent frame 0 <- frame 0, latent frame j <- frame 4j - 3; then ReCamMaster's
    centre crop, then the share of each 8x8 cell that is covered, kept where at least half is."""
    import torch

    from vmem.data.tokens import crop_resize_mask

    m = crop_resize_mask(mask.astype(bool), height, width)
    m = np.concatenate([m[:1], m[1::temporal]])
    cells = m.reshape(len(m), height // spatial, spatial, width // spatial, spatial).mean((2, 4))
    return torch.as_tensor(cells >= 0.5, dtype=torch.float32)[None, None]


def guided(prev, index: int, sigmas, guide, mask, noise, tweak: int, tstrong: int, masked_start: bool = False):
    """The Time-to-Move rule applied to the scheduler's output ``prev`` (latent at the NEXT noise level) after step
    ``index``. ``guide`` is the clean guide latent, ``noise`` the clip's starting noise. With ``masked_start`` the
    start step replaces only the covered region (as the later pinned steps do) instead of the whole latent."""
    nxt = index + 1
    if nxt >= len(sigmas) or not (tweak - 1 <= index < tstrong):
        return prev
    sigma = float(sigmas[nxt])
    ref = ((1.0 - sigma) * guide.float() + sigma * noise.float()).to(prev.dtype)
    if index == tweak - 1 and not masked_start:
        return ref                                     # the whole latent starts from the noised guide
    m = mask.to(device=prev.device, dtype=prev.dtype)
    return (1 - m) * prev + m * ref                    # covered region follows the guide; the rest is free


def install_guided_step(scheduler) -> None:
    """Give ``scheduler`` a step that applies ``guided`` while ``scheduler._ttm`` is set (None = plain sampling).
    Done by swapping its class, so a hook that later wraps ``scheduler.step`` still reaches this step."""
    import torch

    base = type(scheduler)
    if getattr(base, "_ttm_guided", False):
        return

    def step(self, model_output, timestep, sample, **kwargs):
        prev = base.step(self, model_output, timestep, sample, **kwargs)
        st = getattr(self, "_ttm", None)
        if not st:
            return prev
        index = int(torch.argmin((torch.as_tensor(self.timesteps) - torch.as_tensor(timestep).float().cpu()).abs()))
        if index == 0:
            st["noise"] = sample.detach().clone()          # sigma_0 = 1, so the first sample is the noise itself
        if st.get("noise") is None:
            raise RuntimeError("Time-to-Move guidance: the starting noise was not seen at step 0")
        return guided(prev, index, self.sigmas, st["guide"], st["mask"], st["noise"], st["tweak"], st["tstrong"],
                      bool(st.get("masked_start", False)))

    scheduler.__class__ = type(f"Guided{base.__name__}", (base,), {"step": step, "_ttm_guided": True})
    scheduler._ttm = None


def install(pipe, registry: dict, tweak: int, tstrong: int, cfg: dict, masked_start: bool = False) -> None:
    """Wrap ``pipe.__call__`` so each clip with a guide in ``registry`` is sampled with it."""
    import torch

    from vmem.data.inputs import load_source_video
    from vmem.models.recammaster import grid_from_cfg

    if not 1 <= tweak <= tstrong:
        raise ValueError(f"need 1 <= tweak_index <= tstrong_index, got {tweak}, {tstrong}")
    install_guided_step(pipe.scheduler)
    grid = grid_from_cfg(cfg)
    base = type(pipe)

    def call(self, *args, **kwargs):
        entry = registry.get(prompt_key(kwargs.get("prompt", "")))
        if entry is None:
            return base.__call__(self, *args, **kwargs)
        video = load_source_video(entry["video"], grid)[None].to(dtype=self.torch_dtype, device=self.device)
        self.load_models_to_device(["vae"])
        guide = self.encode_video(video, **TILE).to(dtype=self.torch_dtype, device=self.device)
        with np.load(entry["mask"]) as z:
            mask = latent_mask(z[z.files[0]][:grid.num_video_frames], grid.height, grid.width).to(self.device)
        if mask.shape[2:] != guide.shape[2:]:
            raise ValueError(f"guide mask {tuple(mask.shape)} does not match the guide latent {tuple(guide.shape)}")
        self.scheduler._ttm = {"guide": guide, "mask": mask, "noise": None, "tweak": tweak, "tstrong": tstrong,
                               "masked_start": masked_start}
        try:
            with torch.no_grad():
                return base.__call__(self, *args, **kwargs)
        finally:
            self.scheduler._ttm = None

    pipe.__class__ = type(f"TTM{base.__name__}", (base,), {"__call__": call})


def load_pipeline(cfg: dict):
    import importlib

    t = (cfg.get("model") or {}).get("ttm") or {}
    base = t.get("base_loader")
    if base:
        module, _, attr = base.partition(":")
        pipe, info = getattr(importlib.import_module(module), attr)(cfg)
    else:
        from vmem.models.recammaster import _load_recammaster

        pipe, info = _load_recammaster(cfg)
    with open(t["registry"]) as fh:
        registry = json.load(fh)
    masked_start = bool(t.get("masked_start", False))
    install(pipe, registry, int(t["tweak_index"]), int(t["tstrong_index"]), cfg, masked_start)
    info = dict(info, ttm={"tweak_index": int(t["tweak_index"]), "tstrong_index": int(t["tstrong_index"]),
                           "masked_start": masked_start, "guides": len(registry)})
    return pipe, info
