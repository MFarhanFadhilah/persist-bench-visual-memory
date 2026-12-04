"""The named places inside ReCamMaster that an ablation or a trace attaches to.

Never edit ReCamMaster's files. Every ablation in :mod:`vmem.models.ablation` and the x0 trace in
:mod:`vmem.models.x0` reach the model only through the accessors below, so when upstream moves a
module there is exactly one file to fix. Verified against ReCamMaster @ fcf98bc; the pipeline is
``diffsynth/pipelines/wan_video_recammaster.py`` (PIPE) and the block is
``diffsynth/models/wan_video_dit.py``.

The block runs::

    x = x + gate_msa * projector(self_attn(modulate(norm1(x)) + cam_encoder(cam)), freqs)

so three facts fix the seams below (steps 5c-5e of ``docs/ablation_plan.md``):

* the camera reaches the block *only* through the attention input (``cam_encoder``);
* every self-attention goes through one module, ``block.self_attn.attn(q, k, v)``, called after
  RMSNorm and RoPE with ``[b, s, heads*head_dim]`` tensors, whatever attention backend is
  installed (FlashAttention, SageAttention or SDPA);
* the whole branch's contribution to the residual stream is exactly the term added in 5e, which
  passes through ``projector``.

``pipe.dit.forward`` never runs: the denoising loop calls the module-level function
``model_fn_wan_video``, which calls ``dit.blocks[i]`` directly (PIPE:353-399). That is why
:func:`instrument_denoising` patches the *module attribute* rather than a method on the pipeline.
"""
from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

NUM_BLOCKS = 30  # DiT blocks of the 1.3B model, confirmed from the code 15 Oct
NUM_HEADS = 12   # self-attention heads per block (wan_video_dit.py, 1.3B config: dim 1536), 22 Oct
MODEL_DIM = 1536  # width of the residual stream (same config)


def dit_blocks(pipe: Any) -> list:
    """The transformer blocks, in execution order (``pipe.dit.blocks``)."""
    return list(pipe.dit.blocks)


def attention_kernel_owner(block: Any) -> tuple[Any, str]:
    """(module, attribute) holding the self-attention kernel of a block, for reversible patching."""
    return block.self_attn, "attn"


def attention_kernel(block: Any) -> Any:
    return block.self_attn.attn


def attention_heads(block: Any) -> int:
    return block.self_attn.num_heads


def camera_encoder_owner(block: Any) -> tuple[Any, str]:
    """(module, attribute) of the per-block camera embedding ``Linear(12, dim)`` ReCamMaster adds."""
    return block, "cam_encoder"


def self_attention_owner(block: Any) -> tuple[Any, str]:
    """(module, attribute) of the block's self-attention module (q/k/v, RoPE, kernel, ``o``)."""
    return block, "self_attn"


def projector_owner(block: Any) -> tuple[Any, str]:
    """(module, attribute) of ReCamMaster's per-block ``projector`` ``Linear(dim, dim)``: the whole
    self-attention branch reaches the residual stream only through it (times the gate)."""
    return block, "projector"


def attention_gate(block: Any, args: tuple) -> Any:
    """The gate the self-attention branch is multiplied by in this call of ``block``: ``gate_msa`` of the
    block's adaptive modulation, ``(modulation + t_mod).chunk(6, dim=1)[2]`` (DiTBlock.forward), shape
    ``[b, 1, dim]``; a stand-in without ``modulation`` has a fixed ``gate``. ``args`` are the block's
    positional forward arguments ``(x, context, cam_emb, t_mod, freqs)``, as a forward pre-hook sees them."""
    modulation = getattr(block, "modulation", None)
    if modulation is None:
        return block.gate
    t_mod = args[3]
    return (modulation.to(dtype=t_mod.dtype, device=t_mod.device) + t_mod).chunk(6, dim=1)[2]


def residual_width(block: Any) -> int:
    """Width of the residual stream a block adds to (1536 for the 1.3B model)."""
    return block.projector.out_features


def attention_write_matrix(block: Any) -> Any:
    """``projector.weight @ o.weight``: the linear map from the attention kernel's output (heads
    concatenated, ``[.., heads * head_dim]``) to what the branch adds to the residual stream, before the
    gate and biases. Head ``h``'s slice of columns is that head's write. A stand-in without ``o`` has an
    identity output projection."""
    attn = block.self_attn
    weight = block.projector.weight
    o = getattr(attn, "o", None)
    return weight if o is None else weight @ o.weight.to(weight.dtype)


def rope_apply(pipe: Any = None) -> Any:
    """ReCamMaster's own rotary embedding, as attention logging has to re-apply it to q and k.

    A pipeline may carry its own ``rope_apply`` attribute; the weightless stand-in
    (:mod:`vmem.models.tiny_recammaster`) does, so attention logging can be exercised without
    ``diffsynth`` installed. Otherwise this is upstream's.
    """
    own = getattr(pipe, "rope_apply", None)
    if own is not None:
        return own
    from diffsynth.models.wan_video_dit import rope_apply as upstream

    return upstream


def scheduler_step_owner(pipe: Any) -> tuple[Any, str]:
    """(object, attribute) of the scheduler step the pipeline calls once per denoising step, after
    classifier-free guidance is combined: ``pipe.scheduler.step(model_output, timestep, latents)``
    (PIPE:288)."""
    return pipe.scheduler, "step"


def scheduler_sigma(scheduler: Any, timestep: Any) -> float:
    """The sigma the scheduler associates with ``timestep``, found as ``FlowMatchScheduler.step``
    does (its own nearest-timestep lookup, ``diffsynth/schedulers/flow_match.py``)."""
    import torch

    value = torch.as_tensor(timestep).detach().cpu().reshape(-1)[0].float()
    index = int(torch.argmin((scheduler.timesteps.float() - value).abs()))
    return float(scheduler.sigmas[index])


def scheduler_next_sigma(scheduler: Any, timestep: Any) -> float:
    """The sigma ``FlowMatchScheduler.step`` steps to from ``timestep``: the next one in its list, or at the last
    step 0 (1 for inverse or reversed schedules), as ``diffsynth/schedulers/flow_match.py`` ``step`` does."""
    import torch

    value = torch.as_tensor(timestep).detach().cpu().reshape(-1)[0].float()
    index = int(torch.argmin((scheduler.timesteps.float() - value).abs()))
    if index + 1 >= len(scheduler.timesteps):
        return 1.0 if (getattr(scheduler, "inverse_timesteps", False) or getattr(scheduler, "reverse_sigmas", False)) \
            else 0.0
    return float(scheduler.sigmas[index + 1])


VAE_TEMPORAL, VAE_SPATIAL = 4, 8      # Wan's VAE: latent frame 0 = video frame 0, then 4 frames per latent; 8 x 8 px


def encode_video(pipe: Any, video: Any, tiled: bool = True) -> Any:
    """Latents of a (1, C, T, H, W) video in [-1, 1] by the pipeline's own VAE, with the tiling the pipeline uses for
    the source video (PIPE:247, its defaults tile_size (30, 52), tile_stride (15, 26))."""
    pipe.load_models_to_device(["vae"])
    video = video.to(dtype=pipe.torch_dtype, device=pipe.device)
    return pipe.encode_video(video, tiled=tiled, tile_size=(30, 52), tile_stride=(15, 26)).to(
        dtype=pipe.torch_dtype, device=pipe.device)


def latent_known_mask(known: Any, latent_shape: tuple) -> Any:
    """(T, H, W) bool pixel mask -> a (1, 1, F, H/8, W/8) bool mask over the VAE latents: a latent cell is known only
    if every pixel it encodes is (latent frame 0 = video frame 0; latent frame j >= 1 = video frames 4j-3 .. 4j)."""
    import numpy as np
    import torch

    known = np.asarray(known, bool)
    T, H, W = known.shape
    F, h, w = int(latent_shape[2]), int(latent_shape[3]), int(latent_shape[4])
    if T != 1 + VAE_TEMPORAL * (F - 1) or H != VAE_SPATIAL * h or W != VAE_SPATIAL * w:
        raise ValueError(f"a {known.shape} pixel mask does not match latents {tuple(latent_shape)}")
    cells = known.reshape(T, h, VAE_SPATIAL, w, VAE_SPATIAL).all(axis=(2, 4))      # (T, h, w)
    out = np.empty((F, h, w), bool)
    out[0] = cells[0]
    out[1:] = cells[1:].reshape(F - 1, VAE_TEMPORAL, h, w).all(axis=1)
    return torch.as_tensor(out)[None, None]


def x0_estimate(scheduler: Any, model_output: Any, timestep: Any, sample: Any) -> Any:
    """Clean-latent (Tweedie) estimate ``x0_hat = x_t - sigma_t * v_hat``, for the scheduler's
    convention ``x_t = (1 - sigma) x0 + sigma * noise`` with ``v_hat ~ noise - x0``
    (``FlowMatchScheduler.add_noise``; ``return_to_timestep`` inverts the same formula)."""
    return sample - scheduler_sigma(scheduler, timestep) * model_output


@contextmanager
def instrument_denoising(
    pipe: Any,
    *,
    wrap_forward: Any = None,
    wrap_step: Any = None,
    pipeline_module: Any = None,
) -> Iterator[None]:
    """Wrap the two calls of the denoising loop (PIPE:275-288) for one generation, then restore them.

    * ``wrap_forward(fn) -> fn'`` replaces ``model_fn_wan_video``, the module-level function the loop
      calls once per CFG pass (PIPE:280 conditional, then PIPE:282 unconditional). The loop looks it
      up in the module at call time, so patching the module attribute reaches it.
    * ``wrap_step(fn) -> fn'`` replaces ``pipe.scheduler.step``, called once per step with the
      CFG-combined prediction (PIPE:288).

    Wrappers nest: each call saves what it replaced and puts exactly that back. ``pipeline_module``
    is for tests; by default it is ``diffsynth.pipelines.wan_video_recammaster``.
    """
    module = pipeline_module
    if wrap_forward is not None and module is None:
        from diffsynth.pipelines import wan_video_recammaster as module
    scheduler = pipe.scheduler
    original_forward = module.model_fn_wan_video if wrap_forward is not None else None
    had_step = "step" in vars(scheduler)
    previous_step = vars(scheduler).get("step")
    try:
        if wrap_forward is not None:
            module.model_fn_wan_video = wrap_forward(original_forward)
        if wrap_step is not None:
            scheduler.step = wrap_step(scheduler.step)
        yield
    finally:
        if wrap_forward is not None:
            module.model_fn_wan_video = original_forward
        if wrap_step is not None:
            if had_step:
                scheduler.step = previous_step
            else:
                vars(scheduler).pop("step", None)
