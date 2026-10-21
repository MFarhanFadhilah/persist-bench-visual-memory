"""A weightless stand-in for ReCamMaster, so the pipeline can be rehearsed on a CPU.

Select it in a config instead of the real loader::

    model:
      loader: vmem.models.tiny_recammaster:load_pipeline
      layers: 30          # keep the real block count so block indices mean the same thing

:class:`TinyPipeline` is a few thousand parameters that keep the *shape* of upstream's denoising
loop (ReCamMaster @ fcf98bc):

* ``dit.blocks[0..29]`` with ReCamMaster's branch structure,
  ``x + gate * projector(self_attn(modulate(x) + cam_encoder(cam)))``, and the same
  ``forward(x, context, cam_emb, t_mod, freqs)`` signature, so every ablation in
  :mod:`vmem.models.ablation` patches modules that are really called;
* one module for the attention kernel, ``self_attn.attn(q, k, v)``, with ``norm_q``/``norm_k``,
  ``q``/``k``/``v`` projections and ``num_heads``, so attention logging and the source-scaled
  kernel run against the same seams as the real model;
* the joint ``[target | source]`` latent sequence, so token arithmetic is exercised;
* ``progress_bar_cmd(timesteps)`` around the loop and one ``scheduler.step(v, t, x_t)`` per step
  after both CFG passes, as rectified flow, so the manager's step and CFG-branch bookkeeping and
  the Tweedie estimate (``x_t - sigma * v``) are the real ones;
* frames decoded *from the final latents*, so an ablation changes the output and
  :mod:`vmem.analysis.run_diff` measures something. Deterministic given the seed.

What it therefore exercises, with no GPU and no weights: configs reaching the model, every ablation
mode, hook attachment and removal, step/branch bookkeeping, Tweedie recording and the x0 trace,
``logs.npz`` and ``meta.json``, the manifest, the sweep expansion, the disk pre-flight, run-diff and
the block ranking.

What it cannot tell you: anything about the real model. Its blocks are random, so *which* block
ranks first here is meaningless, and it says nothing about VRAM, speed, or whether ReCamMaster's
real attention carries memory. It answers "does the machinery run and record correctly", not "is the
result true".
"""
from __future__ import annotations

from typing import Any

import numpy as np

LATENT_HEIGHT, LATENT_WIDTH = 6, 10  # a small stand-in for the real 60 x 104 latent grid
DIM = 16
HEADS = 2
CAMERA_DIM = 12


def _torch():
    import torch

    return torch


def _rope_apply(x, freqs, num_heads):
    """The stand-in's RoPE: the identity. Attention logging re-applies whatever the pipeline
    provides (``vmem.models.seams.rope_apply``), so this keeps the call signature without
    pretending to be ReCamMaster's rotary embedding."""
    return x


def _modules():
    torch = _torch()

    class SelfAttention(torch.nn.Module):
        """``attn(q, k, v)`` is the one module every self-attention goes through, as upstream."""

        class Kernel(torch.nn.Module):
            def forward(self, q, k, v):
                # q, k and v are reshaped by their *own* sequence length, as upstream's kernels are:
                # mask_source_attention calls this with fewer queries than keys.
                def heads(t):
                    b, s, nd = t.shape
                    return t.view(b, s, HEADS, nd // HEADS).transpose(1, 2)

                b, s, nd = q.shape
                out = torch.nn.functional.scaled_dot_product_attention(heads(q), heads(k), heads(v))
                return out.transpose(1, 2).reshape(b, s, nd)

        def __init__(self):
            super().__init__()
            self.num_heads = HEADS
            self.head_dim = DIM // HEADS
            self.attn = self.Kernel()
            self.q = torch.nn.Linear(DIM, DIM)
            self.k = torch.nn.Linear(DIM, DIM)
            self.v = torch.nn.Linear(DIM, DIM)
            self.norm_q = torch.nn.Identity()
            self.norm_k = torch.nn.Identity()

        def forward(self, x, freqs=None):
            return self.attn(self.q(x), self.k(x), self.v(x))

    class Block(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.self_attn = SelfAttention()
            self.cam_encoder = torch.nn.Linear(CAMERA_DIM, DIM)
            self.projector = torch.nn.Linear(DIM, DIM)
            self.norm1 = torch.nn.LayerNorm(DIM)
            self.ffn = torch.nn.Linear(DIM, DIM)
            self.gate = 0.5

        def forward(self, x, context, cam_emb, t_mod, freqs):
            inner = self.norm1(x)
            if cam_emb is not None:
                inner = inner + self.cam_encoder(cam_emb)
            x = x + self.gate * self.projector(self.self_attn(inner, freqs))
            return x + torch.tanh(self.ffn(x))  # stands in for cross-attention and the MLP

    class Dit(torch.nn.Module):
        def __init__(self, layers):
            super().__init__()
            self.blocks = torch.nn.ModuleList([Block() for _ in range(layers)])

    return Dit


class TinyScheduler:
    """Rectified flow, as diffsynth's FlowMatchScheduler: ``x + v * (sigma_next - sigma)``."""

    def __init__(self, steps: int = 50):
        self.set_timesteps(steps)

    def set_timesteps(self, steps: int, **_: Any) -> None:
        """Reconfigured in place, never replaced: the hook manager wraps this very object's
        ``step`` before generation, so the reference has to stay valid."""
        torch = _torch()
        self.sigmas = torch.linspace(1.0, 0.0, steps + 1)[:steps]
        self.timesteps = self.sigmas * 1000.0

    def step(self, model_output, timestep, sample, **_: Any):
        torch = _torch()
        index = int(torch.argmin((self.timesteps - torch.as_tensor(timestep)).abs()))
        sigma_next = 0.0 if index + 1 >= len(self.sigmas) else float(self.sigmas[index + 1])
        return sample + model_output * (sigma_next - float(self.sigmas[index]))


class TinyPipeline:
    """Upstream's loop at 1/100 scale: two CFG passes per step through every block, then one
    ``scheduler.step``, then frames decoded from the target latents."""

    rope_apply = staticmethod(_rope_apply)

    def __init__(self, layers: int = 30, device: str = "cpu", weight_seed: int = 0):
        torch = _torch()
        # The blocks are random, but they must be the *same* random every time: the block ranking a
        # rehearsal prints has to be reproducible across processes, or it cannot be used to check
        # that the ranking code works. A fixed seed here is what makes that true.
        torch.manual_seed(int(weight_seed))
        self.dit = _modules()(layers)
        self.dit.eval()
        self.device, self.torch_dtype = device, torch.float32
        self.scheduler = TinyScheduler()
        self.loaded: list[list[str]] = []
        self._shape: dict | None = None   # clip geometry of the last generation, for tensor2video

    # -- what the pipeline protocol needs ---------------------------------------------------------
    def load_models_to_device(self, names):
        self.loaded.append(list(names))

    def __call__(
        self,
        *,
        prompt,
        negative_prompt=None,
        source_video,
        target_camera,
        cfg_scale=5.0,
        num_inference_steps=50,
        seed=0,
        progress_bar_cmd=None,
        height=480,
        width=832,
        num_frames=81,
        **settings,
    ):
        torch = _torch()
        # source_video is [1, C, T, H, W] in [-1, 1] (vmem.data.inputs.load_source_video).
        latent_frames = (num_frames - 1) // 4 + 1
        tokens = LATENT_HEIGHT * LATENT_WIDTH
        generator = torch.Generator().manual_seed(int(seed))
        self.scheduler.set_timesteps(num_inference_steps)
        shape = (1, latent_frames * tokens, DIM)
        latents = torch.randn(shape, generator=generator)
        source = torch.randn(shape, generator=generator)  # the clean source half of the sequence
        cam = self._camera(target_camera, latents.shape[1] + source.shape[1])
        self._shape = {"latent_frames": latent_frames, "num_frames": num_frames,
                       "height": height, "width": width}
        steps = self.scheduler.timesteps[:num_inference_steps]
        loop = progress_bar_cmd(steps) if progress_bar_cmd is not None else steps

        with torch.no_grad():
            for timestep in loop:
                passes = []
                contexts = (self._context(1.0),) if cfg_scale == 1 else (self._context(1.0), self._context(-1.0))
                for context in contexts:
                    joint = torch.cat([latents, source], dim=1)  # [target | source], as upstream
                    freqs = torch.zeros(joint.shape[1], 1)
                    for block in self.dit.blocks:
                        joint = block(joint, context, cam, timestep, freqs)
                    passes.append(joint[:, : latents.shape[1]])
                velocity = passes[0] if len(passes) == 1 else passes[1] + cfg_scale * (passes[0] - passes[1])
                latents = self.scheduler.step(velocity, timestep, latents)

        self.load_models_to_device(["vae"])
        return self._decode(latents, **self._shape)

    def decode_video(self, latents, **_: Any):
        """The VAE seam ``vmem.models.recammaster.decode_latents`` uses for the Tweedie videos.
        Upstream returns a batch and the caller takes element 0, so this does the same."""
        return [latents]

    def tensor2video(self, latents):
        """Latents of one clip -> PIL frames, through the same decoder ``__call__`` uses."""
        if self._shape is None:
            raise RuntimeError("the stand-in has not generated anything yet, so it cannot decode")
        flat = latents.reshape(1, -1, DIM)
        return self._decode(flat, **self._shape)

    # -- internals --------------------------------------------------------------------------------
    @staticmethod
    def _camera(target_camera, num_tokens):
        """One pose broadcast over the joint sequence; the real model has one per latent frame."""
        torch = _torch()
        if hasattr(target_camera, "detach"):
            cam = target_camera.detach().to(torch.float32)
        else:
            cam = torch.as_tensor(np.asarray(target_camera, dtype=np.float32))
        cam = cam.reshape(-1, CAMERA_DIM)[:1]
        return cam.unsqueeze(0).expand(1, num_tokens, CAMERA_DIM).contiguous()

    @staticmethod
    def _context(sign: float):
        torch = _torch()
        return torch.full((1, 1, DIM), sign)

    @staticmethod
    def _decode(latents, *, latent_frames: int, num_frames: int, height: int, width: int) -> list:
        """One frame per video frame, its pixels driven by the latents, so an ablation shows."""
        from PIL import Image

        per_frame = latents.reshape(1, latent_frames, LATENT_HEIGHT * LATENT_WIDTH, DIM).mean(-1)
        grid = per_frame.reshape(latent_frames, LATENT_HEIGHT, LATENT_WIDTH)
        grid = (grid - grid.min()) / (grid.max() - grid.min() + 1e-8)
        out = []
        for index in range(num_frames):
            tile = grid[min(index // 4, latent_frames - 1)]
            image = Image.fromarray((tile.numpy() * 255).astype(np.uint8), mode="L")
            out.append(image.resize((width, height), Image.NEAREST).convert("RGB"))
        return out


def load_pipeline(cfg: dict):
    """The ``load_pipeline`` contract of :mod:`vmem.models.recammaster`, with no weights."""
    model = cfg.get("model") or {}
    layers = int(model.get("layers", 30))
    pipe = TinyPipeline(layers=layers, device="cpu", weight_seed=int(model.get("weight_seed", 0)))
    info = {
        "load_minutes": 0.0,
        "num_blocks": layers,
        "dim": DIM,
        "num_heads": HEADS,
        "attention_backend": "torch_sdpa",
        "weights": "none: vmem.models.tiny_recammaster.TinyPipeline (CPU rehearsal)",
        "weight_seed": int(model.get("weight_seed", 0)),
    }
    return pipe, info
