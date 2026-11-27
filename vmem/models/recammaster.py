"""Thin wrapper around ReCamMaster's pipeline (loading + one generation).

Loading mirrors inference_recammaster.py steps 1-3 at commit fcf98bc. Load
once per process (5-9 min from the volume) and generate every clip of an
experiment in the same process.
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

from vmem.data.tokens import (
    TokenGrid,
    boost_queries,
    grid_query_tokens,
    knockout_keys,
    latent_frames_from_video_frames,
    map_tokens,
    mask_to_token_grid,
    oracle_queries,
    parse_frame_ranges,
    sample_group_queries,
    select_query_tokens,
    source_object_key_mask,
    token_groups,
)
from vmem.models import attention_groups, attention_maps
from vmem.models.hooks import EarlyStop, HookManager, TokenInfo

# Default negative prompt from inference_recammaster.py (Wan's standard one).
DEFAULT_NEGATIVE_PROMPT = (
    "色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，"
    "JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，"
    "手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走"
)


def grid_from_cfg(cfg: dict) -> TokenGrid:
    s = cfg["sampling"]
    return TokenGrid(num_video_frames=s["num_frames"], height=s["height"], width=s["width"])


def load_pipeline(cfg: dict):
    """Load ReCamMaster, or whatever ``model.loader`` names instead.

    ``model.loader`` is ``"<module>:<function>"`` and must have this same signature, returning
    ``(pipe, info)``. It exists so the weightless stand-in
    (``vmem.models.tiny_recammaster:load_pipeline``) can be put in the model's place and the rest of
    the run - hooks, ablations, manifests, outputs - stays this code.
    """
    loader = (cfg.get("model") or {}).get("loader")
    if loader:
        import importlib

        module_name, _, attribute = loader.partition(":")
        if not attribute:
            raise ValueError(f"model.loader must be '<module>:<function>', got {loader!r}")
        return getattr(importlib.import_module(module_name), attribute)(cfg)
    return _load_recammaster(cfg)


def _load_recammaster(cfg: dict):
    paths, m = cfg["paths"], cfg["model"]
    repo = paths["recammaster_repo"]
    if repo not in sys.path:
        sys.path.insert(0, repo)
    from diffsynth import ModelManager, WanVideoReCamMasterPipeline

    dtype = getattr(torch, m.get("dtype", "bfloat16"))
    wan = Path(paths["models_root"]) / m["wan_dir"]
    t0 = time.time()
    mm = ModelManager(torch_dtype=dtype, device="cpu")
    mm.load_models([
        str(wan / "diffusion_pytorch_model.safetensors"),
        str(wan / "models_t5_umt5-xxl-enc-bf16.pth"),
        str(wan / "Wan2.1_VAE.pth"),
    ])
    pipe = WanVideoReCamMasterPipeline.from_model_manager(mm, device="cuda")

    dim = pipe.dit.blocks[0].self_attn.q.weight.shape[0]
    for block in pipe.dit.blocks:
        block.cam_encoder = torch.nn.Linear(12, dim)
        block.projector = torch.nn.Linear(dim, dim)
        block.cam_encoder.weight.data.zero_()
        block.cam_encoder.bias.data.zero_()
        block.projector.weight = torch.nn.Parameter(torch.eye(dim))
        block.projector.bias = torch.nn.Parameter(torch.zeros(dim))

    state_dict = torch.load(Path(paths["models_root"]) / m["ckpt"], map_location="cpu")
    pipe.dit.load_state_dict(state_dict, strict=True)
    pipe.to("cuda")
    pipe.to(dtype=dtype)
    load_min = (time.time() - t0) / 60
    info = {
        "load_minutes": round(load_min, 2),
        "num_blocks": len(pipe.dit.blocks),
        "dim": dim,
        "num_heads": pipe.dit.blocks[0].self_attn.num_heads,
        "attention_backend": attention_backend(),
    }
    return pipe, info


def attention_backend() -> str:
    try:
        import diffsynth.models.wan_video_dit as w
        for name in ("FLASH_ATTN_3_AVAILABLE", "FLASH_ATTN_2_AVAILABLE", "SAGE_ATTN_AVAILABLE"):
            if getattr(w, name, False):
                return name.replace("_AVAILABLE", "").lower()
    except Exception:
        pass
    return "torch_sdpa"


def inject_paths(case, inject_cfg: dict) -> tuple[str, str]:
    """hooks.inject.video and .mask are file names in the case's own media folder (next to its source video)."""
    folder = os.path.dirname(case.source_video)
    for key in ("video", "mask"):
        if not inject_cfg.get(key):
            raise ValueError(f"hooks.inject needs {key}: a file name in the case's media folder")
    return os.path.join(folder, inject_cfg["video"]), os.path.join(folder, inject_cfg["mask"])


def inject_target(case, inject_cfg: dict, grid: TokenGrid) -> dict:
    """hooks.inject's target for this case: the video as the pipeline reads a source video, and its known-pixel mask
    (an npz with "known", (T, H, W) bool at the model's frame size). Built from the INPUT only (the case's source
    video, its camera and the requested camera: vmem.data.reproject), so AGENTS.md rule 12 holds."""
    from vmem.data.inputs import load_source_video

    vpath, mpath = inject_paths(case, inject_cfg)
    known = np.load(mpath)["known"].astype(bool)
    want = (grid.num_video_frames, grid.height, grid.width)
    if known.shape != want:
        raise ValueError(f"{mpath}: known mask {known.shape}, the clip needs {want}")
    import hashlib

    sha = {k: hashlib.sha256(Path(f).read_bytes()).hexdigest()[:16] for k, f in (("video", vpath), ("mask", mpath))}
    return {"video": load_source_video(vpath, grid)[None], "known": known, "sha256": sha}


def build_token_info(case, cfg: dict, grid: TokenGrid) -> TokenInfo | None:
    """Query/object token sets for this case, or None if no hook needs them."""
    from vmem.data.inputs import load_mask

    hooks = cfg.get("hooks") or {}
    alog = hooks.get("attention_log") or {}
    abl = hooks.get("ablation") or {}
    amaps = hooks.get("attention_maps") or {}
    agroups = hooks.get("attention_groups") or {}
    knockout = abl.get("mode") in ("mask_object_attention", "boost_key_attention")
    swap = abl.get("mode") == "swap_camera"
    grid_logs = bool(hooks.get("correspondence") or hooks.get("token_states"))   # E3O: they need the token grid
    inject_cfg = hooks.get("inject") or {}
    if (not alog and not abl.get("token_mask") and not knockout and not amaps and not agroups and not swap
            and not grid_logs and not inject_cfg):
        return None
    inject = inject_target(case, inject_cfg, grid) if inject_cfg else None
    swap_camera = None
    if swap:
        # The other camera is the case's own requested camera with its translations rescaled: an input of the
        # model, never the reference view (AGENTS.md rule 12). Built by the same function as the run's camera.
        sc = abl.get("camera_translation_scale")
        if isinstance(sc, bool) or not isinstance(sc, (int, float)) or not sc > 0:
            raise ValueError(f"{case.uid}: swap_camera needs ablation.camera_translation_scale > 0")
        if float(sc) == float((cfg.get("sampling") or {}).get("camera_translation_scale", 1.0)):
            raise ValueError(f"{case.uid}: swap_camera at the run's own camera_translation_scale ({sc}) would "
                             "silently be a baseline run")
        swap_camera = case_camera(case, cfg, grid, float(sc))
    hidden_lat = latent_frames_from_video_frames(parse_frame_ranges(case.hidden_frames), grid)
    q_frames = hidden_lat if (alog.get("query_frames") == "hidden" and hidden_lat) else None

    ref = load_mask(case.reference_mask, grid)
    if ref is not None:
        qidx, qfr = select_query_tokens(mask_to_token_grid(ref, grid), grid, q_frames,
                                        max_tokens=int(alog.get("max_query_tokens", 64)),
                                        seed=int(alog.get("query_seed", 0)))
        qsrc = "reference_mask"
    else:
        qidx, qfr = grid_query_tokens(grid, q_frames, stride=int(alog.get("grid_stride", 8)))
        qsrc = "grid"
    src = load_mask(case.source_mask, grid)
    src_obj = source_object_key_mask(mask_to_token_grid(src, grid), grid) if src is not None else None

    abl_tokens = abl_keys = None
    if abl.get("token_mask") == "hidden_target" or knockout:
        abl_tokens = np.concatenate([np.arange(k * grid.per_frame, (k + 1) * grid.per_frame)
                                     for k in hidden_lat]) if hidden_lat else None
    if knockout:
        # Ablations may use the input view only (AGENTS.md rule 12): the hidden frames (input-view visibility)
        # pick the queries, the input mask picks the keys. Never the reference mask.
        if abl_tokens is None:
            raise ValueError(f"{case.uid}: mask_object_attention needs hidden_frames")
        if src is None:
            raise ValueError(f"{case.uid}: mask_object_attention needs the input mask (source_mask)")
        abl_keys = knockout_keys(mask_to_token_grid(src, grid), grid, kind=abl.get("keys", "input_object"),
                                 seed=int(abl.get("seed", 0)))
    boost_tokens = boost_queries(mask_to_token_grid(src, grid), grid) if (
        abl.get("mode") == "boost_key_attention" and src is not None) else None
    # ORACLE (AGENTS.md rule 12 exception, refused unless the config says so): queries from the REFERENCE mask
    oracle_tokens = None
    if abl.get("mode") == "boost_key_attention" and abl.get("queries") == "reference_footprint":
        if abl.get("oracle") is not True:
            raise ValueError(f"{case.uid}: ablation.queries reference_footprint uses the reference mask, which "
                             "AGENTS.md rule 12 forbids for an ablation; set oracle: true to run it as a labelled "
                             "oracle")
        if ref is None:
            raise ValueError(f"{case.uid}: queries reference_footprint needs the case's reference mask")
        oracle_tokens = oracle_queries(mask_to_token_grid(ref, grid), grid)

    # Attention maps: object tokens where the object is in each video - the reference mask on the
    # generated side (logging only observes, so rule 12 allows it), the input mask on the input side -
    # plus background tokens away from it. No mask, or an empty one: grid tokens.
    chosen = None
    if amaps:
        s = attention_maps.settings(amaps)
        n_obj, n_bg, seed = s["tokens"]["object"], s["tokens"]["background"], s["tokens"]["seed"]
        # tokens.frames: hidden puts every generated-side token in the frames where the object is out
        # of the input's view; the input side always samples where the object is.
        gen_frames = None
        if s["tokens"]["frames"] == "hidden":
            if not hidden_lat:
                raise ValueError(f"{case.uid}: attention_maps.tokens.frames is 'hidden' but the case "
                                 "has no hidden_frames")
            gen_frames = hidden_lat
        objects = {"generated_to_input": (mask_to_token_grid(ref, grid) if ref is not None else None, False,
                                          gen_frames),
                   "input_to_generated": (mask_to_token_grid(src, grid) if src is not None else None, True, None)}
        chosen = {d: map_tokens(objects[d][0], grid, n_obj, n_bg, seed=seed, source=objects[d][1],
                                frames=objects[d][2])
                  for d in s["directions"]}
    # Group-level attention: every token's group (object / near / background per frame of each video,
    # from the same two masks) and the sampled query tokens.
    groups = queries = None
    if agroups:
        s = attention_groups.settings(agroups)
        groups = token_groups(mask_to_token_grid(ref, grid) if ref is not None else None,
                              mask_to_token_grid(src, grid) if src is not None else None,
                              grid, near_radius=s["near_radius"])
        queries = sample_group_queries(groups, s["max_queries_per_group"], seed=s["seed"])
    return TokenInfo(num_frames=grid.f, per_frame=grid.per_frame, query_idx=qidx, query_frame=qfr,
                     source_object=src_obj, ablation_tokens=abl_tokens, ablation_keys=abl_keys,
                     boost_tokens=boost_tokens, oracle_tokens=oracle_tokens, query_source=qsrc,
                     height=grid.h, width=grid.w, map_tokens=chosen,
                     groups=groups, group_queries=queries, hidden_latent=hidden_lat, swap_camera=swap_camera,
                     inject=inject)


def case_camera(case, cfg: dict, grid: TokenGrid, translation_scale: float) -> torch.Tensor:
    """The camera the pipeline is given for ``case``, ``(1, 21, 12)`` bfloat16: its requested trajectory relative to
    ``camera_reference``'s first pose (or its own), translations times ``translation_scale``, then shifted by
    ``sampling.camera_offset`` if set, or with no translation at all under ``sampling.camera_rotation_only``. One
    function for the run's camera and swap_camera's other camera, so the two differ only in the factor."""
    from vmem.data.inputs import load_camera

    return load_camera(case.camera, cfg["paths"]["recammaster_repo"], grid,
                       reference=getattr(case, "camera_reference", None),
                       translation_scale=float(translation_scale),
                       offset=(cfg.get("sampling") or {}).get("camera_offset"),
                       rotation_only=bool((cfg.get("sampling") or {}).get("camera_rotation_only", False))
                       )[None].to(torch.bfloat16)


def generate(pipe, case, cfg: dict, hooks: HookManager | None):
    """Run one clip. Returns (frames as list[PIL.Image], early_stop_step or None)."""
    from vmem.data.inputs import load_source_video

    s = cfg["sampling"]
    grid = grid_from_cfg(cfg)
    video = load_source_video(case.source_video, grid)[None]          # (1, C, T, H, W)
    camera = case_camera(case, cfg, grid, float(s.get("camera_translation_scale", 1.0)))
    neg = s.get("negative_prompt", "default")
    neg = DEFAULT_NEGATIVE_PROMPT if neg == "default" else neg
    torch.manual_seed(int(s["seed"]))
    kwargs = dict(
        prompt=[case.prompt], negative_prompt=neg, source_video=video, target_camera=camera,
        cfg_scale=float(s["cfg_scale"]), num_inference_steps=int(s["steps"]),
        sigma_shift=float(s.get("sigma_shift", 5.0)), seed=int(s["seed"]), tiled=bool(s.get("tiled", True)),
        height=int(s["height"]), width=int(s["width"]), num_frames=int(s["num_frames"]),
    )
    if hooks is not None:
        kwargs["progress_bar_cmd"] = hooks.progress
    try:
        return pipe(**kwargs), None
    except EarlyStop as e:
        return decode_latents(pipe, e.x0, cfg), e.step


def decode_latents(pipe, latents: torch.Tensor, cfg: dict):
    s = cfg["sampling"]
    lat = latents.to(device=pipe.device, dtype=pipe.torch_dtype)
    if lat.dim() == 4:
        lat = lat[None]
    frames = pipe.decode_video(lat, tiled=bool(s.get("tiled", True)), tile_size=(30, 52), tile_stride=(15, 26))
    return pipe.tensor2video(frames[0])


def save_video(frames, path: str | os.PathLike, cfg: dict):
    """Write a clip with ReCamMaster's own writer, so a pod writes exactly what upstream writes.

    Upstream's ``save_video`` is a thin wrapper over ``imageio.get_writer(fps=, quality=)``
    (``diffsynth/data/video.py``), so when ``diffsynth`` is not installed - a laptop rehearsal with
    the weightless stand-in - we call imageio with the same two arguments. The fallback says so
    once, because a clip written without the model's own stack is a rehearsal artefact and must
    never be mistaken for a result.
    """
    s = cfg["sampling"]
    fps, quality = int(s.get("fps", 30)), int(s.get("quality", 5))
    try:
        from diffsynth import save_video as _save
    except ImportError:
        import imageio.v2 as imageio
        import numpy as np

        if not getattr(save_video, "_warned", False):
            print("note: diffsynth is not installed; writing clips with imageio directly "
                  "(a rehearsal, not a result)")
            save_video._warned = True
        writer = imageio.get_writer(str(path), fps=fps, quality=quality)
        try:
            for frame in frames:
                writer.append_data(np.asarray(frame))
        finally:
            writer.close()
        return
    _save(frames, str(path), fps=fps, quality=quality)
