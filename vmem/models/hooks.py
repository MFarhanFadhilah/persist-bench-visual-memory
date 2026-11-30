"""Hook manager: ablation, attention logging and Tweedie estimates.

Never edit ReCamMaster's files. Everything here attaches to a loaded
pipeline through PyTorch hooks or by wrapping methods on the pipeline
*instance*, and ``remove()`` restores it exactly.

How the pieces attach (ReCamMaster @ fcf98bc):

* Step index: the denoising loop is
  ``for progress_id, timestep in enumerate(progress_bar_cmd(scheduler.timesteps))``.
  We pass ``progress_bar_cmd=hooks.progress`` so we know the step before
  each model call. No monkeypatching needed.
* CFG branch: each step calls the DiT for the positive prompt, then (if
  cfg_scale != 1) the negative one. A pre-hook on ``dit.blocks[0]`` counts
  calls within a step: call 0 = "cond", call 1 = "uncond".
* Ablation ("disable the 3D attention of block i"): in DiTBlock.forward,
  ``x = x + gate_msa * self.projector(self.self_attn(input_x, freqs))``.
  mode ``zero_branch`` zeroes the projector output, removing the whole
  self-attention residual (default, and the plan's first sweep). mode
  ``zero_attn`` zeroes self_attn's output, which leaves the projector bias.
  Optional ``token_mask`` restricts either mode to given query tokens (the
  "hidden target frames" refinement). The rest of the ladder in
  ``docs/ablation_plan.md`` (``identity_attention``, ``skip_block``,
  ``zero_camera``, ``mask_source_attention``, ...) changes what the block
  *computes*, which an output hook cannot do, so those modes replace a
  module instead; :mod:`vmem.models.ablation` owns them and this manager
  applies them under the same ``blocks`` / ``steps`` / ``branches`` selection.
* Attention logging: a forward hook on ``block.self_attn`` re-computes
  q (selected query rows only) and k (all tokens, in chunks) from the same
  inputs, with the module's own norms and RoPE, and stores small summaries.
  The full 65,520 x 65,520 matrix is never materialised.
* Attention maps (:mod:`vmem.models.attention_maps`): the same re-computation
  for single tokens, keeping each one's whole row over the *other* video as a
  3D map, written to the clip's folder as the steps run.
* Tweedie: the scheduler is flow matching with a velocity target
  (``prev = sample + v * (sigma_next - sigma)``), so the clean-video
  estimate is ``x0 = x_t - sigma * v``. We wrap ``pipe.scheduler.step`` on
  the instance. ``stop_after`` raises EarlyStop after that step. The
  estimate is formed at *every* step, because the relative change of x0
  from one step to the next is what says when it settles
  (``docs/ablation_plan.md`` section 5.3) and a norm costs nothing next to
  a DiT forward; only the selected steps are kept as latents.
"""
from __future__ import annotations

import contextlib
import math
from collections.abc import Iterable
from dataclasses import dataclass, field

import numpy as np
import torch

from vmem.models import ablation as ablation_modes
from vmem.models import attention_groups, attention_maps, correspondence, seams
from vmem.models.specs import resolve_blocks, resolve_steps  # noqa: F401  (re-exported; callers import them here)


class EarlyStop(Exception):
    def __init__(self, step: int, x0: torch.Tensor):
        super().__init__(f"early stop after step {step}")
        self.step = step
        self.x0 = x0


@dataclass
class TokenInfo:
    """Per-case token sets used by attention logging / masked ablation."""
    num_frames: int                   # latent frames per video (21)
    per_frame: int                    # tokens per latent frame (1560)
    query_idx: np.ndarray             # target-side query tokens
    query_frame: np.ndarray           # latent frame of each query
    source_object: np.ndarray | None = None   # bool over full sequence
    ablation_tokens: np.ndarray | None = None  # token idx for masked ablation
    ablation_keys: np.ndarray | None = None    # key idx mask_object_attention drops / boost_key_attention raises
    boost_tokens: np.ndarray | None = None     # query idx boost_key_attention boosts (generated frame 0, input mask)
    oracle_tokens: np.ndarray | None = None    # ORACLE queries (reference mask; only with oracle: true, rule 12)
    query_source: str = "grid"        # "reference_mask" | "grid"
    height: int | None = None         # token grid rows per latent frame (30)
    width: int | None = None          # token grid columns per latent frame (52)
    # direction -> (token_idx, latent_frame, kind), for attention maps (vmem.models.attention_maps)
    map_tokens: dict | None = None
    # for group-level attention (vmem.models.attention_groups): every token's group, the sampled query
    # tokens, and the latent frames where the object is out of the input's view
    groups: np.ndarray | None = None
    group_queries: np.ndarray | None = None
    hidden_latent: list | None = None
    # swap_camera's other camera (not a token set): the case's requested camera with its translations rescaled, in
    # the form the pipeline is given its own ((1, 21, 12) bfloat16; vmem.models.recammaster.case_camera)
    swap_camera: torch.Tensor | None = None
    # hooks.inject's target (not a token set): {"video": (1, C, T, H, W) in [-1, 1], "known": (T, H, W) bool}, the
    # case's input frames reprojected to the requested camera (vmem.data.reproject; built from the input only)
    inject: dict | None = None


@dataclass
class _AttnStore:
    steps: list[int]
    blocks: list[int]
    qframes: np.ndarray
    frame_mass: dict = field(default_factory=dict)   # (step, block) -> (heads, nq_frames, 2F)
    object_mass: dict = field(default_factory=dict)  # (step, block) -> (heads, nq_frames, F_src)


def attention_rows(module, x, freqs, query_idx, rope_apply, key_chunk: int = 8192):
    """Softmax attention rows of ``module`` (a ``block.self_attn``) for the queries ``query_idx``.

    Recomputes q for those tokens and k for every token (in chunks), with the module's own norms and
    RoPE, from the inputs its forward received. Returns (heads, queries, all keys), float32.
    """
    nh, hd = module.num_heads, module.head_dim
    S = x.shape[1]
    q = rope_apply(module.norm_q(module.q(x[:, query_idx])), freqs[query_idx], nh)
    q = q.view(1, -1, nh, hd).float()
    logits = []
    for s in range(0, S, key_chunk):
        k = rope_apply(module.norm_k(module.k(x[:, s:s + key_chunk])), freqs[s:s + key_chunk], nh)
        k = k.view(1, -1, nh, hd).float()
        logits.append(torch.einsum("bqhd,bkhd->bhqk", q, k))
        del k
    return torch.softmax(torch.cat(logits, dim=-1) / math.sqrt(hd), dim=-1)[0]


class HookManager:
    def __init__(self, pipe, hooks_cfg: dict | None, num_steps: int, token_info: TokenInfo | None = None,
                 out_dir=None):
        self.pipe = pipe
        self.dit = pipe.dit
        self.cfg = hooks_cfg or {}
        self.num_steps = num_steps
        self.num_blocks = len(self.dit.blocks)
        self.tokens = token_info
        self.out_dir = out_dir          # the clip's folder: where attention maps are written
        self.maps: attention_maps.MapWriter | None = None
        self.group_log: attention_groups.GroupWriter | None = None
        self.step = -1
        self.call_in_step = -1
        self._handles = []
        self._stack = contextlib.ExitStack()   # module-swap ablations (vmem.models.ablation)
        self._orig_step = None
        self.tweedie: dict[int, torch.Tensor] = {}
        # One entry per step taken: how far x0 moved since the previous step, and the step's sigma.
        self.x0_change: list[float | None] = []
        self.x0_sigmas: list[float] = []
        self.attn: _AttnStore | None = None
        # Replaced by _attach_ablation; "no ablation configured" is never active.
        self.ablation_active = (lambda: False)
        self.corr: dict | None = None             # (step, block) -> (heads, queries, 3), hooks.correspondence
        self.corr_settings: dict | None = None
        self.token_states: dict | None = None     # block -> (tokens, dim) float16, hooks.token_states
        self.states_settings: dict | None = None
        self.inject_record: dict | None = None    # hooks.inject: what was injected, and when
        try:
            self._attach()
        except BaseException:
            # One pipeline serves every clip of a run (rule 4): whatever was attached before the
            # failure comes off again, and a map file already created is deleted.
            self.remove()
            raise

    # ------------------------------------------------------------ plumbing
    @property
    def branch(self) -> str:
        return "cond" if self.call_in_step <= 0 else "uncond"

    def progress(self, iterable: Iterable, *args, **kwargs):
        """Use as ``progress_bar_cmd``; wraps tqdm and tracks the step."""
        try:
            from tqdm import tqdm
            iterable = tqdm(iterable, *args, **kwargs)
        except ImportError:
            pass
        for i, t in enumerate(iterable):
            self.step = i
            self.call_in_step = -1
            yield t

    def _count_call(self, module, args):
        self.call_in_step += 1

    def _attach(self):
        self._handles.append(self.dit.blocks[0].register_forward_pre_hook(self._count_call))
        if self.cfg.get("ablation"):
            self._attach_ablation(self.cfg["ablation"])
        if self.cfg.get("attention_log"):
            self._attach_attention(self.cfg["attention_log"])
        if self.cfg.get("attention_maps"):
            self._attach_attention_maps(self.cfg["attention_maps"])
        if self.cfg.get("attention_groups"):
            self._attach_attention_groups(self.cfg["attention_groups"])
        if self.cfg.get("correspondence"):
            self._attach_correspondence(self.cfg["correspondence"])
        if self.cfg.get("token_states"):
            self._attach_token_states(self.cfg["token_states"])
        if self.cfg.get("inject"):              # before tweedie: its x0 is then taken from what the model saw
            self._attach_inject(self.cfg["inject"])
        if self.cfg.get("tweedie"):
            self._attach_tweedie(self.cfg["tweedie"])

    def remove(self):
        for h in self._handles:
            h.remove()
        self._handles.clear()
        self._stack.close()   # undoes every module swap, in reverse order
        for writer in (self.maps, self.group_log):
            if writer is not None:
                writer.close()   # deletes the files of a clip that never reached export_arrays
        if self._orig_step is not None:
            try:
                del self.pipe.scheduler.step  # drop instance attr, class method returns
            except AttributeError:
                pass
            self._orig_step = None

    def discard_outputs(self):
        """Delete what this clip wrote to its folder (attention maps), finished or not. For a clip that
        failed after export_arrays: its folder is not cleaned up, and the maps are ~150 GB."""
        for writer in (self.maps, self.group_log):
            if writer is not None:
                writer.discard()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.remove()

    # ------------------------------------------------------------ ablation
    def _attach_ablation(self, a: dict):
        blocks = resolve_blocks(a.get("blocks"), self.num_blocks)
        steps = resolve_steps(a.get("steps", "all"), self.num_steps)
        if not blocks or not steps:
            raise ValueError(f"ablation configured with no blocks ({blocks}) or no steps; "
                             "that would silently be a baseline run")
        branches = set(a.get("branches", ["cond", "uncond"]))
        unknown = sorted(branches - {"cond", "uncond"})
        if unknown:
            raise ValueError(f"ablation.branches must be cond and/or uncond, got {unknown}")
        mode = ablation_modes.check_mode(a.get("mode", ablation_modes.PRIMARY_MODE))
        ablation_modes.warn_if_cautioned(mode, f"hooks.ablation on block(s) {blocks}", stacklevel=5)

        def is_active() -> bool:
            """The one selection every mode obeys: inside the step window, in a chosen CFG branch.
            ``step`` is -1 until the denoising loop starts, so nothing fires during VAE work."""
            return self.step in steps and self.branch in branches

        self.ablation_active = is_active
        query_tokens = drop_tokens = None
        target_mass = None
        boost_extra: dict = {}
        if mode == "boost_key_attention" and a.get("audit", True):
            self.boost_audit = []
            boost_extra_audit = {"audit": self.boost_audit,
                                 "context": lambda: {"step": self.step, "branch": self.branch},
                                 # audit: true = every boosted call; a list of steps = only those (it costs two
                                 # extra attention passes per call)
                                 "audit_steps": (sorted(int(s) for s in a["audit"]) if isinstance(a.get("audit"), list)
                                                 else None)}
        else:
            boost_extra_audit = {}
        if mode in ("mask_object_attention", "boost_key_attention"):
            if a.get("keys", "input_object") not in ablation_modes.KNOCKOUT_KEYS:
                raise ValueError(f"ablation.keys must be one of {ablation_modes.KNOCKOUT_KEYS}, got {a.get('keys')!r}")
            if self.tokens is None or self.tokens.ablation_keys is None:
                raise ValueError(f"{mode} needs the case's input mask")
            drop_tokens = self.tokens.ablation_keys
            if mode == "mask_object_attention":
                if self.tokens.ablation_tokens is None:
                    raise ValueError("mask_object_attention needs the case's hidden frames")
                query_tokens = self.tokens.ablation_tokens
            else:
                queries = a.get("queries", "input_frame0_position")
                if a.get("oracle") is not None and queries != "reference_footprint":
                    raise ValueError("ablation.oracle applies to queries: reference_footprint only")
                if queries in ("input_frame0_position", "top_per_frame") and self.tokens.boost_tokens is None:
                    raise ValueError("boost_key_attention needs the input mask at frame 0 (the queries)")
                if queries == "input_frame0_position":
                    query_tokens = self.tokens.boost_tokens
                elif queries == "contiguous":
                    # the generated video's frames 1..: in each frame the one contiguous structure of readers of the
                    # keys (hysteresis on the frame's own peak), lifted with one factor per structure; the rest of the
                    # frame above rest_ratio x even is lowered to it
                    per, F = self.tokens.per_frame, self.tokens.num_frames
                    if self.tokens.height is None or self.tokens.width is None:
                        raise ValueError("boost_key_attention with queries: contiguous needs the token grid")
                    share = len(drop_tokens) / (2 * F * per)
                    rest_ratio = float(a.get("rest_ratio", 1.0))
                    contiguous = {"height": self.tokens.height, "width": self.tokens.width,
                                  "high": float(a.get("seed_fraction", 0.5)), "low": float(a.get("grow_fraction", 0.2)),
                                  "floor": float(a.get("floor_ratio", 1.0)) * share, "rest_above": rest_ratio * share,
                                  "min_mean": float(a.get("min_structure_ratio", 1.0)) * share}
                    boost_extra = {"candidate_tokens": np.arange(per, F * per), "tokens_per_frame": per,
                                   "rest_mass": rest_ratio * share, "contiguous": contiguous}
                    self.boost_selection = {"queries": queries, "rest_ratio": rest_ratio,
                                            "rest_mass": rest_ratio * share, "seed_fraction": contiguous["high"],
                                            "grow_fraction": contiguous["low"],
                                            "floor_ratio": float(a.get("floor_ratio", 1.0)),
                                            "min_structure_ratio": float(a.get("min_structure_ratio", 1.0))}
                elif queries == "top_per_frame":
                    # the generated video's frames 1.., chosen at every call: the top N readers of the keys per frame
                    per, F = self.tokens.per_frame, self.tokens.num_frames
                    top = a.get("top_per_frame", "input_object_frame0")
                    n = len(self.tokens.boost_tokens) if top == "input_object_frame0" else int(top)
                    share = len(drop_tokens) / (2 * F * per)
                    boost_extra = {"candidate_tokens": np.arange(per, F * per), "top_per_frame": n,
                                   "tokens_per_frame": per,
                                   "rest_mass": (None if a.get("rest_ratio") is None
                                                 else float(a["rest_ratio"]) * share)}
                    self.boost_selection = {"queries": queries, "top_per_frame": n,
                                            "rest_ratio": a.get("rest_ratio"), "rest_mass": boost_extra["rest_mass"]}
                elif queries == "reference_footprint":
                    # ORACLE - a deliberate, labelled exception to AGENTS.md rule 12, for a sanity check only: the
                    # queries are the generated tokens where the REQUESTED view has the object (the reference mask).
                    # Refused unless the config says oracle: true; recorded as an oracle in meta.json. Never a method.
                    if a.get("oracle") is not True:
                        raise ValueError("ablation.queries reference_footprint takes its tokens from the reference "
                                         "mask, which AGENTS.md rule 12 forbids for an ablation; set oracle: true to "
                                         "run it as a labelled oracle (a sanity check, never a method)")
                    if self.tokens.oracle_tokens is None:
                        raise ValueError("boost_key_attention with queries reference_footprint needs the case's "
                                         "reference mask (oracle tokens)")
                    per, F = self.tokens.per_frame, self.tokens.num_frames
                    share = len(drop_tokens) / (2 * F * per)
                    query_tokens = np.asarray(self.tokens.oracle_tokens)
                    frames = np.unique(query_tokens // per)
                    rest_mass = None if a.get("rest_ratio") is None else float(a["rest_ratio"]) * share
                    if rest_mass is not None:
                        # the replace term: in every frame with oracle queries, the frame's other tokens that read the
                        # keys above rest_ratio x even are lowered to it (the reading moves to the oracle spot)
                        cand = np.concatenate([np.arange(f * per, (f + 1) * per) for f in frames])
                        boost_extra = {"rest_candidates": np.setdiff1d(cand, query_tokens), "rest_mass": rest_mass}
                    self.boost_selection = {"queries": queries, "oracle": True, "rest_ratio": a.get("rest_ratio"),
                                            "rest_mass": rest_mass, "num_queries": int(len(query_tokens)),
                                            "frames_with_queries": [int(f) for f in frames]}
                else:
                    raise ValueError("ablation.queries must be input_frame0_position, top_per_frame, contiguous or "
                                     f"reference_footprint (oracle), got {queries!r}")
                if ("target_ratio" in a) == ("scale" in a):
                    raise ValueError("boost_key_attention needs exactly one of target_ratio (x even, converted "
                                     "to the attention mass for this case's key set) and scale (a fixed factor)")
                if "target_ratio" in a:
                    share = len(drop_tokens) / (2 * self.tokens.num_frames * self.tokens.per_frame)
                    target_mass = float(a["target_ratio"]) * share
                    if not 0 < target_mass < 1:
                        raise ValueError(f"boost_key_attention: target_ratio {a['target_ratio']} x key share "
                                         f"{share:.4f} = {target_mass:.3f} is not a probability")
                    self.boost_target_mass = target_mass
        elif a.get("keys") is not None:
            raise ValueError("ablation.keys applies to mask_object_attention and boost_key_attention only, "
                             f"not {mode!r}")
        swap_extra: dict = {}
        if mode == "swap_camera":
            # A patch from a second input: the chosen blocks encode the case's own requested camera with its
            # translations rescaled (an input of the model, so AGENTS.md rule 12 holds); every other block sees
            # the run's camera.
            sc = a.get("camera_translation_scale")
            if isinstance(sc, bool) or not isinstance(sc, (int, float)) or not sc > 0:
                raise ValueError("swap_camera needs camera_translation_scale > 0: the other camera is the case's own "
                                 "requested camera with its translations scaled (vmem.data.cameras.relative_poses)")
            if self.tokens is None or self.tokens.swap_camera is None:
                raise ValueError("swap_camera needs the other camera (TokenInfo.swap_camera, built by "
                                 "vmem.models.recammaster.build_token_info)")
            swap_extra = {"camera": self.tokens.swap_camera}
        elif a.get("camera_translation_scale") is not None:
            raise ValueError(f"ablation.camera_translation_scale applies to swap_camera only, not {mode!r}")
        if mode in ablation_modes.SWAP_MODES:
            if a.get("token_mask"):
                raise ValueError(
                    f"ablation.token_mask does not apply to mode {mode!r}: that mode changes what the "
                    "block computes for every token, not the output of selected ones. Use one of "
                    f"{ablation_modes.HOOK_MODES} for a token-restricted ablation."
                )
            self._stack.enter_context(
                ablation_modes.ablated(
                    self.pipe, blocks, mode,
                    attention=a.get("attention", "identity"), scale=a.get("scale"),
                    active=is_active, warn=False, query_tokens=query_tokens, drop_tokens=drop_tokens,
                    target_mass=target_mass, **boost_extra, **boost_extra_audit, **swap_extra,
                )
            )
            return

        tok = None
        if a.get("token_mask"):
            if self.tokens is None or self.tokens.ablation_tokens is None:
                raise ValueError("ablation.token_mask set but case has no ablation tokens (needs hidden_frames)")
            tok = torch.as_tensor(self.tokens.ablation_tokens, dtype=torch.long)

        def hook(module, inputs, output):
            if not is_active():
                return None
            if tok is None:
                return torch.zeros_like(output)
            out = output.clone()
            out[:, tok.to(out.device)] = 0
            return out

        for b in blocks:
            blk = self.dit.blocks[b]
            target = blk.projector if mode == "zero_branch" else blk.self_attn
            self._handles.append(target.register_forward_hook(hook))

    # ------------------------------------------------------------ correspondence and token states (E3O)
    def _grid(self, what: str):
        T = self.tokens
        if T is None or T.height is None or T.width is None:
            raise ValueError(f"hooks.{what} needs TokenInfo with the token grid (vmem.models.recammaster."
                             "build_token_info)")
        return T

    def _attach_correspondence(self, a: dict):
        T = self._grid("correspondence")
        s = correspondence.correspondence_settings(a, T.num_frames)
        steps = resolve_steps(s["steps"], self.num_steps)
        blocks = resolve_blocks(s["blocks"], self.num_blocks)
        if not steps or not blocks:
            raise ValueError("hooks.correspondence selects no steps or no blocks")
        rope = seams.rope_apply(self.pipe)
        self.corr = {}
        self.corr_settings = {"steps": sorted(steps), "blocks": blocks, "frames": s["frames"], "branch": s["branch"]}

        def make(b):
            def hook(module, inputs, output):
                if self.step in steps and self.branch == s["branch"]:
                    with torch.no_grad():
                        self.corr[(self.step, b)] = correspondence.frame_correspondence(
                            module, inputs[0], inputs[1], rope_apply=rope, frames=s["frames"],
                            num_frames=T.num_frames, height=T.height, width=T.width)
                return None
            return hook

        for b in blocks:
            self._handles.append(self.dit.blocks[b].self_attn.register_forward_hook(make(b)))

    def _attach_token_states(self, a: dict):
        T = self._grid("token_states")
        s = correspondence.states_settings(a, T.num_frames)
        blocks = resolve_blocks(s["blocks"], self.num_blocks)
        if not blocks:
            raise ValueError("hooks.token_states selects no blocks")
        idx = torch.as_tensor(correspondence.token_index(s["frames"], T.per_frame, T.num_frames, "input"))
        self.token_states = {}
        self.states_settings = {"step": s["step"], "blocks": blocks, "frames": s["frames"], "branch": s["branch"],
                                "video": "input"}

        def make(b):
            def hook(module, inputs, output):
                if self.step == s["step"] and self.branch == s["branch"]:
                    self.token_states[b] = output[0, idx.to(output.device)].detach().to(torch.float16).cpu()
                return None
            return hook

        for b in blocks:
            self._handles.append(self.dit.blocks[b].register_forward_hook(make(b)))

    # ------------------------------------------------------------ attention
    def _attach_attention(self, a: dict):
        if self.tokens is None or len(self.tokens.query_idx) == 0:
            raise ValueError("attention_log needs TokenInfo with query tokens")
        blocks = resolve_blocks(a.get("blocks", "all"), self.num_blocks)
        steps = resolve_steps(a.get("steps", "all"), self.num_steps)
        branch = a.get("branch", "cond")
        chunk = int(a.get("key_chunk", 8192))
        T = self.tokens
        qframes = np.unique(T.query_frame)
        self.attn = _AttnStore(steps=sorted(steps), blocks=blocks, qframes=qframes)
        # one-hot (nq, n_qframes) for averaging queries within a target frame
        onehot = (T.query_frame[:, None] == qframes[None, :]).astype(np.float32)
        onehot /= onehot.sum(0, keepdims=True)
        dev_cache = {}

        rope_apply = seams.rope_apply(self.pipe)  # ReCamMaster's own RoPE, or a stand-in's

        def hook(module, inputs, output):
            if self.step not in steps or self.branch != branch:
                return None
            x, freqs = inputs[0], inputs[1]
            dev = x.device
            if dev not in dev_cache:
                dev_cache[dev] = (
                    torch.as_tensor(T.query_idx, device=dev),
                    torch.as_tensor(onehot, device=dev),
                    None if T.source_object is None else torch.as_tensor(T.source_object, device=dev),
                )
            qidx, avg, obj = dev_cache[dev]
            nh = module.num_heads
            S = x.shape[1]
            with torch.no_grad():
                p = attention_rows(module, x, freqs, qidx, rope_apply, chunk)       # (h, nq, S)
                F2 = S // T.per_frame
                per_frame = p.view(nh, -1, F2, T.per_frame).sum(-1)              # (h, nq, 2F)
                fm = torch.einsum("hqf,qg->hgf", per_frame, avg)                  # (h, ng, 2F)
                key = (self.step, self._block_of[id(module)])
                self.attn.frame_mass[key] = fm.half().cpu().numpy()
                if obj is not None:
                    om = (p * obj.view(1, 1, S)).view(nh, -1, F2, T.per_frame).sum(-1)[:, :, T.num_frames:]
                    self.attn.object_mass[key] = torch.einsum("hqf,qg->hgf", om, avg).half().cpu().numpy()
                del p
            return None

        self._block_of = {id(self.dit.blocks[b].self_attn): b for b in blocks}
        for b in blocks:
            self._handles.append(self.dit.blocks[b].self_attn.register_forward_hook(hook))

    # ------------------------------------------------------------ attention maps
    def _attach_attention_maps(self, a: dict):
        s = attention_maps.settings(a)
        T = self.tokens
        if self.out_dir is None:
            raise ValueError("attention_maps writes its maps into the clip's folder: HookManager needs out_dir")
        if T is None or not T.map_tokens or T.height is None or T.width is None:
            raise ValueError("attention_maps needs TokenInfo with map_tokens, height and width "
                             "(vmem.models.recammaster.build_token_info)")
        missing = [d for d in s["directions"] if d not in T.map_tokens]
        if missing:
            raise ValueError(f"attention_maps: no tokens chosen for {missing}")
        blocks = resolve_blocks(s["blocks"], self.num_blocks)
        steps = sorted(resolve_steps(s["steps"], self.num_steps))
        self.maps = attention_maps.MapWriter(
            self.out_dir, steps, blocks, {d: T.map_tokens[d] for d in s["directions"]},
            num_heads=seams.attention_heads(self.dit.blocks[0]), head_mode=s["heads"],
            num_frames=T.num_frames, height=T.height, width=T.width)
        query_idx = self.maps.query_index()
        step_set, branch, chunk = set(steps), s["branch"], s["key_chunk"]
        rope_apply = seams.rope_apply(self.pipe)
        block_of = {id(self.dit.blocks[b].self_attn): b for b in blocks}
        on_device = {}

        def hook(module, inputs, output):
            if self.step not in step_set or self.branch != branch:
                return None
            x, freqs = inputs[0], inputs[1]
            if x.device not in on_device:
                on_device[x.device] = torch.as_tensor(query_idx, device=x.device)
            with torch.no_grad():
                p = attention_rows(module, x, freqs, on_device[x.device], rope_apply, chunk)
                self.maps.write(self.step, block_of[id(module)], p)
                del p
            return None   # observes only (AGENTS.md rule 12)

        for b in blocks:
            self._handles.append(self.dit.blocks[b].self_attn.register_forward_hook(hook))

    # ------------------------------------------------------------ group-level attention and states
    def _attach_attention_groups(self, a: dict):
        s = attention_groups.settings(a)
        T = self.tokens
        if self.out_dir is None:
            raise ValueError("attention_groups writes into the clip's folder: HookManager needs out_dir")
        if T is None or T.groups is None or T.group_queries is None or T.height is None or T.width is None:
            raise ValueError("attention_groups needs TokenInfo with groups, group_queries, height and width "
                             "(vmem.models.recammaster.build_token_info)")
        chosen = attention_groups.selections(s, self.num_steps, self.num_blocks)
        F, num_groups = T.num_frames, 6 * T.num_frames
        sizes = np.bincount(T.groups, minlength=num_groups)
        hidden_objects = [f * 3 for f in (T.hidden_latent or []) if sizes[f * 3] > 0]   # generated/fNN/object
        block0 = self.dit.blocks[0]
        log = attention_groups.GroupWriter(
            self.out_dir, s, chosen, groups=T.groups, queries=T.group_queries, head_map_groups=hidden_objects,
            num_frames=F, height=T.height, width=T.width, num_heads=seams.attention_heads(block0),
            model_dim=seams.residual_width(block0), hidden_frames=T.hidden_latent)
        self.group_log = log
        rope_apply = seams.rope_apply(self.pipe)
        branch = s["branch"]
        kind = np.eye(3, dtype=np.float32)[T.groups % 3].reshape(2 * F, T.per_frame, 3)
        tensors = {}

        def on(device):
            if device not in tensors:
                query_groups = T.groups[T.group_queries].astype(np.int64)
                tensors[device] = {
                    "queries": torch.as_tensor(T.group_queries, device=device),
                    "query_groups": torch.as_tensor(query_groups, device=device),
                    "key_kind": torch.as_tensor(kind, device=device),
                    "groups": torch.as_tensor(T.groups.astype(np.int64), device=device),
                    "sizes": torch.as_tensor(sizes, dtype=torch.float32, device=device),
                    "key_indicator": log.key_indicator().to(device) if "key_maps" in chosen else None,
                    "tracer": log.hop_tracer(device) if "hop_maps" in chosen else None,
                }
            return tensors[device]

        def group_means(values, t):
            """(1, S, dim) -> (groups, dim) means; empty groups are NaN."""
            sums = torch.zeros(num_groups, values.shape[-1], device=values.device)
            sums.index_add_(0, t["groups"], values[0].float())
            means = sums / t["sizes"].clamp(min=1)[:, None]
            means[t["sizes"] == 0] = float("nan")
            return means

        attention_blocks = sorted({b for name in ("masses", "maps", "head_maps", "key_maps", "hop_maps")
                                   if name in chosen for b in chosen[name][1]})
        state_blocks = chosen["states"][1] if "states" in chosen else []
        block_of = {id(self.dit.blocks[b].self_attn): b for b in attention_blocks}
        block_of.update({id(self.dit.blocks[b]): b for b in state_blocks})
        block_of.update({id(self.dit.blocks[b].projector): b for b in state_blocks})
        pending = {}   # block -> (gate, attention write) of the call in progress

        def attention_hook(module, inputs, output):
            if self.branch != branch:
                return None
            b = block_of[id(module)]
            want_mass = log.wants("masses", self.step, b)
            want_rows = log.wants("maps", self.step, b) or log.wants("head_maps", self.step, b)
            want_keys = log.wants("key_maps", self.step, b)
            want_hops = log.wants("hop_maps", self.step, b)
            if not (want_mass or want_rows or want_keys or want_hops):
                return None
            x, freqs = inputs[0], inputs[1]
            t = on(x.device)
            if want_keys or want_hops:
                # one pass of the block's attention over the key sets' indicators and the hop markers together
                columns = [t["key_indicator"]] if want_keys else []
                if want_hops:
                    tracer = t["tracer"]
                    if b == 0:
                        tracer.reset()
                    if tracer.n != b:
                        raise RuntimeError(f"hop_maps: block {b} ran after {tracer.n} blocks of this pass; the marker "
                                           "needs every block, in order")
                    columns.append(tracer.columns())
                with torch.no_grad():
                    out = attention_groups.key_attention(module, x, freqs, columns=torch.cat(columns, 1),
                                                         rope_apply=rope_apply, key_chunk=s["key_chunk"])
                    n_keys = t["key_indicator"].shape[1] if want_keys else 0
                    if want_keys:
                        log.write_key_maps(self.step, b, out[:, :n_keys])
                    if want_hops:
                        tracer.update(out[:, n_keys:])
                        log.write_hop_maps(self.step, b, tracer.snapshot())
            if not (want_mass or want_rows):
                return None   # observes only (AGENTS.md rule 12)
            with torch.no_grad():
                write = seams.attention_write_matrix(self.dit.blocks[b]) if want_mass else None
                mass, value_mass, rows = attention_groups.group_attention(
                    module, x, freqs, query_idx=t["queries"], query_group=t["query_groups"],
                    key_kind=t["key_kind"], num_groups=num_groups, gen_groups=3 * F, rope_apply=rope_apply,
                    write_matrix=write, want_mass=want_mass, want_rows=want_rows,
                    query_chunk=s["query_chunk"], key_chunk=s["key_chunk"])
                log.write_attention(self.step, b, mass=mass, value_mass=value_mass, rows=rows)
            return None   # observes only (AGENTS.md rule 12)

        def wants_states(module) -> bool:
            return self.branch == branch and log.wants("states", self.step, block_of[id(module)])

        def gate_hook(block, args):
            if wants_states(block):
                pending[block_of[id(block)]] = {"gate": seams.attention_gate(block, args)}
            return None

        def write_hook(projector, inputs, output):
            if wants_states(projector):
                b = block_of[id(projector)]
                with torch.no_grad():
                    pending[b]["write"] = group_means(output * pending[b]["gate"], on(output.device))
            return None

        def residual_hook(block, inputs, output):
            if wants_states(block):
                b = block_of[id(block)]
                with torch.no_grad():
                    log.write_states(self.step, b, group_means(output, on(output.device)), pending.pop(b)["write"])
            return None

        for b in attention_blocks:
            self._handles.append(self.dit.blocks[b].self_attn.register_forward_hook(attention_hook))
        for b in state_blocks:
            blk = self.dit.blocks[b]
            self._handles.append(blk.register_forward_pre_hook(gate_hook))
            self._handles.append(blk.projector.register_forward_hook(write_hook))
            self._handles.append(blk.register_forward_hook(residual_hook))

    # ------------------------------------------------------------ tweedie
    def _attach_tweedie(self, t: dict):
        steps = resolve_steps(t.get("steps"), self.num_steps)
        stop_after = t.get("stop_after")
        sched = self.pipe.scheduler
        orig = sched.step
        self._orig_step = orig

        previous = {"x0": None}

        def step(model_output, timestep, sample, **kw):
            i = self.step
            tid = torch.argmin((sched.timesteps - timestep.to(sched.timesteps.device)).abs())
            sigma = sched.sigmas[tid].to(sample.device, torch.float32)
            x0 = (sample.float() - sigma * model_output.float()).detach()
            # Relative change since the previous step: free next to a DiT forward, and it is what
            # says when the estimate settles (and so whether an early stop is safe). x0 is
            # detached before it is kept, or 50 steps would accumulate 50 autograd graphs.
            last = previous["x0"]
            change = None if last is None else float((x0 - last).norm() / (x0.norm() + 1e-8))
            previous["x0"] = x0
            self.x0_change.append(change)
            self.x0_sigmas.append(float(sigma))
            if i in steps:
                self.tweedie[i] = x0.half().cpu()
            out = orig(model_output, timestep, sample, **kw)
            if stop_after is not None and i == int(stop_after):
                raise EarlyStop(i, x0.to(sample.dtype))
            return out

        sched.step = step

    # ------------------------------------------------------------ inject
    INJECT_KEYS = {"video", "mask", "until_step", "erode"}

    def _attach_inject(self, cfg: dict):
        """Hold the generated latents to a target in its known regions for the first ``until_step`` steps, then let
        the model run free. After step i < until_step the scheduler's output becomes, where the target is known,

            x_next = (1 - sigma_next) * z_target + sigma_next * eps

        (the scheduler's own noising, FlowMatchScheduler.add_noise), with z_target the target video's VAE latents and
        eps the clip's starting noise (the latent at step 0, where sigma = 1). Unknown cells are the model's own.
        A latent cell is known only if every pixel it encodes is, then ``erode`` more cells are taken off the known
        region's edge (the VAE mixes neighbouring pixels)."""
        unknown = set(cfg) - self.INJECT_KEYS
        if unknown:
            raise ValueError(f"hooks.inject takes {sorted(self.INJECT_KEYS)}, got {sorted(unknown)}")
        until = cfg.get("until_step")
        if isinstance(until, bool) or not isinstance(until, int) or not 1 <= until <= self.num_steps:
            raise ValueError(f"hooks.inject.until_step must be a step count in 1..{self.num_steps}, got {until!r}")
        erode = cfg.get("erode", 1)
        if isinstance(erode, bool) or not isinstance(erode, int) or erode < 0:
            raise ValueError(f"hooks.inject.erode must be a whole number >= 0, got {erode!r}")
        target = getattr(self.tokens, "inject", None) if self.tokens is not None else None
        if not target:
            raise ValueError("hooks.inject needs the case's target (TokenInfo.inject, built from hooks.inject.video "
                             "and .mask)")
        z = seams.encode_video(self.pipe, target["video"])
        m = seams.latent_known_mask(target["known"], tuple(z.shape)).to(z.device)
        if erode:
            gone = torch.nn.functional.max_pool3d((~m).float(), kernel_size=(1, 2 * erode + 1, 2 * erode + 1),
                                                  stride=1, padding=(0, erode, erode)) > 0
            m = m & ~gone
        sched = self.pipe.scheduler
        orig = sched.step
        if self._orig_step is None:
            self._orig_step = orig
        state = {"eps": None, "applied": [], "held": None}
        # into_model_max_gap: at each step after an injected one, the largest difference in the known cells between
        # the latent the model is handed and what was held there; 0 proves the injection reached the model
        self.inject_record = {"until_step": until, "erode": erode, "known_share": float(m.float().mean()),
                              "applied_steps": state["applied"], "sigma_at_release": None,
                              "into_model_max_gap": None, "target_sha256": target.get("sha256")}

        def step(model_output, timestep, sample, **kw):
            i = self.step
            if i == 0:
                sigma0 = seams.scheduler_sigma(sched, timestep)
                if abs(sigma0 - 1.0) > 1e-3:
                    raise ValueError(f"hooks.inject needs the loop to start from pure noise (sigma 1), got {sigma0}")
                state["eps"] = sample.detach().float().clone()
            if state["held"] is not None:
                gap = float((sample.detach().float() - state["held"]).abs()[m.expand_as(sample)].max())
                prev = self.inject_record["into_model_max_gap"]
                self.inject_record["into_model_max_gap"] = gap if prev is None else max(prev, gap)
                state["held"] = None
            out = orig(model_output, timestep, sample, **kw)
            if 0 <= i < until:
                if state["eps"] is None:
                    raise RuntimeError("hooks.inject did not see step 0, so it has no starting noise")
                s = seams.scheduler_next_sigma(sched, timestep)
                held = (1.0 - s) * z.float() + s * state["eps"]
                out = torch.where(m, held.to(out.dtype), out)
                state["held"] = out.detach().float()
                state["applied"].append(i)
                if i == until - 1:
                    self.inject_record["sigma_at_release"] = s
            return out

        sched.step = step

    # ------------------------------------------------------------ provenance
    def describe(self) -> dict:
        """What was actually attached, with every default resolved.

        The config records what someone wrote; this records what ran. They differ whenever a
        default fills something in, and a number has to be attributable to the second
        (AGENTS.md rule 10).
        """
        ablation = self.cfg.get("ablation")
        out: dict = {"num_steps": self.num_steps, "steps_taken": self.step + 1}
        if ablation:
            steps = sorted(resolve_steps(ablation.get("steps", "all"), self.num_steps))
            out["ablation"] = {
                "mode": ablation.get("mode", ablation_modes.PRIMARY_MODE),
                "blocks": resolve_blocks(ablation.get("blocks"), self.num_blocks),
                "steps": steps,
                "branches": sorted(set(ablation.get("branches", ["cond", "uncond"]))),
                "token_mask": ablation.get("token_mask"),
                "num_ablated_tokens": (None if self.tokens is None or self.tokens.ablation_tokens is None
                                       else int(len(self.tokens.ablation_tokens))),
            }
            if ablation.get("mode") == "boost_key_attention" and self.tokens is not None:
                out["ablation"]["boost"] = {
                    "num_query_tokens": (None if self.tokens.boost_tokens is None
                                         else int(len(self.tokens.boost_tokens))),
                    "num_key_tokens": (None if self.tokens.ablation_keys is None
                                       else int(len(self.tokens.ablation_keys))),
                    "keys": ablation.get("keys", "input_object"), "target_ratio": ablation.get("target_ratio"),
                    "target_mass": getattr(self, "boost_target_mass", None), "scale": ablation.get("scale"),
                    "selection": getattr(self, "boost_selection", {"queries": "input_frame0_position"}),
                    "oracle": bool(getattr(self, "boost_selection", {}).get("oracle", False)),
                    "audit": getattr(self, "boost_audit", None)}
            if ablation.get("mode") == "swap_camera":
                cam = None if self.tokens is None else self.tokens.swap_camera
                out["ablation"]["camera"] = {
                    "translation_scale": ablation.get("camera_translation_scale"),
                    "source": "the case's requested camera, translations scaled (vmem.data.cameras.relative_poses)",
                    "shape": None if cam is None else list(cam.shape)}
        if self.corr_settings is not None:
            out["correspondence"] = {**self.corr_settings, "logged": len(self.corr or {})}
        if self.states_settings is not None:
            out["token_states"] = {**self.states_settings, "logged_blocks": len(self.token_states or {})}
        if self.attn is not None:
            out["attention_log"] = {"blocks": self.attn.blocks, "steps": self.attn.steps,
                                    "num_query_tokens": int(len(self.tokens.query_idx)),
                                    "query_source": getattr(self.tokens, "query_source", None)}
        if self.inject_record is not None:
            out["inject"] = {**self.inject_record, "video": (self.cfg.get("inject") or {}).get("video"),
                             "mask": (self.cfg.get("inject") or {}).get("mask")}
        if self.cfg.get("tweedie"):
            out["tweedie"] = {"kept_steps": sorted(self.tweedie),
                              "stop_after": self.cfg["tweedie"].get("stop_after")}
        if self.maps is not None:
            out["attention_maps"] = self.maps.describe()
        if self.group_log is not None:
            out["attention_groups"] = self.group_log.describe()
        return out

    # ------------------------------------------------------------ export
    def export_arrays(self) -> dict[str, np.ndarray]:
        """Everything this clip logged, as arrays for one bundled .npz. Attention maps are already in
        their own files; this flushes them and adds their index."""
        out: dict[str, np.ndarray] = {}
        if self.maps is not None:
            out.update(self.maps.finish())
        if self.group_log is not None:
            out.update(self.group_log.finish())
        if self.corr:
            keys = sorted(self.corr)
            steps, blocks = sorted({k[0] for k in keys}), sorted({k[1] for k in keys})
            arr = np.full((len(steps), len(blocks)) + next(iter(self.corr.values())).shape, np.nan, np.float16)
            for (st, b), v in self.corr.items():
                arr[steps.index(st), blocks.index(b)] = v
            out.update(corr=arr, corr_steps=np.array(steps), corr_blocks=np.array(blocks),   # corr: (steps, blocks,
                       corr_frames=np.array(self.corr_settings["frames"]))                   # heads, queries, 3)
        if self.token_states:
            bl = sorted(self.token_states)
            out.update(token_states=np.stack([self.token_states[b].numpy() for b in bl]),      # (blocks, tokens, dim)
                       token_states_blocks=np.array(bl),
                       token_states_frames=np.array(self.states_settings["frames"]))
        if self.tweedie:
            ks = sorted(self.tweedie)
            out["tweedie_steps"] = np.array(ks)
            out["tweedie_x0"] = np.stack([self.tweedie[k][0].numpy() for k in ks])  # (n, 16, F, H/8, W/8)
        if self.x0_change:
            # One value per step taken; the first is NaN (nothing to compare the first estimate to).
            out["x0_relative_change"] = np.array(
                [np.nan if c is None else c for c in self.x0_change], dtype=np.float32
            )
            out["x0_sigmas"] = np.array(self.x0_sigmas, dtype=np.float32)
        if self.attn is not None and self.attn.frame_mass:
            A = self.attn
            steps = sorted({s for s, _ in A.frame_mass})
            blocks = sorted({b for _, b in A.frame_mass})
            sample = next(iter(A.frame_mass.values()))
            fm = np.full((len(steps), len(blocks)) + sample.shape, np.nan, dtype=np.float16)
            for (s, b), v in A.frame_mass.items():
                fm[steps.index(s), blocks.index(b)] = v
            out.update(attn_steps=np.array(steps), attn_blocks=np.array(blocks),
                       attn_query_frames=A.qframes, attn_frame_mass=fm,
                       attn_query_idx=self.tokens.query_idx,
                       attn_query_frame=self.tokens.query_frame)
            if A.object_mass:
                s0 = next(iter(A.object_mass.values()))
                om = np.full((len(steps), len(blocks)) + s0.shape, np.nan, dtype=np.float16)
                for (s, b), v in A.object_mass.items():
                    om[steps.index(s), blocks.index(b)] = v
                out["attn_object_mass"] = om
        return out
