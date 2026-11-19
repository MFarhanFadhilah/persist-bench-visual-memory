"""hooks.correspondence and hooks.token_states (E3O): where generated tokens look in the same moment of the input video,
checked against a brute-force softmax on ReCamMaster's real SelfAttention; and the HookManager path on the CPU
stand-in (shapes, the record, and that logging leaves the clip unchanged)."""
import os
import sys
import types
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("einops")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from vmem.models import correspondence  # noqa: E402
from vmem.models.hooks import HookManager, TokenInfo  # noqa: E402


def _wan():
    rcm = None
    for cand in (os.environ.get("RECAMMASTER_REPO"), "/root/ReCamMaster", ROOT / "extern/ReCamMaster"):
        try:
            if cand and (Path(cand) / "diffsynth/models/wan_video_dit.py").exists():
                rcm = Path(cand)
                break
        except OSError:
            continue
    if rcm is None:
        pytest.skip("no ReCamMaster checkout")
    if "diffsynth" not in sys.modules or not hasattr(sys.modules["diffsynth"], "ModelManager"):
        for name, sub in [("diffsynth", ""), ("diffsynth.models", "models"), ("diffsynth.schedulers", "schedulers")]:
            if name not in sys.modules:
                module = types.ModuleType(name)
                module.__path__ = [str(rcm / "diffsynth" / sub)]
                sys.modules[name] = module
    import importlib

    return importlib.import_module("diffsynth.models.wan_video_dit")


def test_correspondence_matches_a_brute_force_softmax_on_recammasters_attention():
    wan = _wan()
    F, H, W, DIM, HEADS = 2, 30, 52, 24, 2
    torch.manual_seed(0)
    attn = wan.SelfAttention(DIM, HEADS)
    d = wan.precompute_freqs_cis_3d(DIM // HEADS)
    f = 2 * F
    freqs = torch.cat([d[0][:f].view(f, 1, 1, -1).expand(f, H, W, -1), d[1][:H].view(1, H, 1, -1).expand(f, H, W, -1),
                       d[2][:W].view(1, 1, W, -1).expand(f, H, W, -1)], dim=-1).reshape(f * H * W, 1, -1)
    x = torch.randn(1, 2 * F * H * W, DIM)
    got = correspondence.frame_correspondence(attn, x, freqs, rope_apply=wan.rope_apply, frames=[1], num_frames=F,
                                              height=H, width=W)
    assert got.shape == (HEADS, H * W, 3)
    with torch.no_grad():
        q = wan.rope_apply(attn.norm_q(attn.q(x)), freqs, HEADS).view(1, -1, HEADS, DIM // HEADS).float()
        k = wan.rope_apply(attn.norm_k(attn.k(x)), freqs, HEADS).view(1, -1, HEADS, DIM // HEADS).float()
    per = H * W
    keys = F * per + per + np.arange(per)                 # the input video's frame 1
    ys, xs = np.divmod(np.arange(per), W)
    for qi in (0, 777, per - 1):                          # generated frame 1, three positions
        tok = per + qi
        for h in range(HEADS):
            logits = (q[0, tok, h] @ k[0, :, h].T) / np.sqrt(DIM // HEADS)
            p = torch.softmax(logits, 0).numpy()
            m = p[keys].sum()
            want = [m, (p[keys] * xs).sum() / m, (p[keys] * ys).sum() / m]
            np.testing.assert_allclose(got[h, qi], want, rtol=2e-3, atol=2e-3)


def test_settings_are_checked():
    with pytest.raises(ValueError, match="frames"):
        correspondence.correspondence_settings({"steps": [0], "frames": [25]}, 21)
    with pytest.raises(ValueError, match="takes"):
        correspondence.correspondence_settings({"steps": [0], "frames": [5], "heads": 2}, 21)
    with pytest.raises(ValueError, match="one step"):
        correspondence.states_settings({"step": [10], "frames": [5]}, 21)
    with pytest.raises(ValueError, match="branch"):
        correspondence.states_settings({"step": 10, "frames": [5], "branch": "both"}, 21)


def _stand_in():
    from vmem.models.tiny_recammaster import LATENT_HEIGHT, LATENT_WIDTH, load_pipeline

    pipe, _ = load_pipeline({"model": {"loader": "vmem.models.tiny_recammaster:load_pipeline", "layers": 4}})
    per = LATENT_HEIGHT * LATENT_WIDTH
    tokens = TokenInfo(num_frames=21, per_frame=per, query_idx=np.arange(1), query_frame=np.zeros(1, int),
                       height=LATENT_HEIGHT, width=LATENT_WIDTH)
    return pipe, per, tokens


def _run(pipe, hooks=None):
    frames = pipe(prompt=["a square"], negative_prompt="", source_video=torch.zeros(1, 3, 81, 48, 80),
                  target_camera=torch.zeros(1, 21, 12), cfg_scale=5.0, num_inference_steps=3, seed=0,
                  progress_bar_cmd=None if hooks is None else hooks.progress, height=48, width=80, num_frames=81)
    return np.stack([np.asarray(fr.convert("RGB"), dtype=np.uint8) for fr in frames])


def test_both_logs_run_on_the_stand_in_record_themselves_and_change_nothing():
    pipe, per, tokens = _stand_in()
    base = _run(pipe)
    cfg = {"correspondence": {"steps": [0, 2], "blocks": [1, 3], "frames": [5, 6]},
           "token_states": {"step": 2, "blocks": "all", "frames": [5, 6]}}
    hooks = HookManager(pipe, cfg, 3, tokens)
    try:
        logged = _run(pipe, hooks)
        arrays, rec = hooks.export_arrays(), hooks.describe()
    finally:
        hooks.remove()
    np.testing.assert_array_equal(logged, base)                      # logging only observes
    np.testing.assert_array_equal(_run(pipe), base)                  # and leaves nothing behind
    heads = pipe.dit.blocks[0].self_attn.num_heads
    assert arrays["corr"].shape == (2, 2, heads, 2 * per, 3)
    assert arrays["corr_steps"].tolist() == [0, 2] and arrays["corr_blocks"].tolist() == [1, 3]
    m, xs, ys = arrays["corr"][..., 0], arrays["corr"][..., 1], arrays["corr"][..., 2]
    assert np.all((m >= 0) & (m <= 1.001)) and np.all((xs >= 0) & (xs <= tokens.width - 1))
    assert np.all((ys >= 0) & (ys <= tokens.height - 1))
    dim = pipe.dit.blocks[0].self_attn.q.in_features
    assert arrays["token_states"].shape == (4, 2 * per, dim) and arrays["token_states"].dtype == np.float16
    assert rec["correspondence"]["logged"] == 4 and rec["token_states"]["logged_blocks"] == 4


def test_the_logs_need_the_token_grid():
    pipe, _, tokens = _stand_in()
    no_grid = TokenInfo(num_frames=21, per_frame=tokens.per_frame, query_idx=np.arange(1), query_frame=np.zeros(1, int))
    with pytest.raises(ValueError, match="token grid"):
        HookManager(pipe, {"correspondence": {"steps": [0], "frames": [5]}}, 3, no_grid)
    with pytest.raises(ValueError, match="token grid"):
        HookManager(pipe, {"token_states": {"step": 0, "frames": [5]}}, 3, None)
