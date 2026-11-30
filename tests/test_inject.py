"""hooks.inject (E3I): the generated latents are held to a target in its known cells for the first steps, then run
free. Driven with ReCamMaster's own FlowMatchScheduler (as the pipeline builds it) and a loop shaped like its
denoising loop; the VAE is a stand-in that returns a fixed latent."""
import importlib.util
import os
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from vmem.models import seams  # noqa: E402
from vmem.models.hooks import HookManager, TokenInfo  # noqa: E402

F, h, w = 3, 4, 5                                     # latent frames, rows, columns
T, H, W = 1 + 4 * (F - 1), 8 * h, 8 * w               # video frames and pixels they encode
STEPS = 50


def flow_match():
    for cand in (os.environ.get("RECAMMASTER_REPO"), "/root/ReCamMaster", ROOT / "extern/ReCamMaster"):
        try:
            f = Path(cand) / "diffsynth/schedulers/flow_match.py" if cand else None
            if f is not None and f.exists():
                spec = importlib.util.spec_from_file_location("rcm_flow_match", f)
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)
                return mod.FlowMatchScheduler
        except OSError:
            continue
    pytest.skip("no ReCamMaster checkout")


class FakePipe:
    """What the hook touches: dit.blocks (the CFG-pass counter), the scheduler, and the VAE encoder."""

    def __init__(self, z):
        self.dit = torch.nn.Module()
        self.dit.blocks = torch.nn.ModuleList([torch.nn.Identity()])
        sched = flow_match()(shift=5, sigma_min=0.0, extra_one_step=True)   # as WanVideoReCamMasterPipeline
        sched.set_timesteps(STEPS, denoising_strength=1.0, shift=5.0)
        self.scheduler = sched
        self.torch_dtype, self.device = torch.float32, "cpu"
        self.z = z
        self.encoded = []

    def load_models_to_device(self, names):
        pass

    def encode_video(self, video, **kw):
        self.encoded.append(tuple(video.shape))
        return self.z.clone()


def denoise(pipe, hooks=None, seed=0):
    """The pipeline's loop: start from noise, one velocity per step (here elementwise, so cells are independent),
    then scheduler.step. Returns the latents after every step."""
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(1, 16, F, h, w, generator=g)
    steps = pipe.scheduler.timesteps
    loop = hooks.progress(steps) if hooks is not None else steps
    out = []
    for i, _t in enumerate(loop):
        v = 0.7 * x - 0.3 * torch.tanh(x)               # a fixed "model": elementwise
        pipe.dit.blocks[0](x)                           # the CFG pass counter's hook fires, as in the real loop
        x = pipe.scheduler.step(v, pipe.scheduler.timesteps[i], x)
        out.append(x.clone())
    return out


def tokens(known):
    return TokenInfo(num_frames=F, per_frame=h * w, query_idx=np.arange(1), query_frame=np.zeros(1, int),
                     inject={"video": torch.zeros(1, 3, T, H, W), "known": known})


def known_left_half():
    k = np.zeros((T, H, W), bool)
    k[:, :, : W // 2] = True                            # the left half of every frame is known
    return k


def test_latent_mask_groups_frames_and_pixels_like_the_vae():
    k = np.ones((T, H, W), bool)
    k[3, 0, 0] = False                                  # one pixel of video frame 3 -> latent frame 1, cell (0, 0)
    m = seams.latent_known_mask(k, (1, 16, F, h, w))[0, 0].numpy()
    assert m.shape == (F, h, w) and not m[1, 0, 0] and m[0, 0, 0] and m[2, 0, 0] and m.sum() == F * h * w - 1
    k = np.ones((T, H, W), bool)
    k[0, 9, 17] = False                                 # video frame 0 is latent frame 0 alone
    m = seams.latent_known_mask(k, (1, 16, F, h, w))[0, 0].numpy()
    assert not m[0, 1, 2] and m[1:].all()
    with pytest.raises(ValueError, match="does not match"):
        seams.latent_known_mask(np.ones((T + 1, H, W), bool), (1, 16, F, h, w))


def test_known_cells_follow_the_noised_target_then_run_free_and_unknown_cells_are_untouched():
    z = torch.randn(1, 16, F, h, w, generator=torch.Generator().manual_seed(7))
    pipe = FakePipe(z)
    free = denoise(pipe)
    until = 10
    hooks = HookManager(pipe, {"inject": {"video": "t.mp4", "mask": "t.npz", "until_step": until, "erode": 0}},
                        STEPS, tokens(known_left_half()))
    try:
        held = denoise(pipe, hooks)
        rec = hooks.describe()["inject"]
    finally:
        hooks.remove()
    m = seams.latent_known_mask(known_left_half(), (1, 16, F, h, w)).expand_as(z)
    eps = torch.randn(1, 16, F, h, w, generator=torch.Generator().manual_seed(0))   # the clip's starting noise
    sig = pipe.scheduler.sigmas
    for i in range(until):                              # held: exactly the target noised to the next step's sigma
        want = (1 - sig[i + 1]) * z + sig[i + 1] * eps
        torch.testing.assert_close(held[i][m], want[m])
    for i in range(STEPS):                              # unknown cells: the model's own, every step
        torch.testing.assert_close(held[i][~m], free[i][~m])
    x = held[until - 1].clone()                         # after release: the plain scheduler from the held state
    for i in range(until, STEPS):
        v = 0.7 * x - 0.3 * torch.tanh(x)
        x = pipe.scheduler.step(v, pipe.scheduler.timesteps[i], x)
        torch.testing.assert_close(held[i], x)
    assert not torch.allclose(held[-1][m], free[-1][m])
    assert rec["applied_steps"] == list(range(until)) and rec["sigma_at_release"] == pytest.approx(float(sig[until]))
    assert rec["into_model_max_gap"] == 0.0             # the model was handed exactly what was held
    assert rec["known_share"] == pytest.approx(0.4)     # 2 of 5 latent columns are fully inside the left half
    assert pipe.encoded == [(1, 3, T, H, W)]
    assert "step" not in vars(pipe.scheduler)           # the scheduler is its own again
    for a, b in zip(denoise(pipe), free):
        torch.testing.assert_close(a, b)


def test_held_to_the_end_returns_the_target_and_erode_shrinks_the_known_region():
    z = torch.randn(1, 16, F, h, w, generator=torch.Generator().manual_seed(3))
    pipe = FakePipe(z)
    hooks = HookManager(pipe, {"inject": {"video": "t.mp4", "mask": "t.npz", "until_step": STEPS, "erode": 0}},
                        STEPS, tokens(np.ones((T, H, W), bool)))
    try:
        torch.testing.assert_close(denoise(pipe, hooks)[-1], z)   # last sigma_next is 0: exactly the target
    finally:
        hooks.remove()
    hooks = HookManager(pipe, {"inject": {"video": "t.mp4", "mask": "t.npz", "until_step": 5, "erode": 1}},
                        STEPS, tokens(known_left_half()))
    try:
        assert hooks.describe()["inject"]["known_share"] == pytest.approx(0.2)   # 2 known columns -> 1
    finally:
        hooks.remove()


def test_inject_with_tweedie_chains_and_both_come_off():
    z = torch.randn(1, 16, F, h, w, generator=torch.Generator().manual_seed(5))
    pipe = FakePipe(z)
    free = denoise(pipe)
    cfg = {"inject": {"video": "t.mp4", "mask": "t.npz", "until_step": 10}, "tweedie": {"steps": [9, 10, 30]}}
    hooks = HookManager(pipe, cfg, STEPS, tokens(known_left_half()))
    try:
        held = denoise(pipe, hooks)
        kept = sorted(hooks.tweedie)
    finally:
        hooks.remove()
    assert kept == [9, 10, 30] and not torch.allclose(held[-1], free[-1])
    assert "step" not in vars(pipe.scheduler)
    for a, b in zip(denoise(pipe), free):
        torch.testing.assert_close(a, b)


class CameraBlock(torch.nn.Module):
    """A block with ReCamMaster's camera seam: it encodes the camera it is handed (what swap_camera patches)."""

    def __init__(self):
        super().__init__()
        self.cam_encoder = torch.nn.Linear(12, 1)

    def forward(self, x, cam):
        return self.cam_encoder(cam)


def test_inject_with_the_camera_swapped_for_the_same_steps():
    """E3J: the target is held for steps 0-9 while every block reads another camera in those steps, in both CFG
    passes; from step 10 the blocks read the run's camera and the latents run free. Both come off."""
    import warnings

    torch.manual_seed(11)
    z = torch.randn(1, 16, F, h, w, generator=torch.Generator().manual_seed(9))
    pipe = FakePipe(z)
    free = denoise(pipe)                                # the injection alone must not depend on the camera swap
    pipe.dit.blocks = torch.nn.ModuleList([CameraBlock(), CameraBlock()])
    originals = [b.cam_encoder for b in pipe.dit.blocks]
    run_cam, other = torch.randn(1, F, 12), torch.randn(1, F, 12)
    until = 10
    info = tokens(known_left_half())
    info.swap_camera = other
    cfg = {"inject": {"video": "t.mp4", "mask": "t.npz", "until_step": until, "erode": 0},
           "ablation": {"mode": "swap_camera", "camera_translation_scale": 0.001, "blocks": "all",
                        "steps": list(range(until)), "branches": ["cond", "uncond"]}}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")                 # swap_camera's caution (a patch, not a removal)
        hooks = HookManager(pipe, cfg, STEPS, info)
    seen, held = [], []
    try:
        x = torch.randn(1, 16, F, h, w, generator=torch.Generator().manual_seed(0))
        for i, _t in enumerate(hooks.progress(pipe.scheduler.timesteps)):
            # two passes per step, as the pipeline: the pre-hook on block 0 counts them (cond, then uncond)
            seen.append([[float(b(x, run_cam).detach().sum()) for b in pipe.dit.blocks] for _pass in range(2)])
            v = 0.7 * x - 0.3 * torch.tanh(x)
            x = pipe.scheduler.step(v, pipe.scheduler.timesteps[i], x)
            held.append(x.clone())
        rec = hooks.describe()
    finally:
        hooks.remove()
    with torch.no_grad():
        want_run = [float(e(run_cam).sum()) for e in originals]
        want_other = [float(e(other).sum()) for e in originals]
    assert want_run != pytest.approx(want_other)
    for i, passes in enumerate(seen):
        for got in passes:                              # both CFG passes, every block
            assert got == pytest.approx(want_other if i < until else want_run), i
    m = seams.latent_known_mask(known_left_half(), (1, 16, F, h, w)).expand_as(z)
    eps = torch.randn(1, 16, F, h, w, generator=torch.Generator().manual_seed(0))
    sig = pipe.scheduler.sigmas
    for i in range(until):                              # held exactly as without the swap
        want = (1 - sig[i + 1]) * z + sig[i + 1] * eps
        torch.testing.assert_close(held[i][m], want[m])
    for i in range(STEPS):
        torch.testing.assert_close(held[i][~m], free[i][~m])
    assert rec["inject"]["applied_steps"] == list(range(until)) and rec["inject"]["into_model_max_gap"] == 0.0
    assert rec["ablation"]["mode"] == "swap_camera" and rec["ablation"]["steps"] == list(range(until))
    assert rec["ablation"]["blocks"] == [0, 1] and rec["ablation"]["camera"]["translation_scale"] == 0.001
    assert [b.cam_encoder for b in pipe.dit.blocks] == originals   # the encoders are the blocks' own again
    assert "step" not in vars(pipe.scheduler)


@pytest.mark.parametrize("bad, match", [({"until_step": 0}, "until_step"), ({"until_step": 51}, "until_step"),
                                        ({"until_step": 5, "erode": -1}, "erode"),
                                        ({"until_step": 5, "steps": [1]}, "takes")])
def test_settings_are_checked(bad, match):
    pipe = FakePipe(torch.zeros(1, 16, F, h, w))
    with pytest.raises(ValueError, match=match):
        HookManager(pipe, {"inject": {"video": "t.mp4", "mask": "t.npz", **bad}}, STEPS, tokens(known_left_half()))
    assert "step" not in vars(pipe.scheduler)


def test_inject_needs_a_target():
    pipe = FakePipe(torch.zeros(1, 16, F, h, w))
    no_target = TokenInfo(num_frames=F, per_frame=h * w, query_idx=np.arange(1), query_frame=np.zeros(1, int))
    with pytest.raises(ValueError, match="target"):
        HookManager(pipe, {"inject": {"video": "t.mp4", "mask": "t.npz", "until_step": 5}}, STEPS, no_target)


def test_stopping_after_step_10_reads_the_model_right_after_release():
    """E3I amendment 5: tweedie stop_after 10 with inject until_step 10. Step 10 is the first free step: its x0 comes
    from the latent held after step 9, the hook still checks what reached the model, then the run stops."""
    from vmem.models.hooks import EarlyStop

    z = torch.randn(1, 16, F, h, w, generator=torch.Generator().manual_seed(11))
    pipe = FakePipe(z)
    cfg = {"inject": {"video": "t.mp4", "mask": "t.npz", "until_step": 10},
           "tweedie": {"steps": [9, 10], "stop_after": 10}}
    hooks = HookManager(pipe, cfg, STEPS, tokens(known_left_half()))
    try:
        with pytest.raises(EarlyStop) as stop:
            denoise(pipe, hooks)
        rec = hooks.describe()["inject"]
        kept = sorted(hooks.tweedie)
    finally:
        hooks.remove()
    assert stop.value.step == 10 and kept == [9, 10]
    assert rec["applied_steps"] == list(range(10)) and rec["into_model_max_gap"] == 0.0
    assert "step" not in vars(pipe.scheduler)
