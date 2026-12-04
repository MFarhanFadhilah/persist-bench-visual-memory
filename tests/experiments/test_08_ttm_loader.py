"""experiments/08_scaling_ablations/scripts/ttm_loader.py: the Time-to-Move rule, the guided scheduler step (still reachable after a hook
wraps it, as vmem's Tweedie hook does), the latent mask, and the per-clip lookup on a small stand-in pipeline."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
_spec = importlib.util.spec_from_file_location("hans_e1_ttm_loader", Path(__file__).resolve().parents[2] / "experiments/08_scaling_ablations/scripts/ttm_loader.py")
tl = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tl)


class Sched:
    """Rectified flow like diffsynth's FlowMatchScheduler: x + v * (sigma_next - sigma), sigma_0 = 1."""

    def __init__(self, steps=10):
        self.sigmas = torch.linspace(1.0, 0.0, steps + 1)[:steps]
        self.timesteps = self.sigmas * 1000

    def step(self, model_output, timestep, sample, **_):
        i = int(torch.argmin((self.timesteps - torch.as_tensor(timestep).float()).abs()))
        nxt = 0.0 if i + 1 >= len(self.sigmas) else float(self.sigmas[i + 1])
        return sample + model_output * (nxt - float(self.sigmas[i]))


def test_rule_starts_from_the_guide_then_pins_only_the_covered_region():
    sig = torch.linspace(1, 0, 11)[:10]
    guide, noise = torch.full((1, 2, 3), 5.0), torch.zeros(1, 2, 3)
    mask = torch.tensor([[[1.0, 0.0, 1.0]]])
    prev = torch.full((1, 2, 3), -1.0)
    assert torch.equal(tl.guided(prev, 0, sig, guide, mask, noise, 2, 5), prev)            # before the start
    start = tl.guided(prev, 1, sig, guide, mask, noise, 2, 5)                               # after step tweak - 1
    assert torch.allclose(start, (1 - sig[2]) * guide)
    pinned = tl.guided(prev, 3, sig, guide, mask, noise, 2, 5)
    assert torch.allclose(pinned[..., 0], (1 - sig[4]) * guide[..., 0]) and torch.equal(pinned[..., 1], prev[..., 1])
    assert torch.equal(tl.guided(prev, 5, sig, guide, mask, noise, 2, 5), prev)            # free from tstrong on


def test_guided_step_survives_a_hook_and_records_the_noise():
    s = Sched()
    tl.install_guided_step(s)
    orig = s.step                                       # what vmem's Tweedie hook captures, then wraps
    s.step = lambda v, t, x, **kw: orig(v, t, x, **kw)
    guide = torch.full((1, 1, 2), 3.0)
    s._ttm = {"guide": guide, "mask": torch.ones(1, 1, 2), "noise": None, "tweak": 1, "tstrong": 3}
    x = torch.randn(1, 1, 2)
    noise = x.clone()
    for i, t in enumerate(s.timesteps):
        x = s.step(torch.zeros_like(x), t, x)
        if i == 0:
            assert torch.allclose(x, (1 - s.sigmas[1]) * guide + s.sigmas[1] * noise)
    assert torch.equal(s._ttm["noise"], noise)
    del s.step                                          # the hook removes its wrapper; the guided class step remains
    assert type(s).__name__ == "GuidedSched"


def test_latent_mask_shape_and_frames():
    m = np.zeros((81, 480, 832), bool)
    m[0, :240] = True                                   # frame 0: top half covered
    m[5:9] = True                                       # frames 5-8 -> latent frame 2 (sampled at frame 5)
    lm = tl.latent_mask(m)
    assert tuple(lm.shape) == (1, 1, 21, 60, 104)
    assert lm[0, 0, 0, :30].all() and not lm[0, 0, 0, 30:].any()
    assert lm[0, 0, 2].all() and not lm[0, 0, 1].any()


class FakePipe:
    """The call shape of WanVideoReCamMasterPipeline at toy size: VAE encode, a loop of scheduler steps."""

    def __init__(self):
        self.scheduler, self.torch_dtype, self.device = Sched(10), torch.float32, "cpu"

    def load_models_to_device(self, names):
        pass

    def encode_video(self, video, **_):
        return torch.full((1, 16, 21, 60, 104), 2.0)

    def __call__(self, *, prompt, seed=0, **_):
        g = torch.Generator().manual_seed(seed)
        x = torch.randn((1, 16, 21, 60, 104), generator=g)
        for t in self.scheduler.timesteps:
            x = self.scheduler.step(torch.zeros_like(x), t, x)
        return x


def test_install_guides_only_clips_in_the_registry(tmp_path, monkeypatch):
    import vmem.data.inputs as inputs

    monkeypatch.setattr(inputs, "load_source_video", lambda path, grid: torch.zeros(3, 81, 480, 832))
    np.savez_compressed(tmp_path / "m.npz", masks=np.ones((81, 480, 832), bool))
    cfg = {"sampling": {"num_frames": 81, "height": 480, "width": 832}}
    reg = {tl.prompt_key(["guided case"]): {"uid": "u", "video": "v.mp4", "mask": str(tmp_path / "m.npz")}}
    p = FakePipe()
    tl.install(p, reg, tweak=2, tstrong=5, cfg=cfg)
    plain = p(prompt=["other case"], seed=0)
    ref = FakePipe()(prompt=["other case"], seed=0)
    assert torch.equal(plain, ref)                      # no guide: exactly plain sampling
    guided = p(prompt=["guided case"], seed=0)
    noise = torch.randn((1, 16, 21, 60, 104), generator=torch.Generator().manual_seed(0))
    sigma = float(p.scheduler.sigmas[5])                # last pinned level (tstrong 5); zero velocity keeps it
    assert torch.allclose(guided, (1 - sigma) * 2.0 + sigma * noise, atol=1e-5)
    assert p.scheduler._ttm is None


@pytest.mark.parametrize("masked_start", [False, True])
def test_start_step_whole_latent_or_covered_region_only(masked_start):
    sig = torch.linspace(1, 0, 11)[:10]
    guide, noise = torch.full((1, 2, 3), 5.0), torch.zeros(1, 2, 3)
    mask = torch.tensor([[[1.0, 0.0, 1.0]]])
    prev = torch.full((1, 2, 3), -1.0)
    start = tl.guided(prev, 1, sig, guide, mask, noise, 2, 5, masked_start=masked_start)   # after step tweak - 1
    ref = (1 - sig[2]) * guide
    assert torch.allclose(start[..., 0], ref[..., 0]) and torch.allclose(start[..., 2], ref[..., 2])
    if masked_start:
        assert torch.equal(start[..., 1], prev[..., 1])          # uncovered: the model's own latent
    else:
        assert torch.allclose(start[..., 1], ref[..., 1])        # default: the whole latent from the guide
    pinned = tl.guided(prev, 3, sig, guide, mask, noise, 2, 5, masked_start=masked_start)
    assert torch.equal(pinned, tl.guided(prev, 3, sig, guide, mask, noise, 2, 5))   # later steps unchanged
    assert torch.equal(tl.guided(prev, 0, sig, guide, mask, noise, 2, 5, masked_start=masked_start), prev)


@pytest.mark.parametrize("masked_start", [False, True])
def test_install_masked_start_end_to_end(tmp_path, monkeypatch, masked_start):
    import vmem.data.inputs as inputs

    monkeypatch.setattr(inputs, "load_source_video", lambda path, grid: torch.zeros(3, 81, 480, 832))
    m = np.zeros((81, 480, 832), bool)
    m[:, :, :416] = True                                # the guide covers the left half of every frame
    np.savez_compressed(tmp_path / "m.npz", masks=m)
    cfg = {"sampling": {"num_frames": 81, "height": 480, "width": 832}}
    reg = {tl.prompt_key(["guided case"]): {"uid": "u", "video": "v.mp4", "mask": str(tmp_path / "m.npz")}}
    p = FakePipe()
    tl.install(p, reg, tweak=2, tstrong=5, cfg=cfg, masked_start=masked_start)
    out = p(prompt=["guided case"], seed=0)
    noise = torch.randn((1, 16, 21, 60, 104), generator=torch.Generator().manual_seed(0))
    sigma = float(p.scheduler.sigmas[5])
    left, right = out[..., :52], out[..., 52:]
    assert torch.allclose(left, (1 - sigma) * 2.0 + sigma * noise[..., :52], atol=1e-5)   # covered: guided
    if masked_start:
        assert torch.allclose(right, noise[..., 52:], atol=1e-5)    # zero velocity: never left the starting noise
    else:
        assert torch.allclose(right, (1 - float(p.scheduler.sigmas[2])) * 2.0
                              + float(p.scheduler.sigmas[2]) * noise[..., 52:], atol=1e-5)  # started from the guide


def test_load_pipeline_default_keeps_masked_start_off(tmp_path, monkeypatch):
    reg = tmp_path / "g.json"
    reg.write_text("{}")
    cfg = {"model": {"ttm": {"registry": str(reg), "tweak_index": 2, "tstrong_index": 5,
                             "base_loader": "hans_e1_ttm_loader:_fake_base"}},
           "sampling": {"num_frames": 81, "height": 480, "width": 832}}
    import sys
    monkeypatch.setitem(sys.modules, "hans_e1_ttm_loader", tl)
    monkeypatch.setattr(tl, "_fake_base", lambda cfg: (FakePipe(), {}), raising=False)
    _, info = tl.load_pipeline(cfg)
    assert info["ttm"]["masked_start"] is False
    cfg["model"]["ttm"]["masked_start"] = True
    _, info = tl.load_pipeline(cfg)
    assert info["ttm"]["masked_start"] is True
