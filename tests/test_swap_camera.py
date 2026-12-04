"""swap_camera (E3P): chosen blocks encode another camera - the case's own requested camera with its translations
rescaled - while the rest of the model sees the run's camera. The block-level exactness on ReCamMaster's real DiTBlock
is in tests/test_ablation.py; here: the other camera comes from the data layer, the hook path runs and undoes itself
on the CPU stand-in, and swapping every block equals generating with that camera."""
import dataclasses
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from vmem.data.tokens import TokenGrid  # noqa: E402
from vmem.models.hooks import HookManager, TokenInfo  # noqa: E402

STEPS = 3


def c2w_trajectory(n=81, step=(0.3, 0.0, 0.2), turn_deg=0.5):
    """An (n, 4, 4) camera-to-world path: a slow turn about y and a steady translation."""
    out = np.tile(np.eye(4), (n, 1, 1))
    for i in range(n):
        a = np.deg2rad(turn_deg * i)
        out[i, :3, :3] = [[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]]
        out[i, :3, 3] = np.asarray(step) * i
    return out


@pytest.fixture
def case_with_trajectory(tmp_path):
    sys.path.insert(0, str(ROOT / "scripts"))
    import make_synthetic_case

    from vmem.data.cases import load_cases

    make_synthetic_case.main(["--out", str(tmp_path)])
    (case,) = load_cases(ROOT / "data" / "cases" / "synthetic.csv", str(tmp_path / "data"))
    target, reference = tmp_path / "target_c2w.npy", tmp_path / "input_c2w.npy"
    np.save(target, c2w_trajectory())
    np.save(reference, c2w_trajectory(step=(0.0, 0.0, 0.0), turn_deg=-0.7))
    return dataclasses.replace(case, camera=str(target), camera_reference=str(reference))


def swap_cfg(scale=0.25, **over):
    abl = {"mode": "swap_camera", "camera_translation_scale": scale, "blocks": [0, 1, 2], "steps": "all"}
    abl.update(over)
    return {"paths": {"recammaster_repo": ""}, "sampling": {}, "hooks": {"ablation": abl}}


def test_the_other_camera_is_the_requested_camera_with_its_translations_scaled(case_with_trajectory):
    from vmem.models.recammaster import build_token_info, case_camera

    grid = TokenGrid()
    cfg = swap_cfg(0.25)
    info = build_token_info(case_with_trajectory, cfg, grid)
    run_camera = case_camera(case_with_trajectory, cfg, grid, 1.0)
    assert info.swap_camera.shape == run_camera.shape == (1, 21, 12)
    assert info.swap_camera.dtype == run_camera.dtype == torch.bfloat16
    assert torch.equal(info.swap_camera, case_camera(case_with_trajectory, cfg, grid, 0.25))
    # rows of the flattened 3x4 relative pose: rotations (all but 3, 7, 11) unchanged, translations scaled
    rot = [i for i in range(12) if i not in (3, 7, 11)]
    assert torch.equal(info.swap_camera[..., rot], run_camera[..., rot])
    assert not torch.equal(info.swap_camera[..., [3, 7, 11]], run_camera[..., [3, 7, 11]])
    np.testing.assert_allclose(info.swap_camera[..., [3, 7, 11]].float().numpy(),
                               0.25 * run_camera[..., [3, 7, 11]].float().numpy(), rtol=1e-2, atol=1e-3)


def test_swap_camera_settings_are_checked(case_with_trajectory):
    from vmem.models.recammaster import build_token_info

    grid = TokenGrid()
    for bad in (None, 0, -1.0, True, "0.18"):
        with pytest.raises(ValueError, match="camera_translation_scale > 0"):
            build_token_info(case_with_trajectory, swap_cfg(bad), grid)
    same = swap_cfg(0.5)
    same["sampling"]["camera_translation_scale"] = 0.5
    with pytest.raises(ValueError, match="baseline run"):
        build_token_info(case_with_trajectory, same, grid)
    embedding = dataclasses.replace(case_with_trajectory, camera_reference=None,
                                    camera=str(Path(case_with_trajectory.source_video).parent / "target_c2w.npy"))
    with pytest.raises(ValueError, match="c2w trajectories only"):
        build_token_info(embedding, swap_cfg(0.25), grid)            # a (21, 12) embedding cannot be rescaled


def _stand_in():
    from vmem.models.tiny_recammaster import LATENT_HEIGHT, LATENT_WIDTH, TinyPipeline, load_pipeline

    pipe, _ = load_pipeline({"model": {"loader": "vmem.models.tiny_recammaster:load_pipeline", "layers": 4}})
    per = LATENT_HEIGHT * LATENT_WIDTH
    return pipe, per, TinyPipeline


def _run(pipe, camera, hooks=None):
    frames = pipe(prompt=["a square"], negative_prompt="", source_video=torch.zeros(1, 3, 81, 48, 80),
                  target_camera=camera, cfg_scale=5.0, num_inference_steps=STEPS, seed=0,
                  progress_bar_cmd=None if hooks is None else hooks.progress, height=48, width=80, num_frames=81)
    return np.stack([np.asarray(f.convert("RGB"), dtype=np.uint8) for f in frames])


def test_swapping_every_block_equals_generating_with_the_other_camera_on_the_stand_in():
    """The hook path on the CPU stand-in. The stand-in hands its blocks one pose broadcast over the sequence, so the
    other camera is given in that form here; on ReCamMaster the blocks receive the pipeline's (1, 21, 12) camera."""
    pipe, per, tiny = _stand_in()
    torch.manual_seed(3)
    run_cam, other = torch.zeros(1, 21, 12), torch.randn(1, 21, 12)
    tokens = TokenInfo(num_frames=21, per_frame=per, query_idx=np.arange(1), query_frame=np.zeros(1, int),
                       swap_camera=tiny._camera(other, 2 * 21 * per))
    base, want = _run(pipe, run_cam), _run(pipe, other)
    spec = {"mode": "swap_camera", "camera_translation_scale": 0.25, "steps": "all", "branches": ["cond", "uncond"]}
    out = {}
    for name, blocks in (("all", "all"), ("prefix", [0, 1])):
        hooks = HookManager(pipe, {"ablation": {**spec, "blocks": blocks}}, STEPS, tokens)
        try:
            out[name] = _run(pipe, run_cam, hooks)
            rec = hooks.describe()["ablation"]
        finally:
            hooks.remove()
        assert rec["mode"] == "swap_camera" and rec["camera"]["translation_scale"] == 0.25
    np.testing.assert_array_equal(out["all"], want)
    assert not np.array_equal(out["prefix"], base) and not np.array_equal(out["prefix"], want)
    np.testing.assert_array_equal(_run(pipe, run_cam), base)            # nothing left behind


def test_the_hook_refuses_a_swap_without_its_camera_or_a_scale_on_another_mode():
    pipe, per, _ = _stand_in()
    tokens = TokenInfo(num_frames=21, per_frame=per, query_idx=np.arange(1), query_frame=np.zeros(1, int))
    spec = {"mode": "swap_camera", "camera_translation_scale": 0.25, "blocks": [0], "steps": "all"}
    with pytest.raises(ValueError, match="needs the other camera"):
        HookManager(pipe, {"ablation": spec}, STEPS, tokens)
    with pytest.raises(ValueError, match="camera_translation_scale > 0"):
        HookManager(pipe, {"ablation": {**spec, "camera_translation_scale": None}}, STEPS, tokens)
    with pytest.raises(ValueError, match="applies to swap_camera only"):
        HookManager(pipe, {"ablation": {"mode": "zero_camera", "camera_translation_scale": 0.25, "blocks": [0],
                                        "steps": "all"}}, STEPS, tokens)
