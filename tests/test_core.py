"""Fast tests that need no GPU and no torch."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from vmem import runlog  # noqa: E402
from vmem.analysis.stats import binom_two_sided, cohen_kappa, mcnemar_exact, sign_test  # noqa: E402
from vmem.config import apply_overrides, config_hash, load_config  # noqa: E402
from vmem.data.tokens import (  # noqa: E402
    TokenGrid,
    crop_resize_mask,
    latent_frames_from_video_frames,
    mask_to_token_grid,
    parse_frame_ranges,
    select_query_tokens,
    source_object_key_mask,
)
from vmem.storage import write_json_to_volume  # noqa: E402


# ---------------------------------------------------------------- config
def test_inherit_and_override():
    cfg = load_config(ROOT / "configs/e1_ablation.yaml", ["sampling.seed=3", "compute.max_usd=9"])
    assert cfg["experiment"] == "E1"
    assert cfg["sampling"]["steps"] == 50          # inherited
    assert cfg["sampling"]["seed"] == 3            # overridden
    assert cfg["paths"]["persist_root"] == "/workspace"


def test_hash_ignores_paths_and_budget():
    cfg = load_config(ROOT / "configs/smoke.yaml")
    h = config_hash(cfg)
    assert config_hash(apply_overrides(cfg, ["paths.persist_root=/x", "compute.max_usd=5"])) == h
    assert config_hash(apply_overrides(cfg, ["sampling.seed=1"])) != h


@pytest.mark.parametrize("name", sorted(p.name for p in (ROOT / "configs").glob("*.yaml")))
def test_all_configs_load(name):
    cfg = load_config(ROOT / "configs" / name)
    for k in ("paths", "model", "sampling", "compute", "cases"):
        assert k in cfg


# ---------------------------------------------------------------- tokens
def test_grid_facts():
    g = TokenGrid()
    assert (g.f, g.h, g.w, g.per_frame, g.seq_len) == (21, 30, 52, 1560, 65520)
    assert g.video_frames_of_latent_frame(0) == [0]
    assert g.video_frames_of_latent_frame(1) == [1, 2, 3, 4]
    assert g.video_frames_of_latent_frame(20) == [77, 78, 79, 80]
    assert all(g.latent_frame_of_video_frame(t) == k
               for k in range(21) for t in g.video_frames_of_latent_frame(k))
    assert g.token(0, 0, 0, source=True) == 21 * 1560


def test_frame_ranges():
    assert parse_frame_ranges("1-3, 7") == [1, 2, 3, 7]
    assert parse_frame_ranges("") == []
    assert latent_frames_from_video_frames([0, 1, 4, 5], TokenGrid()) == [0, 1, 2]


def test_mask_pipeline():
    g = TokenGrid()
    m = np.zeros((81, 720, 1280), bool)
    m[:, 0:360, 0:640] = True                         # top-left quarter
    r = crop_resize_mask(m, 480, 832)
    assert r.shape == (81, 480, 832)
    grid = mask_to_token_grid(r, g)
    assert grid.shape == (21, 30, 52)
    assert grid[:, :14, :25].all() and not grid[:, 16:, 27:].any()
    idx, fr = select_query_tokens(grid, g, frames=[3, 4], max_tokens=10)
    assert len(idx) == 10 and set(fr) <= {3, 4}
    assert all(3 * 1560 <= i < 5 * 1560 for i in idx)
    key = source_object_key_mask(grid, g)
    assert key.shape == (65520,) and not key[: 21 * 1560].any() and key[21 * 1560:].sum() == grid.sum()


# ---------------------------------------------------------------- logs
def test_manifest_merge_and_budget(tmp_path):
    vol, stage, out = tmp_path / "vol", tmp_path / "stage", tmp_path / "repo_logs"
    for i, st in enumerate(["done", "failed"]):
        rid = runlog.make_run_id("E0", "baseline", f"case{i}", 0)
        write_json_to_volume(runlog.manifest_dir(vol) / f"{rid}.json",
                             {"run_id": rid, "status": st, "minutes": 12.0, "started_at": f"t{i}"}, stage)
    write_json_to_volume(runlog.spend_dir(vol) / "s1.json",
                         {"session_id": "s1", "date": "2026-10-16", "usd": 5.5}, stage)
    assert runlog.is_done(vol, runlog.make_run_id("E0", "baseline", "case0", 0))
    assert not runlog.is_done(vol, runlog.make_run_id("E0", "baseline", "case1", 0))
    res = runlog.merge(vol, out)
    assert len(res["manifest"]) == 2 and (out / "manifest.csv").exists()
    rep = runlog.budget_report(res["spend"])
    assert "$5.50 of $20.00" in rep and "OVER CAP" in rep      # week-1 cap is $5.00


# ---------------------------------------------------------------- stats
def test_stats():
    assert binom_two_sided(0, 6) == pytest.approx(2 / 64)
    assert sign_test([1, 1, 1, 1, 1, 1])["p_two_sided"] == pytest.approx(2 / 64)
    assert mcnemar_exact(6, 0)["p_two_sided"] == pytest.approx(2 / 64)
    k = cohen_kappa([1, 1, 0, 0], [1, 1, 0, 0])
    assert k["kappa"] == 1 and k["agreement"] == 1


# ---------------------------------------------------------------- runner
def test_dry_run_smoke(capsys):
    from vmem.experiments.run import main
    assert main(["--config", str(ROOT / "configs/smoke.yaml"), "--dry-run",
                 "--set", "paths.persist_root=/nonexistent"]) == 0
    assert "1 to run" in capsys.readouterr().out


def test_e1_expands_ten_groups(tmp_path):
    from vmem.data.cases import Case
    from vmem.experiments.run import estimate_minutes, expand_jobs
    cfg = load_config(ROOT / "configs/e1_ablation.yaml")
    cases = [Case(f"u{i}", "static", "dev", "p", "v.mp4", "preset:1") for i in range(8)]
    jobs = expand_jobs(cfg, cases)
    assert len(jobs) == 80
    groups = sorted({tuple(j.cfg["hooks"]["ablation"]["blocks"]) for j in jobs})
    assert groups[0] == (0, 1, 2) and groups[-1] == (27, 28, 29) and len(groups) == 10
    assert len({j.run_id for j in jobs}) == 80
    cfg2 = apply_overrides(cfg, ["hooks.tweedie.stop_after=19"])
    full, part = estimate_minutes(expand_jobs(cfg, cases)[0]), estimate_minutes(expand_jobs(cfg2, cases)[0])
    assert part < 0.5 * full


def test_empty_uid_list_refused(tmp_path):
    from vmem.experiments.run import main
    cfg = tmp_path / "empty.yaml"
    cfg.write_text(f"inherit: {ROOT / 'configs/base.yaml'}\nexperiment: t\n"
                   "cases:\n  table: data/cases/dev.csv\n  uids: []\n")
    with pytest.raises(ValueError, match="empty list"):
        main(["--config", str(cfg), "--dry-run"])


def test_e0_waits_for_case_media():
    """E0 uids are filled; the dry run plans, a real run refuses until media paths exist."""
    from vmem.experiments.run import main
    assert main(["--config", str(ROOT / "configs/e0_baseline.yaml"), "--dry-run"]) == 0
    assert main(["--config", str(ROOT / "configs/e0_baseline.yaml"), "--yes"]) == 2


def test_an_unidentifiable_commit_is_unknown_not_empty(tmp_path):
    """A clip that cannot name the code that produced it must say so (AGENTS.md rule 10).

    subprocess.run does not raise on a non-zero exit, so this used to record "".
    """
    from vmem.experiments.run import git_commit

    assert git_commit(tmp_path) == "unknown"          # a directory that is not a repo
    assert git_commit(tmp_path / "nope") == "unknown"  # a path that does not exist
    assert git_commit(ROOT).startswith(("unknown",)) or len(git_commit(ROOT)) >= 12
