"""experiments/08_scaling_ablations/scripts/p3_prepare.py on synthetic tables and guides: the table, the registry and the rule (b) gate."""
import importlib.util
import json
from pathlib import Path

import pandas as pd
import pytest

_spec = importlib.util.spec_from_file_location("hans_e1_p3_prepare", Path(__file__).resolve().parents[2] / "experiments/08_scaling_ablations/scripts/p3_prepare.py")
pp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pp)

DEV = ["Travel_Events_dev0000000a_0000001_obj_0000", "Travel_Events_dev0000000b_0000001_obj_0000"]
SPARE = ["Comedy_spare00000a_0000002_obj_0001", "Comedy_spare00000b_0000002_obj_0001"]


def _world(tmp_path, spare_prompts=("A snowy slope.", "A city street.")):
    data = tmp_path / "data"
    for u in DEV + SPARE:
        d = data / "static" / u
        d.mkdir(parents=True)
        (d / "source.mp4").write_bytes(b"x")
        (d / "case.json").write_text(json.dumps({"hidden_frames": "60-80"}))
    rel = lambda u, f: f"static/{u}/{f}"  # noqa: E731
    dev = pd.DataFrame({"uid": DEV + ["Other_x_0000001_obj_0000"], "subset": "static", "split": "dev",
                        "prompt": "", "source_video": [rel(u, "source.mp4") for u in DEV] + ["x"],
                        "camera": "c", "source_mask": "m", "reference_mask": "r", "hidden_frames": "55-80",
                        "pool": "positive", "camera_reference": "i"})
    dev.to_csv(tmp_path / "dev.csv", index=False)
    pd.DataFrame({"uid": DEV, "caption_raw": ["raw a", "raw b"], "caption_final": ["A park.", ""]}).to_csv(
        tmp_path / "captions.csv", index=False)
    pd.DataFrame({"uid": SPARE, "prompt": list(spare_prompts), "prompt_source": "x"}).to_csv(
        tmp_path / "p3_captions.csv", index=False)
    cases = pd.DataFrame({"uid": DEV + SPARE, "source": ["dev"] * 2 + ["spare"] * 2,
                          "stratum": ["lost", "kept", "lost", "kept"]})
    return data, cases


def _table(tmp_path, data, cases):
    return pp.table(data, cases, tmp_path / "dev.csv", tmp_path / "captions.csv", tmp_path / "p3_captions.csv")


def test_table_rows_prompts_and_sources(tmp_path):
    data, cases = _world(tmp_path)
    t = _table(tmp_path, data, cases)
    assert t.uid.tolist() == DEV + SPARE
    assert t.set_index("uid").prompt.to_dict() == {DEV[0]: "A park.", DEV[1]: "raw b", SPARE[0]: "A snowy slope.",
                                                   SPARE[1]: "A city street."}
    assert t.set_index("uid").hidden_frames[SPARE[0]] == "60-80"        # from case.json, not a guess
    assert (t[t.uid.isin(SPARE)].split == "spare").all()
    assert t[t.uid.isin(SPARE)].prompt_source.str.contains("p3_captions.csv").all()
    assert t.source_video.tolist() == [f"static/{u}/source.mp4" for u in DEV + SPARE]


def test_table_refuses_a_repeated_prompt(tmp_path):
    data, cases = _world(tmp_path, spare_prompts=("A park.", "A city street."))
    with pytest.raises(SystemExit, match="different prompts"):
        _table(tmp_path, data, cases)


def test_registry_keys_every_case_on_its_prompt(tmp_path):
    data, cases = _world(tmp_path)
    t = _table(tmp_path, data, cases)
    guides = tmp_path / "ttm"
    with pytest.raises(SystemExit, match="guide missing"):
        pp.registry(t, guides)
    for u in t.uid:
        (guides / u).mkdir(parents=True)
        (guides / u / "warp.mp4").write_bytes(b"v")
        (guides / u / "warp_mask.npz").write_bytes(b"m")
    reg = pp.registry(t, guides)
    assert len(reg) == 4
    assert reg[pp.prompt_key(" A park. ")]["uid"] == DEV[0]


def test_gate_names_cases_at_the_edge_or_without_a_guide(tmp_path):
    for u, edge in ((DEV[0], False), (DEV[1], True), (SPARE[0], False)):
        (tmp_path / u).mkdir()
        (tmp_path / u / "warp.json").write_text(json.dumps({"depth_scale": 1.2, "scale_sharpness": 2.0,
                                                            "scale_at_edge": edge}))
    t, bad = pp.gate(tmp_path, DEV + SPARE)
    assert bad == [DEV[1], SPARE[1]]
    assert t.set_index("uid").guide[SPARE[1]] == "MISSING"
    _, ok = pp.gate(tmp_path, [DEV[0], SPARE[0]])
    assert ok == []
