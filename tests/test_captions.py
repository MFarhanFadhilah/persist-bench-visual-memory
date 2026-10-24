"""Captions (H2): generate with a fake captioner, recheck sheet, the edit rules, and prepare filling
the prompt column and case.json. No network: the Gemini client is never constructed here."""
import json
import re
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from vmem.data import captions as caps  # noqa: E402


class FakeCaptioner:
    def __init__(self):
        self.calls = []

    def caption(self, video, instruction):
        self.calls.append(Path(video))
        uid = Path(video).parent.name
        return f"A man walks past a red car on a sunny street ({uid}).  ", "fake-model-001"


@pytest.fixture
def work(tmp_path, monkeypatch):
    shutil.copytree(ROOT / "data/cases", tmp_path / "data/cases")
    (tmp_path / "data/cases/captions.csv").unlink(missing_ok=True)
    s = tmp_path / "data/cases/caption_settings.yaml"
    s.write_text(re.sub(r"(?m)^model:.*$", "model: fake-model", s.read_text()))
    monkeypatch.chdir(tmp_path)
    media = tmp_path / "media"
    for t in caps.TABLES:
        for r in pd.read_csv(tmp_path / "data/cases" / t).itertuples():
            (media / r.subset / r.uid).mkdir(parents=True, exist_ok=True)
            (media / r.subset / r.uid / "source.mp4").write_bytes(b"x")
    return tmp_path, media


def test_settings_refuse_a_placeholder_model(tmp_path):
    p = tmp_path / "s.yaml"
    p.write_text("tool: gemini\nmodel: TODO-exact-model-id\ninstruction_file: i.txt\n")
    with pytest.raises(SystemExit):
        caps.load_settings(p)


def test_generate_skips_done_cases_and_uses_only_the_input_video(work):
    _, media = work
    st, fake = caps.load_settings(), FakeCaptioner()
    df = caps.generate(media, fake, st, limit=3)
    assert len(df) == 3 and set(df.model) == {"fake-model"} and set(df.model_version) == {"fake-model-001"}
    assert all(p.name == "source.mp4" for p in fake.calls)           # never the reference view
    assert (df.caption_final == "").all() and df.caption_raw.str.endswith(").").all()  # whitespace normalised
    caps.generate(media, fake, st)
    assert len(fake.calls) == 34                                      # the 3 were not recaptioned
    assert len(caps.read_captions()) == 34 and len(set(caps.read_captions().instruction_sha256)) == 1


def test_generate_refuses_mixing_methods(work):
    _, media = work
    caps.generate(media, FakeCaptioner(), caps.load_settings(), limit=1)
    other = caps.Settings("gemini", "another-model", 0.0, caps.load_settings().instruction_file)
    with pytest.raises(SystemExit):
        caps.generate(media, FakeCaptioner(), other)


class FailingCaptioner(FakeCaptioner):
    def __init__(self, fail_on):
        super().__init__()
        self.fail_on = fail_on

    def caption(self, video, instruction):
        if len(self.calls) + 1 == self.fail_on:
            raise RuntimeError("service down")
        return super().caption(video, instruction)


def test_generate_saves_as_it_goes_and_a_rerun_does_the_rest(work):
    _, media = work
    st = caps.load_settings()
    with pytest.raises(RuntimeError):
        caps.generate(media, FailingCaptioner(fail_on=3), st)
    assert len(caps.read_captions()) == 2                             # the first 2 were kept
    again = FakeCaptioner()
    caps.generate(media, again, st)
    assert len(again.calls) == 32 and len(caps.read_captions()) == 34


class Busy(Exception):
    def __init__(self, code):
        super().__init__(code)
        self.code = code


def _flaky(codes):
    """A call that raises Busy(code) for each code in turn, then returns "ok"."""
    calls = []

    def call():
        calls.append(1)
        if len(calls) <= len(codes):
            raise Busy(codes[len(calls) - 1])
        return "ok"
    return call, calls


def test_retry_busy_retries_503_and_429_then_succeeds():
    waits = []
    call, calls = _flaky([503, 429])
    assert caps.retry_busy(call, sleep=waits.append) == "ok"
    assert len(calls) == 3 and waits == [10, 20]


def test_retry_busy_does_not_retry_other_errors():
    waits = []
    call, calls = _flaky([404])
    with pytest.raises(Busy):
        caps.retry_busy(call, sleep=waits.append)
    assert len(calls) == 1 and waits == []


def test_retry_busy_gives_up_after_the_last_wait():
    waits = []
    call, calls = _flaky([503] * 6)
    with pytest.raises(Busy):
        caps.retry_busy(call, sleep=waits.append)
    assert len(calls) == 6 and waits == [10, 20, 40, 80, 160]


def test_gemini_caption_retries_and_always_deletes_the_upload(tmp_path):
    pytest.importorskip("google.genai")
    from types import SimpleNamespace

    class Client:
        def __init__(self, codes):
            self.generate, self.calls = _flaky(codes)
            self.deleted = []
            self.files = SimpleNamespace(
                upload=lambda file: SimpleNamespace(name="files/x", state=SimpleNamespace(name="ACTIVE")),
                delete=lambda name: self.deleted.append(name))
            self.models = SimpleNamespace(generate_content=lambda **kw: SimpleNamespace(
                text=self.generate(), model_version="m-001"))

    def captioner(codes):
        g = caps.GeminiCaptioner.__new__(caps.GeminiCaptioner)
        g.client, g.model, g.temperature, g.sleep = Client(codes), "m", 0.0, lambda s: None
        return g

    ok = captioner([503])
    assert ok.caption(tmp_path / "v.mp4", "describe") == ("ok", "m-001")
    assert len(ok.client.calls) == 2 and ok.client.deleted == ["files/x"]
    bad = captioner([404])
    with pytest.raises(Busy):
        bad.caption(tmp_path / "v.mp4", "describe")
    assert len(bad.client.calls) == 1 and bad.client.deleted == ["files/x"]


def test_mentions():
    assert caps.mentions("A red car parks.", "car") and caps.mentions("Two cars", "car")
    assert not caps.mentions("A cart rolls by", "car") and not caps.mentions("anything", "")
    assert caps.mentions("three puppies", "puppy")


def test_mentions_uses_the_synonym_file():
    syn = caps.load_synonyms()
    assert {"person", "man", "women", "pedestrians", "children"} <= set(syn["person"])
    assert caps.mentions("A woman walks her dog.", "person") and caps.mentions("Pedestrians cross.", "person")
    assert not caps.mentions("A dog walks alone.", "person")
    assert caps.mentions("Snow-draped pine trees fill the ridge.", "snow-covered pine tree")
    assert caps.mentions("Black metal streetlights line it.", "street light")
    assert caps.mentions("A street-light flickers.", "street light")         # a space matches a hyphen
    assert caps.mentions("A man walks.", "Person")                            # names are case-insensitive
    assert caps.mentions("three puppies", "puppy", syn)                       # not listed: old rule
    custom = {"car": ["automobile"]}
    assert caps.mentions("an automobile", "car", custom) and not caps.mentions("a car", "car", custom)


def test_every_object_in_the_sheet_has_synonyms():
    names = set(pd.read_csv(ROOT / "data/cases/captions_recheck.csv", keep_default_na=False).object_name)
    assert names <= set(caps.load_synonyms(ROOT / "data/cases/object_synonyms.yaml"))


def _filled_sheet(work, edit=None, object_name="car"):
    _, media = work
    caps.generate(media, FakeCaptioner(), caps.load_settings())
    c = caps.read_captions()
    names = pd.Series([object_name] * len(c), index=pd.MultiIndex.from_frame(c[["subset", "uid"]]))
    sheet = caps.make_sheet(names, ["farhan", "jiwon", "shifeng"])
    assert set(sheet.object_mentioned_auto) == {"y"}
    sheet["object_mentioned"] = "y"
    for r in ("farhan", "jiwon", "shifeng"):
        sheet[f"{r}_factual_error"] = "n"
    if edit:
        edit(sheet)
    sheet.to_csv(caps.SHEET, index=False)
    return sheet


def test_apply_without_edits_finalises_raw_text(work):
    _filled_sheet(work)
    c = caps.apply_sheet()
    assert (c.caption_final == c.caption_raw).all() and set(c.edited) == {"no"} and set(c.object_mentioned) == {"yes"}


def test_apply_accepts_a_factual_fix(work):
    def fix(s):
        s.loc[0, "farhan_factual_error"] = "y"
        s.loc[0, "fix_text"] = s.loc[0, "caption_raw"].replace("sunny", "cloudy")
        s.loc[0, "edit_reason"] = "the sky is overcast"
    _filled_sheet(work, fix)
    c = caps.apply_sheet()
    row = c[c.edited == "yes"].iloc[0]
    assert "cloudy" in row.caption_final and row.edit_reason == "the sky is overcast"


@pytest.mark.parametrize("bad", ["removes_object", "no_reason", "no_error_marked", "missing_vote"])
def test_apply_refuses_bad_edits(work, bad):
    def edit(s):
        if bad == "missing_vote":
            s.loc[0, "jiwon_factual_error"] = ""
            return
        s.loc[0, "farhan_factual_error"] = "n" if bad == "no_error_marked" else "y"
        txt = s.loc[0, "caption_raw"]
        # "vehicle" counts as mentioning a car (object_synonyms.yaml), so remove the car outright
        s.loc[0, "fix_text"] = txt.replace(" past a red car", "") if bad == "removes_object" \
            else txt.replace("sunny", "cloudy")
        s.loc[0, "edit_reason"] = "" if bad == "no_reason" else "fix"
    _filled_sheet(work, edit)
    with pytest.raises(SystemExit):
        caps.apply_sheet()


@pytest.mark.parametrize("old, new, refused", [
    ("A man walks", "Leaves blow", True),          # removing "a man" from a person case
    ("A man walks", "Pedestrians walk", False),    # a synonym swap keeps the mention: allowed
])
def test_apply_guards_person_mentions_by_synonym(work, old, new, refused):
    def edit(s):
        s.loc[0, "farhan_factual_error"] = "y"
        s.loc[0, "fix_text"] = s.loc[0, "caption_raw"].replace(old, new)
        s.loc[0, "edit_reason"] = "fix"
    _filled_sheet(work, edit, object_name="person")                 # asserts "a man" counts as mentioned
    if refused:
        with pytest.raises(SystemExit, match="changes whether 'person' is mentioned"):
            caps.apply_sheet()
    else:
        assert caps.apply_sheet().edited.eq("yes").sum() == 1


def test_api_key_from_env_file_never_required_in_code(tmp_path, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(SystemExit):
        caps.api_key(env_file=tmp_path / ".env")
    (tmp_path / ".env").write_text("# comment\nGEMINI_API_KEY='abc123'\n")
    assert caps.api_key(env_file=tmp_path / ".env") == "abc123"


def test_prepare_fills_prompt_and_case_json(tmp_path, monkeypatch):
    pytest.importorskip("imageio_ffmpeg")
    from test_prepare import write_case  # the synthetic archive builder
    from vmem.data import prepare
    from vmem.data.archive import load_masks
    from vmem.data.visibility import make_dict

    work = tmp_path / "repo"
    shutil.copytree(ROOT / "data/cases", work / "data/cases")
    monkeypatch.chdir(work)
    cases = pd.concat([pd.read_csv(work / "data/cases" / t) for t in prepare.TABLES])
    archive, vis = tmp_path / "archive", tmp_path / "vis"
    for s, u in zip(cases.subset, cases.uid):
        write_case(archive, s, u, n=61, exit_at=40, turn=30.0)
        n = len(load_masks(archive / s / u / "input/masks.npz"))
        (vis / s / u).mkdir(parents=True)
        np.save(vis / s / u / "visibility_dict.npy", make_dict(n, 0.3, 0.1), allow_pickle=True)
    # one reviewed caption, one generated but not yet reviewed
    first, second = cases.iloc[0], cases.iloc[1]
    rows = []
    for r, final in ((first, "A reviewed caption."), (second, "")):
        rows.append({**{c: "" for c in caps.COLUMNS}, "subset": r.subset, "uid": r.uid, "tool": "gemini",
                     "model": "fake", "temperature": "0.0", "instruction_sha256": "abc", "caption_raw": "raw",
                     "caption_final": final, "edited": "no" if final else "", "object_name": "car",
                     "object_mentioned": "no" if final else "", "reviewed_by": "a;b;c" if final else ""})
    pd.DataFrame(rows, columns=caps.COLUMNS).to_csv(work / "data/cases/captions.csv", index=False)
    out = tmp_path / "prepared"
    assert prepare.main(["--archive", str(archive), "--visibility", str(vis), "--out", str(out)]) == 0
    t = pd.concat([pd.read_csv(work / "data/cases" / n, dtype=str, keep_default_na=False) for n in prepare.TABLES])
    prompts = dict(zip(t.uid, t.prompt))
    assert prompts[first.uid] == "A reviewed caption." and prompts[second.uid] == ""
    j1 = json.loads((out / first.subset / first.uid / "case.json").read_text())
    j2 = json.loads((out / second.subset / second.uid / "case.json").read_text())
    assert j1["caption"]["final"] == "A reviewed caption." and j1["caption"]["reviewed_by"] == ["a", "b", "c"]
    assert j1["caption"]["object_mentioned"] is False and j2["caption"] is None
