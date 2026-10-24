"""Text prompts for the Dev and Test cases (H2): one fixed automatic captioner, a hand recheck that
fixes factual errors only, and a committed record of every step. Owner: Hans.

Why captions at all: ReCamMaster is text-conditioned and Guangzhao did not keep his prompts, so we
caption the input videos ourselves (agreed with him, 22 Oct). Everything about the prompt that could
change a result is fixed and recorded:

* **One method for all cases.** ``data/cases/caption_settings.yaml`` (tool, exact model id,
  temperature 0) and one instruction, ``data/cases/caption_instruction.txt``,
  identified by its sha256. The captioner sees the case's ``source.mp4`` - exactly the 81 frames
  ReCamMaster gets - and never the reference view (AGENTS.md rule 12).
* **The recheck fixes facts, nothing else.** Three of us read every caption. An edit may correct a
  factual error; it may never add or remove a mention of the tracked object, because naming the
  object could itself change whether the model keeps it. `apply` refuses an edit that changes the
  mention status (keyword check on the PersistBench ``object_name``) or that has no reason.
* **`data/cases/captions.csv` is the record** (committed): raw text, final text, edited or not and
  why, object mentioned or not, who reviewed, tool, model, model version, instruction hash, date.
  ``vmem.data.prepare`` copies ``caption_final`` into the tables' ``prompt`` and the caption block
  into each ``case.json``; it never calls the API, so rerunning it reproduces the tables. Until a
  caption is reviewed its ``caption_final`` is blank, the prompt stays blank, and
  ``vmem.experiments.run`` refuses the case.

    python -m vmem.data.captions generate --media ~/pb_prepared      # API; needs GEMINI_API_KEY
    python -m vmem.data.captions sheet --metadata ~/pb_hf_meta --reviewers farhan jiwon shifeng
    python -m vmem.data.captions apply                                # after the sheet is filled in

The API key comes from the environment (``GEMINI_API_KEY``), or from a ``.env`` file in the repo
root (gitignored; ``.env.example`` shows the name). Never from code or the volume.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import os
import re
import time
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import pandas as pd
import yaml

CASES = Path("data/cases")
SETTINGS = CASES / "caption_settings.yaml"
CAPTIONS = CASES / "captions.csv"
SHEET = CASES / "captions_recheck.csv"
SYNONYMS = CASES / "object_synonyms.yaml"
TABLES = ("dev.csv", "test_candidates.csv")
COLUMNS = ["subset", "uid", "tool", "model", "model_version", "temperature", "instruction_file",
           "instruction_sha256", "generated_at", "caption_raw", "caption_final", "edited", "edit_reason",
           "object_name", "object_mentioned", "reviewed_by"]


# ------------------------------------------------------------------ settings and instruction
@dataclass(frozen=True)
class Settings:
    tool: str
    model: str
    temperature: float
    instruction_file: Path

    @property
    def instruction(self) -> str:
        return self.instruction_file.read_text().strip()

    @property
    def instruction_sha256(self) -> str:
        return hashlib.sha256(self.instruction.encode()).hexdigest()


def load_settings(path: Path = SETTINGS) -> Settings:
    d = yaml.safe_load(Path(path).read_text())
    if not d.get("model") or "TODO" in str(d["model"]):
        raise SystemExit(f"{path}: set `model` to the exact model id before generating")
    return Settings(tool=d["tool"], model=str(d["model"]), temperature=float(d.get("temperature", 0.0)),
                    instruction_file=Path(path).parent / d["instruction_file"])


# ------------------------------------------------------------------ captioners
class Captioner(Protocol):
    def caption(self, video: Path, instruction: str) -> tuple[str, str]:
        """(text, model version string as reported by the service)."""


def api_key(name: str = "GEMINI_API_KEY", env_file: Path = Path(".env")) -> str:
    """From the environment, else from a gitignored .env (KEY=value lines). Never printed."""
    if os.environ.get(name):
        return os.environ[name]
    if env_file.is_file():
        for line in env_file.read_text().splitlines():
            k, sep, v = line.strip().partition("=")
            if sep and k.strip() == name and v.strip():
                return v.strip().strip('"').strip("'")
    raise SystemExit(f"{name} is not set (environment or {env_file}); see .env.example")


class GeminiCaptioner:
    """Google Gemini through the google-genai SDK (``pip install -e '.[captions]'``).

    TODO: verify against the live API on first use: the SDK calls below are the documented
    upload -> wait until ACTIVE -> generate_content flow, but no network was available when this
    was written. The first run should caption one case and print the result before the rest.
    """

    def __init__(self, model: str, temperature: float = 0.0):
        from google import genai  # optional dependency, only needed to generate

        self.client = genai.Client(api_key=api_key())
        self.model, self.temperature = model, temperature

    def caption(self, video: Path, instruction: str) -> tuple[str, str]:
        from google.genai import types

        f = self.client.files.upload(file=str(video))
        for _ in range(120):  # videos are processed asynchronously
            if f.state.name == "ACTIVE":
                break
            if f.state.name == "FAILED":
                raise RuntimeError(f"upload of {video} failed")
            time.sleep(2)
            f = self.client.files.get(name=f.name)
        try:
            r = retry_busy(lambda: self.client.models.generate_content(
                model=self.model, contents=[f, instruction],
                config=types.GenerateContentConfig(temperature=self.temperature)), sleep=self.sleep)
        finally:
            self.client.files.delete(name=f.name)
        return r.text or "", str(getattr(r, "model_version", "") or self.model)

    sleep = staticmethod(time.sleep)  # replaced in tests


BUSY_CODES = (429, 503)  # RESOURCE_EXHAUSTED, UNAVAILABLE
RETRY_WAITS = (10, 20, 40, 80, 160)  # seconds


def retry_busy(call, sleep=time.sleep, waits=RETRY_WAITS):
    """``call()``, retried after each wait in ``waits`` while it fails with a busy error.

    Busy = an exception whose ``code`` (the HTTP status; google.genai.errors.APIError sets it) is in
    BUSY_CODES. Anything else is re-raised at once, and a busy error after the last wait is re-raised.
    """
    for wait in (*waits, None):
        try:
            return call()
        except Exception as e:
            if wait is None or getattr(e, "code", None) not in BUSY_CODES:
                raise
            print(f"  busy ({e.code}); retrying in {wait}s")
            sleep(wait)


# ------------------------------------------------------------------ stage 1: generate
def cases_in_tables(tables: Iterable[str] = TABLES) -> pd.DataFrame:
    t = pd.concat([pd.read_csv(CASES / n, dtype=str, keep_default_na=False) for n in tables])
    return t[["subset", "uid"]].drop_duplicates().reset_index(drop=True)


def read_captions(path: Path = CAPTIONS) -> pd.DataFrame:
    if not Path(path).is_file():
        return pd.DataFrame(columns=COLUMNS)
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def generate(media: Path, captioner: Captioner, settings: Settings, *, force: bool = False,
             limit: int | None = None, out: Path = CAPTIONS) -> pd.DataFrame:
    """Caption every case in the tables that has no caption yet (or all, with ``force``)."""
    have = read_captions(out)
    done = set(zip(have.subset, have.uid)) if not force else set()
    if not have.empty and not force:
        old = set(have.instruction_sha256) | set(have.model)
        if old - {settings.instruction_sha256, settings.model}:
            raise SystemExit("captions.csv was made with another model or instruction: one method for "
                             "all cases means regenerating everything (--force)")
    rows = [r for r in have.to_dict("records") if (r["subset"], r["uid"]) in done]
    cases = cases_in_tables()
    todo = [(s, u) for s, u in zip(cases.subset, cases.uid) if (s, u) not in done]

    def save() -> pd.DataFrame:
        df = pd.DataFrame(rows, columns=COLUMNS).sort_values(["subset", "uid"]).reset_index(drop=True)
        df.to_csv(out, index=False)
        return df

    for i, (s, u) in enumerate(todo[:limit] if limit else todo, 1):
        video = Path(media) / s / u / "source.mp4"
        if not video.is_file():
            raise FileNotFoundError(video)
        text, version = captioner.caption(video, settings.instruction)
        text = " ".join((text or "").split())  # one line, single spaces, whatever the tool returns
        if not text:
            raise RuntimeError(f"empty caption for {s}/{u}")
        rows.append({"subset": s, "uid": u, "tool": settings.tool, "model": settings.model,
                     "model_version": version, "temperature": settings.temperature,
                     "instruction_file": settings.instruction_file.name,
                     "instruction_sha256": settings.instruction_sha256,
                     "generated_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
                     "caption_raw": text, "caption_final": "", "edited": "", "edit_reason": "",
                     "object_name": "", "object_mentioned": "", "reviewed_by": ""})
        save()  # after every caption, so a failure mid-run keeps what is done; a rerun skips it
        print(f"[{i}/{len(todo)}] {s}/{u}: {len(text.split())} words")
    return save()


# ------------------------------------------------------------------ stage 2: recheck sheet
def load_synonyms(path: Path = SYNONYMS) -> dict[str, list[str]]:
    """object_name -> words that count as mentioning it (data/cases/object_synonyms.yaml)."""
    if not Path(path).is_file():
        return {}
    d = yaml.safe_load(Path(path).read_text()) or {}
    return {str(k).strip().lower(): [str(w).strip().lower() for w in v] for k, v in d.items()}


def mentions(text: str, object_name: str, synonyms: dict[str, list[str]] | None = None) -> bool:
    """Whether ``text`` names the object: whole-word match on any of its words in
    object_synonyms.yaml, or, for a name not listed there, on the name or its simple plural."""
    name = (object_name or "").strip().lower()
    if not name:
        return False
    synonyms = load_synonyms() if synonyms is None else synonyms
    forms = set(synonyms.get(name, ())) or (
        {name, name + "s", name + "es"} | ({name[:-1] + "ies"} if name.endswith("y") else set()))
    # a space in a listed phrase also matches a hyphen ("street light" ~ "street-light")
    pats = [r"[\s-]+".join(map(re.escape, f.split())) for f in forms]
    return any(re.search(rf"\b{p}\b", text.lower()) for p in pats)


def object_names(metadata: Path) -> pd.Series:
    """PersistBench's object_name per (subset, uid), from the Hugging Face annotation tables."""
    files = sorted(Path(metadata).glob("annotations/**/*.parquet"))
    if not files:
        raise SystemExit(f"no annotations/**/*.parquet under {metadata} "
                         "(scripts/rebuild_visibility.py --download fetches them)")
    df = pd.concat([pd.read_parquet(f, columns=None) for f in files], ignore_index=True)
    idc = next(c for c in ("id", "uid", "case_id") if c in df.columns)
    if "object_name" not in df.columns:
        raise SystemExit(f"annotations have no object_name column: {list(df.columns)}")
    return df.rename(columns={idc: "uid"}).set_index(["subset", "uid"])["object_name"].astype(str)


def make_sheet(names: pd.Series, reviewers: list[str], captions: Path = CAPTIONS, out: Path = SHEET) -> pd.DataFrame:
    """One row per case. Reviewers fill their two columns; Hans fills fix_text / edit_reason."""
    c = read_captions(captions)
    if c.empty:
        raise SystemExit("no captions yet: run `generate` first")
    sheet = c[["subset", "uid", "caption_raw"]].copy()
    sheet.insert(2, "object_name", [names.get((s, u), "") for s, u in zip(c.subset, c.uid)])
    syn = load_synonyms()
    sheet["object_mentioned_auto"] = ["y" if mentions(t, n, syn) else "n"
                                      for t, n in zip(sheet.caption_raw, sheet.object_name)]
    sheet["object_mentioned"] = ""          # y / n, confirmed by a reviewer
    for r in reviewers:
        sheet[f"{r}_factual_error"] = ""    # y / n
        sheet[f"{r}_note"] = ""             # the wrong phrase and what is actually in the video
    sheet["fix_text"] = ""                  # the corrected caption, only if an error was confirmed
    sheet["edit_reason"] = ""
    sheet.to_csv(out, index=False)
    return sheet


# ------------------------------------------------------------------ stage 3: apply
def apply_sheet(sheet: Path = SHEET, captions: Path = CAPTIONS) -> pd.DataFrame:
    """Validate the filled-in sheet and write caption_final and the review fields."""
    s = pd.read_csv(sheet, dtype=str, keep_default_na=False).set_index(["subset", "uid"])
    c = read_captions(captions)
    reviewers = [col[: -len("_factual_error")] for col in s.columns if col.endswith("_factual_error")]
    problems = []
    syn = load_synonyms()
    for i, r in c.iterrows():
        k = (r.subset, r.uid)
        if k not in s.index:
            problems.append(f"{k}: not in the sheet")
            continue
        row = s.loc[k]
        if row.caption_raw != r.caption_raw:
            problems.append(f"{k}: caption_raw in the sheet differs from captions.csv (do not edit it there)")
        votes = {rv: row[f"{rv}_factual_error"].strip().lower()[:1] for rv in reviewers}
        missing = [rv for rv, v in votes.items() if v not in ("y", "n")]
        if missing:
            problems.append(f"{k}: no y/n from {missing}")
        if row.object_mentioned.strip().lower()[:1] not in ("y", "n"):
            problems.append(f"{k}: object_mentioned not confirmed (y/n)")
        fix = " ".join(row.fix_text.split())
        edited = bool(fix) and fix != r.caption_raw
        if edited and not row.edit_reason.strip():
            problems.append(f"{k}: edited without an edit_reason")
        if edited and mentions(fix, row.object_name, syn) != mentions(r.caption_raw, row.object_name, syn):
            problems.append(f"{k}: the edit changes whether '{row.object_name}' is mentioned; not allowed")
        if edited and "y" not in votes.values():
            problems.append(f"{k}: edited although no reviewer marked a factual error")
        c.loc[i, ["caption_final", "edited", "edit_reason", "object_name", "object_mentioned", "reviewed_by"]] = [
            fix if edited else r.caption_raw, "yes" if edited else "no", row.edit_reason.strip() if edited else "",
            row.object_name, "yes" if row.object_mentioned.strip().lower().startswith("y") else "no",
            ";".join(reviewers)]
    if problems:
        raise SystemExit("recheck sheet not accepted:\n  " + "\n  ".join(problems))
    c.to_csv(captions, index=False)
    print(f"{len(c)} captions final; {int((c.edited == 'yes').sum())} edited; "
          f"object mentioned in {int((c.object_mentioned == 'yes').sum())}")
    return c


# ------------------------------------------------------------------ used by vmem.data.prepare
def caption_record(captions: pd.DataFrame, subset: str, uid: str) -> dict | None:
    """The case.json caption block, or None if the case has no reviewed caption yet."""
    m = captions[(captions.subset == subset) & (captions.uid == uid)]
    if m.empty or not m.iloc[0].caption_final:
        return None
    r = m.iloc[0]
    return {"tool": r.tool, "model": r.model, "model_version": r.model_version,
            "temperature": float(r.temperature), "instruction_file": r.instruction_file,
            "instruction_sha256": r.instruction_sha256, "generated_at": r.generated_at,
            "raw": r.caption_raw, "final": r.caption_final, "edited": r.edited == "yes",
            "edit_reason": r.edit_reason, "object_name": r.object_name,
            "object_mentioned": r.object_mentioned == "yes", "reviewed_by": r.reviewed_by.split(";")}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sp = ap.add_subparsers(dest="cmd", required=True)
    g = sp.add_parser("generate", help="caption the cases (calls the API)")
    g.add_argument("--media", required=True, type=Path, help="prepared media root (<subset>/<uid>/source.mp4)")
    g.add_argument("--limit", type=int, help="caption only the first N missing cases (try 1 first)")
    g.add_argument("--force", action="store_true", help="recaption every case")
    s = sp.add_parser("sheet", help="write the recheck sheet")
    s.add_argument("--metadata", required=True, type=Path, help="Hugging Face metadata dir (annotations/)")
    s.add_argument("--reviewers", nargs="+", required=True)
    sp.add_parser("apply", help="validate the filled-in sheet and finalise the captions")
    a = ap.parse_args(argv)
    if a.cmd == "generate":
        st = load_settings()
        if st.tool != "gemini":
            raise SystemExit(f"unknown caption tool {st.tool!r}")
        generate(a.media, GeminiCaptioner(st.model, st.temperature), st, force=a.force, limit=a.limit)
    elif a.cmd == "sheet":
        make_sheet(object_names(a.metadata), a.reviewers)
        print(f"wrote {SHEET}")
    else:
        apply_sheet()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
