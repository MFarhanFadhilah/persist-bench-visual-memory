"""AGENTS.md rule 3: everything in extern/ is a pinned submodule, and the pins agree with the code.

A copied-in "submodule" looks the same until a pin bump silently changes nothing, so the shape of
extern/ is checked rather than trusted.
"""
import configparser
import re
import subprocess
import sys
from pathlib import Path

import pytest
import tomllib

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

EXTERN = ROOT / "extern"
# Files extern/ is allowed to hold besides the submodules themselves.
ALLOWED_FILES = {"README.md"}
ALLOWED_DIRS = {"patches"}


def declared_submodules() -> dict[str, str]:
    """``{path: url}`` from .gitmodules."""
    parser = configparser.ConfigParser()
    parser.read_string((ROOT / ".gitmodules").read_text())
    out = {}
    for section in parser.sections():
        out[parser.get(section, "path")] = parser.get(section, "url")
    return out


def test_gitmodules_declares_the_four_externs():
    declared = declared_submodules()
    assert set(declared) == {
        "extern/PersistBench", "extern/ReCamMaster", "extern/sam2", "extern/dinov3"
    }, declared


def test_git_records_every_extern_as_a_gitlink():
    """Mode 160000 is what makes a directory a submodule rather than copied files."""
    out = subprocess.run(["git", "ls-files", "-s", "extern/"], cwd=ROOT,
                         capture_output=True, text=True, check=True).stdout
    modes = {}
    for line in out.splitlines():
        meta, _, path = line.partition("\t")
        modes[path] = meta.split()[0]
    for path in declared_submodules():
        assert modes.get(path) == "160000", f"{path} is tracked as {modes.get(path)}, not a submodule"


def test_extern_holds_nothing_but_submodules():
    declared = {Path(p).name for p in declared_submodules()}
    for entry in EXTERN.iterdir():
        if entry.name in ALLOWED_FILES or entry.name in ALLOWED_DIRS or entry.name in declared:
            continue
        pytest.fail(f"extern/{entry.name} is neither a declared submodule nor allowed "
                    f"(allowed: {sorted(ALLOWED_FILES | ALLOWED_DIRS)}). "
                    "Upstream code must be a submodule, not a copy.")


def test_every_pin_is_a_full_commit_sha():
    out = subprocess.run(["git", "submodule", "status"], cwd=ROOT,
                         capture_output=True, text=True, check=True).stdout
    assert out.strip(), "no submodules registered"
    for line in out.splitlines():
        sha = line.strip().split()[0].lstrip("-+U")
        assert re.fullmatch(r"[0-9a-f]{40}", sha), f"not a pinned commit: {line.strip()}"


def test_the_persistbench_pin_matches_the_dependency():
    """``pip install persistbench==X`` and the submodule must be the same X, or a laptop and a pod
    score with different code."""
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text())
    pins = [d for group in pyproject["project"]["optional-dependencies"].values()
            for d in group if d.startswith("persistbench")]
    assert pins, "persistbench is not pinned in pyproject.toml"
    declared = {pin.split("==")[1] for pin in pins}
    assert len(declared) == 1, f"persistbench pinned to several versions: {declared}"

    version_file = EXTERN / "PersistBench" / "pyproject.toml"
    if not version_file.is_file():
        pytest.skip("extern/PersistBench not checked out: git submodule update --init extern/PersistBench")
    upstream = tomllib.loads(version_file.read_text())["project"]["version"]
    assert declared == {upstream}, (
        f"pyproject pins persistbench=={declared.pop()} but the submodule is {upstream}; "
        "bump both in the same commit"
    )


def test_the_recammaster_pin_is_the_one_the_seams_were_read_against():
    """vmem/models/seams.py and docs/ablation_plan.md both name the commit they describe."""
    out = subprocess.run(["git", "submodule", "status", "extern/ReCamMaster"], cwd=ROOT,
                         capture_output=True, text=True, check=True).stdout
    sha = out.strip().split()[0].lstrip("-+U")
    for path in (ROOT / "vmem/models/seams.py", ROOT / "docs/ablation_plan.md"):
        text = path.read_text()
        assert sha[:7] in text, (
            f"{path.relative_to(ROOT)} does not mention the pinned ReCamMaster commit {sha[:7]}; "
            "when the pin moves, re-read the seams and update the reference"
        )
