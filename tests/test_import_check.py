"""scripts/import_check.py on synthetic files: what counts as found, skipped or failed, and that nothing runs."""

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("import_check", ROOT / "scripts" / "import_check.py")
ic = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ic)


def _write(folder: Path, name: str, text: str) -> Path:
    p = folder / name
    p.write_text(text)
    return p


def test_guarded_module_loads_and_main_does_not_run(tmp_path):
    marker = tmp_path / "ran"
    p = _write(tmp_path, "tool.py", f"import json\nif __name__ == '__main__':\n    open({str(marker)!r}, 'w')\n")
    assert ic.check_import(p, set()) == ("ok", "")
    assert not marker.exists()


def test_unguarded_script_runs_only_its_imports(tmp_path):
    marker = tmp_path / "ran"
    p = _write(tmp_path, "analysis.py", f"import json\nopen({str(marker)!r}, 'w')\n")
    assert ic.check_import(p, set()) == ("ok", "imports only: no __main__ guard")
    assert not marker.exists()


def test_sibling_found_through_the_script_folder(tmp_path):
    _write(tmp_path, "helper.py", "X = 1\n")
    p = _write(tmp_path, "uses.py", "from helper import X\nif __name__ == '__main__':\n    print(X)\n")
    assert ic.check_import(p, {"helper"})[0] == "ok"


def test_missing_local_module_fails_and_missing_package_skips(tmp_path):
    p = _write(tmp_path, "a.py", "import gone_helper\n")
    status, why = ic.check_import(p, {"gone_helper"})
    assert status == "fail" and "gone_helper" in why
    q = _write(tmp_path, "b.py", "import some_package_not_installed_xyz\n")
    assert ic.check_import(q, set()) == ("skip", "needs some_package_not_installed_xyz")


def test_data_read_above_the_guard_is_named(tmp_path):
    text = "import numpy as np\nD = np.load('no/such/file.npz')\nif __name__ == '__main__':\n    pass\n"
    p = _write(tmp_path, "c.py", text)
    status, why = ic.check_import(p, set())
    assert status == "ok" and "no/such/file.npz" in why


def test_shell_syntax_and_repo_paths(tmp_path):
    good = _write(tmp_path, "good.sh", "python scripts/import_check.py\ncat $DATA/configs/x.yaml\n")
    assert ic.check_shell(good) == []
    bad = _write(tmp_path, "bad.sh", "bash configs/no_such_config.yaml\nif then\n")
    problems = ic.check_shell(bad)
    assert any(p.startswith("bash -n") for p in problems)
    assert any("configs/no_such_config.yaml does not exist" in p for p in problems)
