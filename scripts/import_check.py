"""Check that the experiment scripts and the repository's tools still find each other, without running any of them.

Three checks, over every tracked file under experiments/ and scripts/:

1. py_compile each .py file.
2. Import each .py file in its own subprocess, the way `python <file>` would see it: the file's folder first on
   sys.path, then the repository root, and no command-line arguments. A file with an `if __name__ == "__main__":`
   guard is loaded whole under its file name, so its main() does not run. A file without one does its work at
   module level (most one-off analysis scripts read results the moment they start), so only its top-level
   import statements and the statements that set up sys.path are run. The same fallback applies to a guarded
   file that stops on a missing data file above its guard. When module-level code (the file's own, or that of
   a sibling it imports) asks for a data file, the file is named and the import counts as found: a data file
   is a run's input, not a path in this repository.
   A missing third-party package (sam2, diffsynth, ...) is reported as "skipped: needs <package>". A missing
   module that is a file or folder in this repository is a path failure, and so is any other import-time error.
   EXPECTED lists the files that need code this branch does not have, with the reason.
3. `bash -n` each .sh file, and check that every repository path it names (experiments/..., configs/...,
   scripts/..., vmem/..., prereg/..., tests/...) exists. Paths built from shell variables are not checked.

    python scripts/import_check.py            # exit 1 if anything fails; skips do not fail
    python scripts/import_check.py -v         # also list what passed and what was skipped
"""

from __future__ import annotations

import argparse
import py_compile
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
ROOTS = ("experiments", "scripts")
TIMEOUT = 180

# Files that cannot import on this branch for a known reason (see the experiment's README and TODO.md).
EXPECTED = {
    "experiments/10_residual_stream/object_direction/scripts/test_object_direction.py":
        "needs vmem.analysis.object_direction from vmem @ 441e3bd (TODO T47)",
    "experiments/10_residual_stream/e3u_direction_removal/scripts/test_steering.py":
        "needs vmem with the E3U vmem.patch applied (vmem @ 492d68f + vmem.patch)",
}

# Loads one file as `python <file>` would see it, under its own name, so `if __name__ == "__main__"` stays false.
# Without that guard, only the top-level imports and the sys.path set-up run (see the module docstring).
_LOADER = """
import ast, importlib.util, sys
from pathlib import Path
path, repo = Path(sys.argv[1]), sys.argv[2]
sys.argv = [str(path)]
sys.path[:0] = [str(path.parent), repo]
name = path.stem
src = path.read_text()
tree = ast.parse(src, str(path))

def guarded(t):
    return any(isinstance(n, ast.If) and "__name__" in ast.unparse(n.test) for n in t.body)

def setup_only(n):
    if isinstance(n, (ast.Import, ast.ImportFrom)):
        return True
    text = ast.unparse(n)
    if isinstance(n, (ast.Expr, ast.If)) and "sys.path" in text:
        return True
    if isinstance(n, ast.Try):
        return all(isinstance(s, (ast.Import, ast.ImportFrom)) for s in n.body)
    if isinstance(n, (ast.Assign, ast.AnnAssign)) and "__file__" in text:   # HERE = Path(__file__)..., no reading
        return not any(k in text for k in ("read", "load", "open", "glob", "json", "csv", "np.", "pd."))
    return False

def imports_only():
    tree.body = [n for n in tree.body if setup_only(n)]
    exec(compile(tree, str(path), "exec"), {"__name__": name, "__file__": str(path)})

try:
    full = guarded(tree)
    if full:
        spec = importlib.util.spec_from_file_location(name, str(path))
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        try:
            spec.loader.exec_module(mod)
        except (FileNotFoundError, NotADirectoryError) as e:   # a data file read above the guard: say which
            print("DATA", e.filename, file=sys.stderr)
            full = False
    if not full:
        try:
            imports_only()
        except (FileNotFoundError, NotADirectoryError) as e:   # an imported sibling reads data at module level
            print("DATA", e.filename, file=sys.stderr)
        print("IMPORTS-ONLY", file=sys.stderr)
except ModuleNotFoundError as e:
    print("MISSING", e.name, file=sys.stderr)
    raise
"""

_PATH_TOKEN = re.compile(r"(?<![\w$/.-])(?:vmem/)?((?:experiments|configs|scripts|vmem|prereg|tests)/[A-Za-z0-9_./-]+)")


def tracked(suffix: str) -> list[Path]:
    out = subprocess.run(["git", "-C", str(REPO), "ls-files", "--", *ROOTS], capture_output=True, text=True, check=True)
    return [REPO / p for p in out.stdout.split() if p.endswith(suffix)]


def local_names() -> set[str]:
    """Module names that would come from this repository: every .py stem and every folder name outside extern/."""
    names = set()
    for p in REPO.rglob("*"):
        rel = p.relative_to(REPO)
        if rel.parts[0] in {"extern", ".git", ".venv"} or "__pycache__" in rel.parts:
            continue
        names.add(p.stem if p.suffix == ".py" else p.name)
    return names


def check_import(path: Path, local: set[str]) -> tuple[str, str]:
    try:
        r = subprocess.run([sys.executable, "-c", _LOADER, str(path), str(REPO)], capture_output=True, text=True,
                           timeout=TIMEOUT, cwd=REPO)
    except subprocess.TimeoutExpired:
        return "fail", f"import took longer than {TIMEOUT} s"
    if r.returncode == 0:
        data = re.search(r"^DATA (.*)$", r.stderr, re.M)
        if data:
            return "ok", f"imports only: module-level code (its own or an imported sibling's) reads {data.group(1)}"
        return ("ok", "imports only: no __main__ guard") if "IMPORTS-ONLY" in r.stderr else ("ok", "")
    missing = re.search(r"^MISSING (\S+)", r.stderr, re.M)
    if missing:
        top = missing.group(1).split(".")[0]
        if top in local:
            return "fail", f"cannot find {missing.group(1)} (a file or folder of this repository)"
        return "skip", f"needs {missing.group(1)}"
    last = [ln for ln in r.stderr.strip().splitlines() if ln.strip()]
    return "fail", last[-1] if last else f"exit {r.returncode}"


def check_shell(path: Path) -> list[str]:
    problems = []
    r = subprocess.run(["bash", "-n", str(path)], capture_output=True, text=True)
    if r.returncode != 0:
        problems.append(f"bash -n: {r.stderr.strip()}")
    for n, line in enumerate(path.read_text().splitlines(), 1):
        for m in _PATH_TOKEN.finditer(line):
            token = m.group(1).rstrip(".,:;)")
            if not token or "$" in token or "{" in token or "*" in token:
                continue
            if not (REPO / token).exists():
                problems.append(f"line {n}: {token} does not exist")
    return problems


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("-v", "--verbose", action="store_true")
    ap.add_argument("-j", "--jobs", type=int, default=8)
    args = ap.parse_args(argv)

    failures: list[str] = []
    pys = sorted(tracked(".py"))
    for p in pys:
        try:    # what py_compile does, without writing a .pyc next to the file
            compile(py_compile.importlib.util.decode_source(p.read_bytes()), str(p), "exec", dont_inherit=True)
        except (SyntaxError, ValueError) as e:
            failures.append(f"compile  {p.relative_to(REPO)}: {e}")

    local = local_names()
    with ThreadPoolExecutor(args.jobs) as pool:
        results = list(pool.map(lambda p: check_import(p, local), pys))
    counts = {"ok": 0, "skip": 0, "fail": 0, "expected": 0}
    for p, (status, why) in zip(pys, results):
        rel = p.relative_to(REPO)
        if status == "fail" and rel.as_posix() in EXPECTED:
            status, why = "expected", f"{EXPECTED[rel.as_posix()]} [{why}]"
        counts[status] += 1
        if status == "expected":
            print(f"expected {rel}: {why}")
        elif status == "fail":
            failures.append(f"import   {rel}: {why}")
        elif args.verbose:
            print(f"{status:<8} {rel}{': ' + why if why else ''}")

    shs = sorted(tracked(".sh"))
    for p in shs:
        for problem in check_shell(p):
            failures.append(f"shell    {p.relative_to(REPO)}: {problem}")

    print(f"{len(pys)} Python files: {counts['ok']} import, {counts['skip']} skipped (optional package missing), "
          f"{counts['expected']} expected failures, {counts['fail']} fail; {len(shs)} shell files checked")
    for f in failures:
        print("FAIL", f)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
