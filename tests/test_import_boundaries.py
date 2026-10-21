"""AGENTS.md rules 2 and 3, enforced: one door to each extern, and no copied upstream code.

These are the rules that rot silently. Nothing stops someone adding `import persistbench` to an
analysis module, and nothing stops a submodule being replaced by a directory of copied files — until
a pin bump quietly changes nothing, or a laptop import pulls in 11 GB of model code. So they are
checked here instead of remembered.
"""
import ast
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# Who may import what. Everything else in vmem/ must go through these.
PERSISTBENCH_DOOR = {"vmem/metrics/persistbench.py"}
# diffsynth is the ReCamMaster package: loading the pipeline, the VAE, RoPE.
DIFFSYNTH_DOORS = {"vmem/models/recammaster.py", "vmem/models/seams.py"}
# The launcher drives PersistBench's own CLI in-process, so it is a door too.
CLI_DOORS = {"vmem/metrics/launcher.py"}
GUARDED = {"persistbench": PERSISTBENCH_DOOR | CLI_DOORS, "diffsynth": DIFFSYNTH_DOORS}


def imported_roots(path: Path) -> set[str]:
    """Top-level package names imported anywhere in a file, including inside functions."""
    tree = ast.parse(path.read_text())
    roots = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            roots.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            roots.add(node.module.split(".")[0])
    return roots


def source_files() -> list[Path]:
    return sorted(p for p in (ROOT / "vmem").rglob("*.py"))


def test_only_the_named_doors_import_each_extern():
    offenders: dict[str, list[str]] = {}
    for path in source_files():
        relative = path.relative_to(ROOT).as_posix()
        roots = imported_roots(path)
        for package, doors in GUARDED.items():
            if package in roots and relative not in doors:
                offenders.setdefault(package, []).append(relative)
    assert offenders == {}, (
        "these modules import an extern directly; add a re-export to the door instead:\n"
        + "\n".join(f"  {pkg}: {', '.join(files)} (doors: {sorted(GUARDED[pkg])})"
                    for pkg, files in offenders.items())
    )


def test_the_doors_exist_and_do_import_their_extern():
    """A door that no longer imports its extern is a stale rule, which is worse than no rule."""
    for package, doors in GUARDED.items():
        for door in doors:
            path = ROOT / door
            assert path.is_file(), f"{door} is named as a door for {package} but does not exist"
        assert any(package in imported_roots(ROOT / door) for door in doors), \
            f"no door imports {package} any more; fix GUARDED in this test"


def test_the_package_imports_without_torch_or_any_extern():
    """`import vmem...` on a laptop must not pull in torch, diffsynth or the metric stack.

    This is what keeps configs, sweeps and the disk pre-flight checkable before a GPU is rented.
    """
    import subprocess

    probe = (
        "import sys\n"
        "import vmem.config, vmem.data.cases, vmem.data.tokens\n"
        "import vmem.experiments.sweep, vmem.analysis.stats, vmem.cloud.autostop\n"
        "heavy = [m for m in ('torch', 'diffsynth', 'persistbench', 'skimage') if m in sys.modules]\n"
        "assert not heavy, heavy\n"
        "print('clean')\n"
    )
    done = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, cwd=ROOT)
    assert done.returncode == 0, done.stderr
    assert "clean" in done.stdout


def test_no_module_imports_a_test():
    for path in source_files():
        assert "tests" not in imported_roots(path), f"{path} imports from tests/"


def test_ranking_a_sweep_does_not_need_the_metric_stack():
    """Generate, then rank: the cheap half of docs/ablation_plan.md must work with nothing but the
    pod's existing packages. The pod installs pandas and pyyaml, not persistbench, so importing it
    at module level in the analysis path would make the ranking unrunnable where it is needed.
    """
    import subprocess

    probe = (
        "import builtins\n"
        "real = builtins.__import__\n"
        "def blocked(name, *a, **k):\n"
        "    if name.split('.')[0] == 'persistbench':\n"
        "        raise ImportError('not installed on the pod')\n"
        "    return real(name, *a, **k)\n"
        "builtins.__import__ = blocked\n"
        "real('vmem.analysis.run_diff')\n"
        "real('vmem.analysis.ablation')\n"
        "real('vmem.experiments.clips')\n"
        "real('vmem.experiments.sweep')\n"
        "print('clean')\n"
    )
    done = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, cwd=ROOT)
    assert done.returncode == 0, done.stderr
    assert "clean" in done.stdout


def test_every_source_file_is_actually_committed():
    """A .gitignore pattern must never swallow source.

    `metrics/` without a leading slash matches a directory of that name at *any* depth, so it
    excluded the whole of vmem/metrics/ - six modules - and `git add -A` skipped them without a
    word. Everything worked locally, because the files were on disk; a clean clone had no scoring
    layer at all. Cheap to check, and invisible until something fails far away.
    """
    import subprocess

    tracked = set(subprocess.run(["git", "ls-files", "vmem", "tests", "scripts"], cwd=ROOT,
                                 capture_output=True, text=True, check=True).stdout.split())
    on_disk = {
        p.relative_to(ROOT).as_posix()
        for d in ("vmem", "tests", "scripts")
        for p in (ROOT / d).rglob("*.py")
        if "__pycache__" not in p.parts
    }
    missing = sorted(on_disk - tracked)
    assert missing == [], f"source files not tracked by git (a .gitignore pattern?): {missing}"
