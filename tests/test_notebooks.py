"""Notebooks: valid, committed without outputs, and every code cell is Python once IPython's ``!`` and
``%`` lines are set aside. They run on Colab, not in CI, so this is what can be checked here."""
import ast
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = sorted((ROOT / "experiments" / "02_attention_tracking" / "notebooks").glob("*.ipynb"))


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: p.name)
def test_the_notebook_is_valid_and_its_code_parses(path):
    nb = json.loads(path.read_text())
    assert nb["nbformat"] == 4
    for cell in nb["cells"]:
        assert cell["cell_type"] in ("markdown", "code") and "id" in cell
        if cell["cell_type"] != "code":
            continue
        assert cell["outputs"] == [] and cell["execution_count"] is None   # committed clean (rule 8)
        source = "".join(cell["source"])
        python = "\n".join("pass" if line.lstrip().startswith(("!", "%")) else line
                           for line in source.splitlines())
        ast.parse(python, filename=f"{path.name}:{cell['id']}")


def test_the_e3m_notebook_points_at_files_that_exist():
    source = (ROOT / "experiments" / "02_attention_tracking" / "notebooks" / "e3m_colab.ipynb").read_text()
    for rel in ("configs/e3_maps.yaml", "scripts/case_table_with_captions.py", "scripts/pod_setup.sh"):
        assert rel in source and (ROOT / rel).exists(), rel
