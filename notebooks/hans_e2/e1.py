"""The one door from hans_e2 to hans_e1: load a hans_e1 module by its path, without changing hans_e1.

hans_e1 is read-only for hans_e2 (README.md). Its scripts are plain files, not a package, so they are loaded by path
with importlib. Each module is loaded once and cached under the name `hans_e1.<dotted path>`.

    from e1 import load
    draw_p6 = load("p6/draw_p6.py")
    case_geometry = load("p4/scripts/case_geometry.py")
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

HERE = Path(__file__).resolve().parent                 # notebooks/hans_e2
HANS_E1 = HERE.parent / "hans_e1"
REPO = HERE.parent.parent
HANS_E1_COMMIT = "f6e1ace"                             # hans_e1 as read for hans_e2 (README.md)


def load(rel: str) -> ModuleType:
    """The hans_e1 module at notebooks/hans_e1/<rel>, loaded once."""
    path = HANS_E1 / rel
    if not path.is_file():
        raise FileNotFoundError(f"no hans_e1 module {path}")
    name = "hans_e1." + rel.removesuffix(".py").replace("/", ".")
    if name in sys.modules:
        return sys.modules[name]
    for d in (str(REPO), str(path.parent), str(HANS_E1)):     # hans_e1 scripts import their neighbours by name
        if d not in sys.path:
            sys.path.append(d)
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod
