"""YAML config loading.

Rules
-----
* A config may name a parent with ``inherit: <file>`` (path relative to the
  child). Parents are deep-merged first, children win.
* CLI overrides use dotted keys: ``--set sampling.seed=1 hooks.tweedie=null``.
  Values are parsed as YAML, so ``1`` is an int and ``[1,2]`` is a list.
* ``config_hash`` covers only what changes the generated output (model,
  sampling, hooks). Paths, budget and bookkeeping are excluded, so the same
  condition run on two pods has the same hash.
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any

import yaml

HASHED_KEYS = ("model", "sampling", "hooks")


def deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_yaml(path: str | Path) -> dict:
    path = Path(path)
    with open(path) as f:
        cfg = yaml.safe_load(f) or {}
    parent = cfg.pop("inherit", None)
    if parent:
        cfg = deep_merge(load_yaml(path.parent / parent), cfg)
    return cfg


def set_dotted(cfg: dict, dotted: str, value: Any) -> None:
    keys = dotted.split(".")
    node = cfg
    for k in keys[:-1]:
        if not isinstance(node.get(k), dict):
            node[k] = {}
        node = node[k]
    node[keys[-1]] = value


def apply_overrides(cfg: dict, overrides: list[str] | None) -> dict:
    cfg = copy.deepcopy(cfg)
    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"Override must look like key=value, got {item!r}")
        key, raw = item.split("=", 1)
        set_dotted(cfg, key.strip(), yaml.safe_load(raw))
    return cfg


def load_config(path: str | Path, overrides: list[str] | None = None) -> dict:
    cfg = apply_overrides(load_yaml(path), overrides)
    cfg.setdefault("_source", str(path))
    return cfg


def config_hash(cfg: dict, keys=HASHED_KEYS) -> str:
    sub = {k: cfg.get(k) for k in keys}
    blob = json.dumps(sub, sort_keys=True, default=str).encode()
    return hashlib.sha256(blob).hexdigest()[:12]
