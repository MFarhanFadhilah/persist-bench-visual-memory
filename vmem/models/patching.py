"""Reversible patching of model attributes, so ablations leave the pipeline unchanged.

One pipeline object serves every clip of a run (``vmem/experiments/run.py`` loads it once), so an
ablation that does not undo itself silently contaminates every later clip. ``nn.Module`` keeps
submodules in ``_modules`` and plain attributes in ``__dict__``; a method such as ``forward`` lives
on the class. :class:`Patcher` records what was there and puts it back exactly, including removing
an instance attribute that shadowed a class method.
"""
from __future__ import annotations

from collections.abc import Callable
from typing import Any


class Patcher:
    def __init__(self) -> None:
        self._restores: list[Callable[[], None]] = []

    def set(self, owner: Any, name: str, value: Any) -> None:
        instance_entries = dict(vars(owner))
        instance_entries.update(getattr(owner, "_modules", {}) or {})
        if name in instance_entries:
            old = instance_entries[name]
            self._restores.append(lambda: setattr(owner, name, old))
        else:  # e.g. `forward`: defined on the class, so restoring means deleting the shadow
            self._restores.append(lambda: delattr(owner, name))
        setattr(owner, name, value)

    def restore_all(self) -> None:
        """Undo every patch, newest first. A failing restore does not stop the others; the first
        error is re-raised once everything has been attempted."""
        first_error: Exception | None = None
        while self._restores:
            try:
                self._restores.pop()()
            except Exception as exc:
                first_error = first_error or exc
        if first_error is not None:
            raise first_error


def parse_layers(spec: Any, num_layers: int) -> list[int]:
    """Block indices from ``"all"``, an int, a list of ints, or a string such as ``"10-14"``
    (inclusive range) or ``"0,5,-1"``. Negative indices count from the end."""
    if spec in (None, "all"):
        return list(range(num_layers))
    if isinstance(spec, str):
        spec = [part.strip() for part in spec.split(",") if part.strip()]
    elif isinstance(spec, int):
        spec = [spec]
    elif not isinstance(spec, (list, tuple)):
        raise ValueError(f"layers must be 'all', an int, a list of ints or 'a-b', got {spec!r}")
    layers = []
    for value in spec:
        try:
            if isinstance(value, str) and "-" in value.strip("-"):  # "10-14" (not "-1")
                start, end = (int(part) for part in value.split("-", 1))
                indices = list(range(start, end + 1))
            else:
                indices = [int(value)]
        except ValueError:
            raise ValueError(f"layers must be 'all', an int, a list of ints or 'a-b', got {spec!r}") from None
        for index in indices:
            if not -num_layers <= index < num_layers:
                raise ValueError(f"layer {index} out of range for {num_layers} blocks")
            layers.append(index % num_layers)
    return sorted(set(layers))


def normalize_steps(spec: Any) -> str | int | frozenset[int]:
    """Validate a step selector: ``"all"``, ``"every:N"`` / int N (every N-th step, N >= 1), or a
    list of step indices. Raises ValueError, so a config fails before generation starts.

    This is the selector the x0 trace uses. ``vmem.models.hooks.resolve_steps`` is the other,
    window-shaped one (``early_third``, ``{start, end}``) that the YAML ``hooks:`` block uses; they
    are kept apart on purpose, because a trace selects a thin sample of steps and an ablation
    selects a contiguous window.
    """
    if spec in (None, "all"):
        return "all"
    if isinstance(spec, str) and spec.startswith("every:"):
        try:
            spec = int(spec.split(":", 1)[1])
        except ValueError:
            raise ValueError(f"steps: 'every:N' needs an integer N, got {spec!r}") from None
    if isinstance(spec, bool):
        raise ValueError(f"steps must be 'all', 'every:N', an int N or a list of step indices, got {spec!r}")
    if isinstance(spec, int):
        if spec < 1:
            raise ValueError(f"steps: every N-th step needs N >= 1, got {spec}")
        return spec
    if isinstance(spec, (list, tuple, set, frozenset)):
        return frozenset(int(value) for value in spec)
    raise ValueError(f"steps must be 'all', 'every:N', an int N or a list of step indices, got {spec!r}")


def step_selected(spec: Any, step_index: int) -> bool:
    """Whether ``step_index`` is selected by a step selector (see :func:`normalize_steps`)."""
    spec = normalize_steps(spec)
    if spec == "all":
        return True
    if isinstance(spec, int):
        return step_index % spec == 0
    return step_index in spec
