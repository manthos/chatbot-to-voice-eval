"""Metric registry: built-ins, a user directory, and Python entry points."""

from __future__ import annotations

import importlib
import importlib.util
import inspect
import pkgutil
from importlib import metadata
from pathlib import Path

from .base import KINDS, Metric

ENTRY_POINT_GROUP = "speakability_eval.metrics"


class RegistryError(ValueError):
    pass


class MetricRegistry:
    def __init__(self) -> None:
        self._metrics: dict[str, Metric] = {}

    def register(self, metric: Metric | type[Metric]) -> Metric:
        inst = metric() if inspect.isclass(metric) else metric
        for attr in ("id", "version", "kind", "description"):
            if not isinstance(getattr(inst, attr, None), str) or not getattr(inst, attr):
                raise RegistryError(f"metric {type(inst).__name__} lacks a string '{attr}'")
        if inst.kind not in KINDS:
            raise RegistryError(f"metric {inst.id!r}: kind must be one of {list(KINDS)}")
        if inst.id in self._metrics:
            raise RegistryError(f"duplicate metric id {inst.id!r}")
        self._metrics[inst.id] = inst
        return inst

    def get(self, metric_id: str) -> Metric:
        try:
            return self._metrics[metric_id]
        except KeyError:
            raise RegistryError(f"unknown metric id {metric_id!r}") from None

    def ids(self) -> list[str]:
        return sorted(self._metrics)

    def __len__(self) -> int:
        return len(self._metrics)

    def __contains__(self, metric_id: str) -> bool:
        return metric_id in self._metrics

    def _register_module(self, module) -> int:
        n = 0
        for _, obj in inspect.getmembers(module, inspect.isclass):
            if (
                issubclass(obj, Metric)
                and obj is not Metric
                and not inspect.isabstract(obj)
                and obj.__module__ == module.__name__
            ):
                self.register(obj)
                n += 1
        return n

    def load_builtins(self) -> None:
        from . import builtin

        for info in pkgutil.iter_modules(builtin.__path__):
            self._register_module(importlib.import_module(f"{builtin.__name__}.{info.name}"))

    def load_directory(self, directory: str | Path) -> None:
        d = Path(directory)
        if not d.is_dir():
            raise RegistryError(f"metrics directory not found: {d}")
        for path in sorted(d.glob("*.py")):
            if path.name.startswith("_"):
                continue
            spec = importlib.util.spec_from_file_location(f"_user_metric_{path.stem}", path)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            self._register_module(module)

    def load_entry_points(self, group: str = ENTRY_POINT_GROUP) -> None:
        for ep in metadata.entry_points(group=group):
            obj = ep.load()
            if inspect.ismodule(obj):
                self._register_module(obj)
            else:
                self.register(obj)


def default_registry(user_dir: str | Path | None = None) -> MetricRegistry:
    reg = MetricRegistry()
    reg.load_builtins()
    reg.load_entry_points()
    if user_dir:
        reg.load_directory(user_dir)
    return reg
