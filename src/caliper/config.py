"""Resolve configuration from the repository root."""

import os
from dataclasses import dataclass, field
from pathlib import Path

import yaml


@dataclass(frozen=True)
class Subset:
    categories: tuple[str, ...]
    defects: int
    good: int
    manifest: str


@dataclass(frozen=True)
class Config:
    profile: str
    seed: int
    refuse_dirty: bool
    subset: Subset | None
    root: Path
    dataset: str | None = None
    textures: tuple[str, ...] = ()
    default_backend: str = "classical"
    category_backends: dict[str, str] = field(default_factory=dict)
    defect_types: dict[str, dict[str, dict[str, bool | None]]] = field(default_factory=dict)
    model: dict = field(default_factory=dict)
    task: dict = field(default_factory=dict)

    def geometry_valid(self, category: str, defect_type: str) -> bool | None:
        return self.defect_types.get(category, {}).get(defect_type, {}).get("geometry_valid")

    def backend(self, category: str) -> str:
        default = "none" if category in self.textures else self.default_backend
        return self.category_backends.get(category, default)


def _merge(base: dict, updates: dict) -> dict:
    merged = base.copy()
    for key, value in updates.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            value = _merge(base[key], value)
        merged[key] = value
    return merged


def _read(path: Path) -> dict:
    result = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(result, dict):
        raise TypeError(f"Expected YAML mapping in {path}")
    return result


def load_config(machine: str = "dev", data: str | None = None, task: Path | None = None) -> Config:
    if machine not in {"dev", "lab"} or data not in {None, "mvtec_ad"}:
        raise ValueError("Unknown machine or dataset")
    raw = _read(Path("configs/machine") / f"{machine}.yaml")
    if data:
        raw = _merge(raw, _read(Path("configs/data") / f"{data}.yaml"))
    if task:
        extra = _read(task)
        if extra.keys() & {"profile", "refuse_dirty", "subset", "dataset", "root"}:
            raise ValueError("Task cannot override machine or dataset identity and limits")
        raw = _merge(raw, extra)
    if raw["profile"] != machine or raw.get("dataset") != data:
        raise ValueError("Config identity mismatch")
    if type(raw["seed"]) is not int or type(raw["refuse_dirty"]) is not bool:
        raise ValueError("Expected integer seed and boolean refuse_dirty")
    if raw["subset"] is not None:
        spec = raw["subset"]
        spec["categories"] = tuple(spec["categories"])
        subset = Subset(**spec)
        if min(subset.defects, subset.good) < 1 or not subset.categories:
            raise ValueError("Invalid subset sizes or categories")
        raw["subset"] = subset
    raw["textures"] = tuple(raw.get("textures", ()))
    for category, types in raw.get("defect_types", {}).items():
        for name, settings in types.items():
            flag = settings.get("geometry_valid")
            if flag is not None and type(flag) is not bool:
                raise ValueError(f"Expected nullable boolean geometry_valid for {category}/{name}")
    fields = Config.__dataclass_fields__
    nested = raw.pop("task", {})
    if not isinstance(nested, dict):
        raise TypeError("Expected a task mapping")
    raw["task"] = _merge(nested, {key: raw.pop(key) for key in list(raw) if key not in fields})
    return Config(root=Path(os.environ.get("CALIPER_DATA") or "data").resolve(), **raw)
