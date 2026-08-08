"""YAML-driven training configuration: load, override, and persist.

Everything the trainer needs (paths, hyperparameters, loss composition, encoder choice,
scheduler settings, checkpoint loading) lives in one YAML file (see config.yaml). This
module loads it, deep-merges CLI --set overrides on top, and saves the resolved config
next to a run's outputs so experiments stay comparable.
"""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Dict

import yaml

DEFAULT_CONFIG_PATH = Path(__file__).parent / "config.yaml"


def load_yaml(path: str | Path) -> Dict[str, Any]:
    with open(path, "r") as handle:
        return yaml.safe_load(handle) or {}

def deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    """Recursively merge `override` into `base`, returning a new dict."""
    merged = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged

def set_by_dotted_path(config: Dict[str, Any], dotted_key: str, value: Any) -> None:
    """In-place set config["a"]["b"] = value from dotted_key = "a.b". Values are YAML-parsed
    (so --set training.epochs=50 or --set model.pretrained=false get real types)."""
    keys = dotted_key.split(".")
    node = config
    for key in keys[:-1]:
        node = node.setdefault(key, {})
    node[keys[-1]] = yaml.safe_load(value)


def load_config(path: str | Path | None = None, overrides: list[str] | None = None) -> Dict[str, Any]:
    """Load config.yaml (or `path`), then apply "a.b.c=value" strings from `overrides` in order."""
    config = load_yaml(path or DEFAULT_CONFIG_PATH)
    for item in overrides or []:
        key, _, value = item.partition("=")
        set_by_dotted_path(config, key.strip(), value.strip())
    return config


def save_config(config: Dict[str, Any], output_dir: str | Path, filename: str = "config.yaml") -> Path:
    output_dir = Path(output_dir); output_dir.mkdir(parents=True, exist_ok=True)
    destination = output_dir / filename
    with open(destination, "w") as handle:
        yaml.safe_dump(config, handle, sort_keys=False)
    return destination
