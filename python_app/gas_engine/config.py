"""Configuration loading for the engine (YAML + relative asset paths)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]


@dataclass
class EngineConfig:
    raw: dict[str, Any]
    root: Path
    config_path: Path

    @property
    def assets_dir(self) -> Path:
        return self.root / self.raw["paths"]["assets"]

    def asset(self, key: str) -> Path:
        return self.assets_dir / self.raw["paths"][key]

    @property
    def version(self) -> str:
        return str(self.raw.get("engine", {}).get("version", "1.0.0"))

    def get(self, path: str, default: Any = None) -> Any:
        cur: Any = self.raw
        for part in path.split("."):
            if not isinstance(cur, dict) or part not in cur:
                return default
            cur = cur[part]
        return cur


def load_config(path: str | Path | None = None) -> EngineConfig:
    p = Path(path) if path else ROOT / "configs" / "engine.yaml"
    if not p.is_absolute():
        p = ROOT / p
    if not p.exists():
        raise FileNotFoundError(f"engine config not found: {p}")
    raw = yaml.safe_load(p.read_text())
    if not isinstance(raw, dict):
        raise ValueError(f"invalid engine config: {p}")
    return EngineConfig(raw=raw, root=ROOT, config_path=p)
