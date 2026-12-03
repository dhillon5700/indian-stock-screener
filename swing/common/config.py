"""Strict configuration loading for the swing module.

Every lookup goes through :class:`Config`, which raises :class:`ConfigError`
naming the full dotted path when a key is missing. There are no silent
defaults: a missing threshold is a bug, not something to guess.
"""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Iterator, Mapping

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = REPO_ROOT / "swing" / "config.yaml"


class ConfigError(KeyError):
    """Raised when a required configuration key is missing or malformed."""

    def __str__(self) -> str:  # KeyError repr-quotes its message; keep it readable
        return str(self.args[0]) if self.args else "config error"


class Config(Mapping[str, Any]):
    """Read-only, fail-loud view over a nested config mapping.

    ``cfg["a"]["b"]``, ``cfg.get_path("a.b")`` and attribute-free access all
    raise :class:`ConfigError` with the dotted path on a missing key.
    """

    def __init__(self, data: Mapping[str, Any], path: str = "", root_dir: Path = REPO_ROOT) -> None:
        self._data = dict(data)
        self._path = path
        self.root_dir = root_dir

    def __getitem__(self, key: str) -> Any:
        if key not in self._data:
            where = f"{self._path}.{key}" if self._path else key
            raise ConfigError(f"missing config key '{where}' in swing/config.yaml")
        value = self._data[key]
        if isinstance(value, Mapping):
            sub = f"{self._path}.{key}" if self._path else key
            return Config(value, sub, self.root_dir)
        if isinstance(value, list):
            sub = f"{self._path}.{key}" if self._path else key
            return [Config(v, f"{sub}[{i}]", self.root_dir) if isinstance(v, Mapping) else v
                    for i, v in enumerate(value)]
        return value

    def __iter__(self) -> Iterator[str]:
        return iter(self._data)

    def __len__(self) -> int:
        return len(self._data)

    def __repr__(self) -> str:
        return f"Config({self._path or '<root>'}: {list(self._data)})"

    def get_path(self, dotted: str) -> Any:
        """Look up ``"a.b.c"``; raises ConfigError naming the missing segment."""
        node: Any = self
        for part in dotted.split("."):
            node = node[part]
        return node

    def path(self, dotted: str) -> Path:
        """Resolve a path-valued key relative to the repo root."""
        p = Path(self.get_path(dotted))
        return p if p.is_absolute() else self.root_dir / p

    def to_dict(self) -> dict[str, Any]:
        return copy.deepcopy(self._data)

    def with_overrides(self, overrides: Mapping[str, Any]) -> "Config":
        """Return a copy with dotted-path overrides applied (tests, CLI flags).

        Overriding a key that does not exist raises, so typos cannot slip through.
        """
        data = copy.deepcopy(self._data)
        for dotted, value in overrides.items():
            node = data
            parts = dotted.split(".")
            for part in parts[:-1]:
                if part not in node or not isinstance(node[part], dict):
                    raise ConfigError(f"cannot override unknown config key '{dotted}'")
                node = node[part]
            if parts[-1] not in node:
                raise ConfigError(f"cannot override unknown config key '{dotted}'")
            node[parts[-1]] = value
        return Config(data, self._path, self.root_dir)


def load_config(path: str | Path | None = None, root_dir: Path | None = None) -> Config:
    """Load ``swing/config.yaml`` (or ``path``) as a strict :class:`Config`."""
    cfg_path = Path(path) if path else DEFAULT_CONFIG_PATH
    if not cfg_path.exists():
        raise ConfigError(f"config file not found: {cfg_path}")
    with cfg_path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise ConfigError(f"config file {cfg_path} must contain a mapping at top level")
    return Config(data, "", root_dir or REPO_ROOT)
