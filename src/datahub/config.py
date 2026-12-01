"""Resolve catalog paths from flags, environment, and user configuration."""

from __future__ import annotations

import json
import os
import re
import shlex
import tempfile
import tomllib
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Config:
    data_root: Path
    projects_root: Path | None = None

    @property
    def db_path(self) -> Path:
        return self.data_root / "catalog.db"


def config_path() -> Path:
    if os.name == "nt" and os.getenv("APPDATA"):
        base = Path(os.environ["APPDATA"])
    else:
        base = Path(os.getenv("XDG_CONFIG_HOME") or Path.home() / ".config")
    return base.expanduser() / "datahub" / "config.toml"


def resolve_config(*, data_root: str | Path | None = None,
                   projects_root: str | Path | None = None) -> Config:
    path = config_path()
    data = data_root or os.getenv("DATA_ROOT")
    projects = projects_root or os.getenv("PROJECTS_ROOT")
    if not data or not projects:
        try:
            with path.open("rb") as stream:
                settings = tomllib.load(stream)
        except FileNotFoundError:
            settings = {}
        except tomllib.TOMLDecodeError as error:
            raise ValueError(f"Invalid configuration in {path}: {error}") from error
        for name, override in (("data_root", data), ("projects_root", projects)):
            if not override and name in settings and not isinstance(settings[name], str):
                raise ValueError(f"{name} in {path} must be a path string")
        data = data or settings.get("data_root")
        projects = projects or settings.get("projects_root")
    return Config(
        Path(data or Path.home() / "data").expanduser().absolute(),
        Path(projects).expanduser().absolute() if projects else None,
    )


def create_directories(config: Config) -> None:
    root = config.data_root
    if root.is_symlink() and not root.is_dir():
        raise OSError(f"Data root symlink is unavailable: {root}")
    for name in ("datasets", "models/weights", "models/trained", "cache"):
        (root / name).mkdir(parents=True, exist_ok=True)


def save_config(config: Config) -> Path:
    path = config_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [f"data_root = {json.dumps(str(config.data_root), ensure_ascii=False)}"]
    if config.projects_root is not None:
        lines.append(f"projects_root = {json.dumps(str(config.projects_root), ensure_ascii=False)}")
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, encoding="utf-8", delete=False) as stream:
        pending = Path(stream.name)
        stream.write("\n".join(lines) + "\n")
    try:
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)
    return path


def shell_exports(config: Config) -> list[str]:
    root = config.data_root
    mounts = {
        "DATA_ROOT": root,
        "HF_HOME": root / "cache" / "huggingface",
        "TORCH_HOME": root / "cache" / "torch",
        "OLLAMA_MODELS": root / "cache" / "ollama",
    }
    if os.name == "nt":
        quoted = {key: str(value).replace("'", "''") for key, value in mounts.items()}
        return [f"$env:{key} = '{value}'" for key, value in quoted.items()]
    return [f"export {key}={shlex.quote(str(value))}" for key, value in mounts.items()]


def folder_name(value: str) -> str:
    if (not value or value.startswith(".") or value != value.strip()
            or value.endswith(".")
            or re.fullmatch(r"(?:con|prn|aux|nul|com[1-9¹²³]|lpt[1-9¹²³])(?:\..*)?", value, re.IGNORECASE)
            or re.search(r'[/\\:*?"<>|\x00-\x1f]', value)):
        raise ValueError("Use a visible, single folder name without path separators")
    return value
