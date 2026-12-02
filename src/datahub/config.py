"""Resolve catalog paths from flags, environment, and user configuration."""

from __future__ import annotations

import json
import os
import re
import shlex
import tempfile
import tomllib
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class Config:
    data_root: Path
    projects_root: Path | None = None
    dataset_roots: tuple[Path, ...] = ()
    model_roots: tuple[Path, ...] = ()
    discovery: dict[str, bool] = field(default_factory=dict)
    archive_root: Path | None = None
    remotes: dict[str, dict[str, str]] = field(default_factory=dict)

    @property
    def archives(self) -> Path:
        return self.archive_root or self.data_root / "archive"

    def roots(self, kind: str) -> tuple[Path, ...]:
        managed = self.data_root / f"{kind}s"
        extra = self.dataset_roots if kind == "dataset" else self.model_roots
        return tuple(dict.fromkeys((managed, *extra)))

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
    settings = _read_settings(path)
    for name in ("data_root", "projects_root", "archive_root"):
        if name in settings and not isinstance(settings[name], str):
            raise ValueError(f"{name} in {path} must be a path string")

    def absolute(value: str | Path) -> Path:
        return Path(value).expanduser().absolute()

    def roots(name: str) -> tuple[Path, ...]:
        values = settings.get(name, [])
        if not isinstance(values, list) or not all(isinstance(value, str) for value in values):
            raise ValueError(f"{name} in {path} must be an array of paths")
        return tuple(absolute(value) for value in values)

    projects = projects or settings.get("projects_root")
    archive = settings.get("archive_root")
    discovery = settings.get("discovery", {})
    remotes = settings.get("remotes", {})
    if not isinstance(discovery, dict) or not all(isinstance(value, bool) for value in discovery.values()):
        raise ValueError("[discovery] must contain boolean options")
    if not isinstance(remotes, dict) or not all(isinstance(remote, dict) for remote in remotes.values()):
        raise ValueError("[remotes] must contain named remote tables")
    return Config(absolute(data or settings.get("data_root") or Path.home() / "data"),
                  absolute(projects) if projects else None, roots("dataset_roots"), roots("model_roots"),
                  discovery, absolute(archive) if archive else None, remotes)


def _read_settings(path: Path) -> dict:
    try:
        with path.open("rb") as stream:
            return tomllib.load(stream)
    except FileNotFoundError:
        return {}
    except tomllib.TOMLDecodeError as error:
        raise ValueError(f"Invalid configuration in {path}: {error}") from error


def create_directories(config: Config) -> None:
    root = config.data_root
    if root.is_symlink() and not root.is_dir():
        raise OSError(f"Data root symlink is unavailable: {root}")
    for name in ("datasets", "models/weights", "models/trained", "cache"):
        (root / name).mkdir(parents=True, exist_ok=True)


def save_config(config: Config) -> Path:
    path = config_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    text = path.read_text(encoding="utf-8") if path.exists() else ""
    boundary = re.search(r"^\s*\[", text, re.MULTILINE)
    split = boundary.start() if boundary else len(text)
    top = re.sub(r"^\s*(?:data_root|projects_root)\s*=.*\n?", "", text[:split], flags=re.MULTILINE)
    lines = [f"data_root = {json.dumps(str(config.data_root), ensure_ascii=False)}"]
    if config.projects_root is not None:
        lines.append(f"projects_root = {json.dumps(str(config.projects_root), ensure_ascii=False)}")
    updated = "\n".join(lines) + "\n" + top + text[split:]
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, encoding="utf-8", delete=False) as stream:
        pending = Path(stream.name)
        stream.write(updated)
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
