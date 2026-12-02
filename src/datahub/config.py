"""Resolve catalog paths from flags, environment, and user configuration."""

from __future__ import annotations

import os
import re
import shlex
import tempfile
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_THEME = "monochrome"


@dataclass(frozen=True)
class Config:
    data_root: Path
    projects_root: Path | None = None
    dataset_roots: tuple[Path, ...] = ()
    model_roots: tuple[Path, ...] = ()
    discovery: dict[str, bool] = field(default_factory=dict)
    archive_root: Path | None = None
    remotes: dict[str, dict[str, str]] = field(default_factory=dict)
    theme: str = DEFAULT_THEME
    catalog_file: Path | None = None

    @property
    def archives(self) -> Path:
        return self.archive_root or self.data_root / "archive"

    def roots(self, kind: str) -> tuple[Path, ...]:
        managed = self.data_root / f"{kind}s"
        extra = self.dataset_roots if kind == "dataset" else self.model_roots
        return tuple(dict.fromkeys((managed, *extra)))

    @property
    def db_path(self) -> Path:
        return self.catalog_file or self.data_root / "catalog.db"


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
    ui = settings.get("ui", {})
    if not isinstance(ui, dict) or not isinstance(ui.get("theme", DEFAULT_THEME), str):
        raise ValueError("[ui] theme must be a string")  # noqa: TRY004 - invalid config values are reported by the CLI.
    return Config(absolute(data or settings.get("data_root") or Path.home() / "data"),
                  absolute(projects) if projects else None, roots("dataset_roots"), roots("model_roots"),
                  discovery, absolute(archive) if archive else None, remotes, ui.get("theme", DEFAULT_THEME))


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


def save_preferences(updates: dict, *, section: str | None = None) -> Path:
    """Update named preferences while preserving other TOML and comments."""
    import tomlkit

    path = config_path()
    try:
        original = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        original = ""
    try:
        document = tomlkit.parse(original)
        if section is not None and section not in document:
            document[section] = tomlkit.table()
        destination = document[section] if section is not None else document
        for key, value in updates.items():
            if value is None:
                destination.pop(key, None)
            else:
                destination[key] = value
        updated = tomlkit.dumps(document)
        tomllib.loads(updated)
    except (ValueError, TypeError, tomlkit.exceptions.TOMLKitError) as error:
        raise ValueError(f"Cannot update configuration in {path}: {error}") from error
    if updated == original:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, encoding="utf-8", delete=False) as stream:
        pending = Path(stream.name)
        stream.write(updated)
    try:
        if path.exists() and path.read_text(encoding="utf-8") != original:
            raise ValueError(f"Configuration changed while saving {path}. Try again.")
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)
    return path


def save_config(config: Config) -> Path:
    return save_preferences({"data_root": str(config.data_root),
                             "projects_root": str(config.projects_root) if config.projects_root else None})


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
