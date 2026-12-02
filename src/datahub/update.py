"""Offer package updates before an interactive TUI session."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import sysconfig
import tomllib
from http.client import HTTPException
from importlib.metadata import PackageNotFoundError, distribution
from pathlib import Path
from urllib.request import urlopen

from packaging.specifiers import SpecifierSet
from packaging.version import InvalidVersion, Version

PACKAGE = "datahub-cli"
OPT_OUT = "DHUB_NO_UPDATE_CHECK"


def _latest_version(current: Version) -> Version | None:
    try:
        with urlopen(f"https://pypi.org/pypi/{PACKAGE}/json", timeout=1.5) as response:
            release = json.loads(response.read(1024 * 1024))
        if not any(not file.get("yanked", False) for file in release["urls"]):
            return None
        info = release["info"]
        latest = Version(info["version"])
        python = ".".join(map(str, sys.version_info[:3]))
        supported = SpecifierSet(info.get("requires_python") or "").contains(python)
    except (OSError, HTTPException, ValueError, TypeError, KeyError, AttributeError):
        return None
    if supported and latest > current and not latest.is_prerelease:
        return latest
    return None


def _installer() -> str | None:
    try:
        package = distribution(PACKAGE)
        if package.read_text("direct_url.json"):
            return None
        installer = (package.read_text("INSTALLER") or "").strip()
    except (OSError, PackageNotFoundError):
        return None
    prefix = Path(sys.prefix)
    if installer == "uv":
        if (prefix / "uv-receipt.toml").is_file():
            return "uv-tool"
        # uvx uses relocatable environments stored in uv's cache. The parent
        # directory identifies the cache even when UV_CACHE_DIR was customized.
        if prefix.parent.name.startswith("archive-v"):
            return "uvx"
    if (prefix / "pipx_metadata.json").is_file():
        return "pipx"
    if installer == "pip":
        externally_managed = Path(sysconfig.get_path("stdlib")) / "EXTERNALLY-MANAGED"
        if sys.prefix != sys.base_prefix or not externally_managed.is_file():
            return "pip"
    return None


def _uv_tool_allows(latest: Version) -> bool:
    try:
        with (Path(sys.prefix) / "uv-receipt.toml").open("rb") as receipt:
            requirements = tomllib.load(receipt)["tool"]["requirements"]
        requirement = next(entry for entry in requirements if entry["name"] == PACKAGE)
        return SpecifierSet(requirement.get("specifier", "")).contains(latest)
    except (OSError, ValueError, TypeError, KeyError, StopIteration):
        return False


def _upgrade_command(installer: str, latest: Version) -> list[str] | None:
    if installer == "pip":
        return [sys.executable, "-m", "pip", "install", "--upgrade", f"{PACKAGE}=={latest}"]
    if installer == "pipx":
        if pipx := shutil.which("pipx"):
            return [pipx, "upgrade", PACKAGE]
    elif uv := shutil.which("uv"):
        if installer == "uv-tool":
            if _uv_tool_allows(latest):
                return [uv, "tool", "upgrade", PACKAGE]
            return None
        return [uv, "tool", "run", "--isolated", "--refresh", "--from", PACKAGE, "dhub"]
    return None


def maybe_update(version: str, argv: list[str]) -> int | None:
    """Return the updated launch's exit code, or None to start the current TUI."""
    if os.environ.get(OPT_OUT) or not all(stream.isatty() for stream in (sys.stdin, sys.stdout, sys.stderr)):
        return None
    try:
        current = Version(version)
    except InvalidVersion:
        return None
    installer = _installer()
    if not installer or current.is_devrelease:
        return None
    latest = _latest_version(current)
    if latest is None or (command := _upgrade_command(installer, latest)) is None:
        return None

    print(f"Dhub {latest} is available (installed: {current}).", file=sys.stderr)
    print("  1) Update now\n  2) Skip", file=sys.stderr)
    choice = ""
    while choice not in {"1", "2"}:
        print("Choose [2]: ", end="", file=sys.stderr, flush=True)
        try:
            choice = input().strip() or "2"
        except EOFError:
            return None
    if choice == "2":
        return None

    env = {**os.environ, OPT_OUT: "1"}
    if installer == "uv-tool":
        env["UV_TOOL_DIR"] = str(Path(sys.prefix).parent)
    elif installer == "pipx":
        env["PIPX_HOME"] = str(Path(sys.prefix).parent.parent)
    try:
        if installer == "uvx":
            return subprocess.run([*command, *argv], env=env, check=False).returncode
        if subprocess.run(command, env=env, check=False).returncode == 0:
            upgraded = Version(distribution(PACKAGE).version)
            if upgraded > current:
                return subprocess.run([sys.executable, "-m", "datahub", *argv], env=env, check=False).returncode
            print("The installer kept the existing version.", file=sys.stderr)
    except (OSError, PackageNotFoundError, InvalidVersion) as error:
        print(f"Dhub update could not continue: {error}", file=sys.stderr)
    print("Continuing with the current Dhub session.", file=sys.stderr)
    return None
