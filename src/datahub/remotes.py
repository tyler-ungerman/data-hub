"""Dispatch catalog transfers to named remotes."""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import shutil
import subprocess
import tempfile
from pathlib import Path
from urllib.parse import urlsplit

from . import archive, catalog
from .config import Config


def _remote(config: Config, name: str) -> dict:
    try:
        remote = config.remotes[name]
    except KeyError as error:
        raise ValueError(f"Unknown remote: {name}") from error
    if not isinstance(remote.get("target"), str) or not remote["target"]:
        raise ValueError(f"Remote {name} requires a target")
    return remote


def _safe_key(ident: str) -> str:
    parts = ident.split("/")
    if any(not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.:-]*", part) or part in {".", ".."} for part in parts):
        raise ValueError("Use a catalog ID with portable path components for remote transfers")
    return "/".join(part.replace(":", "_") for part in parts)


def transport(config: Config, name: str, ident: str, local: Path, *, pull: bool = False,
              is_file: bool | None = None, object_name: str = "payload") -> list[str]:
    remote = _remote(config, name)
    key, kind = f"{_safe_key(ident)}/{object_name}", remote.get("type")
    target = remote["target"]
    # Sync directories preserve their contents. Single files need a destination that retains the name.
    if is_file is None:
        is_file = local.is_file()
    if kind == "ssh":
        host, sep, folder = target.partition(":")
        if (not sep or not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.@-]*", host)
                or not re.fullmatch(r"/[A-Za-z0-9_./-]*", folder)
                or ".." in folder.split("/")):
            raise ValueError("SSH target must be user@host:/absolute/path with portable path components")
        endpoint = f"{host}:{folder.rstrip('/')}/{key}"
        source = str(local) if is_file else local.as_posix() + "/"
        dest = endpoint if is_file else endpoint + "/"
        command = ["rsync", "-avh", "--progress"]
        if not pull:
            parent = endpoint.partition(":")[2].rsplit("/", 1)[0]
            command += ["--rsync-path", f"mkdir -p {shlex.quote(parent)} && rsync"]
        return command + ["--", *([dest, source] if pull else [source, dest])]
    if kind == "s3":
        location = urlsplit(target)
        if location.scheme != "s3" or not location.netloc or location.query or location.fragment:
            raise ValueError("S3 target must be s3://bucket/prefix")
        endpoint = target.rstrip("/") + "/" + key
        if backend := remote.get("rclone_remote"):
            endpoint = f"{backend}:{location.netloc}{location.path.rstrip('/')}/{key}"
            return ["rclone", "copyto" if is_file else "copy", "--progress", "--",
                    *([endpoint, str(local)] if pull else [str(local), endpoint])]
        command = ["aws"]
        if endpoint_url := remote.get("endpoint_url"):
            command += ["--endpoint-url", endpoint_url]
        return command + ["s3", "cp" if is_file else "sync",
                          *([endpoint, str(local)] if pull else [str(local), endpoint])]
    if kind == "modal":
        volume, sep, folder = target.partition(":")
        if not sep or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", volume) or not folder.startswith("/"):
            raise ValueError("Modal target must be volume:/absolute/path")
        endpoint = f"{folder.rstrip('/')}/{key}"
        args = [endpoint, str(local)] if pull else [str(local), endpoint]
        return ["modal", "volume", "get" if pull else "put", volume, *args]
    raise ValueError(f"Unsupported remote type: {kind}")


def _execute(argv: list[str], remote: str) -> None:
    if not shutil.which(argv[0]):
        raise ValueError(f"Install the {argv[0]} CLI to use remote {remote}")
    subprocess.run(argv, check=True)


def _display(commands: list[list[str]]) -> str:
    format_command = subprocess.list2cmdline if os.name == "nt" else shlex.join
    return "\n".join(format_command(command) for command in commands)


def transfer(config: Config, ident: str, remote: str, *, dry_run: bool = False, pull: bool = False,
             destination: Path | None = None) -> str:
    _remote(config, remote)
    known = next((item for item in catalog.list_items(config) if item["id"] == ident), None)
    if not pull:
        if known is None or known["status"] != "online":
            raise ValueError("Only online catalog items can be pushed")
        path = Path(known["path"])
        if not path.exists():
            raise ValueError(f"Path is unavailable: {path}")
        payload = transport(config, remote, ident, path)
        if dry_run:
            marker = transport(config, remote, ident, Path("manifest.json"), is_file=True, object_name="manifest.json")
            return _display([payload, marker])
        with tempfile.TemporaryDirectory(prefix="datahub-sync-") as directory:
            manifest = archive._manifest(path)
            _execute(payload, remote)
            if archive._manifest(path) != manifest:
                raise ValueError("Source changed during transfer")
            file = Path(directory) / "manifest.json"
            file.write_text(json.dumps({"id": ident, "type": known["type"], "content": manifest}), encoding="utf-8")
            marker = transport(config, remote, ident, file, is_file=True, object_name="manifest.json")
            _execute(marker, remote)
        return _display([payload, marker])

    if destination is None:
        if known is None:
            raise ValueError("Specify --destination for an item that is not in the local catalog")
        destination = Path(known["path"])
    destination = destination.expanduser().absolute()
    if dry_run:
        marker = transport(config, remote, ident, Path("manifest.json"), pull=True,
                           is_file=True, object_name="manifest.json")
        return _display([marker]) + f"\nVerified payload destination: {destination}"
    if destination.exists() or destination.is_symlink() or known and known["status"] == "archived":
        raise ValueError(f"Destination is already present or archived: {destination}")
    if known and Path(known["path"]) != destination:
        raise ValueError(f"Catalog ID already points to {known['path']}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent, prefix=".datahub-remote-") as directory:
        stage = Path(directory)
        file = stage / "manifest.json"
        marker = transport(config, remote, ident, file, pull=True, is_file=True, object_name="manifest.json")
        _execute(marker, remote)
        if not file.is_file() or file.stat().st_size > 64 * 1024**2:
            raise ValueError("Remote manifest is missing or too large")
        manifest = json.loads(file.read_text(encoding="utf-8"))
        if (not isinstance(manifest, dict) or manifest.get("id") != ident or
                manifest.get("type") not in {"dataset", "model"} or
                known and known["type"] != manifest["type"]):
            raise ValueError("Remote manifest does not match the catalog ID or type")
        expected = manifest.get("content")
        if not isinstance(expected, dict) or type(expected.get("is_file")) is not bool:
            raise ValueError("Remote manifest has no valid content metadata")
        payload_path = stage / "payload"
        payload = transport(config, remote, ident, payload_path, pull=True, is_file=expected["is_file"])
        _execute(payload, remote)
        if archive._manifest(payload_path) != expected:
            raise ValueError("Remote contents do not match the manifest")
        if destination.exists() or destination.is_symlink():
            raise ValueError(f"Destination appeared during the transfer: {destination}")
        payload_path.rename(destination)
        if known:
            catalog.cmd_scan(argparse.Namespace(config=config, quiet=True))
        else:
            catalog.cmd_register(argparse.Namespace(config=config, id=ident, path=destination,
                                                    type=manifest["type"], tags="", notes=f"Pulled from {remote}"))
    return f"Verified and restored {ident} at {destination}"
