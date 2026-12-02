"""Content manifests, duplicate detection, and verified cold archives."""

from __future__ import annotations

import gzip
import hashlib
import io
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import tarfile
import tempfile
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path, PurePosixPath

from . import catalog
from .config import Config
from .discover import cache_roots, discover
from .hardware import GIB


def _digest(stream) -> str:
    return hashlib.file_digest(stream, "sha256").hexdigest()


def _file_digest(path: Path) -> str:
    with path.open("rb") as stream:
        return _digest(stream)


def _manifest(path: Path, *, raw_only: bool = False) -> dict:
    if path.is_symlink() or not path.exists():
        raise ValueError(f"Cannot verify an unavailable path or symlink: {path}")
    root = path / "raw" if raw_only and (path / "raw").is_dir() else path
    candidates = sorted(root.rglob("*")) if root.is_dir() else [root]
    files = {}
    directories = []
    for file in candidates:
        relative = file.relative_to(path).as_posix() if file != path else "."
        mode = file.lstat().st_mode
        if stat.S_ISDIR(mode):
            directories.append(relative)
        elif stat.S_ISREG(mode):
            before = file.stat()
            digest = _file_digest(file)
            after = file.stat()
            if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
                raise ValueError(f"File changed while hashing: {file}")
            files[relative] = {"size": after.st_size, "sha256": digest}
        else:
            raise ValueError(f"Cannot hash symlinks or special files: {file}")
    payload = {"files": files, "directories": directories, "is_file": path.is_file()}
    payload["sha256"] = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
    return payload


def verify(config: Config, ident: str | None = None, *, update: bool = False) -> list[dict]:
    items = catalog.list_items(config) if ident is None else []
    if ident:
        with catalog.database(config) as conn:
            kind, row = catalog._resolve_item(conn, ident)
        items = [{**dict(row), "type": kind, "path": str(catalog.item_path(config, row))}]
    results = []
    for item in items:
        path = Path(item["path"])
        if item["status"] != "online" or not path.exists():
            results.append({"id": item["id"], "status": "missing" if item["status"] == "online" else item["status"]})
            continue
        if item["source_adapter"] == "ollama":
            root = next((root for root in cache_roots(config) if root.adapter == "ollama" and
                         root.path.as_posix() == item["root_path"]), None)
            entry = next((entry for entry in discover(root) if entry.path == path), None) if root else None
            if entry is None:
                results.append({"id": item["id"], "status": "missing"})
                continue
            files = {blob.name: {"size": blob.stat().st_size, "sha256": _file_digest(blob)} for blob in entry.files or ()}
            actual = {"files": files, "sha256": hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()}
        elif item["source_adapter"] == "hf_cache":
            root = next((root for root in cache_roots(config) if root.adapter == "hf_cache" and
                         root.kind == item["type"] and root.path.as_posix() == item["root_path"]), None)
            entry = next((entry for entry in discover(root) if entry.path == path), None) if root else None
            if entry is None:
                results.append({"id": item["id"], "status": "missing"})
                continue
            files = {file.relative_to(path).as_posix(): {"size": file.stat().st_size, "sha256": _file_digest(file)}
                     for file in entry.files or ()}
            actual = {"files": files, "sha256": hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()}
        else:
            actual = _manifest(path, raw_only=item["type"] == "dataset")
        previous = json.loads(item["manifest"]) if item["manifest"] else None
        result = {"id": item["id"], "sha256": actual["sha256"], "file_count": len(actual["files"])}
        if update or previous is None:
            table = f"{item['type']}s"
            with catalog.database(config) as conn:
                conn.execute(f"UPDATE {table} SET manifest=? WHERE id=? AND status='online'",
                             (json.dumps(actual), item["id"]))
            result["status"] = "updated" if previous else "recorded"
        else:
            old, new = previous["files"], actual["files"]
            result.update(missing=sorted(old.keys() - new.keys()), added=sorted(new.keys() - old.keys()),
                          modified=sorted(key for key in old.keys() & new.keys() if old[key] != new[key]))
            result["status"] = "ok" if previous["sha256"] == actual["sha256"] else "changed"
        results.append(result)
    return results


def dedup(config: Config, *, minimum: int = 1024**2) -> dict:
    by_size: dict[int, list[Path]] = defaultdict(list)
    paths = set()
    for item in catalog.list_items(config, status="online"):
        if item["source_adapter"] in {"ollama", "hf_cache"}:
            continue
        paths.update(catalog.collect_files(Path(item["path"]))[2])
    for kind in ("dataset", "model"):
        for path in config.roots(kind):
            paths.update(catalog.collect_files(path)[2])
    for root in cache_roots(config):
        if root.adapter not in {"ollama", "hf_cache", "lmstudio"}:
            continue
        if root.adapter == "ollama":
            paths.update(path for path in (root.path / "blobs").glob("sha256-*") if path.is_file())
        elif root.adapter == "hf_cache":
            for repo in root.path.glob(f"{root.kind}s--*"):
                paths.update(path for path in (repo / "blobs").glob("*") if path.is_file())
        else:
            paths.update(file for entry in discover(root) for file in catalog.collect_files(entry.path)[2])
    inodes = set()
    for path in sorted(paths):
        try:
            info = path.stat()
        except OSError:
            continue
        inode = (info.st_dev, info.st_ino)
        if info.st_size < minimum or info.st_ino and inode in inodes:
            continue
        inodes.add(inode)
        by_size[info.st_size].append(path)
    groups = []
    for size, copies in by_size.items():
        if len(copies) < 2:
            continue
        matches = defaultdict(list)
        for file in copies:
            matches[_file_digest(file)].append(str(file))
        groups.extend({"paths": group, "size_bytes": size, "sha256": digest,
                       "reclaimable_bytes": (len(group) - 1) * size}
                      for digest, group in matches.items() if len(group) > 1)
    groups.sort(key=lambda group: (-group["reclaimable_bytes"], group["paths"]))
    total = sum(group["reclaimable_bytes"] for group in groups)
    return {"groups": groups, "reclaimable_bytes": total, "reclaimable_gb": total / GIB}


def _zstd():
    try:
        from compression import zstd
        return zstd
    except ImportError:
        try:
            import zstandard
            return zstandard
        except ImportError:
            return None


@contextmanager
def _compressed(path: Path, mode: str, *, zstd: bool):
    if not zstd:
        with gzip.open(path, mode) as stream:
            yield stream
    elif library := _zstd():
        with library.open(path, mode) as stream:
            yield stream
    else:
        binary = shutil.which("zstd")
        if not binary:
            raise ValueError("Install zstandard or the zstd CLI to open this archive")
        if mode == "wb":
            with path.open("wb") as target, subprocess.Popen([binary, "-q", "-c"], stdin=subprocess.PIPE, stdout=target) as process:
                with process.stdin as stream:
                    yield stream
                if process.wait():
                    raise ValueError("zstd compression failed")
        else:
            with subprocess.Popen([binary, "-q", "-d", "-c", "--", str(path)], stdout=subprocess.PIPE) as process:
                with process.stdout as stream:
                    yield stream
                if process.wait():
                    raise ValueError("zstd decompression failed")


def _make_archive(source: Path, archive: Path, manifest: dict, *, zstd: bool) -> None:
    with _compressed(archive, "wb", zstd=zstd) as stream, tarfile.open(fileobj=stream, mode="w|", dereference=True) as tar:
        body = json.dumps(manifest, sort_keys=True).encode()
        info = tarfile.TarInfo("manifest.json")
        info.size = len(body)
        tar.addfile(info, io.BytesIO(body))
        tar.add(source, arcname="payload", recursive=False)
        for name in manifest["directories"]:
            tar.add(source / name, arcname=f"payload/{name}", recursive=False)
        for name in manifest["files"]:
            if name != ".":
                tar.add(source / name, arcname=f"payload/{name}", recursive=False)


def _read_archive(archive: Path, *, extract: Path | None = None, zstd: bool | None = None) -> dict:
    if zstd is None:
        zstd = archive.suffix == ".zst"
    with _compressed(archive, "rb", zstd=zstd) as stream, tarfile.open(fileobj=stream, mode="r|") as tar:
        marker = tar.next()
        if marker is None or marker.name != "manifest.json" or not marker.isfile() or marker.size > 64 * 1024**2:
            raise ValueError("Missing or invalid archive manifest")
        manifest = json.load(tar.extractfile(marker))
        seen, directories = {}, set()
        has_root = False
        while member := tar.next():
            parts = PurePosixPath(member.name).parts
            if not parts or parts[0] != "payload" or ".." in parts or any("\\" in part or ":" in part for part in parts):
                raise ValueError(f"Unsafe archive member: {member.name}")
            relative = PurePosixPath(*parts[1:]).as_posix()
            if relative in seen or relative in directories or relative == "." and has_root:
                raise ValueError(f"Duplicate archive entry: {member.name}")
            if relative == ".":
                has_root = True
                if member.isfile() != manifest["is_file"]:
                    raise ValueError("Archive payload type differs from manifest")
            target = extract.joinpath(*parts) if extract is not None else None
            if member.isdir():
                if relative != ".":
                    directories.add(relative)
                if target is not None:
                    target.mkdir(parents=True, exist_ok=True)
            elif member.isfile():
                if relative not in manifest["files"]:
                    raise ValueError(f"Unexpected archive member: {member.name}")
                with tar.extractfile(member) as content:
                    digest = hashlib.sha256()
                    with target.open("xb") if target is not None else io.BytesIO() as output:
                        while chunk := content.read(1024**2):
                            digest.update(chunk)
                            if target is not None:
                                output.write(chunk)
                    seen[relative] = {"size": member.size, "sha256": digest.hexdigest()}
                if target is not None and sys.platform != "win32":
                    target.chmod(member.mode & 0o777)
            else:
                raise ValueError(f"Archive contains an unsupported member: {member.name}")
        if not has_root or seen != manifest["files"] or directories != set(manifest["directories"]):
            raise ValueError("Archive file hashes or counts do not match its manifest")
        # Drain the compressed stream so its checksum is verified as well.
        while stream.read(1024**2):
            pass
    return manifest


def _archive_name(ident: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9._-]+", "_", ident).strip("._-")[:100] or "item"
    return cleaned if cleaned == ident else cleaned + "-" + hashlib.sha256(ident.encode()).hexdigest()[:10]


def archive(config: Config, ident: str) -> Path:
    with catalog.database(config) as conn:
        conn.execute("BEGIN IMMEDIATE")
        kind, row = catalog._resolve_item(conn, ident)
        if row["status"] != "online" or row["source_adapter"] not in {"managed", "registered"}:
            raise ValueError("Only online managed or registered items can be archived")
        if conn.execute("SELECT 1 FROM usages WHERE item_type=? AND item_id=?", (kind, row["id"])).fetchone():
            raise ValueError("This item has indexed project references")
        source = catalog.item_path(config, row)
        actual = source.resolve()
        if source.is_symlink() or actual == Path(actual.anchor) or config.data_root.resolve().is_relative_to(actual):
            raise ValueError("The item is a symlink, catalog root or filesystem root")
        for table in ("datasets", "models"):
            for other in conn.execute(f"SELECT id, abs_path FROM {table} WHERE status='online'"):
                if table == f"{kind}s" and other["id"] == row["id"]:
                    continue
                path = Path(other["abs_path"]).resolve()
                if path.is_relative_to(actual) or actual.is_relative_to(path):
                    raise ValueError(f"Item overlaps catalog item {other['id']}")
        if config.archives.resolve().is_relative_to(actual):
            raise ValueError("Archive location must be outside the item")
        config.archives.mkdir(parents=True, exist_ok=True)
        supports_zstd = bool(_zstd() or shutil.which("zstd"))
        if not supports_zstd:
            print("zstd is unavailable, using gzip.", file=sys.stderr)
        target = config.archives / (_archive_name(row["id"]) + (".tar.zst" if supports_zstd else ".tar.gz"))
        if target.exists():
            raise ValueError(f"Archive already exists: {target}")
        with tempfile.TemporaryDirectory(dir=config.archives, prefix=".archive-") as staging:
            draft = Path(staging) / target.name
            manifest = _manifest(source)
            _make_archive(source, draft, manifest, zstd=supports_zstd)
            if _read_archive(draft) != manifest or _manifest(source) != manifest:
                raise ValueError("Source changed during archiving or archive verification failed")
            draft.rename(target)
        removed = Path(tempfile.mkdtemp(dir=source.parent, prefix=".archived-"))
        backup = removed / "payload"
        try:
            source.rename(backup)
            if _manifest(backup) != manifest:
                raise ValueError("Source changed during archiving")
            conn.execute(f"UPDATE {kind}s SET status='archived', archive_path=? WHERE id=?",
                         (target.as_posix(), row["id"]))
            conn.commit()
        except BaseException:
            if backup.exists():
                if source.exists() or source.is_symlink():
                    raise ValueError(f"Original moved to {backup} because its destination reappeared. Archive retained at {target}.")
                backup.rename(source)
            target.unlink(missing_ok=True)
            removed.rmdir()
            raise
        try:
            shutil.rmtree(removed)
        except OSError as error:
            print(f"Archive verified. Temporary backup remains at {removed}: {error}", file=sys.stderr)

    return target


def restore(config: Config, ident: str) -> Path:
    with catalog.database(config) as conn:
        conn.execute("BEGIN IMMEDIATE")
        kind, row = catalog._resolve_item(conn, ident)
        if row["status"] != "archived":
            raise ValueError("Item is not archived")
        source, target = Path(row["archive_path"]), catalog.item_path(config, row)
        if target.exists() or target.is_symlink():
            raise ValueError(f"Restore destination already exists: {target}")
        volume = Path(row["volume"]) if row["volume"] else None
        if volume and not os.path.ismount(volume):
            raise ValueError(f"Restore volume is offline: {volume}")
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=target.parent, prefix=".restore-") as tmp:
            root = Path(tmp)
            _read_archive(source, extract=root)
            (root / "payload").rename(target)
            try:
                conn.execute(f"UPDATE {kind}s SET status='online', archive_path='' WHERE id=?", (row["id"],))
                conn.commit()
            except BaseException:
                target.rename(root / "payload")
                raise
        source.unlink()
    return target
