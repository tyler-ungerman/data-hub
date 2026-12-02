"""Read-only inventory of configured roots and third-party caches."""

from __future__ import annotations

import json
import os
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

from . import catalog, gguf
from .config import Config

DATA_FORMATS = {".csv", ".tsv", ".jsonl", ".ndjson", ".parquet", ".arff", ".arrow"}
MODEL_FORMATS = {".safetensors", ".gguf", ".onnx", ".pt", ".pth", ".bin", ".ckpt", ".mlmodel", ".pkl", ".joblib"}
ADAPTERS = ("hf_cache", "ollama", "lmstudio", "llamacpp", "torch", "kagglehub")


@dataclass(frozen=True)
class Root:
    path: Path
    name: str
    adapter: str
    kind: str


@dataclass(frozen=True)
class Entry:
    id: str
    path: Path
    root: Root
    size: int | None = None
    files: tuple[Path, ...] | None = None
    schema: dict | None = None


def accessible(path: Path) -> bool:
    try:
        return not (getattr(path.stat(), "st_flags", 0) & catalog.SF_DATALESS)
    except OSError:
        return False


def root_online(path: Path) -> bool:
    if not accessible(path):
        return False
    if path.is_file():
        return True
    try:
        with os.scandir(path) as iterator:
            next(iterator, None)
        return True
    except OSError:
        return False


def volume_of(path: Path) -> Path:
    if path.parts[:2] == ("/", "Volumes") and len(path.parts) >= 3:
        return Path(*path.parts[:3])
    return next((part for part in (path, *path.parents) if os.path.ismount(part)), Path(path.anchor or "/"))


def walk(root: Root, *, legacy: bool = False, known: set[Path] | None = None) -> Iterator[Entry]:
    if not accessible(root.path):
        return
    stack = [root.path]
    while stack:
        path = stack.pop()
        if path != root.path and (path.is_symlink() or not accessible(path)):
            continue
        rel = path.relative_to(root.path)
        if path.is_file():
            formats = DATA_FORMATS if root.kind == "dataset" else MODEL_FORMATS
            if root.kind == "model" and path.suffix.lower() == ".gguf":
                if gguf.is_projector(path.name):
                    continue
                if match := gguf.SHARD.fullmatch(path.name):
                    if int(match["part"]) != 1:
                        continue
                    try:
                        shard_set = gguf.local_gguf(path)
                        files = (*shard_set.shards, *((shard_set.mmproj,) if shard_set.mmproj else ()))
                        yield Entry(rel.as_posix() if rel.parts else path.name, path, root,
                                    sum(file.stat().st_size for file in files), files)
                    except (OSError, ValueError):
                        yield Entry(rel.as_posix() if rel.parts else path.name, path, root)
                    continue
            if path.suffix.lower() in formats or legacy and len(rel.parts) <= 2 or path in (known or ()):
                yield Entry(rel.as_posix() if rel.parts else path.name, path, root)
            continue
        children = catalog.visible_children(path)
        if root.kind == "dataset":
            bundle = not (path / ".datahub-category").is_file() and (
                bool({child.name for child in children} & catalog.DATASET_MARKER_FILES)
                or any(child.name in catalog.DATASET_MARKER_DIRS and child.is_dir() for child in children)
                or path != root.path and any(child.suffix.lower() in DATA_FORMATS for child in children)
                or legacy and len(rel.parts) == 1 and bool(children) and all(c.is_file() for c in children)
            )
        else:
            bundle = catalog.is_single_model_dir(path, children)
        if path in (known or ()) or bundle and (path != root.path or not legacy):
            yield Entry(rel.as_posix() if rel.parts else path.name, path, root)
        else:
            stack.extend(reversed(children))


def infer_type(path: Path) -> str:
    children = catalog.visible_children(path) if path.is_dir() else []
    if path.suffix.lower() in MODEL_FORMATS or catalog.is_single_model_dir(path, children):
        return "model"
    if any(child.suffix.lower() in MODEL_FORMATS for child in children):
        return "model"
    return "dataset"


def cache_roots(config: Config, *, include_disabled: bool = False) -> list[Root]:
    home = Path.home()
    cache = Path(os.getenv("XDG_CACHE_HOME") or home / ".cache").expanduser()
    if os.name == "nt":
        windows_cache = Path(os.getenv("LOCALAPPDATA") or home / "AppData/Local")
    else:
        windows_cache = cache
    hf = Path(os.getenv("HF_HUB_CACHE") or Path(os.getenv("HF_HOME") or cache / "huggingface") / "hub")
    ollama = Path(os.getenv("OLLAMA_MODELS") or home / ".ollama/models")
    torch = Path(os.getenv("TORCH_HOME") or cache / "torch") / "hub"
    kaggle = Path(os.getenv("KAGGLEHUB_CACHE") or cache / "kagglehub") / "datasets"
    studio = Path(os.getenv("LMSTUDIO_MODELS") or home / ".lmstudio/models")
    llama = Path(os.getenv("LLAMA_CACHE") or windows_cache / "llama.cpp")
    roots = [
        (hf, "hf_cache", "dataset"), (hf, "hf_cache", "model"),
        (ollama, "ollama", "model"), (studio, "lmstudio", "model"),
        (cache / "lm-studio/models", "lmstudio", "model"), (llama, "llamacpp", "model"),
        (torch, "torch", "model"), (kaggle, "kagglehub", "dataset"),
    ]
    if os.name == "nt":
        roots += [(windows_cache / "LM Studio/models", "lmstudio", "model")]
    return list(dict.fromkeys(Root(path.expanduser().absolute(), adapter, adapter, kind)
                              for path, adapter, kind in roots if include_disabled or config.discovery.get(adapter, True)))


def _snapshot_files(path: Path, cache: Path) -> tuple[Path, ...]:
    files = []
    for directory, _, names in os.walk(path, followlinks=False):
        for name in sorted(names):
            candidate = Path(directory) / name
            try:
                resolved = candidate.resolve(strict=True)
                if resolved.is_relative_to(cache) and resolved.is_file():
                    files.append(candidate)
            except (OSError, RuntimeError):
                continue
    return tuple(files)


def _hf(root: Root) -> Iterator[Entry]:
    prefix = f"{root.kind}s--"
    for repo in catalog.visible_children(root.path):
        if not repo.name.startswith(prefix):
            continue
        snapshots = [path for path in catalog.visible_children(repo / "snapshots") if path.is_dir()]
        if not snapshots:
            continue
        try:
            revision = (repo / "refs/main").read_text(encoding="utf-8").strip()
        except OSError:
            revision = ""
        try:
            ordered = sorted(snapshots, key=lambda path: (path.name == revision, path.stat().st_mtime), reverse=True)
            for snap in ordered:
                files = _snapshot_files(snap, repo.resolve())
                unique = {file.resolve() for file in files}
                size = sum(file.stat().st_size for file in unique)
                if size:
                    yield Entry(repo.name.removeprefix(prefix).replace("--", "/"), snap, root, size, files)
                    break
        except (OSError, RuntimeError):
            continue


def _ollama(root: Root) -> Iterator[Entry]:
    manifests = root.path / "manifests"
    for directory, _, names in os.walk(manifests, followlinks=False):
        for name in sorted(names):
            manifest = Path(directory) / name
            parts = manifest.relative_to(manifests).parts
            if len(parts) < 4 or manifest.is_symlink():
                continue
            try:
                data = json.loads(manifest.read_text(encoding="utf-8"))
                layers = [data.get("config") or {}, *data.get("layers", [])]
                blobs = set()
                for layer in layers:
                    digest = str(layer.get("digest", ""))
                    algorithm, _, checksum = digest.partition(":")
                    if algorithm == "sha256" and len(checksum) == 64 and all(c in "0123456789abcdef" for c in checksum):
                        blobs.add(root.path / "blobs" / f"sha256-{checksum}")
                files = tuple(sorted(blob for blob in blobs if blob.is_file() and not blob.is_symlink()))
                model = "/".join(parts[2:-1]) if parts[1] == "library" else "/".join(parts[1:-1])
                ident = f"{model}:{name}"
                yield Entry(ident, manifest, root, sum(file.stat().st_size for file in files), files,
                            {"format": "ollama", "ollama_model": ident, "blob_count": len(files)})
            except (OSError, ValueError, TypeError, AttributeError):
                continue


def discover(root: Root) -> Iterator[Entry]:
    if not accessible(root.path):
        return
    if root.adapter == "hf_cache":
        yield from _hf(root)
    elif root.adapter == "ollama":
        yield from _ollama(root)
    else:
        yield from walk(root)
