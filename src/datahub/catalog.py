"""Lightweight CLI to index, inspect schemas, and track project usages for ~/data."""

from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import os
import re
import sqlite3
import struct
import sys
from collections import Counter
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .config import Config, create_directories, folder_name, resolve_config

SF_DATALESS = 0x40000000
logger = logging.getLogger(__name__)

IGNORED_NAMES = {
    ".DS_Store",
    ".Spotlight-V100",
    ".Trashes",
    ".fseventsd",
    "__pycache__",
    "Thumbs.db",
}

DATASET_MARKER_FILES = {
    "meta.json",
    "dataset_info.json",
    "dataset_dict.json",
    "data.yaml",
}

DATASET_MARKER_DIRS = {
    "raw",
    "processed",
    "train",
    "test",
    "val",
    "valid",
    "validation",
    "images",
    "labels",
}

MODEL_BUNDLE_MARKERS = {
    "config.json",
    "adapter_config.json",
    "params.json",
    "model.safetensors.index.json",
    "pytorch_model.bin.index.json",
}

MODEL_BUNDLE_SUFFIXES = {".mlpackage", ".mlmodelc"}
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp", ".bmp"}
VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}
AUDIO_EXTS = {".wav", ".mp3", ".flac", ".m4a", ".ogg"}
CODE_EXTS = {
    ".py", ".ts", ".tsx", ".js", ".jsx", ".json", ".yaml", ".yml",
    ".toml", ".sh", ".bash", ".zsh", ".cpp", ".cc", ".h", ".hpp",
    ".swift", ".java", ".rs", ".go", ".ipynb", ".env",
}
SKIP_PROJECT_DIRS = {
    ".git", "node_modules", ".venv", "venv", ".conda", "__pycache__",
    "dist", "build", "target", ".next", ".pytest_cache", ".mypy_cache",
}


def is_ignored(name: str) -> bool:
    return name.startswith(".") or name in IGNORED_NAMES


def get_db(config: Config | None = None) -> sqlite3.Connection:
    config = config or resolve_config()
    if not config.db_path.is_file():
        create_directories(config)
    conn = sqlite3.connect(config.db_path, timeout=30)
    conn.row_factory = sqlite3.Row
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS datasets (
            id TEXT PRIMARY KEY,
            category TEXT NOT NULL,
            name TEXT NOT NULL,
            rel_path TEXT NOT NULL,
            size_bytes INTEGER NOT NULL,
            file_count INTEGER NOT NULL,
            source_url TEXT DEFAULT '',
            notes TEXT DEFAULT '',
            schema_json TEXT DEFAULT '',
            updated_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS models (
            id TEXT PRIMARY KEY,
            kind TEXT NOT NULL,
            name TEXT NOT NULL,
            rel_path TEXT NOT NULL,
            size_bytes INTEGER NOT NULL,
            notes TEXT DEFAULT '',
            schema_json TEXT DEFAULT '',
            updated_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS usages (
            item_type TEXT NOT NULL,
            item_id TEXT NOT NULL,
            project TEXT NOT NULL,
            file_path TEXT NOT NULL,
            line_no INTEGER NOT NULL,
            updated_at TEXT NOT NULL,
            PRIMARY KEY (item_type, item_id, file_path, line_no)
        );
        CREATE INDEX IF NOT EXISTS idx_usages_item ON usages(item_id);
        """
    )
    # Auto-migrate older catalog.db tables in place
    for table in ("datasets", "models"):
        cols = {r["name"] for r in conn.execute(f"PRAGMA table_info({table})")}
        if "schema_json" not in cols:
            conn.execute(f"ALTER TABLE {table} ADD COLUMN schema_json TEXT DEFAULT ''")
    return conn


@contextmanager
def database(config: Config | None = None):
    conn = get_db(config)
    try:
        with conn:
            yield conn
    finally:
        conn.close()


def visible_children(path: Path) -> list[Path]:
    try:
        return sorted(
            (p for p in path.iterdir() if not is_ignored(p.name)),
            key=lambda p: p.name.lower(),
        )
    except OSError:
        return []


def collect_files(path: Path) -> tuple[int, int, list[Path]]:
    """Return (total_bytes, file_count, file_paths) skipping hidden files and inner symlinks."""
    try:
        resolved = path.resolve(strict=True)
    except OSError:
        return 0, 0, []

    if resolved.is_file():
        try:
            return resolved.stat().st_size, 1, [resolved]
        except OSError:
            return 0, 0, []

    total_bytes = 0
    file_count = 0
    files: list[Path] = []
    stack = [resolved]

    while stack:
        current = stack.pop()
        try:
            with os.scandir(current) as it:
                for entry in it:
                    if is_ignored(entry.name):
                        continue
                    try:
                        if entry.is_symlink():
                            continue
                        if entry.is_dir(follow_symlinks=False):
                            stack.append(Path(entry.path))
                        elif entry.is_file(follow_symlinks=False):
                            total_bytes += entry.stat(follow_symlinks=False).st_size
                            file_count += 1
                            files.append(Path(entry.path))
                    except OSError:
                        continue
        except OSError:
            continue

    files.sort(key=lambda p: str(p))
    return total_bytes, file_count, files


def fmt_size(num_bytes: int) -> str:
    size = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if size < 1024.0:
            return f"{size:.1f} {unit}"
        size /= 1024.0
    return f"{size:.1f} PB"


def read_meta(path: Path, filename: str = "meta.json") -> tuple[str, str]:
    if not path.is_dir():
        return "", ""
    meta_path = path / filename
    if not meta_path.is_file():
        return "", ""
    try:
        data = json.loads(meta_path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            return "", ""
        return str(data.get("source_url", "") or ""), str(data.get("notes", "") or "")
    except (OSError, json.JSONDecodeError):
        return "", ""


# ---------------------------------------------------------------------------
# Header-only schema introspection (fast, zero heavy dependencies required)
# ---------------------------------------------------------------------------

def _infer_scalar_type(val: str) -> str:
    s = val.strip()
    if not s:
        return "null"
    if s.lower() in ("true", "false"):
        return "bool"
    try:
        int(s)
        return "int"
    except ValueError:
        pass
    try:
        float(s)
        return "float"
    except ValueError:
        return "str"


def _inspect_csv(fp: Path, delimiter: str = ",") -> dict[str, Any]:
    info: dict[str, Any] = {"format": "tsv" if delimiter == "\t" else "csv"}
    try:
        size = fp.stat().st_size
        with fp.open("r", encoding="utf-8", errors="replace", newline="") as f:
            reader = csv.reader(f, delimiter=delimiter)
            header = next(reader, None)
            if not header:
                return info
            samples = [row for _, row in zip(range(5), reader)]
        cols: dict[str, str] = {}
        for i, col_name in enumerate(header[:60]):
            types = {_infer_scalar_type(r[i]) for r in samples if i < len(r)} - {"null"}
            if not types:
                cols[col_name] = "unknown"
            elif types == {"int"}:
                cols[col_name] = "int"
            elif types <= {"int", "float"}:
                cols[col_name] = "float"
            elif types == {"bool"}:
                cols[col_name] = "bool"
            else:
                cols[col_name] = "str"
        info["columns"] = cols
        if len(header) > 60:
            info["total_columns"] = len(header)
        # Fast line count for files <= 80 MB
        if size <= 80 * 1024 * 1024:
            with fp.open("rb") as fb:
                lines = sum(chunk.count(b"\n") for chunk in iter(lambda: fb.read(1 << 20), b""))
            info["rows"] = max(0, lines - 1)
    except OSError:
        pass
    return info


def _inspect_parquet(fp: Path) -> dict[str, Any]:
    info: dict[str, Any] = {"format": "parquet"}
    try:
        import pyarrow.parquet as pq  # type: ignore

        pf = pq.ParquetFile(fp)
        schema = pf.schema_arrow
        info["rows"] = pf.metadata.num_rows
        info["columns"] = {field.name: str(field.type) for field in list(schema)[:60]}
        if len(schema) > 60:
            info["total_columns"] = len(schema)
    except (ImportError, OSError, ValueError) as error:
        logger.debug("Parquet schema unavailable for %s: %s", fp, error)
    return info


def _inspect_jsonl(fp: Path) -> dict[str, Any]:
    info: dict[str, Any] = {"format": "jsonl"}
    try:
        with fp.open("r", encoding="utf-8", errors="replace") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                if isinstance(obj, dict):
                    info["fields"] = {k: type(v).__name__ for k, v in list(obj.items())[:40]}
                break
    except (OSError, json.JSONDecodeError):
        pass
    return info


def _image_dims(fp: Path) -> tuple[int, int] | None:
    try:
        with fp.open("rb") as f:
            head = f.read(24)
            if len(head) >= 24 and head.startswith(b"\x89PNG\r\n\x1a\n") and head[12:16] == b"IHDR":
                return struct.unpack(">II", head[16:24])
            if head.startswith(b"\xff\xd8"):
                f.seek(2)
                while True:
                    marker_start = f.read(1)
                    if not marker_start:
                        break
                    if marker_start != b"\xff":
                        continue
                    marker = f.read(1)
                    while marker == b"\xff":
                        marker = f.read(1)
                    if not marker or marker in (b"\xd8", b"\xd9"):
                        break
                    if marker[0] in (0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF):
                        block = f.read(7)
                        if len(block) == 7:
                            h, w = struct.unpack(">HH", block[3:7])
                            return (w, h)
                        break
                    seg_len_bytes = f.read(2)
                    if len(seg_len_bytes) < 2:
                        break
                    seg_len = struct.unpack(">H", seg_len_bytes)[0]
                    if seg_len < 2:
                        break
                    f.seek(seg_len - 2, os.SEEK_CUR)
    except OSError:
        return None
    return None


def inspect_dataset_schema(root_path: Path, files: list[Path]) -> dict[str, Any]:
    root_path = root_path.resolve()
    ext_counts: Counter[str] = Counter()
    tabular_tables: dict[str, Any] = {}
    seen_parquet_dirs: set[Path] = set()
    images: list[Path] = []
    videos = 0
    audios = 0
    yolo_yaml: Path | None = None

    for fp in files:
        if fp.name == "meta.json":
            continue
        ext = fp.suffix.lower() or "<no_ext>"
        ext_counts[ext] += 1

        if fp.name == "data.yaml":
            yolo_yaml = fp
        elif ext in IMAGE_EXTS:
            images.append(fp)
        elif ext in VIDEO_EXTS:
            videos += 1
        elif ext in AUDIO_EXTS:
            audios += 1
        elif len(tabular_tables) < 12:
            rel = str(fp.relative_to(root_path)) if root_path.is_dir() else fp.name
            if ext == ".csv":
                tabular_tables[rel] = _inspect_csv(fp, ",")
            elif ext == ".tsv":
                tabular_tables[rel] = _inspect_csv(fp, "\t")
            elif ext == ".jsonl":
                tabular_tables[rel] = _inspect_jsonl(fp)
            elif ext == ".parquet" and fp.parent not in seen_parquet_dirs:
                # Sample one representative file per partitioned parquet folder
                seen_parquet_dirs.add(fp.parent)
                part_count = sum(1 for p in files if p.parent == fp.parent and p.suffix.lower() == ".parquet")
                meta = _inspect_parquet(fp)
                if part_count > 1:
                    meta["partitions"] = part_count
                    rel_dir = str(fp.parent.relative_to(root_path)) if root_path.is_dir() else fp.parent.name
                    tabular_tables[f"{rel_dir}/*.parquet"] = meta
                else:
                    tabular_tables[rel] = meta

    schema: dict[str, Any] = {
        "extensions": dict(ext_counts.most_common(10)),
    }
    if tabular_tables:
        schema["tables"] = tabular_tables
    if images:
        sample_dims: Counter[str] = Counter()
        for img in images[:8]:
            dims = _image_dims(img)
            if dims:
                sample_dims[f"{dims[0]}x{dims[1]}"] += 1
        img_info: dict[str, Any] = {"count": len(images)}
        if sample_dims:
            img_info["sample_resolutions"] = dict(sample_dims.most_common(5))
        schema["images"] = img_info
    if videos:
        schema["videos"] = {"count": videos}
    if audios:
        schema["audio"] = {"count": audios}
    if yolo_yaml:
        try:
            text = yolo_yaml.read_text(encoding="utf-8", errors="replace")
            nc_match = re.search(r"^\s*nc\s*:\s*(\d+)", text, re.MULTILINE)
            if nc_match:
                schema["yolo_nc"] = int(nc_match.group(1))
        except OSError:
            pass

    return schema


def _safetensors_header(path: Path) -> tuple[Counter[str], Counter[str]]:
    tensors: Counter[str] = Counter()
    params: Counter[str] = Counter()
    try:
        if getattr(path.stat(), "st_flags", 0) & SF_DATALESS:
            return tensors, params
        with path.open("rb") as stream:
            length = struct.unpack("<Q", stream.read(8))[0]
            if not 0 < length <= 50 * 1024 * 1024:
                return tensors, params
            header = json.loads(stream.read(length))
        if not isinstance(header, dict):
            return tensors, params
        for name, tensor in header.items():
            if name == "__metadata__" or not isinstance(tensor, dict):
                continue
            shape = tensor.get("shape")
            if not isinstance(shape, list) or any(type(n) is not int or n < 0 for n in shape):
                continue
            dtype = str(tensor.get("dtype", "unknown"))
            tensors[dtype] += 1
            params[dtype] += math.prod(shape)
    except (OSError, struct.error, ValueError):
        pass
    return tensors, params


def _safetensors_schema(files: list[Path]) -> dict[str, Any]:
    tensors: Counter[str] = Counter()
    params: Counter[str] = Counter()
    shards = 0
    for file in files:
        counts, weights = _safetensors_header(file)
        if counts:
            shards += 1
            tensors.update(counts)
            params.update(weights)
    if not shards:
        return {}
    return {
        "tensors": sum(tensors.values()),
        "params": sum(params.values()),
        "dtypes": dict(tensors),
        "parameters_by_dtype": dict(params),
        "safetensors_files": shards,
    }


def inspect_model_schema(path: Path, files: list[Path] | None = None) -> dict[str, Any]:
    info: dict[str, Any] = {}
    if path.is_file():
        ext = path.suffix.lower()
        info["format"] = ext.lstrip(".") or "file"
        if ext == ".safetensors":
            info.update(_safetensors_schema([path]))
        elif ext == ".gguf":
            try:
                with path.open("rb") as f:
                    magic, version, tensor_count, kv_count = struct.unpack("<4sIQQ", f.read(24))
                    if magic == b"GGUF":
                        info["gguf_version"] = version
                        info["tensors"] = tensor_count
                        info["metadata_kv"] = kv_count
            except (OSError, struct.error):
                pass
        elif ext == ".onnx":
            try:
                import onnxruntime as ort  # type: ignore

                sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
                info["inputs"] = {i.name: {"shape": i.shape, "type": i.type} for i in sess.get_inputs()}
                info["outputs"] = {o.name: {"shape": o.shape, "type": o.type} for o in sess.get_outputs()}
            except Exception as error:  # noqa: BLE001 - ONNX Runtime reports native failures with several exception types.
                logger.debug("ONNX schema unavailable for %s: %s", path, error)
    elif path.is_dir():
        files = collect_files(path)[2] if files is None else files
        shards = [file for file in files if file.suffix.lower() == ".safetensors"]
        cfg_path = path / "config.json"
        if cfg_path.is_file():
            info["format"] = "hf_bundle"
            try:
                cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
                for key in ("model_type", "architectures", "hidden_size", "num_hidden_layers", "vocab_size", "quantization"):
                    if key in cfg:
                        info[key] = cfg[key]
            except (OSError, json.JSONDecodeError):
                pass
        elif (path / ".datahub-ollama.json").is_file():
            info["format"] = "ollama_reference"
            try:
                info["ollama_model"] = json.loads((path / ".datahub-ollama.json").read_text(encoding="utf-8"))["model"]
            except (OSError, ValueError, KeyError, TypeError):
                pass
        elif shards:
            info["format"] = "hf_bundle"
        elif (path / "blobs").is_dir() and (path / "manifests").is_dir():
            info["format"] = "ollama_store"
        elif path.suffix.lower() in MODEL_BUNDLE_SUFFIXES:
            info["format"] = path.suffix.lower().lstrip(".")
        else:
            info["format"] = "directory"
        info.update(_safetensors_schema(shards))
    return info


# ---------------------------------------------------------------------------
# Dataset / model layout detection
# ---------------------------------------------------------------------------

def is_single_dataset_dir(entry: Path, children: list[Path]) -> bool:
    if (entry / ".datahub-category").is_file():
        return False
    child_names = {c.name for c in children}
    if child_names & DATASET_MARKER_FILES:
        return True
    if any(c.is_dir() and c.name in DATASET_MARKER_DIRS for c in children):
        return True
    return all(c.is_file() for c in children)


def is_single_model_dir(entry: Path, children: list[Path]) -> bool:
    if entry.suffix.lower() in MODEL_BUNDLE_SUFFIXES or (entry / ".datahub-model").is_file():
        return True
    child_names = {c.name for c in children}
    if "blobs" in child_names and "manifests" in child_names:
        return True
    return bool(child_names & MODEL_BUNDLE_MARKERS) or any(
        re.search(r"-\d+-of-\d+\.safetensors$", child.name, re.IGNORECASE) for child in children
    )


# ---------------------------------------------------------------------------
# Reverse dependency scanning across PROJECTS_ROOT
# ---------------------------------------------------------------------------

def _infer_project_name(file_path: Path, root: Path, cache: dict[Path, str]) -> str:
    parent = file_path.parent
    if parent in cache:
        return cache[parent]

    cur = parent
    found: Path | None = None
    while cur != root and root in cur.parents:
        if any((cur / marker).exists() for marker in (".git", "pyproject.toml", "package.json", "Cargo.toml")):
            found = cur
            break
        cur = cur.parent

    if found is not None:
        name = str(found.relative_to(root))
    else:
        rel_parts = file_path.relative_to(root).parts
        name = rel_parts[0] if rel_parts else root.name

    cache[parent] = name
    return name


def _matches_boundary(line: str, needle: str) -> bool:
    start = 0
    boundary_chars = set("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789._-")
    while True:
        idx = line.find(needle, start)
        if idx == -1:
            return False
        after_idx = idx + len(needle)
        after_ok = after_idx == len(line) or line[after_idx] not in boundary_chars
        if after_ok:
            return True
        start = idx + 1

def refresh_usages(conn: sqlite3.Connection, config: Config | None = None) -> int:
    projects_root = (config or resolve_config()).projects_root
    if projects_root is None:
        print("Dependency scan disabled. Set PROJECTS_ROOT or use --projects-root.", file=sys.stderr)
        return 0
    try:
        flags = getattr(projects_root.stat(), "st_flags", 0)
    except OSError:
        flags = 0
    if not projects_root.is_dir() or flags & SF_DATALESS:
        print(f"Skipping dependency scan: PROJECTS_ROOT unavailable at {projects_root}", file=sys.stderr)
        return 0
    if not conn.in_transaction:
        conn.execute("BEGIN IMMEDIATE")

    now = datetime.now(UTC).isoformat(timespec="seconds")
    items: list[tuple[str, str]] = []
    for r in conn.execute("SELECT id FROM datasets"):
        items.append(("dataset", r["id"]))
    for r in conn.execute("SELECT id FROM models"):
        items.append(("model", r["id"]))

    if not items:
        conn.execute("DELETE FROM usages")
        return 0

    id_to_types: dict[str, list[str]] = {}
    for item_type, item_id in items:
        id_to_types.setdefault(item_id, []).append(item_type)
    all_ids = sorted(id_to_types, key=len, reverse=True)
    pattern = re.compile("|".join(re.escape(i) for i in all_ids))

    proj_cache: dict[Path, str] = {}
    references = []
    skipped_cloud = 0
    stack = [projects_root]

    while stack:
        current = stack.pop()
        try:
            with os.scandir(current) as it:
                for entry in it:
                    name = entry.name
                    if name.startswith(".") or name in SKIP_PROJECT_DIRS:
                        continue
                    try:
                        if entry.is_symlink():
                            continue
                        st = entry.stat(follow_symlinks=False)
                        if getattr(st, "st_flags", 0) & SF_DATALESS:
                            skipped_cloud += 1
                            continue
                        if entry.is_dir(follow_symlinks=False):
                            if name.endswith((".app", ".framework", ".xcodeproj", ".xcworkspace")):
                                continue
                            stack.append(Path(entry.path))
                        elif entry.is_file(follow_symlinks=False):
                            if name == "package-lock.json" or Path(name).suffix.lower() not in CODE_EXTS:
                                continue
                            if st.st_size == 0 or st.st_size > 512 * 1024:
                                continue
                            fpath = Path(entry.path)
                            text = fpath.read_text(encoding="utf-8", errors="ignore")
                            if not pattern.search(text):
                                continue
                            rel_file = str(fpath.relative_to(projects_root))
                            project = _infer_project_name(fpath, projects_root, proj_cache)
                            for line_no, content in enumerate(text.splitlines(), 1):
                                if not pattern.search(content):
                                    continue
                                for item_id in all_ids:
                                    if _matches_boundary(content, item_id):
                                        references.extend(
                                            (kind, item_id, project, rel_file, line_no, now)
                                            for kind in id_to_types[item_id]
                                        )
                    except OSError:
                        continue
        except OSError:
            continue

    if skipped_cloud:
        print(f"Skipped {skipped_cloud} iCloud-only (dataless) files/dirs during dependency scan.", file=sys.stderr)
    conn.execute("DELETE FROM usages")
    conn.executemany(
        """INSERT OR REPLACE INTO usages
           (item_type, item_id, project, file_path, line_no, updated_at) VALUES (?, ?, ?, ?, ?, ?)""",
        references,
    )
    return len(references)


# ---------------------------------------------------------------------------
# CLI subcommands
# ---------------------------------------------------------------------------

def cmd_scan(args: argparse.Namespace) -> None:
    now = datetime.now(UTC).isoformat(timespec="seconds")
    seen_datasets: set[str] = set()
    seen_models: set[str] = set()

    config = args.config
    with database(config) as conn:
        conn.execute("BEGIN IMMEDIATE")
        datasets_dir = config.data_root / "datasets"
        if datasets_dir.is_dir():
            for entry in visible_children(datasets_dir):
                if not entry.exists():
                    continue
                if entry.is_file():
                    targets = [("uncategorized", entry)]
                elif entry.is_dir():
                    children = visible_children(entry)
                    if not children:
                        continue
                    if is_single_dataset_dir(entry, children):
                        targets = [("uncategorized", entry)]
                    else:
                        targets = [(entry.name, c) for c in children if c.exists()]
                else:
                    continue

                for category, ds_path in targets:
                    ds_id = f"{category}/{ds_path.name}" if category != "uncategorized" else ds_path.name
                    seen_datasets.add(ds_id)
                    size_bytes, file_count, files = collect_files(ds_path)
                    source_url, notes = read_meta(ds_path)
                    schema_str = json.dumps(inspect_dataset_schema(ds_path, files))
                    rel_path = str(ds_path.relative_to(config.data_root))

                    conn.execute(
                        """
                        INSERT INTO datasets (id, category, name, rel_path, size_bytes, file_count, source_url, notes, schema_json, updated_at)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        ON CONFLICT(id) DO UPDATE SET
                            category = excluded.category,
                            name = excluded.name,
                            rel_path = excluded.rel_path,
                            size_bytes = excluded.size_bytes,
                            file_count = excluded.file_count,
                            source_url = COALESCE(NULLIF(excluded.source_url, ''), datasets.source_url),
                            notes = COALESCE(NULLIF(excluded.notes, ''), datasets.notes),
                            schema_json = excluded.schema_json,
                            updated_at = excluded.updated_at
                        """,
                        (ds_id, category, ds_path.name, rel_path, size_bytes, file_count, source_url, notes, schema_str, now),
                    )

        existing_ds = {r["id"] for r in conn.execute("SELECT id FROM datasets")}
        for stale in existing_ds - seen_datasets:
            conn.execute("DELETE FROM datasets WHERE id = ?", (stale,))
            conn.execute("DELETE FROM usages WHERE item_type = 'dataset' AND item_id = ?", (stale,))

        models_dir = config.data_root / "models"
        if models_dir.is_dir():
            for entry in visible_children(models_dir):
                if not entry.exists():
                    continue
                if entry.is_file():
                    targets = [("root", entry)]
                elif entry.is_dir():
                    children = visible_children(entry)
                    if not children and not (entry / ".datahub-model").is_file():
                        continue
                    if is_single_model_dir(entry, children):
                        targets = [("root", entry)]
                    else:
                        targets = [(entry.name, c) for c in children if c.exists()]
                else:
                    continue

                for kind, item in targets:
                    m_id = f"{kind}/{item.name}" if kind != "root" else item.name
                    seen_models.add(m_id)
                    size_bytes, _, files = collect_files(item)
                    schema_str = json.dumps(inspect_model_schema(item, files))
                    _, notes = read_meta(item, ".datahub-model")
                    rel_path = str(item.relative_to(config.data_root))

                    conn.execute(
                        """
                        INSERT INTO models (id, kind, name, rel_path, size_bytes, notes, schema_json, updated_at)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                        ON CONFLICT(id) DO UPDATE SET
                            kind = excluded.kind,
                            name = excluded.name,
                            rel_path = excluded.rel_path,
                            size_bytes = excluded.size_bytes,
                            schema_json = excluded.schema_json,
                            updated_at = excluded.updated_at
                        """,
                        (m_id, kind, item.name, rel_path, size_bytes, notes, schema_str, now),
                    )

        existing_m = {r["id"] for r in conn.execute("SELECT id FROM models")}
        for stale in existing_m - seen_models:
            conn.execute("DELETE FROM models WHERE id = ?", (stale,))
            conn.execute("DELETE FROM usages WHERE item_type = 'model' AND item_id = ?", (stale,))

        ref_msg = ""
        if getattr(args, "deps", False):
            ref_count = refresh_usages(conn, config)
            ref_msg = f" and {ref_count} project references"

    if not getattr(args, "quiet", False):
        print(f"Indexed {len(seen_datasets)} datasets, {len(seen_models)} models{ref_msg} into {config.db_path}")


def _resolve_item(conn: sqlite3.Connection, item_id: str) -> tuple[str, sqlite3.Row]:
    matches: list[tuple[str, sqlite3.Row]] = []
    for table, kind in (("datasets", "dataset"), ("models", "model")):
        row = conn.execute(f"SELECT * FROM {table} WHERE id = ?", (item_id,)).fetchone()
        if row:
            matches.append((kind, row))
    if not matches:
        for table, kind in (("datasets", "dataset"), ("models", "model")):
            for row in conn.execute(f"SELECT * FROM {table} WHERE name = ?", (item_id,)).fetchall():
                matches.append((kind, row))
    if not matches:
        raise SystemExit(f"Not found in catalog: {item_id}")
    if len(matches) > 1:
        ids = ", ".join(r["id"] for _, r in matches)
        raise SystemExit(f"Ambiguous ID '{item_id}'. Matches: {ids}")
    return matches[0]


def catalog_path(table: str, item_id: str, config: Config) -> Path:
    if table not in {"datasets", "models"}:
        raise ValueError("Invalid catalog table")
    with database(config) as conn:
        row = conn.execute(f"SELECT rel_path FROM {table} WHERE id = ?", (item_id,)).fetchone()
        if row is None:
            matches = conn.execute(f"SELECT rel_path FROM {table} WHERE name = ?", (item_id,)).fetchall()
            if len(matches) != 1:
                raise KeyError(f"Expected a unique catalog item for {item_id!r}")
            row = matches[0]
    return config.data_root / row["rel_path"]


def cmd_info(args: argparse.Namespace) -> None:
    config = args.config
    with database(config) as conn:
        kind, row = _resolve_item(conn, args.id)
        usages = conn.execute(
            "SELECT project, file_path, line_no FROM usages WHERE item_type = ? AND item_id = ? ORDER BY project, file_path, line_no",
            (kind, row["id"]),
        ).fetchall()

    schema = json.loads(row["schema_json"]) if row["schema_json"] else {}
    abs_path = str(config.data_root / row["rel_path"])

    if args.json:
        payload: dict[str, Any] = {
            "type": kind,
            "id": row["id"],
            "path": abs_path,
            "size_bytes": row["size_bytes"],
            "size": fmt_size(row["size_bytes"]),
            "notes": row["notes"],
            "schema": schema,
            "used_by": [{"project": u["project"], "file": u["file_path"], "line": u["line_no"]} for u in usages],
        }
        if kind == "dataset":
            payload["file_count"] = row["file_count"]
            payload["source_url"] = row["source_url"]
        print(json.dumps(payload, indent=2))
        return

    print(f"{kind.upper()}: {row['id']}")
    print(f"  Path:  {abs_path}")
    if kind == "dataset":
        print(f"  Size:  {fmt_size(row['size_bytes'])} ({row['file_count']} files)")
        if row["source_url"]:
            print(f"  Src:   {row['source_url']}")
    else:
        print(f"  Size:  {fmt_size(row['size_bytes'])}")
    if row["notes"]:
        print(f"  Notes: {row['notes']}")

    if schema:
        print("  Schema:")
        if "extensions" in schema:
            ext_str = ", ".join(f"{k}:{v}" for k, v in schema["extensions"].items())
            print(f"    Files:  {ext_str}")
        if "images" in schema:
            img = schema["images"]
            res = f" ({img['sample_resolutions']})" if "sample_resolutions" in img else ""
            print(f"    Images: {img['count']}{res}")
        if "videos" in schema:
            print(f"    Videos: {schema['videos']['count']}")
        if "audio" in schema:
            print(f"    Audio:  {schema['audio']['count']}")
        if "tables" in schema:
            for tname, tmeta in schema["tables"].items():
                rows_str = f", {tmeta['rows']:,} rows" if "rows" in tmeta else ""
                parts_str = f", {tmeta['partitions']} parts" if "partitions" in tmeta else ""
                print(f"    Table:  {tname} [{tmeta.get('format', '?')}{rows_str}{parts_str}]")
                cols = tmeta.get("columns") or tmeta.get("fields") or {}
                if cols:
                    col_list = ", ".join(f"{c}:{t}" for c, t in list(cols.items())[:12])
                    suffix = f" ... (+{len(cols) - 12} more)" if len(cols) > 12 else ""
                    print(f"            {col_list}{suffix}")
        if kind == "model":
            for k, v in schema.items():
                val = f"{v:,}" if k == "params" and isinstance(v, int) else v
                print(f"    {k}: {val}")

    if usages:
        by_proj: dict[str, list[str]] = {}
        for u in usages:
            by_proj.setdefault(u["project"], []).append(f"{u['file_path']}:{u['line_no']}")
        print(f"  Used by ({len(by_proj)} project{'s' if len(by_proj) != 1 else ''}):")
        for proj, locs in by_proj.items():
            preview = ", ".join(locs[:3])
            more = f" (+{len(locs) - 3} more)" if len(locs) > 3 else ""
            print(f"    - {proj}: {preview}{more}")
    else:
        print("  Used by: (none indexed — run `datahub used --refresh` to scan projects)")


def cmd_used(args: argparse.Namespace) -> None:
    config = args.config
    with database(config) as conn:
        if args.refresh:
            count = refresh_usages(conn, config)
            if config.projects_root is not None and config.projects_root.is_dir():
                print(f"Scanned {config.projects_root}: found {count} references.\n")

        if args.id:
            kind, row = _resolve_item(conn, args.id)
            rows = conn.execute(
                "SELECT project, file_path, line_no FROM usages WHERE item_type = ? AND item_id = ? ORDER BY project, file_path, line_no",
                (kind, row["id"]),
            ).fetchall()
            if not rows:
                print(f"No project references found for {row['id']}")
                return
            print(f"REFERENCES FOR {row['id']} ({len(rows)})")
            for r in rows:
                print(f"  [{r['project']}] {r['file_path']}:{r['line_no']}")
        else:
            rows = conn.execute(
                """
                SELECT item_type, item_id, COUNT(DISTINCT project) AS proj_cnt, COUNT(*) AS ref_cnt,
                       GROUP_CONCAT(DISTINCT project) AS projects
                FROM usages
                GROUP BY item_type, item_id
                ORDER BY proj_cnt DESC, item_id ASC
                """
            ).fetchall()
            if not rows:
                print("No references indexed yet. Run datahub used --refresh.")
                return
            print(f"{'ID':<38} {'REFS':>5}  PROJECTS")
            print("-" * 78)
            for r in rows:
                print(f"{r['item_id']:<38} {r['ref_cnt']:>5}  {r['projects']}")


def cmd_orphans(args: argparse.Namespace) -> None:
    config = args.config
    with database(config) as conn:
        if args.refresh:
            refresh_usages(conn, config)

        ds_rows = conn.execute(
            """
            SELECT id, size_bytes FROM datasets
            WHERE id NOT IN (SELECT item_id FROM usages WHERE item_type = 'dataset')
            ORDER BY size_bytes DESC
            """
        ).fetchall()
        m_rows = conn.execute(
            """
            SELECT id, size_bytes FROM models
            WHERE id NOT IN (SELECT item_id FROM usages WHERE item_type = 'model')
            ORDER BY size_bytes DESC
            """
        ).fetchall()

    total_bytes = sum(r["size_bytes"] for r in ds_rows) + sum(r["size_bytes"] for r in m_rows)
    print(f"UNREFERENCED ITEMS ({len(ds_rows)} datasets, {len(m_rows)} models — {fmt_size(total_bytes)})")
    if ds_rows:
        print("\nDatasets:")
        for r in ds_rows:
            print(f"  {r['id']:<40} {fmt_size(r['size_bytes']):>10}")
    if m_rows:
        print("\nModels:")
        for r in m_rows:
            print(f"  {r['id']:<40} {fmt_size(r['size_bytes']):>10}")


def cmd_ls(args: argparse.Namespace) -> None:
    order_map = {
        "name": "id ASC",
        "size": "size_bytes DESC, id ASC",
        "updated": "updated_at DESC, id ASC",
    }
    order_sql = order_map[args.sort]

    config = args.config
    with database(config) as conn:
        if args.type in ("all", "datasets"):
            query = "SELECT id, size_bytes, file_count, notes FROM datasets"
            params: list[str] = []
            if args.category:
                query += " WHERE category = ?"
                params.append(args.category)
            query += f" ORDER BY {order_sql}"
            rows = conn.execute(query, params).fetchall()
            total_ds = sum(r["size_bytes"] for r in rows)

            print(f"\nDATASETS ({len(rows)} — {fmt_size(total_ds)})")
            print(f"{'ID':<38} {'SIZE':>10} {'FILES':>8}  NOTES")
            print("-" * 78)
            for r in rows:
                note = (r["notes"] or "").replace("\n", " ")[:30]
                print(f"{r['id']:<38} {fmt_size(r['size_bytes']):>10} {r['file_count']:>8}  {note}")

        if args.type in ("all", "models"):
            query = "SELECT id, size_bytes, notes FROM models"
            params = []
            if args.category:
                query += " WHERE kind = ?"
                params.append(args.category)
            query += f" ORDER BY {order_sql}"
            rows = conn.execute(query, params).fetchall()
            total_m = sum(r["size_bytes"] for r in rows)

            print(f"\nMODELS ({len(rows)} — {fmt_size(total_m)})")
            print(f"{'ID':<38} {'SIZE':>10}  NOTES")
            print("-" * 78)
            for r in rows:
                note = (r["notes"] or "").replace("\n", " ")[:36]
                print(f"{r['id']:<38} {fmt_size(r['size_bytes']):>10}  {note}")


def cmd_add(args: argparse.Namespace) -> None:
    config = args.config
    parts = [p for p in args.dataset_id.strip("/").split("/") if p]
    if len(parts) != 2 or any(p in (".", "..") for p in parts):
        raise SystemExit("Use format: <category>/<name> (e.g. finance/prices)")

    category, name = map(folder_name, parts)
    create_directories(config)
    ds_dir = config.data_root / "datasets" / category / name
    (ds_dir / "raw").mkdir(parents=True, exist_ok=True)
    (ds_dir / "processed").mkdir(parents=True, exist_ok=True)
    (ds_dir.parent / ".datahub-category").touch()

    meta_path = ds_dir / "meta.json"
    existing_meta = {}
    if meta_path.is_file():
        try:
            stored = json.loads(meta_path.read_text(encoding="utf-8"))
            if isinstance(stored, dict):
                existing_meta = stored
        except (OSError, json.JSONDecodeError):
            pass

    meta = {
        "id": f"{category}/{name}",
        "source_url": args.source or existing_meta.get("source_url", ""),
        "notes": args.notes or existing_meta.get("notes", ""),
        "created_at": existing_meta.get("created_at", datetime.now(UTC).isoformat(timespec="seconds")),
    }
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"Ready: {ds_dir}")
    cmd_scan(argparse.Namespace(deps=False, config=config))


def cmd_note(args: argparse.Namespace) -> None:
    config = args.config
    with database(config) as conn:
        cur_ds = conn.execute("UPDATE datasets SET notes = ? WHERE id = ?", (args.note, args.id))
        cur_m = conn.execute("UPDATE models SET notes = ? WHERE id = ?", (args.note, args.id))
        if cur_ds.rowcount + cur_m.rowcount == 0:
            raise SystemExit(f"Not found in catalog: {args.id} (run datahub scan first)")
    print(f"Updated note for {args.id}")


def cmd_path(args: argparse.Namespace) -> None:
    config = args.config
    with database(config) as conn:
        _, row = _resolve_item(conn, args.id)
    print(config.data_root / row["rel_path"])


def add_subcommands(sub: argparse._SubParsersAction) -> None:

    p_scan = sub.add_parser("scan", help="Scan datasets/ and models/, extract schemas, update catalog.db")
    p_scan.add_argument("--deps", action="store_true", help="Also scan PROJECTS_ROOT for dataset/model references")

    p_ls = sub.add_parser("ls", help="List indexed datasets and models")
    p_ls.add_argument("type", nargs="?", default="all", choices=["all", "datasets", "models"])
    p_ls.add_argument("-c", "--category", help="Filter by category (datasets) or kind (models)")
    p_ls.add_argument("--sort", default="name", choices=["name", "size", "updated"], help="Sort order")

    p_info = sub.add_parser("info", help="Show cached schema, metadata, and project usages for an item")
    p_info.add_argument("id", help="Catalog ID or unique short name")
    p_info.add_argument("--json", action="store_true", help="Output compact JSON (ideal for agents)")

    p_used = sub.add_parser("used", help="Show which projects reference a dataset/model (or all)")
    p_used.add_argument("id", nargs="?", help="Optional catalog ID or unique short name")
    p_used.add_argument("--refresh", action="store_true", help="Re-scan PROJECTS_ROOT before printing")

    p_orphans = sub.add_parser("orphans", help="List datasets and models not referenced by any project")
    p_orphans.add_argument("--refresh", action="store_true", help="Re-scan PROJECTS_ROOT before printing")

    p_add = sub.add_parser("add", help="Scaffold a new dataset folder and register it")
    p_add.add_argument("dataset_id", help="Format: <category>/<name>")
    p_add.add_argument("--source", default="", help="Source URL")
    p_add.add_argument("--notes", default="", help="Short description")

    p_note = sub.add_parser("note", help="Attach or update a note on any dataset or model")
    p_note.add_argument("id", help="Exact catalog ID")
    p_note.add_argument("note", help="Note text")

    p_path = sub.add_parser("path", help="Print absolute path for a dataset or model ID")
    p_path.add_argument("id", help="Catalog ID or unique name")

    handlers = {
        "scan": cmd_scan,
        "ls": cmd_ls,
        "info": cmd_info,
        "used": cmd_used,
        "orphans": cmd_orphans,
        "add": cmd_add,
        "note": cmd_note,
        "path": cmd_path,
    }
    for subparser in (p_scan, p_ls, p_info, p_used, p_orphans, p_add, p_note, p_path):
        name = subparser.prog.rsplit(" ", 1)[-1]
        subparser.set_defaults(handler=handlers[name])
        add_root_flags(subparser)


def add_root_flags(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--data-root", type=Path, default=argparse.SUPPRESS,
                        help="Catalog and download directory")
    parser.add_argument("--projects-root", type=Path, default=argparse.SUPPRESS,
                        help="Directory to scan for project references")


def main() -> None:
    parser = argparse.ArgumentParser(prog="catalog", description="Manage ~/data catalog.db")
    add_root_flags(parser)
    add_subcommands(parser.add_subparsers(dest="cmd", required=True))
    args = parser.parse_args()
    try:
        args.config = resolve_config(data_root=getattr(args, "data_root", None),
                                     projects_root=getattr(args, "projects_root", None))
        args.handler(args)
    except KeyboardInterrupt:
        sys.exit(130)
    except (OSError, ValueError, sqlite3.Error) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")


if __name__ == "__main__":
    main()
