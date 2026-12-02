"""Paginated registries and downloads with a shared result format."""

from __future__ import annotations

import argparse
import csv
import fnmatch
import io
import json
import os
import re
import shutil
import sqlite3
import subprocess
import sysconfig
import tempfile
import threading
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from time import monotonic
from typing import Any
from urllib.error import HTTPError
from urllib.parse import quote, urlencode, urljoin, urlsplit
from urllib.request import Request, urlopen

from . import __version__, catalog, gguf
from ._branding import PRODUCT_NAME
from .config import Config, folder_name, resolve_config
from .hardware import GIB, HardwareProfile, detect_hardware
from .ollama_search import OllamaCard, parse_search_html
from .progress import ProgressCallback, PullProgress
from .scoring import (
    FITS,
    ModelSpec,
    QuantTier,
    fixed_quant,
    parse_parameters,
    score_model,
)

HF = "https://huggingface.co"
OLLAMA_SEARCH = "https://ollama.com/search"
OLLAMA_API = "https://ollamadb.dev/api/v1/models"
OPENML = "https://www.openml.org/api/v1/json"
SOURCES = {"models": ("hf", "ollama"), "datasets": ("hf", "openml", "kaggle")}
SORTS = {"downloads": "Downloads", "likes": "Likes", "trendingScore": "Trending", "score": "Fit score", "newest": "Newest"}


MODEL_USE_CASES: dict[str, dict[str, Any]] = {
    "depth": {"pipeline_tag": "depth-estimation", "filters": [], "search": ""},
    "image-text": {"pipeline_tag": "zero-shot-image-classification", "filters": [], "search": ""},
    "clip": {"pipeline_tag": "zero-shot-image-classification", "filters": [], "search": "clip"},
    "vision": {"pipeline_tag": "image-feature-extraction", "filters": [], "search": ""},
    "detection": {"pipeline_tag": "object-detection", "filters": [], "search": ""},
    "segmentation": {"pipeline_tag": "image-segmentation", "filters": [], "search": ""},
    "vlm": {"pipeline_tag": "image-text-to-text", "filters": [], "search": ""},
    "ocr": {"pipeline_tag": "image-text-to-text", "filters": [], "search": "ocr"},
    "3d": {"pipeline_tag": "image-to-3d", "filters": [], "search": ""},
    "embeddings": {"pipeline_tag": "feature-extraction", "filters": [], "search": "embed"},
    "rerank": {"pipeline_tag": "text-ranking", "filters": [], "search": ""},
    "llm": {"pipeline_tag": "text-generation", "filters": [], "search": ""},
    "chat": {"pipeline_tag": "text-generation", "filters": [], "search": "instruct"},
    "thinking": {"pipeline_tag": "text-generation", "filters": [], "search": "reasoning"},
    "tools": {"pipeline_tag": "text-generation", "filters": [], "search": "tool"},
    "code": {"pipeline_tag": "text-generation", "filters": [], "search": "coder"},
    "ner": {"pipeline_tag": "token-classification", "filters": [], "search": "ner"},
    "sentiment": {"pipeline_tag": "text-classification", "filters": [], "search": "sentiment"},
    "asr": {"pipeline_tag": "automatic-speech-recognition", "filters": [], "search": ""},
    "speech": {"pipeline_tag": "automatic-speech-recognition", "filters": [], "search": ""},
    "audio": {"pipeline_tag": "audio-classification", "filters": [], "search": ""},
    "music": {"pipeline_tag": "", "filters": [], "search": "music"},
    "tabular": {"pipeline_tag": "tabular-classification", "filters": [], "search": ""},
}

# Dataset use-case aliases -> HF task_categories / modality filters
DATASET_USE_CASES: dict[str, dict[str, Any]] = {
    "depth": {"filters": [], "search": "depth"},
    "vision": {"filters": ["modality:image"], "search": ""},
    "detection": {"filters": ["task_categories:object-detection"], "search": ""},
    "segmentation": {"filters": ["task_categories:image-segmentation"], "search": ""},
    "geospatial": {"filters": [], "search": "geospatial"},
    "finance": {"filters": [], "search": "finance"},
    "tabular": {"filters": ["modality:tabular"], "search": ""},
    "cybersecurity": {"filters": [], "search": "cybersecurity"},
    "llm": {"filters": ["task_categories:text-generation"], "search": ""},
    "nlp": {"filters": ["modality:text"], "search": ""},
    "code": {"filters": ["task_categories:text-generation"], "search": "code"},
    "qa": {"filters": ["task_categories:question-answering"], "search": ""},
    "ner": {"filters": ["task_categories:token-classification"], "search": ""},
    "audio": {"filters": ["modality:audio"], "search": ""},
    "music": {"filters": ["modality:audio"], "search": "music"},
    "video": {"filters": ["modality:video"], "search": ""},
    "3d": {"filters": ["modality:3d"], "search": ""},
}

DATASET_SIZE_MAP: dict[str, str] = {
    "tiny": "size_categories:n<1K",
    "small": "size_categories:1K<n<10K",
    "medium": "size_categories:10K<n<100K",
    "large": "size_categories:100K<n<1M",
    "xlarge": "size_categories:1M<n<10M",
    "huge": "size_categories:10M<n<100M",
    "massive": "size_categories:100M<n<1B",
}


@dataclass(frozen=True)
class SearchOptions:
    query: str = ""
    use_case: str = ""
    source: str = "hf"
    sort: str = "downloads"
    max_gb: float | None = None
    min_gb: float | None = None
    max_params: float | None = None  # Billions
    fits: bool = False
    ungated: bool = False
    size: str = ""
    format: str = ""
    modality: str = ""
    license: str = ""


@dataclass(frozen=True)
class SearchItem:
    source: str
    id: str
    task: str = ""
    disk_bytes: int | None = None
    downloads: int = 0
    likes: int = 0
    gated: bool = False
    rows_bucket: str = ""
    name: str = ""
    model: ModelSpec | None = None
    fit: QuantTier | None = None
    note: str = ""
    size_tags: tuple[str, ...] = ()
    pull_ref: str = ""
    num_rows: int | None = None
    partial: bool = False
    stats_resolved: bool = False
    columns: int | None = None
    license: str = ""

    @property
    def size_label(self) -> str:
        return "-" if self.disk_bytes is None else catalog.fmt_size(self.disk_bytes) + ("+" if self.partial else "")


@dataclass(frozen=True)
class SearchPage:
    items: list[SearchItem]
    next_cursor: str | None
    errors: tuple[str, ...] = ()


def _hf_token() -> str | None:
    token = os.getenv("HF_TOKEN") or os.getenv("HUGGING_FACE_HUB_TOKEN")
    if token:
        return token
    try:
        from huggingface_hub import get_token
    except ImportError:
        home = Path(os.getenv("HF_HOME", Path.home() / ".cache/huggingface"))
        try:
            return Path(os.getenv("HF_TOKEN_PATH", home / "token")).read_text(encoding="utf-8").strip()
        except OSError:
            return None
    return get_token()


def _request(url: str, token: str | None = None) -> Request:
    request = Request(url, headers={"User-Agent": f"{PRODUCT_NAME}/{__version__}"})
    if token:
        request.add_unredirected_header("Authorization", f"Bearer {token}")
    return request


def _json(url: str, token: str | None = None) -> tuple[Any, str]:
    with urlopen(_request(url, token), timeout=18) as response:
        return json.load(response), ", ".join(response.headers.get_all("Link", ()))


def _next_link(link: str, base: str) -> str | None:
    for match in re.finditer(r"<([^>]+)>\s*((?:;\s*[^,;]+)*)", link):
        if re.search(r';\s*rel\s*=\s*(?:"[^"]*\bnext\b[^"]*"|next\b)', match[2], re.IGNORECASE):
            url = urljoin(base, match[1])
            if urlsplit(url).netloc == urlsplit(base).netloc and urlsplit(url).scheme == "https":
                return url
    return None


def _int(value: Any) -> int:
    try:
        return int(float(value))
    except (ValueError, TypeError, OverflowError):
        return 0


def safetensors_bytes(metadata: dict) -> int | None:
    dtype_bytes = {
        "F64": 8, "I64": 8, "U64": 8, "F32": 4, "I32": 4, "U32": 4,
        "F16": 2, "BF16": 2, "I16": 2, "U16": 2, "I8": 1, "U8": 1,
        "BOOL": 1, "I4": 0.5, "U4": 0.5,
    }
    counts = metadata.get("parameters") or {}
    total = 0.0
    for dtype, count in counts.items():
        dtype = dtype.upper()
        total += max(0, _int(count)) * (1 if dtype.startswith("F8_") else dtype_bytes.get(dtype, 2))
    return int(total) or None


def _model_item(source, ident, task, tags, disk, params, active, downloads, likes, gated,
                options, hw, context, quant="") -> SearchItem | None:
    if options.max_params is not None and (params is None or params > options.max_params * 1e9):
        return None
    spec = ModelSpec(ident, params, active, task, tuple(tags), disk, quant)
    fit = score_model(spec, hw, context)
    if fit.verdict == "UNKNOWN" and not params and not (fixed_quant(ident) or fixed_quant(quant)):
        fit = replace(fit, quant="—")
    if options.fits and fit.verdict not in FITS:
        return None
    if options.max_gb is not None:
        size = disk / GIB if disk is not None else fit.weights_gb
        if size is None or size > options.max_gb:
            return None
    return SearchItem(source, ident, task, disk, downloads, likes, gated, model=spec, fit=fit)


def _first_card_value(card, tags, key):
    values = card.get(key) or [tag.split(":", 1)[1] for tag in tags if tag.startswith(f"{key}:")]
    return values if isinstance(values, str) else (values[0] if values else "")


@dataclass(frozen=True)
class DatasetStats:
    disk_bytes: int | None = None
    num_rows: int | None = None
    partial: bool = False


def normalize_scale(tag: str) -> str:
    if not isinstance(tag, str):
        return "-"
    value = tag.split(":")[-1].strip().upper().replace(" ", "")
    if match := re.fullmatch(r"N?([0-9.]+[KMBT]?)<N<([0-9.]+[KMBT]?)", value):
        return f"{match[1]}–{match[2]}"
    if match := re.fullmatch(r"N([<>])([0-9.]+[KMBT]?)", value):
        return f"{match[1]} {match[2]}"
    return "-"


def format_rows(count: int, partial: bool = False) -> str:
    for unit, divisor in (("T", 10**12), ("B", 10**9), ("M", 10**6), ("K", 1000)):
        if count >= divisor:
            number = f"{count / divisor:.1f}".removesuffix(".0") + unit
            break
    else:
        number = str(count)
    return number + ("+" if partial else "") + (" row" if count == 1 and not partial else " rows")


def _nonnegative(value: Any) -> int | None:
    try:
        result = int(value)
        return result if result >= 0 else None
    except (TypeError, ValueError, OverflowError):
        return None


def _sum_known(values: list[int | None]) -> int | None:
    return sum(value for value in values if value is not None) if values and None not in values else None


def card_dataset_stats(card: dict) -> DatasetStats:
    raw = card.get("dataset_info")
    configs = raw if isinstance(raw, list) else [raw]
    configs = [config for config in configs if isinstance(config, dict)]
    sizes, counts = [], []
    for config in configs:
        size = _nonnegative(config.get("download_size")) or _nonnegative(config.get("dataset_size"))
        sizes.append(size if size else None)
        splits = config.get("splits") or ()
        splits = list(splits.values()) if isinstance(splits, dict) else splits
        counts.append(_sum_known([_nonnegative(split.get("num_examples"))
                                  for split in splits if isinstance(split, dict)]))
    return DatasetStats(_sum_known(sizes), _sum_known(counts))


def fetch_hf_dataset_stats(repo_id: str) -> DatasetStats:
    token = _hf_token()
    viewer = DatasetStats()
    try:
        payload, _ = _json("https://datasets-server.huggingface.co/size?" + urlencode({"dataset": repo_id}), token)
        dataset = (payload.get("size") or {}).get("dataset") or {}
        original = _nonnegative(dataset.get("num_bytes_original_files"))
        parquet = _nonnegative(dataset.get("num_bytes_parquet_files"))
        rows = _nonnegative(dataset.get("num_rows"))
        viewer = DatasetStats(original or parquet or None, rows, bool(payload.get("partial")))
        if original:
            return viewer
        # The converted subset can be much smaller than the repository pulled by Dhub.
        # Prefer mainSize when the viewer provides only the converted bytes.
        if viewer.disk_bytes is None and rows == 0:
            viewer = replace(viewer, num_rows=None)
    except (OSError, ValueError, TypeError, AttributeError):
        pass
    try:
        payload, _ = _json(f"{HF}/api/datasets/{quote(repo_id, safe='/')}?expand=usedStorage&expand=mainSize", token)
        size = _nonnegative(payload.get("mainSize")) or _nonnegative(payload.get("usedStorage"))
        if size is not None:
            return replace(viewer, disk_bytes=size)
    except (OSError, ValueError, TypeError, AttributeError):
        pass
    return viewer


_DATASET_POOL = ThreadPoolExecutor(max_workers=6, thread_name_prefix="datahub-datasets")
_DATASET_STATS: dict[str, Future[DatasetStats]] = {}
_DATASET_LOCK = threading.Lock()
_READY = Future()
_READY.set_result(DatasetStats())


def dataset_stats_future(item: SearchItem) -> Future[DatasetStats]:
    if item.source != "hf" or item.stats_resolved:
        return _READY
    with _DATASET_LOCK:
        future = _DATASET_STATS.get(item.id)
        if future is None:
            future = _DATASET_POOL.submit(fetch_hf_dataset_stats, item.id)
            _DATASET_STATS[item.id] = future
        return future


def apply_dataset_stats(item: SearchItem, stats: DatasetStats) -> SearchItem:
    rows = item.num_rows if item.num_rows is not None else stats.num_rows
    return replace(item, disk_bytes=item.disk_bytes if item.disk_bytes is not None else stats.disk_bytes,
                   num_rows=rows, partial=item.partial or stats.partial,
                   rows_bucket=format_rows(rows, stats.partial and item.num_rows is None)
                   if rows is not None else item.rows_bucket or "-", stats_resolved=True)


def dataset_size_matches(item: SearchItem, options: SearchOptions) -> bool:
    if options.max_gb is None and options.min_gb is None:
        return True
    if item.disk_bytes is None or item.partial and options.max_gb is not None:
        return False
    size = item.disk_bytes / GIB
    return ((options.max_gb is None or size <= options.max_gb) and
            (options.min_gb is None or size >= options.min_gb))


def resolve_dataset_page(items: list[SearchItem], options: SearchOptions) -> list[SearchItem]:
    pending = [(item, dataset_stats_future(item)) for item in items]
    return [result for item, future in pending if dataset_size_matches(
        result := apply_dataset_stats(item, future.result()), options)]


def _hf_page(kind, options, hw, context, cursor, page_size):
    models = kind == "models"
    fields = ("safetensors", "tags", "pipeline_tag", "downloads", "likes", "gated") if models else (
        "cardData", "tags", "downloads", "likes", "gated")
    params = [("expand", field) for field in fields]
    params.extend((("limit", str(page_size)), ("direction", "-1"),
                   ("sort", {"score": "downloads", "newest": "createdAt"}.get(options.sort, options.sort))))
    case = options.use_case.lower()
    presets = MODEL_USE_CASES if models else DATASET_USE_CASES
    preset = presets.get(case, {})
    query = options.query or preset.get("search", "") or (case if not models and case not in presets else "")
    if query.startswith(("https://", "http://")):
        page = urlsplit(query)
        parts = page.path.strip("/").split("/")
        if not models and parts[0] == "datasets":
            parts = parts[1:]
        if page.hostname in {"huggingface.co", "www.huggingface.co"} and len(parts) >= 2:
            query = "/".join(parts[:2])
    if query:
        params.append(("search", query))
    filters = list(preset.get("filters", ()))
    if models:
        pipeline = preset.get("pipeline_tag", case)
        if pipeline:
            params.append(("pipeline_tag", pipeline))
        if options.format:
            filters.append(options.format)
    else:
        if options.size:
            filters.append(DATASET_SIZE_MAP.get(options.size, f"size_categories:{options.size}"))
        if options.format:
            filters.append(f"format:{options.format}")
        for key in ("modality", "license"):
            if value := getattr(options, key):
                filters.append(f"{key}:{value}")
    params.extend(("filter", value) for value in filters)
    endpoint = f"{HF}/api/{kind}"
    url = cursor or f"{endpoint}?{urlencode(params)}"
    if not isinstance(url, str) or urlsplit(url)[:3] != urlsplit(endpoint)[:3]:
        raise ValueError("Invalid Hugging Face cursor")
    rows, link = _json(url, _hf_token())
    items = []
    for row in rows:
        ident, gated = row.get("id", ""), bool(row.get("gated"))
        if not ident or options.ungated and gated:
            continue
        tags = row.get("tags") or []
        downloads, likes = _int(row.get("downloads")), _int(row.get("likes"))
        if models:
            metadata = row.get("safetensors") or {}
            total, active = parse_parameters(ident, metadata)
            item = _model_item("hf", ident, row.get("pipeline_tag") or "", tags, safetensors_bytes(metadata),
                               total, active, downloads, likes, gated, options, hw, context)
            if item:
                items.append(item)
        else:
            card = row.get("cardData") or {}
            stats = card_dataset_stats(card)
            raw = card.get("dataset_info")
            configs = raw if isinstance(raw, list) else [raw]
            layouts = [config.get("features") for config in configs if isinstance(config, dict)]
            counts = {len(features) for features in layouts if isinstance(features, (list, dict)) and features}
            scale = format_rows(stats.num_rows) if stats.num_rows is not None else normalize_scale(
                _first_card_value(card, tags, "size_categories"))
            items.append(SearchItem("hf", ident, _first_card_value(card, tags, "task_categories"),
                                    disk_bytes=stats.disk_bytes, downloads=downloads, likes=likes, gated=gated,
                                    rows_bucket=scale, num_rows=stats.num_rows,
                                    stats_resolved=stats.disk_bytes is not None and stats.num_rows is not None,
                                    columns=next(iter(counts)) if len(counts) == 1 else None,
                                    license=_first_card_value(card, tags, "license")))
    return items, _next_link(link, endpoint)


def _ollama_item(card: OllamaCard, options: SearchOptions, hw: HardwareProfile,
                 context: int) -> SearchItem | None:
    ident = f"ollama:{card.slug}"
    task = "feature-extraction" if "embedding" in card.capabilities else (
        "image-text-to-text" if "vision" in card.capabilities else "text-generation")
    variants = [(tag, *parse_parameters(tag)) for tag in card.sizes]
    if not variants:
        variants = [("", *parse_parameters(card.slug))]
    variants.sort(key=lambda variant: variant[1] or 0, reverse=True)
    candidates = []
    for tag, total, active in variants:
        result = _model_item("ollama", ident, task, card.capabilities, None, total, active,
                             card.downloads, 0, False, replace(options, fits=False), hw, context,
                             quant="FP16" if task == "feature-extraction" else "Q4_K_M")
        if result is not None:
            candidates.append(replace(
                result, task=", ".join(card.capabilities) or task, note=card.note,
                size_tags=tuple(card.sizes), pull_ref=f"{card.slug}:{tag}" if tag else card.slug,
            ))
    if options.fits:
        candidates = [item for item in candidates if item.fit is not None and item.fit.verdict in FITS]
    if not candidates:
        return None
    budget = hw.comfortable_gb or hw.vram_gb
    return next((item for item in candidates if item.fit is not None and
                 item.fit.total_gb is not None and item.fit.total_gb <= budget), candidates[-1])


def _ollama_page(options: SearchOptions, hw: HardwareProfile, context: int,
                 cursor: str | None, page_size: int) -> tuple[list[SearchItem], str | None, str | None]:
    if cursor and cursor.startswith("db:"):
        items, next_offset = _ollamadb_page(options, hw, context, cursor[3:], page_size)
        return items, f"db:{next_offset}" if next_offset else None, None

    page = int(cursor or 1)
    if page < 1:
        raise ValueError("Ollama page numbers start at 1")
    case = options.use_case.lower()
    capability = {"vision": "vision", "vlm": "vision", "embeddings": "embedding",
                  "embedding": "embedding", "thinking": "thinking", "tools": "tools"}.get(case)
    query = options.query or (case if case not in {"llm", "chat"} and not capability else "")
    params = {"q": query, "o": "newest" if options.sort in {"newest", "trendingScore"} else "popular", "p": page}
    if capability:
        params["c"] = capability
    if page > 1:
        # The website's infinite-scroll endpoint currently uses the long page parameter.
        params["page"] = page
    request = _request(f"{OLLAMA_SEARCH}?{urlencode(params)}")
    if page > 1:
        request.add_header("HX-Request", "true")

    try:
        with urlopen(request, timeout=18) as response:
            html = response.read().decode("utf-8", errors="replace")
        cards, next_page = parse_search_html(html, allow_empty_fragment=page > 1)
    except (OSError, ValueError) as error:
        if page == 1 and os.getenv("OLLAMADB_API_KEY"):
            try:
                items, next_offset = _ollamadb_page(options, hw, context, None, page_size)
            except (OSError, ValueError) as fallback_error:
                raise ValueError(f"Ollama search failed: {error}; OllamaDB fallback failed: {fallback_error}") from fallback_error
            return items, f"db:{next_offset}" if next_offset else None, f"Ollama search failed: {error}; using OllamaDB"
        raise ValueError(f"Ollama search failed: {error}") from error

    items = [item for card in cards if (item := _ollama_item(card, options, hw, context)) is not None]
    return items, next_page, None


def _ollamadb_page(options, hw, context, cursor, page_size):
    token = os.getenv("OLLAMADB_API_KEY")
    if not token:
        raise ValueError("OllamaDB requires OLLAMADB_API_KEY")
    offset = int(cursor or 0)
    params = {"limit": page_size, "skip": offset, "sort_by": "pulls", "order": "desc"}
    case = options.use_case.lower()
    if options.query:
        params["search"] = options.query
    elif case not in {"", "llm", "chat", "vision", "vlm", "embeddings"}:
        params["search"] = case
    if case in {"vision", "vlm", "embeddings"}:
        params["capability"] = "embedding" if case == "embeddings" else "vision"
    if options.max_params is not None:
        params["params_max"] = int(options.max_params * 1e9)
    if options.max_gb is not None:
        params["size_max"] = int(options.max_gb * GIB)
    data, _ = _json(f"{OLLAMA_API}?{urlencode(params)}", token)
    rows = data.get("data", data.get("models", []))
    items = []
    for row in rows:
        ident = row.get("model_identifier") or row.get("model_name") or row.get("name")
        family = row.get("family") or row.get("family_name")
        tag = row.get("tag") or row.get("tag_name")
        if tag and not ident and family:
            ident = f"{family}:{tag}"
        elif tag and ident and ":" not in ident and ident != tag:
            ident = f"{ident}:{tag}"
        if not ident:
            continue
        reported = _int(row.get("params") or row.get("parameters") or row.get("parameter_count"))
        total, active = parse_parameters(ident, {"total": reported})
        capabilities = row.get("capabilities") or row.get("capability") or ()
        if isinstance(capabilities, str):
            capabilities = capabilities.split(",")
        task = "feature-extraction" if "embedding" in capabilities else (
            "image-text-to-text" if "vision" in capabilities else "text-generation")
        tags = ["mlx"] if row.get("is_mlx") else []
        disk = _int(row.get("size_bytes") or row.get("size") or row.get("download_size_bytes")) or None
        # Ollama tags describe a published artifact; use its actual size for fit when available.
        quant = row.get("quantization") or ("Q4_K_M" if disk and total and disk / total < 0.7 else "")
        item = _model_item("ollama", f"ollama:{ident}", task, tags, disk, total, active,
                           _int(row.get("pulls")), 0, False, options, hw, context, quant)
        if item:
            items.append(item)
    end = offset + len(rows)
    more = end < _int(data.get("total_count")) if "total_count" in data else len(rows) >= page_size
    return items, str(end) if rows and more else None


def _openml_page(options, cursor, page_size):
    offset = int(cursor or 0)
    url = f"{OPENML}/data/list/status/active/limit/{page_size}/offset/{offset}"
    if options.query:
        url += f"/data_name/{quote(options.query.lower(), safe='')}"
    size_ranges = {"tiny": (0, 999), "small": (1000, 9999), "medium": (10000, 99999),
                   "large": (100000, 999999), "xlarge": (1000000, 9999999),
                   "huge": (10000000, 99999999), "massive": (100000000, 999999999)}
    if options.size in size_ranges:
        low, high = size_ranges[options.size]
        url += f"/number_instances/{low}..{high}"
    try:
        payload, _ = _json(url)
    except HTTPError as error:
        if error.code == 412:
            return [], None
        raise
    rows = payload.get("data", {}).get("dataset", [])
    items = []
    term = options.use_case.lower()
    for row in rows:
        if term not in {"", "tabular"} and term not in row.get("name", "").lower():
            continue
        metrics = {entry["name"]: _int(entry["value"]) for entry in row.get("quality", [])}
        count = metrics.get("NumberOfInstances")
        columns = metrics.get("NumberOfFeatures")
        items.append(SearchItem("openml", f"openml:{row['did']}",
                                f"tabular ({columns} cols)" if columns else "tabular",
                                rows_bucket=format_rows(count) if count is not None else "-", num_rows=count,
                                name=row.get("name", ""), columns=columns))
    return items, str(offset + len(rows)) if len(rows) >= page_size else None


def _executable(name: str) -> str:
    scripts = Path(sysconfig.get_path("scripts"))
    candidate = scripts / (f"{name}.exe" if os.name == "nt" else name)
    executable = str(candidate) if candidate.is_file() else shutil.which(name)
    if not executable:
        raise ValueError(f"{name} CLI is required")
    return executable


def _command(name: str, *arguments: str, timeout: int | None = None) -> str:
    result = subprocess.run([_executable(name), *arguments], capture_output=True, text=True, timeout=timeout, check=False)
    if result.returncode:
        message = result.stderr.strip() or result.stdout.strip()
        raise ValueError(f"{name} failed: {message or result.returncode}")
    return result.stdout


def _kaggle_page(options, cursor):
    number = int(cursor or 1)
    sort = "votes" if options.sort == "likes" else "hottest"
    args = ["datasets", "list", "--csv", "-p", str(number), "--sort-by", sort]
    if term := options.query or options.use_case:
        args.extend(["-s", term])
    if options.max_gb is not None:
        args.extend(["--max-size", str(int(options.max_gb * GIB))])
    rows = [row for row in csv.DictReader(io.StringIO(_command("kaggle", *args, timeout=25))) if row.get("ref")]
    items = []
    for row in rows:
        disk = _int(row.get("totalBytes")) or None
        if options.max_gb is not None and (disk is None or disk > options.max_gb * GIB):
            continue
        items.append(SearchItem("kaggle", f"kaggle:{row['ref']}", row.get("title") or "",
                                disk, _int(row.get("downloadCount")), _int(row.get("voteCount"))))
    return items, str(number + 1) if rows else None


def search(kind: str, options: SearchOptions, hw: HardwareProfile | None = None,
           max_context: int = 8192, *, cursor: str | None = None, page_size: int = 50) -> SearchPage:
    """Fetch one page per selected provider. Keep the cursor opaque to callers."""
    sources = SOURCES[kind] if options.source == "all" else (options.source,)
    if any(source not in SOURCES[kind] for source in sources) or (kind == "models" and hw is None):
        raise ValueError("Invalid source or missing hardware profile")
    keyless_cursor = sources == ("ollama",)
    if cursor and keyless_cursor:
        current = {"ollama": cursor}
    else:
        current = json.loads(cursor) if cursor else dict.fromkeys(sources)
    if not isinstance(current, dict) or any(key not in sources for key in current):
        raise ValueError("Cursor does not match the selected providers")
    next_pages = {}
    items = []
    errors = []
    for source, token in current.items():
        try:
            if source == "hf":
                rows, next_token = _hf_page(kind, options, hw, max_context, token, page_size)
            elif source == "ollama":
                rows, next_token, warning = _ollama_page(options, hw, max_context, token, page_size)
                if warning:
                    errors.append(warning)
            elif source == "openml":
                rows, next_token = _openml_page(options, token, page_size)
            else:
                rows, next_token = _kaggle_page(options, token)
        except (OSError, ValueError, subprocess.SubprocessError) as error:
            if len(sources) == 1:
                raise
            errors.append(f"{source}: {error}")
            continue
        items.extend(rows)
        if next_token is not None and next_token != token:
            next_pages[source] = next_token
    if options.sort == "score":
        items.sort(key=lambda item: item.fit.score if item.fit else 0, reverse=True)
    elif len(sources) > 1 and options.sort in {"downloads", "likes"}:
        items.sort(key=lambda item: getattr(item, options.sort), reverse=True)
    cursor = next_pages.get("ollama") if keyless_cursor else (
        json.dumps(next_pages) if next_pages else None)
    return SearchPage(items, cursor, tuple(errors))


def _safe_relative(value: str) -> Path:
    path = Path(value)
    if not path.parts or path.is_absolute() or "\\" in value or ".." in path.parts:
        raise ValueError(f"Invalid path: {value!r}")
    return path


def default_folder(item: SearchItem) -> str:
    name = item.name or item.id.rsplit("/", 1)[-1].removeprefix(f"{item.source}:")
    return re.sub(r"[^a-z0-9.-]+", "-", name.lower()).strip(".-") or item.source


def gguf_hint(item: SearchItem) -> bool:
    return item.source == "hf" and ("-gguf" in item.id.casefold()
                                    or item.model is not None and any(tag.casefold() == "gguf" for tag in item.model.tags))


def gguf_folder(item: SearchItem, bundle: gguf.GGUFBundle) -> str:
    slug = re.sub(r"-gguf$", "", default_folder(item))
    return f"{slug}-{bundle.quant.lower()}"


def _hf_model_endpoint(repo_id: str) -> str:
    if not re.fullmatch(r"[\w.-]+(?:/[\w.-]+)?", repo_id, re.ASCII) or any(
        part in {".", ".."} for part in repo_id.split("/")
    ):
        raise ValueError(f"Invalid Hugging Face model ID: {repo_id!r}")
    return f"{HF}/api/models/{quote(repo_id, safe='/')}"


def hf_model_info(repo_id: str, revision: str) -> dict:
    url = f"{_hf_model_endpoint(repo_id)}/revision/{quote(revision, safe='')}?blobs=true"
    data, _ = _json(url, _hf_token())
    return data


@dataclass(frozen=True)
class HubFile:
    path: str
    size_bytes: int | None
    format: str
    is_checkpoint: bool


@dataclass(frozen=True)
class HubFiles:
    repo_id: str
    revision: str
    commit: str
    files: tuple[HubFile, ...]


@dataclass(frozen=True)
class HubRevision:
    ref: str
    kind: str
    title: str = ""
    date: str = ""


def hf_model_files(repo_id: str, revision: str = "main", *, info: dict | None = None) -> HubFiles:
    from .discover import MODEL_FORMATS

    data = hf_model_info(repo_id, revision) if info is None else info
    files = []
    for entry in data.get("siblings") or ():
        if not isinstance(name := entry.get("rfilename"), str) or not name:
            continue
        size = _nonnegative(entry.get("size"))
        if size is None:
            size = _nonnegative((entry.get("lfs") or {}).get("size"))
        ext = Path(name).suffix.casefold()
        checkpoint = ext in MODEL_FORMATS and not (ext == ".gguf" and gguf.is_projector(name))
        files.append(HubFile(name, size, "Projector" if ext == ".gguf" and not checkpoint
                             else ext.lstrip(".").upper() or "—", checkpoint))
    return HubFiles(repo_id, revision, data.get("sha") or revision,
                    tuple(sorted(files, key=lambda file: (not file.is_checkpoint, file.path.casefold()))))


def hf_model_revisions(repo_id: str, revision: str = "main") -> list[HubRevision]:
    url = _hf_model_endpoint(repo_id)
    token = _hf_token()
    refs, _ = _json(f"{url}/refs", token)
    commits, _ = _json(f"{url}/commits/{quote(revision, safe='')}", token)
    branches = [HubRevision(row["name"], "Branch") for row in refs.get("branches", ())]
    tags = [HubRevision(row["ref"], "Tag", row["name"]) for row in refs.get("tags", ())]
    recent = [HubRevision(row["id"], "Commit", row.get("title", ""), row.get("date", "")[:10])
              for row in commits[:30]]
    return [*branches, *tags, *recent]


def hub_file_folder(item: SearchItem, filename: str, revision: str) -> str:
    path = Path(filename)
    label = re.sub(r"[^a-z0-9._-]+", "-", (path.parent.name or path.stem).casefold()).strip(".-")
    suffix = sha256(f"{revision}:{filename}".encode()).hexdigest()[:8]
    return "-".join(part for part in (default_folder(item)[:100], label[:48], suffix) if part)


def _gguf_selection(item: SearchItem, repo: str, revision: str, hardware: HardwareProfile,
                    context: int, quant: str | None, with_mmproj: bool,
                    allow: list[str] | None) -> tuple[gguf.GGUFRepo, gguf.GGUFBundle] | None:
    info = hf_model_info(repo, revision)
    names = [entry["rfilename"].lower() for entry in info.get("siblings", []) if entry.get("rfilename")]
    requested_gguf = bool(quant or any(pattern.lower().endswith(".gguf") for pattern in allow or []))
    has_gguf = any(name.endswith(".gguf") for name in names)
    mixed = any(name.endswith((".safetensors", ".bin", ".onnx", ".pth", ".pt")) for name in names)
    requested_gguf |= bool(has_gguf and allow and any(
        name.endswith(".gguf") and any(fnmatch.fnmatchcase(name, pattern.lower()) for pattern in allow)
        for name in names
    ))
    gguf_tag = any(tag.casefold() == "gguf" for tag in info.get("tags") or ())
    if not (requested_gguf or gguf_hint(item) or has_gguf and (gguf_tag or not mixed)):
        return None
    result = gguf.resolve_gguf_bundles(repo, hardware, context, revision=revision, info=info, with_mmproj=with_mmproj)
    if allow:
        matched = [entry for entry in result.bundles
                   if all(any(fnmatch.fnmatchcase(name, glob) for glob in allow) for name in entry.shards)]
        if not matched:
            raise ValueError("The file globs must match all shards of at least one GGUF quant. Use --list-quants.")
        recommended = next((entry for entry in matched if entry.recommended), None)
        if quant is None:
            if len(matched) == 1 or recommended:
                return result, recommended or matched[0]
            raise ValueError("File globs match multiple GGUF variants. Choose one with --quant.")
        bundle = result.select(quant)
        if bundle not in matched:
            raise ValueError("The file globs exclude part or all of the selected GGUF quant")
        return result, bundle
    return result, result.select(quant)


_TERMINAL_ESCAPE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
_PERCENT = re.compile(r"(?<![\d.])(\d{1,3})%")


def _pull_command(name: str, *arguments: str, progress: ProgressCallback | None,
                  native_progress: bool) -> None:
    if progress is None and not native_progress:
        _command(name, *arguments)
        return
    command = [_executable(name), *arguments]
    if native_progress:
        result = subprocess.run(command, check=False)
        if result.returncode:
            raise ValueError(f"{name} failed (exit {result.returncode})")
        return
    assert progress is not None
    with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, errors="replace", bufsize=1) as child:
        assert child.stdout is not None
        last_line = ""
        for line in child.stdout:
            message = _TERMINAL_ESCAPE.sub("", line).strip()
            if not message or message == last_line:
                continue
            last_line = message
            match = _PERCENT.search(message)
            completed = int(match[1]) if match else None
            progress(PullProgress(message, completed, 100 if match else None, "%"))
        if child.wait():
            raise ValueError(f"{name} failed: {last_line or child.returncode}")


def _copy_url(url: str, path: Path, token: str | None = None,
              progress: ProgressCallback | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with urlopen(_request(url, token), timeout=120) as response, path.open("wb") as stream:
        size = _int(response.headers.get("Content-Length")) or None
        start = last = monotonic()
        received = 0
        if progress:
            progress(PullProgress(path.name, received, size, "B"))
        while chunk := response.read(256 * 1024):
            stream.write(chunk)
            received += len(chunk)
            now = monotonic()
            if progress and now - last >= 0.15:
                progress(PullProgress(path.name, received, size, "B", now - start))
                last = now
        if size is not None and received != size:
            raise OSError(f"Incomplete download for {path.name}: received {received} of {size} bytes")
        if progress:
            progress(PullProgress(path.name, received, size or received, "B", monotonic() - start))


def _hub_progress_class(progress: ProgressCallback):
    from tqdm import tqdm

    has_byte_progress = False

    class HubProgress(tqdm):
        """Feed the SDK's aggregate byte counter and legacy file counter into the TUI."""

        def __init__(self, *args, **kwargs):
            self._started = monotonic()
            self._name = kwargs.pop("name", "")
            kwargs.update(file=io.StringIO(), disable=False)
            super().__init__(*args, **kwargs)

        def display(self, msg=None, pos=None):
            nonlocal has_byte_progress
            description = self.desc.strip()
            # Current Hub versions also emit separate transfer counters, which can
            # lag reconstruction when weights are deduplicated or already cached.
            if self._name.endswith(".transfer") or description.startswith("Downloading bytes"):
                return
            unit = "B" if self.unit == "B" else "files"
            if unit == "B":
                has_byte_progress |= bool(self.total)
            elif has_byte_progress:
                return
            progress(PullProgress(description or "Fetching files", self.n, self.total or None,
                                  unit, monotonic() - self._started))

    HubProgress.set_lock(threading.RLock())
    return HubProgress


def _download_hf(kind: str, repo: str, target: Path, allow: list[str] | None, revision: str,
                 progress: ProgressCallback | None, native_progress: bool) -> None:
    repo_type = "model" if kind == "models" else "dataset"
    repo_id = _safe_relative(repo).as_posix()
    repo = quote(repo_id, safe="/")
    token = _hf_token()
    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        ref = quote(revision, safe="")
        info, _ = _json(f"{HF}/api/{kind}/{repo}/revision/{ref}", token)
        commit = quote(info.get("sha") or revision, safe="")
        prefix = "datasets/" if kind == "datasets" else ""
        for entry in info.get("siblings", []):
            name = entry["rfilename"]
            if kind == "models" and name.lower().endswith(".gguf"):
                continue
            if not allow or any(fnmatch.fnmatchcase(name, pattern) for pattern in allow):
                path = _safe_relative(name)
                _copy_url(f"{HF}/{prefix}{repo}/resolve/{commit}/{quote(name)}", target / path, token, progress)
    else:
        try:
            kwargs = {"tqdm_class": _hub_progress_class(progress)} if progress and not native_progress else {}
            if kind == "models":
                kwargs["ignore_patterns"] = ["*.[gG][gG][uU][fF]"]
            snapshot_download(repo_id=repo_id, repo_type=repo_type, revision=revision,
                              local_dir=target, allow_patterns=allow, token=token, **kwargs)
        except Exception as error:
            raise ValueError(f"Hugging Face download failed for {repo_id}: {error}") from error
    if not any(file.is_file() and ".cache" not in file.relative_to(target).parts for file in target.rglob("*")):
        raise ValueError("No repository files matched the download selection")


def _download_hf_model_file(repo: str, name: str, revision: str, stage: Path,
                            progress: ProgressCallback | None, native_progress: bool) -> None:
    destination = stage / gguf.relative_file(name)
    token = _hf_token()
    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        url = f"{HF}/{quote(repo)}/resolve/{quote(revision, safe='')}/{quote(name)}"
        _resume_hf_file(url, destination, token, progress)
    else:
        kwargs = {"tqdm_class": _hub_progress_class(progress)} if progress and not native_progress else {}
        try:
            hf_hub_download(repo_id=repo, filename=name, revision=revision, local_dir=stage, token=token, **kwargs)
        except Exception as error:
            raise ValueError(f"Hugging Face download failed for {repo}/{name}: {error}") from error
    if not destination.is_file():
        raise ValueError(f"Download did not produce the requested file: {name}")


def _resume_hf_file(url: str, path: Path, token: str | None,
                    progress: ProgressCallback | None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file():
        return
    partial = path.with_name(path.name + ".part")
    offset = partial.stat().st_size if partial.exists() else 0
    request = _request(url, token)
    if offset:
        request.add_header("Range", f"bytes={offset}-")
    try:
        response = urlopen(request, timeout=120)
    except HTTPError as error:
        if error.code == 416 and error.headers.get("Content-Range") == f"bytes */{offset}" and offset:
            partial.replace(path)
            return
        raise
    with response:
        if response.status == 206:
            match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", response.headers.get("Content-Range", ""))
            if not match or int(match[1]) != offset or int(match[2]) != int(match[3]) - 1:
                raise OSError(f"Invalid resume response for {path.name}")
            total = int(match[3])
        else:
            offset, total = 0, _int(response.headers.get("Content-Length")) or None
        start = last = monotonic()
        completed = offset
        if progress:
            progress(PullProgress(path.name, completed, total, "B"))
        with partial.open("ab" if offset else "wb") as stream:
            while chunk := response.read(256 * 1024):
                stream.write(chunk)
                completed += len(chunk)
                now = monotonic()
                if progress and now - last >= 0.15:
                    progress(PullProgress(path.name, completed, total, "B", now - start, initial=offset))
                    last = now
        if total is not None and completed != total:
            raise OSError(f"Incomplete download for {path.name}: received {completed} of {total} bytes")
        partial.replace(path)
        if progress:
            progress(PullProgress(path.name, completed, total or completed, "B", monotonic() - start, initial=offset))


def _download_gguf(repo: gguf.GGUFRepo, bundle: gguf.GGUFBundle, stage: Path, with_mmproj: bool,
                   progress: ProgressCallback | None, native_progress: bool) -> None:
    projector = bundle.mmproj if with_mmproj else None
    files = (*bundle.shards, *((projector.path,) if projector else ()))
    token = _hf_token()
    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        for name in files:
            url = f"{HF}/{quote(repo.repo_id)}/resolve/{quote(repo.revision, safe='')}/{quote(name)}"
            _resume_hf_file(url, stage / gguf.relative_file(name), token, progress)
    else:
        kwargs = {"tqdm_class": _hub_progress_class(progress)} if progress and not native_progress else {}
        for name in files:
            try:
                hf_hub_download(repo_id=repo.repo_id, filename=name, revision=repo.revision, local_dir=stage,
                                token=token, **kwargs)
            except Exception as error:
                raise ValueError(f"Hugging Face download failed for {repo.repo_id}/{name}: {error}") from error
    sizes = [(stage / gguf.relative_file(name)).stat().st_size for name in bundle.shards]
    if not all(sizes) or bundle.size_bytes is not None and sum(sizes) != bundle.size_bytes:
        raise ValueError("Downloaded GGUF shard sizes do not match the repository")
    if projector:
        projector_bytes = (stage / gguf.relative_file(projector.path)).stat().st_size
        if not projector_bytes or projector.size_bytes is not None and projector_bytes != projector.size_bytes:
            raise ValueError("Downloaded GGUF projector size does not match the repository")
    cache = stage / ".cache"
    if cache.is_dir():
        shutil.rmtree(cache)
    (stage / gguf.MANIFEST).write_text(json.dumps({
        "format": "gguf", "repo_id": repo.repo_id, "revision": repo.revision, "quant": bundle.quant,
        "primary_file": bundle.primary_file, "shards": bundle.shards, "mmproj_file": projector.path if projector else None,
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }, indent=2) + "\n", encoding="utf-8")


def pull(kind: str, item: SearchItem, name: str | None, *, category: str = "", notes: str = "",
         allow: list[str] | None = None, revision: str = "main",
         config: Config | None = None, progress: ProgressCallback | None = None,
         native_progress: bool = False, hardware: HardwareProfile | None = None, context: int = 8192,
         quant: str | None = None, with_mmproj: bool = True,
         selection: tuple[gguf.GGUFRepo, gguf.GGUFBundle] | None = None,
         filename: str | None = None) -> Path:
    """Stage a download beside its destination, then index the completed item."""
    if item.source not in SOURCES[kind]:
        raise ValueError("Source does not support this item type")
    ident = item.pull_ref or item.id.removeprefix(f"{item.source}:")
    if filename is not None:
        if kind != "models" or item.source != "hf" or quant or allow or selection:
            raise ValueError("--file requires a Hugging Face model and cannot be combined with --quant or --allow")
        gguf.relative_file(filename)
        if filename.casefold().endswith(".gguf"):
            raise ValueError("Select GGUF files through --quant so all shards are included")
        listing = hf_model_files(ident, revision)
        if not any(file.path == filename for file in listing.files):
            raise ValueError(f"File {filename!r} is absent from {ident}@{revision}. Use --list-files.")
        revision = listing.commit
        name = name or hub_file_folder(item, filename, revision)
    elif kind == "models" and item.source == "hf":
        if selection is None:
            selection = _gguf_selection(item, ident, revision, hardware or detect_hardware(),
                                        context, quant, with_mmproj, allow)
    elif quant is not None or selection is not None:
        raise ValueError("GGUF quant selection requires a Hugging Face model")
    name = folder_name(name or (gguf_folder(item, selection[1]) if selection else default_folder(item)))
    category = folder_name(category) if kind == "datasets" else "weights"
    config = config or resolve_config()
    root = config.data_root.resolve()
    parent = root / kind / category
    if not parent.resolve().is_relative_to(root):
        raise ValueError("Destination must be inside the data root")
    parent.mkdir(parents=True, exist_ok=True)
    target = parent / name
    # Atomic lock acquisition prevents simultaneous pulls publishing to the same path.
    lock = parent / f".{name}.datahub-lock"
    try:
        lock.mkdir()
    except FileExistsError as error:
        raise ValueError(f"Download already in progress or interrupted for {target}") from error
    try:
        if target.exists() or target.is_symlink():
            raise ValueError(f"Destination already exists: {target}")
        if selection:
            gguf_repo, bundle = selection
            fingerprint = sha256(repr((gguf_repo.repo_id, gguf_repo.revision, bundle.shards,
                                       with_mmproj, bundle.mmproj)).encode()).hexdigest()[:16]
            location = nullcontext(parent / f".{name}-{fingerprint}.datahub-download")
        else:
            location = tempfile.TemporaryDirectory(prefix=".datahub-", dir=parent)
        integrity = None
        with location as temporary:
            stage = Path(temporary) / name
            raw = stage / "raw" if kind == "datasets" else stage
            raw.mkdir(parents=True, exist_ok=bool(selection))
            if progress:
                progress(PullProgress(f"Fetching {item.id}", stage="preparing"))
            if item.source == "hf":
                if selection:
                    if progress:
                        speed = f", ~{bundle.fit.tok_s:g} tok/s" if bundle.fit.tok_s is not None else ""
                        reason = "Auto-selected" if quant is None and bundle.recommended else "Selected"
                        size = catalog.fmt_size(bundle.size_bytes) if bundle.size_bytes is not None else "unknown size"
                        progress(PullProgress(f"{reason} {bundle.quant} ({size}, {bundle.fit.verdict}{speed})",
                                              stage="preparing"))
                    _download_gguf(gguf_repo, bundle, raw, with_mmproj, progress, native_progress)
                elif filename is not None:
                    _download_hf_model_file(ident, filename, revision, raw, progress, native_progress)
                else:
                    _download_hf(kind, ident, raw, allow, revision, progress, native_progress)
                source_url = f"{HF}/{'datasets/' if kind == 'datasets' else ''}{quote(ident)}"
            elif item.source == "ollama":
                if not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_./:-]*", ident):
                    raise ValueError("Invalid Ollama model name")
                _pull_command("ollama", "pull", ident, progress=progress, native_progress=native_progress)
                (stage / ".datahub-ollama.json").write_text(json.dumps({"model": ident}), encoding="utf-8")
                source_url = f"https://ollama.com/library/{quote(ident)}"
            elif item.source == "kaggle":
                _pull_command("kaggle", "datasets", "download", "-d", ident, "-p", str(raw), "--unzip",
                              progress=progress, native_progress=native_progress)
                source_url = f"https://www.kaggle.com/datasets/{quote(ident)}"
            else:
                if not ident.isdigit():
                    raise ValueError("OpenML dataset ID must be numeric")
                data, _ = _json(f"{OPENML}/data/{ident}")
                source_url = (data.get("data_set_description") or {}).get("url")
                if not isinstance(source_url, str):
                    raise ValueError(f"OpenML dataset {ident} has no download URL")
                url = urlsplit(source_url)
                if url.scheme != "https" or url.hostname not in {"openml.org", "www.openml.org"}:
                    raise ValueError("Invalid OpenML download URL")
                _copy_url(source_url, raw / (f"{name}" + (Path(url.path).suffix or ".arff")),
                          progress=progress)
            metadata = json.dumps({"source_url": source_url, "notes": notes}, indent=2)
            if kind == "datasets":
                (stage / "meta.json").write_text(metadata, encoding="utf-8")
                (parent / ".datahub-category").touch()
            else:
                (stage / ".datahub-model").write_text(metadata, encoding="utf-8")
            if selection:
                from .archive import _manifest

                if progress:
                    progress(PullProgress("Recording SHA-256 integrity baseline", stage="indexing"))
                integrity = _manifest(stage)
            stage.rename(target)
            if selection:
                Path(temporary).rmdir()
        if progress:
            progress(PullProgress("Indexing local catalog", stage="indexing"))
        try:
            if integrity is None:
                catalog.cmd_scan(argparse.Namespace(deps=False, quiet=True, config=config))
            else:
                catalog.index_pulled_model(config, target, integrity)
        except (OSError, sqlite3.Error, ValueError) as error:
            raise ValueError(f"Downloaded to {target}; catalog update failed: {error}. Run dhub scan to index it.") from error
    finally:
        lock.rmdir()
    return target
