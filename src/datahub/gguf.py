"""Resolve GGUF bundles and read GGUF metadata without loading weights."""

from __future__ import annotations

import json
import re
import struct
from collections import defaultdict
from dataclasses import dataclass, replace
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import BinaryIO

from .hardware import HardwareProfile
from .scoring import ModelSpec, QuantTier, parse_parameters, score_exact_weights

MANIFEST = "gguf_manifest.json"
SHARD = re.compile(r"^(?P<base>.+)-(?P<part>\d{5})-of-(?P<total>\d{5})\.gguf$", re.IGNORECASE)
_QUANT = re.compile(
    r"(?<![A-Z0-9])(?:UD-)?(?:BF16|F32|F16|F8_E4M3|MXFP4(?:_MOE)?|NVFP4|(?:IQ|TQ|Q)[1-8]"
    r"(?:_[A-Z0-9]+)*)(?![A-Z0-9])", re.IGNORECASE,
)
_WINDOWS_RESERVED = re.compile(r"(?:CON|PRN|AUX|NUL|CONIN\$|CONOUT\$|(?:COM|LPT)[1-9¹²³])", re.IGNORECASE)
_INVALID_PATH = re.compile(r'[<>:"|?*\x00-\x1f]')
# llama_ftype, which is distinct from the per-tensor ggml_type enum.
_FILE_TYPES = {
    0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 7: "Q8_0", 8: "Q5_0", 9: "Q5_1",
    10: "Q2_K", 11: "Q3_K_S", 12: "Q3_K_M", 13: "Q3_K_L", 14: "Q4_K_S", 15: "Q4_K_M",
    16: "Q5_K_S", 17: "Q5_K_M", 18: "Q6_K", 19: "IQ2_XXS", 20: "IQ2_XS", 21: "Q2_K_S",
    22: "IQ3_XS", 23: "IQ3_XXS", 24: "IQ1_S", 25: "IQ4_NL", 26: "IQ3_S", 27: "IQ3_M",
    28: "IQ2_S", 29: "IQ2_M", 30: "IQ4_XS", 31: "IQ1_M", 32: "BF16", 36: "TQ1_0",
    37: "TQ2_0", 38: "MXFP4", 39: "NVFP4", 40: "Q1_0", 41: "Q2_0", 42: "F8_E4M3",
}
_QUALITY = {
    "F32": 100, "BF16": 100, "F16": 100, "Q8_0": 99, "UD-Q8_K_XL": 99, "F8_E4M3": 99,
    "UD-Q6_K_XL": 98, "Q6_K_L": 98, "Q6_K": 98, "UD-Q5_K_XL": 97, "Q5_K_L": 97,
    "Q5_K_M": 96, "Q5_K_S": 95, "UD-Q4_K_XL": 94, "Q4_K_L": 94,
    "Q4_K_M": 93, "Q4_K_S": 92, "IQ4_NL": 92, "IQ4_XS": 91, "MXFP4": 92, "NVFP4": 92,
    "UD-Q3_K_XL": 90, "Q3_K_XL": 90, "Q3_K_L": 89, "Q3_K_M": 87, "Q3_K_S": 86,
    "IQ3_M": 87, "IQ3_XS": 85, "UD-Q2_K_XL": 80, "Q2_K_L": 79, "Q2_K": 78, "IQ2_M": 77, "IQ1_M": 65,
}
_QUALITY_BY_BITS = {8: 99, 7: 98, 6: 97, 5: 95, 4: 90, 3: 84, 2: 75, 1: 63}


def quant_label(name: str) -> str | None:
    path = PurePosixPath(name.replace("\\", "/"))
    for part in reversed(path.parts):
        if matches := list(_QUANT.finditer(PurePosixPath(part).stem)):
            label = matches[-1][0].upper()
            return "MXFP4" if label == "MXFP4_MOE" else label
    return None


def _quality(quant: str) -> int:
    if quant in _QUALITY:
        return _QUALITY[quant]
    standard = quant.removeprefix("UD-")
    bits = re.search(r"Q([1-8])", standard)
    return _QUALITY.get(standard, _QUALITY_BY_BITS[int(bits[1])] if bits else 0)


def is_projector(name: str) -> bool:
    return "mmproj" in PurePosixPath(name).name.casefold()


def relative_file(name: str) -> Path:
    if (not name or PureWindowsPath(name).anchor or "\\" in name
            or any(part in {"", ".", ".."} or part.casefold() == ".cache" or part.endswith((" ", "."))
                   or _WINDOWS_RESERVED.fullmatch(part.split(".")[0].rstrip()) or _INVALID_PATH.search(part)
                   for part in name.split("/"))):
        raise ValueError(f"Invalid GGUF file path: {name!r}")
    return Path(*name.split("/"))


@dataclass(frozen=True)
class GGUFFile:
    path: str
    size_bytes: int | None = None


@dataclass(frozen=True)
class GGUFBundle:
    quant: str
    primary_file: str
    shards: tuple[str, ...]
    size_bytes: int | None
    fit: QuantTier
    mmproj: GGUFFile | None = None
    recommended: bool = False


@dataclass(frozen=True)
class GGUFRepo:
    repo_id: str
    revision: str
    bundles: tuple[GGUFBundle, ...]
    projectors: tuple[GGUFFile, ...]
    warnings: tuple[str, ...]

    def select(self, quant: str | None = None) -> GGUFBundle:
        if quant is None:
            if bundle := next((entry for entry in self.bundles if entry.recommended), None):
                return bundle
            message = "No GGUF quant fits the memory budget. Use --list-quants or select one with --quant."
        else:
            matches = [entry for entry in self.bundles if quant.casefold() in
                       (entry.quant.casefold(), entry.primary_file.casefold())]
            if len(matches) == 1:
                return matches[0]
            message = (f"Ambiguous quant {quant!r}. Select a primary file with --quant."
                       if matches else f"GGUF quant {quant!r} is unavailable.")
        available = ", ".join(f"{entry.quant} ({entry.primary_file})" for entry in self.bundles)
        details = "; ".join(self.warnings)
        raise ValueError(f"{message} Available: {available or 'none'}" + (f". {details}" if details else ""))


def _groups(names: list[str]) -> tuple[list[tuple[str, ...]], list[str]]:
    split = defaultdict(list)
    bundles = []
    for name in sorted(set(names)):
        path = PurePosixPath(name)
        if match := SHARD.fullmatch(path.name):
            split[path.parent, match["base"]].append((int(match["part"]), int(match["total"]), name))
        else:
            bundles.append((name,))
    warnings = []
    for (parent, base), parts in split.items():
        parts.sort()
        expected = parts[0][1]
        if len(parts) != expected or any(part != index or total != expected
                                         for index, (part, total, _) in enumerate(parts, 1)):
            warnings.append(f"Incomplete or inconsistent GGUF shards for {parent / base} ({len(parts)}/{expected})")
        else:
            bundles.append(tuple(name for _, _, name in parts))
    return bundles, warnings


def _projector_key(file: GGUFFile) -> tuple:
    rank = {"BF16": 0, "F16": 1, "Q8_0": 2, "F32": 3}
    return rank.get(quant_label(file.path), 4), file.path.casefold(), file.path


def _projector(primary: str, candidates: tuple[GGUFFile, ...]) -> GGUFFile | None:
    folder = PurePosixPath(primary).parent
    return next((file for file in candidates if PurePosixPath(file.path).parent == folder),
                candidates[0] if candidates else None)


def resolve_gguf_bundles(repo_id: str, hw: HardwareProfile, max_context: int = 8192, *,
                         revision: str = "main", info: dict | None = None,
                         with_mmproj: bool = True) -> GGUFRepo:
    if info is None:
        from .providers import hf_model_info

        info = hf_model_info(repo_id, revision)
    files = {}
    for entry in info.get("siblings") or ():
        name = entry.get("rfilename")
        if not isinstance(name, str) or not name.lower().endswith(".gguf"):
            continue
        relative_file(name)
        size = entry.get("size") or (entry.get("lfs") or {}).get("size")
        files[name] = GGUFFile(name, size if type(size) is int and size > 0 else None)
    projectors = tuple(sorted((file for file in files.values() if is_projector(file.path)), key=_projector_key))
    groups, warnings = _groups([name for name in files if not is_projector(name)])
    # Keep path portability and prevent a download from overwriting another across case-insensitive filesystems.
    if len({name.casefold() for name in files}) != len(files):
        raise ValueError("GGUF repository contains paths that differ only by case")
    bundles = []
    metadata = info.get("safetensors")
    params, active = parse_parameters(repo_id, metadata)
    for shards in groups:
        primary = shards[0]
        sizes = [files[name].size_bytes for name in shards]
        size = sum(sizes) if all(sizes) else None
        quant = quant_label(primary) or "UNKNOWN"
        projector = _projector(primary, projectors)
        model_params, model_active = (params, active) if params else parse_parameters(primary)
        spec = ModelSpec(repo_id, model_params, model_active, disk_bytes=size, quantization=quant)
        fit = score_exact_weights(spec, hw, max_context, quality=_quality(quant),
                                  extra_bytes=(projector.size_bytes or 0) if with_mmproj and projector else 0)
        bundles.append(GGUFBundle(quant, primary, shards, size, fit, projector))
    bundles.sort(key=lambda bundle: (-bundle.fit.quality, -(bundle.size_bytes or 0), bundle.primary_file.casefold()))
    budget = hw.comfortable_gb or hw.vram_gb
    for index, bundle in enumerate(bundles):
        if bundle.fit.total_gb is not None and bundle.fit.total_gb <= budget:
            bundles[index] = replace(bundle, recommended=True)
            break
    return GGUFRepo(repo_id, info.get("sha") or revision, tuple(bundles), projectors, tuple(warnings))


# Conservative bounds limit work even if a corrupt file is very large. Only metadata
# scalars of interest are decoded. Fixed-width arrays are skipped in a single seek.
_MAX_HEADER = 256 * 1024**2
_MAX_KV = 100_000
_MAX_ARRAY = 2_000_000
_MAX_STRING = 64 * 1024
_TYPES = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?",
          10: "Q", 11: "q", 12: "d"}
_ARCH_KEYS = {"context_length": "context_length", "block_count": "block_count", "embedding_length": "embedding_length",
              "attention.head_count": "head_count", "attention.head_count_kv": "head_count_kv",
              "attention.key_length": "key_length", "attention.value_length": "value_length"}


class _Header:
    def __init__(self, stream: BinaryIO, size: int):
        self.stream = stream
        self.end = min(size, _MAX_HEADER)
        self.endian = "<"
        self.array_steps = _MAX_ARRAY

    def read(self, size: int, *, skip: bool = False) -> bytes:
        if size > self.end - self.stream.tell():
            raise ValueError("Truncated or oversized GGUF metadata")
        if skip:
            self.stream.seek(size, 1)
            return b""
        data = self.stream.read(size)
        if len(data) != size:
            raise ValueError("Truncated GGUF metadata")
        return data

    def number(self, fmt: str):
        return struct.unpack(self.endian + fmt, self.read(struct.calcsize(self.endian + fmt)))[0]

    def string(self, keep: bool = True, limit: int = _MAX_STRING) -> str | None:
        size = self.number("Q")
        if not keep or size > limit:
            self.read(size, skip=True)
            return None
        return self.read(size).decode("utf-8", errors="replace")

    def value(self, kind: int, keep: bool, depth: int = 0):
        if kind in _TYPES:
            fmt = _TYPES[kind]
            if keep:
                return self.number(fmt)
            self.read(struct.calcsize(self.endian + fmt), skip=True)
        elif kind == 8:
            return self.string(keep)
        elif kind == 9:
            subtype, count = self.number("I"), self.number("Q")
            if count > _MAX_ARRAY or depth >= 16:
                raise ValueError("GGUF metadata array exceeds the safety limit")
            if subtype in _TYPES:
                self.read(count * struct.calcsize(self.endian + _TYPES[subtype]), skip=True)
            elif subtype in {8, 9}:
                self.array_steps -= count
                if self.array_steps < 0:
                    raise ValueError("GGUF metadata array exceeds the safety limit")
                for _ in range(count):
                    self.value(subtype, False, depth + 1)
            else:
                raise ValueError(f"Unsupported GGUF array element type {subtype}")
        else:
            raise ValueError(f"Unknown GGUF metadata value type {kind}")
        return None


def read_gguf_metadata(path: Path) -> dict:
    """Return bounded v2/v3 metadata or raise ValueError for an invalid header."""
    path = Path(path)
    values = {}
    with path.open("rb") as stream:
        header = _Header(stream, path.stat().st_size)
        if header.read(4) != b"GGUF":
            raise ValueError("Not a GGUF file")
        version = header.number("I")
        if version == 3 << 24:
            header.endian, version = ">", 3
        if version not in {2, 3}:
            raise ValueError(f"Unsupported GGUF version {version}")
        tensors, count = header.number("Q"), header.number("Q")
        if count > _MAX_KV:
            raise ValueError("GGUF metadata entry count exceeds the safety limit")
        chat_template = False
        for _ in range(count):
            key = header.string(limit=256) or ""
            chat_template |= key == "tokenizer.chat_template" or key.startswith("tokenizer.chat_template.")
            kind = header.number("I")
            wanted = (kind == 8 and key in {"general.architecture", "general.name"}
                      or kind in _TYPES and (key == "general.file_type" or key.partition(".")[2] in _ARCH_KEYS))
            value = header.value(kind, wanted)
            if value is not None:
                values[key] = value
    file_type = values.get("general.file_type")
    quant = quant_label(path.as_posix())
    result = {"gguf_version": version, "tensor_count": tensors, "metadata_kv": count,
              "has_chat_template": chat_template}
    if type(file_type) is int:
        result["file_type"] = file_type
        if not (quant or "").startswith("UD-"):
            quant = _FILE_TYPES.get(file_type, quant)
    if quant:
        result["quant"] = quant
    for key in ("architecture", "name"):
        if isinstance(value := values.get(f"general.{key}"), str):
            result[key] = value
    for suffix, key in _ARCH_KEYS.items():
        value = values.get(f"{result.get('architecture')}.{suffix}")
        if type(value) is int and value > 0:
            result[key] = value
    return result


@dataclass(frozen=True)
class LocalGGUF:
    primary: Path
    shards: tuple[Path, ...]
    mmproj: Path | None = None
    repo_id: str | None = None
    quant: str | None = None


def local_gguf(path: Path, files: list[Path] | None = None) -> LocalGGUF | None:
    """Resolve a local bundle or one selected variant in a multi-quant directory."""
    if path.is_file() and (path.suffix.lower() != ".gguf" or is_projector(path.name)):
        return None
    root = path if path.is_dir() else path.parent
    if path.is_dir() and (manifest := root / MANIFEST).is_file():
        try:
            if manifest.stat().st_size > 1024**2:
                raise ValueError("Manifest is too large")
            data = json.loads(manifest.read_text(encoding="utf-8"))
            shards = data["shards"]
            if data["format"] != "gguf" or not isinstance(shards, list) or not shards:
                raise ValueError("Missing GGUF shards")
            primary = data["primary_file"]
            projector = data.get("mmproj_file")
            selected = shards + ([projector] if projector is not None else [])
            for name in selected:
                file = root / relative_file(name)
                if (file.suffix.lower() != ".gguf" or not file.is_file()
                        or not file.resolve().is_relative_to(root.resolve())):
                    raise ValueError(f"Invalid or missing GGUF file: {name}")
            groups, warnings = _groups(shards)
            if (warnings or groups != [tuple(shards)] or primary != shards[0]
                    or any(is_projector(name) for name in shards)
                    or projector is not None and not is_projector(projector)):
                raise ValueError("Inconsistent GGUF shard or projector list")
            repo = data.get("repo_id")
            quant = data.get("quant")
            return LocalGGUF(root / primary, tuple(root / name for name in shards),
                             root / projector if projector else None,
                             repo if isinstance(repo, str) else None, quant if isinstance(quant, str) else None)
        except (OSError, KeyError, TypeError, ValueError) as error:
            raise ValueError(f"Invalid {MANIFEST} in {root}: {error}") from error
    if files is None:
        iterator = root.rglob("*") if path.is_dir() else root.iterdir()
        files = [file for file in iterator if file.suffix.lower() == ".gguf" and file.is_file()]
    names = [(file.relative_to(root) if file.is_relative_to(root) else file.relative_to(root.resolve())).as_posix()
             for file in files if file.suffix.lower() == ".gguf"]
    groups, warnings = _groups([name for name in names if not is_projector(name)])
    if path.is_file():
        groups = [shards for shards in groups if path.name in shards]
        if not groups:
            raise ValueError("; ".join(warnings) or f"No GGUF model files found for {path.name}")
    if len(groups) > 1:
        raise ValueError("Multiple GGUF variants are available. Launch the specific .gguf file you want.")
    if not groups:
        if warnings:
            raise ValueError("; ".join(warnings))
        return None
    shards = groups[0]
    candidates = tuple(sorted((GGUFFile(name) for name in names if is_projector(name)), key=_projector_key))
    projector = _projector(shards[0], candidates)
    return LocalGGUF(root / shards[0], tuple(root / name for name in shards), root / projector.path if projector else None)
