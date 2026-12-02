"""Construct and run commands for locally indexed models."""

from __future__ import annotations

import json
import os
import platform
import re
import shlex
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

from . import catalog, gguf
from .config import Config
from .hardware import GIB, HardwareProfile
from .scoring import ModelSpec, parse_parameters, score_exact_weights


@dataclass(frozen=True)
class Launch:
    argv: list[str]
    context: int

    def command(self) -> str:
        return subprocess.list2cmdline(self.argv) if os.name == "nt" else shlex.join(self.argv)

    def start(self) -> None:
        if not shutil.which(self.argv[0]):
            hint = ""
            if self.argv[0] in {"llama-server", "llama-cli"}:
                hint = "\n" + {
                    "Darwin": "Install llama.cpp with brew install llama.cpp.",
                    "Windows": "Install llama.cpp with winget install ggml.llamacpp.",
                }.get(platform.system(), "Install a release from https://github.com/ggml-org/llama.cpp/releases or build "
                      "with CMake following https://github.com/ggml-org/llama.cpp/blob/master/docs/build.md. "
                      "Put the binaries on PATH.")
            raise ValueError(f"Backend executable is unavailable: {self.argv[0]}\n{self.command()}{hint}")
        subprocess.run(self.argv, check=True)


def _model_path(config: Config, ident: str) -> tuple[Path, dict]:
    direct = Path(ident).expanduser()
    if direct.is_file() and direct.suffix.lower() == ".gguf" or direct.is_dir() and (
        direct.is_absolute() or ident.startswith(("./", "../", ".\\", "..\\"))
    ):
        return direct.absolute(), {}
    with catalog.database(config) as conn:
        kind, row = catalog._resolve_item(conn, ident)
    if kind != "model" or row["status"] != "online":
        raise ValueError(f"{ident} is not an online model")
    path = catalog.item_path(config, row)
    if not path.exists():
        raise ValueError(f"Model path is unavailable: {path}")
    return path, json.loads(row["schema_json"] or "{}")


def _kv_bytes(metadata: dict) -> int | None:
    layers, heads = metadata.get("block_count"), metadata.get("head_count")
    width = metadata.get("embedding_length")
    if not (layers and heads and width):
        return None
    kv_heads = metadata.get("head_count_kv", heads)
    keys = metadata.get("key_length", width // heads)
    values = metadata.get("value_length", width // heads)
    return layers * kv_heads * (keys + values) * 2  # Default f16 K and V caches.


def _llama_launch(bundle: gguf.LocalGGUF, hardware: HardwareProfile, context: int,
                  serve: bool, prompt: str | None, host: str, port: int) -> Launch:
    try:
        header = gguf.read_gguf_metadata(bundle.primary)
    except (OSError, ValueError):
        header = {}
    context = min(context, header.get("context_length", context))
    size = sum(path.stat().st_size for path in bundle.shards)
    projector = bundle.mmproj.stat().st_size if bundle.mmproj else 0
    model = bundle.primary.name
    params, active = parse_parameters(model)
    spec = ModelSpec(model, params, active, disk_bytes=size, quantization=header.get("quant", ""))
    fit = score_exact_weights(spec, hardware, context, quality=0, extra_bytes=projector, kv_bytes=_kv_bytes(header))
    layers = 0
    if hardware.accelerator in {"apple_silicon", "cuda", "rocm"} and fit.total_gb:
        comfy = hardware.comfortable_gb or hardware.vram_gb
        blocks = header.get("block_count")
        if fit.total_gb <= comfy:
            layers = blocks + 1 if blocks else 999
        elif blocks:
            # Reserve non-weight allocations before offloading an even share of the layers.
            weights = size / GIB
            available = hardware.vram_gb or comfy
            remaining = max(0, available * 0.9 - (fit.total_gb - weights))
            layers = min(blocks - 1, int(blocks * remaining / weights))
    argv = ["llama-server" if serve else "llama-cli", "-m", str(bundle.primary), "-c", str(context), "-ngl", str(layers)]
    if bundle.mmproj:
        argv.extend(("--mmproj", str(bundle.mmproj)))
    if header.get("has_chat_template"):
        argv.append("--jinja")
    if serve:
        argv.extend(("--host", host, "--port", str(port)))
    elif prompt:
        argv.extend(("--prompt", prompt))
    return Launch(argv, context)


def prepare(config: Config, ident: str, hardware: HardwareProfile, context: int,
            *, serve: bool = False, prompt: str | None = None, host: str = "127.0.0.1", port: int = 8080) -> Launch:
    if context <= 0:
        raise ValueError("Context size must be positive")
    if not 1 <= port <= 65535:
        raise ValueError("Port must be between 1 and 65535")
    path, metadata = _model_path(config, ident)
    tag = metadata.get("ollama_model")
    if tag:
        if not isinstance(tag, str) or tag.startswith("-"):
            raise ValueError("Invalid Ollama model tag")
        argv = ["ollama", "serve"] if serve else ["ollama", "run", tag]
        if prompt and not serve:
            argv.append(prompt)
        return Launch(argv, context)
    if bundle := gguf.local_gguf(path):
        return _llama_launch(bundle, hardware, context, serve, prompt, host, port)
    if path.is_dir() and (path / "config.json").is_file() and hardware.accelerator == "apple_silicon":
        argv = ["mlx_lm.server" if serve else "mlx_lm.generate", "--model", str(path)]
        if not serve:
            argv.extend(("--prompt", prompt or "", "--max-kv-size", str(context)))
        return Launch(argv, context)
    raise ValueError("Supported launch targets are Ollama tags, GGUF files, and Apple Silicon MLX/HF bundles")


def export_ollama(config: Config, ident: str, name: str | None, *, dry_run: bool) -> None:
    path, _ = _model_path(config, ident)
    bundle = gguf.local_gguf(path)
    if not bundle:
        raise ValueError(f"{ident} is not a local GGUF model")
    tag = name or re.sub(r"[^a-z0-9._-]+", "-", path.stem.casefold()).strip(".-") or "local-gguf"
    if not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*(?:/[A-Za-z0-9_][A-Za-z0-9_.-]*)?(?::[A-Za-z0-9_][A-Za-z0-9_.-]*)?", tag):
        raise ValueError(f"Invalid Ollama model tag: {tag!r}")
    paths = [file.absolute().as_posix() for file in bundle.shards]
    if any(any(char in filename for char in '\r\n"') for filename in paths):
        raise ValueError("GGUF path contains characters unsupported by Ollama Modelfiles")
    # Ollama supports multiple FROM directives for split GGUF weights. A vision
    # projector is not a LoRA adapter and doesn't have a portable Modelfile directive.
    modelfile = "\n".join(f'FROM "{filename}"' if " " in filename else f"FROM {filename}" for filename in paths) + "\n"
    if bundle.mmproj:
        projector = str(bundle.mmproj.absolute()).replace("\n", " ").replace("\r", " ")
        modelfile += f"# Vision projector: {projector} (use llama.cpp for the linked projector)\n"
    if dry_run:
        launch = Launch(["ollama", "create", tag, "-f", "Modelfile"], 0)
        print(modelfile, end="")
        print(launch.command())
        return
    with tempfile.TemporaryDirectory(prefix="datahub-ollama-") as directory:
        file = Path(directory) / "Modelfile"
        file.write_text(modelfile, encoding="utf-8")
        Launch(["ollama", "create", tag, "-f", str(file)], 0).start()
