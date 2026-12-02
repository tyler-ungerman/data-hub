"""Construct and run commands for locally indexed models."""

from __future__ import annotations

import json
import os
import shlex
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

from . import catalog
from .config import Config
from .hardware import GIB, HardwareProfile
from .scoring import ModelSpec, build_quant_plan, parse_parameters


@dataclass(frozen=True)
class Launch:
    argv: list[str]
    context: int

    def command(self) -> str:
        return subprocess.list2cmdline(self.argv) if os.name == "nt" else shlex.join(self.argv)

    def start(self) -> None:
        if not shutil.which(self.argv[0]):
            raise ValueError(f"Backend executable is unavailable: {self.argv[0]}\n{self.command()}")
        subprocess.run(self.argv, check=True)


def _gguf(path: Path) -> Path | None:
    if path.is_file():
        return path if path.suffix.lower() == ".gguf" else None
    files = sorted(path.glob("*.gguf"))
    if len(files) > 1:
        raise ValueError("The bundle has multiple GGUF files. Register the specific file you want to launch.")
    return files[0] if files else None


def prepare(config: Config, ident: str, hardware: HardwareProfile, context: int,
            *, serve: bool = False, prompt: str | None = None) -> Launch:
    if context <= 0:
        raise ValueError("Context size must be positive")
    with catalog.database(config) as conn:
        kind, row = catalog._resolve_item(conn, ident)
    if kind != "model" or row["status"] != "online":
        raise ValueError(f"{ident} is not an online model")
    path = catalog.item_path(config, row)
    if not path.exists():
        raise ValueError(f"Model path is unavailable: {path}")
    metadata = json.loads(row["schema_json"] or "{}")
    tag = metadata.get("ollama_model")
    if tag:
        if not isinstance(tag, str) or tag.startswith("-"):
            raise ValueError("Invalid Ollama model tag")
        argv = ["ollama", "serve"] if serve else ["ollama", "run", tag]
        if prompt and not serve:
            argv.append(prompt)
        return Launch(argv, context)
    if file := _gguf(path):
        size = file.stat().st_size / GIB
        available = hardware.comfortable_gb
        params, active = parse_parameters(file.stem)
        # Score the actual GGUF size. A Q4 suffix ensures build_quant_plan uses disk_bytes for that tier.
        spec = ModelSpec("local-model-Q4_K_M", params, active, disk_bytes=file.stat().st_size)
        while context > 512 and available:
            total = build_quant_plan(spec, hardware, context)[4].total_gb
            if total is None or total <= available:
                break
            context = max(512, context // 2)
        layers = 0
        if hardware.accelerator != "cpu" and size and available:
            if size * 1.15 <= available:
                layers = 999
            else:
                # A conservative partial offload when the exact architecture is unavailable.
                layers = int(32 * min(1.0, available / (size * 1.25)))
        argv = ["llama-server" if serve else "llama-cli", "--model", str(file),
                "--ctx-size", str(context), "-ngl", str(layers)]
        if prompt and not serve:
            argv.extend(("--prompt", prompt))
        return Launch(argv, context)
    if path.is_dir() and (path / "config.json").is_file() and hardware.accelerator == "apple_silicon":
        argv = ["mlx_lm.server" if serve else "mlx_lm.generate", "--model", str(path)]
        if not serve:
            argv.extend(("--prompt", prompt or "", "--max-kv-size", str(context)))
        return Launch(argv, context)
    raise ValueError("Supported launch targets are Ollama tags, GGUF files, and Apple Silicon MLX/HF bundles")
