"""Detect a local inference budget and estimate memory bandwidth."""

from __future__ import annotations

import math
import os
import platform
import re
import subprocess
from dataclasses import dataclass, replace
from pathlib import Path

GIB = 1024**3


@dataclass(frozen=True)
class HardwareProfile:
    os_name: str
    arch: str
    chip: str
    cpu_cores: int
    ram_gb: float
    accelerator: str
    gpu_name: str
    vram_gb: float
    comfortable_gb: float
    bandwidth_gb_s: float
    notes: str = ""


# Approximate peak GB/s by Apple chip family. Some bin variants differ.
APPLE_BANDWIDTH = {
    1: (68, 200, 400, 800),
    2: (100, 200, 400, 800),
    3: (100, 150, 350, 819),
    4: (120, 273, 546, 0),
    5: (153, 307, 614, 0),
}

# Representative published bandwidths. Unknown cards use a conservative estimate.
CUDA_BANDWIDTH = {
    "5090": 1792, "5080": 960, "5070": 672, "5060": 448,
    "4090": 1008, "4080": 717, "4070": 504, "4060": 272,
    "3090": 936, "3080": 760, "3070": 448, "3060": 360,
    "A100": 1935, "H100": 3000, "H200": 4800, "L40": 864,
}


def parse_memory(value: str) -> float:
    match = re.fullmatch(r"\s*(\d+(?:\.\d+)?|\.\d+)\s*([gmt])?(?:i?b)?\s*", value, re.IGNORECASE)
    if not match:
        raise ValueError("memory must be a positive size such as 8G or 512MiB")
    amount = float(match[1])
    amount *= {"m": 1 / 1024, "t": 1024}.get((match[2] or "g").lower(), 1)
    if not math.isfinite(amount) or amount <= 0:
        raise ValueError("memory must be finite and greater than zero")
    return amount


def _run(*command: str) -> str:
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=3, check=False)
        return result.stdout.strip() if result.returncode == 0 else ""
    except (OSError, subprocess.SubprocessError):
        return ""


def _read(path: str) -> str:
    try:
        return Path(path).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


def _number(text: str) -> int:
    match = re.search(r"\d+", text)
    return int(match[0]) if match else 0


def _apple_bandwidth(chip: str) -> float:
    match = re.search(r"\bM(\d+)\s*(Pro|Max|Ultra)?", chip, re.IGNORECASE)
    if not match:
        return 68
    tier = ("", "pro", "max", "ultra").index((match[2] or "").lower())
    return APPLE_BANDWIDTH.get(int(match[1]), APPLE_BANDWIDTH[4])[tier] or 800


def detect_hardware(memory: str | float | None = None) -> HardwareProfile:
    system = platform.system()
    arch = platform.machine().lower()
    cores = os.cpu_count() or 1
    chip = platform.processor() or arch
    ram = 0.0
    if system == "Darwin":
        ram = _number(_run("sysctl", "-n", "hw.memsize")) / GIB
        chip = _run("sysctl", "-n", "machdep.cpu.brand_string") or chip
    elif system == "Linux":
        mem = re.search(r"^MemTotal:\s+(\d+)", _read("/proc/meminfo"), re.MULTILINE)
        ram = int(mem[1]) / 1024**2 if mem else 0.0
        brand = re.search(r"^(?:model name|Hardware)\s*:\s*(.+)$", _read("/proc/cpuinfo"), re.MULTILINE)
        chip = brand[1] if brand else chip
    elif system == "Windows":
        ram_text = _run("wmic", "ComputerSystem", "get", "TotalPhysicalMemory")
        if not ram_text:
            ram_text = _run("powershell", "-NoProfile", "-Command",
                            "(Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory")
        ram = _number(ram_text) / GIB
        brand = _run("wmic", "cpu", "get", "Name")
        if not brand:
            brand = _run("powershell", "-NoProfile", "-Command",
                         "(Get-CimInstance Win32_Processor | Select-Object -First 1).Name")
        chip = next((line.strip() for line in brand.splitlines() if line.strip() not in ("", "Name")), chip)

    if not ram:
        try:
            ram = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") / GIB
        except (AttributeError, OSError, ValueError):
            pass

    if system == "Darwin" and arch in ("arm64", "aarch64"):
        wired = _number(_run("sysctl", "-n", "iogpu.wired_limit_mb"))
        budget = min(ram * 0.92, wired / 1024) if wired else ram * 0.75
        profile = HardwareProfile(system, arch, chip, cores, ram, "apple_silicon",
                                  f"{chip} GPU", budget, budget * 0.85,
                                  _apple_bandwidth(chip), "Unified memory")
    else:
        gpus = []
        for row in _run("nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits").splitlines():
            name, _, mib = row.rpartition(",")
            if mib.strip().isdigit() and int(mib) > 0:
                gpus.append((int(mib) / 1024, name.strip()))
        if gpus:
            budget, gpu = max(gpus)
            bandwidth = next((bw for name, bw in CUDA_BANDWIDTH.items() if name in gpu), 300)
            profile = HardwareProfile(system, arch, chip, cores, ram, "cuda", gpu, budget,
                                      budget * 0.85, bandwidth, "Largest single CUDA device")
        else:
            budget = max(0, ram * 0.60)
            profile = HardwareProfile(system, arch, chip, cores, ram, "cpu", "", budget,
                                      budget * 0.80, min(60, 12 + 2 * cores),
                                      "CPU-only inference")
    if memory is not None:
        budget = parse_memory(memory) if isinstance(memory, str) else float(memory)
        if not math.isfinite(budget) or budget <= 0:
            raise ValueError("memory must be finite and greater than zero")
        profile = replace(profile, vram_gb=budget, comfortable_gb=budget * 0.85,
                          notes=f"{profile.notes}. Simulated memory budget.")
    return profile
