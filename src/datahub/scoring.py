"""Estimate inference memory, throughput, and fit across seven quantization tiers."""

from __future__ import annotations

import re
from dataclasses import dataclass

from .hardware import GIB, HardwareProfile

# Bytes include typical block scale and mixed-precision overhead.
QUANT_LADDER = (
    ("FP16/BF16", 2.0, 100),
    ("Q8_0", 1.063, 99),
    ("Q6_K", 0.82, 98),
    ("Q5_K_M", 0.70, 96),
    ("Q4_K_M", 0.60, 93),
    ("Q3_K_M", 0.49, 87),
    ("Q2_K", 0.39, 78),
)
ENCODER_TASKS = {
    "depth-estimation", "object-detection", "image-segmentation",
    "zero-shot-image-classification", "image-feature-extraction", "feature-extraction",
    "sentence-similarity", "text-ranking", "token-classification", "text-classification",
    "image-classification", "audio-classification", "tabular-classification",
}
FITS = {"FAST", "GOOD", "OK(CPU)"}
_AMOUNT = r"(\d+(?:\.\d+)?)([bBmM])"


@dataclass(frozen=True)
class ModelSpec:
    id: str
    params: int | None
    active_params: int | None = None
    task: str = ""
    tags: tuple[str, ...] = ()
    disk_bytes: int | None = None
    quantization: str = ""


@dataclass(frozen=True)
class QuantTier:
    quant: str
    weights_gb: float | None
    total_gb: float | None
    tok_s: float | None
    quality: int
    verdict: str
    dimensions: dict[str, int]
    score: int


def _count(amount: str, suffix: str) -> int:
    return round(float(amount) * (1e9 if suffix.lower() == "b" else 1e6))


def parse_parameters(repo_id: str, safetensors: dict | None = None) -> tuple[int | None, int | None]:
    name = repo_id.rsplit("/", 1)[-1]
    explicit = re.search(rf"(?<![A-Za-z0-9.]){_AMOUNT}[-_]A{_AMOUNT}(?![A-Za-z0-9])", name, re.IGNORECASE)
    experts = re.search(rf"(?<![A-Za-z0-9.])(\d+)x{_AMOUNT}(?![A-Za-z0-9])", name, re.IGNORECASE)
    standard = re.search(rf"(?<![A-Za-z0-9.]){_AMOUNT}(?![A-Za-z0-9])", name)
    total = active = None
    if explicit:
        total, active = _count(*explicit.groups()[:2]), _count(*explicit.groups()[2:])
    elif experts:
        per_expert = _count(*experts.groups()[1:])
        total, active = int(experts[1]) * per_expert, min(2, int(experts[1])) * per_expert
    elif standard:
        total = _count(*standard.groups())

    metadata = safetensors or {}
    measured = metadata.get("total")
    if not measured:
        measured = sum(v for v in (metadata.get("parameters") or {}).values()
                       if isinstance(v, int) and v > 0)
    if isinstance(measured, int) and measured > 0:
        total = measured
    active_metadata = metadata.get("active") or metadata.get("active_parameters")
    if isinstance(active_metadata, int) and active_metadata > 0:
        active = active_metadata
    return total or None, min(active, total) if active and total else total


def fixed_quant(repo_id: str) -> str | None:
    name = repo_id.rsplit("/", 1)[-1]
    match = re.search(
        r"(?<![a-z0-9])(?:i?q([2-8])(?:_[a-z0-9]+)*|([2-8])[-_ ]?bits?|(?:b|f)p?16|float16)(?![a-z0-9])",
        name, re.IGNORECASE,
    )
    if not match:
        return None
    bits = match[1] or match[2]
    if not bits:
        return QUANT_LADDER[0][0]
    return {"8": "Q8_0", "7": "Q8_0", "6": "Q6_K", "5": "Q5_K_M",
            "4": "Q4_K_M", "3": "Q3_K_M", "2": "Q2_K"}[bits]


def _tier(spec: ModelSpec, hw: HardwareProfile, max_context: int, quant: tuple,
          *, fixed: bool = False, extra_bytes: int = 0, kv_bytes: int | None = None) -> QuantTier:
    label, bytes_per_param, quality = quant
    if not spec.params and not (fixed and spec.disk_bytes):
        return QuantTier(label, None, None, None, quality, "UNKNOWN",
                         {"fit": 0, "speed": 0, "quality": quality, "context": 0}, 0)
    weights = (spec.disk_bytes if fixed and spec.disk_bytes else spec.params * bytes_per_param) / GIB
    encoder = spec.task in ENCODER_TASKS
    # Estimate a GQA KV cache from active model scale. Architecture-specific caches vary.
    active = spec.active_params or spec.params
    scale = ((active or 1e9) / 7e9) ** 0.5
    kv_per_token_gb = 0 if encoder else 128 * 1024 / GIB * max(0.1, scale)
    if not encoder and kv_bytes:
        kv_per_token_gb = kv_bytes / GIB
    overhead = max(0.12, weights * (0.30 if encoder else 0.12)) + extra_bytes / GIB
    total = weights + overhead + max_context * kv_per_token_gb
    comfortable = hw.comfortable_gb or hw.vram_gb
    active_fraction = active / spec.params if active and spec.params else 1
    efficiency = {"apple_silicon": 0.62, "cuda": 0.52, "cpu": 0.36}.get(hw.accelerator, 0.36)
    speed = None
    if not encoder:
        speed = hw.bandwidth_gb_s * efficiency / max(weights * GIB / 1e9 * active_fraction, 0.01)
    apple_only = any(tag.lower() in {"mlx", "coreml", "core-ml"} for tag in spec.tags)
    apple_only |= bool(re.search(r"(?:^|[/_-])(?:mlx|coreml)(?:$|[/_-])", spec.id, re.IGNORECASE))
    if apple_only and hw.accelerator != "apple_silicon":
        verdict = "MAC-ONLY"
    elif not (hw.vram_gb or comfortable):
        verdict = "UNKNOWN"
    elif total > (hw.vram_gb or comfortable):
        verdict = "TOO-BIG"
    elif hw.accelerator == "cpu":
        verdict = "OK(CPU)" if total <= comfortable and (encoder or speed >= 8) else "SLOW(CPU)"
    elif total > comfortable:
        verdict = "TIGHT"
    else:
        verdict = "FAST" if (speed is not None and speed >= 30) or (encoder and total <= comfortable * 0.5) else "GOOD"

    def points(value: float) -> int:
        return round(max(0, min(100, value)))

    fit = points(115 - 55 * total / comfortable) if comfortable else 0
    speed_points = points(speed / 45 * 100) if speed is not None else fit
    context = 100 if encoder else points(
        (comfortable - weights - overhead) / (kv_per_token_gb * max_context) * 70
    )
    dimensions = {"fit": fit, "speed": speed_points, "quality": quality, "context": context}
    score = round(fit * 0.40 + speed_points * 0.25 + quality * 0.25 + context * 0.10)
    if verdict in {"TOO-BIG", "MAC-ONLY", "UNKNOWN"}:
        score = min(score, 35) if verdict == "TOO-BIG" else 0
    return QuantTier(label, round(weights, 3), round(total, 3),
                     round(speed, 1) if speed is not None else None, quality, verdict, dimensions, score)


def score_exact_weights(spec: ModelSpec, hw: HardwareProfile, max_context: int, *,
                        quality: int, extra_bytes: int = 0, kv_bytes: int | None = None) -> QuantTier:
    """Score a concrete artifact using measured weights and optional KV geometry."""
    if max_context <= 0:
        raise ValueError("max_context must be greater than zero")
    quant = spec.quantization or "UNKNOWN"
    if not spec.disk_bytes:
        return QuantTier(quant, None, None, None, quality, "UNKNOWN",
                         {"fit": 0, "speed": 0, "quality": quality, "context": 0}, 0)
    return _tier(spec, hw, max_context, (quant, 0, quality), fixed=True, extra_bytes=extra_bytes, kv_bytes=kv_bytes)


def build_quant_plan(spec: ModelSpec, hw: HardwareProfile, max_context: int = 8192) -> list[QuantTier]:
    if max_context <= 0:
        raise ValueError("max_context must be greater than zero")
    fixed = fixed_quant(spec.id) or fixed_quant(spec.quantization)
    return [_tier(spec, hw, max_context, tier, fixed=tier[0] == fixed)
            for tier in QUANT_LADDER]


def score_model(spec: ModelSpec, hw: HardwareProfile, max_context: int = 8192) -> QuantTier:
    plan = build_quant_plan(spec, hw, max_context)
    fixed = fixed_quant(spec.id) or fixed_quant(spec.quantization)
    if fixed:
        return next(tier for tier in plan if tier.quant == fixed)
    if spec.task in ENCODER_TASKS:
        return plan[0]
    return next((tier for tier in plan if tier.total_gb is not None
                 and tier.total_gb <= (hw.comfortable_gb or hw.vram_gb)), plan[-1] if spec.params else plan[0])


def fmt_params(params: int | None) -> str:
    if not params:
        return "—"
    return f"{params / 1e9:.2f}B" if params >= 1e9 else f"{params / 1e6:.1f}M"
