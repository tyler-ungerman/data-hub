import pytest

from datahub import evaluate_model
from datahub import hardware as hw
from datahub.scoring import ModelSpec, build_quant_plan, parse_parameters

GIB = 1024**3


def test_apple_wired_limit_and_override(monkeypatch):
    monkeypatch.setattr(hw.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(hw.platform, "machine", lambda: "arm64")
    values = {"hw.memsize": str(24 * GIB), "machdep.cpu.brand_string": "Apple M4 Pro", "iogpu.wired_limit_mb": "20480"}
    monkeypatch.setattr(hw, "_run", lambda *args: values.get(args[-1], ""))
    device = hw.detect_hardware()
    assert device.vram_gb == 20 and device.accelerator == "apple_silicon" and device.bandwidth_gb_s == 273
    assert hw.detect_hardware("512MiB").vram_gb == 0.5
    values["iogpu.wired_limit_mb"] = "0"
    assert hw.detect_hardware().vram_gb == 18


def test_linux_picks_largest_cuda_device(monkeypatch):
    monkeypatch.setattr(hw.platform, "system", lambda: "Linux")
    monkeypatch.setattr(hw, "_read", lambda path: "MemTotal: 33554432 kB" if path.endswith("meminfo") else "model name: Demo CPU")
    monkeypatch.setattr(hw, "_run", lambda *args: "GeForce RTX 3060, 12288\nGeForce RTX 4090, 24576")
    device = hw.detect_hardware()
    assert device.ram_gb == 32 and device.chip == "Demo CPU"
    assert device.vram_gb == 24 and device.accelerator == "cuda"
    assert device.bandwidth_gb_s == 1008


@pytest.mark.parametrize(("name", "total", "active"), [
    ("org/test-8x7B", 56, 14),
    ("org/test_30b-a3b_instruct", 30, 3),
    ("org/test-235B-A22B", 235, 22),
    ("org/test-25M", 0.025, 0.025),
])
def test_parameter_parsing(name, total, active):
    assert parse_parameters(name) == (round(total * 1e9), round(active * 1e9))


def test_evaluate_and_context():
    device = hw.HardwareProfile("Darwin", "arm64", "Apple M4", 8, 16, "apple_silicon", "", 8, 6.8, 120)
    fit = evaluate_model("demo-7B", device)
    assert fit.quant == "Q5_K_M" and 0 <= fit.score <= 100
    assert set(fit.dimensions) == {"fit", "speed", "quality", "context"}
    assert evaluate_model("demo-7B-Q4", device).quant == "Q4_K_M"
    assert evaluate_model("demo-25M", device, task="depth-estimation").tok_s is None
    spec = ModelSpec("demo-7B", 7_000_000_000)
    plan = build_quant_plan(spec, device)
    assert len(plan) == 7
    assert build_quant_plan(spec, device, 16384)[0].total_gb > plan[0].total_gb


def test_windows_ctypes_and_qword(monkeypatch):
    import ctypes
    from types import SimpleNamespace

    monkeypatch.setattr(hw.platform, "system", lambda: "Windows")
    monkeypatch.setattr(hw.platform, "machine", lambda: "AMD64")
    monkeypatch.setenv("PROCESSOR_IDENTIFIER", "Demo Windows CPU")

    def memory(pointer):
        status = ctypes.cast(pointer, ctypes.POINTER(hw.MemoryStatus)).contents
        assert status.length == ctypes.sizeof(hw.MemoryStatus)
        status.total_physical = 32 * GIB
        return 1

    monkeypatch.setattr(hw.ctypes, "windll", SimpleNamespace(
        kernel32=SimpleNamespace(GlobalMemoryStatusEx=memory)), raising=False)

    def command(*args):
        if args[0] == "powershell":
            assert "Win32_VideoController" in args[-1] and "qwMemorySize" in args[-1]
            return '{"name":"Intel Arc","pnp":"VEN_8086","bytes":17179869184,"adapter":4294967295}'
        assert args[0] == "nvidia-smi"
        return ""

    monkeypatch.setattr(hw, "_run", command)
    device = hw.detect_hardware()
    assert device.ram_gb == 32 and device.chip == "Demo Windows CPU"
    assert device.arch == "amd64" and device.accelerator == "directml"
    assert device.vram_gb == 16


@pytest.mark.parametrize(("vendor", "accelerator"), [("0x1002", "rocm"), ("0x8086", "xpu")])
def test_linux_drm(vendor, accelerator, tmp_path, monkeypatch):
    device = tmp_path / "card1" / "device"
    device.mkdir(parents=True)
    (device / "vendor").write_text(vendor)
    (device / "mem_info_vram_total").write_text(str(12 * GIB))
    (device / "product_name").write_text("Discrete GPU")
    monkeypatch.setattr(hw, "_run", lambda *args: "")
    assert hw._linux_gpus(32, tmp_path) == [(12, "Discrete GPU", accelerator)]
