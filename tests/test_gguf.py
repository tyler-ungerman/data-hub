import argparse
import asyncio
import io
import json
import struct
from dataclasses import replace
from typing import ClassVar
from urllib.parse import parse_qs, urlsplit

import pytest
from textual.widgets import Checkbox, Input, Select

from datahub import archive, catalog, discover, gguf, mcp_server, providers, runner
from datahub.cli import main
from datahub.config import Config
from datahub.hardware import GIB, HardwareProfile
from datahub.tui import DataHubApp, PullModal

HW = HardwareProfile("Darwin", "arm64", "Apple", 10, 24, "apple_silicon", "Apple", 20, 17, 200)


def gguf_file(path, *, endian="<", version=3, native_context=4096, minimum_size=0):
    def pack(fmt, *values):
        return struct.pack(endian + fmt, *values)

    def string(value):
        data = value.encode("utf-8")
        return pack("Q", len(data)) + data

    fields = {
        "general.architecture": (8, string("qwen2")),
        "general.name": (8, string("Tiny Qwen")),
        "general.file_type": (4, pack("I", 15)),
        "tokenizer.ggml.tokens": (9, pack("IQ", 8, 1024) + string("a") * 1024),
        "tokenizer.ggml.token_type": (9, pack("IQ", 5, 1024) + pack("i", 1) * 1024),
        "general.some_bool": (7, pack("?", True)),
        "general.some_f64": (12, pack("d", 3.14)),
        "qwen2.context_length": (4, pack("I", native_context)),
        "qwen2.block_count": (4, pack("I", 20)),
        "qwen2.embedding_length": (4, pack("I", 640)),
        "qwen2.attention.head_count": (4, pack("I", 20)),
        "qwen2.attention.head_count_kv": (4, pack("I", 4)),
        "tokenizer.chat_template": (8, string("{{ messages }}")),
    }
    data = b"GGUF" + pack("IQQ", version, 0, len(fields))
    data += b"".join(string(key) + pack("I", kind) + value for key, (kind, value) in fields.items())
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as stream:
        stream.write(data)
        if minimum_size > len(data):
            stream.truncate(minimum_size)
    return path


def model_info(file_sizes):
    return {"sha": "commit123", "siblings": [{"rfilename": name, "size": size} for name, size in file_sizes.items()]}


FILES = {
    "Model-BF16.gguf": 15 * GIB, "Model-F32.gguf": 29 * GIB,
    "Model-Q8_0.gguf": 8 * GIB, "Model-IQ4_XS.gguf": 4 * GIB,
    "Q4_K_M/Model-00002-of-00002.gguf": 3 * GIB,
    "Q4_K_M/Model-00001-of-00002.gguf": 2 * GIB,
    "Model-UD-Q4_K_XL.gguf": 5 * GIB,
    "Model-Q5_K_S-00002-of-00002.gguf": 4 * GIB,
    "mmproj-Q8_0.gguf": GIB // 4, "mmproj-F16.gguf": GIB // 2, "mmproj-BF16.gguf": GIB // 2,
    "README.md": 100,
}


@pytest.mark.parametrize(("memory", "expected"), [(8, "UD-Q4_K_XL"), (24, "BF16"), (64, "F32")])
def test_grouping_and_fit_for_multiple_hardware_profiles(memory, expected):
    hw = replace(HW, comfortable_gb=memory * 0.8, vram_gb=memory)
    result = gguf.resolve_gguf_bundles("org/Model-7B-GGUF", hw, 1024, info=model_info(FILES))
    assert result.select().quant == expected
    assert sum(entry.recommended for entry in result.bundles) == 1
    assert result.revision == "commit123"
    shard = result.select("q4_k_m")
    assert shard.primary_file == "Q4_K_M/Model-00001-of-00002.gguf"
    assert shard.shards[-1].endswith("00002-of-00002.gguf") and shard.size_bytes == 5 * GIB
    assert shard.fit.weights_gb == 5 and shard.fit.total_gb > 5.5
    assert [file.path for file in result.projectors] == ["mmproj-BF16.gguf", "mmproj-F16.gguf", "mmproj-Q8_0.gguf"]
    assert shard.mmproj == result.projectors[0]
    assert len(result.warnings) == 1 and "Q5_K_S" in result.warnings[0]
    with pytest.raises(ValueError, match="unavailable.*Available:"):
        result.select("bogus")


def test_unknown_sizes_and_no_fit_require_deliberate_choice():
    info = {"siblings": [{"rfilename": "model-Q2_K.gguf"}]}
    repo = gguf.resolve_gguf_bundles("org/model", HW, info=info)
    assert repo.bundles[0].fit.verdict == "UNKNOWN"
    with pytest.raises(ValueError, match="No GGUF quant fits"):
        repo.select()
    assert repo.select("q2_k").shards == ("model-Q2_K.gguf",)


@pytest.mark.parametrize(("version", "endian"), [(2, "<"), (3, "<"), (3, ">")])
def test_read_real_binary_header_with_skipped_arrays(tmp_path, version, endian):
    path = gguf_file(tmp_path / "model.gguf", endian=endian, version=version)
    assert gguf.read_gguf_metadata(path) == {
        "gguf_version": version, "tensor_count": 0, "metadata_kv": 13, "has_chat_template": True,
        "file_type": 15, "quant": "Q4_K_M", "architecture": "qwen2", "name": "Tiny Qwen",
        "context_length": 4096, "block_count": 20, "embedding_length": 640, "head_count": 20,
        "head_count_kv": 4,
    }


@pytest.mark.parametrize("data", [
    b"broken", b"GGUF\x03\x00", struct.pack("<4sIQQ", b"GGUF", 365, 0, 0),
    struct.pack("<4sIQQ", b"GGUF", 3, 0, 2**64 - 1),
    struct.pack("<4sIQQQ", b"GGUF", 3, 0, 1, 2**64 - 1),
])
def test_invalid_or_truncated_headers_fail_cleanly(tmp_path, data):
    path = tmp_path / "bad.gguf"
    path.write_bytes(data)
    with pytest.raises(ValueError, match="GGUF"):
        gguf.read_gguf_metadata(path)


@pytest.mark.parametrize("name", ["../model.gguf", "C:/bad.gguf", "sub/CON.gguf", "x\\model.gguf", "x/.cache/model.gguf"])
def test_unsafe_gguf_paths_are_rejected(name):
    with pytest.raises(ValueError, match="Invalid GGUF file path"):
        gguf.relative_file(name)


def test_pull_lists_without_download_then_materializes_only_selected_files(tmp_path, monkeypatch, capsys):
    import huggingface_hub

    names = ("Q4_K_M/model-00001-of-00002.gguf", "Q4_K_M/model-00002-of-00002.gguf",
             "model-Q8_0.gguf", "mmproj-BF16.gguf")
    sample = gguf_file(tmp_path / "reference.gguf").read_bytes()
    info = model_info({name: len(sample) for name in names})
    monkeypatch.setattr(providers, "hf_model_info", lambda repo, revision: info)
    downloads = []

    def download(*, repo_id, filename, revision, local_dir, **kwargs):
        assert repo_id == "owner/tiny-gguf" and revision == "commit123"
        downloads.append(filename)
        target = local_dir / filename
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(sample)
        return str(target)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", download)
    root = tmp_path / "data"
    main(["--data-root", str(root), "pull", "owner/tiny-gguf", "--list-quants", "--json"])
    listing = json.loads(capsys.readouterr().out)
    assert len(listing["bundles"]) == 2 and listing["projectors"][0]["path"] == names[3]
    assert not downloads and not root.exists()

    main(["--data-root", str(root), "pm", "owner/tiny-gguf:q4_k_m", "--notes", "test"])
    captured = capsys.readouterr()
    assert "Selected Q4_K_M" in captured.err
    assert downloads == [*names[:2], names[3]]
    target = root / "models/weights/tiny-q4_k_m"
    manifest = json.loads((target / gguf.MANIFEST).read_text(encoding="utf-8"))
    assert manifest["shards"] == list(names[:2]) and manifest["primary_file"] == names[0]
    assert manifest["mmproj_file"] == names[3]
    assert not any(path.is_symlink() for path in target.rglob("*"))
    config = Config(root)
    assert archive.verify(config, "weights/tiny-q4_k_m")[0]["status"] == "ok"

    downloads.clear()
    main(["--data-root", str(root), "pull-model", "owner/tiny-gguf", "--quant", "Q8_0", "--no-mmproj"])
    assert downloads == [names[2]]
    assert "Auto-selected" not in capsys.readouterr().err
    downloads.clear()
    main(["--data-root", str(root), "pull", "owner/tiny-gguf", "--name", "auto-demo", "--no-mmproj"])
    assert downloads == [names[2]] and "Auto-selected Q8_0" in capsys.readouterr().err
    with pytest.raises(SystemExit) as failure:
        main(["--data-root", str(root), "pull", "owner/tiny-gguf:Q3_K_M"])
    assert failure.value.code == 1 and "Available:" in capsys.readouterr().err


def test_http_download_resume(tmp_path, monkeypatch):
    file = tmp_path / "model.gguf"
    file.with_suffix(".gguf.part").write_bytes(b"GG")
    calls = []

    class Response(io.BytesIO):
        status = 206
        headers: ClassVar = {"Content-Range": "bytes 2-3/4"}

    def fetch(request, **kwargs):
        calls.append(request.get_header("Range"))
        return Response(b"UF")

    monkeypatch.setattr(providers, "urlopen", fetch)
    providers._resume_hf_file("https://huggingface.co/example", file, None, None)
    assert file.read_bytes() == b"GGUF" and calls == ["bytes=2-"]
    assert not file.with_suffix(".gguf.part").exists()


def test_catalog_discovers_one_model_and_mcp_returns_native_metadata(tmp_path):
    config = Config(tmp_path / "data")
    root = config.data_root / "models/weights/vision"
    a = gguf_file(root / "model-00001-of-00002.gguf")
    b = gguf_file(root / "model-00002-of-00002.gguf")
    projector = gguf_file(root / "vision-mmproj-F16.gguf")
    catalog.cmd_scan(argparse.Namespace(config=config, quiet=True, deps=False))
    models = catalog.list_items(config, kind="model")
    assert [item["id"] for item in models] == ["weights/vision"]
    payload = mcp_server._call(config, "datahub_info", {"id": "weights/vision"})
    schema = payload["schema"]
    assert schema["architecture"] == "qwen2" and schema["context_length"] == 4096
    assert schema["shards"] == [a.name, b.name] and schema["mmproj"] == projector.name
    assert schema["has_chat_template"] is True


def test_hf_discovery_ignores_zero_byte_snapshots(tmp_path):
    main = tmp_path / "models--org--empty/snapshots/main"
    main.mkdir(parents=True)
    (main / "empty.gguf").touch()
    repo = tmp_path / "models--org--model"
    old = gguf_file(repo / "snapshots/old/model.gguf")
    (repo / "snapshots/empty").mkdir()
    (repo / "refs").mkdir()
    (repo / "refs/main").write_text("empty", encoding="utf-8")
    entries = list(discover.discover(discover.Root(tmp_path, "hf_cache", "hf_cache", "model")))
    assert [(entry.id, entry.size, entry.path.name) for entry in entries] == [("org/model", old.stat().st_size, "old")]


@pytest.mark.parametrize("adapter", ["lmstudio", "llamacpp"])
def test_cached_split_gguf_discovery(tmp_path, adapter):
    root = tmp_path / "cache"
    path = root / "organization/model"
    first = gguf_file(path / "model-IQ4_XS-00001-of-00002.gguf")
    second = gguf_file(path / "model-IQ4_XS-00002-of-00002.gguf")
    projector = gguf_file(path / "mmproj-F16.gguf")
    entries = list(discover.discover(discover.Root(root, adapter, adapter, "model")))
    assert [entry.path for entry in entries] == [path]
    schema = catalog.inspect_model_schema(path)
    assert schema["shards"] == [first.name, second.name] and schema["mmproj"] == projector.name


def test_runner_uses_primary_shard_projector_context_and_partial_gpu(tmp_path):
    config = Config(tmp_path / "unused")
    model = gguf_file(tmp_path / "a with a space" / "Model-Q4_K_M-00001-of-00002.gguf", minimum_size=24 * 1024**2)
    shard = gguf_file(model.with_name("Model-Q4_K_M-00002-of-00002.gguf"), minimum_size=24 * 1024**2)
    projector = gguf_file(model.with_name("mmproj-F16.gguf"))
    tight = replace(HW, vram_gb=0.185, comfortable_gb=0.14)
    server = runner.prepare(config, str(shard), tight, 8192, serve=True, host="localhost", port=9000)
    assert server.argv[:5] == ["llama-server", "-m", str(model), "-c", "4096"]
    assert server.argv[-4:] == ["--host", "localhost", "--port", "9000"]
    assert server.argv[server.argv.index("--mmproj") + 1] == str(projector)
    assert 0 < int(server.argv[server.argv.index("-ngl") + 1]) < 20
    assert "--jinja" in server.argv
    client = runner.prepare(config, str(model.parent), HW, 1024, prompt="hi")
    assert client.argv[:7] == ["llama-cli", "-m", str(model), "-c", "1024", "-ngl", "21"]
    assert client.argv[-2:] == ["--prompt", "hi"]
    cpu = runner.prepare(config, str(model), replace(HW, accelerator="cpu"), 1024)
    assert cpu.argv[6] == "0"


@pytest.mark.parametrize(("platform", "hint"), [
    ("Darwin", "brew install llama.cpp"), ("Windows", "winget install ggml.llamacpp"), ("Linux", "docs/build.md"),
])
def test_missing_backend_has_command_and_install_hint(monkeypatch, platform, hint):
    monkeypatch.setattr(runner.platform, "system", lambda: platform)
    monkeypatch.setattr(runner.shutil, "which", lambda binary: None)
    with pytest.raises(ValueError) as failure:
        runner.Launch(["llama-server", "-m", "tiny.gguf"], 8192).start()
    assert "llama-server -m tiny.gguf" in str(failure.value) and hint in str(failure.value)


def test_export_ollama_dry_run(tmp_path, capsys):
    path = gguf_file(tmp_path / "some weights" / "model-Q4_K_M.gguf")
    gguf_file(path.with_name("mmproj-F16.gguf"))
    main(["--data-root", str(tmp_path / "catalog"), "export-ollama", str(path), "--name", "demo:q4", "--dry-run"])
    stdout = capsys.readouterr().out
    assert f'FROM "{path.as_posix()}"' in stdout
    assert "Vision projector" in stdout and "ollama create demo:q4 -f Modelfile" in stdout


def test_tui_gguf_modal_populates_selection_and_preserves_edited_folder(tmp_path, monkeypatch):
    monkeypatch.setattr(providers, "search", lambda *args, **kwargs: providers.SearchPage([], None))
    result = gguf.resolve_gguf_bundles("owner/model-7B-GGUF", HW, 8192, info=model_info(FILES))
    monkeypatch.setattr(gguf, "resolve_gguf_bundles", lambda *args: result)

    async def check():
        config = Config(tmp_path)
        app = DataHubApp(config=config)
        async with app.run_test(size=(125, 45)) as pilot:
            assert not app.query_one("#m-fits", Checkbox).value
            assert app.query_one("#m-usecase", Select).value == ""
            modal = PullModal("models", providers.SearchItem("hf", "owner/model-7B-GGUF"), config, HW)
            app.push_screen(modal)
            await pilot.pause()
            picker = modal.query_one("#modal-quant", Select)
            for _ in range(50):
                if not picker.disabled:
                    break
                await pilot.pause(0.02)
            assert not picker.disabled and picker.value == result.select().primary_file
            projector = modal.query_one("#modal-mmproj", Checkbox)
            assert projector.display and projector.value and "mmproj-BF16.gguf" in str(projector.label)
            folder = modal.query_one("#modal-name", Input)
            assert folder.value == providers.gguf_folder(modal.item, result.select())
            picker.value = result.select("Q4_K_M").primary_file
            await pilot.pause()
            assert folder.value.endswith("-q4_k_m")
            folder.value = "my-local-weights"
            picker.value = result.select("IQ4_XS").primary_file
            await pilot.pause()
            assert folder.value == "my-local-weights"

    asyncio.run(check())


def test_unscored_onnx_appears_in_keyword_and_exact_hf_search(monkeypatch):
    seen_queries = []

    def reply(url, token):
        seen_queries.append(parse_qs(urlsplit(url).query)["search"][0])
        return [{"id": "commaai/openpilot_driving_models", "tags": ["onnx"]}], ""

    monkeypatch.setattr(providers, "_json", reply)
    for query in ("openpilot", "https://huggingface.co/commaai/openpilot_driving_models/tree/main"):
        options = providers.SearchOptions(query=query)
        page = providers.search("models", options, HW)
        assert page.items[0].fit.verdict == "UNKNOWN"
        assert page.items[0].fit.quant == "—"
        assert not providers.search("models", replace(options, fits=True), HW).items
    assert seen_queries == ["openpilot", "openpilot", "commaai/openpilot_driving_models", "commaai/openpilot_driving_models"]
