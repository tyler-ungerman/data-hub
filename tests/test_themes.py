import asyncio
import json
import tomllib

import pytest
from textual.widgets import Checkbox, DataTable, Input, Select, Static

from datahub import catalog, mcp_install, providers
from datahub.config import Config, config_path, resolve_config
from datahub.hardware import HardwareProfile
from datahub.themes import PALETTES
from datahub.tui import DataHubApp, HelpModal


@pytest.fixture
def home(tmp_path, monkeypatch):
    folder = tmp_path / "home"
    folder.mkdir()
    xdg = folder / ".config"
    for key in ("HOME", "USERPROFILE"):
        monkeypatch.setenv(key, str(folder))
    for key in ("APPDATA", "XDG_CONFIG_HOME"):
        monkeypatch.setenv(key, str(xdg))
    monkeypatch.setenv("XDG_CACHE_HOME", str(folder / ".cache"))
    monkeypatch.setenv("LOCALAPPDATA", str(folder / "AppData" / "Local"))
    for key in ("DATA_ROOT", "PROJECTS_ROOT", "HF_HOME", "HF_HUB_CACHE", "OLLAMA_MODELS", "TORCH_HOME",
                "LMSTUDIO_MODELS", "LLAMA_CACHE", "KAGGLEHUB_CACHE"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(providers, "search", lambda *args, **kwargs: providers.SearchPage([], None))
    # Windows PowerShell can create its own AppData files during a hardware probe.
    hardware = HardwareProfile("Test", "arm64", "Apple M4 Pro", 12, 24, "apple_silicon", "Apple", 20, 17, 273)
    monkeypatch.setattr("datahub.tui.detect_hardware", lambda memory: hardware)
    return folder


def test_themes_persist_and_setup_edits_only_preferences(home, monkeypatch):
    path = config_path()
    path.parent.mkdir(parents=True)
    path.write_text('# Keep my preferences\n[remotes.work]\ntype = "ssh"\n', encoding="utf-8")
    statuses = [mcp_install.Result("codex", True, True, "user", "fake.toml"),
                mcp_install.Result("cursor", True, False, "user", "fake.json")]
    monkeypatch.setattr(mcp_install, "user_client_status", lambda: statuses)
    calls = []
    monkeypatch.setattr(mcp_install, "install_detected", lambda **kwargs: calls.append(kwargs) or statuses)
    monkeypatch.setattr(mcp_install, "copy_text", lambda text: calls.append(text))

    async def exercise():
        app = DataHubApp(config=resolve_config())
        async with app.run_test(size=(143, 55)) as pilot:
            await app.workers.wait_for_complete()
            assert app.theme == "monochrome"
            await pilot.press("4")
            chooser = app.query_one("#setup-theme", Select)
            for theme, palette in PALETTES.items():
                chooser.value = theme
                await pilot.pause()
                assert app.theme == theme
                assert app.screen.styles.background.hex.lower() == palette.background
                assert resolve_config().theme == theme
            app.query_one("#setup-cache-ollama", Checkbox).value = False
            await pilot.pause()
            assert not resolve_config().discovery["ollama"]
            field = app.query_one("#setup-path-value", Input)
            field.value = str(home / "some new path")
            field.focus()
            await pilot.press("enter")
            assert resolve_config().dataset_roots == (home / "some new path",)
            assert not (home / "some new path").exists()
            assert "Codex" in str(app.query_one("#setup-clients", Static).render())
            assert "MCP: 1 agent" in str(app.query_one("#telemetry-status", Static).render())
            assert calls == []
            await pilot.click("#setup-wire")
            await app.workers.wait_for_complete()
            assert len(calls) == 1
            await pilot.click("#setup-copy-mcp")
            await app.workers.wait_for_complete()
            assert json.loads(calls[-1])["mcpServers"]["datahub"]

    asyncio.run(exercise())
    raw = path.read_text(encoding="utf-8")
    assert "# Keep my preferences" in raw and tomllib.loads(raw)["remotes"]["work"] == {"type": "ssh"}
    assert not (home / "data").exists()


@pytest.mark.parametrize("has_cache", [False, True])
def test_first_launch_reads_existing_cache_without_creating_user_files(home, monkeypatch, has_cache):
    cache = home / ".cache/huggingface/hub/datasets--owner--events/snapshots/abc"
    if has_cache:
        cache.mkdir(parents=True)
        (cache / "data.csv").write_text("a\n1\n", encoding="utf-8")
    monkeypatch.setattr(mcp_install, "user_client_status", list)

    async def exercise():
        app = DataHubApp(config=resolve_config())
        async with app.run_test(size=(115, 38)) as pilot:
            await app.workers.wait_for_complete()
            await pilot.press("3")
            assert app.query_one("#l-table", DataTable).row_count == int(has_cache)
            if has_cache:
                assert "owner/events" in str(app.query_one("#l-inspector", Static).render())
            assert app._catalog_config.db_path.exists()

    asyncio.run(exercise())
    assert list(home.iterdir()) == ([home / ".cache"] if has_cache else [])
    if has_cache:
        assert (cache / "data.csv").read_text(encoding="utf-8") == "a\n1\n"


def test_help_and_copy_commands(home, monkeypatch):
    from datahub.tui import dataset_loader

    config = Config(home / "data")
    csv = home / "my events.tsv"
    csv.write_text("a\n1\n", encoding="utf-8")
    import argparse

    catalog.cmd_register(argparse.Namespace(config=config, path=csv, id="events", tags="", notes="", type="dataset"))
    monkeypatch.setattr(mcp_install, "user_client_status", list)
    monkeypatch.setattr(providers, "search", lambda kind, *args, **kwargs: providers.SearchPage(
        [providers.SearchItem("hf", "owner/events", stats_resolved=True)] if kind == "datasets" else [], None))
    copied = []
    monkeypatch.setattr(mcp_install, "copy_text", copied.append)

    async def exercise():
        app = DataHubApp(config=config)
        async with app.run_test(size=(130, 42)) as pilot:
            await app.workers.wait_for_complete()
            await pilot.press("question_mark")
            assert isinstance(app.screen, HelpModal)
            await pilot.press("escape", "3", "y")
            await app.workers.wait_for_complete()
            assert copied[-1] == dataset_loader(csv)
            compile(copied[-1], "<clipboard>", "exec")
            assert "read_csv" in copied[-1] and "sep=" in copied[-1]
            await pilot.press("2")
            await app.workers.wait_for_complete()
            await pilot.press("y")
            await app.workers.wait_for_complete()
            assert copied[-1] == "dhub pull-dataset owner/events --category datasets"

    asyncio.run(exercise())
