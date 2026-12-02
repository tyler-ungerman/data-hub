import asyncio
import io
from urllib.error import HTTPError
from urllib.parse import parse_qs, urlsplit

import pytest
from textual.widgets import DataTable, Select, Static

from datahub import discover, mcp_install, providers
from datahub.config import Config
from datahub.tui import DataHubApp


@pytest.fixture(autouse=True)
def isolate_local_integrations(monkeypatch):
    monkeypatch.setattr(discover, "cache_roots", lambda *args, **kwargs: [])
    monkeypatch.setattr(mcp_install, "user_client_status", list)


def test_ollama_tui_fetches_next_page_and_surfaces_http_errors(tmp_path, monkeypatch):
    requests = []

    def response(request, *, timeout):
        page = parse_qs(urlsplit(request.full_url).query)["p"][0]
        requests.append(page)
        if page == "2":
            return io.BytesIO(b'<a href="/library/second"><h2>Second</h2></a>'
                              b'<li hx-get="/search?page=3" hx-trigger="revealed"></li>')
        if page == "3":
            raise HTTPError(request.full_url, 503, "Unavailable", {}, None)
        cards = "".join(
            f'<a href="/library/demo-{index}"><h2>Model {index}</h2></a>'
            for index in range(60)
        )
        return io.BytesIO((cards + '<li hx-get="/search?page=2" hx-trigger="revealed"></li>').encode())

    original = providers.search

    def paged_search(kind, options, *args, **kwargs):
        if options.source != "ollama":
            return providers.SearchPage([], None)
        return original(kind, options, *args, **kwargs)

    monkeypatch.setattr(providers, "search", paged_search)
    monkeypatch.setattr(providers, "urlopen", response)
    monkeypatch.delenv("OLLAMADB_API_KEY", raising=False)

    async def exercise():
        app = DataHubApp(config=Config(tmp_path / "data"))
        async with app.run_test(size=(120, 35)) as pilot:
            app.query_one("#m-source", Select).value = "ollama"
            app.query_one("#m-fits").value = False
            await pilot.pause(0.55)
            await app.workers.wait_for_complete()
            table = app.query_one("#m-table", DataTable)
            assert table.row_count == 60
            table.move_cursor(row=52)
            await pilot.pause()
            await app.workers.wait_for_complete()
            assert table.row_count == 61 and requests == ["1", "2"]
            table.focus()
            await pilot.press("m")
            await pilot.pause()
            await app.workers.wait_for_complete()
            status = app.query_one("#status-bar", Static)
            assert "HTTP Error 503" in str(status.render())
            assert requests == ["1", "2", "3"]

    asyncio.run(exercise())


def test_keyboard_search_selection_and_pull_progress(tmp_path, monkeypatch):
    from pathlib import Path
    from threading import Event

    from textual.widgets import Input, ProgressBar

    from datahub.progress import PullProgress
    from datahub.tui import PullModal

    dataset_ids = ("demo/one", "demo/two", "demo/three")
    started, finish = Event(), Event()
    requested = []

    def search(kind, options, *args, **kwargs):
        items = [providers.SearchItem("hf", ident) for ident in dataset_ids] if kind == "datasets" else []
        return providers.SearchPage(items, None)

    def pull(kind, item, name, *, progress, **kwargs):
        requested.append((kind, item.id, name, kwargs["category"]))
        progress(PullProgress("weights.safetensors", 1024, 4096, "B", 2))
        started.set()
        if not finish.wait(5):
            raise OSError("Test did not finish transfer")
        progress(PullProgress("Indexing local catalog", stage="indexing"))
        return Path(tmp_path / name)

    monkeypatch.setattr(providers, "search", search)
    monkeypatch.setattr(providers, "pull", pull)

    async def exercise():
        app = DataHubApp(config=Config(tmp_path / "data"))
        async with app.run_test(size=(120, 38)) as pilot:
            try:
                await pilot.press("2", "/", "q", "enter")
                await app.workers.wait_for_complete()
                table = app.query_one("#d-table", DataTable)
                assert table.has_focus
                await pilot.press("down", "down", "up", "enter")
                await pilot.pause()
                modal = app.screen
                assert isinstance(modal, PullModal)
                assert modal.item.id == dataset_ids[1]
                category = modal.query_one(Select)
                old_category = category.value
                assert category.has_focus
                await pilot.press("enter", "down", "enter")
                await pilot.pause()
                assert category.value != old_category
                await pilot.press("tab")
                assert isinstance(modal.focused, Input)
                await pilot.press("enter")
                assert await asyncio.to_thread(started.wait, 3)
                await pilot.pause()
                bar = app.query_one("#pull-progress-bar", ProgressBar)
                assert bar.total == 4096 and bar.progress == 1024
                text = str(app.query_one("#pull-progress-text", Static).render())
                assert "512.0 B/s" in text and "ETA 0:06" in text
                assert requested == [("datasets", "demo/two", "two", category.value)]
                finish.set()
                await app.workers.wait_for_complete()
                await pilot.pause()
                assert not app.query_one("#pull-progress").display
                assert "Downloaded and indexed" in str(app.query_one("#status-bar", Static).render())
            finally:
                finish.set()

    asyncio.run(exercise())


def test_dataset_sizes_enrich_after_page_and_local_preview(tmp_path, monkeypatch):
    from argparse import Namespace
    from threading import Event

    from datahub import catalog, preview
    from datahub.tui import PreviewModal

    config = Config(tmp_path / "home")
    file = tmp_path / "train.csv"
    file.write_text("label,x\na,1\nb,\nc,3\n", encoding="utf-8")
    catalog.cmd_register(Namespace(config=config, path=file, id="previewable", type="dataset", notes="", tags=""))
    monkeypatch.setattr(preview, "_duckdb", lambda: None)
    fetch_started, release = Event(), Event()
    monkeypatch.setattr(providers, "_DATASET_STATS", {})

    def fake_search(kind, *args, **kwargs):
        return providers.SearchPage([providers.SearchItem("hf", "test/future", rows_bucket="10K–100K")]
                                    if kind == "datasets" else [], None)

    def stats(ident):
        fetch_started.set()
        if not release.wait(5):
            return providers.DatasetStats()
        return providers.DatasetStats(1024, 187213)

    monkeypatch.setattr(providers, "search", fake_search)
    monkeypatch.setattr(providers, "fetch_hf_dataset_stats", stats)

    async def exercise():
        app = DataHubApp(config=config)
        async with app.run_test(size=(120, 35)) as pilot:
            try:
                await pilot.press("2")
                assert await asyncio.to_thread(fetch_started.wait, 3)
                table = app.query_one("#d-table", DataTable)
                assert str(table.get_cell("hf:test/future", "size")) == "-"
                release.set()
                await app.workers.wait_for_complete()
                assert str(table.get_cell("hf:test/future", "size")) == "1.0 KB"
                assert str(table.get_cell("hf:test/future", "scale")) == "187.2K rows"
                assert "187.2K rows" in str(app.query_one("#d-inspector", Static).render())
                await pilot.press("3", "enter")
                await pilot.pause()
                await app.workers.wait_for_complete()
                assert isinstance(app.screen, PreviewModal)
                assert app.screen.query_one("#preview-table", DataTable).row_count == 3
                assert "33.3% null" in str(app.screen.query_one("#preview-summary", Static).render())
            finally:
                release.set()

    asyncio.run(exercise())


def test_footer_scopes_model_actions_and_guides_comparison(tmp_path, monkeypatch):
    from textual.widgets import Footer

    from datahub.scoring import ModelSpec, score_model
    from datahub.tui import CompareModal, PlanModal

    def search(kind, options, hardware, context, **kwargs):
        if kind == "datasets":
            return providers.SearchPage([], None)
        specs = [ModelSpec("test/first", 1_000_000_000), ModelSpec("test/second", 2_000_000_000)]
        return providers.SearchPage([
            providers.SearchItem("hf", spec.id, model=spec, fit=score_model(spec, hardware, context))
            for spec in specs
        ], None)

    monkeypatch.setattr(providers, "search", search)

    async def exercise():
        app = DataHubApp(config=Config(tmp_path / "data"))
        async with app.run_test(size=(140, 38)) as pilot:
            await app.workers.wait_for_complete()
            await pilot.pause()

            def footer_keys():
                return {widget.key: widget for widget in app.query_one(Footer).query("FooterKey")}

            assert {"c", "v", "x", "p"} <= footer_keys().keys()
            assert "m" not in footer_keys()
            await pilot.press("v")
            assert "Mark at least two models" in str(app.query_one("#status-bar", Static).render())
            await pilot.press("c", "down", "c")
            assert len(app.marked) == 2

            await pilot.click("#--content-tab-tab-datasets")
            await app.workers.wait_for_complete()
            await pilot.pause()
            assert {"c", "v", "x"}.isdisjoint(footer_keys())
            assert "p" in footer_keys() and "m" not in footer_keys()
            await pilot.press("v", "x", "c")
            assert len(app.screen_stack) == 1 and len(app.marked) == 2

            await pilot.press("3")
            await pilot.pause()
            assert {"c", "v", "x", "p", "m"}.isdisjoint(footer_keys())
            await pilot.press("1")
            await pilot.pause()
            assert {"c", "v", "x"} <= footer_keys().keys()
            await pilot.click(footer_keys()["v"])
            assert isinstance(app.screen, CompareModal)
            assert len(app.screen.query_one(DataTable).columns) == 3
            await pilot.press("escape")
            await pilot.pause()
            await pilot.click(footer_keys()["x"])
            assert isinstance(app.screen, PlanModal)

    asyncio.run(exercise())


def test_arrow_keys_switch_tabs_and_preserve_editing(tmp_path, monkeypatch):
    from textual.widgets import Input, TabbedContent

    from datahub.tui import PreviewModal

    monkeypatch.setattr(providers, "search", lambda *args, **kwargs: providers.SearchPage([], None))

    async def exercise():
        config = Config(tmp_path / "data")
        app = DataHubApp(config=config)
        async with app.run_test(size=(120, 35)) as pilot:
            tabs = app.query_one(TabbedContent)
            for key, tab, control in (
                ("left", "tab-models", "#m-table"),
                ("right", "tab-datasets", "#d-table"),
                ("right", "tab-local", "#l-table"),
                ("right", "tab-setup", "#setup-theme"),
                ("left", "tab-local", "#l-table"),
                ("left", "tab-datasets", "#d-table"),
                ("left", "tab-models", "#m-table"),
            ):
                await pilot.press(key)
                assert tabs.active == tab
                assert app.query_one(control).has_focus

            await pilot.press("/", "a", "b", "left", "z", "right")
            query = app.query_one("#m-query", Input)
            assert tabs.active == "tab-models"
            assert query.value == "azb" and query.cursor_position == 3
            await pilot.press("escape", "right")
            assert tabs.active == "tab-datasets"

            dataset_table = app.query_one("#d-table", DataTable)
            dataset_table.add_row("x" * 200, "source", "scale", "-", "-", "-")
            await pilot.pause()
            await pilot.press("shift+right")
            await pilot.pause(0.35)
            assert tabs.active == "tab-datasets" and dataset_table.scroll_x > 0

            app.push_screen(PreviewModal(config, "missing"))
            await pilot.pause()
            await pilot.press("left", "right")
            assert isinstance(app.screen, PreviewModal)
            assert tabs.active == "tab-datasets"

    asyncio.run(exercise())


@pytest.mark.parametrize("kind", ["models", "datasets"])
def test_initial_viewport_chains_pages_and_scroll_loads_more(tmp_path, monkeypatch, kind):
    from datahub.scoring import ModelSpec, score_model

    requests = []

    def search(result_kind, options, hw, context, *, cursor=None, page_size=0):
        if result_kind != kind:
            return providers.SearchPage([], None)
        page = int(cursor or 0)
        requests.append((page, page_size))
        first = 20 * page
        if kind == "models":
            specs = [ModelSpec(f"test/model-{number:03d}", 3_000_000_000) for number in range(first, first + 20)]
            items = [providers.SearchItem("hf", spec.id, model=spec, fit=score_model(spec, hw, context)) for spec in specs]
        else:
            items = [providers.SearchItem("hf", f"test/dataset-{number:03d}", stats_resolved=True)
                     for number in range(first, first + 20)]
        return providers.SearchPage(items, str(page + 1) if page < 3 else None)

    monkeypatch.setattr(providers, "search", search)

    async def exercise():
        app = DataHubApp(config=Config(tmp_path))
        async with app.run_test(size=(125, 35)) as pilot:
            if kind == "datasets":
                await pilot.press("2")
            await app.workers.wait_for_complete()
            await pilot.pause()
            prefix = "m" if kind == "models" else "d"
            table = app.query_one(f"#{prefix}-table", DataTable)
            assert table.row_count == 60 and requests == [(0, 60), (1, 60), (2, 60)]
            assert not app.query(f"#{prefix}-more-btn")
            assert table.region.bottom == table.parent.region.bottom == app.query_one("#status-line").region.y
            original_row = table.cursor_row
            table.scroll_end(animate=False)
            await pilot.pause()
            await app.workers.wait_for_complete()
            assert table.cursor_row == original_row
            assert table.row_count == 80 and requests[-1] == (3, 60)

    asyncio.run(exercise())


def test_quick_filters_and_plain_language_inspector(tmp_path, monkeypatch):
    from datahub.scoring import ModelSpec, QuantTier

    seen = []
    fit = QuantTier("Q4_K_M", 6, 9.0, 38.0, 93, "FAST", {}, 87)

    def search(kind, options, *args, **kwargs):
        seen.append((kind, options))
        if kind == "models":
            spec = ModelSpec("test/model-7B", 7_000_000_000)
            result = providers.SearchItem("hf", spec.id, model=spec, fit=fit)
        else:
            result = providers.SearchItem("hf", "test/data", disk_bytes=147_954_176, num_rows=284807, columns=31,
                                          rows_bucket="284.8K rows", license="mit", stats_resolved=True)
        return providers.SearchPage([result], None)

    monkeypatch.setattr(providers, "search", search)

    async def exercise():
        app = DataHubApp(memory="24G", config=Config(tmp_path))
        async with app.run_test(size=(130, 39)) as pilot:
            await app.workers.wait_for_complete()
            await pilot.click("#m-chip-code")
            await app.workers.wait_for_complete()
            assert seen[-1][1].use_case == "code"
            model = str(app.query_one("#m-inspector", Static).render())
            assert "Runs fast" in model and "38 tok/s" in model and "safe RAM" in model and "█" in model
            await pilot.click("#m-chip-gguf")
            await app.workers.wait_for_complete()
            assert seen[-1][1].format == "gguf"
            await pilot.press("2")
            await app.workers.wait_for_complete()
            await pilot.click("#d-chip-parquet")
            await app.workers.wait_for_complete()
            assert seen[-1][1].format == "parquet"
            dataset = str(app.query_one("#d-inspector", Static).render())
            assert "284,807 rows" in dataset and "31 columns" in dataset and "mit" in dataset
            await pilot.resize_terminal(95, 39)
            await pilot.pause()
            assert "task" not in {col.value for col in app.query_one("#d-table", DataTable).columns}

    asyncio.run(exercise())
