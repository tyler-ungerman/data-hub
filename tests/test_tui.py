import asyncio
import io
from urllib.error import HTTPError
from urllib.parse import parse_qs, urlsplit

from textual.widgets import DataTable, Select, Static

from datahub import providers
from datahub.config import Config
from datahub.tui import DataHubApp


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
            for index in range(12)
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
            assert table.row_count == 12
            table.move_cursor(row=8)
            await pilot.pause()
            await app.workers.wait_for_complete()
            assert table.row_count == 13 and requests == ["1", "2"]
            table.focus()
            await pilot.press("m")
            await pilot.pause()
            await app.workers.wait_for_complete()
            status = app.query_one("#status-bar", Static)
            assert "HTTP Error 503" in str(status.render())
            assert requests == ["1", "2", "3"]

    asyncio.run(exercise())
