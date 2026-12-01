import io
from urllib.error import HTTPError
from urllib.parse import parse_qs, urlsplit

import pytest

from datahub import providers
from datahub.cli import main
from datahub.hardware import HardwareProfile
from datahub.ollama_search import parse_search_html

# Representative card and pagination markup from Ollama's full page and HX fragment.
FIRST = """
<div hidden data-result-count="20" data-has-more="true"></div>
<li><a href="/library/qwen-example" class="group grid">
  <h2><span>qwen-example</span></h2>
  <span>vision</span><span>tools</span>
  <p>Vision &amp; language <em>example</em>.</p>
  <span title="7,914,891 downloads"><svg></svg><span>7.9M</span></span>
  <span class="rounded-md">0.5b</span><span class="rounded-md">7b</span><span class="rounded-md">14b</span><span class="rounded-md">32b</span>
  <span class="rounded-md">8x7b</span><span class="rounded-md">30b-a3b</span>
</a></li>
<li hx-get="/search?page=2&amp;q=qwen" hx-trigger="revealed"></li>
"""
SECOND = """
<li><a href="/library/another" class="group grid">
  <h2>another</h2><span>embedding</span><span class="rounded-md">2b</span>
  <p>An encoder.</p><span title="14 downloads">14</span>
</a></li>
<li><a href="/publisher/community-3b" class="group grid">
  <h2>community</h2><span title="10 downloads">10</span>
</a></li>
"""
HW = HardwareProfile("Linux", "x86_64", "CPU", 8, 32, "cuda", "GPU", 12, 10.5, 500)


def test_parse_live_card_shape():
    cards, cursor = parse_search_html(FIRST)
    assert cursor == "2"
    assert cards[0].slug == "qwen-example"
    assert cards[0].note == "Vision & language example."
    assert cards[0].downloads == 7_914_891
    assert cards[0].capabilities == ["vision", "tools"]
    assert cards[0].sizes == ["0.5b", "7b", "14b", "32b", "8x7b", "30b-a3b"]
    assert parse_search_html("<p>No models found.</p>") == ([], None)
    with pytest.raises(ValueError, match="unrecognized"):
        parse_search_html("<p>Service unavailable</p>")


def test_ollama_pages_keep_filters_and_choose_largest_fit(monkeypatch):
    requests = []

    def response(request, *, timeout):
        requests.append(request)
        return io.BytesIO((FIRST if len(requests) == 1 else SECOND).encode())

    monkeypatch.setattr(providers, "urlopen", response)
    monkeypatch.delenv("OLLAMADB_API_KEY", raising=False)
    options = providers.SearchOptions(source="ollama", query="qwen", use_case="vision",
                                      sort="newest", max_params=20, fits=True)
    first = providers.search("models", options, HW)
    second = providers.search("models", options, HW, cursor=first.next_cursor)
    assert first.next_cursor == "2"
    assert first.items[0].id == "ollama:qwen-example"
    assert first.items[0].model.params == 14_000_000_000
    assert first.items[0].pull_ref == "qwen-example:14b"
    assert second.next_cursor is None
    assert [item.id for item in second.items] == ["ollama:another", "ollama:publisher/community-3b"]
    for page, request in enumerate(requests, 1):
        query = parse_qs(urlsplit(request.full_url).query)
        assert query["q"] == ["qwen"] and query["c"] == ["vision"] and query["o"] == ["newest"]
        assert query["p"] == [str(page)]
        assert not request.has_header("Authorization")
    assert requests[1].get_header("Hx-request") == "true"
    assert parse_qs(urlsplit(requests[1].full_url).query)["page"] == ["2"]


def test_smallest_when_no_variant_fits():
    # 0.5B needs more than this simulated budget.
    hw = HardwareProfile("Linux", "x86_64", "CPU", 1, 1, "cpu", "", 0.1, 0.08, 12)
    card = parse_search_html(FIRST)[0][0]
    options = providers.SearchOptions(source="ollama")
    assert providers._ollama_item(card, options, hw, 8192).pull_ref.endswith(":0.5b")
    assert providers._ollama_item(card, providers.SearchOptions(fits=True), hw, 8192) is None


def test_http_error_goes_to_cli_stderr(monkeypatch, capsys):
    def unavailable(request, *, timeout):
        raise HTTPError(request.full_url, 503, "Unavailable", {}, None)

    monkeypatch.setattr(providers, "urlopen", unavailable)
    monkeypatch.delenv("OLLAMADB_API_KEY", raising=False)
    with pytest.raises(SystemExit) as error:
        main(["sm", "--source", "ollama", "-n", "1"])
    assert error.value.code == 1
    assert "Ollama search failed: HTTP Error 503" in capsys.readouterr().err


def test_ollamadb_only_falls_back_with_an_explicit_key(monkeypatch):
    def unavailable(request, *, timeout):
        raise OSError("offline")

    monkeypatch.setattr(providers, "urlopen", unavailable)
    monkeypatch.setenv("OLLAMADB_API_KEY", "fixture-key")
    monkeypatch.setattr(providers, "_ollamadb_page",
                        lambda *args: ([providers.SearchItem("ollama", "ollama:legacy")], "50"))
    page = providers.search("models", providers.SearchOptions(source="ollama"), HW)
    assert page.items[0].id == "ollama:legacy"
    assert page.next_cursor == "db:50"
    assert "using OllamaDB" in page.errors[0]
