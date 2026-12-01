"""Parse Ollama's public search cards and the next-page HTMX marker."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from html.parser import HTMLParser
from urllib.parse import parse_qs, urlsplit

CAPABILITIES = frozenset({"decision", "embedding", "thinking", "tools", "vision"})
_AMOUNT = r"\d+(?:\.\d+)?[bm]"
_SIZE = re.compile(rf"(?:\d+x)?{_AMOUNT}(?:-a{_AMOUNT})?", re.IGNORECASE)
_SLUG = re.compile(r"[\w.-]+/[\w.-]+", re.ASCII)


@dataclass
class OllamaCard:
    slug: str
    note: str = ""
    downloads: int = 0
    sizes: list[str] = field(default_factory=list)
    capabilities: list[str] = field(default_factory=list)


class _SearchParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.cards: list[OllamaCard] = []
        self.next_page: str | None = None
        self.recognized = False
        self._card: OllamaCard | None = None
        self._capture: list[tuple[str, bool, list[str]]] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        values = dict(attrs)
        if "data-result-count" in values or values.get("id") == "searchresults":
            self.recognized = True
        if tag == "li" and values.get("hx-trigger") == "revealed":
            endpoint = urlsplit(values.get("hx-get") or "")
            if not endpoint.netloc and endpoint.path == "/search":
                query = parse_qs(endpoint.query)
                number = (query.get("page") or query.get("p") or [""])[0]
                if number.isascii() and number.isdecimal():
                    self.next_page = number
                    self.recognized = True

        if tag == "a":
            endpoint = urlsplit(values.get("href") or "")
            slug = endpoint.path.removeprefix("/")
            classes = (values.get("class") or "").split()
            if (not endpoint.scheme and not endpoint.netloc and _SLUG.fullmatch(slug)
                    and (slug.startswith("library/") or {"group", "grid"}.issubset(classes))):
                self._card = OllamaCard(slug.removeprefix("library/"))
            return
        if self._card is None:
            return
        if tag in {"span", "p"}:
            badge = "rounded-md" in (values.get("class") or "").split()
            self._capture.append((tag, badge, []))
        if tag == "span":
            count = re.fullmatch(r"([\d,]+)\s+(?:downloads?|pulls?)", values.get("title") or "", re.IGNORECASE)
            if count:
                self._card.downloads = int(count[1].replace(",", ""))

    def handle_data(self, data: str) -> None:
        if self._capture:
            self._capture[-1][2].append(data)

    def handle_endtag(self, tag: str) -> None:
        card = self._card
        if card is None:
            return
        if tag == "a":
            self.cards.append(card)
            self.recognized = True
            self._capture.clear()
            self._card = None
        elif self._capture and self._capture[-1][0] == tag:
            _, badge, chunks = self._capture.pop()
            text = " ".join("".join(chunks).split())
            if self._capture:
                self._capture[-1][2].extend(chunks)
            if tag == "p":
                card.note = text
            elif text.lower() in CAPABILITIES and text.lower() not in card.capabilities:
                card.capabilities.append(text.lower())
            elif badge and _SIZE.fullmatch(text) and text.lower() not in card.sizes:
                card.sizes.append(text.lower())


def parse_search_html(html: str, *, allow_empty_fragment: bool = False) -> tuple[list[OllamaCard], str | None]:
    parser = _SearchParser()
    parser.feed(html)
    parser.close()
    if not parser.recognized and "No models found" not in html and not (allow_empty_fragment and not html.strip()):
        raise ValueError("Ollama returned an unrecognized search page")
    return parser.cards, parser.next_page
