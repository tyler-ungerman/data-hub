"""Visual settings and coding-agent setup for the terminal app."""

from __future__ import annotations

import asyncio
import sys
from collections import Counter
from dataclasses import replace
from pathlib import Path
from typing import ClassVar

from rich.text import Text
from textual import on
from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.widgets import Button, Checkbox, Input, Select, Static

from . import discover, mcp_install
from .config import DEFAULT_THEME, Config, save_preferences
from .themes import PALETTES

CACHE_NAMES = {
    "hf_cache": "Hugging Face Cache", "ollama": "Ollama", "lmstudio": "LM Studio",
    "llamacpp": "llama.cpp", "torch": "PyTorch Hub", "kagglehub": "KaggleHub",
}
CLIENT_NAMES = {
    "claude-code": "Claude Code", "codex": "Codex", "grok": "Grok", "opencode": "OpenCode",
    "cursor": "Cursor", "gemini": "Gemini CLI", "windsurf": "Windsurf",
    "claude-desktop": "Claude Desktop", "vscode": "VS Code",
}
ROOTS = {
    "dataset_roots": "Dataset root", "model_roots": "Model root",
    "projects_root": "Projects root", "data_root": "Data root",
}


def _uvx_session() -> bool:
    return any(part.startswith("archive-v") for part in Path(sys.prefix).parts)


class SetupView(VerticalScroll):
    DEFAULT_CSS: ClassVar[str] = """
    SetupView { height: 1fr; }
    SetupView #setup-columns { height: auto; }
    SetupView .setup-column { width: 1fr; height: auto; padding: 0 1; }
    SetupView .setup-section {
        height: auto; padding: 0 1 1 1; margin-bottom: 1;
        background: $surface; border: solid $hub-border;
    }
    SetupView .setup-heading { height: 1; text-style: bold; color: $accent; }
    SetupView .setup-buttons { height: 3; }
    SetupView .setup-buttons Button { margin-right: 1; }
    SetupView #setup-path-value { width: 1fr; }
    SetupView .cache-path { color: $hub-muted; height: auto; padding-left: 3; }
    SetupView #setup-roots, SetupView #setup-clients { height: auto; }
    SetupView.-compact #setup-columns { layout: vertical; }
    SetupView.-compact .setup-column { width: 100%; }
    """

    def __init__(self, config: Config):
        super().__init__(id="setup-view")
        self.config = config
        self.refreshing_agents = False

    def compose(self) -> ComposeResult:
        with Horizontal(id="setup-columns"):
            with Vertical(classes="setup-column"):
                with Vertical(classes="setup-section"):
                    yield Static("Appearance", classes="setup-heading")
                    yield Select([(palette.label, name) for name, palette in PALETTES.items()],
                                 value=self.config.theme if self.config.theme in PALETTES else DEFAULT_THEME,
                                 allow_blank=False, id="setup-theme")
                with Vertical(classes="setup-section"):
                    yield Static("Storage roots", classes="setup-heading")
                    yield Static(id="setup-roots")
                    yield Select([(label, name) for name, label in ROOTS.items()],
                                 value="dataset_roots", allow_blank=False, id="setup-root-kind")
                    with Horizontal(classes="setup-buttons"):
                        yield Input(placeholder="Path, e.g. ~/models", id="setup-path-value")
                        yield Button("Save path", id="setup-add-root", variant="primary")
                with Vertical(classes="setup-section"):
                    yield Static("Coding agents · MCP", classes="setup-heading")
                    yield Static("Checking client settings…", id="setup-clients")
                    with Horizontal(classes="setup-buttons"):
                        yield Button("Wire All Detected Agents", id="setup-wire", variant="primary", disabled=True)
                        yield Button("Copy MCP JSON", id="setup-copy-mcp")
            with Vertical(classes="setup-column"), Vertical(classes="setup-section"):
                yield Static("Local cache discovery", classes="setup-heading")
                yield Checkbox("Include caches in disk scans", self.config.discovery.get("enabled", False),
                               id="setup-cache-enabled")
                for adapter, name in CACHE_NAMES.items():
                    yield Checkbox(name, self.config.discovery.get(adapter, True), id=f"setup-cache-{adapter}")
                    yield Static(id=f"setup-path-{adapter}", classes="cache-path")
                yield Button("Rescan Now", id="setup-rescan", variant="primary")

    def refresh_storage(self, config: Config, indexed: dict[str, dict]) -> None:
        self.config = config
        paths = {name: [] for name in CACHE_NAMES}
        for cache in discover.cache_roots(config, include_disabled=True):
            if cache.path not in paths[cache.adapter]:
                paths[cache.adapter].append(cache.path)
        counts = Counter(item["source_adapter"] for item in indexed.values())
        for adapter, roots in paths.items():
            present = [str(root) for root in roots if root.is_dir()]
            detail = "\n".join(present) if present else "Not detected · " + " / ".join(map(str, roots))
            self.query_one(f"#setup-path-{adapter}", Static).update(Text(f"{counts[adapter]} indexed · {detail}"))
        root_lines = [f"Data · {config.data_root}",
                      f"Datasets · {', '.join(map(str, config.roots('dataset')))}",
                      f"Models · {', '.join(map(str, config.roots('model')))}",
                      f"Projects · {config.projects_root or 'Not configured'}"]
        self.query_one("#setup-roots", Static).update(Text("\n".join(root_lines)))

    def show_agents(self, results: list[mcp_install.Result]) -> None:
        cards = Text()
        palette = PALETTES.get(self.config.theme, PALETTES[DEFAULT_THEME])
        for result in results:
            if cards:
                cards.append("\n")
            cards.append(f"{CLIENT_NAMES.get(result.client, result.client):<17} ")
            status = (("▲ Error", palette.warning) if result.error else ("● Wired", palette.success) if result.configured
                      else ("○ Detected", palette.accent) if result.detected else ("Not detected", palette.muted))
            cards.append(*status)
            if result.error:
                cards.append(f" · {result.error}")
        self.query_one("#setup-clients", Static).update(cards or Text("No clients detected"))
        self.query_one("#setup-wire", Button).disabled = self.refreshing_agents or not any(row.detected for row in results)

    def _save(self, values: dict, config: Config, section: str | None = None) -> bool:
        try:
            save_preferences(values, section=section)
        except (OSError, ValueError) as error:
            self.app.notify(str(error), severity="error")
            return False
        self.app.apply_settings(config)
        return True

    @on(Select.Changed, "#setup-theme")
    def select_theme(self, event: Select.Changed) -> None:
        name = str(event.value)
        if name in PALETTES and name != self.config.theme:
            self._save({"theme": name}, replace(self.config, theme=name), "ui")

    @on(Checkbox.Changed)
    def toggle_cache(self, event: Checkbox.Changed) -> None:
        key = (event.checkbox.id or "").removeprefix("setup-cache-")
        if key not in (*CACHE_NAMES, "enabled") or event.value == self.config.discovery.get(key, key != "enabled"):
            return
        flags = {**self.config.discovery, key: event.value}
        if not self._save({key: event.value}, replace(self.config, discovery=flags), "discovery"):
            event.checkbox.value = not event.value

    @on(Button.Pressed, "#setup-add-root")
    @on(Input.Submitted, "#setup-path-value")
    def save_root(self, event: Button.Pressed | Input.Submitted) -> None:
        event.stop()
        field = self.query_one("#setup-path-value", Input)
        if not field.value.strip():
            field.focus()
            return
        key = str(self.query_one("#setup-root-kind", Select).value)
        try:
            path = Path(field.value.strip()).expanduser().absolute()
            if path.exists() and not path.is_dir():
                raise ValueError(f"{path} is a file. Choose a directory.")
        except (OSError, RuntimeError, ValueError) as error:
            self.app.notify(str(error), severity="error")
            return
        if key in {"dataset_roots", "model_roots"}:
            values = tuple(dict.fromkeys((*getattr(self.config, key), path)))
            new = replace(self.config, **{key: values})
            update = list(map(str, values))
        else:
            new = replace(self.config, **{key: path})
            update = str(path)
        if self._save({key: update}, new):
            field.clear()
            self.app.notify(f"Saved {ROOTS[key].lower()}")

    @on(Button.Pressed, "#setup-rescan")
    def rescan(self, event: Button.Pressed) -> None:
        event.stop()
        self.app.rescan_caches()

    @on(Button.Pressed, "#setup-wire")
    def wire(self, event: Button.Pressed) -> None:
        event.stop()
        self.refreshing_agents = True
        event.button.disabled = True
        self.run_worker(self._wire(), group="wire")

    async def _wire(self) -> None:
        try:
            rows = await asyncio.to_thread(mcp_install.install_detected, use_uvx=_uvx_session())
        except (OSError, ValueError) as error:
            self.app.notify(str(error), severity="error")
        else:
            errors = [f"{row.client} · {row.error}" for row in rows if row.error]
            if errors:
                self.app.notify("\n".join(errors), title="Some clients need attention", severity="warning")
            else:
                self.app.notify(f"MCP configured for {sum(row.configured for row in rows)} clients. Reload clients to connect.")
        finally:
            self.refreshing_agents = False
            self.app.refresh_agent_status()

    @on(Button.Pressed, "#setup-copy-mcp")
    def copy_mcp(self, event: Button.Pressed) -> None:
        event.stop()
        self.app.copy_text(mcp_install.server_snippet(use_uvx=_uvx_session()), "Copied MCP JSON")
