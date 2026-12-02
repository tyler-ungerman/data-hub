"""Full-screen data search, model comparison, and local catalog."""

from __future__ import annotations

import argparse
import asyncio
import json
import sqlite3
import subprocess
from collections import defaultdict
from dataclasses import dataclass, field
from functools import partial
from typing import ClassVar

from rich.text import Text
from textual import on
from textual.app import App, ComposeResult, SuspendNotSupported
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.message import Message
from textual.screen import ModalScreen
from textual.timer import Timer
from textual.widgets import (
    Button,
    Checkbox,
    DataTable,
    Footer,
    Input,
    Label,
    ProgressBar,
    Select,
    Static,
    TabbedContent,
    TabPane,
)

from . import catalog, gguf, preview, providers, runner
from .config import Config, folder_name, resolve_config
from .hardware import HardwareProfile, detect_hardware, parse_memory
from .progress import PullProgress
from .providers import SearchItem, SearchOptions
from .scoring import QuantTier, build_quant_plan, fmt_params


def _fit_badge(verdict: str) -> Text:
    styles = {
        "FAST": "bold #22c55e",
        "GOOD": "bold #38bdf8",
        "OK(CPU)": "bold #38bdf8",
        "TIGHT": "bold #eab308",
        "SLOW(CPU)": "bold #eab308",
        "TOO-BIG": "bold #ef4444",
        "MAC-ONLY": "bold #ef4444",
        "UNKNOWN": "dim",
    }
    return Text(verdict, style=styles.get(verdict, ""))


def _fmt_dls(count: int) -> str:
    if count >= 1_000_000:
        return f"{count / 1e6:.1f}M"
    if count >= 1_000:
        return f"{count / 1e3:.1f}k"
    return str(count)


def _existing_categories(config: Config) -> list[str]:
    defaults = [
        "vision", "geospatial", "finance", "kaggle",
        "cybersecurity", "scientific", "llm", "audio", "tabular",
    ]
    found: set[str] = set(defaults)
    ds_dir = config.data_root / "datasets"
    if ds_dir.is_dir():
        for p in ds_dir.iterdir():
            if p.is_dir() and not p.name.startswith("."):
                found.add(p.name)
    return sorted(found)



def _number(value: float | None, places: int = 1) -> str:
    return f"{value:.{places}f}" if value is not None else "—"


def _disk(item: SearchItem) -> str:
    return catalog.fmt_size(item.disk_bytes) if item.disk_bytes is not None else "Unknown"


@dataclass
class PullRequest:
    name: str
    category: str
    notes: str
    allow: list[str] | None
    selection: tuple[gguf.GGUFRepo, gguf.GGUFBundle] | None = None
    with_mmproj: bool = True


class PullModal(ModalScreen[PullRequest | None]):
    BINDINGS: ClassVar = [Binding("escape", "cancel", "Cancel")]
    CSS = """
    PullModal { align: center middle; background: rgba(0, 0, 0, 0.8); }
    #modal-box {
        width: 74; max-width: 98%; height: auto; max-height: 95%;
        background: #080808; border: heavy #8B0000; padding: 0 2;
    }
    #modal-title { text-style: bold; padding-bottom: 1; }
    #modal-actions { height: 3; align: right middle; }
    #modal-actions Button { margin-left: 1; }
    #modal-error { color: #ff7777; height: auto; }
    """

    def __init__(self, kind: str, item: SearchItem, config: Config,
                 hardware: HardwareProfile | None = None, max_context: int = 8192):
        super().__init__()
        self.kind = kind
        self.config = config
        self.item = item
        self.hardware = hardware
        self.max_context = max_context
        self.gguf = kind == "models" and providers.gguf_hint(item)
        self.repo: gguf.GGUFRepo | None = None
        self.suggested_name = providers.default_folder(item)
        self.custom_name = False

    def compose(self) -> ComposeResult:
        with VerticalScroll(id="modal-box"):
            yield Static(Text(f"Pull {self.item.id}"), id="modal-title")
            location = self.config.data_root / self.kind
            summary = f"Source {self.item.source}  ·  Disk {_disk(self.item)}\n{location}"
            if self.item.fit:
                summary += f"/weights  ·  {self.item.fit.verdict}  ·  {_number(self.item.fit.total_gb)} GiB runtime"
            if self.item.pull_ref:
                summary += f"\nOllama tag {self.item.pull_ref}"
            yield Static(Text(summary))
            if self.kind == "datasets":
                categories = _existing_categories(self.config)
                default = self.item.source if self.item.source == "kaggle" else categories[0]
                yield Label("Dataset category")
                yield Select([(category, category) for category in categories], value=default,
                             allow_blank=False, id="modal-cat-select")
                yield Input(placeholder="Or enter a custom category", id="modal-cat-custom")
            if self.gguf:
                yield Label("Quantization")
                yield Select([], prompt="Loading GGUF variants…", disabled=True, id="modal-quant")
                projector = Checkbox("Include vision projector", value=True, id="modal-mmproj")
                projector.display = False
                yield projector
            yield Label("Local folder name")
            yield Input(value=self.suggested_name, id="modal-name")
            yield Label("Catalog notes")
            yield Input(id="modal-notes")
            if self.item.source == "hf" and not self.gguf:
                yield Label("Allow file globs, separated by commas")
                yield Input(placeholder="Example: *.safetensors, *.json", id="modal-allow")
            yield Static("", id="modal-error")
            with Horizontal(id="modal-actions"):
                yield Button("Cancel [Esc]", id="btn-cancel")
                yield Button("Download & Index", variant="error", id="btn-confirm", disabled=self.gguf)

    def on_mount(self):
        focus_id = "#modal-cat-select" if self.kind == "datasets" else "#modal-name"
        self.query_one(focus_id).focus()
        if self.gguf:
            self.run_worker(self._load_quants(), group="gguf-quants")

    async def _load_quants(self) -> None:
        try:
            repo = await asyncio.to_thread(gguf.resolve_gguf_bundles, self.item.id.removeprefix("hf:"),
                                           self.hardware or detect_hardware(), self.max_context)
        except (OSError, ValueError) as error:
            self.query_one("#modal-error", Static).update(Text(str(error)))
            return
        self.repo = repo
        chooser = self.query_one("#modal-quant", Select)
        error = self.query_one("#modal-error", Static)
        if not repo.bundles:
            error.update(Text("\n".join(("No complete GGUF bundles found.", *repo.warnings))))
            return
        options = []
        recommended = None
        for bundle in repo.bundles:
            size = catalog.fmt_size(bundle.size_bytes) if bundle.size_bytes is not None else "Unknown size"
            shards = f" ({len(bundle.shards)} shards)" if len(bundle.shards) > 1 else ""
            speed = f" (~{bundle.fit.tok_s:g} t/s)" if bundle.fit.tok_s is not None else ""
            suffix = " [Recommended]" if bundle.recommended else ""
            label = f"{bundle.quant} — {size}{shards} — {bundle.fit.verdict}{speed}{suffix}"
            if sum(entry.quant == bundle.quant for entry in repo.bundles) > 1:
                label += f" · {bundle.primary_file}"
            options.append((Text(label), bundle.primary_file))
            if bundle.recommended:
                recommended = bundle.primary_file
        chooser.set_options(options)
        chooser.prompt = "Choose quantization"
        chooser.disabled = False
        if recommended:
            chooser.value = recommended
        hint = () if recommended else ("No quant fits comfortably. You can choose a variant manually.",)
        error.update(Text("\n".join((*hint, *repo.warnings))))
        if self.query_one("#modal-name", Input).value == self.suggested_name:
            chooser.focus()

    @on(Select.Changed, "#modal-quant")
    def select_quant(self, event: Select.Changed) -> None:
        if self.repo is None or event.value is Select.BLANK:
            return
        bundle = self.repo.select(str(event.value))
        name = self.query_one("#modal-name", Input)
        self.custom_name |= name.value != self.suggested_name
        self.suggested_name = providers.gguf_folder(self.item, bundle)
        if not self.custom_name:
            name.value = self.suggested_name
        projector = self.query_one("#modal-mmproj", Checkbox)
        projector.display = bundle.mmproj is not None
        if bundle.mmproj:
            size = f", {catalog.fmt_size(bundle.mmproj.size_bytes)}" if bundle.mmproj.size_bytes is not None else ""
            projector.label = Text(f"Include vision projector ({bundle.mmproj.path.rsplit('/', 1)[-1]}{size})")
        self.query_one("#btn-confirm", Button).disabled = False

    def action_cancel(self):
        self.dismiss(None)

    @on(Button.Pressed, "#btn-cancel")
    def cancel_button(self):
        self.action_cancel()

    @on(Input.Submitted)
    @on(Button.Pressed, "#btn-confirm")
    def confirm(self):
        if self.query_one("#btn-confirm", Button).disabled:
            return
        name = self.query_one("#modal-name", Input).value.strip()
        notes = self.query_one("#modal-notes", Input).value.strip()
        category = ""
        if self.kind == "datasets":
            category = (self.query_one("#modal-cat-custom", Input).value.strip()
                        or str(self.query_one("#modal-cat-select", Select).value))
        allow = None
        selection = None
        with_mmproj = True
        if self.gguf:
            chosen = self.query_one("#modal-quant", Select).value
            if self.repo is None or chosen is Select.BLANK:
                return
            selection = (self.repo, self.repo.select(str(chosen)))
            with_mmproj = self.query_one("#modal-mmproj", Checkbox).value
        elif self.item.source == "hf":
            patterns = self.query_one("#modal-allow", Input).value.split(",")
            allow = [part.strip() for part in patterns if part.strip()] or None
        try:
            folder_name(name)
            if category:
                folder_name(category)
        except ValueError as error:
            self.query_one("#modal-error", Static).update(Text(str(error)))
            return
        self.dismiss(PullRequest(name, category, notes, allow, selection, with_mmproj))


class ResultsModal(ModalScreen[None]):
    BINDINGS: ClassVar = [Binding("escape", "close", "Close")]
    CSS = """
    ResultsModal { align: center middle; background: rgba(0, 0, 0, 0.8); }
    #result-box { width: 94%; height: 80%; background: #080808; border: heavy #4B0082; padding: 0 1; }
    #result-title { height: auto; padding: 1; text-style: bold; }
    #result-table { width: 1fr; }
    """

    def compose(self) -> ComposeResult:
        with Vertical(id="result-box"):
            yield Static(Text(self.heading), id="result-title")
            yield DataTable(cursor_type="row", id="result-table")
            yield Button("Close [Esc]", id="close-results")

    def on_mount(self):
        table = self.query_one(DataTable)
        table.add_columns(*self.columns)
        table.add_rows(self.rows)

    def action_close(self):
        self.dismiss()

    @on(Button.Pressed, "#close-results")
    def close_button(self):
        self.action_close()


class CompareModal(ResultsModal):
    def __init__(self, models: list[SearchItem]):
        super().__init__()
        self.heading = "Model comparison"
        self.columns = ["Metric", *[item.id for item in models]]
        self.rows = [
            ("Parameters", *[fmt_params(item.model.params) for item in models]),
            ("Active", *[fmt_params(item.model.active_params) for item in models]),
            ("Quantization", *[item.fit.quant for item in models]),
            ("Runtime GiB", *[_number(item.fit.total_gb, 2) for item in models]),
            ("Tokens/s", *[_number(item.fit.tok_s) for item in models]),
            ("Verdict", *[_fit_badge(item.fit.verdict) for item in models]),
            ("Score", *[item.fit.score for item in models]),
            *[(metric.title(), *[item.fit.dimensions[metric] for item in models])
              for metric in ("fit", "speed", "quality", "context")],
        ]


class PlanModal(ResultsModal):
    def __init__(self, item: SearchItem, tiers: list[QuantTier], max_context: int, config: Config, hardware):
        super().__init__()
        self.item, self.config, self.hardware, self.max_context = item, config, hardware, max_context
        self.heading = f"Quantization plan · {item.id} · {max_context:,} context tokens"
        self.columns = ("Quant", "Weights GiB", "Runtime GiB", "Tokens/s", "Quality", "Fit")
        self.rows = [
            (tier.quant, _number(tier.weights_gb, 2), _number(tier.total_gb, 2),
             _number(tier.tok_s), f"{tier.quality}%", _fit_badge(tier.verdict))
            for tier in tiers
        ]


    def compose(self) -> ComposeResult:
        with Vertical(id="result-box"):
            yield Static(Text(self.heading), id="result-title")
            yield DataTable(cursor_type="row", id="result-table")
            with Horizontal(classes="preview-actions"):
                yield Button("Launch [Enter]", id="plan-launch")
                yield Button("Copy Command", id="plan-copy")
                yield Button("Close [Esc]", id="close-results")
            yield Static(id="plan-status")

    def on_mount(self):
        super().on_mount()
        self.query_one("#result-table", DataTable).focus()

    def _plan(self) -> runner.Launch:
        with catalog.database(self.config) as conn:
            rows = conn.execute("SELECT id, schema_json FROM models WHERE status='online'").fetchall()
        candidates = [self.item.id, f"weights/{providers.default_folder(self.item)}"]
        if providers.gguf_hint(self.item):
            quant = self.rows[self.query_one("#result-table", DataTable).cursor_row][0]
            local = [(row["id"], json.loads(row["schema_json"] or "{}")) for row in rows]
            local = [(ident, info) for ident, info in local if info.get("repo_id") == self.item.id]
            candidates.extend(ident for ident, info in local
                              if info.get("quant") == quant or quant == "FP16/BF16" and info.get("quant") in {"F16", "BF16"})
            if len(local) == 1:
                candidates.append(local[0][0])
        if self.item.pull_ref:
            candidates.extend(row["id"] for row in rows
                              if json.loads(row["schema_json"] or "{}").get("ollama_model") == self.item.pull_ref)
        for ident in candidates:
            try:
                return runner.prepare(self.config, ident, self.hardware, self.max_context)
            except SystemExit:
                continue
        raise ValueError("Pull or register this model before launching it")

    @on(DataTable.RowSelected, "#result-table")
    @on(Button.Pressed, "#plan-launch")
    def action_launch(self):
        try:
            self.app.push_screen(LaunchModal(self._plan()))
        except (ValueError, OSError) as error:
            self.query_one("#plan-status", Static).update(Text(str(error)))

    @on(Button.Pressed, "#plan-copy")
    def copy_plan(self):
        try:
            command = self._plan().command()
        except (ValueError, OSError) as error:
            self.query_one("#plan-status", Static).update(Text(str(error)))
            return
        self.app.copy_to_clipboard(command)
        self.query_one("#plan-status", Static).update(Text(command))


class LaunchModal(ModalScreen[None]):
    BINDINGS: ClassVar = [Binding("escape", "close", "Close")]
    CSS = """
    LaunchModal { align: center middle; background: rgba(0, 0, 0, 0.8); }
    #launch-box { width: 90%; height: auto; padding: 1 2; background: #080808; border: heavy #4B0082; }
    """

    def __init__(self, launch: runner.Launch):
        super().__init__()
        self.launch = launch

    def compose(self) -> ComposeResult:
        with Vertical(id="launch-box"):
            yield Static(Text(self.launch.command()))
            yield Static(id="launch-status")
            with Horizontal(classes="preview-actions"):
                yield Button("Launch [Enter]", id="launch-model")
                yield Button("Copy Command", id="copy-command")

    def action_close(self):
        self.dismiss()

    @on(Button.Pressed, "#launch-model")
    def run_model(self):
        try:
            with self.app.suspend():
                self.launch.start()
        except (ValueError, OSError, subprocess.SubprocessError, SuspendNotSupported, KeyboardInterrupt) as error:
            message = str(error) or "Launch interrupted"
            self.query_one("#launch-status", Static).update(Text(message))
        else:
            self.dismiss()

    @on(Button.Pressed, "#copy-command")
    def copy_command(self):
        self.app.copy_to_clipboard(self.launch.command())
        self.query_one("#launch-status", Static).update("Command copied.")


class PreviewModal(ModalScreen[None]):
    BINDINGS: ClassVar = [Binding("escape", "close", "Close")]
    CSS = """
    PreviewModal { align: center middle; background: rgba(0, 0, 0, 0.8); }
    #preview-box { width: 94%; height: 85%; padding: 1; background: #080808; border: heavy #4B0082; }
    #preview-table { height: 1fr; width: 1fr; }
    #preview-stats { height: 7; }
    """

    def __init__(self, config: Config, ident: str):
        super().__init__()
        self.config, self.ident = config, ident

    def compose(self) -> ComposeResult:
        with Vertical(id="preview-box"):
            yield Static(Text(self.ident), id="preview-title")
            yield DataTable(cursor_type="row", id="preview-table")
            with VerticalScroll(id="preview-stats"):
                yield Static("Loading preview…", id="preview-summary")
            if preview._duckdb() is not None:
                yield Input(placeholder="SELECT * FROM data", id="preview-query")

    def on_mount(self):
        self.run_worker(self._load(), group="preview", exclusive=True)

    def action_close(self):
        self.dismiss()

    @on(Input.Submitted, "#preview-query")
    def submit_query(self, event: Input.Submitted):
        self.run_worker(self._load(event.value.strip()), group="preview", exclusive=True)

    async def _load(self, sql: str = ""):
        operation = partial(preview.query, self.config, self.ident, sql) if sql else partial(
            preview.peek, self.config, self.ident)
        summary = self.query_one("#preview-summary", Static)
        try:
            result = await asyncio.to_thread(operation)
        except (ValueError, OSError, sqlite3.Error, SystemExit) as error:
            summary.update(Text(str(error)))
            return
        table = self.query_one("#preview-table", DataTable)
        table.clear(columns=True)
        columns = list(result["columns"])
        table.add_columns(*columns)
        table.add_rows(tuple(Text(str(row.get(column, ""))) for column in columns) for row in result["rows"])
        if result.get("statistics_scope"):
            lines = [f"Sample statistics · {len(result['rows'])} rows"]
            for name, stats in result["columns"].items():
                detail = ", ".join(f"{key}={value}" for key, value in stats.items() if key != "null_percent")
                lines.append(f"{name} · {stats['null_percent']:g}% null · {detail}")
            summary.update(Text("\n".join(lines)))
        else:
            summary.update(Text(f"{len(result['rows'])} rows returned"))


@dataclass
class BrowserState:
    options: SearchOptions | None = None
    cursor: str | None = None
    generation: int = 0
    busy: bool = False
    timer: Timer | None = None
    items: dict[str, SearchItem] = field(default_factory=dict)
    errors: set[str] = field(default_factory=set)
    stats_pending: set[str] = field(default_factory=set)
    cursors: set[str] = field(default_factory=set)


_BROWSER = {"m": "models", "d": "datasets"}
_TABS = {"tab-models": "m", "tab-datasets": "d", "tab-local": "l"}


class DatasetTable(DataTable):
    class Scrolled(Message):
        """The visible dataset rows may have changed."""

    def watch_scroll_y(self, old_value: float, new_value: float) -> None:
        super().watch_scroll_y(old_value, new_value)
        if self.is_mounted and int(old_value) != int(new_value):
            self.post_message(self.Scrolled())


class DataHubApp(App[None]):
    TITLE = "DATA HUB"
    BINDINGS: ClassVar = [
        Binding("1", "switch_tab('tab-models')", "Models"),
        Binding("2", "switch_tab('tab-datasets')", "Datasets"),
        Binding("3", "switch_tab('tab-local')", "Local"),
        Binding("left", "step_tab(-1)", "Previous tab", show=False, priority=True),
        Binding("right", "step_tab(1)", "Next tab", show=False, priority=True),
        Binding("shift+left", "scroll_results(-1)", "Scroll results left", show=False),
        Binding("shift+right", "scroll_results(1)", "Scroll results right", show=False),
        Binding("/", "focus_search", "Search"),
        Binding("escape", "focus_results", "Results", show=False),
        Binding("m", "more", "More"),
        Binding("p", "pull_selected", "Pull"),
        Binding("c", "mark", "Mark", tooltip="Mark or unmark a model for this session’s comparison"),
        Binding("v", "compare", "Compare", tooltip="Compare two or more marked models side by side"),
        Binding("x", "plan", "Quant plan", tooltip="Compare memory, speed, and fit across quantization options"),
        Binding("r", "refresh_active", "Refresh", show=False),
        Binding("q", "quit", "Quit"),
    ]

    CSS = """
    Screen {
        background: #000000;
        color: #e5e5e5;
    }
    #hw-bar {
        height: 3;
        background: #0a0a0a;
        border-bottom: solid #8B0000;
        padding: 0 2;
        content-align: left middle;
    }
    TabbedContent {
        height: 1fr;
        background: #000000;
    }
    TabPane {
        padding: 0 1;
        background: #000000;
    }
    Tabs {
        background: #0a0a0a;
    }
    Tab.-active {
        background: #4B0082;
        color: #ffffff;
        text-style: bold;
    }
    Underline > .underline--bar {
        color: #8B0000;
    }
    .filter-bar {
        height: 3;
        margin: 0;
        align: left middle;
    }
    .filter-bar Input {
        background: #0d0d0d;
        border: solid #333333;
        margin-right: 1;
    }
    .filter-bar Input:focus {
        border: solid #8B0000;
    }
    .filter-bar Select {
        margin-right: 1;
        width: 19;
    }
    .filter-bar Checkbox {
        background: #000000;
        border: none;
        margin-right: 1;
        padding: 0 1;
    }
    .filter-bar Button {
        margin-right: 1;
        min-width: 10;
    }
    .q-input {
        width: 1fr;
    }
    .secondary { margin-bottom: 1; }
    .gb-input {
        width: 12;
    }
    .split-body {
        height: 1fr;
    }
    DataTable {
        width: 2fr;
        height: 1fr;
        background: #000000;
        border: solid #262626;
    }
    DataTable:focus {
        border: solid #4B0082;
    }
    DataTable > .datatable--header {
        background: #141414;
        color: #ffffff;
        text-style: bold;
    }
    DataTable > .datatable--cursor {
        background: #4B0082;
        color: #ffffff;
    }
    .inspector {
        width: 1fr;
        min-width: 23;
        max-width: 56;
        height: 1fr;
        margin-left: 1;
        background: #070707;
        border: solid #262626;
        padding: 1 2;
    }
    .inspector-title {
        text-style: bold;
        color: #ffffff;
        border-bottom: solid #8B0000;
        padding-bottom: 1;
        margin-bottom: 1;
    }
    .inspector-body {
        height: 1fr;
    }
    .inspector-btn {
        width: 100%;
        margin-top: 1;
    }
    .preview-actions { height: 3; }
    #pull-progress { height: 2; background: #120000; padding: 0 2; }
    #pull-progress-text { height: 1; }
    #pull-progress-bar { height: 1; }
    #status-bar {
        height: 1;
        background: #120000;
        color: #f5f5f5;
        padding: 0 2;
    }
    Footer {
        background: #0a0a0a;
    }
    """

    def __init__(self, memory: str | float | None = None, max_context: int = 8192, *,
                 config: Config | None = None):
        super().__init__()
        self.config = config or resolve_config()
        self.hw = detect_hardware(memory)
        self.max_context = max_context
        self.active = "m"
        self.browsers = {prefix: BrowserState() for prefix in _BROWSER}
        self.marked: dict[str, SearchItem] = {}
        self.local_items: dict[str, dict] = {}
        self.local_busy = False
        self.pulling = False

    def compose(self) -> ComposeResult:
        yield Static("", id="hw-bar")

        with TabbedContent(id="tabs", initial="tab-models"):
            # --- TAB 1: MODELS ---
            with TabPane("1: Models", id="tab-models"):
                uc_opts = [("All Use Cases", "")] + [(k, k) for k in sorted(providers.MODEL_USE_CASES)]
                src_opts = [("Hugging Face", "hf"), ("Ollama", "ollama"), ("All Sources", "all")]
                with Horizontal(classes="filter-bar"):
                    yield Input(placeholder="Search models (name, arch, keyword)...", id="m-query", classes="q-input")
                    yield Select(uc_opts, value="", allow_blank=False, id="m-usecase")
                    yield Select(src_opts, value="hf", allow_blank=False, id="m-source")
                with Horizontal(classes="filter-bar secondary"):
                    yield Select([(label, key) for key, label in list(providers.SORTS.items())], value="downloads", allow_blank=False, id="m-sort")
                    yield Input(placeholder="Max GB", id="m-maxgb", classes="gb-input")
                    yield Checkbox("Fits", id="m-fits", tooltip="Show only models with a confirmed hardware fit.")
                    yield Checkbox("Ungated", value=True, id="m-ungated")
                    yield Button("Search", variant="error", id="m-search-btn")
                    yield Button("More [m]", id="m-more-btn", disabled=True)
                with Horizontal(classes="split-body"):
                    yield DataTable(cursor_type="row", id="m-table")
                    with Vertical(classes="inspector"):
                        yield Static("Model Inspector", classes="inspector-title")
                        with VerticalScroll(classes="inspector-body"):
                            yield Static("Select a model to inspect hardware fit & details.", id="m-inspector")
                        yield Button("Pull model [p]", variant="error", id="m-pull-btn", classes="inspector-btn")

            # --- TAB 2: DATASETS ---
            with TabPane("2: Datasets", id="tab-datasets"):
                duc_opts = [("All Domains", "")] + [(k, k) for k in sorted(providers.DATASET_USE_CASES)]
                dsrc_opts = [("Hugging Face", "hf"), ("OpenML", "openml"), ("Kaggle", "kaggle"), ("All Sources", "all")]
                dsize_opts = [("Any Scale", "")] + [(k, k) for k in providers.DATASET_SIZE_MAP]
                with Horizontal(classes="filter-bar"):
                    yield Input(placeholder="Search datasets (topic, domain, name)...", id="d-query", classes="q-input")
                    yield Select(duc_opts, value="vision", allow_blank=False, id="d-usecase")
                    yield Select(dsrc_opts, value="hf", allow_blank=False, id="d-source")
                    yield Select(dsize_opts, value="", allow_blank=False, id="d-size")
                with Horizontal(classes="filter-bar secondary"):
                    yield Select([(label, key) for key, label in providers.SORTS.items() if key != "score"], value="downloads", allow_blank=False, id="d-sort")
                    yield Input(placeholder="Max GB", id="d-maxgb", classes="gb-input")
                    yield Checkbox("Ungated", value=True, id="d-ungated")
                    yield Button("Search", variant="error", id="d-search-btn")
                    yield Button("More [m]", id="d-more-btn", disabled=True)
                with Horizontal(classes="split-body"):
                    yield DatasetTable(cursor_type="row", id="d-table")
                    with Vertical(classes="inspector"):
                        yield Static("Dataset Inspector", classes="inspector-title")
                        with VerticalScroll(classes="inspector-body"):
                            yield Static("Select a dataset to inspect details.", id="d-inspector")
                        yield Button("Pull dataset [p]", variant="error", id="d-pull-btn", classes="inspector-btn")

            # --- TAB 3: LOCAL CATALOG ---
            with TabPane("3: Local Catalog", id="tab-local"):
                with Horizontal(classes="filter-bar"):
                    yield Input(placeholder="Filter by ID, category, or note…", id="l-query", classes="q-input")
                    yield Checkbox("Orphans only", value=False, id="l-orphans")
                    yield Button("Re-Scan Disk", variant="primary", id="l-scan-btn")
                    yield Button("Scan Project Deps", id="l-deps-btn")
                with Horizontal(classes="split-body"):
                    yield DataTable(cursor_type="row", id="l-table")
                    with Vertical(classes="inspector"):
                        yield Static("Catalog Schema & Usages", classes="inspector-title")
                        with VerticalScroll(classes="inspector-body"):
                            yield Static("Select any local dataset or model.", id="l-inspector")

        with Vertical(id="pull-progress"):
            yield Static(id="pull-progress-text")
            yield ProgressBar(total=None, show_eta=False, id="pull-progress-bar")
        yield Static("Ready.", id="status-bar")
        yield Footer()

    def on_mount(self):
        self.query_one("#pull-progress").display = False
        model_table = self.query_one("#m-table", DataTable)
        model_table.add_column("Cmp", key="compare")
        model_table.add_columns("Score", "Model ID", "Params", "Quant", "RAM", "Speed", "Fit", "DLs", "Task")
        datasets = self._table("d")
        for label in ("Dataset ID", "Source", "Scale", "Size", "DLs", "Task"):
            datasets.add_column(label, key=label.lower())
        self.query_one("#l-table", DataTable).add_columns("Type", "ID", "Size", "Refs", "Notes")
        self.query_one("#m-table", DataTable).focus()
        self._refresh_local()
        self._start_search("m")

    def _status(self, message: str):
        self.query_one("#status-bar", Static).update(Text(message))

    def _table(self, prefix: str) -> DataTable:
        return self.query_one(f"#{prefix}-table", DataTable)

    def _selected(self, prefix: str) -> SearchItem | None:
        table = self._table(prefix)
        if not table.row_count:
            return None
        key, _ = table.coordinate_to_cell_key(table.cursor_coordinate)
        return self.browsers[prefix].items.get(key.value)

    def check_action(self, action: str, parameters: tuple[object, ...]) -> bool | None:
        if action == "step_tab":
            focused = self.focused
            return not isinstance(self.screen, ModalScreen) and (
                focused is None or not any(isinstance(widget, (Input, Select))
                                           for widget in (focused, *focused.ancestors))
            )
        if action == "scroll_results":
            return not isinstance(self.screen, ModalScreen) and isinstance(self.focused, DataTable)
        if action in {"mark", "compare", "plan"}:
            return self.active == "m"
        if action in {"more", "pull_selected"}:
            return self.active in self.browsers
        return super().check_action(action, parameters)

    def action_switch_tab(self, tab: str):
        self.query_one("#tabs", TabbedContent).active = tab
        self._table(_TABS[tab]).focus()

    def action_step_tab(self, direction: int) -> None:
        current = self.query_one("#tabs", TabbedContent).active
        tabs = tuple(_TABS)
        index = tabs.index(current) + direction
        if 0 <= index < len(tabs):
            self.action_switch_tab(tabs[index])

    def action_scroll_results(self, direction: int) -> None:
        table = self._table(self.active)
        if direction < 0:
            table.action_scroll_left()
        else:
            table.action_scroll_right()

    @on(TabbedContent.TabActivated)
    def tab_activated(self, event: TabbedContent.TabActivated):
        self.active = _TABS[event.pane.id]
        self.refresh_bindings()
        if self.active in self.browsers and self.browsers[self.active].options is None:
            self._start_search(self.active)

    def action_focus_results(self):
        if isinstance(self.screen, ModalScreen):
            return
        self._table(self.active).focus()

    def action_focus_search(self):
        self.query_one(f"#{self.active}-query", Input).focus()

    def action_more(self):
        if self.active in self.browsers:
            self._load_page(self.active)

    def action_refresh_active(self):
        if self.active == "l":
            self._refresh_local()
        else:
            self._start_search(self.active, force=True)

    def _options(self, prefix: str) -> SearchOptions:
        def select(key: str) -> str:
            return str(self.query_one(f"#{prefix}-{key}", Select).value)

        def checked(key: str) -> bool:
            return self.query_one(f"#{prefix}-{key}", Checkbox).value

        limit = self.query_one(f"#{prefix}-maxgb", Input).value.strip()
        return SearchOptions(query=self.query_one(f"#{prefix}-query", Input).value.strip(),
                             use_case=select("usecase"), source=select("source"), sort=select("sort"),
                             max_gb=parse_memory(limit) if limit else None, ungated=checked("ungated"),
                             fits=prefix == "m" and checked("fits"), size=select("size") if prefix == "d" else "")

    def _start_search(self, prefix: str, *, force: bool = False):
        state = self.browsers[prefix]
        if state.timer is not None:
            state.timer.stop()
            state.timer = None
        try:
            options = self._options(prefix)
        except ValueError as error:
            self._status(str(error))
            return
        if not force and options == state.options:
            return
        state.generation += 1
        state.options, state.cursor, state.busy = options, None, False
        state.items.clear()
        state.stats_pending.clear()
        state.errors.clear()
        state.cursors.clear()
        self._table(prefix).clear()
        self.query_one(f"#{prefix}-inspector", Static).update("Searching…")
        self._load_page(prefix, first=True)

    def _load_page(self, prefix: str, *, first: bool = False):
        state = self.browsers[prefix]
        if state.busy or state.options is None or (not first and not state.cursor):
            return
        state.busy = True
        self.query_one(f"#{prefix}-more-btn", Button).disabled = True
        self._status(f"Searching {_BROWSER[prefix]}…")
        self.run_worker(self._fetch(prefix, state.generation, state.options, state.cursor),
                        group=f"search-{prefix}", exclusive=True)

    async def _fetch(self, prefix: str, generation: int, options: SearchOptions, cursor: str | None):
        try:
            page = await asyncio.to_thread(providers.search, _BROWSER[prefix], options, self.hw,
                                           self.max_context, cursor=cursor)
        except (OSError, ValueError, subprocess.SubprocessError) as error:
            state = self.browsers[prefix]
            if state.generation == generation:
                state.busy = False
                self.query_one(f"#{prefix}-more-btn", Button).disabled = state.cursor is None
                self._status(str(error))
                if not state.items:
                    self.query_one(f"#{prefix}-inspector", Static).update(Text(str(error)))
            return
        state = self.browsers[prefix]
        if state.generation != generation:
            return
        state.cursors.add(cursor)
        state.cursor = page.next_cursor if page.next_cursor not in state.cursors else None
        state.errors.update(page.errors)
        table = self._table(prefix)
        for item in page.items:
            key = f"{item.source}:{item.id}"
            if key in state.items:
                continue
            if prefix == "d" and (item.stats_resolved or item.source != "hf") and not providers.dataset_size_matches(item, options):
                continue
            state.items[key] = item
            if prefix == "m":
                tier = item.fit
                table.add_row(Text("[*]" if key in self.marked else ""), tier.score, Text(item.id),
                              fmt_params(item.model.params), tier.quant, _number(tier.total_gb, 2),
                              _number(tier.tok_s), _fit_badge(tier.verdict), _fmt_dls(item.downloads), item.task,
                              key=key)
            else:
                ident = f"{item.id} · {item.name}" if item.name else item.id
                table.add_row(Text(ident), item.source, item.rows_bucket or "-", item.size_label,
                              _fmt_dls(item.downloads), Text(item.task), key=key)
        if prefix == "d":
            self._enrich_visible_datasets()
        state.busy = False
        self.query_one(f"#{prefix}-more-btn", Button).disabled = state.cursor is None
        detail = f" · {'; '.join(sorted(state.errors))}" if state.errors else ""
        if self.active == prefix:
            self._status(f"{len(state.items)} {_BROWSER[prefix]} loaded" + detail)
        if not state.items:
            message = "No matches on this page. Press m for more." if state.cursor else "No matching results."
            if prefix == "m" and options.fits:
                message += " Turn off Fits to include models with unknown hardware requirements."
            self.query_one(f"#{prefix}-inspector", Static).update(Text(message + detail))

    @on(DatasetTable.Scrolled)
    def dataset_scrolled(self):
        if self.active == "d":
            self._enrich_visible_datasets()

    def _enrich_visible_datasets(self, highlighted: str | None = None):
        state = self.browsers["d"]
        table = self._table("d")
        start = int(table.scroll_y)
        keys = list(state.items)[start:start + max(6, table.size.height)]
        if highlighted:
            keys.insert(0, highlighted)
        for key in keys:
            item = state.items.get(key)
            if item and item.source == "hf" and not item.stats_resolved and key not in state.stats_pending:
                state.stats_pending.add(key)
                self.run_worker(self._enrich_dataset(key, item, state.generation), group="dataset-stats")

    async def _enrich_dataset(self, key: str, item: SearchItem, generation: int):
        future = providers.dataset_stats_future(item)
        stats = await asyncio.shield(asyncio.wrap_future(future))
        state = self.browsers["d"]
        if generation != state.generation or key not in state.items:
            return
        state.stats_pending.discard(key)
        result = providers.apply_dataset_stats(item, stats)
        table = self._table("d")
        if not providers.dataset_size_matches(result, state.options):
            del state.items[key]
            table.remove_row(key)
            self._enrich_visible_datasets()
            if not table.row_count:
                self.query_one("#d-inspector", Static).update("No matches on this page. Press m for more."
                                                            if state.cursor else "No results match the size filter.")
            return
        selected = self._selected("d")
        state.items[key] = result
        table.update_cell(key, "size", result.size_label, update_width=True)
        table.update_cell(key, "scale", result.rows_bucket, update_width=True)
        if selected and selected.id == item.id and selected.source == item.source:
            self._inspect_remote("d", result)

    @on(Input.Changed)
    @on(Select.Changed)
    @on(Checkbox.Changed)
    def filters_changed(self, event):
        widget_id = event.control.id or ""
        prefix, _, _ = widget_id.partition("-")
        if prefix == "l":
            self._render_local()
        elif prefix == self.active and prefix in self.browsers:
            state = self.browsers[prefix]
            if state.timer is not None:
                state.timer.stop()
            state.timer = self.set_timer(0.40, partial(self._start_search, prefix))

    @on(Input.Submitted)
    def input_submitted(self, event: Input.Submitted):
        prefix = (event.input.id or "").partition("-")[0]
        if prefix in self.browsers:
            self._start_search(prefix, force=True)
        if prefix == self.active:
            self._table(prefix).focus()

    @on(Button.Pressed)
    def button_pressed(self, event: Button.Pressed):
        prefix, _, action = (event.button.id or "").partition("-")
        if action == "search-btn":
            self._start_search(prefix, force=True)
        elif action == "more-btn":
            self._load_page(prefix)
        elif action == "pull-btn":
            self.action_pull_selected()
        elif action in {"scan-btn", "deps-btn"}:
            self._refresh_local(action)

    @on(DataTable.RowHighlighted)
    def row_highlighted(self, event: DataTable.RowHighlighted):
        prefix = (event.data_table.id or "").partition("-")[0]
        key = event.row_key.value
        if prefix == "l":
            if key in self.local_items:
                self._inspect_local(self.local_items[key])
            return
        if prefix not in self.browsers:
            return
        state = self.browsers[prefix]
        if item := state.items.get(key):
            self._inspect_remote(prefix, item)
            if prefix == "d":
                self._enrich_visible_datasets(key)
            remaining = event.data_table.row_count - event.cursor_row - 1
            if prefix == self.active and remaining <= 5:
                self._load_page(prefix)

    @on(DataTable.RowSelected)
    def row_selected(self, event: DataTable.RowSelected):
        if event.data_table.id in ("m-table", "d-table"):
            self.action_pull_selected()
        elif event.data_table.id == "l-table":
            item = self.local_items.get(event.row_key.value)
            if not item or item["status"] != "online":
                return
            if item["kind"] == "dataset":
                self.push_screen(PreviewModal(self.config, item["id"]))
            else:
                try:
                    self.push_screen(LaunchModal(runner.prepare(self.config, item["id"], self.hw, self.max_context)))
                except (ValueError, OSError) as error:
                    self._status(str(error))

    def _inspect_remote(self, prefix: str, item: SearchItem):
        lines = [item.id, "", f"Source  {item.source}", f"Task  {item.task or '—'}",
                 f"Disk  {item.size_label}", f"Downloads  {item.downloads:,}", f"Likes  {item.likes:,}",
                 f"Access  {'Gated' if item.gated else 'Open'}"]
        if item.note:
            lines += ["", item.note]
        if item.size_tags:
            lines += ["Available sizes  " + ", ".join(item.size_tags)]
        if item.pull_ref:
            lines += [f"Selected tag  {item.pull_ref}"]
        if prefix == "m" and providers.gguf_hint(item):
            lines += ["", "Press p to choose a GGUF quantization."]
        if item.fit:
            tier = item.fit
            lines += ["", f"Parameters  {fmt_params(item.model.params)}",
                      f"Active  {fmt_params(item.model.active_params)}",
                      f"Quant  {tier.quant}", f"Runtime  {_number(tier.total_gb, 2)} GiB",
                      f"Speed  {_number(tier.tok_s)} tok/s", f"Context  {self.max_context:,} tokens",
                      f"Fit  {tier.verdict}", f"Score  {tier.score}/100",
                      *[f"  {metric.title()}  {value}/100" for metric, value in tier.dimensions.items()]]
        elif item.rows_bucket:
            lines.append(f"Scale  {item.rows_bucket}")
        self.query_one(f"#{prefix}-inspector", Static).update(Text("\n".join(lines)))

    def action_mark(self):
        item = self._selected("m") if self.active == "m" else None
        if not item:
            return
        key = f"{item.source}:{item.id}"
        if key in self.marked:
            del self.marked[key]
        elif len(self.marked) < 6:
            self.marked[key] = item
        else:
            self._status("Up to six models can be marked.")
            return
        self._table("m").update_cell(key, "compare", Text("[*]" if key in self.marked else ""))
        count = len(self.marked)
        if count == 0:
            self._status("No models marked. Press C on a model to mark it for comparison.")
        elif count == 1:
            self._status("1 model marked. Mark another with C, then press V to compare.")
        else:
            self._status(f"{count} models marked. Press V to compare them.")

    def action_compare(self):
        if len(self.marked) < 2:
            self._status("Mark at least two models with C, then press V to compare.")
            return
        self.push_screen(CompareModal(list(self.marked.values())))

    def action_plan(self):
        if self.active == "m" and (item := self._selected("m")):
            self.push_screen(PlanModal(item, build_quant_plan(item.model, self.hw, self.max_context),
                                       self.max_context, self.config, self.hw))

    def action_pull_selected(self):
        if self.active not in self.browsers:
            return
        if self.pulling:
            self._status("A download is already in progress.")
            return
        if item := self._selected(self.active):
            kind = _BROWSER[self.active]
            self.push_screen(PullModal(kind, item, self.config, self.hw, self.max_context),
                             partial(self._begin_pull, kind, item))

    def _begin_pull(self, kind: str, item: SearchItem, request: PullRequest | None):
        if request is not None:
            self.pulling = True
            self.query_one("#pull-progress").display = True
            self._show_pull_progress(PullProgress(f"Preparing {item.id}…", stage="preparing"))
            self.run_worker(self._download(kind, item, request), group="download")

    def _show_pull_progress(self, update: PullProgress):
        if not self.pulling:
            return
        summary = " · ".join(part for part in (update.message, update.detail) if part)
        self.query_one("#pull-progress-text", Static).update(Text(summary))
        bar = self.query_one("#pull-progress-bar", ProgressBar)
        bar.update(total=update.total, progress=update.completed or 0)

    async def _download(self, kind: str, item: SearchItem, request: PullRequest):
        loop = asyncio.get_running_loop()

        def report(update: PullProgress) -> None:
            if not loop.is_closed():
                loop.call_soon_threadsafe(self._show_pull_progress, update)
        try:
            path = await asyncio.to_thread(providers.pull, kind, item, request.name, category=request.category,
                                           notes=request.notes, allow=request.allow, config=self.config, progress=report,
                                           hardware=self.hw, context=self.max_context,
                                           selection=request.selection, with_mmproj=request.with_mmproj)
        except (OSError, ValueError, sqlite3.Error, subprocess.SubprocessError, SystemExit) as error:
            self._status(f"Download failed · {error}")
        else:
            self._status(f"Downloaded and indexed {path}")
            self._refresh_local()
        finally:
            self.pulling = False
            self.query_one("#pull-progress").display = False

    def _refresh_local(self, action: str = ""):
        if action == "deps-btn" and self.config.projects_root is None:
            self._status("Set PROJECTS_ROOT or start DataHub with --projects-root to scan dependencies.")
            return
        if self.local_busy:
            if action:
                self._status("Working on the local catalog…")
            else:
                self.set_timer(0.3, self._refresh_local)
            return
        self.local_busy = True
        if action:
            self._status("Scanning projects…" if action == "deps-btn" else "Scanning disk…")
        self.run_worker(self._load_local(action), group="catalog")

    def _read_local(self, action: str) -> dict[str, dict]:
        if action == "scan-btn":
            catalog.cmd_scan(argparse.Namespace(deps=False, quiet=True, config=self.config))
        with catalog.database(self.config) as conn:
            if action == "deps-btn":
                catalog.refresh_usages(conn, self.config)
            usages = defaultdict(list)
            for row in conn.execute("SELECT * FROM usages ORDER BY project, file_path, line_no"):
                usages[row["item_type"], row["item_id"]].append(dict(row))
            return {
                f"{kind}:{row['id']}": dict(row, kind=kind, usages=usages[kind, row["id"]])
                for kind in ("dataset", "model")
                for row in conn.execute(f"SELECT * FROM {kind}s ORDER BY id")
            }

    async def _load_local(self, action: str):
        try:
            self.local_items = await asyncio.to_thread(self._read_local, action)
        except (OSError, sqlite3.Error, SystemExit) as error:
            self._status(str(error))
        else:
            self._render_local()
            if action:
                self._status(f"{len(self.local_items)} catalog items indexed")
        finally:
            self.local_busy = False
        self._render_hardware()

    def _render_hardware(self):
        hw = self.hw
        datasets = sum(item["kind"] == "dataset" for item in self.local_items.values())
        size = sum(item["size_bytes"] for item in self.local_items.values())
        banner = (f"{hw.chip}  ·  {hw.ram_gb:.1f} GiB RAM  ·  {hw.accelerator}  ·  "
                  f"{hw.vram_gb:.1f} GiB usable  ·  ~{hw.bandwidth_gb_s:g} GB/s\n"
                  f"{self.config.data_root}  ·  {datasets} datasets  ·  {len(self.local_items) - datasets} models"
                  f"  ·  {catalog.fmt_size(size)}")
        self.query_one("#hw-bar", Static).update(Text(banner))

    def _render_local(self):
        table = self._table("l")
        query = self.query_one("#l-query", Input).value.casefold().strip()
        orphans = self.query_one("#l-orphans", Checkbox).value
        table.clear()
        for key, item in self.local_items.items():
            if orphans and item["usages"]:
                continue
            if query not in f"{item['id']} {item['notes'] or ''} {item['rel_path']} {item['tags']} {item['status']} {item['source_adapter']}".casefold():
                continue
            note = (item["notes"] or "").replace("\n", " ")
            status = item["status"]
            label = Text(item["id"] + (f" [{status}]" if status != "online" else ""),
                         style="dim" if status != "online" else "")
            table.add_row(item["kind"], label, catalog.fmt_size(item["size_bytes"]),
                          len(item["usages"]), Text(note[:48]), key=key)
        if not table.row_count:
            self.query_one("#l-inspector", Static).update("No matching catalog items.")

    def _inspect_local(self, item: dict):
        lines = [item["id"], str(catalog.item_path(self.config, item)),
                 catalog.fmt_size(item["size_bytes"]), f"Status  {item['status']} · {item['source_adapter']}"]
        if item.get("notes"):
            lines += ["", f"Notes  {item['notes']}"]
        if item.get("source_url"):
            lines += [f"Source  {item['source_url']}"]
        try:
            schema = json.loads(item.get("schema_json") or "{}")
        except ValueError:
            schema = {}
        lines += ["", "Cached schema", json.dumps(schema, indent=2, ensure_ascii=False),
                  "", "Project usages"]
        lines += [f"{ref['project']} · {ref['file_path']}:{ref['line_no']}" for ref in item["usages"]] or ["None indexed"]
        self.query_one("#l-inspector", Static).update(Text("\n".join(lines)))
