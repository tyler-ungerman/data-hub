"""Full-screen data search, model comparison, and local catalog."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import shlex
import sqlite3
import subprocess
import tempfile
from collections import defaultdict
from dataclasses import dataclass, field, replace
from functools import partial
from pathlib import Path
from typing import ClassVar

from rich.text import Text
from textual import events, on
from textual.app import App, ComposeResult, SuspendNotSupported
from textual.binding import Binding
from textual.containers import Horizontal, HorizontalScroll, Vertical, VerticalScroll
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
    LoadingIndicator,
    ProgressBar,
    Select,
    Static,
    TabbedContent,
    TabPane,
)

from . import archive, catalog, gguf, mcp_install, preview, providers, runner
from ._branding import PRODUCT_NAME
from .config import DEFAULT_THEME, Config, folder_name, resolve_config
from .hardware import HardwareProfile, detect_hardware, parse_memory
from .progress import PullProgress
from .providers import SearchItem, SearchOptions
from .scoring import (
    ModelSpec,
    QuantTier,
    build_quant_plan,
    fmt_params,
    parse_parameters,
)
from .setup_ui import CACHE_NAMES, SetupView
from .themes import PALETTES, Palette


def _fit_badge(verdict: str, palette: Palette = PALETTES[DEFAULT_THEME]) -> Text:
    labels = {
        "FAST": ("● FAST", palette.success), "GOOD": ("◐ GOOD", palette.accent),
        "OK(CPU)": ("◐ CPU FIT", palette.accent), "TIGHT": ("▲ TIGHT", palette.warning),
        "SLOW(CPU)": ("▲ CPU SLOW", palette.warning), "TOO-BIG": ("✕ NO FIT", palette.error),
        "MAC-ONLY": ("✕ MAC ONLY", palette.error),
    }
    label, color = labels.get(verdict, ("○ UNKNOWN", palette.muted))
    return Text(label, style=f"bold {color}")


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


def _right(value: int | str) -> Text:
    return Text(str(value), justify="right", no_wrap=True)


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
    filename: str | None = None
    revision: str = "main"


class PullModal(ModalScreen[PullRequest | None]):
    BINDINGS: ClassVar = [Binding("escape", "cancel", "Cancel")]
    CSS = """
    PullModal { align: center middle; background: rgba(0, 0, 0, 0.8); }
    #modal-box {
        width: 74; max-width: 98%; height: auto; max-height: 95%;
        background: $surface; border: heavy $hub-border; padding: 0 2;
    }
    #modal-title { text-style: bold; padding-bottom: 1; }
    #modal-actions { height: 3; align: right middle; }
    #modal-actions Button { margin-left: 1; }
    #modal-error { color: $error; height: auto; }
    """

    def __init__(self, kind: str, item: SearchItem, config: Config,
                 hardware: HardwareProfile | None = None, max_context: int = 8192, *,
                 filename: str | None = None, revision: str = "main"):
        super().__init__()
        self.kind = kind
        self.config = config
        self.item = item
        self.hardware = hardware
        self.max_context = max_context
        self.gguf = filename is None and kind == "models" and providers.gguf_hint(item)
        self.repo: gguf.GGUFRepo | None = None
        self.filename, self.revision = filename, revision
        self.suggested_name = (providers.hub_file_folder(item, filename, revision) if filename
                               else providers.default_folder(item))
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
            if self.filename is not None:
                summary += f"\n{self.filename}\nRevision {self.revision}"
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
            if self.item.source == "hf" and not self.gguf and self.filename is None:
                yield Label("Allow file globs, separated by commas")
                yield Input(placeholder="Example: *.safetensors, *.json", id="modal-allow")
            yield Static("", id="modal-error")
            with Horizontal(id="modal-actions"):
                yield Button("Cancel [Esc]", id="btn-cancel")
                yield Button("Download & Index", variant="primary", id="btn-confirm", disabled=self.gguf)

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
        elif self.item.source == "hf" and self.filename is None:
            patterns = self.query_one("#modal-allow", Input).value.split(",")
            allow = [part.strip() for part in patterns if part.strip()] or None
        try:
            folder_name(name)
            if category:
                folder_name(category)
        except ValueError as error:
            self.query_one("#modal-error", Static).update(Text(str(error)))
            return
        self.dismiss(PullRequest(name, category, notes, allow, selection, with_mmproj, self.filename, self.revision))


class RepoFilesModal(ModalScreen[tuple[providers.HubFile, str] | None]):
    BINDINGS: ClassVar = [Binding("escape", "close", "Close")]
    CSS = """
    RepoFilesModal { align: center middle; background: rgba(0, 0, 0, 0.8); }
    #repo-box {
        width: 95%; height: 85%; border: heavy $hub-border; padding: 1 2; background: $surface;
    }
    #repo-title { text-style: bold; height: auto; }
    #repo-controls, #repo-actions { height: 3; }
    #repo-controls Input, #repo-controls Select { width: 1fr; min-width: 10; }
    #repo-actions { align: right middle; }
    #repo-table { height: 1fr; }
    #repo-detail, #repo-status { height: auto; }
    """

    def __init__(self, item: SearchItem):
        super().__init__()
        self.item = item
        self.revision = "main"
        self.snapshot: providers.HubFiles | None = None
        self.displayed_files: dict[str, providers.HubFile] = {}

    def compose(self) -> ComposeResult:
        with Vertical(id="repo-box"):
            yield Static(Text(f"Repository files · {self.item.id}"), id="repo-title")
            with Horizontal(id="repo-controls"):
                yield Select([("Branch · main", "main")], allow_blank=False, value="main", id="repo-revisions")
                yield Input(placeholder="Branch, tag, or commit SHA · Enter", id="repo-revision")
            yield Input(placeholder="Filter paths…", id="repo-filter")
            yield Checkbox("Checkpoints only", value=True, id="repo-checkpoints")
            yield DataTable(cursor_type="row", id="repo-table")
            yield Static(id="repo-detail")
            yield Static(id="repo-status")
            with Horizontal(id="repo-actions"):
                yield Button("Close [Esc]", id="repo-close")
                yield Button("Review pull [Enter]", id="repo-pull", variant="primary", disabled=True)

    def on_mount(self) -> None:
        table = self.query_one("#repo-table", DataTable)
        table.add_columns("Format", "Size", "Path")
        table.focus()
        self._load_revision("main")
        self.run_worker(self._load_history(), group="repo-history")

    async def _load_history(self) -> None:
        chooser = self.query_one("#repo-revisions", Select)
        try:
            history = await asyncio.to_thread(providers.hf_model_revisions, self.item.id)
        except (OSError, ValueError):
            chooser.tooltip = "History unavailable. Enter a branch, tag, or commit manually."
            return
        options = {"main": "Branch · main"}
        for entry in history:
            if entry.kind == "Commit":
                label = f"{entry.date} · {entry.ref[:8]} · {entry.title}"
            else:
                label = f"{entry.kind} · {entry.title or entry.ref}"
            options[entry.ref] = label
        options.setdefault(self.revision, self.revision)
        chooser.set_options((Text(label), revision) for revision, label in options.items())
        chooser.value = self.revision

    def _load_revision(self, revision: str) -> None:
        self.revision, self.snapshot = revision, None
        self._render_files()
        self.query_one("#repo-status", Static).update(Text(f"Loading {revision}…"))
        self.run_worker(self._fetch_files(revision), group="repo-files", exclusive=True)

    async def _fetch_files(self, revision: str) -> None:
        try:
            self.snapshot = await asyncio.to_thread(providers.hf_model_files, self.item.id, revision)
        except (OSError, ValueError) as error:
            self.query_one("#repo-status", Static).update(Text(f"Cannot load {revision} · {error}"))
            return
        self._render_files()

    def _render_files(self) -> None:
        table = self.query_one("#repo-table", DataTable)
        table.clear()
        self.displayed_files.clear()
        self._inspect(None)
        if self.snapshot is None:
            return
        term = self.query_one("#repo-filter", Input).value.casefold().strip()
        checkpoints_only = self.query_one("#repo-checkpoints", Checkbox).value
        for file in self.snapshot.files:
            if term not in file.path.casefold() or checkpoints_only and not file.is_checkpoint:
                continue
            self.displayed_files[file.path] = file
            size = catalog.fmt_size(file.size_bytes) if file.size_bytes is not None else "—"
            table.add_row(file.format, size, Text(file.path), key=file.path)
        status = f"{self.revision} · {self.snapshot.commit[:12]} · {len(self.displayed_files)} of {len(self.snapshot.files)} files"
        self.query_one("#repo-status", Static).update(Text(status))
        if self.displayed_files:
            self._inspect(next(iter(self.displayed_files.values())))

    def _inspect(self, file: providers.HubFile | None) -> None:
        gguf_file = bool(file and file.path.casefold().endswith(".gguf"))
        self.query_one("#repo-pull", Button).disabled = not (file and file.is_checkpoint and not gguf_file)
        detail = file.path if file else ""
        if file and file.size_bytes is not None:
            detail += f" · {file.size_bytes:,} bytes"
        if gguf_file:
            detail += " · Use the quant picker to pull complete GGUF bundles."
        self.query_one("#repo-detail", Static).update(Text(detail))

    @on(Select.Changed, "#repo-revisions")
    def change_revision(self, event: Select.Changed) -> None:
        if event.value is not Select.BLANK and event.value == event.select.value and event.value != self.revision:
            self._load_revision(str(event.value))

    @on(Input.Submitted, "#repo-revision")
    def enter_revision(self, event: Input.Submitted) -> None:
        if revision := event.value.strip():
            self._load_revision(revision)

    @on(Input.Changed, "#repo-filter")
    @on(Checkbox.Changed, "#repo-checkpoints")
    def filter_files(self) -> None:
        self._render_files()

    @on(DataTable.RowHighlighted, "#repo-table")
    def highlight_file(self, event: DataTable.RowHighlighted) -> None:
        self._inspect(self.displayed_files.get(event.row_key.value))

    @on(DataTable.RowSelected, "#repo-table")
    @on(Button.Pressed, "#repo-pull")
    def choose_file(self, event: DataTable.RowSelected | Button.Pressed) -> None:
        event.stop()
        table = self.query_one("#repo-table", DataTable)
        if self.snapshot and table.row_count:
            key = table.coordinate_to_cell_key(table.cursor_coordinate).row_key.value
            file = self.displayed_files.get(key)
            if file and file.is_checkpoint and not file.path.casefold().endswith(".gguf"):
                self.dismiss((file, self.snapshot.commit))

    @on(Button.Pressed, "#repo-close")
    def action_close(self) -> None:
        self.dismiss(None)


class ResultsModal(ModalScreen[None]):
    BINDINGS: ClassVar = [Binding("escape", "close", "Close")]
    CSS = """
    ResultsModal { align: center middle; background: rgba(0, 0, 0, 0.8); }
    #result-box { width: 94%; height: 80%; background: $surface; border: heavy $hub-border; padding: 0 1; }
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
    def __init__(self, item: SearchItem, tiers: list[QuantTier], max_context: int, config: Config, hardware,
                 *, local_id: str | None = None, palette: Palette = PALETTES[DEFAULT_THEME]):
        super().__init__()
        self.item, self.config, self.hardware, self.max_context = item, config, hardware, max_context
        self.local_id = local_id
        self.heading = f"Quantization plan · {item.id} · {max_context:,} context tokens"
        self.columns = ("Quant", "Weights GiB", "Runtime GiB", "Tokens/s", "Quality", "Fit")
        self.rows = [
            (tier.quant, _number(tier.weights_gb, 2), _number(tier.total_gb, 2),
             _number(tier.tok_s), f"{tier.quality}%", _fit_badge(tier.verdict, palette))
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
        if self.local_id is not None:
            return runner.prepare(self.config, self.local_id, self.hardware, self.max_context)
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
    BINDINGS: ClassVar = [Binding("escape", "close", "Close"), Binding("s", "serve_model", "Serve", show=False)]
    CSS = """
    LaunchModal { align: center middle; background: rgba(0, 0, 0, 0.8); }
    #launch-box { width: 90%; height: auto; padding: 1 2; background: $surface; border: heavy $hub-border; }
    """

    def __init__(self, launch: runner.Launch, serve: runner.Launch | None = None):
        super().__init__()
        self.launch = launch
        self.serve = serve

    def compose(self) -> ComposeResult:
        with Vertical(id="launch-box"):
            yield Static(Text(self.launch.command()))
            yield Static(id="launch-status")
            with Horizontal(classes="preview-actions"):
                yield Button("Launch [Enter]", id="launch-model")
                if self.serve:
                    yield Button("Serve [s]", id="serve-model")
                yield Button("Copy Command", id="copy-command")

    def action_close(self):
        self.dismiss()

    @on(Button.Pressed, "#launch-model")
    def run_model(self):
        self._execute(self.launch)

    @on(Button.Pressed, "#serve-model")
    def action_serve_model(self) -> None:
        if self.serve:
            self._execute(self.serve)

    def _execute(self, launch: runner.Launch) -> None:
        try:
            with self.app.suspend():
                launch.start()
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
    #preview-box { width: 94%; height: 85%; padding: 1; background: $surface; border: heavy $hub-border; }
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
_TABS = {"tab-models": "m", "tab-datasets": "d", "tab-local": "l", "tab-setup": "s"}
_CHIPS = {
    "m": {"all": "All", "fits": "Fits Hardware", "code": "Coding", "vlm": "Vision / VLM",
          "thinking": "Reasoning", "gguf": "GGUF", "ollama": "Ollama"},
    "d": {"all": "All", "small": "< 1 GB", "vision": "Vision", "finance": "Finance", "nlp": "NLP",
          "tabular": "Tabular", "parquet": "Parquet"},
    "l": {"all": "All", "models": "Models", "datasets": "Datasets", "offline": "Offline", "caches": "Discovered Caches"},
}
_COLUMNS = {
    "m": (("compare", "★"), ("score", "Score"), ("name", "Model"), ("params", "Params"), ("quant", "Quant"),
          ("ram", "RAM"), ("speed", "tok/s"), ("fit", "Fit"), ("downloads", "Downloads"), ("task", "Task")),
    "d": (("name", "Dataset"), ("source", "Source"), ("scale", "Rows / Scale"), ("size", "Size"),
          ("downloads", "Downloads"), ("task", "Task")),
    "l": (("type", "Type"), ("name", "Catalog ID"), ("size", "Size"), ("status", "Status"), ("origin", "Origin"),
          ("refs", "Refs"), ("notes", "Notes")),
}
_WIDE_ONLY = {"m": {"params", "speed", "downloads", "task"}, "d": {"downloads", "task"}, "l": {"refs", "notes"}}
_ORIGINS = {**CACHE_NAMES, "managed": "Managed", "registered": "Registered", "hf_cache": "HF Cache"}


class BrowseTable(DataTable):
    class Scrolled(Message):
        """The visible browser rows may have changed."""

        def __init__(self, table: DataTable):
            super().__init__()
            self.table = table

    def watch_scroll_y(self, old_value: float, new_value: float) -> None:
        super().watch_scroll_y(old_value, new_value)
        if self.is_mounted and int(old_value) != int(new_value):
            self.post_message(self.Scrolled(self))


class HelpModal(ModalScreen[None]):
    BINDINGS: ClassVar = [Binding("escape", "close", "Close"), Binding("question_mark", "close", "Close", show=False)]
    CSS = """
    HelpModal { align: center middle; background: rgba(0, 0, 0, 0.65); }
    #help-box { width: 76; max-width: 95%; height: auto; max-height: 92%; background: $surface;
                border: solid $hub-border; padding: 1 2; }
    #help-heading { color: $accent; text-style: bold; height: 2; }
    """

    def compose(self) -> ComposeResult:
        with VerticalScroll(id="help-box"):
            yield Static(f"{PRODUCT_NAME} keyboard guide", id="help-heading")
            yield Static(Text(
                "Hardware fit\n"
                "● FAST · Fits comfortably with high estimated throughput.\n"
                "◐ GOOD · Fits comfortably at a more modest speed.\n"
                "▲ TIGHT · Close to the memory limit. Try a smaller quant or shorter context.\n"
                "✕ NO FIT · Exceeds available memory. ○ UNKNOWN means details are missing.\n\n"
                "Quantization reduces weight size. Q4_K_M is a useful balance, Q8_0 is near-lossless, "
                "and IQ4_XS is a compact option. Memory and speed are estimates.\n\n"
                "1–4 / ← →  Switch tabs      /  Search        ↑ ↓  Move through results\n"
                "Tab  Next control           Esc  Back        ?  Help       ,  Setup\n"
                "Enter  Open selected item   p  Pull          f  Repository files\n"
                "c  Mark for comparison      v  Compare       x  Quant plan\n"
                "y  Copy command or loader   i  Verify        r  Refresh    q  Quit\n"
                "Scroll for more results · m fetches the next page · Shift + ← → scrolls columns"
            ))
            yield Button("Close [Esc]", id="help-close")

    def action_close(self) -> None:
        self.dismiss()

    @on(Button.Pressed, "#help-close")
    def close_button(self) -> None:
        self.dismiss()


def _chips(prefix: str) -> ComposeResult:
    with HorizontalScroll(classes="chips"):
        for key, label in _CHIPS[prefix].items():
            yield Button(label, id=f"{prefix}-chip-{key}", classes="-selected" if key == "all" else None)


def _shell_command(argv: list[str]) -> str:
    if os.name == "nt":
        # PowerShell literals also protect wildcard and interpolation characters.
        return " ".join("'" + part.replace("'", "''") + "'" if not part.isascii()
                        or any(char.isspace() or char in "'`$&;|<>*?[](){}\"#" for char in part) else part
                        for part in argv)
    return shlex.join(argv)


def dataset_loader(path: Path) -> str:
    file = repr(path.as_posix())
    extension = path.suffix.casefold()
    if extension == ".parquet":
        loader = f"pd.read_parquet({file})"
    elif extension in {".jsonl", ".ndjson"}:
        loader = f"pd.read_json({file}, lines=True)"
    else:
        loader = f"pd.read_csv({file}" + (", sep='\\t'" if extension == ".tsv" else "") + ")"
    return f"import pandas as pd\n\ndf = {loader}\n"


def _cached_schema(item: dict) -> dict:
    try:
        return json.loads(item.get("schema_json") or "{}")
    except ValueError:
        return {}


class DataHubApp(App[None]):
    TITLE = PRODUCT_NAME
    BINDINGS: ClassVar = [
        Binding("1", "switch_tab('tab-models')", "Models"),
        Binding("2", "switch_tab('tab-datasets')", "Datasets"),
        Binding("3", "switch_tab('tab-local')", "Local"),
        Binding("4,comma", "switch_tab('tab-setup')", "Setup", show=False),
        Binding("left", "step_tab(-1)", "Previous tab", show=False, priority=True),
        Binding("right", "step_tab(1)", "Next tab", show=False, priority=True),
        Binding("shift+left", "scroll_results(-1)", "Scroll results left", show=False),
        Binding("shift+right", "scroll_results(1)", "Scroll results right", show=False),
        Binding("/", "focus_search", "Search"),
        Binding("escape", "focus_results", "Results", show=False),
        Binding("m", "more", "Next page", show=False),
        Binding("p", "pull_selected", "Pull"),
        Binding("f", "browse_files", "Files"),
        Binding("c", "mark", "Mark", tooltip="Mark or unmark a model for this session’s comparison"),
        Binding("v", "compare", "Compare", tooltip="Compare two or more marked models side by side"),
        Binding("x", "plan", "Quant plan", tooltip="Compare memory, speed, and fit across quantization options"),
        Binding("y", "copy_selection", "Copy"),
        Binding("i", "verify_selection", "Verify", show=False),
        Binding("question_mark", "help", "Help"),
        Binding("r", "refresh_active", "Refresh", show=False),
        Binding("q", "quit", "Quit"),
    ]

    CSS = """
    Screen { background: $background; color: $hub-text; }
    #telemetry { dock: top; height: 2; background: $surface; padding: 0 1; }
    #hw-bar { width: 1fr; height: 1; }
    #telemetry-status { width: auto; height: 1; }
    #telemetry.-compact { layout: vertical; }
    #telemetry.-compact Static { width: 100%; }
    #tabs, #tabs > ContentSwitcher, #tabs TabPane { height: 1fr; }
    #tabs TabPane { padding: 0 1; }
    Tabs { background: $surface; height: 2; }
    Tab { padding: 0 1; color: $hub-muted; }
    Tab.-active { background: $hub-selection; color: $hub-text; text-style: bold; }
    Underline > .underline--bar { color: $accent; }
    .filter-bar { height: 3; align: left middle; }
    .filter-bar Input, .filter-bar Select { margin-right: 1; }
    .filter-bar Select { width: 19; }
    .filter-bar Checkbox { background: $background; border: none; margin-right: 1; padding: 0 1; }
    .filter-bar Button { margin-right: 1; min-width: 9; }
    .q-input { width: 1fr; min-width: 12; }
    .gb-input { width: 12; }
    .chips { height: 2; scrollbar-size-horizontal: 0; align: left top; }
    .chips Button, .inspector-actions Button {
        width: auto; min-width: 0; min-height: 1; height: 1; border: none;
        padding: 0 1; margin-right: 1; background: $surface; color: $hub-text;
    }
    .chips Button.-selected, .inspector-actions Button.-primary { background: $hub-selection; color: $hub-text; }
    .chips Button:focus, .inspector-actions Button:focus { background: $hub-selection; text-style: underline; }
    .chips Button:hover, .inspector-actions Button:hover { background: $hub-selection; }
    .split-body { height: 1fr; }
    .split-body DataTable {
        width: 2fr; height: 1fr; min-height: 0; background: $background;
        border: solid $hub-border;
    }
    DataTable:focus { border: solid $accent; }
    DataTable > .datatable--header { background: $surface; color: $hub-text; text-style: bold; }
    DataTable > .datatable--odd-row { background: $background; }
    DataTable > .datatable--even-row { background: $surface; }
    DataTable > .datatable--cursor { background: $hub-selection; color: $hub-text; }
    .inspector {
        width: 1fr; min-width: 23; max-width: 56; height: 1fr; margin-left: 1;
        background: $surface; border: solid $hub-border; padding: 0 1;
    }
    .inspector-title { height: 2; text-style: bold; color: $hub-text; border-bottom: solid $hub-border; }
    .inspector-body { height: 1fr; }
    .inspector-actions { height: 2; scrollbar-size-horizontal: 0; }
    #l-actions { height: 4; }
    .inspector-actions Button { background: $background; }
    Screen.-narrow .split-body { layout: vertical; }
    Screen.-narrow .split-body DataTable, Screen.-narrow .inspector {
        width: 100%; max-width: 100%; min-width: 0; margin: 0;
    }
    Screen.-narrow .filter-bar Select { width: 14; }
    .preview-actions { height: 3; }
    #pull-progress { height: 2; background: $surface; padding: 0 1; }
    #pull-progress-text, #pull-progress-bar { height: 1; }
    #status-line { height: 1; background: $surface; padding: 0 1; }
    #status-bar { width: 1fr; height: 1; color: $hub-muted; }
    #page-spinner { height: 1; width: 5; background: $surface; }
    Footer { background: $surface; }
    """

    def __init__(self, memory: str | float | None = None, max_context: int = 8192, *,
                 config: Config | None = None):
        super().__init__()
        self.config = config or resolve_config()
        if self.config.theme not in PALETTES:
            self.config = replace(self.config, theme=DEFAULT_THEME)
        for name, palette in PALETTES.items():
            self.register_theme(palette.theme(name))
        self.theme = self.config.theme
        for name in self.available_themes.keys() - PALETTES.keys():
            self.unregister_theme(name)
        self.hw = detect_hardware(memory)
        self.max_context = max_context
        self.active = "m"
        self.browsers = {prefix: BrowserState() for prefix in _BROWSER}
        self.marked: dict[str, SearchItem] = {}
        self.local_items: dict[str, dict] = {}
        self.local_busy = False
        self.pulling = False
        self.compact = False
        self.chips = dict.fromkeys(("m", "d", "l"), "all")
        self.formats = dict.fromkeys(("m", "d"), "")
        self.agent_states: list[mcp_install.Result] | None = None
        self._catalog_temp: tempfile.TemporaryDirectory | None = None
        self._catalog_read: asyncio.Task | None = None
        self._catalog_generation = 0
        self._catalog_config = self.config

    def compose(self) -> ComposeResult:
        with Horizontal(id="telemetry"):
            yield Static(id="hw-bar")
            yield Static(id="telemetry-status")

        with TabbedContent(id="tabs", initial="tab-models"):
            # --- TAB 1: MODELS ---
            with TabPane("[1] Models", id="tab-models"):
                uc_opts = [("All Use Cases", "")] + [(k, k) for k in sorted(providers.MODEL_USE_CASES)]
                src_opts = [("Hugging Face", "hf"), ("Ollama", "ollama"), ("All Sources", "all")]
                with Horizontal(classes="filter-bar"):
                    yield Input(placeholder="Search models (name, arch, keyword)...", id="m-query", classes="q-input")
                    yield Select(uc_opts, value="", allow_blank=False, id="m-usecase")
                    yield Select(src_opts, value="hf", allow_blank=False, id="m-source")
                yield from _chips("m")
                with Horizontal(classes="filter-bar secondary"):
                    yield Select([(label, key) for key, label in list(providers.SORTS.items())], value="downloads", allow_blank=False, id="m-sort")
                    yield Input(placeholder="Max GB", id="m-maxgb", classes="gb-input")
                    yield Checkbox("Fits", id="m-fits", tooltip="Show only models with a confirmed hardware fit.")
                    yield Checkbox("Ungated", value=True, id="m-ungated")
                    yield Button("Search", variant="primary", id="m-search-btn")
                with Horizontal(classes="split-body"):
                    yield BrowseTable(cursor_type="row", zebra_stripes=True, id="m-table")
                    with Vertical(classes="inspector"):
                        yield Static("Model Inspector", classes="inspector-title")
                        with VerticalScroll(classes="inspector-body"):
                            yield Static("Select a model to inspect hardware fit & details.", id="m-inspector")
                        with HorizontalScroll(classes="inspector-actions"):
                            yield Button("[p] Pull Best Fit", id="m-pull-btn", classes="-primary")
                            yield Button("[f] Repo files", id="m-files-btn", disabled=True)
                        with HorizontalScroll(classes="inspector-actions"):
                            yield Button("[x] Quant Plan", id="m-plan-btn")
                            yield Button("[v] Compare", id="m-compare-btn")

            # --- TAB 2: DATASETS ---
            with TabPane("[2] Datasets", id="tab-datasets"):
                duc_opts = [("All Domains", "")] + [(k, k) for k in sorted(providers.DATASET_USE_CASES)]
                dsrc_opts = [("Hugging Face", "hf"), ("OpenML", "openml"), ("Kaggle", "kaggle"), ("All Sources", "all")]
                dsize_opts = [("Any Scale", "")] + [(k, k) for k in providers.DATASET_SIZE_MAP]
                with Horizontal(classes="filter-bar"):
                    yield Input(placeholder="Search datasets (topic, domain, name)...", id="d-query", classes="q-input")
                    yield Select(duc_opts, value="", allow_blank=False, id="d-usecase")
                    yield Select(dsrc_opts, value="hf", allow_blank=False, id="d-source")
                    yield Select(dsize_opts, value="", allow_blank=False, id="d-size")
                yield from _chips("d")
                with Horizontal(classes="filter-bar secondary"):
                    yield Select([(label, key) for key, label in providers.SORTS.items() if key != "score"], value="downloads", allow_blank=False, id="d-sort")
                    yield Input(placeholder="Max GB", id="d-maxgb", classes="gb-input")
                    yield Checkbox("Ungated", value=True, id="d-ungated")
                    yield Button("Search", variant="primary", id="d-search-btn")
                with Horizontal(classes="split-body"):
                    yield BrowseTable(cursor_type="row", zebra_stripes=True, id="d-table")
                    with Vertical(classes="inspector"):
                        yield Static("Dataset Inspector", classes="inspector-title")
                        with VerticalScroll(classes="inspector-body"):
                            yield Static("Select a dataset to inspect details.", id="d-inspector")
                        with HorizontalScroll(classes="inspector-actions"):
                            yield Button("[p] Pull Dataset", id="d-pull-btn", classes="-primary")

            # --- TAB 3: LOCAL CATALOG ---
            with TabPane("[3] Local (0)", id="tab-local"):
                with Horizontal(classes="filter-bar"):
                    yield Input(placeholder="Filter by ID, category, or note…", id="l-query", classes="q-input")
                    yield Checkbox("Orphans only", value=False, id="l-orphans")
                    yield Button("Re-Scan Disk", variant="primary", id="l-scan-btn")
                    yield Button("Scan Project Deps", id="l-deps-btn")
                yield from _chips("l")
                with Horizontal(classes="split-body"):
                    yield DataTable(cursor_type="row", zebra_stripes=True, id="l-table")
                    with Vertical(classes="inspector"):
                        yield Static("Catalog Schema & Usages", classes="inspector-title")
                        with VerticalScroll(classes="inspector-body"):
                            yield Static("Select any local dataset or model.", id="l-inspector")
                        with Vertical(id="l-actions"):
                            with HorizontalScroll(classes="inspector-actions"):
                                yield Button("[Enter] Open", id="l-open-btn", classes="-primary")
                                yield Button("[i] Verify", id="l-verify-btn")
                                yield Button("[x] Quant Plan", id="l-plan-btn")
                            with HorizontalScroll(classes="inspector-actions"):
                                yield Button("[y] Copy", id="l-copy-btn")

            with TabPane("[4] Setup", id="tab-setup"):
                yield SetupView(self.config)

        with Vertical(id="pull-progress"):
            yield Static(id="pull-progress-text")
            yield ProgressBar(total=None, show_eta=False, id="pull-progress-bar")
        with Horizontal(id="status-line"):
            yield Static("Ready · ? for help", id="status-bar")
            yield LoadingIndicator(id="page-spinner")
        yield Footer()

    def on_mount(self):
        self.query_one("#pull-progress").display = False
        self.query_one("#page-spinner").display = False
        self.query_one("#l-actions").display = False
        self._responsive(self.size.width, force=True)
        self.query_one("#m-table", DataTable).focus()
        self._render_hardware()
        self.refresh_agent_status()
        self._refresh_local()
        self._start_search("m")

    async def on_unmount(self) -> None:
        for state in self.browsers.values():
            if state.timer is not None:
                state.timer.stop()
        if self._catalog_temp is not None:
            if self._catalog_read is not None:
                # The worker may finish its SQLite read after the screen closes.
                await asyncio.gather(self._catalog_read, return_exceptions=True)
            self._catalog_temp.cleanup()

    def on_resize(self, event: events.Resize) -> None:
        if self.is_mounted and self.query("#m-table"):
            self._responsive(event.size.width)

    def _status(self, message: str):
        for status in self.query("#status-bar").results(Static):
            status.update(Text(message))

    @property
    def palette(self) -> Palette:
        return PALETTES.get(self.theme, PALETTES[DEFAULT_THEME])

    def _responsive(self, width: int, *, force: bool = False) -> None:
        self.screen.set_class(width < 72, "-narrow")
        self.query_one("#telemetry").set_class(width < 128, "-compact")
        self.query_one(SetupView).set_class(width < 102, "-compact")
        compact = width < 110
        if compact == self.compact and not force:
            return
        self.compact = compact
        for prefix, columns in _COLUMNS.items():
            table = self._table(prefix)
            row = table.cursor_row
            table.clear(columns=True)
            for key, label in columns:
                if not compact or key not in _WIDE_ONLY[prefix]:
                    table.add_column(label, key=key)
            if prefix == "l":
                self._render_local()
            else:
                for key, item in self.browsers[prefix].items.items():
                    self._add_remote_row(prefix, key, item)
            if table.row_count:
                table.move_cursor(row=min(row, table.row_count - 1))

    def _table(self, prefix: str) -> DataTable:
        return self.query_one(f"#{prefix}-table", DataTable)

    def _row_key(self, prefix: str) -> str | None:
        table = self._table(prefix)
        if not table.row_count:
            return None
        return table.coordinate_to_cell_key(table.cursor_coordinate).row_key.value

    def _selected(self, prefix: str) -> SearchItem | None:
        return self.browsers[prefix].items.get(self._row_key(prefix))

    def check_action(self, action: str, parameters: tuple[object, ...]) -> bool | None:
        if action == "step_tab":
            focused = self.focused
            return not isinstance(self.screen, ModalScreen) and (
                focused is None or not any(isinstance(widget, Input) or isinstance(widget, Select) and widget.expanded
                                           for widget in (focused, *focused.ancestors))
            )
        if action == "scroll_results":
            return not isinstance(self.screen, ModalScreen) and isinstance(self.focused, DataTable)
        if action in {"mark", "compare"}:
            return self.active == "m"
        if action == "plan":
            if self.active == "l" and self.query("#l-table"):
                return (self.local_items.get(self._row_key("l")) or {}).get("kind") == "model"
            return self.active == "m"
        if action == "copy_selection":
            return self.active in {"m", "d", "l"} and not isinstance(self.screen, ModalScreen)
        if action == "verify_selection":
            return self.active == "l" and not isinstance(self.screen, ModalScreen)
        if action == "browse_files":
            return self.active == "m" and not isinstance(self.screen, ModalScreen)
        if action in {"more", "pull_selected"}:
            return self.active in self.browsers
        return super().check_action(action, parameters)

    def action_switch_tab(self, tab: str):
        self.query_one("#tabs", TabbedContent).active = tab
        if tab == "tab-setup":
            self.query_one("#setup-theme", Select).focus()
        else:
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
        self._set_spinner()

    def action_focus_results(self):
        if isinstance(self.screen, ModalScreen) or self.active == "s":
            return
        self._table(self.active).focus()

    def action_focus_search(self):
        self.query_one("#setup-path-value" if self.active == "s" else f"#{self.active}-query", Input).focus()

    def action_more(self):
        if self.active in self.browsers:
            self._load_page(self.active)

    def action_refresh_active(self):
        if self.active == "l":
            self._refresh_local()
        elif self.active in self.browsers:
            self._start_search(self.active, force=True)
        else:
            self.refresh_agent_status()

    def action_help(self) -> None:
        if not isinstance(self.screen, ModalScreen):
            self.push_screen(HelpModal())

    def _options(self, prefix: str) -> SearchOptions:
        def select(key: str) -> str:
            return str(self.query_one(f"#{prefix}-{key}", Select).value)

        def checked(key: str) -> bool:
            return self.query_one(f"#{prefix}-{key}", Checkbox).value

        limit = self.query_one(f"#{prefix}-maxgb", Input).value.strip()
        return SearchOptions(query=self.query_one(f"#{prefix}-query", Input).value.strip(),
                             use_case=select("usecase"), source=select("source"), sort=select("sort"),
                             max_gb=parse_memory(limit) if limit else None, ungated=checked("ungated"),
                             fits=prefix == "m" and checked("fits"), size=select("size") if prefix == "d" else "",
                             format=self.formats[prefix])

    def _apply_chip(self, prefix: str, chip: str) -> None:
        self.chips[prefix] = chip
        for key in _CHIPS[prefix]:
            self.query_one(f"#{prefix}-chip-{key}").set_class(key == chip, "-selected")
        if prefix == "l":
            self._render_local()
            return
        if prefix == "m":
            self.query_one("#m-fits", Checkbox).value = chip == "fits"
            self.query_one("#m-usecase", Select).value = chip if chip in {"code", "vlm", "thinking"} else ""
            self.query_one("#m-source", Select).value = "ollama" if chip == "ollama" else "hf"
            self.formats["m"] = "gguf" if chip == "gguf" else ""
        else:
            self.query_one("#d-usecase", Select).value = chip if chip in {"vision", "finance", "nlp", "tabular"} else ""
            self.query_one("#d-source", Select).value = "hf"
            self.query_one("#d-maxgb", Input).value = "0.93" if chip == "small" else ""
            self.formats["d"] = "parquet" if chip == "parquet" else ""
        self._start_search(prefix)

    def _start_search(self, prefix: str, *, force: bool = False):
        state = self.browsers[prefix]
        if state.timer is not None:
            state.timer.stop()
            state.timer = None
        if not self.query(f"#{prefix}-maxgb"):
            return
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
        if prefix == "m":
            self.query_one("#m-files-btn", Button).disabled = True
        self.query_one(f"#{prefix}-inspector", Static).update("Searching…")
        self._load_page(prefix, first=True)

    def _set_spinner(self) -> None:
        state = self.browsers.get(self.active)
        for spinner in self.query("#page-spinner"):
            spinner.display = bool(state and state.busy)

    def _initial_target(self) -> int:
        return max(60, self.size.height + 20)

    def _load_page(self, prefix: str, *, first: bool = False, fill: bool = False):
        state = self.browsers[prefix]
        if state.busy or state.options is None or (not first and not state.cursor):
            return
        state.busy = True
        self._set_spinner()
        if self.active == prefix:
            self._status(f"Searching {_BROWSER[prefix]}…" if first else "Loading more…")
        self.run_worker(self._fetch(prefix, state.generation, state.options, state.cursor, fill=first or fill),
                        group=f"search-{prefix}", exclusive=True)

    def _add_remote_row(self, prefix: str, key: str, item: SearchItem) -> None:
        table = self._table(prefix)
        if prefix == "m":
            tier = item.fit
            cells = {
                "compare": Text("[*]" if key in self.marked else ""), "score": _right(tier.score),
                "name": Text(item.id), "params": _right(fmt_params(item.model.params)),
                "quant": tier.quant, "ram": _right(_number(tier.total_gb)), "speed": _right(_number(tier.tok_s)),
                "fit": _fit_badge(tier.verdict, self.palette), "downloads": _right(_fmt_dls(item.downloads)),
                "task": Text(item.task),
            }
        else:
            ident = f"{item.id} · {item.name}" if item.name else item.id
            cells = {"name": Text(ident), "source": item.source, "scale": _right(item.rows_bucket or "-"),
                     "size": _right(item.size_label), "downloads": _right(_fmt_dls(item.downloads)), "task": Text(item.task)}
        table.add_row(*(cells[column.value] for column in table.columns), key=key)

    async def _fetch(self, prefix: str, generation: int, options: SearchOptions, cursor: str | None, *, fill: bool):
        state = self.browsers[prefix]
        try:
            while True:
                page = await asyncio.to_thread(providers.search, _BROWSER[prefix], options, self.hw,
                                               self.max_context, cursor=cursor, page_size=60)
                if state.generation != generation or not self.query(f"#{prefix}-table"):
                    return
                state.cursors.add(cursor)
                state.cursor = page.next_cursor if page.next_cursor not in state.cursors else None
                state.errors.update(page.errors)
                for item in page.items:
                    key = f"{item.source}:{item.id}"
                    if key in state.items:
                        continue
                    if prefix == "d" and (item.stats_resolved or item.source != "hf") and not providers.dataset_size_matches(item, options):
                        continue
                    state.items[key] = item
                    self._add_remote_row(prefix, key, item)
                if prefix == "d":
                    self._enrich_visible_datasets()
                if not state.cursor or not fill or len(state.items) >= self._initial_target():
                    break
                cursor = state.cursor
                if self.active == prefix:
                    self._status(f"{len(state.items)} {_BROWSER[prefix]} loaded · Loading more…")
        except (OSError, ValueError, subprocess.SubprocessError) as error:
            if state.generation == generation:
                state.errors.add(str(error))
        finally:
            if state.generation == generation:
                state.busy = False
                self._set_spinner()
        if state.generation != generation or not self.query(f"#{prefix}-table"):
            return
        detail = f" · {'; '.join(sorted(state.errors))}" if state.errors else ""
        if self.active == prefix:
            self._status(f"{len(state.items)} {_BROWSER[prefix]} loaded" + detail)
            if item := self._selected(prefix):
                self._inspect_remote(prefix, item)
        if not state.items:
            message = "No matching results."
            if state.cursor:
                message += " Press m to retry the next page."
            if prefix == "m" and options.fits:
                message += " Turn off Fits to include models with unknown hardware requirements."
            self.query_one(f"#{prefix}-inspector", Static).update(Text(message + detail))

    def _maybe_load_more(self, prefix: str, last_row: int) -> None:
        table = self._table(prefix)
        if self.active == prefix and table.row_count and table.row_count - last_row <= 12:
            self._load_page(prefix)

    @on(BrowseTable.Scrolled)
    def browser_scrolled(self, event: BrowseTable.Scrolled) -> None:
        prefix = (event.table.id or "").partition("-")[0]
        if self.active != prefix:
            return
        if prefix == "d":
            self._enrich_visible_datasets()
        self._maybe_load_more(prefix, int(event.table.scroll_y) + event.table.size.height - 2)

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
        if generation != state.generation or key not in state.items or not self.query("#d-table"):
            return
        state.stats_pending.discard(key)
        result = providers.apply_dataset_stats(item, stats)
        table = self._table("d")
        if not providers.dataset_size_matches(result, state.options):
            del state.items[key]
            table.remove_row(key)
            self._enrich_visible_datasets()
            if not table.row_count:
                self.query_one("#d-inspector", Static).update("Looking for datasets within the size limit…"
                                                            if state.cursor else "No results match the size filter.")
            if self.active == "d" and state.cursor and not state.errors and table.row_count < self._initial_target():
                self._load_page("d", fill=True)
            return
        selected = self._selected("d")
        state.items[key] = result
        table.update_cell(key, "size", _right(result.size_label), update_width=True)
        table.update_cell(key, "scale", _right(result.rows_bucket), update_width=True)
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
                state.timer = None
            try:
                if state.options == self._options(prefix):
                    return
            except ValueError:
                pass  # The debounced action reports invalid filters.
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
        elif action.startswith("chip-"):
            self._apply_chip(prefix, action.removeprefix("chip-"))
        elif action == "pull-btn":
            self.action_pull_selected()
        elif action == "files-btn":
            self.action_browse_files()
        elif action == "plan-btn":
            self.action_plan()
        elif action == "compare-btn":
            self.action_compare()
        elif action == "open-btn":
            self._open_local()
        elif action == "copy-btn":
            self.action_copy_selection()
        elif action == "verify-btn":
            self.action_verify_selection()
        elif action in {"scan-btn", "deps-btn"}:
            self._refresh_local(action)

    @on(DataTable.RowHighlighted)
    def row_highlighted(self, event: DataTable.RowHighlighted):
        prefix = (event.data_table.id or "").partition("-")[0]
        key = event.row_key.value
        if prefix == "l":
            if key in self.local_items:
                self._inspect_local(self.local_items[key])
                self.refresh_bindings()
            return
        if prefix not in self.browsers:
            return
        state = self.browsers[prefix]
        if item := state.items.get(key):
            self._inspect_remote(prefix, item)
            if prefix == "d":
                self._enrich_visible_datasets(key)
            self._maybe_load_more(prefix, event.cursor_row)

    @on(DataTable.RowSelected)
    def row_selected(self, event: DataTable.RowSelected):
        if event.data_table.id in ("m-table", "d-table"):
            self.action_pull_selected()
        elif event.data_table.id == "l-table":
            self._open_local(event.row_key.value)

    def _open_local(self, key: str | None = None) -> None:
        item = self.local_items.get(key or self._row_key("l"))
        if not item or item["status"] != "online":
            if item:
                self._status(f"{item['id']} is {item['status']}. View its cached details in the Inspector.")
            return
        if item["kind"] == "dataset":
            self.push_screen(PreviewModal(self._catalog_config, item["id"]))
            return
        try:
            launch = runner.prepare(self._catalog_config, item["id"], self.hw, self.max_context)
            serve = runner.prepare(self._catalog_config, item["id"], self.hw, self.max_context, serve=True)
        except (SystemExit, ValueError, OSError, sqlite3.Error) as error:
            self._status(str(error))
        else:
            self.push_screen(LaunchModal(launch, serve))

    def _verdict(self, tier: QuantTier) -> Text:
        badge = _fit_badge(tier.verdict, self.palette)
        result = Text()
        result.append_text(badge)
        result.append("\n")
        memory = tier.total_gb
        safe = self.hw.comfortable_gb or self.hw.vram_gb
        speed = f" at about {tier.tok_s:g} tok/s" if tier.tok_s is not None else ""
        if memory is None or tier.verdict == "UNKNOWN":
            result.append("This result does not report enough detail to estimate hardware fit.")
            return result
        if tier.verdict == "MAC-ONLY":
            result.append("This build targets Apple Silicon. Look for a compatible GGUF or another backend.")
        elif tier.verdict == "TOO-BIG":
            result.append(f"Needs about {memory:g} GiB at {tier.quant}. Try a smaller quant or shorter context.")
        elif tier.verdict == "TIGHT" or safe and memory > safe:
            result.append(f"{tier.quant} needs about {memory:g} GiB. Try a smaller quant to leave room for other apps.")
        elif tier.verdict == "SLOW(CPU)":
            result.append(f"{tier.quant} uses about {memory:g} GiB and may run slowly on this CPU{speed}.")
        else:
            headroom = f" Leaves {max(0, safe - memory):.1f} GiB of safe headroom." if safe else ""
            result.append(f"Runs {'fast ' if tier.verdict == 'FAST' else ''}on your {self.hw.chip} with "
                          f"{tier.quant}{speed}, using about {memory:g} GiB.{headroom}")
        if safe:
            ratio = memory / safe
            filled = min(10, max(0, round(ratio * 10)))
            result.append("\n")
            result.append("█" * filled + "░" * (10 - filled), style=badge.style)
            result.append(f" {ratio:.0%} of {safe:g} GiB safe RAM")
        return result

    def _inspect_remote(self, prefix: str, item: SearchItem):
        panel = Text(item.id + "\n\n", style=self.palette.text)
        if prefix == "m":
            self.query_one("#m-files-btn", Button).disabled = item.source != "hf"
            if item.fit:
                panel.append_text(self._verdict(item.fit))
                panel.append(f"\n\nParameters   {fmt_params(item.model.params)}"
                             f"\nContext      {self.max_context:,} tokens"
                             f"\nFit score    {item.fit.score}/100")
            if providers.gguf_hint(item):
                panel.append("\n\nPress p to choose a GGUF quantization.", style=self.palette.accent)
            if item.pull_ref:
                panel.append(f"\nSelected tag   {item.pull_ref}")
            panel.append(f"\nDownload Size  {item.size_label}")
        else:
            rows = f"{item.num_rows:,} rows" + ("+" if item.partial else "") if item.num_rows is not None else item.rows_bucket
            summary = [part for part in (rows, f"{item.columns:,} columns" if item.columns else "",
                                         item.size_label if item.disk_bytes is not None else "") if part and part != "-"]
            panel.append(" · ".join(summary) if summary else "Dataset details are loading or unavailable.", style="bold")
            if rows and item.num_rows is not None and item.rows_bucket and rows != item.rows_bucket:
                rows += f" ({item.rows_bucket})"
            panel.append(f"\n\nDownload Size   {item.size_label}\nRows / Scale    {rows or 'Unknown'}")
            if item.columns:
                panel.append("\nPreview         SQL after download for supported table files")
        panel.append(f"\nSource         {item.source}\nTask           {item.task or 'Unspecified'}"
                     f"\nPopularity     {item.downloads:,} downloads · {item.likes:,} likes"
                     f"\nLicense / Access  {item.license or 'Unspecified'} · {'Gated' if item.gated else 'Open'}")
        if item.note:
            panel.append("\n\n" + item.note, style=self.palette.muted)
        self.query_one(f"#{prefix}-inspector", Static).update(panel)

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
                                       self.max_context, self._catalog_config, self.hw, palette=self.palette))
        elif self.active == "l" and (row := self.local_items.get(self._row_key("l"))) and row["kind"] == "model":
            schema = _cached_schema(row)
            params, active = parse_parameters(row["id"])
            spec = ModelSpec(row["id"], schema.get("params") or params, active,
                             disk_bytes=row["size_bytes"], quantization=schema.get("quant", ""))
            item = SearchItem("local", row["id"], model=spec)
            self.push_screen(PlanModal(item, build_quant_plan(spec, self.hw, self.max_context),
                                       self.max_context, self._catalog_config, self.hw,
                                       local_id=row["id"], palette=self.palette))

    def copy_text(self, text: str, message: str) -> None:
        self.run_worker(self._copy_text(text, message), group="clipboard")

    async def _copy_text(self, text: str, message: str) -> None:
        try:
            await asyncio.to_thread(mcp_install.copy_text, text)
        except (OSError, ValueError):
            self.copy_to_clipboard(text)
        self.notify(message)

    def action_copy_selection(self) -> None:
        if self.active in self.browsers and (item := self._selected(self.active)):
            model = self.active == "m"
            ident = f"ollama:{item.pull_ref}" if item.source == "ollama" and item.pull_ref else item.id
            command = ["dhub", "pull" if model else "pull-dataset", ident]
            if not model:
                options = self.browsers["d"].options
                category = "kaggle" if item.source == "kaggle" else options.use_case if options else ""
                command.extend(("--category", category or "datasets"))
            self.copy_text(_shell_command(command), "Copied pull command")
        elif self.active == "l" and (row := self.local_items.get(self._row_key("l"))):
            self.run_worker(self._copy_local(row), group="local-copy")

    async def _copy_local(self, row: dict) -> None:
        if row["status"] != "online":
            self.notify(f"{row['id']} is {row['status']}.", severity="warning")
            return
        try:
            if row["kind"] == "dataset":
                files = await asyncio.to_thread(preview.dataset_files, self._catalog_config, row["id"])
                text, message = dataset_loader(files[0]), "Copied Python loader snippet"
            else:
                serve = not _cached_schema(row).get("ollama_model")
                launch = await asyncio.to_thread(runner.prepare, self._catalog_config, row["id"], self.hw,
                                                 self.max_context, serve=serve)
                text, message = _shell_command(launch.argv), "Copied model command"
        except (OSError, ValueError, sqlite3.Error, SystemExit) as error:
            self.notify(str(error), severity="error")
        else:
            self.copy_text(text, message)

    def action_verify_selection(self) -> None:
        if self.active == "l" and (row := self.local_items.get(self._row_key("l"))):
            self.run_worker(self._verify(row["id"]), group="verify", exclusive=True)

    async def _verify(self, ident: str) -> None:
        self._status(f"Verifying {ident}…")
        try:
            report, = await asyncio.to_thread(archive.verify, self._catalog_config, ident)
        except (OSError, sqlite3.Error, ValueError, SystemExit) as error:
            self.notify(str(error), severity="error")
        else:
            self._status(f"{ident} · verification {report['status']}")
            self.notify(f"{ident} · {report['status']}",
                        severity="warning" if report["status"] in {"missing", "changed"} else "information")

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

    def action_browse_files(self) -> None:
        item = self._selected("m") if self.active == "m" else None
        if item and item.source == "hf":
            self.push_screen(RepoFilesModal(item), partial(self._review_file_pull, item))

    def _review_file_pull(self, item: SearchItem, selected: tuple[providers.HubFile, str] | None) -> None:
        if selected is None or self.pulling:
            return
        file, revision = selected
        self.push_screen(PullModal("models", item, self.config, self.hw, self.max_context,
                                   filename=file.path, revision=revision), partial(self._begin_pull, "models", item))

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
                                           selection=request.selection, with_mmproj=request.with_mmproj,
                                           filename=request.filename, revision=request.revision)
        except (OSError, ValueError, sqlite3.Error, subprocess.SubprocessError, SystemExit) as error:
            self._status(f"Download failed · {error}")
        else:
            self._status(f"Downloaded and indexed {path}")
            self._refresh_local()
        finally:
            self.pulling = False
            self.query_one("#pull-progress").display = False

    def _refresh_local(self, action: str = ""):
        if not self.query("#l-table"):
            return
        if action == "deps-btn" and self.config.projects_root is None:
            self._status("Add a Projects root in Setup before scanning dependencies.")
            return
        if self.local_busy:
            if action:
                self._status("Working on the local catalog…")
            else:
                self.set_timer(0.3, self._refresh_local)
            return
        self.local_busy = True
        if action:
            labels = {"deps-btn": "Scanning projects…", "scan-btn": "Scanning disk…",
                      "discover": "Discovering local caches…"}
            self._status(labels[action])
        active = self.config
        temporary = not active.db_path.is_file() and action not in {"scan-btn", "deps-btn"}
        if temporary:
            if self._catalog_temp is None:
                self._catalog_temp = tempfile.TemporaryDirectory(prefix="datahub-session-")
            session_db = Path(self._catalog_temp.name) / f"{hash(active.data_root)}.db"
            active = replace(active, catalog_file=session_db)
        first_discovery = temporary and not active.db_path.exists()
        adopt_session = not temporary and self._catalog_config.catalog_file is not None
        self.run_worker(self._load_local(action, active, self._catalog_generation, first_discovery or adopt_session),
                        group="catalog")

    @staticmethod
    def _read_local(action: str, config: Config, discover_on_open: bool) -> dict[str, dict]:
        if action == "scan-btn":
            catalog.cmd_scan(argparse.Namespace(deps=False, quiet=True, config=config))
        if action == "discover" or discover_on_open:
            catalog.cmd_scan(argparse.Namespace(discovery_only=True, quiet=True, config=config))
        with catalog.database(config) as conn:
            if action == "deps-btn":
                catalog.refresh_usages(conn, config)
            usages = defaultdict(list)
            for row in conn.execute("SELECT * FROM usages ORDER BY project, file_path, line_no"):
                usages[row["item_type"], row["item_id"]].append(dict(row))
            return {
                f"{kind}:{row['id']}": dict(row, kind=kind, usages=usages[kind, row["id"]])
                for kind in ("dataset", "model")
                for row in conn.execute(f"SELECT * FROM {kind}s ORDER BY id")
            }

    async def _load_local(self, action: str, config: Config, generation: int, discover_on_open: bool):
        self._catalog_read = asyncio.create_task(asyncio.to_thread(self._read_local, action, config, discover_on_open))
        try:
            rows = await asyncio.shield(self._catalog_read)
        except (OSError, ValueError, sqlite3.Error, SystemExit) as error:
            self._status(str(error))
        else:
            if generation == self._catalog_generation and self.query("#l-table"):
                self._catalog_config = config
                self.local_items = rows
                self._render_local()
                if action:
                    self._status(f"{len(rows)} catalog items indexed")
        finally:
            self.local_busy = False
        if self.query(SetupView):
            self._render_hardware()
            self.query_one(SetupView).refresh_storage(self.config, self.local_items)

    def rescan_caches(self) -> None:
        self._refresh_local("discover")

    def apply_settings(self, config: Config) -> None:
        previous = self.config
        self.config = config
        if config.data_root != previous.data_root:
            self._catalog_generation += 1
            self._catalog_config = config
            self.local_items.clear()
            self._render_local()
            self._refresh_local()
        if config.theme != previous.theme:
            self.theme = config.theme
            self._responsive(self.size.width, force=True)
            if self.active in self.browsers and (item := self._selected(self.active)):
                self._inspect_remote(self.active, item)
        self.query_one(SetupView).refresh_storage(config, self.local_items)
        self._render_hardware()

    def refresh_agent_status(self) -> None:
        self.run_worker(self._load_agent_status(), group="agent-status", exclusive=True)

    async def _load_agent_status(self) -> None:
        try:
            self.agent_states = await asyncio.to_thread(mcp_install.user_client_status)
        except (OSError, ValueError) as error:
            self.notify(str(error), severity="error")
            return
        if self.query(SetupView):
            self.query_one(SetupView).show_agents(self.agent_states)
            self._render_hardware()

    def _render_hardware(self):
        hw = self.hw
        palette = self.palette
        datasets = sum(item["kind"] == "dataset" for item in self.local_items.values())
        models = len(self.local_items) - datasets
        memory_label = "Unified" if hw.accelerator == "apple_silicon" else "RAM"
        safe = hw.comfortable_gb or hw.vram_gb
        brand = Text(PRODUCT_NAME.upper(), style=f"bold {palette.accent}")
        brand.append(f"  {hw.chip} · {hw.ram_gb:g} GiB {memory_label} · {safe:g} GiB Safe · {hw.bandwidth_gb_s:g} GB/s",
                     style=palette.text)
        self.query_one("#hw-bar", Static).update(brand)
        wired = sum(item.configured and not item.error for item in self.agent_states or ())
        mcp = f"{wired} {'agent' if wired == 1 else 'agents'}" if wired else "checking" if self.agent_states is None else "not wired"
        status = Text()
        status.append(f" {datasets} datasets · {models} models ", style=f"{palette.text} on {palette.background}")
        status.append(f"  MCP: {mcp}  ", style=palette.success if wired else palette.muted)
        status.append(f" {palette.label} ", style=f"{palette.text} on {palette.selection}")
        self.query_one("#telemetry-status", Static).update(status)
        self.query_one("#tabs", TabbedContent).get_tab("tab-local").label = Text(f"[3] Local ({len(self.local_items)})")

    def _render_local(self):
        table = self._table("l")
        query = self.query_one("#l-query", Input).value.casefold().strip()
        orphans = self.query_one("#l-orphans", Checkbox).value
        chip = self.chips["l"]
        selected = self._row_key("l")
        table.clear()
        selected_row = 0
        for key, item in self.local_items.items():
            status = item["status"]
            origin = item["source_adapter"]
            kind = item["kind"]
            if ((orphans and item["usages"]) or (chip == "models" and kind != "model")
                    or (chip == "datasets" and kind != "dataset") or (chip == "offline" and status != "offline")
                    or (chip == "caches" and origin not in CACHE_NAMES)):
                continue
            if query not in f"{item['id']} {item['notes'] or ''} {item['rel_path']} {item['tags']} {status} {origin}".casefold():
                continue
            symbol, color = {"online": ("●", self.palette.success), "offline": ("○", self.palette.muted),
                             "archived": ("◫", self.palette.warning)}.get(status, ("○", self.palette.muted))
            cells = {
                "type": kind.title(), "name": Text(item["id"], style="dim" if status != "online" else ""),
                "size": _right(catalog.fmt_size(item["size_bytes"])), "status": Text(f"{symbol} {status}", style=color),
                "origin": Text(_ORIGINS.get(origin, origin), style=self.palette.muted),
                "refs": _right(len(item["usages"])), "notes": Text((item["notes"] or "").replace("\n", " ")[:48]),
            }
            if key == selected:
                selected_row = table.row_count
            table.add_row(*(cells[column.value] for column in table.columns), key=key)
        if table.row_count:
            table.move_cursor(row=selected_row)
            if item := self.local_items.get(self._row_key("l")):
                self._inspect_local(item)
        else:
            self.query_one("#l-actions").display = False
            notice = "No matching catalog items." if self.local_items else "Your catalog is empty. Press 4 to add storage or discover caches."
            self.query_one("#l-inspector", Static).update(Text(notice))

    def _inspect_local(self, item: dict):
        online = item["status"] == "online"
        dataset = item["kind"] == "dataset"
        self.query_one("#l-actions").display = True
        open_button = self.query_one("#l-open-btn", Button)
        open_button.label = Text("[Enter] Preview & SQL" if dataset else "[Enter] Launch / Serve")
        open_button.disabled = not online
        copy = self.query_one("#l-copy-btn", Button)
        copy.label = Text("[y] Copy Python Snippet" if dataset else "[y] Copy Run Command")
        copy.disabled = not online
        self.query_one("#l-verify-btn", Button).display = dataset
        self.query_one("#l-plan-btn", Button).display = not dataset
        origin = _ORIGINS.get(item["source_adapter"], item["source_adapter"])
        lines = [item["id"], "", f"{origin} · {item['status'].capitalize()} · {catalog.fmt_size(item['size_bytes'])}",
                 str(catalog.item_path(self._catalog_config, item))]
        if item.get("notes"):
            lines += ["", f"Notes  {item['notes']}"]
        if item.get("source_url"):
            lines += [f"Source  {item['source_url']}"]
        schema = _cached_schema(item)
        if tables := schema.get("tables"):
            lines += ["", "Cached tables"]
            for name, metadata in list(tables.items())[:4]:
                columns = metadata.get("columns") or metadata.get("fields") or {}
                rows = f" · {metadata['rows']:,} rows" if isinstance(metadata.get("rows"), int) else ""
                lines.append(f"{name} · {len(columns)} columns{rows}")
                if columns:
                    lines.append("  " + ", ".join(list(columns)[:8]))
        elif schema.get("format") == "gguf":
            context = schema.get("context_length")
            lines += ["", "GGUF model",
                      f"Architecture   {schema.get('architecture', 'Unknown')}",
                      f"Native context  {f'{context:,} tokens' if isinstance(context, int) else 'Unknown'}",
                      f"Quantization   {schema.get('quant', 'Unknown')}",
                      f"Vision projector  {schema.get('mmproj') or 'None'}"]
        elif schema:
            lines += ["", "Cached schema", json.dumps(schema, indent=2, ensure_ascii=False)]
        lines += ["", "Project references"]
        lines += [f"{ref['project']} · {ref['file_path']}:{ref['line_no']}" for ref in item["usages"]] or ["None indexed"]
        self.query_one("#l-inspector", Static).update(Text("\n".join(lines)))
