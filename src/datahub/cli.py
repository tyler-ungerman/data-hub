"""Command-line entry points for search, downloads, and the local catalog."""

from __future__ import annotations

import argparse
import json
import math
import sqlite3
import subprocess
import sys
import tarfile
from dataclasses import asdict
from time import monotonic

from rich.console import Console
from rich.progress import BarColumn, Progress, TaskProgressColumn, TextColumn

from . import __version__, catalog, providers
from ._branding import PRODUCT_NAME, TAGLINE
from .config import create_directories, resolve_config, save_config, shell_exports
from .hardware import detect_hardware, parse_memory
from .progress import PullProgress
from .providers import SearchItem, SearchOptions
from .scoring import fmt_params


def _positive_int(text: str) -> int:
    value = int(text)
    if value <= 0:
        raise argparse.ArgumentTypeError("must be greater than zero")
    return value


def _positive_float(text: str) -> float:
    value = float(text)
    if not math.isfinite(value) or value <= 0:
        raise argparse.ArgumentTypeError("must be finite and greater than zero")
    return value


def _memory(text: str) -> float:
    try:
        return parse_memory(text)
    except ValueError as error:
        raise argparse.ArgumentTypeError(str(error)) from error


def _hw(args: argparse.Namespace) -> None:
    hw = detect_hardware(args.memory)
    if args.json:
        print(json.dumps(asdict(hw), indent=2))
        return
    print(f"{hw.chip} · {hw.cpu_cores} CPU cores · {hw.os_name} {hw.arch}")
    print(f"RAM {hw.ram_gb:.1f} GiB · {hw.accelerator}"
          f"{f' ({hw.gpu_name})' if hw.gpu_name else ''}")
    print(f"Usable {hw.vram_gb:.1f} GiB · comfortable {hw.comfortable_gb:.1f} GiB"
          f" · estimated bandwidth {hw.bandwidth_gb_s:g} GB/s")
    print(hw.notes)


def _search(args: argparse.Namespace) -> None:
    models = args.kind == "models"
    hw = detect_hardware(args.memory) if models else None
    options = SearchOptions(**{key: getattr(args, key) for key in SearchOptions.__dataclass_fields__
                               if hasattr(args, key)})
    items = []
    seen, errors, visited = set(), set(), set()
    cursor = args.cursor
    if not args.json:
        if models:
            print(f"{'MODEL':<48} {'PARAMS':>8} {'QUANT':<10} {'RAM GiB':>8} {'TOK/S':>8} {'SCORE':>5}  {'FIT':<10} {'PULLS':>10} TASK")
        else:
            print(f"{'DATASET':<58} {'DOWNLOADS':>10}  {'SIZE':>11}  {'SCALE':<15} TASK")
    while len(items) < args.limit and cursor not in visited:
        visited.add(cursor)
        page = providers.search(args.kind, options, hw, args.max_context, cursor=cursor,
                                page_size=min(50, args.limit - len(items)))
        page_items = page.items if models else providers.resolve_dataset_page(page.items, options)
        for item in page_items:
            key = (item.source, item.id)
            if key not in seen:
                items.append(item)
                seen.add(key)
        for error in page.errors:
            if error not in errors:
                print(error, file=sys.stderr)
                errors.add(error)
        cursor = page.next_cursor
        if args.one_page or cursor is None:
            break
    if options.sort == "score":
        items.sort(key=lambda item: item.fit.score, reverse=True)
    if args.json:
        payload = [asdict(item) for item in (items if args.one_page else items[:args.limit])]
        print(json.dumps({"items": payload, "next_cursor": cursor} if args.one_page else payload, indent=2))
    else:
        for item in items[:args.limit]:
            if models:
                fit = item.fit
                ram = f"{fit.total_gb:.2f}" if fit.total_gb is not None else "—"
                speed = f"{fit.tok_s:.1f}" if fit.tok_s is not None else "—"
                print(f"{item.id:<48} {fmt_params(item.model.params):>8} {fit.quant:<10} {ram:>8} "
                      f"{speed:>8} {fit.score:>5}  {fit.verdict:<10} {item.downloads:>10,} {item.task}")
            else:
                name = f"{item.id} ({item.name})" if item.name else item.id
                print(f"{name:<58} {item.downloads:>10,}  {item.size_label:>11}  {item.rows_bucket or '-':<15} {item.task}")
        if not items:
            print("No results.")
            if models and options.fits:
                print("Search without --fits to include models with unknown hardware requirements.", file=sys.stderr)


def _pull(args: argparse.Namespace) -> None:
    prefix, sep, _ = args.id.partition(":")
    source = prefix if sep and prefix in providers.SOURCES[args.kind] else "hf"
    ident = args.id.removeprefix("hf:") if source == "hf" else args.id
    quant = getattr(args, "quant", None)
    with_mmproj = getattr(args, "with_mmproj", True)
    list_quants = getattr(args, "list_quants", False)
    list_files = getattr(args, "list_files", False)
    list_revisions = getattr(args, "list_revisions", False)
    filename = getattr(args, "filename", None)
    hw = None
    if args.kind == "models" and source == "hf":
        from . import gguf

        ident, separator, suffix = ident.partition(":")
        if separator and not suffix:
            raise ValueError("Provide a quant after ':' or omit the colon")
        if suffix and quant and suffix.casefold() != quant.casefold():
            raise ValueError("The repo suffix and --quant specify different variants")
        quant = quant or suffix or None
        if list_files or list_revisions:
            _list_model_repository(ident, args.revision, args.json, list_revisions)
            return
        hw = detect_hardware(args.memory)
        if list_quants:
            plan = gguf.resolve_gguf_bundles(ident, hw, args.max_context, revision=args.revision, with_mmproj=with_mmproj)
            if getattr(args, "json", False):
                print(json.dumps(asdict(plan), indent=2))
            else:
                print(f"{'Quant':<13} {'Shards':>6} {'Disk Size':>10} {'Est RAM':>11} {'Est tok/s':>10}  {'Fit':<10}  Recommended")
                for bundle in plan.bundles:
                    size = catalog.fmt_size(bundle.size_bytes) if bundle.size_bytes is not None else "—"
                    ram = f"{bundle.fit.total_gb:.2f} GiB" if bundle.fit.total_gb is not None else "—"
                    speed = f"{bundle.fit.tok_s:g}" if bundle.fit.tok_s is not None else "—"
                    print(f"{bundle.quant:<13} {len(bundle.shards):>6} {size:>10} {ram:>11} {speed:>10}  "
                          f"{bundle.fit.verdict:<10}  {'yes' if bundle.recommended else '—'}")
                for projector in plan.projectors:
                    size = catalog.fmt_size(projector.size_bytes) if projector.size_bytes is not None else "unknown size"
                    print(f"Projector  {projector.path} ({size})")
                for warning in plan.warnings:
                    print(warning, file=sys.stderr)
                if not plan.bundles:
                    print("No complete GGUF bundles found.")
            return
    elif list_quants or list_files or list_revisions:
        raise ValueError("Repository listings require a Hugging Face model")
    if getattr(args, "json", False):
        raise ValueError("--json requires --list-quants, --list-files, or --list-revisions")
    item = SearchItem(source, ident)
    console = Console(stderr=True)
    bar = Progress(
        TextColumn("{task.description}", markup=False),
        BarColumn(),
        TaskProgressColumn(),
        TextColumn("{task.fields[detail]}", markup=False),
        console=console,
    )
    task = None
    label = ""
    terminal = console.is_terminal
    last_report = monotonic()
    pending_summary = ""
    printed_summary = ""

    def display(update: PullProgress) -> None:
        nonlocal task, label, last_report, pending_summary, printed_summary
        if update.stage != "transfer":
            bar.stop()
            if pending_summary and pending_summary != printed_summary:
                console.print(pending_summary, markup=False, highlight=False)
            console.print(update.message, markup=False, highlight=False)
        elif terminal:
            if task is None or label != update.message:
                if task is not None:
                    bar.remove_task(task)
                label = update.message
                task = bar.add_task(label, total=update.total, detail=update.detail)
                bar.start()
            bar.update(task, completed=update.completed or 0, total=update.total, detail=update.detail)
        else:
            pending_summary = update.detail or update.message
            now = monotonic()
            if now - last_report >= 5 and pending_summary != printed_summary:
                console.print(pending_summary, markup=False, highlight=False)
                printed_summary = pending_summary
                last_report = now

    try:
        path = providers.pull(args.kind, item, args.name,
                              category=getattr(args, "category", ""), notes=args.notes,
                              allow=args.allow, revision=args.revision, config=args.config,
                              progress=display, native_progress=terminal, hardware=hw, context=args.max_context,
                              quant=quant, with_mmproj=with_mmproj, filename=filename)
    finally:
        bar.stop()
    print(f"Downloaded and indexed {path}")


def _list_model_repository(ident: str, revision: str, output_json: bool, revisions: bool) -> None:
    if revisions:
        history = providers.hf_model_revisions(ident, revision)
        if output_json:
            print(json.dumps([asdict(entry) for entry in history], indent=2))
        else:
            for entry in history:
                print(f"{entry.kind:<7} {entry.ref}  {entry.date}  {entry.title}".rstrip())
        return
    result = providers.hf_model_files(ident, revision)
    if output_json:
        print(json.dumps(asdict(result), indent=2))
        return
    print(f"{ident}  {revision} ({result.commit})")
    print(f"{'Size':>10}  {'Format':<12} File")
    for file in result.files:
        size = catalog.fmt_size(file.size_bytes) if file.size_bytes is not None else "—"
        print(f"{size:>10}  {file.format:<12} {file.path}")


def _tui(args: argparse.Namespace) -> None:
    from .tui import DataHubApp

    DataHubApp(memory=args.memory, max_context=args.max_context, config=args.config).run()


def _init(args: argparse.Namespace) -> None:
    config = args.config
    create_directories(config)
    with catalog.database(config):
        pass
    print(f"Data root ready at {config.data_root}")
    print(f"SQLite catalog at {config.db_path}")
    if args.save_config:
        print(f"Saved configuration to {save_config(config)}")
    print("\nOptional shell settings")
    print("\n".join(shell_exports(config)))


def _feature_command(args: argparse.Namespace) -> None:
    config, command = args.config, args.cmd
    if command in {"peek", "query"}:
        from . import preview
        result = (preview.peek(config, args.id, relative=args.file, limit=args.rows) if command == "peek"
                  else preview.query(config, args.id, args.sql, limit=args.limit))
        preview.print_result(result, args.json)
        return
    if command in {"run", "serve"}:
        from . import runner
        launch = runner.prepare(config, args.id, detect_hardware(args.memory),
                                args.context or args.max_context, serve=command == "serve", prompt=args.prompt,
                                host=getattr(args, "host", "127.0.0.1"), port=getattr(args, "port", 8080))
        if args.dry_run:
            print(launch.command())
        else:
            launch.start()
        return
    if command == "export-ollama":
        from . import runner

        runner.export_ollama(config, args.id, args.name, dry_run=args.dry_run)
        return
    if command in {"remotes", "push", "pull-remote"}:
        from . import remotes
        if command == "remotes":
            for name, remote in config.remotes.items():
                print(f"{name}  {remote.get('type', '-')}  {remote.get('target', '-')}")
        else:
            print(remotes.transfer(config, args.id, args.remote, dry_run=args.dry_run,
                                   pull=command == "pull-remote", destination=getattr(args, "destination", None)))
        return

    from . import archive
    if command == "archive":
        print(f"Archived {args.id} to {archive.archive(config, args.id)}")
    elif command == "restore":
        print(f"Restored {args.id} to {archive.restore(config, args.id)}")
    elif command == "verify":
        reports = archive.verify(config, args.id, update=args.update)
        if args.json:
            print(json.dumps(reports, indent=2))
        else:
            for report in reports:
                print(f"{report['id']}  {report['status']}  {report.get('sha256', '')}".rstrip())
                for key in ("missing", "added", "modified"):
                    if report.get(key):
                        print(f"  {key}: {', '.join(report[key])}")
        if any(report["status"] in {"changed", "missing"} for report in reports):
            raise SystemExit(1)
    else:
        report = archive.dedup(config)
        if args.json:
            print(json.dumps(report, indent=2))
        else:
            print(f"{report['reclaimable_gb']:.3f} GiB potentially reclaimable")
            for group in report["groups"]:
                print(f"{catalog.fmt_size(group['reclaimable_bytes'])}  " + " | ".join(group["paths"]))


def _mcp(args: argparse.Namespace) -> None:
    if args.mcp_command in (None, "serve"):
        from . import mcp_server

        config = resolve_config(data_root=getattr(args, "data_root", None),
                                projects_root=getattr(args, "projects_root", None))
        mcp_server.serve(config)
    else:
        from . import mcp_install

        mcp_install.configure(args)


def _add_features(commands) -> None:
    from . import mcp_install

    mcp = commands.add_parser("mcp", help="Run or configure the read-only MCP server")
    mcp.set_defaults(handler=_mcp)
    catalog.add_root_flags(mcp)
    mcp_install.add_commands(mcp)
    descriptions = {
        "peek": "Preview a local dataset",
        "query": "Run read-only SQL over a dataset", "run": "Launch a local model",
        "serve": "Serve a local model", "export-ollama": "Import a local GGUF into Ollama",
        "verify": "Verify an item against its content manifest",
        "dedup": "Report duplicate file contents", "archive": "Move an item into a verified compressed archive",
        "restore": "Restore an archived item", "remotes": "List configured remotes",
        "push": "Send an item to a remote", "pull-remote": "Fetch an item from a remote",
    }
    for name, description in descriptions.items():
        sub = commands.add_parser(name, help=description)
        sub.set_defaults(handler=_feature_command)
        catalog.add_root_flags(sub)
        if name not in {"remotes", "dedup"}:
            sub.add_argument("id", nargs="?" if name == "verify" else None)
        if name in {"peek", "query", "verify", "dedup"}:
            sub.add_argument("--json", action="store_true")
        if name == "peek":
            sub.add_argument("--file")
            sub.add_argument("--rows", type=_positive_int, default=25)
        if name == "query":
            sub.add_argument("sql")
            sub.add_argument("--limit", type=_positive_int, default=50)
        if name in {"run", "serve", "export-ollama", "push", "pull-remote"}:
            sub.add_argument("--dry-run", action="store_true")
        if name in {"run", "serve"}:
            sub.add_argument("--ctx-size", "--context", "--max-context", dest="context", type=_positive_int)
            sub.add_argument("--prompt")
        if name == "serve":
            sub.add_argument("--host", default="127.0.0.1")
            sub.add_argument("--port", type=_positive_int, default=8080)
        if name == "export-ollama":
            sub.add_argument("--name", help="Ollama model tag")
        if name == "verify":
            sub.add_argument("--update", action="store_true")
        if name in {"push", "pull-remote"}:
            sub.add_argument("remote")
        if name == "pull-remote":
            from pathlib import Path
            sub.add_argument("--destination", type=Path)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="dhub", description=f"{PRODUCT_NAME} — {TAGLINE}")
    parser.add_argument("--version", action="version", version=f"{PRODUCT_NAME} {__version__}")
    catalog.add_root_flags(parser)
    parser.add_argument("--memory", type=_memory, help="Simulate usable memory, e.g. 24G or 512MiB")
    parser.add_argument("--max-context", type=_positive_int, default=8192,
                        help="Context tokens used for model estimates (default: 8192)")
    parser.set_defaults(handler=_tui)
    commands = parser.add_subparsers(dest="cmd")
    tui = commands.add_parser("tui", help="Open the full-screen interface")
    catalog.add_root_flags(tui)
    tui.set_defaults(handler=_tui)
    init = commands.add_parser("init", help="Create the data directory and SQLite catalog")
    catalog.add_root_flags(init)
    init.add_argument("--save-config", action="store_true", help="Save resolved roots to the user config file")
    init.set_defaults(handler=_init)
    hw = commands.add_parser("hw", help="Show detected hardware and memory budget")
    hw.add_argument("--json", action="store_true")
    hw.set_defaults(handler=_hw)

    for kind, alias in (("models", "sm"), ("datasets", "sd")):
        search = commands.add_parser(f"search-{kind}", aliases=[alias], help=f"Search remote {kind}")
        search.set_defaults(handler=_search, kind=kind)
        search.add_argument("query", nargs="?", default="")
        presets = providers.MODEL_USE_CASES if kind == "models" else providers.DATASET_USE_CASES
        search.add_argument("-u", "--use-case", default="", help=", ".join(presets))
        search.add_argument("--source", choices=(*providers.SOURCES[kind], "all"), default="hf")
        search.add_argument("--sort", choices=list(providers.SORTS) if kind == "models"
                            else [key for key in providers.SORTS if key != "score"], default="downloads")
        search.add_argument("--ungated", action="store_true")
        search.add_argument("--max-gb", type=_positive_float, help="Maximum download size in GiB when known")
        search.add_argument("-n", "--limit", type=_positive_int, default=15)
        search.add_argument("--json", action="store_true")
        search.add_argument("--one-page", action="store_true", help="Return one provider page and cursor as JSON")
        search.add_argument("--cursor", help="Resume a provider page using a cursor from --one-page")
        if kind == "models":
            search.add_argument("--fits", action="store_true")
            search.add_argument("--max-params", type=_positive_float, help="Maximum parameters in billions")
            search.add_argument("--format", default="", help="Hugging Face format or library filter")
        else:
            search.add_argument("--min-gb", type=_positive_float, help="Minimum download size in GiB")
            search.add_argument("--size", default="", help=", ".join(providers.DATASET_SIZE_MAP))
            search.add_argument("--modality", default="")
            search.add_argument("--license", default="")
            search.add_argument("--format", default="", help="Hugging Face dataset format, e.g. parquet")

    for kind, name, alias in (("models", "model", "pm"), ("datasets", "dataset", "pd")):
        aliases = [alias, "pull"] if kind == "models" else [alias]
        pull = commands.add_parser(f"pull-{name}", aliases=aliases, help=f"Download and index a {name}")
        catalog.add_root_flags(pull)
        pull.set_defaults(handler=_pull, kind=kind)
        pull.add_argument("id", help="Hugging Face repo ID or a provider-prefixed result ID")
        pull.add_argument("--name", help="Local folder name")
        pull.add_argument("--notes", default="")
        pull.add_argument("--allow", action="append", help="Hugging Face file glob (repeatable)")
        pull.add_argument("--revision", default="main", help="Hugging Face revision")
        if kind == "datasets":
            pull.add_argument("-c", "--category", required=True)
        else:
            pull.add_argument("--quant", help="Select a Hugging Face GGUF quant or its primary file")
            modes = pull.add_mutually_exclusive_group()
            modes.add_argument("--list-quants", action="store_true", help="List GGUF bundles without downloading")
            modes.add_argument("--list-files", action="store_true", help="List Hugging Face files at the selected revision")
            modes.add_argument("--list-revisions", action="store_true", help="List branches, tags, and recent Hub commits")
            modes.add_argument("--file", dest="filename", help="Download one exact path from a Hugging Face repo")
            pull.add_argument("--json", action="store_true", help="Output repository listings as JSON")
            projector = pull.add_mutually_exclusive_group()
            projector.add_argument("--with-mmproj", action="store_true", default=True, help="Include the vision projector if available")
            projector.add_argument("--no-mmproj", action="store_false", dest="with_mmproj", help="Skip the vision projector")
            pull.add_argument("--max-context", type=_positive_int, default=argparse.SUPPRESS)
            pull.add_argument("--memory", type=_memory, default=argparse.SUPPRESS)

    catalog.add_subcommands(commands)
    _add_features(commands)
    args = parser.parse_args(argv)
    if getattr(args, "one_page", False):
        args.json = True
    try:
        if args.handler not in (_hw, _search, _mcp):
            args.config = resolve_config(data_root=getattr(args, "data_root", None),
                                         projects_root=getattr(args, "projects_root", None))
        if args.handler is _tui:
            from .update import maybe_update

            result = maybe_update(__version__, sys.argv[1:] if argv is None else argv)
            if result is not None:
                sys.exit(result)
        args.handler(args)
    except KeyboardInterrupt:
        sys.exit(130)
    except (OSError, ValueError, sqlite3.Error, subprocess.SubprocessError, tarfile.TarError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")


if __name__ == "__main__":
    main()
