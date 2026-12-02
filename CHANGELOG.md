# Changelog

## 0.4.1

- Interactive launches offer **Update now** or **Skip** when PyPI has a newer compatible release. Press Enter to skip.
- Update through the existing installer. Set `DHUB_NO_UPDATE_CHECK=1` to disable checks. Scripts and the MCP server run without prompts.

## 0.4.0

- Introduce Dhub across the terminal UI, CLI, MCP display name, and documentation.
- Move the GitHub project to [tyler-ungerman/dhub](https://github.com/tyler-ungerman/dhub) and refresh the walkthrough, screenshots, and social preview.
- Keep the `datahub-cli` package, existing command aliases, Python imports, config paths, catalogs, and MCP identifiers compatible.

## 0.3.1

- Fill the viewport with at least 60 search results when available. Model and dataset pages load automatically while scrolling.
- Redesign the TUI with hardware and catalog telemetry, quick-filter chips, responsive tables, and plain-English inspectors.
- Make Monochrome the default and add Classic Red as an optional red-and-black theme.
- Add a Setup tab for themes, storage, cache discovery, and one-click MCP installation. First launch discovers existing caches using a temporary catalog.
- Configure and detect MCP servers in OpenCode 2.x while retaining support for older configurations.
- Add quick help and clipboard shortcuts for pull commands, dataset loaders, and model launch commands.
- Browse Hugging Face checkpoint paths, sizes, and Git revisions from model search, and pull an exact checkpoint at its resolved commit.
- Add a README walkthrough GIF and screenshots of model search and an MCP tool call.

## 0.3.0

- Resolve Hugging Face GGUF repositories into downloadable quantizations, including complete shard sets and optional vision projectors. Choose a quant in the TUI or use `dhub pull --list-quants` and `--quant`.
- Parse local GGUF metadata for the catalog and MCP. Launch GGUF models through llama.cpp with native context limits and hardware-aware layer offload, or import local weights into Ollama.
- Skip empty Hugging Face cache snapshots. Include models with unknown hardware requirements in the default TUI search, and accept Hugging Face model URLs in model search.

## 0.2.2

- Install, inspect, and remove the MCP server from nine coding clients with `dhub mcp`. The installer supports user and project settings, dry runs, config backups, and a portable `uvx` command.
- Switch tabs with Left and Right while preserving cursor movement in text fields.
- Show marking, model comparison, and quantization shortcuts only on the Models tab. Explain how to start a comparison.

## 0.2.1

- Resolve Hugging Face dataset sizes and format exact row counts and scale ranges. Enrich visible rows asynchronously in the terminal UI.
- Scan multiple roots recursively, discover local cache stores in place, register external paths, and retain offline items with their cached schemas.
- Detect Windows RAM through the native API and expand Windows and Linux GPU detection to AMD and Intel devices.
- Add a read-only stdio MCP server, dataset previews and DuckDB queries, and local model launch with dry-run commands.
- Add content verification, duplicate reports, verified archive and restore, and remote transfers with manifests.

## 0.2.0

- Show pull progress, transfer speed, ETA, and indexing status in the CLI and TUI when the provider supplies progress details.
- Support a complete keyboard workflow for searching, selecting results, and confirming pulls.

- Search Ollama without an account or API key, with capability filters, pagination, and hardware-aware size selection.
- Initialize a data directory automatically or with `dhub init`. Configure both roots through flags, environment variables, or TOML.
- Add typed Python helpers for catalog paths, hardware detection, and model fit.
- Add continuous integration and PyPI Trusted Publishing.

## 0.1.0

- Added a SQLite dataset and model catalog, schema and dependency scanning, a CLI, and a Textual interface.
- Added registry search and downloads, model comparison, and seven-tier quantization planning.
