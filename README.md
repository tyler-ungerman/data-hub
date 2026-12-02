# DataHub CLI

A hardware-aware terminal UI, local catalog, and MCP server for ML models, GGUF bundles, and datasets.

[![PyPI version](https://img.shields.io/pypi/v/datahub-cli)](https://pypi.org/project/datahub-cli/)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776AB)](https://pypi.org/project/datahub-cli/)
[![CI](https://img.shields.io/github/actions/workflow/status/tyler-ungerman/data-hub/ci.yml?branch=main&label=CI)](https://github.com/tyler-ungerman/data-hub/actions/workflows/ci.yml)
[![MIT license](https://img.shields.io/badge/license-MIT-blue)](LICENSE)

## Try in 5 seconds

```bash
uvx datahub-cli
# or install globally:
uv tool install datahub-cli
```

Open `dhub` after installing. The first launch discovers models and datasets in existing caches in the background. Press **4** for Setup or **?** for shortcuts. Use `pip install datahub-cli` if you manage tools with pip. Requires Python 3.11+. The `dhub` alias avoids collisions with Acryl Data’s `datahub` command.

![DataHub walkthrough showing model search, quantization planning, SQL preview, and theme switching](docs/assets/demo.gif)

## What you can do

### Find models and datasets

Search Hugging Face and Ollama for models, and Hugging Face, OpenML, and Kaggle for datasets. Compare estimated RAM, tokens per second, quantization, and context on your hardware. Search with quick filters in the TUI or use `dhub sm` and `dhub sd` from the shell.

![Model search and hardware fit in the Classic Red theme](docs/assets/tui-models.png)

### Pull and run GGUF bundles

```bash
dhub pull bartowski/Qwen2.5-Coder-7B-Instruct-GGUF --list-quants
dhub pull bartowski/Qwen2.5-Coder-7B-Instruct-GGUF:Q4_K_M
dhub serve weights/qwen2.5-coder-7b-instruct-q4_k_m --dry-run
```

Press **p** to choose a quantization in the TUI. A GGUF pull includes every shard and the preferred vision projector where available. Use `--no-mmproj` to skip it. `run` and `serve` use a local inference runtime and can be previewed with `--dry-run`. llama.cpp serving defaults to `127.0.0.1:8080`. Use `export-ollama` to import local GGUF weights into Ollama.

For Hugging Face repositories with multiple checkpoints, press **f** to see individual filenames, sizes, and Git revisions. The shell equivalents are `dhub pull <repo> --list-files` and `dhub pull <repo> --list-revisions`. Use `--file path/to/checkpoint.onnx --revision <commit>` for one exact file.

### Catalog the files you already have

`dhub discover` indexes supported caches, including Hugging Face, Ollama, LM Studio, llama.cpp, PyTorch Hub, and KaggleHub. `dhub register` adds another model or dataset in place. Offline drives retain their catalog entries and cached schemas. Use `peek` or SQL to inspect tabular data, `dedup` to report duplicate content, and `verify` to check a SHA-256 baseline.

### Wire coding agents with MCP

```bash
dhub mcp install --all
dhub mcp status
```

You can also wire clients from **4 → Setup**. Supported clients include Claude Code, Codex, Grok, OpenCode, Gemini CLI, Cursor, Windsurf, Claude Desktop, and VS Code. `dhub mcp` runs the read-only stdio server with tools for catalog lookup, discovery search, hardware, and dataset preview. Use `dhub mcp json --copy` to copy a configuration for another client. See `dhub mcp install --help` for project scope and dry runs.

![DataHub MCP stdio tool call and returned rows from a demo dataset](docs/assets/mcp-demo.png)

## How it compares

The table describes documented workflows. A dash means the upstream docs do not describe the listed capability.

| Capability | DataHub CLI | [llmfit](https://github.com/AlexsJones/llmfit) | [llmserve](https://github.com/AlexsJones/llmserve) | [llama-panel](https://github.com/AlexsJones/llama-panel) | [Sympozium](https://github.com/sympozium-ai/sympozium) |
| --- | --- | --- | --- | --- | --- |
| Hardware fit scoring | Memory, speed, quality, context | Memory, speed, quality, context | — | — | — |
| Quant-aware GGUF + `mmproj` pulls | Fit-ranked quants, shards, projectors | Quant-aware downloads | Projector pairing for local weights | Quant picker, shards, projectors | — |
| Dataset discovery & SQL preview | Search, samples, DuckDB SQL | — | — | — | — |
| Cross-cache dedup & offline drives | Content hashes, offline catalog | — | Local model cache discovery | Shared HF cache | — |
| Direct serving | Local inference backends | Local serving and benchmarks | Multiple local backends | Manages llama-server instances | Agent endpoints in Kubernetes |
| Local coding-agent MCP without Kubernetes | Stdio and client setup | — | — | OpenCode inference integration | Kubernetes-native MCP |
| Cross-platform terminal | macOS, Linux, Windows | macOS, Linux, Windows | macOS and Linux documented | macOS desktop | CLI for Kubernetes |

## Command reference

| Workflow | Commands |
| --- | --- |
| Search models or datasets | `dhub sm qwen --fits`, `dhub sd --use-case finance` |
| Compare simulated hardware | `dhub --memory 16G --max-context 4096 sm --fits` |
| Pull a dataset | `dhub pull-dataset owner/dataset --category tabular` |
| Organize local storage | `dhub init`, `dhub scan`, `dhub discover`, `dhub register PATH --id ID` |
| Inspect the catalog | `dhub ls`, `dhub info ID --json`, `dhub path ID` |
| Sample or query data | `dhub peek ID --rows 5`, `dhub query ID 'SELECT count(*) FROM data'` |
| Find dependencies and duplicates | `dhub used --refresh`, `dhub orphans`, `dhub dedup`, `dhub verify ID` |
| Move or preserve data | `dhub archive ID`, `dhub restore ID`, `dhub push`, `dhub pull-remote` |
| Launch or serve a model | `dhub run ID`, `dhub serve ID --dry-run` |
| Manage MCP clients | `dhub mcp install`, `dhub mcp status`, `dhub mcp uninstall` |

Install `datahub-cli[duckdb]` for SQL and Parquet previews. Other optional extras are `parquet`, `onnx`, `kaggle`, `zstandard`, and `all`. Ollama and Kaggle downloads require their CLIs. Gated Hugging Face downloads can use `HF_TOKEN` or your existing Hub login.

## Keyboard shortcuts

| Key | Action |
| --- | --- |
| `1`–`4`, ← / → | Models, Datasets, Local, Setup |
| `/`, ↑ / ↓, Tab | Search, move through rows, move between controls |
| `p`, Enter | Pull a remote result, preview a local dataset, or launch a local model |
| `f` | Browse files and revisions for a Hugging Face model |
| `c`, `v`, `x` | Mark models, compare marked models, open a quant plan |
| `y`, `i` | Copy a loader or command, verify selected local item |
| `,`, `?`, Esc, `q` | Open Setup, help, close a dialog, quit |

Scrolling near the bottom loads more results automatically. `m` requests the next page from the keyboard. Use Shift + ← / → to scroll wide tables horizontally.

## Configuration

Setup lets you switch themes, add storage roots, rescan caches, and wire agents. Monochrome is the default, and Classic Red is available in the theme selector. Settings go to `~/.config/datahub/config.toml`, or the platform equivalent. The precedence for the primary and projects roots is CLI flags, environment variables, configuration file, then defaults. Use `DATA_ROOT` to override the default `~/data` and `PROJECTS_ROOT` to set the optional project scan location.

```toml
data_root = "~/data"
dataset_roots = ["/mnt/research/datasets"]
model_roots = ["/mnt/models"]
projects_root = "~/projects"

[ui]
theme = "monochrome"

[discovery]
enabled = true
hf_cache = true
ollama = true
lmstudio = true
llamacpp = true
torch = true
kagglehub = true

[remotes.gpu-box]
type = "ssh"
target = "gpu-box:/mnt/data"
```

Use a temporary cache inventory on first launch, or run `dhub init` to create a persistent managed data directory. Existing SQLite catalogs keep their paths and schema.

### Python

```python
from datahub import detect_hardware, evaluate_model, get_dataset_dir, get_model_path

dataset = get_dataset_dir("tabular/events")
model = get_model_path("weights/my-model")
fit = evaluate_model("example-7B", detect_hardware(), max_context=4096)
print(fit.quant, fit.total_gb, fit.verdict)
```

## Development

```bash
uv run ruff check
uv run pytest
uv build
```
