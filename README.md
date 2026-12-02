# Dhub

**Hardware-aware infrastructure for machine learning.**

Search models that fit your machine, preview datasets with SQL, and give coding agents access to your local catalog through MCP.

[![PyPI version](https://img.shields.io/pypi/v/datahub-cli)](https://pypi.org/project/datahub-cli/)
[![Python 3.11+](https://img.shields.io/pypi/pyversions/datahub-cli)](https://pypi.org/project/datahub-cli/)
[![CI](https://github.com/tyler-ungerman/dhub/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/tyler-ungerman/dhub/actions/workflows/ci.yml)
[![MIT license](https://img.shields.io/badge/license-MIT-blue)](https://github.com/tyler-ungerman/dhub/blob/main/LICENSE)

## Try Dhub

```bash
uvx --from datahub-cli dhub
```

For a global command, run `uv tool install datahub-cli` and then `dhub`. You can also use `pip install datahub-cli`. Dhub supports macOS, Linux, and Windows with Python 3.11+.

![Dhub walkthrough showing hardware-aware model search, a quantization plan, and a local SQL preview](https://raw.githubusercontent.com/tyler-ungerman/dhub/main/docs/assets/demo.gif)

Interactive TUI launches offer **Update now** or **Skip** when PyPI has a newer compatible release. Set `DHUB_NO_UPDATE_CHECK=1` to disable the check.

## Common workflows

| Goal | Start here |
| --- | --- |
| Find a model for your hardware | `dhub sm qwen --fits` |
| Compare GGUF quantizations | `dhub pull bartowski/Qwen2.5-Coder-7B-Instruct-GGUF --list-quants` |
| Search public datasets | `dhub sd --use-case finance` |
| Catalog models and datasets already on disk | `dhub discover`, then `dhub ls` |
| Inspect local data | `dhub info ID --json` or `dhub peek ID --rows 5` |
| Connect installed coding agents | `dhub mcp install --all`, then `dhub mcp status` |

In the TUI, press **1–4** to switch tabs, **/** to search, and **?** for shortcuts. Setup manages themes, cache discovery, storage, and MCP connections. The first launch can discover common caches in the background.

The guide covers GGUF pulls and serving, SQL preview, keyboard shortcuts, storage roots, and Python helpers. [Read the Dhub guide](https://github.com/tyler-ungerman/dhub/blob/main/docs/guide.md).

## Upgrading from DataHub CLI

Upgrade through the same `datahub-cli` PyPI project. Existing `datahub` and `datahub-cli` commands, Python imports from `datahub`, catalogs, settings, and MCP configurations continue to work. Use `dhub` to avoid a command name collision with Acryl Data’s `datahub`.
