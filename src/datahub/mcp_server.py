"""Dependency-free, read-only MCP over newline-delimited JSON-RPC."""

from __future__ import annotations

import argparse
import io
import json
import logging
import sys
from contextlib import redirect_stdout
from dataclasses import asdict
from typing import TextIO

from . import __version__, catalog, preview, providers
from ._branding import PRODUCT_NAME
from .config import Config
from .hardware import detect_hardware

VERSIONS = ("2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05")
logger = logging.getLogger(__name__)


def _schema(kind: str, **constraints) -> dict:
    return {"type": kind, **constraints}


TEXT = _schema("string")
BOOL = _schema("boolean")
LIMIT = _schema("integer", minimum=1, maximum=50)
SEARCH = {"query": TEXT, "use_case": TEXT, "source": TEXT, "limit": LIMIT,
          "max_gb": _schema("number", minimum=0), "ungated": BOOL, "cursor": TEXT}
TOOLS = {
    "datahub_ls": ("List catalog items.", {"type": _schema("string", enum=["all", "dataset", "model"]),
                                         "category": TEXT, "tag": TEXT, "status": _schema("string", enum=[
                                             "online", "offline", "archived"]), "query": TEXT}, ()),
    "datahub_info": ("Get exact paths, cached schemas and project references.", {"id": TEXT}, ("id",)),
    "datahub_hw": ("Detect local hardware and memory budgets.", {}, ()),
    "datahub_search_models": ("Search models with hardware fit scoring.", {**SEARCH, "fits": BOOL}, ()),
    "datahub_search_datasets": ("Search datasets with resolved storage sizes and scale.",
                                {**SEARCH, "min_gb": _schema("number", minimum=0)}, ()),
    "datahub_peek": ("Sample an indexed dataset.", {"id": TEXT, "file": TEXT, "rows": LIMIT}, ("id",)),
}


def _tools() -> list[dict]:
    return [{"name": name, "description": description,
             "inputSchema": {"type": "object", "properties": properties, "required": list(required),
                             "additionalProperties": False},
             "annotations": {"readOnlyHint": True}}
            for name, (description, properties, required) in TOOLS.items()]


def _validate(name: str, args: dict) -> None:
    if name not in TOOLS:
        raise ValueError(f"Unknown tool: {name}")
    _, properties, required = TOOLS[name]
    if not isinstance(args, dict) or set(args) - properties.keys() or set(required) - args.keys():
        raise ValueError("Unexpected or missing tool arguments")
    types = {"string": (str,), "integer": (int,), "boolean": (bool,), "number": (float, int)}
    for key, value in args.items():
        rule = properties[key]
        if type(value) not in types[rule["type"]]:
            raise ValueError(f"Invalid argument type: {key}")
        if "minimum" in rule and value < rule["minimum"] or "maximum" in rule and value > rule["maximum"]:
            raise ValueError(f"Argument out of range: {key}")
        if "enum" in rule and value not in rule["enum"]:
            raise ValueError(f"Invalid value for {key}")


def _call(config: Config, name: str, args: dict):
    _validate(name, args)
    if name == "datahub_ls":
        args = dict(args)
        items = catalog.list_items(config, kind=args.pop("type", "all"), **args)
        return {"items": [{key: value for key, value in item.items() if key not in {"schema_json", "manifest"}}
                          for item in items]}
    if name == "datahub_hw":
        return asdict(detect_hardware())
    if name == "datahub_info":
        with redirect_stdout(io.StringIO()) as output:
            catalog.cmd_info(argparse.Namespace(id=args["id"], json=True, config=config))
        return json.loads(output.getvalue())
    if name == "datahub_peek":
        return preview.peek(config, args["id"], relative=args.get("file"), limit=args.get("rows", 25))
    search_args = dict(args)
    size = search_args.pop("limit", 15)
    cursor = search_args.pop("cursor", None)
    models = name == "datahub_search_models"
    options = providers.SearchOptions(**search_args)
    page = providers.search("models" if models else "datasets", options,
                            detect_hardware() if models else None, cursor=cursor, page_size=size)
    items = page.items if models else providers.resolve_dataset_page(page.items, options)
    return {"items": [asdict(item) for item in items], "next_cursor": page.next_cursor, "errors": page.errors}


def _invalid_constant(value: str):
    raise ValueError(f"Invalid JSON value: {value}")


def serve(config: Config, stdin: TextIO | None = None, stdout: TextIO | None = None) -> None:
    source, output = stdin or sys.stdin, stdout or sys.stdout
    initialized = False
    for line in source:
        request_id = None
        try:
            request = json.loads(line, parse_constant=_invalid_constant)
        except ValueError:
            _write(output, None, error={"code": -32700, "message": "Parse error"})
            continue
        if not isinstance(request, dict) or request.get("jsonrpc") != "2.0" or not isinstance(request.get("method"), str):
            _write(output, None, error={"code": -32600, "message": "Invalid request"})
            continue
        if "id" not in request:
            continue
        request_id = request["id"]
        if type(request_id) not in {str, int, float, type(None)}:
            _write(output, None, error={"code": -32600, "message": "Invalid request ID"})
            continue
        method = request["method"]
        params = request.get("params", {})
        if not isinstance(params, dict):
            _write(output, request_id, error={"code": -32602, "message": "Invalid params"})
            continue
        with redirect_stdout(sys.stderr):
            if method == "initialize":
                version = params.get("protocolVersion")
                if not isinstance(version, str):
                    _write(output, request_id, error={"code": -32602, "message": "protocolVersion is required"})
                    continue
                initialized = True
                result = {"protocolVersion": version if version in VERSIONS else VERSIONS[0],
                          "serverInfo": {"name": "datahub-cli", "title": PRODUCT_NAME, "version": __version__}, "capabilities": {"tools": {}}}
            elif method == "ping":
                result = {}
            elif not initialized:
                _write(output, request_id, error={"code": -32002, "message": "Initialize the server first"})
                continue
            elif method == "tools/list":
                result = {"tools": _tools()}
            elif method == "tools/call":
                try:
                    data = _call(config, params.get("name", ""), params.get("arguments", {}))
                    data = json.loads(json.dumps(data, default=str, allow_nan=False))
                    result = {"content": [{"type": "text", "text": json.dumps(data)}], "structuredContent": data}
                except (Exception, SystemExit) as error:
                    logger.debug("MCP tool failed", exc_info=True)
                    result = {"content": [{"type": "text", "text": str(error)}], "isError": True}
            else:
                _write(output, request_id, error={"code": -32601, "message": "Method not found"})
                continue
        _write(output, request_id, result=result)


def _write(output: TextIO, request_id, **response) -> None:
    output.write(json.dumps({"jsonrpc": "2.0", "id": request_id, **response}, ensure_ascii=True, allow_nan=False) + "\n")
    output.flush()
