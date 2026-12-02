"""Dataset samples and constrained, read-only DuckDB queries."""

from __future__ import annotations

import csv
import json
import math
import re
from collections import Counter
from contextlib import contextmanager
from pathlib import Path

from . import catalog
from .config import Config

FORMATS = {".csv", ".tsv", ".jsonl", ".ndjson", ".parquet"}


def dataset_files(config: Config, ident: str, relative: str | None = None) -> list[Path]:
    with catalog.database(config) as conn:
        kind, row = catalog._resolve_item(conn, ident)
    root = catalog.item_path(config, row)
    if kind != "dataset" or row["status"] != "online" or not root.exists():
        raise ValueError(f"{ident} is not an online dataset")
    root = root.resolve()
    if root.is_file():
        if relative and relative != root.name:
            raise ValueError(f"Dataset contains only {root.name}")
        files = [root]
    elif relative:
        file = (root / relative).resolve()
        if not file.is_relative_to(root) or not file.is_file():
            raise ValueError("Select a file within the dataset")
        files = [file]
    elif row["source_adapter"] == "hf_cache":
        files = [path for path in root.rglob("*") if path.is_file()
                 and path.resolve().is_relative_to(root.parent.parent)]
    else:
        files = catalog.collect_files(root)[2]
    files = [file for file in files if file.suffix.lower() in FORMATS]
    files.sort(key=lambda file: (file.name.lower().startswith(("sample", "test", "validation")),
                                 "train" not in file.stem.lower(), file.as_posix()))
    if not files:
        raise ValueError("Dataset has no supported CSV, TSV, JSONL or Parquet files")
    return files


def _scalar(value):
    if not isinstance(value, str) or not value.strip():
        return None if value == "" else value
    inferred = catalog._infer_scalar_type(value)
    try:
        if inferred == "int" and (value == "0" or not value.startswith("0")):
            return int(value)
        if inferred == "float":
            number = float(value)
            return number if math.isfinite(number) else value
        if inferred == "bool":
            return value.lower() == "true"
    except ValueError:
        pass
    return value


def _stdlib_rows(file: Path, limit: int) -> list[dict]:
    from itertools import islice

    if file.suffix.lower() == ".parquet":
        raise ValueError("Parquet preview requires DuckDB. Install datahub-cli[duckdb].")
    with file.open(encoding="utf-8-sig", newline="") as stream:
        if file.suffix.lower() in {".jsonl", ".ndjson"}:
            values = [json.loads(line) for line in islice((line for line in stream if line.strip()), limit)]
            return [value if isinstance(value, dict) else {"value": value} for value in values]
        delimiter = "\t" if file.suffix.lower() == ".tsv" else ","
        rows = csv.DictReader(stream, delimiter=delimiter)
        return [{key: _scalar(value) for key, value in row.items() if key is not None}
                for row in islice(rows, limit)]


def _summarize(rows: list[dict], column_types: dict[str, str] | None = None) -> dict:
    keys = dict.fromkeys([*(column_types or {}), *(key for row in rows for key in row)])
    summary = {}
    for key in keys:
        values = [row.get(key) for row in rows]
        present = [value for value in values if value is not None]
        numeric = [value for value in present if type(value) in {int, float} and math.isfinite(value)]
        inferred = " | ".join(sorted({type(value).__name__ for value in present})) or "unknown"
        stats = {"type": (column_types or {}).get(key, inferred),
                 "null_percent": round(100 * (len(values) - len(present)) / len(values), 1) if values else 0}
        if numeric and len(numeric) == len(present):
            stats.update(min=min(numeric), max=max(numeric), mean=sum(numeric) / len(numeric))
        elif present:
            frequencies = Counter(str(value) for value in present)
            stats.update(distinct=len(frequencies), most_common=frequencies.most_common(3))
        summary[key] = stats
    return summary


def _duckdb():
    try:
        import duckdb
        return duckdb
    except ImportError:
        return None


def _sql_path(file: Path) -> str:
    if any(char in file.as_posix() for char in "*?[]"):
        raise ValueError(f"DuckDB cannot safely open a path containing glob characters: {file}")
    return "'" + file.as_posix().replace("'", "''") + "'"


def _reader(file: Path) -> str:
    path = _sql_path(file)
    suffix = file.suffix.lower()
    if suffix == ".parquet":
        return f"read_parquet({path})"
    if suffix in {".jsonl", ".ndjson"}:
        return f"read_json_auto({path}, format='newline_delimited')"
    delimiter = "\t" if suffix == ".tsv" else ","
    return f"read_csv_auto({path}, delim='{delimiter}')"


@contextmanager
def _connection(duckdb, files: list[Path]):
    connection = duckdb.connect(":memory:", config={
        "autoload_known_extensions": "false", "autoinstall_known_extensions": "false", "threads": "2",
    })
    try:
        # Restrict subsequent SELECTs to this dataset's exact files. Disable network and extension access.
        allowed = sorted({path.as_posix() for file in files for path in (file, file.resolve())})
        try:
            connection.execute("SET allowed_paths = ?", [allowed])
        except duckdb.CatalogException:
            # DuckDB 1.1 lacks an allowlist. Materialize trusted data before locking
            # external access and before evaluating any user-supplied SQL.
            yield connection, False
        else:
            _restrict(connection)
            yield connection, True
    except duckdb.Error as error:
        raise ValueError(str(error)) from error
    finally:
        connection.close()


def _restrict(connection) -> None:
    connection.execute("SET enable_external_access = false")
    connection.execute("SET lock_configuration = true")


def _result(cursor) -> tuple[list[dict], dict]:
    names = [entry[0] for entry in cursor.description]
    types = {entry[0]: str(entry[1]) for entry in cursor.description}
    return [dict(zip(names, row, strict=True)) for row in cursor.fetchall()], types


def peek(config: Config, ident: str, *, relative: str | None = None, limit: int = 25) -> dict:
    if not 1 <= limit <= 1000:
        raise ValueError("Preview rows must be between 1 and 1000")
    file = dataset_files(config, ident, relative)[0]
    duckdb = _duckdb()
    if duckdb is None:
        rows, types = _stdlib_rows(file, limit), {}
    else:
        with _connection(duckdb, [file]) as (connection, _):
            rows, types = _result(connection.execute(f"SELECT * FROM {_reader(file)} LIMIT ?", [limit]))
    return {"id": ident, "file": str(file), "rows": rows, "columns": _summarize(rows, types),
            "statistics_scope": "sample"}


def query(config: Config, ident: str, sql: str, *, limit: int = 50) -> dict:
    if not 1 <= limit <= 10000:
        raise ValueError("Query limit must be between 1 and 10000")
    duckdb = _duckdb()
    if duckdb is None:
        raise ValueError("SQL queries require DuckDB. Install datahub-cli[duckdb].")
    files = dataset_files(config, ident)
    with _connection(duckdb, files) as (connection, has_allowlist):
        names = {"data"}
        for file in files:
            base = re.sub(r"[^a-zA-Z0-9_]", "_", file.stem).lower() or "file"
            name = base
            index = 2
            while name in names:
                name, index = f"{base}_{index}", index + 1
            names.add(name)
            view_type = "VIEW" if has_allowlist else "TEMP TABLE"
            connection.execute(f'CREATE {view_type} "{name}" AS SELECT * FROM {_reader(file)}')
            if file == files[0]:
                connection.execute(f'CREATE VIEW data AS SELECT * FROM "{name}"')
        if not has_allowlist:
            _restrict(connection)
        statements = connection.extract_statements(sql)
        if len(statements) != 1 or statements[0].type != duckdb.StatementType.SELECT:
            raise ValueError("Provide one read-only SELECT query")
        rows, types = _result(connection.execute(f"SELECT * FROM ({statements[0].query.rstrip().rstrip(';')}) AS result LIMIT ?", [limit]))
    return {"id": ident, "rows": rows, "columns": types}


def print_result(result: dict, as_json: bool) -> None:
    if as_json:
        print(json.dumps(result, indent=2, default=str))
        return
    from rich.console import Console
    from rich.table import Table
    from rich.text import Text

    table = Table()
    for column in result["columns"]:
        table.add_column(Text(column))
    for row in result["rows"]:
        table.add_row(*(Text(str(row.get(column, ""))) for column in result["columns"]))
    console = Console()
    console.print(table)
    if result.get("statistics_scope"):
        for column, stats in result["columns"].items():
            console.print(Text(f"{column}  " + ", ".join(f"{key}={value}" for key, value in stats.items())))
