import json
import subprocess
import sys

import pytest

from datahub import archive, catalog, preview, remotes
from datahub.cli import main
from datahub.config import Config


@pytest.fixture
def local(tmp_path, capsys):
    config = Config(tmp_path / "catalog", remotes={"box": {"type": "ssh", "target": "user@host:/storage"}})
    root = tmp_path / "sample"
    raw = root / "raw"
    raw.mkdir(parents=True)
    (raw / "train.csv").write_text("name,count\na,1\nb,\nc,3\n", encoding="utf-8")
    (raw / "test.csv").write_text("name,count\nd,4\n", encoding="utf-8")
    (root / ".hidden").write_text("preserved", encoding="utf-8")
    model = tmp_path / "model-7B.gguf"
    model.write_bytes(b"GGUF data")
    flags = ["--data-root", str(config.data_root)]
    main([*flags, "register", str(root), "--id", "sample"])
    main([*flags, "register", str(model), "--id", "model"])
    capsys.readouterr()
    return config, flags, root, model


def test_preview_stdlib_and_command(local, monkeypatch, capsys):
    _, flags, _, _ = local
    monkeypatch.setattr(preview, "_duckdb", lambda: None)
    main([*flags, "peek", "sample", "--rows", "3", "--json"])
    result = json.loads(capsys.readouterr().out)
    assert result["rows"] == [{"name": "a", "count": 1}, {"name": "b", "count": None}, {"name": "c", "count": 3}]
    assert result["columns"]["count"]["null_percent"] == 33.3
    with pytest.raises(ValueError, match="within the dataset"):
        preview.dataset_files(local[0], "sample", "../../model-7B.gguf")


def test_duckdb_query_and_read_only(local, capsys):
    pytest.importorskip("duckdb")
    config, flags, root, _ = local
    main([*flags, "query", "sample", "SELECT avg(count) AS mean FROM data", "--json"])
    assert json.loads(capsys.readouterr().out)["rows"] == [{"mean": 2.0}]
    assert preview.query(config, "sample", "SELECT count FROM test")["rows"] == [{"count": 4}]
    for sql in ("SELECT 1; SELECT 2", "DROP VIEW data", "ATTACH 'new.db' AS stuff"):
        with pytest.raises(ValueError, match="read-only"):
            preview.query(config, "sample", sql)
    separate = root.parent / "outside.csv"
    separate.write_text("hidden\ninfo\n")
    with pytest.raises(ValueError, match="disabled|Permission"):
        preview.query(config, "sample", f"SELECT * FROM read_csv_auto('{separate.as_posix()}')")


@pytest.mark.parametrize(("verb", "binary"), [("run", "llama-cli"), ("serve", "llama-server")])
def test_model_dry_run(local, capsys, verb, binary):
    _, flags, _, model = local
    main([*flags, verb, "model", "--ctx-size", "1024", "--dry-run"])
    output = capsys.readouterr().out
    assert output.startswith(binary) and model.name in output and "--ctx-size 1024" in output and "-ngl " in output


def test_verify_dedup_archive_restore(local, tmp_path, capsys, monkeypatch):
    config, flags, root, model = local
    main([*flags, "verify", "sample", "--json"])
    assert json.loads(capsys.readouterr().out)[0]["status"] == "recorded"
    file = root / "raw/train.csv"
    data = file.read_bytes()
    file.write_bytes(data + b"d,4\n")
    assert archive.verify(config, "sample")[0]["modified"] == ["raw/train.csv"]
    assert archive.verify(config, "sample", update=True)[0]["status"] == "updated"
    duplicate = tmp_path / "copy.gguf"
    duplicate.write_bytes(model.read_bytes())
    main([*flags, "register", str(duplicate), "--id", "duplicate"])
    monkeypatch.setattr(archive, "cache_roots", lambda config: [])
    assert archive.dedup(config, minimum=1)["reclaimable_bytes"] == model.stat().st_size
    monkeypatch.setattr(archive, "_zstd", lambda: None)
    monkeypatch.setattr(archive.shutil, "which", lambda binary: None)
    package = archive.archive(config, "sample")
    assert package.name.endswith(".tar.gz") and not root.exists()
    assert catalog.list_items(config, status="archived")[0]["id"] == "sample"
    assert archive.restore(config, "sample") == root
    assert file.read_bytes() == data + b"d,4\n" and (root / ".hidden").is_file()
    assert not package.exists()
    assert archive.verify(config, "sample")[0]["status"] == "ok"


def test_remote_push_dry_run(local):
    config, _, root, _ = local
    output = remotes.transfer(config, "sample", "box", dry_run=True)
    assert output.startswith("rsync -avh --progress")
    assert root.name in output and "user@host:/storage/sample/payload/" in output
    assert "user@host:/storage/sample/manifest.json" in output


@pytest.mark.parametrize("version", ["2024-11-05", "2025-11-25"])
def test_mcp_stdio(local, version):
    _, flags, _, _ = local
    messages = [
        {"id": 1, "method": "initialize", "params": {"protocolVersion": version}},
        {"method": "notifications/initialized"}, {"id": 2, "method": "tools/list"},
        {"id": 3, "method": "tools/call", "params": {"name": "datahub_ls", "arguments": {"type": "dataset"}}},
        {"id": 4, "method": "tools/call", "params": {"name": "datahub_info", "arguments": {"id": "sample"}}},
        {"id": 5, "method": "tools/call", "params": {"name": "datahub_hw"}},
    ]
    completed = subprocess.run([sys.executable, "-m", "datahub.cli", *flags, "mcp"], text=True,
                               capture_output=True, check=True, timeout=30,
                               input="\n".join(json.dumps({"jsonrpc": "2.0", **msg}) for msg in messages))
    replies = {row["id"]: row["result"] for line in completed.stdout.splitlines() if (row := json.loads(line))}
    assert replies[1]["protocolVersion"] == version
    assert len(replies[2]["tools"]) == 6
    assert replies[3]["structuredContent"]["items"][0]["id"] == "sample"
    assert replies[4]["structuredContent"]["schema"]["tables"]
    assert "comfortable_gb" in replies[5]["structuredContent"]


def test_remote_transfer_verifies_manifest(local, tmp_path, monkeypatch):
    import shutil
    from pathlib import Path

    config, _, root, _ = local
    remote = tmp_path / "fake-remote"

    def execute(command, name):
        assert name == "box"
        source, destination = command[-2:]

        def path(value):
            if value.startswith("user@host:"):
                return remote / value.split(":", 1)[1].lstrip("/")
            return Path(value)

        source, destination = path(source), path(destination)
        destination.parent.mkdir(parents=True, exist_ok=True)
        if source.is_dir():
            shutil.copytree(source, destination, dirs_exist_ok=True)
        else:
            shutil.copy2(source, destination)

    monkeypatch.setattr(remotes, "_execute", execute)
    remotes.transfer(config, "sample", "box")
    target = tmp_path / "pulled"
    second = Config(tmp_path / "other-catalog", remotes=config.remotes)
    remotes.transfer(second, "sample", "box", pull=True, destination=target)
    assert archive._manifest(target) == archive._manifest(root)
    assert catalog.list_items(second)[0]["source_adapter"] == "registered"
    (remote / "storage/sample/payload/raw/train.csv").write_text("corrupted")
    third = Config(tmp_path / "third-catalog", remotes=config.remotes)
    bad = tmp_path / "rejected"
    with pytest.raises(ValueError, match="do not match"):
        remotes.transfer(third, "sample", "box", pull=True, destination=bad)
    assert not bad.exists()
