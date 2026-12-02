import json
import sqlite3
from contextlib import closing

from datahub import catalog
from datahub.cli import main
from datahub.config import Config


def test_recursive_roots_register_and_offline(tmp_path, capsys):
    import argparse

    outside = tmp_path / "datasets-volume"
    bundle = outside / "team" / "deep" / "bundle"
    bundle.mkdir(parents=True)
    (bundle / "rows.csv").write_text("a\n1\n")
    model = tmp_path / "models-volume" / "org" / "family" / "item.gguf"
    model.parent.mkdir(parents=True)
    model.write_bytes(b"GGUF")
    config = Config(tmp_path / "home", dataset_roots=(outside,), model_roots=(tmp_path / "models-volume",))
    catalog.cmd_scan(argparse.Namespace(config=config))
    items = catalog.list_items(config)
    assert [item["id"] for item in items] == ["team/deep/bundle", "org/family/item.gguf"]
    assert items[0]["path"] == str(bundle)
    assert items[0]["root_name"] == outside.name
    outside.rename(tmp_path / "removed-volume")
    catalog.cmd_scan(argparse.Namespace(config=config))
    assert catalog.list_items(config, status="offline")[0]["id"] == "team/deep/bundle"
    (tmp_path / "removed-volume").rename(outside)
    catalog.cmd_scan(argparse.Namespace(config=config))
    assert not catalog.list_items(config, status="offline")
    model.unlink()
    catalog.cmd_scan(argparse.Namespace(config=config))
    assert not catalog.list_items(config, kind="model")
    file = tmp_path / "registered.tsv"
    file.write_text("a\n1\n")
    flags = ["--data-root", str(config.data_root)]
    main([*flags, "register", str(file), "--id", "sample", "--tags", "work,training"])
    assert catalog.list_items(config, tag="training")[0]["source_adapter"] == "registered"
    main([*flags, "unregister", "sample"])
    assert file.read_text() == "a\n1\n"
    assert not catalog.list_items(config, tag="training")


def test_cache_adapters_read_only(tmp_path, monkeypatch):
    hf = tmp_path / "hf"
    snapshot = hf / "hub" / "datasets--demo--sample" / "snapshots" / "rev"
    snapshot.mkdir(parents=True)
    (snapshot / "data.csv").write_bytes(b"a\n1\n")
    ollama = tmp_path / "ollama"
    blob_root = ollama / "blobs"
    blob_root.mkdir(parents=True)
    blob = blob_root / ("sha256-" + "a" * 64)
    blob.write_bytes(b"12345")
    manifest = ollama / "manifests" / "registry.ollama.ai" / "library" / "llama" / "8b"
    manifest.parent.mkdir(parents=True)
    manifest.write_text(json.dumps({"layers": [{"digest": "sha256:" + "a" * 64, "size": 99}]}))
    lmstudio = tmp_path / "lmstudio"
    lmstudio.mkdir()
    (lmstudio / "local.gguf").write_bytes(b"GGUF")
    for key, path in (("HF_HOME", hf), ("OLLAMA_MODELS", ollama), ("LMSTUDIO_MODELS", lmstudio),
                      ("XDG_CACHE_HOME", tmp_path / "cache")):
        monkeypatch.setenv(key, str(path))
    monkeypatch.delenv("HF_HUB_CACHE", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    config = Config(tmp_path / "catalog", discovery={"kagglehub": False, "torch": False, "llamacpp": False})
    main(["discover", "--data-root", str(config.data_root)])
    actual = {item["id"]: (item["size_bytes"], item["source_adapter"]) for item in catalog.list_items(config)}
    assert actual == {"demo/sample": (4, "hf_cache"), "llama:8b": (5, "ollama"), "local.gguf": (4, "lmstudio")}
    assert blob.read_bytes() == b"12345"


def test_migrate_v02_database(tmp_path):
    config = Config(tmp_path)
    with closing(sqlite3.connect(config.db_path)) as db, db:
        db.execute("""CREATE TABLE models (
                  id TEXT PRIMARY KEY, kind TEXT, name TEXT, rel_path TEXT, size_bytes INTEGER,
                  notes TEXT, schema_json TEXT, updated_at TEXT)""")
        db.execute("INSERT INTO models VALUES ('weights/original','weights','original',?,4,'note','{}','then')",
                   (r"models\weights\original",))
    rows = catalog.list_items(config)
    assert len(rows) == 1 and rows[0]["notes"] == "note"
    assert rows[0]["rel_path"] == "models/weights/original" and rows[0]["status"] == "online"
    assert rows[0]["abs_path"] == (tmp_path / "models/weights/original").as_posix()
