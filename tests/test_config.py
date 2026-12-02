import json
import sqlite3

import pytest

from datahub import get_dataset_dir, get_model_path
from datahub.cli import main
from datahub.config import Config, config_path, resolve_config


@pytest.fixture
def user_home(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    for key in ("DATA_ROOT", "PROJECTS_ROOT", "XDG_CONFIG_HOME", "APPDATA"):
        monkeypatch.delenv(key, raising=False)
    return home


def test_config_precedence(user_home, tmp_path, monkeypatch):
    assert resolve_config() == Config(user_home / "data")
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    path = config_path()
    path.parent.mkdir(parents=True)
    path.write_text('data_root = "~/toml-data"\nprojects_root = "~/toml-projects"\n', encoding="utf-8")
    assert resolve_config() == Config(user_home / "toml-data", user_home / "toml-projects")
    monkeypatch.setenv("DATA_ROOT", str(tmp_path / "env-data"))
    monkeypatch.setenv("PROJECTS_ROOT", str(tmp_path / "env-projects"))
    assert resolve_config() == Config(tmp_path / "env-data", tmp_path / "env-projects")
    assert resolve_config(data_root=tmp_path / "flag-data") == Config(tmp_path / "flag-data", tmp_path / "env-projects")
    assert resolve_config(projects_root="~/flag-projects").projects_root == user_home / "flag-projects"


def test_init_writes_database_skeleton_and_optional_config(user_home, tmp_path, capsys):
    data = tmp_path / "data root"
    projects = tmp_path / "projects"
    main(["--data-root", str(data), "init", "--projects-root", str(projects), "--save-config"])
    assert resolve_config() == Config(data, projects)
    for folder in ("datasets", "models/weights", "models/trained", "cache"):
        assert (data / folder).is_dir()
    conn = sqlite3.connect(data / "catalog.db")
    try:
        names = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
        assert names == {"datasets", "models", "usages"}
    finally:
        conn.close()
    output = capsys.readouterr().out
    assert all(name in output for name in ("DATA_ROOT", "HF_HOME", "TORCH_HOME", "OLLAMA_MODELS"))
    main(["init"])
    assert resolve_config() == Config(data, projects)


def test_first_run_and_public_lookup(user_home, capsys):
    main(["ls"])
    root = user_home / "data"
    assert (root / "catalog.db").is_file()
    assert (root / "models" / "trained").is_dir()
    model = root / "models" / "weights" / "sample.gguf"
    model.touch()
    main(["add", "demo/sample"])
    assert get_dataset_dir("demo/sample") == root / "datasets" / "demo" / "sample"
    assert get_model_path("sample.gguf", data_root=root) == model
    with pytest.raises(KeyError):
        get_model_path("missing")
    capsys.readouterr()
    main(["info", "demo/sample", "--json"])
    assert json.loads(capsys.readouterr().out)["id"] == "demo/sample"


def test_missing_projects_root_disables_dependency_scan(user_home, capsys):
    main(["scan", "--deps"])
    assert "Dependency scan disabled" in capsys.readouterr().err


def test_dependency_scan_uses_configured_project_root(user_home, tmp_path, capsys):
    data = tmp_path / "data"
    projects = tmp_path / "workspace"
    projects.mkdir()
    repo = projects / "example"
    repo.mkdir()
    (repo / "run.py").write_text('dataset = "demo/sample"\n', encoding="utf-8")
    main(["init", "--data-root", str(data), "--projects-root", str(projects), "--save-config"])
    main(["add", "demo/sample"])
    main(["scan", "--deps"])
    capsys.readouterr()
    main(["info", "demo/sample", "--json"])
    references = json.loads(capsys.readouterr().out)["used_by"]
    assert [ref["project"] for ref in references] == ["example"]
    assert references[0]["line"] == 1


def test_full_config_preserves_tables_when_saving(user_home, tmp_path):
    file = config_path()
    file.parent.mkdir(parents=True)
    file.write_text('dataset_roots = ["~/datasets"]\nmodel_roots = ["~/models"]\n'
                    'archive_root = "~/cold"\n[discovery]\nenabled = true\nollama = false\n'
                    '[remotes.box]\ntype = "ssh"\ntarget = "user@host:/srv"\n', encoding="utf-8")
    main(["init", "--data-root", str(tmp_path / "catalog"), "--save-config"])
    result = resolve_config()
    assert result.dataset_roots == (user_home / "datasets",)
    assert result.model_roots == (user_home / "models",)
    assert result.archives == user_home / "cold"
    assert result.discovery == {"enabled": True, "ollama": False}
    assert result.remotes["box"]["target"] == "user@host:/srv"
