import json
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

from datahub import mcp_install as mcp
from datahub.cli import main


@pytest.fixture
def layout(tmp_path, monkeypatch):
    home = tmp_path / "home"
    project = tmp_path / "repo"
    home.mkdir()
    project.mkdir()
    monkeypatch.setattr(mcp.Path, "home", lambda: home)
    monkeypatch.setattr(mcp.platform, "system", lambda: "Linux")
    monkeypatch.setattr(mcp, "_project_root", lambda: project)
    monkeypatch.setattr(mcp.shutil, "which", lambda binary: None)
    for name in ("APPDATA", "LOCALAPPDATA", "XDG_CONFIG_HOME", "CODEX_HOME", "CLAUDE_CONFIG_DIR",
                 "GROK_HOME", "OPENCODE_CONFIG"):
        monkeypatch.delenv(name, raising=False)
    return home, project


def adapter(layout, key):
    return next(adapter for adapter in mcp.clients(layout[1]) if adapter.key == key)


def save(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def test_detection_with_binaries_and_config(layout, monkeypatch):
    home, project = layout
    monkeypatch.setattr(mcp.shutil, "which", lambda binary: str(home / "bin/grok") if binary == "grok" else None)
    (home / ".cursor").mkdir()
    (project / ".vscode").mkdir()
    found = {value.key for value in mcp.clients(project) if value.detected()}
    assert {"grok", "cursor", "vscode"} <= found
    assert "windsurf" not in found and "claude-code" not in found
    assert len(mcp.clients(project)) == 9


@pytest.mark.parametrize(("system", "part"), [
    ("Darwin", "Library/Application Support/Claude"),
    ("Linux", ".config/Claude"),
    ("Windows", "AppData/Roaming/Claude"),
])
def test_desktop_paths(layout, monkeypatch, system, part):
    monkeypatch.setattr(mcp.platform, "system", lambda: system)
    desktop = adapter(layout, "claude-desktop")
    assert desktop.path("user") == layout[0] / part / "claude_desktop_config.json"
    assert desktop.path("project") is None


def test_json_install_atomic_backup_leaves_other_entries(layout, monkeypatch):
    home, project = layout
    cursor = adapter(layout, "cursor")
    path = save(cursor.path("user"), '{"mcpServers":{"other":{"url":"https://example.test"}},"flag":true}\n')
    original = path.read_bytes()
    replace = mcp.os.replace
    writes = []

    def spy(source, target):
        writes.append((Path(source), Path(target)))
        assert Path(source).parent == Path(target).parent
        assert path.read_bytes() == original
        return replace(source, target)

    with monkeypatch.context() as patch:
        patch.setattr(mcp.os, "replace", spy)
        result = mcp.modify_client(cursor, project, "user", "datahub", [str(home / "bin/dhub"), "mcp"])
    assert writes and result.action == "installed"
    assert Path(result.backup).read_bytes() == original
    written = path.read_text(encoding="utf-8")
    data = json.loads(written)
    assert data["flag"] and data["mcpServers"]["other"] == {"url": "https://example.test"}
    assert written.startswith('{\n  "mcpServers"') and written.endswith("\n")
    repeat = mcp.modify_client(cursor, project, "user", "datahub", result.command)
    assert repeat.action == "unchanged" and repeat.backup is None
    assert path.read_text(encoding="utf-8") == written
    removed = mcp.modify_client(cursor, project, "user", "datahub", [], removing=True)
    assert removed.action == "removed"
    assert json.loads(path.read_text(encoding="utf-8")) == json.loads(original)


@pytest.mark.parametrize("invalid", ['{"mcpServers": ', '{"mcpServers": []}', '{"same": 1, "same": 2}'])
def test_bad_json_remains_untouched(layout, invalid):
    cursor = adapter(layout, "cursor")
    path = save(cursor.path("user"), invalid)
    result = mcp.modify_client(cursor, layout[1], "user", "datahub", ["/bin/dhub", "mcp"])
    assert result.action == "error" and path.read_text(encoding="utf-8") == invalid
    assert not list(path.parent.glob("*.bak"))


def test_toml_surgical_subtables_quoted_headers_multiline_and_uninstall(layout):
    cfg = adapter(layout, "codex")
    other = '[mcp_servers."other.with.dot"] # keep\ncommand = "different" # keep me\n'
    doc = 'description = """\n[mcp_servers.datahub]\nThis is text inside a string.\n"""\n'
    original = doc + '\n' + other + '''
[mcp_servers."datahub"]
command = "obsolete"
args = ["mcp"]

[mcp_servers."datahub".tools.list]
approval_mode = "approve"

# Other section comment
[features]
thing = true
'''
    path = save(cfg.path("user"), original)
    command = ["/opt/local/datahub path/bin/dhub", "mcp"]
    first = mcp.modify_client(cfg, layout[1], "user", "datahub", command)
    assert first.action == "installed"
    assert Path(first.backup).read_text(encoding="utf-8") == original
    updated = path.read_text(encoding="utf-8")
    assert doc in updated and other in updated and "# Other section comment" in updated
    data = tomllib.loads(updated)
    assert data["mcp_servers"]["datahub"] == {"command": command[0], "args": ["mcp"]}
    second = mcp.modify_client(cfg, layout[1], "user", "datahub", command)
    assert second.action == "unchanged" and second.backup is None
    removed = mcp.modify_client(cfg, layout[1], "user", "datahub", [], removing=True)
    assert removed.action == "removed"
    assert tomllib.loads(path.read_text(encoding="utf-8"))["mcp_servers"] == {"other.with.dot": {"command": "different"}}


def test_malformed_toml_is_rejected(layout):
    cfg = adapter(layout, "codex")
    path = save(cfg.path("user"), "[mcp_servers.\n")
    result = mcp.modify_client(cfg, layout[1], "user", "datahub", ["/bin/dhub", "mcp"])
    assert result.action == "error" and path.read_text(encoding="utf-8") == "[mcp_servers.\n"


@pytest.mark.parametrize("comma", ["", ","])
def test_opencode_jsonc_preserves_comments_and_format(layout, comma):
    directory = layout[0] / ".config/opencode"
    path = save(directory / "opencode.jsonc", '{\n  // retain this\n  "mcp": {\n    "other": {"type": "remote"}'
                + comma + '\n  },\n  "schema": "https://example.test//foo",\n}\n')
    cfg = adapter(layout, "opencode")
    desired = ["/bin/dhub", "mcp"]
    assert cfg.path("user") == path
    assert mcp.modify_client(cfg, layout[1], "user", "datahub", desired).action == "installed"
    text = path.read_text(encoding="utf-8")
    assert "// retain this" in text and "https://example.test//foo" in text
    assert mcp.Document.read(path, cfg).parsed["mcp"]["datahub"] == {
        "type": "local", "command": desired, "enabled": True,
    }
    assert mcp.modify_client(cfg, layout[1], "user", "datahub", desired).action == "unchanged"
    assert mcp.modify_client(cfg, layout[1], "user", "datahub", [], removing=True).action == "removed"
    assert "\n  // retain this\n" in path.read_text(encoding="utf-8")
    assert mcp.Document.read(path, cfg).parsed["mcp"] == {"other": {"type": "remote"}}


def test_dry_run_project_vscode_status_and_reversible_cli(layout, monkeypatch, capsys):
    home, project = layout
    monkeypatch.setattr(mcp.shutil, "which", lambda binary: str(home / "bin" / binary) if binary == "uvx" else None)
    args = ["mcp", "install", "vscode", "--scope", "project", "--use-uvx", "--json"]
    main([*args, "--dry-run"])
    planned = json.loads(capsys.readouterr().out)[0]
    assert planned["action"] == "would-install" and planned["setting"] == "servers.datahub"
    assert not (project / ".vscode").exists()
    main(args)
    written = json.loads((project / ".vscode/mcp.json").read_text(encoding="utf-8"))["servers"]["datahub"]
    assert written == {"type": "stdio", "command": str(home / "bin/uvx"),
                       "args": ["--from", "datahub-cli", "dhub", "mcp"]}
    assert json.loads(capsys.readouterr().out)[0]["configured"]
    main(["mcp", "status", "--json"])
    data = json.loads(capsys.readouterr().out)
    statuses = [result for result in data if result["client"] == "vscode"]
    assert [(result["scope"], result["configured"]) for result in statuses] == [("user", False), ("project", True)]
    main(["mcp", "uninstall", "vscode", "--scope", "project", "--dry-run", "--json"])
    assert json.loads(capsys.readouterr().out)[0]["action"] == "would-remove"
    assert "datahub" in json.loads((project / ".vscode/mcp.json").read_text(encoding="utf-8"))["servers"]
    main(["mcp", "uninstall", "vscode", "--scope", "project"])
    assert json.loads((project / ".vscode/mcp.json").read_text(encoding="utf-8"))["servers"] == {}


def test_prompt_only_for_interactive_discovery(layout, monkeypatch, capsys):
    cfg = adapter(layout, "cursor")
    cfg.path("user").parent.mkdir()
    monkeypatch.setattr(mcp.sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr("builtins.input", lambda: "n")
    main(["mcp", "install", "--json"])
    result = capsys.readouterr()
    assert "[Y/n]" in result.err and json.loads(result.out) == []
    assert not cfg.path("user").exists()
    main(["mcp", "install", "--all", "--json"])
    result = capsys.readouterr()
    assert "[Y/n]" not in result.err
    assert next(row for row in json.loads(result.out) if row["client"] == "cursor")["configured"]


@pytest.mark.parametrize(("key", "scope", "success"), [
    ("claude-code", "project", True),
    ("claude-code", "user", False),
    ("codex", "user", True),
    ("codex", "user", False),
])
def test_native_add_plan_success_and_safe_fallback(layout, monkeypatch, key, scope, success):
    home, project = layout
    cfg = adapter(layout, key)
    path = cfg.path(scope)
    binary = str(home / "bin" / cfg.binary)
    monkeypatch.setattr(mcp.shutil, "which", lambda name: binary if name == cfg.binary else None)
    command = [str(home / "bin/dhub"), "mcp"]
    expected = [binary, "mcp", "add"]
    if key == "claude-code":
        expected += ["--scope", scope]
    expected += ["datahub", "--", *command]
    calls = []

    def fake_run(argv, **kwargs):
        calls.append(argv)
        assert kwargs["cwd"] == project and kwargs["capture_output"]
        if success:
            empty = mcp.Document.read(path, cfg)
            content = empty.update(cfg.section, "datahub", cfg.entry(command))
            save(path, content)
        return subprocess.CompletedProcess(argv, 0 if success else 1)

    monkeypatch.setattr(mcp.subprocess, "run", fake_run)
    plan = mcp.modify_client(cfg, project, scope, "datahub", command, dry_run=True)
    assert plan.native_command == expected and not path.exists() and not calls
    result = mcp.modify_client(cfg, project, scope, "datahub", command)
    assert result.action == "installed" and calls == [expected]
    assert result.native_command == (expected if success else None)
    assert mcp.inspect_client(cfg, scope, "datahub").command == command
    assert mcp.modify_client(cfg, project, scope, "datahub", command).action == "unchanged"
    assert calls == [expected]


def test_native_codex_remove_only_when_safe(layout, monkeypatch):
    home, project = layout
    cfg = adapter(layout, "codex")
    binary = str(home / "bin/codex")
    monkeypatch.setattr(mcp.shutil, "which", lambda name: binary if name == "codex" else None)
    original = '[mcp_servers.datahub]\ncommand = "dhub"\nargs = ["mcp"]\n'
    path = save(cfg.path("user"), original)
    expected = [binary, "mcp", "remove", "datahub"]
    plan = mcp.modify_client(cfg, project, "user", "datahub", [], removing=True, dry_run=True)
    assert plan.native_command == expected and path.read_text(encoding="utf-8") == original

    def fake_run(argv, **kwargs):
        assert argv == expected and kwargs["cwd"] == project
        save(path, "")
        return subprocess.CompletedProcess(argv, 0)

    monkeypatch.setattr(mcp.subprocess, "run", fake_run)
    removed = mcp.modify_client(cfg, project, "user", "datahub", [], removing=True)
    assert removed.action == "removed" and not removed.configured
    assert Path(removed.backup).read_text(encoding="utf-8") == original

    save(path, "# Keep my notes\n" + original)
    removed = mcp.modify_client(cfg, project, "user", "datahub", [], removing=True)
    assert removed.action == "removed" and removed.native_command is None
    assert path.read_text(encoding="utf-8") == "# Keep my notes\n"


def test_opencode_toml_and_grok_formats(layout):
    home, project = layout
    path = save(home / ".config/opencode/config.toml", "# settings\n[ui]\ncolor = \"red\"\n")
    opencode = adapter(layout, "opencode")
    grok = adapter(layout, "grok")
    command = [str(home / "bin/dhub"), "mcp"]
    assert opencode.path("user") == path
    assert mcp.modify_client(opencode, project, "user", "datahub", command).action == "installed"
    settings = tomllib.loads(path.read_text(encoding="utf-8"))
    assert settings["ui"] == {"color": "red"}
    assert settings["mcp"]["datahub"] == {"type": "local", "command": command, "enabled": True}
    assert mcp.modify_client(grok, project, "user", "datahub", command).action == "installed"
    settings = tomllib.loads(grok.path("user").read_text(encoding="utf-8"))
    assert settings["mcp_servers"]["datahub"] == {"command": command[0], "args": ["mcp"], "enabled": True}


def test_snippet_copy_and_fallback_interpreter(layout, monkeypatch, capsys):
    home, _ = layout
    monkeypatch.setattr(mcp.sys, "executable", str(home / "python"))
    clipboard = []
    monkeypatch.setattr(mcp, "_copy", clipboard.append)
    main(["mcp", "json", "--name", "example", "--copy"])
    out = capsys.readouterr().out
    assert clipboard == [out]
    assert json.loads(out)["mcpServers"]["example"] == {
        "command": str(home / "python"), "args": ["-m", "datahub", "mcp"],
    }


@pytest.mark.parametrize("serve", [[], ["serve"]])
def test_module_mcp_still_serves_stdio(tmp_path, serve):
    request = {"jsonrpc": "2.0", "id": 1, "method": "initialize",
               "params": {"protocolVersion": "2025-11-25"}}
    run = subprocess.run([sys.executable, "-m", "datahub", "--data-root", str(tmp_path), "mcp", *serve],
                         input=json.dumps(request) + "\n", text=True, capture_output=True, check=True, timeout=20)
    reply = json.loads(run.stdout)
    assert reply["result"]["protocolVersion"] == "2025-11-25"
    assert reply["result"]["serverInfo"]["name"] == "datahub-cli"
    assert reply["result"]["serverInfo"]["title"] == "Dhub"


def test_opencode_v2_preserves_existing_jsonc(tmp_path, monkeypatch):
    cfg = tmp_path / "opencode.jsonc"
    cfg.write_text('''{
  "mcp": {
    "timeout": 5000,
    "servers": {
      // Keep my other server
      "other": {"type": "local", "command": ["other"]},
    },
  },
}
''', encoding="utf-8")
    adapter = mcp.ClientAdapter("opencode", "opencode", "mcp", (cfg,), ())
    monkeypatch.setattr(mcp.shutil, "which", lambda binary: None)
    command = ["/bin/dhub", "mcp"]
    result = mcp.modify_client(adapter, tmp_path, "user", "datahub", command)
    assert result.setting == "mcp.servers.datahub" and result.configured
    saved = cfg.read_text(encoding="utf-8")
    assert "// Keep my other server" in saved
    config = mcp.Document.read(cfg, adapter).parsed["mcp"]
    assert config["timeout"] == 5000
    assert config["servers"]["datahub"] == {"type": "local", "command": command, "disabled": False}
    assert mcp.inspect_client(adapter, "user", "datahub").command == command
    assert mcp.modify_client(adapter, tmp_path, "user", "datahub", [], removing=True).action == "removed"
    assert set(mcp.Document.read(cfg, adapter).parsed["mcp"]["servers"]) == {"other"}


def test_opencode_v2_from_detected_version(tmp_path, monkeypatch):
    cfg = tmp_path / "opencode.json"
    executable = str(tmp_path / "opencode")
    adapter = mcp.ClientAdapter("opencode", "opencode", "mcp", (cfg,), ())
    monkeypatch.setattr(mcp.shutil, "which", lambda binary: executable)
    monkeypatch.setattr(mcp.subprocess, "run",
                        lambda *args, **kwargs: subprocess.CompletedProcess(args, 0, stdout="opencode v2.4.1"))
    result = mcp.modify_client(adapter, tmp_path, "user", "datahub", ["/bin/dhub", "mcp"])
    assert result.configured
    assert "datahub" in json.loads(cfg.read_text(encoding="utf-8"))["mcp"]["servers"]
