import io
import json
from types import SimpleNamespace

import pytest
from packaging.version import Version

from datahub import cli, update


@pytest.mark.parametrize(
    ("info", "expected"),
    [
        ({"version": "0.10.0"}, Version("0.10.0")),
        ({"version": "0.3.1"}, None),
        ({"version": "0.5.0rc1"}, None),
        ({"version": "0.5.0", "requires_python": ">=10"}, None),
        ({"version": "invalid"}, None),
    ],
)
def test_pypi_candidate(monkeypatch, info, expected):
    def fetch(url, timeout):
        assert url == "https://pypi.org/pypi/datahub-cli/json"
        assert timeout <= 2
        return io.BytesIO(json.dumps({"info": info, "urls": [{"yanked": False}]}).encode())

    monkeypatch.setattr(update, "urlopen", fetch)
    assert update._latest_version(Version("0.4.0")) == expected


def test_offline_is_silent(monkeypatch):
    def offline(*args, **kwargs):
        raise TimeoutError

    monkeypatch.setattr(update, "urlopen", offline)
    assert update._latest_version(Version("0.4.0")) is None


@pytest.mark.parametrize("installer", ["pip", "uv-tool", "uvx", "pipx"])
def test_prompt_skip_and_update(monkeypatch, capsys, installer):
    with monkeypatch.context() as patch:
        for stream in (update.sys.stdin, update.sys.stdout, update.sys.stderr):
            patch.setattr(stream, "isatty", lambda: True)
        patch.delenv(update.OPT_OUT, raising=False)
        patch.setattr(update, "_installer", lambda: installer)
        patch.setattr(update, "_uv_tool_allows", lambda _: True)
        patch.setattr(update, "_latest_version", lambda current: Version("0.5.0"))
        patch.setattr(update, "distribution", lambda name: SimpleNamespace(version="0.5.0"))
        patch.setattr(update.shutil, "which", lambda name: "/bin/" + name)
        commands = []

        def run(command, *, env, check):
            assert env[update.OPT_OUT] == "1"
            commands.append(command)
            return SimpleNamespace(returncode=0)

        patch.setattr(update.subprocess, "run", run)
        patch.setattr("builtins.input", lambda: "2")
        assert update.maybe_update("0.4.0", []) is None
        assert commands == []
        patch.setattr("builtins.input", lambda: "1")
        assert update.maybe_update("0.4.0", ["--memory", "8G"]) == 0
        assert commands[-1][-2:] == ["--memory", "8G"]
        if installer == "uvx":
            assert len(commands) == 1 and "--refresh" in commands[0]
        else:
            assert len(commands) == 2 and commands[-1][1:3] == ["-m", "datahub"]
    assert "1) Update now\n  2) Skip" in capsys.readouterr().err


def test_editable_and_noninteractive_skip(monkeypatch):
    monkeypatch.setattr(update, "distribution", lambda name: SimpleNamespace(read_text=lambda _: "{}"))
    assert update._installer() is None

    monkeypatch.setattr(update.sys.stdin, "isatty", lambda: False)
    monkeypatch.setattr(update, "_installer", lambda: pytest.fail("unexpected update check"))
    assert update.maybe_update("0.4.0", []) is None


def test_update_check_is_only_for_tui(monkeypatch, capsys, tmp_path):
    monkeypatch.setattr(update, "maybe_update", lambda *_: pytest.fail("unexpected update check"))
    cli.main(["hw", "--json"])
    assert "accelerator" in json.loads(capsys.readouterr().out)
    monkeypatch.setattr(cli, "_tui", lambda args: None)
    calls = []
    monkeypatch.setattr(update, "maybe_update", lambda version, argv: calls.append(argv))
    args = ["tui", "--data-root", str(tmp_path)]
    cli.main(args)
    assert calls == [args]



def test_uv_tool_respects_user_version_constraint(monkeypatch, tmp_path):
    monkeypatch.setattr(update.sys, "prefix", str(tmp_path))
    (tmp_path / "uv-receipt.toml").write_text(
        '[tool]\nrequirements = [{name = "datahub-cli", specifier = "<0.5"}]\n',
        encoding="utf-8",
    )
    assert update._uv_tool_allows(Version("0.4.1"))
    assert not update._uv_tool_allows(Version("0.5.0"))
