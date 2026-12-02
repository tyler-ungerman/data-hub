import asyncio
import json
from pathlib import Path
from urllib.parse import urlsplit

from textual.widgets import Checkbox, DataTable, Input, Select

from datahub import catalog, providers
from datahub.cli import main
from datahub.config import Config
from datahub.scoring import ModelSpec, QuantTier
from datahub.tui import DataHubApp, PullModal, RepoFilesModal

REPO = "example/collection"
PATHS = ("version-1/1280/model.onnx", "version-2/2048/model.onnx")


def test_repository_files_and_revisions_are_metadata_only(tmp_path, monkeypatch, capsys):
    requested = []

    def hub(url, token):
        path = urlsplit(url).path
        requested.append(path)
        if path.endswith("/refs"):
            return {"branches": [{"name": "main"}], "tags": [{"ref": "refs/tags/v1", "name": "v1"}]}, ""
        if "/commits/" in path:
            return [{"id": "sha1", "title": "Checkpoint upload", "date": "2026-01-01T12:00:00Z"}], ""
        return {"sha": "sha1", "siblings": [
            {"rfilename": PATHS[0], "size": 73},
            {"rfilename": PATHS[1], "lfs": {"size": 127}},
            {"rfilename": "README.md"},
            {"rfilename": "mmproj-F16.gguf", "size": 42},
        ]}, ""

    monkeypatch.setattr(providers, "_json", hub)
    root = tmp_path / "data"
    main(["--data-root", str(root), "pull", REPO, "--list-files", "--revision", "sha1", "--json"])
    data = json.loads(capsys.readouterr().out)
    assert data["commit"] == "sha1"
    assert [(row["path"], row["size_bytes"]) for row in data["files"] if row["is_checkpoint"]] == [
        (PATHS[0], 73), (PATHS[1], 127),
    ]
    assert next(row for row in data["files"] if row["format"] == "Projector")["size_bytes"] == 42
    main(["--data-root", str(root), "pull", REPO, "--list-revisions", "--json"])
    history = json.loads(capsys.readouterr().out)
    assert [row["ref"] for row in history] == ["main", "refs/tags/v1", "sha1"]
    assert history[-1]["date"] == "2026-01-01"
    assert not root.exists()
    assert requested == [f"/api/models/{REPO}/{tail}" for tail in ("revision/sha1", "refs", "commits/main")]


def test_exact_file_download_is_pinned_and_indexed(tmp_path, monkeypatch):
    import huggingface_hub

    calls = []

    def download(**kwargs):
        calls.append((kwargs["filename"], kwargs["revision"]))
        path = kwargs["local_dir"] / kwargs["filename"]
        path.parent.mkdir(parents=True)
        path.write_bytes(b"fixture")
        return str(path)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", download)
    info = {"sha": "pinned-commit", "siblings": [{"rfilename": path, "size": 7} for path in PATHS]}
    monkeypatch.setattr(providers, "hf_model_info", lambda repo, revision: info)
    config = Config(tmp_path / "data")
    root_args = ["--data-root", str(config.data_root)]
    main([*root_args, "pull", REPO, "--file", PATHS[1]])
    assert calls == [(PATHS[1], "pinned-commit")]
    item, = catalog.list_items(config, kind="model")
    assert (Path(item["path"]) / PATHS[1]).read_bytes() == b"fixture"
    assert not (Path(item["path"]) / PATHS[0]).exists()


def test_keyboard_browses_new_revision_and_reviews_exact_file(tmp_path, monkeypatch):
    fit = QuantTier("—", None, None, None, 0, "UNKNOWN", {}, 0)
    item = providers.SearchItem("hf", REPO, model=ModelSpec(REPO, None), fit=fit)

    def files(repo, revision):
        entries = [providers.HubFile(PATHS[0], 73, "ONNX", True)]
        if revision != "old-sha":
            entries.append(providers.HubFile(PATHS[1], 127, "ONNX", True))
        return providers.HubFiles(repo, revision, revision + "-commit", (
            *entries, providers.HubFile("README.md", 21, "MD", False),
        ))

    monkeypatch.setattr(providers, "search", lambda *args, **kwargs: providers.SearchPage([item], None))
    monkeypatch.setattr(providers, "hf_model_files", files)
    monkeypatch.setattr(providers, "hf_model_revisions",
                        lambda repo: [providers.HubRevision("old-sha", "Commit", "First version", "2026-01-01")])

    async def exercise():
        app = DataHubApp(config=Config(tmp_path))
        async with app.run_test(size=(125, 45)) as pilot:
            await app.workers.wait_for_complete()
            app.query_one("#m-table", DataTable).focus()
            await pilot.press("f")
            await app.workers.wait_for_complete()
            modal = app.screen
            assert isinstance(modal, RepoFilesModal)
            table = modal.query_one("#repo-table", DataTable)
            assert table.row_count == 2

            modal.query_one("#repo-checkpoints", Checkbox).value = False
            await pilot.pause()
            assert table.row_count == 3
            modal.query_one("#repo-filter", Input).value = "version-2"
            await pilot.pause()
            assert table.row_count == 1
            modal.query_one("#repo-filter", Input).value = ""
            modal.query_one("#repo-checkpoints", Checkbox).value = True
            modal.query_one("#repo-revisions", Select).value = "old-sha"
            await pilot.pause()
            await app.workers.wait_for_complete()
            assert table.row_count == 1 and modal.snapshot.commit == "old-sha-commit"
            table.focus()
            await pilot.press("enter")
            review = app.screen
            assert isinstance(review, PullModal)
            assert review.filename == PATHS[0] and review.revision == "old-sha-commit"

    asyncio.run(exercise())
