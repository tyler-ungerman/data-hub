import io

from datahub import providers
from datahub.progress import PullProgress


def test_http_copy_reports_bytes_and_final_total(tmp_path, monkeypatch):
    response = io.BytesIO(b"abc")
    response.headers = {"Content-Length": "3"}
    monkeypatch.setattr(providers, "urlopen", lambda *args, **kwargs: response)
    updates = []
    destination = tmp_path / "example"
    providers._copy_url("https://example.test/file", destination, progress=updates.append)
    assert destination.read_bytes() == b"abc"
    assert (updates[0].completed, updates[0].total) == (0, 3)
    assert (updates[-1].completed, updates[-1].total) == (3, 3)


def test_byte_rate_and_eta():
    event = PullProgress("model", completed=1024, total=4096, unit="B", elapsed=2)
    assert event.detail == "1.0 KB / 4.0 KB · 512.0 B/s · ETA 0:06"
    assert "ETA" not in PullProgress("model", completed=1024, unit="B", elapsed=2).detail


def test_hub_progress_uses_byte_counter_when_available():
    updates = []
    tqdm_class = providers._hub_progress_class(updates.append)
    with tqdm_class(desc="Downloading bytes", total=512, unit="B") as network:
        network.update(512)
    with tqdm_class(desc="Reconstructing", total=512, unit="B", mininterval=0) as download:
        download.update(256)
    with tqdm_class(desc="Fetching files", total=2, mininterval=0) as files:
        files.update(1)
    assert all(update.unit == "B" for update in updates)
    assert any(update.completed == 256 and update.total == 512 for update in updates)


def test_external_cli_events_keep_speed_and_eta(monkeypatch):
    class Child:
        stdout = iter(["\x1b[2Kpulling  42%  2 GB/5 GB  55 MB/s  56s\r", "success\n"])
        returncode = 0

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def wait(self):
            return self.returncode

    monkeypatch.setattr(providers, "_executable", lambda name: name)
    monkeypatch.setattr(providers.subprocess, "Popen", lambda *args, **kwargs: Child())
    updates = []
    providers._pull_command("ollama", "pull", "example", progress=updates.append, native_progress=False)
    assert updates[0].completed == 42 and updates[0].total == 100
    assert updates[0].message == "pulling  42%  2 GB/5 GB  55 MB/s  56s"
    assert updates[-1].message == "success"
