from urllib.error import HTTPError

import pytest

from datahub import providers as p


@pytest.mark.parametrize(("raw", "expected"), [
    ("n<1K", "< 1K"), ("n1K<n<10K", "1K–10K"), ("10K<n<100K", "10K–100K"),
    ("100K<n<1M", "100K–1M"), ("1M<n<10M", "1M–10M"), ("10M<n<100M", "10M–100M"),
    ("100M<n<1B", "100M–1B"), ("1B<n<10B", "1B–10B"), ("n>1T", "> 1T"), ("bogus", "-"),
])
def test_scale(raw, expected):
    assert p.normalize_scale(raw) == expected
    assert p.format_rows(187213) == "187.2K rows"


def test_list_card_configs():
    assert p.card_dataset_stats({"dataset_info": [
        {"download_size": 30, "splits": {"train": {"num_examples": 10}}},
        {"dataset_size": 40, "splits": [{"num_examples": 20}]},
    ]}) == p.DatasetStats(70, 30)
    assert p.card_dataset_stats({"dataset_info": {"download_size": 3}}) == p.DatasetStats(3)


@pytest.mark.parametrize("kind", ["viewer", "mainSize", "usedStorage"])
def test_stats_viewer_and_fallback(kind, monkeypatch):
    queries = []
    monkeypatch.setattr(p, "_hf_token", lambda: None)

    def json_call(url, token):
        queries.append(url)
        if "datasets-server" in url:
            if kind != "viewer":
                raise HTTPError(url, 404, "none", {}, None)
            return {"size": {"dataset": {"num_bytes_original_files": 120, "num_bytes_parquet_files": 50, "num_rows": 187213}}, "partial": True}, ""
        return ({kind: 100}, "")

    monkeypatch.setattr(p, "_json", json_call)
    result = p.fetch_hf_dataset_stats("demo/dataset")
    assert result.disk_bytes == (120 if kind == "viewer" else 100)
    assert result.partial == (kind == "viewer")
    if result.partial:
        item = p.apply_dataset_stats(p.SearchItem("hf", "demo/dataset"), result)
        assert item.rows_bucket == "187.2K+ rows" and item.size_label.endswith("+")
        assert len(queries) == 1
    else:
        assert len(queries) == 2 and "expand=usedStorage&expand=mainSize" in queries[1]


def test_enrichment_cached_and_max_min(monkeypatch):
    calls = []
    monkeypatch.setattr(p, "_DATASET_STATS", {})

    def stats(repo):
        calls.append(repo)
        return p.DatasetStats(2 * p.GIB, 1400000)

    monkeypatch.setattr(p, "fetch_hf_dataset_stats", stats)
    item = p.SearchItem("hf", "demo/cached")
    assert p.resolve_dataset_page([item], p.SearchOptions(max_gb=1)) == []
    result = p.resolve_dataset_page([item], p.SearchOptions(min_gb=1))
    assert result[0].rows_bucket == "1.4M rows"
    assert calls == ["demo/cached"]



@pytest.mark.parametrize(("main_size", "expected"), [(4000, 4000), (None, 42)])
def test_parquet_only_viewer_cross_checks_repository_size(monkeypatch, main_size, expected):
    def json_call(url, token):
        if "datasets-server" in url:
            return {"size": {"dataset": {"num_bytes_parquet_files": 42, "num_rows": 100}}}, ""
        return {"mainSize": main_size}, ""

    monkeypatch.setattr(p, "_hf_token", lambda: None)
    monkeypatch.setattr(p, "_json", json_call)
    assert p.fetch_hf_dataset_stats("demo/subset") == p.DatasetStats(expected, 100)
