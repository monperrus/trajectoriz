"""Extra folders listed under `memory_exclude` stay out of per-repo scans.

A big archive of trajectories (tens of thousands of files) made every memory
listing and every `reindex --dir` walk it; it is still indexed and searched
through the global scan.
"""
from __future__ import annotations

import argparse
import json

import pytest

import trajectoriz as tz
from trajectoriz import cli


@pytest.fixture
def archive(tmp_path, monkeypatch):
    """An extra folder holding one session of /repo, and a config naming it."""
    repo = "/repo"
    folder = tmp_path / "archive"
    session = folder / "proj" / "s1.jsonl"
    session.parent.mkdir(parents=True)
    session.write_text(json.dumps({
        "type": "user", "sessionId": "s1", "cwd": repo,
        "timestamp": "2026-01-01T00:00:00Z", "message": {"content": "archived work"},
    }) + "\n")
    config = {"folders": [str(folder) + "/"], "memory_exclude": [str(folder)]}
    monkeypatch.setattr(tz, "load_config", lambda config_path=None: dict(config))
    monkeypatch.setattr(tz, "_iter_live_local_records", lambda cwd: iter(()))
    monkeypatch.setattr(tz, "_cache_dir", lambda cache_dir=None: tmp_path)
    return repo, session, config


def _sources(records):
    return [r.source for r in records]


def test_local_scan_sees_the_archive_without_exclusion(archive):
    repo, session, _ = archive
    assert _sources(tz.iter_local_records(repo)) == [session]


def test_memory_scan_skips_an_excluded_folder_without_walking_it(archive, monkeypatch):
    repo, _, _ = archive
    real = tz._rglob_outside_fuse

    def walk(folder, *a, **k):
        assert "archive" not in str(folder), "an excluded folder must not be walked"
        return real(folder, *a, **k)

    monkeypatch.setattr(tz, "_rglob_outside_fuse", walk)
    assert _sources(tz.iter_local_records(repo, skip_folders=tz.memory_excluded_folders())) == []


def test_exclusion_matches_however_the_path_is_written(archive, monkeypatch):
    repo, _, config = archive
    config["memory_exclude"] = [config["memory_exclude"][0] + "//./"]
    assert _sources(tz.iter_local_records(repo, skip_folders=config["memory_exclude"])) == []


def test_memory_mount_lists_nothing_from_an_excluded_folder(archive):
    pytest.importorskip("fuse")
    from trajectoriz._memoryfs import MemoryFS

    repo, _, _ = archive
    names = MemoryFS(repo).readdir("/", None)
    assert [n for n in names if n.endswith(".atif.json")] == []


def test_reindex_dir_skips_it_but_the_global_reindex_indexes_it(archive, monkeypatch, tmp_path):
    import trajectoriz._fts as fts

    repo, session, _ = archive
    db = tmp_path / "fts.db"
    monkeypatch.setattr(fts, "fts_db_path", lambda cache_dir=None: db)

    cli.cmd_reindex(argparse.Namespace(dir=repo, local=False))
    assert fts.search_fts([["archived"]], db_path=db) == []

    monkeypatch.setattr(tz, "iter_all_records", lambda: tz.iter_local_records(repo))
    cli.cmd_reindex(argparse.Namespace(dir=None, local=False))
    assert [m[0].source for m in fts.search_fts([["archived"]], db_path=db)] == [session]


def test_a_single_string_is_one_folder(monkeypatch):
    monkeypatch.setattr(tz, "load_config", lambda config_path=None: {"memory_exclude": "~/a"})
    assert tz.memory_excluded_folders() == ["~/a"]
