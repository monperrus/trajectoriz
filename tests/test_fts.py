"""Tests for the SQLite FTS5 backend (_fts.py and SqliteBackend)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

import trajectoriz as tz
from trajectoriz._fts import build_index, fts_db_path, search_fts, source_from_json
from trajectoriz._search import SqliteBackend


# ── Fixtures ─────────────────────────────────────────────────────────────────


def _write_claude_traj(path: Path, first_msg: str, deep_content: str) -> None:
    """Write a minimal Claude JSONL trajectory."""
    lines = [
        {"type": "user", "sessionId": "s1", "timestamp": "2024-03-01T10:00:00Z",
         "message": {"content": first_msg}},
        {"type": "assistant", "timestamp": "2024-03-01T10:01:00Z", "message": {
            "model": "claude-sonnet-4-6",
            "content": [
                {"type": "tool_use", "id": "c1", "name": "Bash",
                 "input": {"command": "echo hello"}},
            ],
        }},
        {"type": "user", "timestamp": "2024-03-01T10:02:00Z", "message": {
            "content": [
                {"type": "tool_result", "tool_use_id": "c1", "content": deep_content},
            ],
        }},
        {"type": "assistant", "timestamp": "2024-03-01T10:03:00Z", "message": {
            "model": "claude-sonnet-4-6",
            "content": [{"type": "text", "text": "Done."}],
        }},
    ]
    path.write_text("\n".join(json.dumps(l) for l in lines) + "\n")


@pytest.fixture()
def traj_dir(tmp_path: Path) -> Path:
    d = tmp_path / "trajs"
    d.mkdir()
    return d


@pytest.fixture()
def db_path(tmp_path: Path) -> Path:
    return tmp_path / "fts.db"


# ── fts_db_path ───────────────────────────────────────────────────────────────


def test_fts_db_path_default():
    p = fts_db_path()
    assert p.name == "fts.db"
    assert "trajectoriz" in str(p)


def test_fts_db_path_custom(tmp_path):
    p = fts_db_path(cache_dir=tmp_path)
    assert p == tmp_path / "fts.db"


# ── source_from_json ──────────────────────────────────────────────────────────


def test_source_from_json_absolute_path():
    src = source_from_json("/home/user/.claude/projects/foo/bar.jsonl")
    assert isinstance(src, Path)
    assert str(src) == "/home/user/.claude/projects/foo/bar.jsonl"


def test_source_from_json_dict():
    d = {"type": "opencode", "session_id": "abc"}
    src = source_from_json(json.dumps(d))
    assert isinstance(src, dict)
    assert src["session_id"] == "abc"


# ── build_index ───────────────────────────────────────────────────────────────


def test_build_index_basic(traj_dir, db_path):
    f = traj_dir / "a.jsonl"
    _write_claude_traj(f, "fix the login bug", "ERROR: NullPointerException in auth module")
    rec = tz.TrajectoryRecord("cl-aaa", "claude", "2024-03-01T10:00:00Z", "fix the login bug", f)

    indexed, skipped = build_index([rec], db_path=db_path)

    assert indexed == 1
    assert skipped == 0
    assert db_path.exists()


def test_build_index_incremental(traj_dir, db_path):
    f = traj_dir / "b.jsonl"
    _write_claude_traj(f, "refactor the cache", "CacheManager: hit ratio 0.42")
    rec = tz.TrajectoryRecord("cl-bbb", "claude", "2024-03-01T10:00:00Z", "refactor the cache", f)

    indexed1, skipped1 = build_index([rec], db_path=db_path)
    indexed2, skipped2 = build_index([rec], db_path=db_path)

    assert indexed1 == 1 and skipped1 == 0
    assert indexed2 == 0 and skipped2 == 1  # mtime unchanged → skipped


def test_build_index_force_reindexes(traj_dir, db_path):
    f = traj_dir / "c.jsonl"
    _write_claude_traj(f, "cleanup deps", "removing unused packages")
    rec = tz.TrajectoryRecord("cl-ccc", "claude", "2024-03-01T10:00:00Z", "cleanup deps", f)

    build_index([rec], db_path=db_path)
    indexed, skipped = build_index([rec], db_path=db_path, force=True)

    assert indexed == 1
    assert skipped == 0


def test_build_index_multiple_records(traj_dir, db_path):
    recs = []
    for i in range(3):
        f = traj_dir / f"session_{i}.jsonl"
        _write_claude_traj(f, f"task {i}", f"unique_token_{i} content here")
        recs.append(tz.TrajectoryRecord(f"cl-{i:03d}", "claude", "2024-03-01", f"task {i}", f))

    indexed, skipped = build_index(recs, db_path=db_path)
    assert indexed == 3
    assert skipped == 0


# ── search_fts ────────────────────────────────────────────────────────────────


def test_search_fts_finds_deep_match(traj_dir, db_path):
    f = traj_dir / "deep.jsonl"
    _write_claude_traj(f, "investigate performance", "profiler reveals hotspot in rendering pipeline")
    rec = tz.TrajectoryRecord("cl-deep", "claude", "2024-03-01T10:00:00Z", "investigate performance", f)
    build_index([rec], db_path=db_path)

    matches = search_fts([["hotspot"]], db_path=db_path)

    assert len(matches) >= 1
    result_rec, step_id, snippet = matches[0]
    assert result_rec.id == "cl-deep"
    assert result_rec.agent == "claude"
    assert "hotspot" in snippet.lower()


def test_search_fts_no_match(traj_dir, db_path):
    f = traj_dir / "nomatch.jsonl"
    _write_claude_traj(f, "build the widget", "widget compiled successfully")
    rec = tz.TrajectoryRecord("cl-nm", "claude", "2024-03-01T10:00:00Z", "build the widget", f)
    build_index([rec], db_path=db_path)

    matches = search_fts([["xyzzy_nonexistent"]], db_path=db_path)
    assert matches == []


def test_search_fts_or_terms(traj_dir, db_path):
    f1 = traj_dir / "s1.jsonl"
    f2 = traj_dir / "s2.jsonl"
    _write_claude_traj(f1, "alpha task", "unique_alpha_word result here")
    _write_claude_traj(f2, "beta task", "unique_beta_word result here")
    recs = [
        tz.TrajectoryRecord("cl-s1", "claude", "2024-03-01", "alpha task", f1),
        tz.TrajectoryRecord("cl-s2", "claude", "2024-03-01", "beta task", f2),
    ]
    build_index(recs, db_path=db_path)

    matches = search_fts([["unique_alpha_word"], ["unique_beta_word"]], db_path=db_path)
    ids = {r.id for r, _, _ in matches}
    assert "cl-s1" in ids
    assert "cl-s2" in ids


def test_search_fts_missing_db(tmp_path):
    with pytest.raises(FileNotFoundError, match="FTS index not found"):
        search_fts([["anything"]], db_path=tmp_path / "nonexistent.db")


def test_search_fts_returns_step_id(traj_dir, db_path):
    f = traj_dir / "steps.jsonl"
    _write_claude_traj(f, "run diagnostics", "diagnostic_marker found in step")
    rec = tz.TrajectoryRecord("cl-st", "claude", "2024-03-01T10:00:00Z", "run diagnostics", f)
    build_index([rec], db_path=db_path)

    matches = search_fts([["diagnostic_marker"]], db_path=db_path)
    assert len(matches) >= 1
    _, step_id, _ = matches[0]
    assert isinstance(step_id, int)
    assert step_id >= 1


def test_search_fts_reconstructs_path_source(traj_dir, db_path):
    f = traj_dir / "pathsrc.jsonl"
    _write_claude_traj(f, "path source test", "path_source_token content")
    rec = tz.TrajectoryRecord("cl-ps", "claude", "2024-03-01", "path source test", f)
    build_index([rec], db_path=db_path)

    matches = search_fts([["path_source_token"]], db_path=db_path)
    assert matches
    result_rec, _, _ = matches[0]
    assert isinstance(result_rec.source, Path)
    assert result_rec.source == f


# ── SqliteBackend ─────────────────────────────────────────────────────────────


def test_sqlite_backend_search(traj_dir, db_path):
    f = traj_dir / "backend.jsonl"
    _write_claude_traj(f, "backend test", "backend_unique_marker in tool result")
    rec = tz.TrajectoryRecord("cl-be", "claude", "2024-03-01", "backend test", f)
    build_index([rec], db_path=db_path)

    backend = SqliteBackend(db_path=db_path)
    matches = backend.search([], [["backend_unique_marker"]])

    assert len(matches) >= 1
    result_rec, step_id, snippet = matches[0]
    assert result_rec.id == "cl-be"
    assert "backend_unique_marker" in snippet.lower()


def test_sqlite_backend_missing_db_autobuilds(traj_dir, db_path, monkeypatch, capsys):
    f = traj_dir / "auto.jsonl"
    _write_claude_traj(f, "autobuild test", "autobuild_unique_marker in tool result")
    rec = tz.TrajectoryRecord("cl-au", "claude", "2024-03-01", "autobuild test", f)
    monkeypatch.setattr(tz, "iter_all_records", lambda: iter([rec]))

    backend = SqliteBackend(db_path=db_path)
    assert not db_path.exists()
    matches = backend.search([], [["autobuild_unique_marker"]])

    assert db_path.exists()
    assert len(matches) >= 1
    assert matches[0][0].id == "cl-au"
    assert "building it now" in capsys.readouterr().err


# --------------------------------------------------------------------------- #
# stale_summary: stale only once an unseen change has waited STALE_AFTER
# --------------------------------------------------------------------------- #

def _index_with_newest(tmp_path, mtime):
    import sqlite3

    from trajectoriz import _fts

    path = tmp_path / "fts.db"
    conn = sqlite3.connect(str(path))
    _fts._init_schema(conn)
    conn.execute("INSERT INTO records (traj_id, source_mtime) VALUES ('a', ?)", (mtime,))
    conn.commit()
    conn.close()
    return path


DAY = 86400.0


@pytest.mark.parametrize(
    "disk, age, stale",
    [
        ([900.0], 2 * DAY, False),  # nothing newer than the index
        ([1100.0], DAY, False),  # unseen for exactly STALE_AFTER: not yet stale
        ([1100.0], DAY + 1, True),  # unseen for longer: the refresh stopped
        ([1100.0, 5 * DAY], DAY + 1, True),  # the oldest unseen change dates the lag
    ],
)
def test_stale_summary(tmp_path, monkeypatch, disk, age, stale):
    from trajectoriz import _fts

    assert _fts.STALE_AFTER == DAY
    path = _index_with_newest(tmp_path, 1000.0)
    monkeypatch.setattr(_fts, "_source_mtimes", lambda: iter(disk))
    warning = _fts.stale_summary(db_path=path, now=1100.0 + age)
    assert (warning is not None) is stale
    if warning is not None:
        assert "trajectoriz-cli reindex" in warning


def test_stale_summary_ignores_sessions_being_written(tmp_path, monkeypatch):
    """A live session is always newer than the index; alone it is not staleness."""
    from trajectoriz import _fts

    path = _index_with_newest(tmp_path, 1000.0)
    now = 1000.0 + 10 * DAY
    monkeypatch.setattr(_fts, "_source_mtimes", lambda: iter([900.0, now - 5]))
    assert _fts.stale_summary(db_path=path, now=now) is None


def test_stale_summary_empty_index(tmp_path, monkeypatch):
    from trajectoriz import _fts

    path = _index_with_newest(tmp_path, 0.0)
    monkeypatch.setattr(_fts, "_source_mtimes", lambda: iter([]))
    assert _fts.stale_summary(db_path=path, now=1e9) is None


def _hold_write_lock(db: Path, seconds: float):
    import sqlite3
    import threading

    conn = sqlite3.connect(str(db), check_same_thread=False)
    conn.execute("BEGIN IMMEDIATE")
    timer = threading.Timer(seconds, lambda: (conn.commit(), conn.close()))
    timer.start()
    return timer


def _one_record(tmp_path):
    f = tmp_path / "s.jsonl"
    _write_claude_traj(f, "fix the lock", "deep content")
    return tz.TrajectoryRecord("cl-lock", "claude", "2024-03-01T10:00:00Z", "fix the lock", f)


def test_build_index_waits_for_a_concurrent_writer(tmp_path, monkeypatch):
    import trajectoriz._fts as fts

    db = tmp_path / "fts.db"
    build_index([], db_path=db)
    monkeypatch.setattr(fts, "WRITER_WAIT_SECONDS", 5.0)
    timer = _hold_write_lock(db, 1.0)
    try:
        assert build_index([_one_record(tmp_path)], db_path=db) == (1, 0)
    finally:
        timer.join()


def test_build_index_still_fails_past_the_wait(tmp_path, monkeypatch):
    import sqlite3

    import trajectoriz._fts as fts

    db = tmp_path / "fts.db"
    build_index([], db_path=db)
    monkeypatch.setattr(fts, "WRITER_WAIT_SECONDS", 0.2)
    timer = _hold_write_lock(db, 1.5)
    try:
        with pytest.raises(sqlite3.OperationalError, match="locked"):
            build_index([_one_record(tmp_path)], db_path=db)
    finally:
        timer.join()


def _records(tmp_path, n):
    out = []
    for i in range(n):
        f = tmp_path / f"r{i}.jsonl"
        _write_claude_traj(f, f"task {i}", f"batchword content {i}")
        out.append(tz.TrajectoryRecord(f"cl-r{i}", "claude", "2024-03-01T10:00:00Z", f"task {i}", f))
    return out


def test_search_is_not_blocked_by_a_writer(tmp_path):
    """A refresh holding the write lock (spilling its cache, committing) must
    not make searches fail: the index runs in WAL mode."""
    import sqlite3

    db = tmp_path / "fts.db"
    build_index(_records(tmp_path, 2), db_path=db)
    writer = sqlite3.connect(str(db), timeout=0)
    try:
        writer.execute("BEGIN EXCLUSIVE")
        writer.execute("DELETE FROM records")
        reader = sqlite3.connect(str(db), timeout=0)
        try:
            assert reader.execute("SELECT count(*) FROM records").fetchone()[0] == 2
        finally:
            reader.close()
        assert len(search_fts([["batchword"]], db_path=db)) == 2
    finally:
        writer.rollback()
        writer.close()


def test_build_index_commits_in_batches(tmp_path, monkeypatch):
    """A long refresh commits as it goes, so other writers (a purge) wait at
    most one batch, and searches see progress."""
    import sqlite3

    import trajectoriz._fts as fts

    monkeypatch.setattr(fts, "COMMIT_EVERY", 2)
    db = tmp_path / "fts.db"
    build_index([], db_path=db)
    seen = []

    def records():
        for i, rec in enumerate(_records(tmp_path, 5)):
            if i == 4:
                other = sqlite3.connect(str(db), timeout=0)
                try:
                    seen.append(other.execute("SELECT count(*) FROM records").fetchone()[0])
                    other.execute("DELETE FROM records WHERE traj_id = 'cl-r0'")
                    other.commit()
                finally:
                    other.close()
            yield rec

    assert build_index(records(), db_path=db) == (5, 0)
    assert seen == [4]


def _step_ids(db):
    """Rows of steps_fts per trajectory, and the rows step_ranges accounts for."""
    import sqlite3

    conn = sqlite3.connect(str(db))
    try:
        rows = conn.execute("SELECT rowid, traj_id FROM steps_fts ORDER BY rowid").fetchall()
        covered = [
            (rowid, traj_id)
            for first, last, traj_id in conn.execute("SELECT * FROM step_ranges ORDER BY first_rowid")
            for rowid in range(first, last + 1)
        ]
        return rows, covered
    finally:
        conn.close()


def test_reindexing_never_scans_the_whole_index(tmp_path, monkeypatch):
    """steps_fts.traj_id is UNINDEXED: a statement filtering on it without a
    rowid reads the whole index, once per changed trajectory."""
    import sqlite3

    import trajectoriz._fts as fts

    db = tmp_path / "fts.db"
    records = _records(tmp_path, 3)
    build_index(records, db_path=db)
    statements = []
    connect = sqlite3.connect

    def traced(*args, **kwargs):
        conn = connect(*args, **kwargs)
        conn.set_trace_callback(statements.append)
        return conn

    monkeypatch.setattr(fts.sqlite3, "connect", traced)
    build_index(records, db_path=db, force=True)
    deletes = [s for s in statements if s.startswith("DELETE FROM steps_fts")]
    assert len(deletes) == 3
    assert all("rowid BETWEEN" in s for s in deletes)
    assert not [s for s in statements if s.startswith("SELECT rowid, traj_id FROM steps_fts")]


def test_reindexing_replaces_only_the_changed_trajectory(tmp_path):
    db = tmp_path / "fts.db"
    records = _records(tmp_path, 3)
    build_index(records, db_path=db)
    before, _ = _step_ids(db)
    _write_claude_traj(records[1].source, "task 1", "replacedword content")
    assert build_index([records[1]], db_path=db, force=True) == (1, 0)
    rows, covered = _step_ids(db)
    assert rows == covered
    assert sorted(t for _, t in rows) == sorted(t for _, t in before)
    assert [m[0].id for m in search_fts([["replacedword"]], db_path=db)] == ["cl-r1"]
    assert len(search_fts([["batchword"]], db_path=db)) == 2


def test_an_index_without_step_ranges_is_migrated(tmp_path):
    """An index built before step_ranges, with one trajectory's rows split."""
    import sqlite3

    db = tmp_path / "fts.db"
    records = _records(tmp_path, 3)
    build_index(records, db_path=db)
    conn = sqlite3.connect(str(db))
    conn.execute("DROP TABLE step_ranges")
    conn.execute("PRAGMA user_version = 0")
    conn.execute("INSERT INTO steps_fts (content, traj_id, step_id) VALUES ('strayword', 'cl-r0', 9)")
    conn.commit()
    conn.close()
    build_index([], db_path=db)
    rows, covered = _step_ids(db)
    assert rows == covered
    assert len(search_fts([["strayword"]], db_path=db)) == 1
    build_index([records[0]], db_path=db, force=True)
    rows, covered = _step_ids(db)
    assert rows == covered
    assert search_fts([["strayword"]], db_path=db) == []
    assert len(search_fts([["batchword"]], db_path=db)) == 3


def test_rows_purged_by_another_program_do_not_break_reindexing(tmp_path):
    import sqlite3

    db = tmp_path / "fts.db"
    records = _records(tmp_path, 3)
    build_index(records, db_path=db)
    conn = sqlite3.connect(str(db))
    conn.execute("DELETE FROM steps_fts WHERE traj_id = 'cl-r2'")
    conn.commit()
    conn.close()
    assert build_index(records[:2], db_path=db, force=True) == (2, 0)
    assert build_index(records, db_path=db, force=True) == (3, 0)
    rows, covered = _step_ids(db)
    assert rows == covered
    assert len(search_fts([["batchword"]], db_path=db)) == 3


def test_rows_appended_by_an_older_version_are_tracked(tmp_path):
    import sqlite3

    db = tmp_path / "fts.db"
    records = _records(tmp_path, 2)
    build_index(records, db_path=db)
    conn = sqlite3.connect(str(db))
    conn.execute("INSERT INTO steps_fts (content, traj_id, step_id) VALUES ('oldwriter', 'cl-r1', 9)")
    conn.commit()
    conn.close()
    build_index([records[1]], db_path=db, force=True)
    rows, covered = _step_ids(db)
    assert rows == covered
    assert search_fts([["oldwriter"]], db_path=db) == []


# ── reindex --purge ───────────────────────────────────────────────────────────

SECRET = "zq7secretzq7value"


def _files_with(folder, word):
    """Names of the files under folder that hold word."""
    return {p.name for p in folder.rglob("*") if p.is_file() and word.encode() in p.read_bytes()}


def _leaky_index(tmp_path, monkeypatch):
    """Two sessions, one with SECRET, indexed twice as it grew, under a fake HOME."""
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    project = tmp_path / "home/.claude/projects/p"
    project.mkdir(parents=True)
    leaky, other = project / "leaky.jsonl", project / "other.jsonl"
    _write_claude_traj(leaky, "leaky task", f"token {SECRET}")
    _write_claude_traj(other, "other task", "batchword stays")
    db = fts_db_path()
    build_index(tz.iter_all_records(), db_path=db)
    _write_claude_traj(leaky, "leaky task", f"token {SECRET} and more")
    build_index(tz.iter_all_records(), db_path=db, force=True)
    ids = {r.source.name: r.id for r in tz.iter_all_records() if isinstance(r.source, Path)}
    return db, leaky, ids["leaky.jsonl"]


def _purge(*ids):
    from types import SimpleNamespace

    from trajectoriz import cli

    cli.cmd_reindex(SimpleNamespace(purge=list(ids), dir=None, local=False))


@pytest.mark.parametrize("redact", [True, False])
def test_purge_erases_the_secret_from_every_cache_file(tmp_path, monkeypatch, capsys, redact):
    db, leaky, traj_id = _leaky_index(tmp_path, monkeypatch)
    if redact:
        _write_claude_traj(leaky, "leaky task", "token REDACTED")
    else:
        leaky.unlink()
    before = _files_with(db.parent, SECRET)
    assert before & {"fts.db", "fts.db-wal"}
    assert any(name.endswith(".pkl") for name in before)
    _purge(traj_id)
    assert _files_with(db.parent, SECRET) == set()
    assert len(search_fts([["REDACTED"]], db_path=db)) == int(redact)
    assert len(search_fts([["batchword"]], db_path=db)) == 1
    rows, covered = _step_ids(db)
    assert rows == covered
    assert ("indexed again" if redact else "source gone") in capsys.readouterr().out


def test_a_plain_reindex_leaves_the_secret_behind(tmp_path, monkeypatch):
    """The known negative: without --purge, the words survive in the file."""
    import sqlite3

    db, leaky, _ = _leaky_index(tmp_path, monkeypatch)
    _write_claude_traj(leaky, "leaky task", "token REDACTED")
    build_index(tz.iter_all_records(), db_path=db, force=True)
    conn = sqlite3.connect(str(db))
    conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    conn.close()
    assert "fts.db" in _files_with(db.parent, SECRET)


def test_purge_of_an_unknown_id_changes_nothing(tmp_path, monkeypatch):
    db, _, traj_id = _leaky_index(tmp_path, monkeypatch)
    with pytest.raises(SystemExit) as exc:
        _purge(traj_id, "cl-unknown")
    assert exc.value.code == 2
    assert len(search_fts([[SECRET]], db_path=db)) == 1


def test_purge_reports_a_reader_holding_the_wal(tmp_path, monkeypatch):
    import sqlite3

    import trajectoriz._fts as fts

    db, leaky, traj_id = _leaky_index(tmp_path, monkeypatch)
    leaky.unlink()
    monkeypatch.setattr(fts, "WRITER_WAIT_SECONDS", 0.2)
    reader = sqlite3.connect(str(db))
    try:
        reader.execute("BEGIN")
        reader.execute("SELECT count(*) FROM records").fetchone()
        with pytest.raises(SystemExit) as exc:
            _purge(traj_id)
        assert exc.value.code == 75
    finally:
        reader.close()


def test_secure_delete_is_switched_off(tmp_path):
    import sqlite3

    db = tmp_path / "fts.db"
    build_index(_records(tmp_path, 1), db_path=db)
    conn = sqlite3.connect(str(db))
    conn.execute("INSERT INTO steps_fts (steps_fts, rank) VALUES ('secure-delete', 1)")
    conn.commit()
    build_index([], db_path=db)
    assert conn.execute("SELECT v FROM steps_fts_config WHERE k = 'secure-delete'").fetchone() == (0,)
    conn.close()


# ── search_sessions ──────────────────────────────────────────────────────────


def _sessions_index(tmp_path, db_path, sessions):
    """Index {name: (timestamp, first message, later messages)}; return the records by name."""
    records = {}
    for name, (timestamp, *messages) in sessions.items():
        path = tmp_path / f"{name}.jsonl"
        path.write_text("".join(
            json.dumps({"type": "user", "sessionId": name, "message": {"content": text}}) + "\n"
            for text in messages
        ))
        records[name] = tz.TrajectoryRecord(name, "claude", timestamp, messages[0], path)
    build_index(records.values(), db_path=db_path)
    return records


def test_search_sessions_agrees_with_search_fts(tmp_path, db_path):
    from trajectoriz._fts import search_sessions

    _sessions_index(tmp_path, db_path, {
        "old": ("2026-01-01", "hello", "a marmot and much other text " + "word " * 50, "marmot"),
        "new": ("2026-03-01", "marmot first", "nothing"),
        "none": ("2026-02-01", "nothing here"),
        "noise": ("2026-04-01", "Reply with exactly: ok", "marmot"),
    })
    best = {}
    for rec, step_id, snippet in search_fts([["marmot"]], db_path=db_path):
        best.setdefault(rec.id, (rec, step_id, snippet))
    total, found = search_sessions([["marmot"]], 10, db_path=db_path)
    assert (total, [rec.id for rec, _, _ in found]) == (2, ["new", "old"])
    assert found == [best["new"], best["old"]]

    assert search_sessions([["marmot"]], 1, 1, db_path=db_path) == (2, [best["old"]])
    assert search_sessions([["marmot"]], 0, db_path=db_path) == (2, [])
    assert search_sessions([["absentword"]], 10, db_path=db_path) == (0, [])


def test_search_sessions_after_a_session_was_reindexed(tmp_path, db_path):
    from trajectoriz._fts import search_sessions

    sessions = {"a": ("2026-01-01", "alpha", "marmot"), "b": ("2026-01-02", "beta", "marmot")}
    records = _sessions_index(tmp_path, db_path, sessions)
    build_index([records["a"]], db_path=db_path, force=True)
    assert [r.id for r, _, _ in search_sessions([["marmot"]], 5, db_path=db_path)[1]] == ["b", "a"]
    assert [r.id for r, _, _ in search_sessions([["alpha"]], 5, db_path=db_path)[1]] == ["a"]


def test_search_sessions_dates_the_sessions_from_an_index_alone(tmp_path, db_path):
    import sqlite3

    _sessions_index(tmp_path, db_path, {"a": ("2026-01-01", "alpha")})
    conn = sqlite3.connect(db_path)
    plan = conn.execute("EXPLAIN QUERY PLAN SELECT traj_id, timestamp FROM records").fetchall()
    conn.close()
    assert "COVERING INDEX records_date" in plan[0][3]
