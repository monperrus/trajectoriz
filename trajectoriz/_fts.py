"""SQLite FTS5 index for trajectory full-text search."""
from __future__ import annotations

import bisect
import json
import sqlite3
import time
from pathlib import Path
from typing import Iterable, Iterator

import trajectoriz as tz

# How long build_index waits for a concurrent writer to commit.
WRITER_WAIT_SECONDS = 600.0

# build_index commits after this many changed trajectories, so another writer
# (a purge, a second refresh) waits for one batch, never for a whole refresh.
COMMIT_EVERY = 200

TrajRecord = tz.TrajectoryRecord

_FTS_DB_NAME = "fts.db"

# PRAGMA user_version of an index whose step_ranges covers all of steps_fts.
_SCHEMA_VERSION = 1


def fts_db_path(cache_dir: Path | None = None) -> Path:
    return tz._cache_dir(cache_dir) / _FTS_DB_NAME


def _init_schema(conn: sqlite3.Connection) -> None:
    # WAL: searches read the last commit while a refresh writes, instead of
    # failing with "database is locked" whenever the writer holds its
    # exclusive lock (cache spill, commit). Persistent, stored in the file.
    conn.execute("PRAGMA journal_mode=WAL")
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS records (
            traj_id      TEXT PRIMARY KEY,
            agent        TEXT NOT NULL DEFAULT '',
            timestamp    TEXT NOT NULL DEFAULT '',
            first_msg    TEXT NOT NULL DEFAULT '',
            source_json  TEXT NOT NULL DEFAULT '',
            source_mtime REAL NOT NULL DEFAULT 0.0
        );

        CREATE VIRTUAL TABLE IF NOT EXISTS steps_fts USING fts5(
            content,
            traj_id  UNINDEXED,
            step_id  UNINDEXED,
            tokenize = 'unicode61'
        );

        CREATE TABLE IF NOT EXISTS step_ranges (
            first_rowid INTEGER PRIMARY KEY,
            last_rowid  INTEGER NOT NULL,
            traj_id     TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS step_ranges_traj ON step_ranges (traj_id);
        -- Dates every session without reading its row, which lies between the steps' pages.
        CREATE INDEX IF NOT EXISTS records_date ON records (traj_id, timestamp);
    """)
    # Overwrite the freed pages, so a deleted step's text does not stay in the file.
    conn.execute("PRAGMA secure_delete=ON")
    # FTS5's own secure-delete looks every deleted word up in the whole index:
    # seconds per trajectory on a big one. purge() is the way to erase a session.
    if conn.execute("SELECT 1 FROM steps_fts_config WHERE k = 'secure-delete' AND v <> 0").fetchone():
        conn.execute("INSERT INTO steps_fts (steps_fts, rank) VALUES ('secure-delete', 0)")
        conn.commit()
    if conn.execute("PRAGMA user_version").fetchone()[0] < _SCHEMA_VERSION or _has_untracked_steps(conn):
        _rebuild_step_ranges(conn)


def _last_tracked_rowid(conn: sqlite3.Connection) -> int:
    row = conn.execute("SELECT last_rowid FROM step_ranges ORDER BY first_rowid DESC LIMIT 1").fetchone()
    return row[0] if row else 0


def _last_rowid(conn: sqlite3.Connection) -> int:
    return conn.execute("SELECT coalesce(max(rowid), 0) FROM steps_fts").fetchone()[0]


def _has_untracked_steps(conn: sqlite3.Connection) -> bool:
    """True if a trajectoriz older than step_ranges appended rows (another venv)."""
    return _last_rowid(conn) > _last_tracked_rowid(conn)


def _rebuild_step_ranges(conn: sqlite3.Connection) -> None:
    """Fill step_ranges from steps_fts: one full scan, once per index."""
    conn.execute("BEGIN IMMEDIATE")
    try:
        conn.execute("DELETE FROM step_ranges")
        ranges: list[tuple[int, int, str]] = []
        first = last = 0
        current: str | None = None
        for rowid, traj_id in conn.execute("SELECT rowid, traj_id FROM steps_fts ORDER BY rowid"):
            if traj_id != current:
                if current is not None:
                    ranges.append((first, last, current))
                first, current = rowid, traj_id
            last = rowid
        if current is not None:
            ranges.append((first, last, current))
        conn.executemany("INSERT INTO step_ranges VALUES (?, ?, ?)", ranges)
        conn.execute(f"PRAGMA user_version = {_SCHEMA_VERSION}")
        conn.commit()
    except BaseException:
        conn.rollback()
        raise


def _delete_steps(conn: sqlite3.Connection, traj_id: str) -> None:
    """Delete a trajectory's steps by rowid.

    steps_fts.traj_id is UNINDEXED (an FTS5 table has no other lookup than
    MATCH and rowid), so filtering on it alone reads the whole index. It stays
    in the WHERE clause to never delete another trajectory's rows.
    """
    ranges = conn.execute(
        "SELECT first_rowid, last_rowid FROM step_ranges WHERE traj_id = ?", (traj_id,)
    ).fetchall()
    for first, last in ranges:
        conn.execute(
            "DELETE FROM steps_fts WHERE rowid BETWEEN ? AND ? AND traj_id = ?",
            (first, last, traj_id),
        )
    if ranges:
        conn.execute("DELETE FROM step_ranges WHERE traj_id = ?", (traj_id,))


def _source_to_json(source: object) -> str:
    if isinstance(source, Path):
        return str(source)
    return json.dumps(source, ensure_ascii=False)


def _source_mtime(rec: TrajRecord) -> float:
    if isinstance(rec.source, Path):
        try:
            return rec.source.stat().st_mtime
        except OSError:
            return 0.0
    return 0.0


def _step_blobs(step: dict) -> list[str]:
    # Lazy import to avoid circular dependency at module load time
    from trajectoriz._search import _step_search_blobs
    return _step_search_blobs(step)


def _index_one(conn: sqlite3.Connection, rec: TrajRecord) -> int:
    """Parse and index one record into the open connection. Returns steps inserted."""
    traj = tz.parse_record(rec)
    if traj is None:
        return 0

    _delete_steps(conn, rec.id)

    # Past step_ranges too: another program (a purge) may have deleted the last
    # rows of steps_fts, whose rowids must not be reused under a stale range.
    first = 1 + max(_last_rowid(conn), _last_tracked_rowid(conn))
    rows: list[tuple[int, str, str, int]] = []
    for step in traj.steps:
        text = "\n".join(_step_blobs(step)).strip()
        if text:
            rows.append((first + len(rows), text, rec.id, step["step_id"]))

    if rows:
        conn.executemany(
            "INSERT INTO steps_fts (rowid, content, traj_id, step_id) VALUES (?, ?, ?, ?)",
            rows,
        )
        conn.execute(
            "INSERT INTO step_ranges VALUES (?, ?, ?)", (first, first + len(rows) - 1, rec.id)
        )

    conn.execute(
        """INSERT OR REPLACE INTO records
               (traj_id, agent, timestamp, first_msg, source_json, source_mtime)
               VALUES (?, ?, ?, ?, ?, ?)""",
        (
            rec.id,
            rec.agent,
            rec.timestamp or "",
            rec.first_msg or "",
            _source_to_json(rec.source),
            _source_mtime(rec),
        ),
    )
    return len(rows)


def build_index(
    records_iter: Iterable[TrajRecord],
    db_path: Path | None = None,
    force: bool = False,
) -> tuple[int, int]:
    """Build or incrementally update the FTS index.

    Skips records whose source mtime matches the stored value (incremental).
    Pass force=True to re-index everything.

    Returns (indexed_count, skipped_count).
    """
    path = db_path or fts_db_path()
    # Another refresh (or a first-run search) may hold the write lock for the
    # whole of its build; wait for it instead of failing with "database is
    # locked" after sqlite's default 5 s (2026-11-16 cron failure).
    conn = sqlite3.connect(str(path), timeout=WRITER_WAIT_SECONDS)
    try:
        _init_schema(conn)
        indexed = skipped = pending = 0
        for rec in records_iter:
            if tz.is_noisy_test_record(rec):
                # Delete rather than merely skip: records hidden after an
                # earlier run must disappear from subsequent searches too.
                _delete_steps(conn, rec.id)
                conn.execute("DELETE FROM records WHERE traj_id = ?", (rec.id,))
                skipped += 1
                pending += 1
            else:
                mtime = _source_mtime(rec)
                row = None
                if not force and mtime != 0.0:
                    row = conn.execute(
                        "SELECT source_mtime FROM records WHERE traj_id = ?", (rec.id,)
                    ).fetchone()
                if row is not None and row[0] == mtime:
                    skipped += 1
                else:
                    _index_one(conn, rec)
                    indexed += 1
                    pending += 1
            # Commit before pulling the next record from the iterator.
            if pending >= COMMIT_EVERY:
                conn.commit()
                pending = 0
        conn.commit()
        return indexed, skipped
    finally:
        conn.close()


def resolve_indexed(target: str, db_path: Path | None = None) -> TrajRecord | None:
    """The indexed record with this ID or unique ID prefix, even if its source is gone."""
    path = db_path or fts_db_path()
    if not path.exists():
        return None
    conn = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)
    try:
        rows = conn.execute(
            "SELECT traj_id, agent, timestamp, first_msg, source_json FROM records"
            " WHERE substr(traj_id, 1, ?) = ? ORDER BY traj_id <> ? LIMIT 2",
            (len(target), target, target),
        ).fetchall()
    finally:
        conn.close()
    if not rows or (rows[0][0] != target and len(rows) > 1):
        return None
    traj_id, agent, timestamp, first_msg, source = rows[0]
    return TrajRecord(traj_id, agent, timestamp, first_msg, source_from_json(source))


def find_indexed(target: str) -> TrajRecord | None:
    """resolve_indexed(), for reading: None also when the session's file is gone or the index unreadable.

    The index covers the `folders` of ~/.config/trajectoriz.yaml even for a
    process that cannot read that file (a sandbox), whose live scan misses them.
    """
    try:
        rec = resolve_indexed(target)
    except sqlite3.Error:
        return None
    if rec is None or (isinstance(rec.source, Path) and not rec.source.exists()):
        return None
    return rec


def purge(
    traj_ids: Iterable[str], fresh: Iterable[TrajRecord] = (), db_path: Path | None = None
) -> bool:
    """Erase trajectories from the index file, then index the fresh records again.

    An ordinary delete leaves the words in older index segments until FTS5
    happens to merge them, and so did each earlier reindexing of a growing
    session. Merging everything into one segment ('optimize') drops them all.

    Returns False if another connection kept old pages in the -wal file.
    """
    conn = sqlite3.connect(str(db_path or fts_db_path()), timeout=WRITER_WAIT_SECONDS)
    try:
        _init_schema(conn)
        for traj_id in traj_ids:
            _delete_steps(conn, traj_id)
            conn.execute("DELETE FROM records WHERE traj_id = ?", (traj_id,))
        for rec in fresh:
            _index_one(conn, rec)
        conn.execute("INSERT INTO steps_fts (steps_fts) VALUES ('optimize')")
        conn.commit()
        return conn.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()[0] == 0
    finally:
        conn.close()


# A trajectory modified after the newest indexed one is unseen; the index is
# stale only once such a change has waited this long (seconds). Sessions being
# written right now (including the caller's own) are always newer than any
# index, so "anything unseen" would flag the index as stale permanently. A day
# matches the daily refresh: stale means the refresh has stopped running.
STALE_AFTER = 86400


def _source_mtimes() -> Iterator[float]:
    """mtimes across the file-backed trajectory stores (claude, codex,
    copilot, agent_probe), via glob + stat only — no file content is read.
    DB-backed stores (opencode, codex_db, hermes...) have no path to stat and
    are not covered by this signal.
    """
    for it in (
        tz.iter_claude_trajectories,
        tz.iter_codex_rollout_files,
        tz.iter_copilot_event_trajectories,
        tz.iter_agent_probe_trajectories,
    ):
        for p in it():
            try:
                yield p.stat().st_mtime
            except OSError:
                continue


def stale_summary(db_path: Path | None = None, now: float | None = None) -> str | None:
    """Return a stderr-ready warning if a trajectory changed on disk more than
    :data:`STALE_AFTER` ago is still unseen by the FTS index, else None.
    Read-only — never touches the index.

    Unseen means modified after the newest ``source_mtime`` in the index; the
    oldest such change dates how long the index has been lagging. Cheap by
    design (glob + stat, no content parsing) so it's safe to run on every
    search. Best-effort: any failure to read the index (e.g. locked by a
    concurrent `refresh`) is treated as "can't tell, assume fresh" rather
    than raised.
    """
    path = db_path or fts_db_path()
    if not path.exists():
        return None
    try:
        conn = sqlite3.connect(str(path))
        try:
            row = conn.execute("SELECT MAX(source_mtime) FROM records").fetchone()
        finally:
            conn.close()
    except sqlite3.Error:
        return None
    indexed_newest = row[0] if row and row[0] is not None else 0.0

    unseen_since = min((m for m in _source_mtimes() if m > indexed_newest), default=None)
    now = time.time() if now is None else now
    if unseen_since is None or now - unseen_since <= STALE_AFTER:
        return None

    import datetime
    since = datetime.datetime.fromtimestamp(unseen_since).strftime("%Y-%m-%d %H:%M")
    return (
        f"sqlite: index is stale — trajectories changed since {since} "
        f"({(now - unseen_since) / 86400:.1f} days ago) are not indexed. "
        "Run `trajectoriz-cli reindex` to update."
    )


def source_from_json(source_json: str) -> object:
    """Reconstruct a record source from its stored JSON representation."""
    if source_json.startswith("/"):
        return Path(source_json)
    try:
        return json.loads(source_json)
    except (json.JSONDecodeError, ValueError):
        return source_json


def _fts_quote(term: str) -> str:
    """Quote a term for FTS5 MATCH syntax."""
    return '"' + term.replace('"', '""') + '"'


def _match_query(clauses: list[list[str]]) -> str:
    """FTS5 MATCH expression: AND within a clause, OR between clauses."""
    parts = [
        "(" + " AND ".join(_fts_quote(t) for t in clause) + ")" if len(clause) > 1
        else _fts_quote(clause[0])
        for clause in clauses
    ]
    return " OR ".join(parts) if parts else '""'


def search_sessions(
    clauses: list[list[str]], limit: int, offset: int = 0, db_path: Path | None = None
) -> tuple[int, list[tuple[TrajRecord, int, str]]]:
    """The sessions with a matching step, newest first: (how many, those of the window).

    Each comes as (record, best-ranked matching step, snippet). Matches as search_fts, but
    reads the text of the window's steps only: a common word matches tens of thousands of
    steps, whose text is gigabytes. step_ranges gives a step's session from its rowid.
    Sessions that build_index has yet to remove as test noise are not filtered out.
    """
    from trajectoriz._search import _make_snippet

    path = db_path or fts_db_path()
    if not path.exists():
        raise FileNotFoundError(f"FTS index not found at {path}. Run `trajectoriz-cli refresh` first.")
    conn = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)
    try:
        conn.execute("BEGIN")  # one snapshot: a reindex moves rowids
        ranges = conn.execute(
            "SELECT first_rowid, last_rowid, traj_id FROM step_ranges ORDER BY first_rowid"
        ).fetchall()
        firsts = [r[0] for r in ranges]
        best: dict[str, int] = {}
        for (rowid,) in conn.execute(
            "SELECT rowid FROM steps_fts WHERE steps_fts MATCH ? ORDER BY rank", (_match_query(clauses),)
        ):
            i = bisect.bisect_right(firsts, rowid) - 1
            if i >= 0 and rowid <= ranges[i][1]:
                best.setdefault(ranges[i][2], rowid)
        dated = conn.execute("SELECT traj_id, timestamp FROM records") if best else ()
        found = sorted((row for row in dated if row[0] in best), key=lambda row: row[1], reverse=True)
        terms = [t for clause in clauses for t in clause]
        window = []
        for traj_id, _ in found[offset : offset + limit]:
            _, agent, timestamp, first_msg, source = conn.execute(
                "SELECT traj_id, agent, timestamp, first_msg, source_json FROM records WHERE traj_id = ?",
                (traj_id,),
            ).fetchone()
            text, step_id = conn.execute(
                "SELECT content, step_id FROM steps_fts WHERE rowid = ?", (best[traj_id],)
            ).fetchone()
            rec = TrajRecord(traj_id, agent, timestamp, first_msg, source_from_json(source))
            window.append((rec, int(step_id), _make_snippet(text, terms)))
        return len(found), window
    finally:
        conn.close()


def search_fts(
    clauses: list[list[str]],
    db_path: Path | None = None,
) -> list[tuple[TrajRecord, int, str]]:
    """Search the FTS index. Returns (record, step_id, snippet) tuples.

    Each inner list is an AND clause (all words must appear in the step).
    Outer list is OR (any clause suffices).

    Note: FTS5 uses word tokenisation, so only whole-word matches are found
    (unlike the grep backend which does substring matching).
    """
    from trajectoriz._search import _make_snippet

    path = db_path or fts_db_path()
    if not path.exists():
        raise FileNotFoundError(
            f"FTS index not found at {path}. Run `trajectoriz-cli refresh` first."
        )

    fts_query = _match_query(clauses)
    flat = [t for clause in clauses for t in clause]

    conn = sqlite3.connect(str(path))
    conn.row_factory = sqlite3.Row
    try:
        rows = conn.execute(
            """
            SELECT f.traj_id, f.step_id, f.content,
                   r.agent, r.timestamp, r.first_msg, r.source_json
            FROM steps_fts f
            JOIN records r ON r.traj_id = f.traj_id
            WHERE steps_fts MATCH ?
            ORDER BY rank
            """,
            (fts_query,),
        ).fetchall()
    finally:
        conn.close()

    matches: list[tuple[TrajRecord, int, str]] = []
    for row in rows:
        source = source_from_json(row["source_json"])
        rec = TrajRecord(
            row["traj_id"],
            row["agent"],
            row["timestamp"],
            row["first_msg"],
            source,
        )
        # A stale index may still contain a trajectory hidden since it was
        # last refreshed. Filtering here must not depend on reindexing.
        if tz.is_noisy_test_record(rec):
            continue
        snippet = _make_snippet(row["content"], flat)
        matches.append((rec, int(row["step_id"]), snippet))
    return matches
