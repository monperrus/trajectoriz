"""Another program's store is read whole, also where SQLite cannot make its own file beside it."""
import sqlite3

import pytest

import trajectoriz as tz


@pytest.mark.parametrize("pending", [False, True])
def test_a_store_in_wal_mode_in_a_closed_directory(tmp_path, pending):
    folder = tmp_path / "it's 100% é?#"
    folder.mkdir()
    db = folder / "s.db"
    writer = sqlite3.connect(db)
    writer.execute("PRAGMA journal_mode=WAL")
    writer.execute("CREATE TABLE t (x)")
    writer.execute("INSERT INTO t VALUES (1)")
    writer.commit()
    if pending:  # as another process that is writing leaves it
        files = {p.name: p.read_bytes() for p in folder.iterdir() if not p.name.endswith("-shm")}
        assert files["s.db-wal"]
    writer.close()
    if pending:
        for name, content in files.items():
            (folder / name).write_bytes(content)
    folder.chmod(0o500)
    try:
        conn = tz.connect_store(db)
        assert conn.execute("SELECT x FROM t").fetchall() == [(1,)]
        conn.close()
        assert pending or [p.name for p in folder.iterdir()] == ["s.db"]
    finally:
        folder.chmod(0o700)


def test_an_absent_store_is_an_error_and_is_not_made(tmp_path):
    with pytest.raises(sqlite3.OperationalError):
        tz.connect_store(tmp_path / "none")
    assert not (tmp_path / "none").exists()
