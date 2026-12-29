"""`secrets --matcher`: a fake matcher holds the secrets, this process never sees one that no file holds."""
import json
import socket
import struct
import threading
from pathlib import Path

import pytest
from test_secrets import _make_store, _record, _write_claude_traj

from trajectoriz import _matcher, _secrets, cli

TOKEN = "Zq8vT2mLx9Rw4KpN7sYb"
QUOTED = 'pa"ss\\wo\nrd-22'
ABSENT = "never-in-any-file-1"


class FakeMatcher:
    """Knows secrets by (fingerprint, names, forms in a file)."""

    def __init__(self, path: Path, loaded: bool = True) -> None:
        self.path, self.loaded, self.sizes = str(path), loaded, []
        self.secrets = [("f-token", ["OpenRouter", "copy"], [TOKEN.encode(), TOKEN.encode().hex().encode()]),
                        ("f-quoted", ["Mail"], [json.dumps(QUOTED)[1:-1].encode()]),
                        ("f-absent", ["Absent"], [ABSENT.encode()])]
        self._listener = socket.socket(socket.AF_UNIX)
        self._listener.bind(self.path)
        self._listener.listen()
        threading.Thread(target=self._serve, daemon=True).start()

    def _serve(self) -> None:
        while True:
            peer, _ = self._listener.accept()
            with peer, peer.makefile("rb") as stream:
                while head := stream.read(8):
                    text = stream.read(struct.unpack("!Q", head)[0])
                    self.sizes.append(len(text))
                    peer.sendall(json.dumps(self._answer(text)).encode() + b"\n")

    def _answer(self, text: bytes) -> dict:
        if not self.loaded:
            return {"loaded": False}
        found = []
        for fingerprint, names, forms in self.secrets:
            at = []
            for form in forms:
                start = text.find(form)
                while start >= 0:
                    at.append((start, start + len(form)))
                    start = text.find(form, start + 1)
            if at:
                found.append({"fingerprint": fingerprint, "names": names, "at": at})
        return {"loaded": True, "known": 3, "found": found}


@pytest.fixture
def fake(tmp_path: Path) -> FakeMatcher:
    return FakeMatcher(tmp_path / "s")


def scan(fake: FakeMatcher, *records, **more):
    return _secrets.scan_with_matcher(fake.path, records, store_dbs=more.pop("store_dbs", []),
                                      local_copy_dirs=more.pop("local_copy_dirs", []), **more)


def test_leaks_have_the_names_and_fingerprints_of_the_matcher(tmp_path, fake):
    path = tmp_path / "a.jsonl"
    _write_claude_traj(path, "hi", f"key: {TOKEN} and {TOKEN.encode().hex()}")
    result = scan(fake, _record(path))
    assert {(leak.fingerprint, leak.labels, leak.step is None) for leak in result.leaks} == {
        ("f-token", ("OpenRouter", "copy"), False)}
    assert len(result.leaks) == 2  # plain and in hex
    assert result.secrets_scanned == 3 and result.files_scanned == 1
    report = json.dumps(_secrets.leaks_to_json(result))
    assert TOKEN not in report and TOKEN.encode().hex() not in report


def test_an_escaped_secret_is_found_in_its_step(tmp_path, fake):
    path = tmp_path / "a.jsonl"
    _write_claude_traj(path, "hi", f"it is {QUOTED} here")
    (leak,) = scan(fake, _record(path)).leaks
    assert leak.fingerprint == "f-quoted" and leak.step is not None


def test_stores_copies_and_clean_files(tmp_path, fake):
    clean, store, copies = tmp_path / "a.jsonl", tmp_path / "s.db", tmp_path / "copies"
    _write_claude_traj(clean, "hi", "nothing")
    _make_store(store, f"x {TOKEN}")
    copies.mkdir()
    (copies / "out.txt").write_text(f"{TOKEN}\n{TOKEN}")
    result = scan(fake, _record(clean), store_dbs=[store], local_copy_dirs=[copies])
    assert [leak.source.split(":")[0] for leak in result.leaks] == [str(store)]
    assert [(c.fingerprint, c.path, c.occurrences) for c in result.local_copies] == [
        ("f-token", str(copies / "out.txt"), 2)]


@pytest.mark.parametrize("shift", [-25, -20, -10, -1, 0, 1])
def test_a_secret_across_two_pieces_is_found_once(tmp_path, fake, monkeypatch, shift):
    monkeypatch.setattr(_matcher, "PIECE", 1000)
    monkeypatch.setattr(_matcher, "OVERLAP", 100)
    path = tmp_path / "f"
    path.write_bytes(b"." * (1000 + shift) + TOKEN.encode() + b"." * 1500 + TOKEN.encode())
    matcher = _matcher.Matcher(fake.path)
    assert [written for _, _, written in matcher.file(path)] == [TOKEN.encode()] * 2
    assert max(fake.sizes) <= 1100


def test_a_closed_file_is_an_error_and_a_gone_one_is_not(tmp_path, fake):
    closed = tmp_path / "closed"
    closed.write_text(TOKEN)
    closed.chmod(0)
    matcher = _matcher.Matcher(fake.path)
    assert _matcher.search(matcher, [tmp_path / "gone"]) == {}
    with pytest.raises(_matcher.MatcherError, match="closed"):
        _matcher.search(matcher, [closed])


def test_closed_sources_are_named(tmp_path):
    (tmp_path / ".claude" / "projects").mkdir(parents=True)
    assert _secrets.closed_sources(tmp_path) == []
    (tmp_path / ".config").mkdir()
    config, folder = tmp_path / ".config" / "trajectoriz.yaml", tmp_path / ".copilot"
    config.touch(mode=0)
    folder.mkdir(mode=0)
    assert _secrets.closed_sources(tmp_path) == [folder, config]
    folder.chmod(0o700)


def test_no_answer_is_an_error_never_an_empty_report(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(cli, "_all_records", lambda: [])
    monkeypatch.setattr(_secrets, "closed_sources", lambda: [])
    waiting = FakeMatcher(tmp_path / "w", loaded=False)
    for path in (waiting.path, str(tmp_path / "none")):
        with pytest.raises(_matcher.MatcherError):
            _secrets.scan_with_matcher(path, [], store_dbs=[], local_copy_dirs=[])
        monkeypatch.setattr("sys.argv", ["trajectoriz-cli", "secrets", "--json", "--matcher", path])
        with pytest.raises(SystemExit) as stopped:
            cli.main()
        assert stopped.value.code == 2
        assert "Error" in capsys.readouterr().err
