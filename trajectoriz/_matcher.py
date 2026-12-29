"""Find the secrets of the keyring in files without reading the keyring: hushproxy's matcher holds them.

https://github.com/monperrus/hushproxy, "Ask what is in a text". Each file is sent in pieces; the answer names the
secrets it holds and their places. So this process learns only the secrets that are in files it can read anyway.
"""
from __future__ import annotations

import json
import socket
import struct
from collections.abc import Iterable, Iterator
from pathlib import Path

SOCKET = "/run/hushproxy-matcher/find.sock"
PIECE = 1 << 20
OVERLAP = 1 << 14  # longer than any one-line secret; the lines of a longer one are found one by one
TIMEOUT = 120.0


class MatcherError(RuntimeError):
    """The matcher does not answer: nothing is known about any file."""


class Matcher:
    """One connection to the matcher."""

    def __init__(self, path: str = SOCKET) -> None:
        self._socket = socket.socket(socket.AF_UNIX)
        self._socket.settimeout(TIMEOUT)
        self.known = 0
        try:
            self._socket.connect(path)
        except OSError as exc:
            raise MatcherError(f"{path}: {exc.strerror or type(exc).__name__}") from None
        self._answers = self._socket.makefile("rb")

    def close(self) -> None:
        self._answers.close()
        self._socket.close()

    def ask(self, text: bytes) -> list[dict]:
        """The secrets of a text: fingerprint, names, and `at`, byte offsets."""
        try:
            self._socket.sendall(struct.pack("!Q", len(text)) + text)
            answer = json.loads(self._answers.readline() or b"{}")
        except (OSError, ValueError) as exc:
            raise MatcherError(f"the matcher gave no answer: {type(exc).__name__}") from None
        if not answer.get("loaded"):
            raise MatcherError(f"the matcher cannot answer: {answer.get('error', 'it has not all secrets yet')}")
        self.known = answer["known"]
        return answer["found"]

    def file(self, path: Path) -> Iterator[tuple[str, tuple[str, ...], bytes]]:
        """(fingerprint, names, the secret as written there) of each place in a file."""
        base, tail = 0, b""
        after = -1  # where the last place reported ends: the overlap is searched twice
        with path.open("rb") as handle:
            while chunk := handle.read(PIECE):
                piece = tail + chunk
                places = sorted((start, end, found["fingerprint"], tuple(found["names"]))
                                for found in self.ask(piece) for start, end in found["at"])
                more = len(chunk) == PIECE
                for start, end, fingerprint, names in places:
                    if base + start < after or (more and end == len(piece)):  # the next piece may show it longer
                        continue
                    after = base + end
                    yield fingerprint, names, piece[start:end]
                tail = piece[-OVERLAP:]
                base += len(piece) - len(tail)


def as_text(written: bytes) -> str:
    """The secret as a parsed session shows it: files hold it JSON-escaped."""
    text = written.decode("utf-8", "replace")
    if "\\" in text:
        try:
            return str(json.loads(f'"{text}"'))
        except ValueError:
            pass
    return text


def search(matcher: Matcher, paths: Iterable[Path]) -> dict[tuple[str, str], tuple[tuple[str, ...], dict[Path, int]]]:
    """(fingerprint, text) -> its names, and how often each file holds it. A file that has gone is skipped; one that
    may not be read is an error, as a sandbox that closes a session would otherwise hide its leaks."""
    out: dict[tuple[str, str], tuple[tuple[str, ...], dict[Path, int]]] = {}
    for path in paths:
        try:
            for fingerprint, names, written in matcher.file(path):
                files = out.setdefault((fingerprint, as_text(written)), (names, {}))[1]
                files[path] = files.get(path, 0) + 1
        except FileNotFoundError:
            continue
        except OSError as exc:
            raise MatcherError(f"{path}: {exc.strerror or type(exc).__name__}") from None
    return out
