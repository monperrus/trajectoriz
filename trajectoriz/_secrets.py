"""Find keyring secrets that appear in cleartext inside agent trajectories.

The scan is deliberately literal: every secret stored in the OS keyring, and
every NetworkManager connection secret, is searched for, verbatim, in every
trajectory the machine keeps. No entropy or
dictionary heuristics decide what counts as a secret -- the keyring already did.

Secret values never leave this module: findings are reported by keyring label
and a truncated SHA-256 fingerprint, and match context is redacted. Printing a
leaked secret into a scan report would just create the next leak.
"""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import subprocess
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Iterable, Iterator, Sequence

import trajectoriz as tz
from trajectoriz._search import _step_search_blobs

DEFAULT_MIN_LENGTH = 8
DEFAULT_MAX_FILES = 25
_GREP_CHUNK = 1000
_READ_CHUNK = 8 << 20

# Folders of full tool outputs that an agent saved instead of showing them whole to the
# model (agent.py spills oversized results here), and the private copies fetched from other
# hosts. A secret in them is a cleartext copy on disk, not a leak to a model.
DEFAULT_LOCAL_COPY_DIRS = (
    Path.home() / ".cache" / "agent.py" / "tool-outputs",
    Path.home() / ".local" / "state" / "trajectoriz" / "tool-outputs",
)

# Where the sent conversation of a mirrored agent_probe log may be: this host's own store, and the
# files fetched from other hosts, `<host>/<model>/<id>_messages.json`.
SENT_MESSAGE_DIRS = (
    Path.home() / ".local" / "share" / "agent_probe",
    Path.home() / ".local" / "state" / "trajectoriz" / "sent-messages",
)

# SQLite stores that back sessions with no trajectory file of their own.
_STORE_DBS = (
    Path.home() / ".local" / "share" / "opencode" / "opencode.db",
    Path.home() / ".copilot" / "session-store.db",
    Path.home() / ".hermes" / "state.db",
    Path.home() / ".codex" / "state_5.sqlite",
)


def _fingerprint(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8", "replace")).hexdigest()[:12]


@dataclass(frozen=True)
class KeyringSecret:
    """A secret held in the OS keyring, and where it came from."""

    label: str
    schema: str
    collection: str
    value: str
    known_as: str = ""  # the fingerprint, when `value` is only a form or a part of the secret

    @property
    def fingerprint(self) -> str:
        return self.known_as or _fingerprint(self.value)

    @property
    def needle(self) -> str:
        """The literal text to search for: the longest single line of the value.

        Multi-line secrets (PEM keys, JSON blobs) are commonly reflowed when
        they leak, so the longest line is the reliable marker.
        """
        return max(self.value.splitlines() or [""], key=len)


@dataclass(frozen=True)
class Leak:
    """One trajectory in which one keyring secret appears in cleartext."""

    fingerprint: str
    labels: tuple[str, ...]
    schema: str
    length: int
    agent: str
    trajectory_id: str
    timestamp: str
    step: int | None
    source: str
    model: str
    endpoint: str
    occurrences: int
    context: str
    partial: bool

    @property
    def destination(self) -> str:
        return format_destination(self.model, self.endpoint)


@dataclass(frozen=True)
class CommonMatch:
    """A keyring value that occurs so widely it is ordinary text, not a leak."""

    fingerprint: str
    labels: tuple[str, ...]
    schema: str
    length: int
    files: int
    occurrences: int


@dataclass(frozen=True)
class LocalCopy:
    """A keyring secret in cleartext in a saved tool output (see DEFAULT_LOCAL_COPY_DIRS)."""

    fingerprint: str
    labels: tuple[str, ...]
    path: str
    occurrences: int


@dataclass
class ScanResult:
    leaks: list[Leak] = field(default_factory=list)
    too_common: list[CommonMatch] = field(default_factory=list)
    secrets_total: int = 0
    secrets_scanned: int = 0
    skipped_short: int = 0
    skipped_binary: int = 0
    locked_collections: list[str] = field(default_factory=list)
    files_scanned: int = 0
    bytes_scanned: int = 0
    unattributed: int = 0
    skipped_undated: int = 0
    # Found in an agent_probe log but absent from the conversation it actually sent
    # (<id>_messages.json): the agent truncated the tool output before the model saw it.
    not_sent: list[Leak] = field(default_factory=list)
    local_copies: list[LocalCopy] = field(default_factory=list)


# --------------------------------------------------------------------------- #
# keyring
# --------------------------------------------------------------------------- #


NOT_SECRET_ATTRIBUTE = "not-secret"
NOT_SECRET_VALUES = frozenset({"true", "1", "yes"})


def iter_keyring_secrets() -> tuple[list[KeyringSecret], list[str], int]:
    """Read every unlocked keyring item.

    Returns (secrets, locked collection labels, count of undecodable items).
    Items carrying the attribute ``not-secret`` set to ``true``/``1``/``yes``
    are placeholders, not credentials, and are left out of the scan.
    """
    try:
        import secretstorage  # pyright: ignore[reportMissingImports]  # optional 'keyring' extra
    except ImportError as exc:  # pragma: no cover - depends on the host
        raise RuntimeError(
            "reading the keyring needs the 'secretstorage' package "
            "(pip install secretstorage)"
        ) from exc

    secrets: list[KeyringSecret] = []
    locked: list[str] = []
    binary = 0
    connection = secretstorage.dbus_init()
    for collection in secretstorage.get_all_collections(connection):
        try:
            label = collection.get_label()
        except Exception:  # pragma: no cover - flaky D-Bus items
            label = "?"
        if collection.is_locked():
            locked.append(label or "(unnamed)")
            continue
        for item in collection.get_all_items():
            try:
                raw = item.get_secret()
                attributes = item.get_attributes()
                item_label = item.get_label()
            except Exception:  # pragma: no cover - flaky D-Bus items
                continue
            if attributes.get(NOT_SECRET_ATTRIBUTE, "").lower() in NOT_SECRET_VALUES:
                continue
            try:
                value = raw.decode("utf-8")
            except UnicodeDecodeError:
                binary += 1
                continue
            secrets.append(
                KeyringSecret(
                    label=item_label or "(unnamed)",
                    schema=attributes.get("xdg:schema", ""),
                    collection=label or "(unnamed)",
                    value=value,
                )
            )
    return secrets, locked, binary


# NetworkManager keeps connection secrets (Wi-Fi keys, 802.1X and VPN passwords) outside the
# Secret Service keyring for system-wide connections. The fields below hold a credential.
_NM_SETTINGS = ("802-11-wireless-security", "802-1x", "vpn", "gsm", "pppoe", "wireguard", "cdma", "adsl")
_NM_SECRET_FIELD = re.compile(
    r"^wireguard\.private-key$"  # 802-1x.private-key is a file path, not a secret
    r"|\.(password|psk|pin|private-key-password|leap-password|wep-key[0-3]|preshared-key)$"
)


def _nm_unescape(value: str) -> str:
    """Undo nmcli --terse escaping (backslash before ':' and '\\')."""
    return re.sub(r"\\(.)", r"\1", value)


def parse_nmcli_secrets(text: str) -> list[KeyringSecret]:
    """Secrets from `nmcli --show-secrets --terse con show uuid ...` output.

    Blocks start at ``connection.id``. ``vpn.secrets`` holds ``key = value`` pairs
    separated by ``, ``; every value becomes its own secret.
    """
    secrets: list[KeyringSecret] = []
    name = "?"
    for line in text.splitlines():
        key, sep, raw = line.partition(":")
        if not sep:
            continue
        value = _nm_unescape(raw)
        if key == "connection.id":
            name = value
            continue
        if key == "vpn.secrets":
            pairs = [p.partition(" = ") for p in value.split(", ")]
            found = [(f"vpn.secrets.{k}", v) for k, eq, v in pairs if eq and v]
        elif _NM_SECRET_FIELD.search(key):
            found = [(key, value)]
        else:
            continue
        for field_name, secret in found:
            if secret and secret not in ("--", "<hidden>"):
                secrets.append(KeyringSecret(
                    label=f"NetworkManager '{name}' {field_name}",
                    schema="org.freedesktop.NetworkManager",
                    collection="NetworkManager",
                    value=secret,
                ))
    return secrets


def iter_networkmanager_secrets() -> list[KeyringSecret]:
    """Every NetworkManager connection secret readable by this user, via one nmcli call.

    Returns [] when nmcli is missing or fails: hosts without NetworkManager scan the keyring only.
    """
    try:
        uuids = subprocess.run(["nmcli", "-t", "-f", "UUID", "con", "show"], capture_output=True,
                               text=True, timeout=30, check=True).stdout.split()
        if not uuids:
            return []
        args = [a for u in uuids for a in ("uuid", u)]
        out = subprocess.run(
            ["nmcli", "--show-secrets", "--terse", "--fields",
             ",".join(("connection.id", *_NM_SETTINGS)), "con", "show", *args],
            capture_output=True, text=True, timeout=120, check=False,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    return parse_nmcli_secrets(out)


def dedupe_secrets(secrets: Iterable[KeyringSecret]) -> dict[str, list[KeyringSecret]]:
    """Group keyring items by secret value: one value can have several labels."""
    groups: dict[str, list[KeyringSecret]] = {}
    for secret in secrets:
        groups.setdefault(secret.value, []).append(secret)
    return groups


# --------------------------------------------------------------------------- #
# targets
# --------------------------------------------------------------------------- #


def _record_path(record) -> Path | None:
    source = record.source
    if isinstance(source, Path):
        return source
    if isinstance(source, dict):
        rollout = source.get("rollout_path")
        if rollout:
            return Path(rollout)
    return None


def collect_targets(
    records: Iterable,
    store_dbs: Sequence[Path] | None = None,
) -> tuple[dict[Path, list], list[Path]]:
    """Map each scannable file to the records it holds, plus the store DBs.

    A session can be more than its journal: agentknit writes the message array
    it posted to the model endpoint in a sidecar file. That payload is the
    strongest evidence a secret left the machine, so it is scanned alongside
    the journal and attributed to the same session.
    """
    by_path: dict[Path, list] = {}
    for record in records:
        path = _record_path(record)
        if path is None or not path.is_file():
            continue
        by_path.setdefault(path, []).append(record)
        sidecar = tz.agent_probe_sidecar(path)
        if sidecar is not None:
            by_path.setdefault(sidecar, []).append(record)
    candidates = _STORE_DBS if store_dbs is None else store_dbs
    stores = [Path(db) for db in candidates if Path(db).is_file()]
    return by_path, stores


# --------------------------------------------------------------------------- #
# stage A: locate files containing any secret
# --------------------------------------------------------------------------- #


Matches = dict[str, dict[Path, int]]  # needle -> file -> occurrences


def _grep_matches(paths: Sequence[Path], needles: Sequence[str]) -> Matches | None:
    """Return, per needle, how often it occurs in each file it occurs in.

    One pass over the corpus for all needles at once: `grep -o` reports the
    matched text itself, which is what makes a single pass attributable to a
    specific secret. Needles go in on stdin, so no secret ever reaches argv,
    a temp file or the process table; matched text stays in this process.

    Returns None when grep cannot be used, so the caller can fall back.
    """
    patterns = "\n".join(needles) + "\n"
    wanted = set(needles)
    matches: Matches = {}
    for start in range(0, len(paths), _GREP_CHUNK):
        chunk = paths[start : start + _GREP_CHUNK]
        cmd = ["grep", "-o", "-H", "-Z", "-F", "-f", "-", "--binary-files=text", "--"]
        cmd += [str(p) for p in chunk]
        try:
            proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                errors="replace",
            )
        except (OSError, ValueError):
            return None
        assert proc.stdin is not None and proc.stdout is not None
        try:
            proc.stdin.write(patterns)
            proc.stdin.close()
        except OSError:
            proc.kill()
            proc.wait()
            return None
        # Streamed, not buffered: a needle that is common text can match
        # millions of times, and none of that has to be held in memory.
        for line in proc.stdout:
            path_text, _, matched = line.rstrip("\n").partition("\0")
            if not matched or matched not in wanted:
                continue
            per_file = matches.setdefault(matched, {})
            path = Path(path_text)
            per_file[path] = per_file.get(path, 0) + 1
        proc.stdout.close()
        if proc.wait() not in (0, 1, 2):
            return None
    return matches


def _iter_file_text(path: Path, overlap: int) -> Iterator[tuple[str, int]]:
    """Yield a file's text in overlapping chunks so matches can't straddle.

    Each chunk comes with the length of its replayed prefix, so a caller
    counting occurrences can skip what the previous chunk already counted.
    """
    try:
        size = path.stat().st_size
    except OSError:
        return
    try:
        with path.open("rb") as handle:
            if size <= _READ_CHUNK:
                yield handle.read().decode("utf-8", "replace"), 0
                return
            tail = b""
            while True:
                block = handle.read(_READ_CHUNK)
                if not block:
                    break
                prefix = tail.decode("utf-8", "replace")
                yield prefix + block.decode("utf-8", "replace"), len(prefix)
                tail = block[-overlap:] if overlap else b""
    except OSError:
        return


def _count_in_chunk(text: str, needle: str, skip: int) -> int:
    """Count occurrences in a chunk, ignoring ones the previous chunk counted."""
    return text.count(needle, max(0, skip - len(needle) + 1))


def _python_matches(paths: Sequence[Path], needles: Sequence[str]) -> Matches:
    """grep-free fallback: scan every file in process."""
    overlap = max((len(n) for n in needles), default=0)
    matches: Matches = {}
    for path in paths:
        for text, skip in _iter_file_text(path, overlap):
            for needle in needles:
                count = _count_in_chunk(text, needle, skip)
                if count:
                    per_file = matches.setdefault(needle, {})
                    per_file[path] = per_file.get(path, 0) + count
    return matches


# --------------------------------------------------------------------------- #
# stage B: attribute a hit file to secrets, steps and sessions
# --------------------------------------------------------------------------- #


def redact(text: str, needle: str, width: int = 30, others: Sequence[str] = ()) -> str:
    """Return the context around a match with the secret itself removed, and the `others` next to it,
    also where the context would show only a part of one."""
    index = text.find(needle)
    if index < 0:
        return ""
    end = index + len(needle)
    margin = width + max(map(len, others), default=0)
    first = max(0, index - margin)
    region = text[first : end + margin]
    hidden: list[tuple[int, int]] = []
    for other in others:
        at = region.find(other) if other and other != needle else -1
        while at >= 0:
            hidden.append((first + at, first + at + len(other)))
            at = region.find(other, at + 1)
    hidden.sort()

    def shown(start: int, stop: int) -> str:
        out = []
        for a, b in hidden:
            if b > start and a < stop:
                out += [text[start:a] if a > start else "", "«REDACTED»"]
                start = b
        return "".join([*out, text[start:stop] if start < stop else ""])

    before = shown(max(0, index - width), index)
    after = shown(end, end + width)
    placeholder = f"«REDACTED:{len(needle)} chars»"
    snippet = f"{before}{placeholder}{after}"
    snippet = " ".join(snippet.split())
    prefix = "…" if index > width else ""
    suffix = "…" if index + len(needle) + width < len(text) else ""
    return f"{prefix}{snippet}{suffix}"


def _parse(record):
    """Parse a record, or return None when the format is unsupported."""
    try:
        return tz.parse_record(record)
    except Exception:
        return None


def _model_label(model: str) -> str:
    """Normalize a recorded model name to something readable.

    Some agents store the whole model selector rather than its name (OpenCode
    writes a JSON object), so unwrap that to the model id.
    """
    model = (model or "").strip()
    if model.startswith("{"):
        try:
            parsed = json.loads(model)
        except json.JSONDecodeError:
            return model
        if isinstance(parsed, dict):
            return str(parsed.get("id") or parsed.get("model") or model)
    return model


def destination_of(traj) -> tuple[str, str]:
    """Return (model, endpoint host) a trajectory's conversation was sent to.

    A secret in a conversation is a secret handed to whoever served that
    conversation, so the model and the host it was posted to are the finding
    that matters most. Most agents record only the model; agentknit also
    records the endpoint it posted to.
    """
    if traj is None:
        return "", ""
    model = _model_label(traj.model_name or "")
    endpoint = (traj.extra_agent or {}).get("endpoint") or ""
    host = ""
    if endpoint:
        match = re.match(r"[a-z]+://([^/]+)", endpoint)
        host = match.group(1) if match else endpoint
    return model, host


def format_destination(model: str, endpoint: str) -> str:
    """Render a destination for display: the model, and the host when known."""
    if model and endpoint:
        return f"{model} ({endpoint})"
    return model or endpoint


def _steps_containing(traj, needle: str) -> list[tuple[int, str]]:
    """Return (step_id, blob) pairs whose text contains the needle."""
    if traj is None:
        return []
    found: list[tuple[int, str]] = []
    for step in traj.steps:
        for blob in _step_search_blobs(step):
            if blob and needle in blob:
                found.append((step["step_id"], blob))
                break
    return found


def _file_context(path: Path, needle: str, others: Sequence[str] = ()) -> str:
    """Read a file only to build a redacted snippet around the first match."""
    for text, _ in _iter_file_text(path, len(needle)):
        if needle in text:
            return redact(text, needle, others=others)
    return ""


def _leaks_for_file(
    path: Path,
    records: Sequence,
    secret: KeyringSecret,
    labels: tuple[str, ...],
    occurrences: int,
    others: Sequence[str] = (),
) -> tuple[list[Leak], int]:
    """Locate a known-present secret inside one file, per trajectory step."""
    needle = secret.needle
    leaks: list[Leak] = []
    parsed = [(record, _parse(record)) for record in records]
    for record, traj in parsed:
        model, endpoint = destination_of(traj)
        for step_id, blob in _steps_containing(traj, needle):
            leaks.append(
                Leak(
                    fingerprint=secret.fingerprint,
                    labels=labels,
                    schema=secret.schema,
                    length=len(needle),
                    agent=record.agent,
                    trajectory_id=record.id,
                    timestamp=record.timestamp,
                    step=step_id,
                    source=str(path),
                    model=model,
                    endpoint=endpoint,
                    occurrences=blob.count(needle),
                    context=redact(blob, needle, others=others),
                    partial=needle != secret.value,
                )
            )
    if leaks:
        return leaks, 0

    # Present in the file but not attributable to a parsed step (metadata
    # lines, an unparseable format, sidecar fields): still a leak.
    record, traj = parsed[0] if parsed else (None, None)
    model, endpoint = destination_of(traj)
    return [
        Leak(
            fingerprint=secret.fingerprint,
            labels=labels,
            schema=secret.schema,
            length=len(needle),
            agent=record.agent if record else "-",
            trajectory_id=record.id if record else "-",
            timestamp=record.timestamp if record else "",
            step=None,
            source=str(path),
            model=model,
            endpoint=endpoint,
            occurrences=occurrences,
            context=_file_context(path, needle, others),
            partial=needle != secret.value,
        )
    ], 1


def looks_random(value: str) -> bool:
    """A generated credential (API key, token): never ordinary text, however often it occurs.

    At least 20 characters, no whitespace, letters and digits mixed, and at least 16 distinct
    characters (fewer for short values). A dictionary-word password or a shared Wi-Fi key fails
    it; an API key, a JWT, a hex private key or a URL embedding a key passes.
    """
    return (len(value) >= 20 and not any(c.isspace() for c in value)
            and any(c.isalpha() for c in value) and any(c.isdigit() for c in value)
            and len(set(value)) >= min(16, 0.4 * len(value)))  # hex and base64 repeat a small alphabet


def _agent_probe_messages(path: Path) -> Path | None:
    """The sent conversation of an agent_probe log `<model>/<date>/<HHMMSS>_<id>.jsonl`:
    `<model>/<id>_messages.json`, next to it or, for a mirrored log, in SENT_MESSAGE_DIRS."""
    _, sep, session_id = path.stem.partition("_")
    if not sep:
        return None
    model_dir = path.parent.parent
    name = f"{session_id}_messages.json"
    candidates = [model_dir / name]
    for root in SENT_MESSAGE_DIRS:
        candidates += [root / model_dir.name / name, *root.glob(f"*/{model_dir.name}/{name}")]
    return next((c for c in candidates if c.is_file()), None)


def _sent_conversation(path: Path) -> str | None:
    """The whole conversation the model was sent, or None when it is not on disk or not whole.

    The file is rewritten when the history is compacted, and only at the end of a turn: a secret
    can be absent from it and still have been sent. It is whole when nothing was compacted and it
    has at least as many tool results as the log.
    """
    sidecar = _agent_probe_messages(path)
    if sidecar is None:
        return None
    text = sidecar.read_text(encoding="utf-8", errors="replace")
    try:
        messages = json.loads(text)
    except json.JSONDecodeError:
        return None
    if isinstance(messages, dict):
        messages = messages.get("messages")
    if not isinstance(messages, list) or not all(isinstance(m, dict) for m in messages):
        return None
    if any(m.get("compacted_summary") for m in messages):
        return None
    sent = 0
    for message in messages:
        content = message.get("content")
        blocks = content if isinstance(content, list) else []
        sent += message.get("role") == "tool"
        sent += sum(isinstance(b, dict) and b.get("type") == "tool_result" for b in blocks)
    logged = 0
    with path.open(encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if '"tool_result"' not in line and '"compaction"' not in line:
                continue
            try:
                kind = json.loads(line).get("type")
            except (json.JSONDecodeError, AttributeError):
                continue
            if kind == "compaction":
                return None
            logged += kind == "tool_result"
    if sent < logged:
        return None
    # The file may escape non-ASCII text and quotes; the decoded messages do not.
    return text + "\n" + "\n".join(_strings(messages))


def _strings(value: object) -> Iterator[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from _strings(item)
    elif isinstance(value, list):
        for item in value:
            yield from _strings(item)


def _router_backends(path: Path, needle: str) -> list[tuple[str, str]]:
    """(model, backend command) of each request served after the needle first appears.

    A router model (best-effort-medium) falls back between backends; its log records the
    backend of every request in a `usage` line. Every backend that served a request once
    the secret was in the conversation received it.
    """
    seen_needle = False
    backends: dict[tuple[str, str], None] = {}
    with path.open(encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if not seen_needle:
                seen_needle = needle in line
                continue
            if '"backend"' not in line or '"usage"' not in line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            backend = record.get("backend")
            if record.get("type") == "usage" and isinstance(backend, dict) and backend.get("model"):
                command = str(backend.get("backend") or "").split()
                backends[(str(backend["model"]), command[0] if command else "")] = None
    return list(backends)


def _refine_agent_probe(path: Path, needle: str, leaks: list[Leak]) -> tuple[list[Leak], list[Leak]]:
    """Split agent_probe leaks into (sent, not sent) and name a router's real backends."""
    if not leaks or leaks[0].agent != "agent_probe":
        return leaks, []
    sent = _sent_conversation(path)
    if sent is not None and needle not in sent:
        return [], leaks
    backends = _router_backends(path, needle)
    if not backends:
        return leaks, []
    return [replace(leak, model=model, endpoint=command)
            for leak in leaks for model, command in backends], []


_SESSION_COLUMNS = ("session_id", "sessionid", "session", "thread_id", "id")


def _iter_sqlite_text(path: Path) -> Iterator[tuple[str, tuple[str, ...], str]]:
    """Yield (table, session hints, text) for every text cell in a SQLite file.

    Hints are the row's id-like column values, most session-specific first, so
    a leak found in an arbitrary store schema can still be tied to a session.
    """
    try:
        conn = tz.connect_store(path)
    except sqlite3.Error:
        return
    try:
        conn.text_factory = lambda b: b.decode("utf-8", "replace")
        tables = [
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        ]
        for table in tables:
            try:
                cursor = conn.execute(f'SELECT * FROM "{table}"')
            except sqlite3.Error:
                continue
            columns = [str(d[0]).lower() for d in cursor.description or []]
            hint_idxs = [
                columns.index(name) for name in _SESSION_COLUMNS if name in columns
            ]
            while True:
                try:
                    rows = cursor.fetchmany(200)
                except sqlite3.Error:
                    break
                if not rows:
                    break
                for row in rows:
                    hints = tuple(
                        str(row[i]) for i in hint_idxs if row[i] is not None
                    )
                    for cell in row:
                        if isinstance(cell, str):
                            yield table, hints, cell
                        elif isinstance(cell, (bytes, bytearray)):
                            yield table, hints, bytes(cell).decode("utf-8", "replace")
    finally:
        conn.close()


def _leaks_for_store(
    path: Path,
    present: dict[str, tuple[KeyringSecret, tuple[str, ...]]],
    sessions: dict[str, tuple[str, str, str]],
    models: dict[str, str],
    others: Sequence[str] = (),
) -> list[Leak]:
    """Identify secrets inside a session store DB, attributed by session id."""
    found: dict[tuple[str, str], Leak] = {}
    for table, hints, text in _iter_sqlite_text(path):
        for needle, (secret, labels) in present.items():
            count = text.count(needle)
            if not count:
                continue
            known = next((h for h in hints if h in sessions), None)
            if known is not None:
                agent, traj_id, timestamp = sessions[known]
            else:
                agent, traj_id, timestamp = "-", (hints[0] if hints else "-"), ""
            key = (secret.fingerprint, traj_id)
            existing = found.get(key)
            if existing is not None:
                found[key] = replace(existing, occurrences=existing.occurrences + count)
                continue
            found[key] = Leak(
                fingerprint=secret.fingerprint,
                labels=labels,
                schema=secret.schema,
                length=len(needle),
                agent=agent,
                trajectory_id=traj_id,
                timestamp=timestamp,
                step=None,
                source=f"{path}:{table}",
                model=_model_label(models.get(traj_id, "")),
                endpoint="",
                occurrences=count,
                context=redact(text, needle, others=others),
                partial=needle != secret.value,
            )
    return list(found.values())


# --------------------------------------------------------------------------- #
# driver
# --------------------------------------------------------------------------- #


def closed_sources(home: Path | None = None) -> list[Path]:
    """What a scan of everything reads by itself, exists, and may not be read: a sandbox closes it, and its sessions
    would be missing without a word. Tried, as access(2) knows nothing of Landlock."""
    home = home or Path.home()
    folders = [home / ".claude" / "projects", home / ".codex" / "sessions", home / ".pi" / "agent" / "sessions", home / ".cursor",
               *(home / p.relative_to(Path.home()) for p in (*DEFAULT_LOCAL_COPY_DIRS, *SENT_MESSAGE_DIRS, *(db.parent for db in _STORE_DBS)))]
    closed = []
    for path in dict.fromkeys(folders):
        try:
            next(path.iterdir(), None)
        except (FileNotFoundError, NotADirectoryError):
            continue
        except OSError:
            closed.append(path)
    try:
        (home / ".config" / "trajectoriz.yaml").open().close()
    except FileNotFoundError:
        pass
    except OSError:
        closed.append(home / ".config" / "trajectoriz.yaml")
    return closed


def local_copy_files(dirs: Sequence[Path] | None = None) -> list[Path]:
    """The saved tool outputs: DEFAULT_LOCAL_COPY_DIRS unless given."""
    return sorted(f for d in (DEFAULT_LOCAL_COPY_DIRS if dirs is None else dirs)
                  if d.is_dir() for f in d.rglob("*") if f.is_file())


def scan_with_matcher(path: str, records: Iterable, min_length: int = DEFAULT_MIN_LENGTH,
                      max_files: int = DEFAULT_MAX_FILES, since: str | None = None, until: str | None = None,
                      store_dbs: Sequence[Path] | None = None,
                      local_copy_dirs: Sequence[Path] | None = None) -> ScanResult:
    """scan(), with the secrets that hushproxy's matcher finds instead of those of the keyring."""
    from trajectoriz import _matcher

    records = list(records)
    by_path, stores = collect_targets(records, store_dbs)
    matcher = _matcher.Matcher(path)
    try:
        matcher.ask(b"")  # an error now, rather than an empty report when there is no file
        found = _matcher.search(matcher, dict.fromkeys([*by_path, *stores, *local_copy_files(local_copy_dirs)]))
    finally:
        matcher.close()
    secrets: list[KeyringSecret] = []
    matches: Matches = {}
    for (fingerprint, text), (names, files) in found.items():
        for name in names or ("(unnamed)",):
            secrets.append(KeyringSecret(name, "", "", text, known_as=fingerprint))
        per_file = matches.setdefault(secrets[-1].needle, {})
        for file, count in files.items():
            per_file[file] = per_file.get(file, 0) + count
    result = scan(secrets, records, min_length=min_length, max_files=max_files, since=since, until=until,
                  store_dbs=store_dbs, local_copy_dirs=local_copy_dirs, known_matches=matches)
    result.secrets_total = result.secrets_scanned = matcher.known
    result.files_scanned = len({*by_path, *stores})
    return result


def scan(
    secrets: Iterable[KeyringSecret],
    records: Iterable,
    min_length: int = DEFAULT_MIN_LENGTH,
    max_files: int = DEFAULT_MAX_FILES,
    use_grep: bool = True,
    locked_collections: Sequence[str] = (),
    skipped_binary: int = 0,
    store_dbs: Sequence[Path] | None = None,
    since: str | None = None,
    until: str | None = None,
    local_copy_dirs: Sequence[Path] | None = None,
    known_matches: Matches | None = None,
) -> ScanResult:
    """Search every trajectory for every keyring secret.

    ``since``/``until`` (inclusive YYYY-MM-DD) restrict the scan to trajectories
    of that period; undated ones are then skipped and counted. ``known_matches``
    says where each needle is, so that no file is searched.
    """
    secrets = list(secrets)
    result = ScanResult(
        secrets_total=len(secrets),
        locked_collections=list(locked_collections),
        skipped_binary=skipped_binary,
    )

    groups = dedupe_secrets(secrets)
    usable: dict[str, list[KeyringSecret]] = {}
    for value, group in groups.items():
        if len(group[0].needle) < max(min_length, 1):
            result.skipped_short += len(group)
            continue
        usable[value] = group
    result.secrets_scanned = sum(len(g) for g in usable.values())
    if not usable:
        return result

    # One keyring value can be stored under several labels, and two values can
    # even share a needle (same longest line); key the work by needle.
    by_needle: dict[str, tuple[KeyringSecret, tuple[str, ...]]] = {}
    for value, group in usable.items():
        needle = group[0].needle
        secret, labels = by_needle.get(needle, (group[0], ()))
        by_needle[needle] = (
            secret,
            tuple(sorted(set(labels) | {item.label for item in group})),
        )

    records = list(records)
    # Store DBs hold every session at once: attribute their hits against all
    # records, then drop the ones outside the period.
    all_records = records
    if since or until:
        records = []
        for record in all_records:
            day = tz.record_date(record)
            if day is None:
                result.skipped_undated += 1
            elif (not since or day >= since) and (not until or day <= until):
                records.append(record)
    in_period = {r.id for r in records}
    by_path, stores = collect_targets(records, store_dbs)
    sessions = {
        str(r.source.get("session_id")): (r.agent, r.id, r.timestamp)
        for r in all_records
        if isinstance(r.source, dict) and r.source.get("session_id") is not None
    }
    db_models = {
        r.id: str(r.source.get("model") or "")
        for r in all_records
        if isinstance(r.source, dict) and r.source.get("model")
    }

    all_paths = sorted(by_path) + [db for db in stores if db not in by_path]
    result.files_scanned = len(all_paths)
    result.bytes_scanned = sum(p.stat().st_size for p in all_paths if p.exists())

    needles = list(by_needle)
    # what no context may show, as parsed and as a file holds it
    others = sorted({form for n in needles for form in (n, json.dumps(n)[1:-1], json.dumps(n, ensure_ascii=False)[1:-1])})
    def locate(paths: Sequence[Path], needles: Sequence[str]) -> Matches:
        if known_matches is not None:
            among = set(paths)
            return {n: {p: c for p, c in known_matches.get(n, {}).items() if p in among} for n in needles}
        found = _grep_matches(paths, needles) if use_grep else None
        return _python_matches(paths, needles) if found is None else found

    matches = locate(all_paths, needles)

    store_set = set(stores)
    stores_to_inspect: dict[Path, dict[str, tuple[KeyringSecret, tuple[str, ...]]]] = {}

    for needle, (secret, labels) in by_needle.items():
        per_file = matches.get(needle) or {}
        if not per_file:
            continue
        if max_files and len(per_file) > max_files and not looks_random(secret.value):
            # A keyring value that occurs in this many distinct trajectories is
            # ordinary text (a dictionary-word password, a common path), not a
            # leaked credential. Report it once instead of drowning the report.
            result.too_common.append(
                CommonMatch(
                    fingerprint=secret.fingerprint,
                    labels=labels,
                    schema=secret.schema,
                    length=len(needle),
                    files=len(per_file),
                    occurrences=sum(per_file.values()),
                )
            )
            continue
        for path, occurrences in sorted(per_file.items()):
            if path in store_set:
                stores_to_inspect.setdefault(path, {})[needle] = (secret, labels)
                continue
            leaks, unattributed = _leaks_for_file(
                path, by_path.get(path, []), secret, labels, occurrences, others
            )
            leaks, not_sent = _refine_agent_probe(path, needle, leaks)
            result.not_sent += not_sent
            result.leaks += leaks
            result.unattributed += unattributed

    for path, present in stores_to_inspect.items():
        store_leaks = _leaks_for_store(path, present, sessions, db_models, others)
        if since or until:
            store_leaks = [leak for leak in store_leaks if leak.trajectory_id in in_period]
        result.leaks += store_leaks

    result.leaks.sort(key=lambda leak: (leak.labels, leak.timestamp, leak.trajectory_id))
    result.too_common.sort(key=lambda common: -common.files)

    common = {c.fingerprint for c in result.too_common}
    copy_files = local_copy_files(local_copy_dirs)
    if copy_files:
        wanted = [n for n, (sec, _) in by_needle.items() if sec.fingerprint not in common]
        for needle, per_file in locate(copy_files, wanted).items():
            secret, labels = by_needle[needle]
            result.local_copies += [LocalCopy(secret.fingerprint, labels, str(f), n)
                                    for f, n in sorted(per_file.items())]
    return result


def leaks_to_json(result: ScanResult) -> dict:
    """Serialize a scan, by fingerprint only -- never a secret value."""
    return {
        "summary": {
            "secrets_total": result.secrets_total,
            "secrets_scanned": result.secrets_scanned,
            "skipped_short": result.skipped_short,
            "skipped_binary": result.skipped_binary,
            "locked_collections": result.locked_collections,
            "files_scanned": result.files_scanned,
            "bytes_scanned": result.bytes_scanned,
            "leaked_secrets": len({leak.fingerprint for leak in result.leaks}),
            "affected_trajectories": len({leak.trajectory_id for leak in result.leaks}),
            "destinations": sorted(
                {leak.destination for leak in result.leaks if leak.destination}
            ),
            "too_common": len(result.too_common),
            "unattributed_to_a_step": result.unattributed,
            "skipped_undated": result.skipped_undated,
            "not_sent": len(result.not_sent),
            "local_copies": len(result.local_copies),
        },
        "too_common": [
            {
                "fingerprint": common.fingerprint,
                "keyring_labels": list(common.labels),
                "schema": common.schema,
                "length": common.length,
                "files": common.files,
                "occurrences": common.occurrences,
            }
            for common in result.too_common
        ],
        "not_sent": [_leak_json(leak) for leak in result.not_sent],
        "local_copies": [
            {"fingerprint": c.fingerprint, "keyring_labels": list(c.labels), "path": c.path,
             "occurrences": c.occurrences}
            for c in result.local_copies
        ],
        "leaks": [
            {
                "fingerprint": leak.fingerprint,
                "keyring_labels": list(leak.labels),
                "schema": leak.schema,
                "length": leak.length,
                "agent": leak.agent,
                "trajectory_id": leak.trajectory_id,
                "timestamp": leak.timestamp,
                "step": leak.step,
                "source": leak.source,
                "model": leak.model,
                "endpoint": leak.endpoint,
                "occurrences": leak.occurrences,
                "context": leak.context,
                "partial_match": leak.partial,
            }
            for leak in result.leaks
        ],
    }


def _leak_json(leak: Leak) -> dict:
    return {
        "fingerprint": leak.fingerprint,
        "keyring_labels": list(leak.labels),
        "agent": leak.agent,
        "trajectory_id": leak.trajectory_id,
        "timestamp": leak.timestamp,
        "source": leak.source,
        "model": leak.model,
    }
