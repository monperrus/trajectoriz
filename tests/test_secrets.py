"""Tests for keyring-secret leak detection (_secrets.py)."""
from __future__ import annotations

import datetime
import json
import os
import sqlite3
from pathlib import Path

import pytest

import trajectoriz as tz
from trajectoriz import _secrets

TOKEN = "ghp_9Zq3kLmN7pR2sT4vW6xY8aB0cD1eF3gH5i"
PASSPHRASE = "correct horse battery staple 42"


def _secret(value: str, label: str = "github token", schema: str = "Secret.Generic"):
    return _secrets.KeyringSecret(label=label, schema=schema, collection="Login", value=value)


def _write_claude_traj(path: Path, first_msg: str, tool_result: str, command: str = "ls") -> None:
    lines = [
        {"type": "user", "sessionId": "s1", "timestamp": "2026-03-01T10:00:00Z",
         "message": {"content": first_msg}},
        {"type": "assistant", "timestamp": "2026-03-01T10:01:00Z", "message": {
            "model": "claude-opus-5",
            "content": [{"type": "tool_use", "id": "c1", "name": "Bash",
                         "input": {"command": command}}],
        }},
        {"type": "user", "timestamp": "2026-03-01T10:02:00Z", "message": {
            "content": [{"type": "tool_result", "tool_use_id": "c1", "content": tool_result}],
        }},
    ]
    path.write_text("\n".join(json.dumps(line) for line in lines) + "\n")


def _record(path: Path) -> tz.TrajectoryRecord:
    return tz.TrajectoryRecord(
        id="cl-test0001", agent="claude", timestamp="2026-03-01T10:00:00Z",
        first_msg="hello", source=path,
    )


@pytest.fixture()
def traj(tmp_path: Path) -> Path:
    return tmp_path / "session.jsonl"


@pytest.fixture(params=[True, False], ids=["grep", "python"])
def use_grep(request) -> bool:
    return request.param


# ── needle / fingerprint ─────────────────────────────────────────────────────


def test_needle_is_the_value_for_single_line_secrets():
    assert _secret(TOKEN).needle == TOKEN


def test_needle_is_longest_line_for_multiline_secrets():
    pem = "-----BEGIN KEY-----\n" + "A" * 64 + "\nshort\n-----END KEY-----"
    assert _secret(pem).needle == "A" * 64


def test_fingerprint_is_stable_and_not_the_value():
    fingerprint = _secret(TOKEN).fingerprint
    assert len(fingerprint) == 12
    assert fingerprint == _secret(TOKEN, label="other").fingerprint
    assert TOKEN not in fingerprint


# ── scanning ─────────────────────────────────────────────────────────────────


def test_finds_secret_in_tool_result_and_attributes_the_step(traj, use_grep):
    _write_claude_traj(traj, "check my token", f"GITHUB_TOKEN={TOKEN}")
    result = _secrets.scan([_secret(TOKEN)], [_record(traj)], use_grep=use_grep, store_dbs=[])

    assert len(result.leaks) == 1
    leak = result.leaks[0]
    assert leak.labels == ("github token",)
    assert leak.trajectory_id == "cl-test0001"
    assert leak.step is not None
    assert leak.occurrences == 1
    assert leak.length == len(TOKEN)
    assert not leak.partial


def test_finds_secret_in_tool_call_arguments(traj, use_grep):
    _write_claude_traj(traj, "deploy", "done", command=f"curl -H 'auth: {TOKEN}' example.com")
    result = _secrets.scan([_secret(TOKEN)], [_record(traj)], use_grep=use_grep, store_dbs=[])
    assert [leak.step for leak in result.leaks] != []


def test_finds_secret_in_the_first_user_message(traj, use_grep):
    _write_claude_traj(traj, f"my password is {PASSPHRASE}", "ok")
    result = _secrets.scan([_secret(PASSPHRASE)], [_record(traj)], use_grep=use_grep, store_dbs=[])
    assert len(result.leaks) == 1


def test_clean_trajectory_yields_nothing(traj, use_grep):
    _write_claude_traj(traj, "nothing to see", "all good")
    result = _secrets.scan([_secret(TOKEN)], [_record(traj)], use_grep=use_grep, store_dbs=[])
    assert result.leaks == []


def test_grep_and_python_paths_agree(traj):
    _write_claude_traj(traj, "check", f"token {TOKEN} and {PASSPHRASE}")
    secrets = [_secret(TOKEN), _secret(PASSPHRASE, label="wifi")]
    with_grep = _secrets.scan(secrets, [_record(traj)], use_grep=True, store_dbs=[])
    without = _secrets.scan(secrets, [_record(traj)], use_grep=False, store_dbs=[])
    assert {leak.fingerprint for leak in with_grep.leaks} == {leak.fingerprint for leak in without.leaks}
    assert len(with_grep.leaks) == 2


def test_short_secrets_are_skipped(traj, use_grep):
    _write_claude_traj(traj, "cat", "the cat sat")
    result = _secrets.scan([_secret("cat")], [_record(traj)], use_grep=use_grep, store_dbs=[])
    assert result.leaks == []
    assert result.skipped_short == 1
    assert result.secrets_scanned == 0


def test_min_length_is_configurable(traj, use_grep):
    _write_claude_traj(traj, "hi", "the cat sat")
    result = _secrets.scan(
        [_secret("cat")], [_record(traj)], min_length=3, use_grep=use_grep, store_dbs=[]
    )
    assert len(result.leaks) == 1


def test_empty_secret_never_matches(traj, use_grep):
    _write_claude_traj(traj, "hi", "ok")
    result = _secrets.scan(
        [_secret("")], [_record(traj)], min_length=0, use_grep=use_grep, store_dbs=[]
    )
    assert result.leaks == []


def test_one_value_under_several_labels_is_reported_once(traj, use_grep):
    _write_claude_traj(traj, "check", f"TOKEN={TOKEN}")
    secrets = [_secret(TOKEN, label="github"), _secret(TOKEN, label="gh-backup")]
    result = _secrets.scan(secrets, [_record(traj)], use_grep=use_grep, store_dbs=[])
    assert len(result.leaks) == 1
    assert result.leaks[0].labels == ("gh-backup", "github")


def test_multiline_secret_reported_as_partial(traj, use_grep):
    body = "B" * 70
    pem = f"-----BEGIN RSA PRIVATE KEY-----\n{body}\n-----END RSA PRIVATE KEY-----"
    _write_claude_traj(traj, "look at this key", f"key body: {body}")
    result = _secrets.scan([_secret(pem, label="ssh key")], [_record(traj)],
                           use_grep=use_grep, store_dbs=[])
    assert len(result.leaks) == 1
    assert result.leaks[0].partial


def test_hit_outside_any_parsed_step_is_still_reported(tmp_path, use_grep):
    """A secret in a file the parser cannot map to a step must not be lost."""
    path = tmp_path / "opaque.jsonl"
    path.write_text(json.dumps({"type": "meta", "env": {"TOKEN": TOKEN}}) + "\n")
    result = _secrets.scan([_secret(TOKEN)], [_record(path)], use_grep=use_grep, store_dbs=[])
    assert len(result.leaks) == 1
    assert result.leaks[0].step is None
    assert result.unattributed == 1


def test_matches_across_a_chunk_boundary(tmp_path, monkeypatch):
    path = tmp_path / "big.jsonl"
    monkeypatch.setattr(_secrets, "_READ_CHUNK", 1024)
    filler = "x" * 1000
    payload = json.dumps({"type": "meta", "note": filler + TOKEN + filler})
    path.write_text(payload + "\n" + payload + "\n")
    result = _secrets.scan(
        [_secret(TOKEN)], [_record(path)], use_grep=False, store_dbs=[]
    )
    assert len(result.leaks) == 1


def test_occurrences_are_counted_once_across_chunk_boundaries(tmp_path, monkeypatch):
    monkeypatch.setattr(_secrets, "_READ_CHUNK", 512)
    path = tmp_path / "chunky.jsonl"
    path.write_text(json.dumps({"note": ("y" * 400 + TOKEN) * 4}) + "\n")
    result = _secrets.scan([_secret(TOKEN)], [_record(path)], use_grep=False, store_dbs=[])
    assert [leak.occurrences for leak in result.leaks] == [4]


def test_common_values_are_quarantined_not_reported_as_leaks(tmp_path, use_grep):
    """A keyring value that is ordinary text must not flood the report."""
    records = []
    for i in range(6):
        path = tmp_path / f"s{i}.jsonl"
        _write_claude_traj(path, "hello", "the password123 is everywhere")
        records.append(
            tz.TrajectoryRecord(
                id=f"cl-{i:08d}", agent="claude", timestamp="2026-03-01T10:00:00Z",
                first_msg="hello", source=path,
            )
        )
    secrets = [_secret("password123", label="weak"), _secret(TOKEN)]
    result = _secrets.scan(secrets, records, max_files=3, use_grep=use_grep, store_dbs=[])

    assert result.leaks == []
    assert len(result.too_common) == 1
    common = result.too_common[0]
    assert common.labels == ("weak",)
    assert common.files == 6
    assert common.occurrences == 6


def test_max_files_zero_disables_the_cap(tmp_path, use_grep):
    records = []
    for i in range(4):
        path = tmp_path / f"s{i}.jsonl"
        _write_claude_traj(path, "hello", f"token {TOKEN}")
        records.append(
            tz.TrajectoryRecord(
                id=f"cl-{i:08d}", agent="claude", timestamp="2026-03-01T10:00:00Z",
                first_msg="hello", source=path,
            )
        )
    result = _secrets.scan(
        [_secret(TOKEN)], records, max_files=0, use_grep=use_grep, store_dbs=[]
    )
    assert len(result.leaks) == 4
    assert result.too_common == []


# ── where the secret was sent ────────────────────────────────────────────────


def _agentknit_session(dir_path: Path, secret: str, endpoint: str | None) -> Path:
    """Write an agentknit journal plus, optionally, the payload it posted."""
    dir_path.mkdir(parents=True, exist_ok=True)
    journal = dir_path / "abcd_journal.jsonl"
    call = "call_1"
    events = [
        {"type": "turn_start", "ts": "2026-09-04T13:18:19", "task": "read the keyring"},
        {"type": "message", "ts": "2026-09-04T13:18:19",
         "msg": {"role": "user", "content": "read the keyring"}},
        {"type": "message", "ts": "2026-09-04T13:18:25", "msg": {
            "role": "assistant", "content": "", "tool_calls": [
                {"id": call, "type": "function",
                 "function": {"name": "exec_shell",
                              "arguments": json.dumps({"command": "secret-tool lookup x y"})}},
            ],
        }},
        {"type": "message", "ts": "2026-09-04T13:18:26",
         "msg": {"role": "tool", "tool_call_id": call, "content": f"secret = {secret}"}},
    ]
    journal.write_text("\n".join(json.dumps(e) for e in events) + "\n")
    if endpoint:
        (dir_path / "abcd_messages.json").write_text(json.dumps({
            "metadata": {"endpoint": endpoint, "model": dir_path.name, "session_id": "abcd"},
            "messages": [
                {"role": "user", "content": "read the keyring"},
                {"role": "tool", "content": f"secret = {secret}"},
            ],
        }))
    return journal


def test_finds_secret_in_an_agentknit_session_and_names_the_endpoint(tmp_path, use_grep):
    journal = _agentknit_session(
        tmp_path / "glm-5.3", TOKEN, "https://api.z.ai/api/coding/paas/v4"
    )
    record = tz.TrajectoryRecord(
        id="ap-abcd1234", agent="agent_probe", timestamp="2026-09-04T13:18:19",
        first_msg="read the keyring", source=journal,
    )
    result = _secrets.scan([_secret(TOKEN)], [record], use_grep=use_grep, store_dbs=[])

    assert result.leaks
    assert all(leak.model == "glm-5.3" for leak in result.leaks)
    assert all(leak.endpoint == "api.z.ai" for leak in result.leaks)
    assert all(leak.destination == "glm-5.3 (api.z.ai)" for leak in result.leaks)
    # The journal and the posted payload are both scanned.
    assert {Path(leak.source).name for leak in result.leaks} == {
        "abcd_journal.jsonl", "abcd_messages.json",
    }
    assert any(leak.step is not None for leak in result.leaks)


def test_the_posted_payload_is_scanned_even_when_the_journal_is_clean(tmp_path, use_grep):
    """The payload file is the request as sent, so it is evidence on its own."""
    directory = tmp_path / "glm-5.3"
    directory.mkdir(parents=True)
    journal = directory / "abcd_journal.jsonl"
    journal.write_text(json.dumps({"type": "turn_start", "task": "hello"}) + "\n")
    (directory / "abcd_messages.json").write_text(json.dumps({
        "metadata": {"endpoint": "https://api.z.ai/api/coding/paas/v4", "model": "glm-5.3"},
        "messages": [{"role": "tool", "content": f"secret = {TOKEN}"}],
    }))
    record = tz.TrajectoryRecord(
        id="ap-abcd1234", agent="agent_probe", timestamp="2026-09-04T13:18:19",
        first_msg="hello", source=journal,
    )
    result = _secrets.scan([_secret(TOKEN)], [record], use_grep=use_grep, store_dbs=[])

    assert len(result.leaks) == 1
    assert Path(result.leaks[0].source).name == "abcd_messages.json"
    assert result.leaks[0].destination == "glm-5.3 (api.z.ai)"


def test_destination_falls_back_to_the_model_alone(tmp_path, use_grep):
    journal = _agentknit_session(tmp_path / "glm-5.2", TOKEN, endpoint=None)
    record = tz.TrajectoryRecord(
        id="ap-abcd1234", agent="agent_probe", timestamp="2026-09-04T13:18:19",
        first_msg="read the keyring", source=journal,
    )
    result = _secrets.scan([_secret(TOKEN)], [record], use_grep=use_grep, store_dbs=[])
    assert result.leaks
    assert all(leak.destination == "glm-5.2" for leak in result.leaks)


def test_destinations_are_summarised_in_json(tmp_path, use_grep):
    journal = _agentknit_session(
        tmp_path / "glm-5.3", TOKEN, "https://api.z.ai/api/coding/paas/v4"
    )
    record = tz.TrajectoryRecord(
        id="ap-abcd1234", agent="agent_probe", timestamp="2026-09-04T13:18:19",
        first_msg="read the keyring", source=journal,
    )
    result = _secrets.scan([_secret(TOKEN)], [record], use_grep=use_grep, store_dbs=[])
    dumped = _secrets.leaks_to_json(result)
    assert dumped["summary"]["destinations"] == ["glm-5.3 (api.z.ai)"]
    assert dumped["leaks"][0]["model"] == "glm-5.3"
    assert dumped["leaks"][0]["endpoint"] == "api.z.ai"
    assert TOKEN not in json.dumps(dumped)


def test_a_json_model_selector_is_unwrapped():
    """OpenCode records the whole selector; the report needs the model id."""
    assert _secrets._model_label('{"id":"kimi-k2.6","providerID":"azure"}') == "kimi-k2.6"
    assert _secrets._model_label("claude-sonnet-5") == "claude-sonnet-5"
    assert _secrets._model_label("{not json") == "{not json"


# ── redaction ────────────────────────────────────────────────────────────────


def test_redact_removes_the_secret_and_keeps_context():
    snippet = _secrets.redact(f"export GITHUB_TOKEN={TOKEN} && deploy", TOKEN)
    assert TOKEN not in snippet
    assert "GITHUB_TOKEN=" in snippet
    assert f"REDACTED:{len(TOKEN)} chars" in snippet


def test_redact_hides_the_other_secrets_even_where_the_context_cuts_them():
    other = "other-secret-0123456789-0123456789-0123456789"
    for text in (f"{other} {TOKEN} x", f"x {TOKEN} {other}", f"{other}{TOKEN}{other}", f"{other[:9]} {other} a {TOKEN}"):
        snippet = _secrets.redact(text, TOKEN, others=[TOKEN, other, ""])
        assert "0123" not in snippet and TOKEN not in snippet and "«REDACTED»" in snippet
    longer = f"head-{TOKEN}-tail"  # a secret that holds the one found
    assert "head" not in _secrets.redact(f"a {longer} b", TOKEN, others=[longer])
    assert _secrets.redact(f"a {TOKEN} b", TOKEN, others=[other]) == f"a «REDACTED:{len(TOKEN)} chars» b"


def test_no_secret_value_reaches_the_report(traj, use_grep):
    _write_claude_traj(traj, f"token {TOKEN}", f"TOKEN={TOKEN} {PASSPHRASE}")
    secrets = [_secret(TOKEN), _secret(PASSPHRASE, label="wifi")]
    result = _secrets.scan(secrets, [_record(traj)], use_grep=use_grep, store_dbs=[])
    dumped = json.dumps(_secrets.leaks_to_json(result))
    assert result.leaks
    assert TOKEN not in dumped
    assert PASSPHRASE not in dumped


def test_json_summary_counts(traj, use_grep):
    _write_claude_traj(traj, "check", f"TOKEN={TOKEN}")
    result = _secrets.scan(
        [_secret(TOKEN), _secret("shortie", label="tiny")],
        [_record(traj)], use_grep=use_grep, store_dbs=[],
    )
    summary = _secrets.leaks_to_json(result)["summary"]
    assert summary["secrets_total"] == 2
    assert summary["secrets_scanned"] == 1
    assert summary["skipped_short"] == 1
    assert summary["leaked_secrets"] == 1
    assert summary["affected_trajectories"] == 1
    assert summary["files_scanned"] == 1


# ── SQLite session stores ────────────────────────────────────────────────────


def _make_store(path: Path, text: str) -> None:
    conn = sqlite3.connect(str(path))
    conn.execute("CREATE TABLE message (id TEXT, session_id TEXT, content TEXT)")
    conn.execute("INSERT INTO message VALUES ('m1', 'sess-1', ?)", (text,))
    conn.commit()
    conn.close()


def test_finds_secret_inside_a_session_store_db(tmp_path, use_grep):
    store = tmp_path / "opencode.db"
    _make_store(store, f"the token is {TOKEN}")
    record = tz.TrajectoryRecord(
        id="oc-abcd1234", agent="opencode", timestamp="1780000000",
        first_msg="hi", source={"type": "opencode", "session_id": "sess-1"},
    )
    result = _secrets.scan([_secret(TOKEN)], [record], use_grep=use_grep, store_dbs=[store])
    assert len(result.leaks) == 1
    leak = result.leaks[0]
    assert leak.trajectory_id == "oc-abcd1234"
    assert leak.agent == "opencode"
    assert TOKEN not in leak.context


def test_clean_session_store_yields_nothing(tmp_path, use_grep):
    store = tmp_path / "opencode.db"
    _make_store(store, "nothing sensitive here")
    result = _secrets.scan([_secret(TOKEN)], [], use_grep=use_grep, store_dbs=[store])
    assert result.leaks == []


def test_locked_collections_and_binary_items_are_surfaced(traj, use_grep):
    _write_claude_traj(traj, "hi", "ok")
    result = _secrets.scan(
        [_secret(TOKEN)], [_record(traj)], use_grep=use_grep, store_dbs=[],
        locked_collections=["Vault"], skipped_binary=3,
    )
    summary = _secrets.leaks_to_json(result)["summary"]
    assert summary["locked_collections"] == ["Vault"]
    assert summary["skipped_binary"] == 3


# ── date filter ──────────────────────────────────────────────────────────────


def test_record_date_handles_iso_epoch_and_mtime(tmp_path):
    iso = tz.TrajectoryRecord(id="a", agent="claude", timestamp="2026-03-01T10:00:00Z",
                              first_msg="", source=None)
    ms = tz.TrajectoryRecord(id="b", agent="opencode", timestamp="1772000000000",
                             first_msg="", source={})
    path = tmp_path / "x.jsonl"
    path.write_text("")
    os.utime(path, (1772000000, 1772000000))
    undated_file = tz.TrajectoryRecord(id="c", agent="agent_probe", timestamp="",
                                       first_msg="", source=path)
    undated = tz.TrajectoryRecord(id="d", agent="x", timestamp="", first_msg="", source=None)
    day = datetime.datetime.fromtimestamp(1772000000).strftime("%Y-%m-%d")
    assert tz.record_date(iso) == "2026-03-01"
    assert tz.record_date(ms) == day
    assert tz.record_date(undated_file) == day
    assert tz.record_date(undated) is None


def test_date_filter_restricts_trajectory_files(traj, use_grep):
    _write_claude_traj(traj, "hi", f"token={TOKEN}")
    record = _record(traj)
    scan = lambda **kw: _secrets.scan([_secret(TOKEN)], [record], use_grep=use_grep,
                                      store_dbs=[], **kw)
    assert len(scan(since="2026-03-01").leaks) == 1
    assert len(scan(since="2026-03-01", until="2026-03-01").leaks) == 1
    assert scan(since="2026-03-02").leaks == []
    assert scan(until="2026-02-28").leaks == []


def test_date_filter_drops_store_hits_outside_the_period(tmp_path, use_grep):
    store = tmp_path / "opencode.db"
    _make_store(store, f"the token is {TOKEN}")
    record = tz.TrajectoryRecord(
        id="oc-abcd1234", agent="opencode", timestamp="2026-03-01T10:00:00Z",
        first_msg="hi", source={"type": "opencode", "session_id": "sess-1"},
    )
    scan = lambda **kw: _secrets.scan([_secret(TOKEN)], [record], use_grep=use_grep,
                                      store_dbs=[store], **kw)
    assert len(scan(since="2026-03-01").leaks) == 1
    assert scan(since="2026-03-02").leaks == []


def test_date_filter_counts_undated_trajectories(traj, use_grep):
    record = tz.TrajectoryRecord(id="u", agent="x", timestamp="", first_msg="", source=None)
    result = _secrets.scan([_secret(TOKEN)], [record], use_grep=use_grep, store_dbs=[],
                           since="2026-01-01")
    assert result.skipped_undated == 1


def test_not_secret_keyring_items_are_excluded(monkeypatch):
    import sys
    import types

    class Item:
        def __init__(self, label, attrs):
            self.label, self.attrs = label, attrs

        def get_secret(self):
            return b"value-" + self.label.encode()

        def get_attributes(self):
            return self.attrs

        def get_label(self):
            return self.label

    class Col:
        def get_label(self):
            return "login"

        def is_locked(self):
            return False

        def get_all_items(self):
            return [
                Item("real", {}),
                Item("flagged", {"not-secret": "true"}),
                Item("other", {"not-secret": "false"}),
            ]

    fake = types.SimpleNamespace(dbus_init=lambda: None, get_all_collections=lambda c: [Col()])
    monkeypatch.setitem(sys.modules, "secretstorage", fake)
    secrets, _, _ = _secrets.iter_keyring_secrets()
    assert [s.label for s in secrets] == ["real", "other"]


NMCLI_TERSE = """connection.id:Home\\: 5G
802-11-wireless-security.key-mgmt:wpa-psk
802-11-wireless-security.psk:hunter2-wifi
802-11-wireless-security.psk-flags:0 (none)
802-11-wireless-security.wep-key0:
connection.id:eduroam
802-1x.password:edu\\\\pass\\:word
802-1x.private-key:/home/u/.cert/key.pem
802-1x.pin:--
connection.id:work-vpn
vpn.secrets:password = vpnpass1, Xauth password = vpnpass2
connection.id:wg0
wireguard.private-key:wgkey
"""


def test_parse_nmcli_secrets():
    got = {(s.label, s.value) for s in _secrets.parse_nmcli_secrets(NMCLI_TERSE)}
    assert got == {
        ("NetworkManager 'Home: 5G' 802-11-wireless-security.psk", "hunter2-wifi"),  # unescaped ':' in name
        ("NetworkManager 'eduroam' 802-1x.password", "edu\\pass:word"),  # unescaped value
        ("NetworkManager 'work-vpn' vpn.secrets.password", "vpnpass1"),
        ("NetworkManager 'work-vpn' vpn.secrets.Xauth password", "vpnpass2"),
        ("NetworkManager 'wg0' wireguard.private-key", "wgkey"),
    }  # known negatives: psk-flags, empty wep-key0, private-key path, '--' pin
    assert {s.schema for s in _secrets.parse_nmcli_secrets(NMCLI_TERSE)} == {"org.freedesktop.NetworkManager"}


def test_networkmanager_missing_is_silent(monkeypatch):
    def boom(*a, **k):
        raise FileNotFoundError("nmcli")
    monkeypatch.setattr(_secrets.subprocess, "run", boom)
    assert _secrets.iter_networkmanager_secrets() == []


def _probe_session(tmp_path, sent_text):
    model_dir = tmp_path / "best-effort-medium"
    log = model_dir / "2026-10-26" / "142048_abc123.jsonl"
    log.parent.mkdir(parents=True)
    usage = lambda m, cmd: json.dumps({"type": "usage", "backend": {"model": m, "backend": cmd}})
    log.write_text("\n".join([
        usage("gpt-5.6-terra", "openai-completions.py --model gpt-5.6-terra"),  # before the secret
        json.dumps({"type": "tool_result", "stdout": "x SECRETVALUE42 y"}),
        usage("k3", "kimi-k3-completions.py"),
        usage("claude-sonnet-5-5", "anthropic-completions.py --model claude-sonnet-5-5"),
        usage("k3", "kimi-k3-completions.py"),
    ]) + "\n")
    if sent_text is not None:
        (model_dir / "abc123_messages.json").write_text(sent_text)
    leak = _secrets.Leak(fingerprint="f", labels=("L",), schema="", length=14, agent="agent_probe",
                         trajectory_id="ap-1", timestamp="", step=3, source=str(log),
                         model="best-effort-medium", endpoint="", occurrences=1, context="", partial=False)
    return log, leak


def test_agent_probe_secret_absent_from_sent_conversation_is_not_a_leak(tmp_path):
    log, leak = _probe_session(tmp_path, '[{"role": "tool", "content": "x …[omitted] y"}]')
    assert _secrets._refine_agent_probe(log, "SECRETVALUE42", [leak]) == ([], [leak])


def test_agent_probe_router_leak_goes_to_each_backend_after_the_secret(tmp_path):
    log, leak = _probe_session(tmp_path, '[{"role": "tool", "content": "x SECRETVALUE42 y"}]')
    sent, not_sent = _secrets._refine_agent_probe(log, "SECRETVALUE42", [leak])
    assert not_sent == []
    assert [(l.model, l.endpoint) for l in sent] == [
        ("k3", "kimi-k3-completions.py"), ("claude-sonnet-5-5", "anthropic-completions.py")]  # not gpt: before


def test_agent_probe_without_sidecar_or_router_is_unchanged(tmp_path):
    log, leak = _probe_session(tmp_path, None)  # mirror copy: no messages file, still attributed
    sent, _ = _secrets._refine_agent_probe(log, "SECRETVALUE42", [leak])
    assert {l.model for l in sent} == {"k3", "claude-sonnet-5-5"}
    other = _secrets.replace(leak, agent="claude")
    assert _secrets._refine_agent_probe(log, "SECRETVALUE42", [other]) == ([other], [])


CUT = '[{"role": "tool", "content": "x …[omitted] y"}]'


@pytest.mark.parametrize("where", ["", "some-host"])
def test_agent_probe_mirrored_log_finds_the_sent_conversation_elsewhere(tmp_path, monkeypatch, where):
    log, leak = _probe_session(tmp_path / "mirror", None)
    root = tmp_path / "sent"
    monkeypatch.setattr(_secrets, "SENT_MESSAGE_DIRS", (tmp_path / "absent", root))
    sidecar = root / where / "best-effort-medium" / "abc123_messages.json"
    sidecar.parent.mkdir(parents=True)
    sidecar.write_text(CUT)
    assert _secrets._refine_agent_probe(log, "SECRETVALUE42", [leak]) == ([], [leak])
    sidecar.write_text(CUT.replace("omitted", "SECRETVALUE42"))
    assert len(_secrets._refine_agent_probe(log, "SECRETVALUE42", [leak])[0]) == 2


@pytest.mark.parametrize("sent", [
    "[]",  # the tool result is missing: written before the last turn ended
    "not json",
    '[{"role": "user", "content": "s", "compacted_summary": true}, {"role": "tool", "content": "x"}]',
])
def test_agent_probe_sent_conversation_that_is_not_whole_hides_nothing(tmp_path, sent):
    log, leak = _probe_session(tmp_path, sent)
    sent_leaks, not_sent = _secrets._refine_agent_probe(log, "SECRETVALUE42", [leak])
    assert len(sent_leaks) == 2 and not_sent == []


def test_agent_probe_compaction_in_the_log_hides_nothing(tmp_path):
    log, leak = _probe_session(tmp_path, CUT)
    with log.open("a") as handle:
        handle.write(json.dumps({"type": "compaction"}) + "\n")
    assert len(_secrets._refine_agent_probe(log, "SECRETVALUE42", [leak])[0]) == 2


def test_secret_in_a_saved_tool_output_is_a_local_copy_not_a_leak(tmp_path, use_grep):
    outputs = tmp_path / "tool-outputs"
    (outputs / "pellow").mkdir(parents=True)
    (outputs / "pellow" / "tmpabc.txt").write_text("…\nTOKEN=hunter2-local-copy\n" * 2)
    (outputs / "clean.txt").write_text("nothing here\n")
    secret = _secrets.KeyringSecret(label="L", schema="", collection="c", value="hunter2-local-copy")
    result = _secrets.scan([secret], [], use_grep=use_grep, store_dbs=[], local_copy_dirs=[outputs])
    assert result.leaks == []
    assert [(c.fingerprint, Path(c.path).name, c.occurrences) for c in result.local_copies] == [
        (secret.fingerprint, "tmpabc.txt", 2)]  # known positive; clean.txt is the negative
    assert _secrets.leaks_to_json(result)["summary"]["local_copies"] == 1
    assert "hunter2-local-copy" not in json.dumps(_secrets.leaks_to_json(result))


def test_missing_local_copy_dir_is_fine(tmp_path, use_grep):
    secret = _secrets.KeyringSecret(label="L", schema="", collection="c", value="hunter2-local-copy")
    result = _secrets.scan([secret], [], use_grep=use_grep, store_dbs=[], local_copy_dirs=[tmp_path / "absent"])
    assert result.local_copies == []


def test_looks_random():
    assert _secrets.looks_random("aB3dE5fG7hJ9kL1mN3pQ5rS7tU9vW1xY")  # 32-char API key: known positive
    assert not _secrets.looks_random("correcthorsebattery")  # dictionary words: known negative
    assert not _secrets.looks_random("1234567890abcdefghij" * 1 + " x")  # whitespace
    assert not _secrets.looks_random("ab12" * 6)  # boundary: 24 chars but only 4 distinct
    assert not _secrets.looks_random("Ab3dE5fG7hJ9kL1mN3p")  # 19 chars
    assert _secrets.looks_random("0x" + "f39fd6e51aad88f6f4ce6ab8827279cfffb92266" * 2)  # hex private key
    assert _secrets.looks_random("eyJhbGciOiJIUzI1NiJ9." + "eyJzdWIiOiIxMjM0NTY3ODkwIn0" * 4)  # JWT


def test_a_random_value_in_many_files_is_itemised_not_quarantined(tmp_path, use_grep):
    key = "aB3dE5fG7hJ9kL1mN3pQ5rS7tU9vW1xY"
    records = []
    for i in range(6):
        path = tmp_path / f"s{i}.jsonl"
        _write_claude_traj(path, "hello", f"the password123 and {key} are everywhere")
        records.append(tz.TrajectoryRecord(id=f"cl-{i:08d}", agent="claude", timestamp="2026-03-01T10:00:00Z",
                                           first_msg="hello", source=path))
    secrets = [_secret("password123", label="weak"), _secret(key, label="api")]
    result = _secrets.scan(secrets, records, max_files=3, use_grep=use_grep, store_dbs=[], local_copy_dirs=[])
    assert [c.labels for c in result.too_common] == [("weak",)]  # the word is quarantined
    assert len({leak.trajectory_id for leak in result.leaks if leak.labels == ("api",)}) == 6  # the key is itemised
