"""Tests for trajectoriz."""

import json

import pytest

from trajectoriz import __version__


def test_version():
    import re

    assert re.fullmatch(r"\d+\.\d+\.\d+", __version__)


def test_iter_claude_trajectories_empty(tmp_path):
    from trajectoriz import iter_claude_trajectories

    assert list(iter_claude_trajectories(claude_dir=str(tmp_path))) == []


def test_iter_codex_trajectories_empty(tmp_path):
    from trajectoriz import iter_codex_trajectories

    assert list(iter_codex_trajectories(codex_dir=str(tmp_path))) == []


def test_iter_pi_trajectories_empty(tmp_path):
    from trajectoriz import iter_pi_trajectories

    assert list(iter_pi_trajectories(pi_dir=str(tmp_path))) == []


def test_iter_cursor_trajectories_empty(tmp_path):
    from trajectoriz import iter_cursor_trajectories

    assert list(iter_cursor_trajectories(cursor_dir=str(tmp_path))) == []


def test_iter_copilot_sessions_empty(tmp_path):
    from trajectoriz import iter_copilot_sessions

    assert list(iter_copilot_sessions(copilot_dir=str(tmp_path))) == []


def test_iter_claude_trajectories_with_files(tmp_path):
    from trajectoriz import iter_claude_trajectories

    proj = tmp_path / "projects" / "my-repo"
    proj.mkdir(parents=True)
    (proj / "session1.jsonl").write_text("{}")
    (proj / "session2.jsonl").write_text("{}")
    results = list(iter_claude_trajectories(claude_dir=str(tmp_path)))
    assert len(results) == 2
    assert all(str(p).endswith(".jsonl") for p in results)


def test_iter_codex_trajectories_with_files(tmp_path):
    from trajectoriz import iter_codex_trajectories

    sessions = tmp_path / "sessions" / "abc"
    sessions.mkdir(parents=True)
    (sessions / "run.jsonl").write_text("{}")
    results = list(iter_codex_trajectories(codex_dir=str(tmp_path)))
    assert len(results) == 1


def test_iter_codex_rollout_files(tmp_path):
    from trajectoriz import iter_codex_rollout_files

    sessions = tmp_path / "sessions" / "abc"
    sessions.mkdir(parents=True)
    (sessions / "rollout-001.jsonl").write_text("{}")
    (sessions / "other.jsonl").write_text("{}")
    results = list(iter_codex_rollout_files(codex_dir=str(tmp_path)))
    assert len(results) == 1
    assert "rollout-" in str(results[0])


def test_claude_project_dir():
    from trajectoriz import claude_project_dir

    result = claude_project_dir("/home/user/my-repo", claude_dir="/tmp/claude")
    assert str(result) == "/tmp/claude/projects/-home-user-my-repo"


def test_iter_pi_trajectories_with_files(tmp_path):
    from trajectoriz import iter_pi_trajectories

    sessions = tmp_path / "sessions" / "sub"
    sessions.mkdir(parents=True)
    (sessions / "sess1.jsonl").write_text("{}")
    results = list(iter_pi_trajectories(pi_dir=str(tmp_path)))
    assert len(results) == 1


def test_iter_cursor_trajectories_with_files(tmp_path):
    from trajectoriz import iter_cursor_trajectories

    sess = tmp_path / "sessions" / "proj"
    sess.mkdir(parents=True)
    (sess / "s1.jsonl").write_text("{}")
    results = list(iter_cursor_trajectories(cursor_dir=str(tmp_path)))
    assert len(results) == 1


def test_iter_copilot_event_trajectories_empty(tmp_path):
    from trajectoriz import iter_copilot_event_trajectories

    assert list(iter_copilot_event_trajectories(copilot_dir=str(tmp_path))) == []


def test_iter_copilot_event_trajectories_with_files(tmp_path):
    from trajectoriz import iter_copilot_event_trajectories

    sess = tmp_path / "session-state" / "abc123"
    sess.mkdir(parents=True)
    (sess / "events.jsonl").write_text("{}")
    results = list(iter_copilot_event_trajectories(copilot_dir=str(tmp_path)))
    assert len(results) == 1
    assert results[0].name == "events.jsonl"


def test_iter_agent_probe_trajectories_empty(tmp_path):
    from trajectoriz import iter_agent_probe_trajectories

    assert list(iter_agent_probe_trajectories(agent_probe_dir=str(tmp_path))) == []


def test_iter_agent_probe_trajectories_with_files(tmp_path):
    from trajectoriz import iter_agent_probe_trajectories

    sess = tmp_path / "2024" / "01"
    sess.mkdir(parents=True)
    (sess / "session.jsonl").write_text("{}")
    results = list(iter_agent_probe_trajectories(agent_probe_dir=str(tmp_path)))
    assert len(results) == 1


def test_iter_agent_probe_trajectories_finds_every_nesting_depth(tmp_path):
    """Sessions land at three different depths depending on how they started."""
    from trajectoriz import iter_agent_probe_trajectories

    (tmp_path / "root_journal.jsonl").write_text("{}")
    model = tmp_path / "glm-5.3"
    model.mkdir()
    (model / "abcd_journal.jsonl").write_text("{}")
    run = model / "run-1"
    run.mkdir()
    (run / "deep_journal.jsonl").write_text("{}")

    names = {p.name for p in iter_agent_probe_trajectories(agent_probe_dir=str(tmp_path))}
    assert names == {"root_journal.jsonl", "abcd_journal.jsonl", "deep_journal.jsonl"}


def test_agent_probe_sidecar(tmp_path):
    from trajectoriz import agent_probe_sidecar

    journal = tmp_path / "abcd_journal.jsonl"
    journal.write_text("{}")
    assert agent_probe_sidecar(journal) is None
    sidecar = tmp_path / "abcd_messages.json"
    sidecar.write_text("{}")
    assert agent_probe_sidecar(journal) == sidecar


def test_iter_codex_db_sessions_empty(tmp_path):
    from trajectoriz import iter_codex_db_sessions

    assert list(iter_codex_db_sessions(codex_dir=str(tmp_path))) == []


def test_iter_codex_db_sessions_with_data(tmp_path):
    import sqlite3

    from trajectoriz import CodexDbSession, iter_codex_db_sessions

    db = tmp_path / "state_5.sqlite"
    conn = sqlite3.connect(str(db))
    conn.execute(
        "CREATE TABLE threads (id TEXT, rollout_path TEXT, created_at_ms INTEGER, "
        "updated_at_ms INTEGER, model_provider TEXT, model TEXT, cwd TEXT, "
        "title TEXT, tokens_used INTEGER, first_user_message TEXT)"
    )
    conn.execute(
        "INSERT INTO threads VALUES ('id1', '/path/rollout.jsonl', 900, 1000, "
        "'openai', 'gpt-4', '/repo', 'My session', 42, 'hello')"
    )
    conn.commit()
    conn.close()

    results = list(iter_codex_db_sessions(codex_dir=str(tmp_path)))
    assert len(results) == 1
    s = results[0]
    assert isinstance(s, CodexDbSession)
    assert s.id == "id1"
    assert s.rollout_path == "/path/rollout.jsonl"
    assert s.created_at_ms == 900
    assert s.updated_at_ms == 1000
    assert s.model_provider == "openai"
    assert s.model == "gpt-4"
    assert s.cwd == "/repo"
    assert s.title == "My session"
    assert s.tokens_used == 42
    assert s.first_user_message == "hello"


def test_iter_opencode_sessions_empty(tmp_path):
    from trajectoriz import iter_opencode_sessions

    assert list(iter_opencode_sessions(opencode_dir=str(tmp_path))) == []


def test_get_first_user_message_claude(tmp_path):
    import json

    from trajectoriz import get_first_user_message_claude

    f = tmp_path / "session.jsonl"
    f.write_text(
        json.dumps({"type": "system", "timestamp": "2024-01-01T00:00:00Z"}) + "\n"
        + json.dumps({"type": "user", "timestamp": "2024-01-01T00:01:00Z",
                      "message": {"content": "hello claude"}}) + "\n"
    )
    ts, text = get_first_user_message_claude(f)
    assert ts == "2024-01-01T00:00:00Z"
    assert text == "hello claude"


def test_get_first_user_message_claude_skips_meta(tmp_path):
    import json

    from trajectoriz import get_first_user_message_claude

    pid = "pid-1"
    f = tmp_path / "session.jsonl"
    f.write_text(
        json.dumps({"type": "user", "isMeta": True, "promptId": pid,
                    "timestamp": "2024-01-01T00:00:00Z",
                    "message": {"content": "system prompt"}}) + "\n"
        + json.dumps({"type": "user", "promptId": pid,
                      "message": {"content": "should be skipped"}}) + "\n"
        + json.dumps({"type": "user", "message": {"content": "real message"}}) + "\n"
    )
    ts, text = get_first_user_message_claude(f)
    assert text == "real message"


def test_get_first_user_message_claude_skips_slash_commands(tmp_path):
    from trajectoriz import get_first_user_message_claude

    f = tmp_path / "session.jsonl"
    f.write_text(
        json.dumps({"type": "user", "timestamp": "2024-01-01T00:00:00Z",
                    "message": {"content": "<command-name>/clear</command-name>\n"
                                          "            <command-message>clear</command-message>\n"
                                          "            <command-args></command-args>"}}) + "\n"
        + json.dumps({"type": "user", "message": {"content": "real next prompt"}}) + "\n"
    )

    assert get_first_user_message_claude(f) == ("2024-01-01T00:00:00Z", "real next prompt")


def test_get_first_user_message_claude_keeps_command_discussion(tmp_path):
    from trajectoriz import get_first_user_message_claude

    f = tmp_path / "session.jsonl"
    f.write_text(json.dumps({
        "type": "user",
        "message": {"content": "Why does <command-name>/clear</command-name> appear?"},
    }) + "\n")

    assert get_first_user_message_claude(f)[1] == "Why does <command-name>/clear</command-name> appear?"


def test_get_first_user_message_claude_slash_command_only(tmp_path):
    from trajectoriz import get_first_user_message_claude

    f = tmp_path / "session.jsonl"
    f.write_text(json.dumps({
        "type": "user",
        "message": {"content": "<command-name>/compact</command-name>"},
    }) + "\n")

    assert get_first_user_message_claude(f)[1] == ""


def test_get_first_user_message_copilot(tmp_path):
    import json

    from trajectoriz import get_first_user_message_copilot

    f = tmp_path / "events.jsonl"
    f.write_text(
        json.dumps({"type": "session.start", "timestamp": "2024-01-01T00:00:00Z"}) + "\n"
        + json.dumps({"type": "user.message", "data": {"content": "fix the bug"}}) + "\n"
    )
    ts, text = get_first_user_message_copilot(f)
    assert text == "fix the bug"


def test_get_first_user_message_agent_probe_user_type(tmp_path):
    import json

    from trajectoriz import get_first_user_message_agent_probe

    f = tmp_path / "session.jsonl"
    f.write_text(
        json.dumps({"type": "session_start", "timestamp": "2024-01-01T00:00:00Z"}) + "\n"
        + json.dumps({"type": "user", "message": {"content": "probe task"}}) + "\n"
    )
    ts, text = get_first_user_message_agent_probe(f)
    assert text == "probe task"
    assert ts == "2024-01-01T00:00:00Z"


def test_get_first_user_message_agent_probe_dated_without_user_message(tmp_path):
    import json

    from trajectoriz import get_first_user_message_agent_probe

    f = tmp_path / "session.jsonl"
    f.write_text(
        json.dumps({"type": "session_start", "ts": "2026-08-16T20:13:18"}) + "\n"
        + json.dumps({"type": "session_end", "ts": "2026-08-16T20:13:19"}) + "\n"
    )
    assert get_first_user_message_agent_probe(f) == ("2026-08-16T20:13:18", "")


def test_get_first_user_message_dispatcher(tmp_path):
    from trajectoriz import get_first_user_message

    claude_dir = tmp_path / ".claude" / "projects" / "repo"
    claude_dir.mkdir(parents=True)
    f = claude_dir / "session.jsonl"
    f.write_text(
        json.dumps({"type": "user", "timestamp": "2024-01-01T00:00:00Z",
                    "message": {"content": "dispatched"}}) + "\n"
    )

    import unittest.mock as mock
    with mock.patch("trajectoriz.Path.home", return_value=tmp_path):
        ts, text = get_first_user_message(f)
    assert text == "dispatched"


def test_iter_records_all_exposes_public_record_api(tmp_path, monkeypatch):
    from trajectoriz import TrajectoryRecord, iter_records

    claude_dir = tmp_path / ".claude" / "projects" / "repo"
    claude_dir.mkdir(parents=True)
    f = claude_dir / "session.jsonl"
    f.write_text(
        json.dumps(
            {
                "type": "user",
                "timestamp": "2024-01-01T00:00:00Z",
                "message": {"content": "public api"},
            }
        )
        + "\n"
    )

    monkeypatch.setattr("trajectoriz.Path.home", lambda: tmp_path)

    records = list(iter_records())
    assert len(records) == 1
    record = records[0]
    assert isinstance(record, TrajectoryRecord)
    assert record.agent == "claude"
    assert record.first_msg == "public api"


def test_iter_records_local_filters_by_cwd(tmp_path, monkeypatch):
    from trajectoriz import claude_project_dir, iter_records

    repo_root = "/tmp/my-repo"
    project_dir = claude_project_dir(repo_root, claude_dir=tmp_path / ".claude")
    project_dir.mkdir(parents=True)
    f = project_dir / "session.jsonl"
    f.write_text(
        json.dumps(
            {
                "type": "user",
                "timestamp": "2024-01-01T00:00:00Z",
                "message": {"content": "repo local"},
            }
        )
        + "\n"
    )

    monkeypatch.setattr("trajectoriz.Path.home", lambda: tmp_path)

    records = list(iter_records(cwd=repo_root))
    assert [record.first_msg for record in records] == ["repo local"]


def test_parse_record_public_api(tmp_path):
    from trajectoriz import TrajectoryRecord, parse_record

    f = tmp_path / "session.jsonl"
    f.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "type": "user",
                        "sessionId": "s1",
                        "timestamp": "2024-01-01T00:00:00Z",
                        "message": {"content": "fix the bug"},
                    }
                ),
                json.dumps(
                    {
                        "type": "assistant",
                        "timestamp": "2024-01-01T00:01:00Z",
                        "message": {
                            "model": "claude-sonnet-4-6",
                            "content": [{"type": "text", "text": "Done."}],
                        },
                    }
                ),
            ]
        )
        + "\n"
    )

    record = TrajectoryRecord("cl-abc", "claude", "2024-01-01T00:00:00Z", "fix the bug", f)
    traj = parse_record(record, cache_dir=tmp_path / "cache")

    assert traj is not None
    assert traj.session_id == "s1"
    assert len(traj.steps) == 2


def test_get_cwd_from_trajectory(tmp_path):
    import json

    from trajectoriz import get_cwd_from_trajectory

    f = tmp_path / "session.jsonl"
    f.write_text(
        json.dumps({"type": "system"}) + "\n"
        + json.dumps({"type": "meta", "cwd": "/home/user/repo"}) + "\n"
    )
    assert get_cwd_from_trajectory(f) == "/home/user/repo"


def test_get_cwd_from_trajectory_copilot_session_start(tmp_path):
    import json

    from trajectoriz import get_cwd_from_trajectory

    f = tmp_path / "events.jsonl"
    f.write_text(
        json.dumps({
            "type": "session.start",
            "data": {"sessionId": "s1", "context": {"cwd": "/home/user/repo"}},
        }) + "\n"
    )
    assert get_cwd_from_trajectory(f) == "/home/user/repo"


def test_get_cwd_from_trajectory_codex_session_meta(tmp_path):
    import json

    from trajectoriz import get_cwd_from_trajectory

    f = tmp_path / "rollout-2026-10-12T14-59-15-01a1.jsonl"
    f.write_text(
        json.dumps({
            "timestamp": "2026-10-12T14:59:20.606Z",
            "type": "session_meta",
            "payload": {"id": "01a1", "cwd": "/home/user/repo", "originator": "codex-tui"},
        }) + "\n"
    )
    assert get_cwd_from_trajectory(f) == "/home/user/repo"


def test_get_cwd_from_trajectory_missing(tmp_path):
    from trajectoriz import get_cwd_from_trajectory

    f = tmp_path / "session.jsonl"
    f.write_text("{}\n")
    assert get_cwd_from_trajectory(f) == ""


def test_iter_opencode_sessions_with_data(tmp_path):
    import json
    import sqlite3

    from trajectoriz import OpencodeSession, iter_opencode_sessions

    db = tmp_path / "opencode.db"
    conn = sqlite3.connect(str(db))
    conn.execute(
        "CREATE TABLE session (id TEXT, time_created INTEGER, time_updated INTEGER, "
        "model TEXT, directory TEXT, agent TEXT, cost REAL, tokens_input INTEGER, "
        "tokens_output INTEGER, tokens_reasoning INTEGER, tokens_cache_read INTEGER, "
        "tokens_cache_write INTEGER)"
    )
    conn.execute("CREATE TABLE message (id TEXT, session_id TEXT, time_created INTEGER, data TEXT)")
    conn.execute("CREATE TABLE part (id TEXT, message_id TEXT, time_created INTEGER, data TEXT)")
    conn.execute(
        "INSERT INTO session VALUES ('s1', 1000, 2000, '{\"provider\":\"anthropic\"}', "
        "'/repo', 'claude', 0.05, 100, 200, 10, 50, 30)"
    )
    conn.execute("INSERT INTO message VALUES ('m1', 's1', 1, ?)", (json.dumps({"role": "user"}),))
    conn.execute("INSERT INTO part VALUES ('p1', 'm1', 1, ?)", (json.dumps({"text": "fix the bug"}),))
    conn.commit()
    conn.close()

    results = list(iter_opencode_sessions(opencode_dir=str(tmp_path)))
    assert len(results) == 1
    s = results[0]
    assert isinstance(s, OpencodeSession)
    assert s.id == "s1"
    assert s.time_created == 1000
    assert s.time_updated == 2000
    assert s.agent == "claude"
    assert s.cost == 0.05
    assert s.tokens_input == 100
    assert s.tokens_output == 200
    assert s.tokens_reasoning == 10
    assert s.tokens_cache_read == 50
    assert s.tokens_cache_write == 30
    assert s.first_prompt == "fix the bug"


def test_estimate_tokens():
    from trajectoriz import estimate_tokens

    assert estimate_tokens(None) == 0
    assert estimate_tokens("") == 0
    assert estimate_tokens("a" * 4) == 1
    assert estimate_tokens("a" * 5) == 2
    # JSON-serialized: '{"key": "value"}' is 16 chars -> ceil(16/4) == 4
    assert estimate_tokens({"key": "value"}) == 4


def test_parse_claude_trajectory_total_tokens(tmp_path):
    import json

    from trajectoriz import parse_claude_trajectory

    f = tmp_path / "session.jsonl"
    f.write_text(
        json.dumps({"type": "user", "sessionId": "s1",
                     "message": {"content": "hello"}}) + "\n"
        + json.dumps({"type": "assistant", "message": {
            "model": "claude-sonnet-4-6",
            "content": [{"type": "text", "text": "hi there"}],
            "usage": {"input_tokens": 10, "output_tokens": 5},
        }}) + "\n"
    )
    traj = parse_claude_trajectory(f)
    assert traj.total_prompt_tokens == 10
    assert traj.total_completion_tokens == 5
    assert traj.total_tokens == 15
    assert traj.event_types == ["user", "assistant"]
    assert traj.terminal_event == "assistant"


def test_parse_claude_trajectory_counts_compaction(tmp_path):
    import json

    from trajectoriz import parse_claude_trajectory

    f = tmp_path / "session.jsonl"
    f.write_text(
        json.dumps({"type": "user", "sessionId": "s1",
                     "message": {"content": "hello"}}) + "\n"
        + json.dumps({"type": "system", "subtype": "compact_boundary",
                      "compactMetadata": {"trigger": "auto", "preTokens": 100}}) + "\n"
        + json.dumps({"type": "user", "isCompactSummary": True,
                      "message": {"content": "summary of earlier conversation"}}) + "\n"
        + json.dumps({"type": "assistant", "message": {
            "model": "claude-sonnet-4-6",
            "content": [{"type": "text", "text": "continuing"}],
            "usage": {"input_tokens": 10, "output_tokens": 5},
        }}) + "\n"
    )
    traj = parse_claude_trajectory(f)
    assert traj.compaction_count == 1
    assert "compact_boundary" in traj.event_types
    assert traj.terminal_event == "assistant"


def test_parse_claude_trajectory_total_tokens_estimated_without_usage(tmp_path):
    import json

    from trajectoriz import estimate_tokens, parse_claude_trajectory

    f = tmp_path / "session.jsonl"
    f.write_text(
        json.dumps({"type": "user", "sessionId": "s1",
                     "message": {"content": "hello"}}) + "\n"
        + json.dumps({"type": "assistant", "message": {
            "model": "claude-sonnet-4-6",
            "content": [{"type": "text", "text": "hi there"}],
        }}) + "\n"
    )
    traj = parse_claude_trajectory(f)
    assert traj.total_prompt_tokens == 0
    assert traj.total_completion_tokens == 0
    assert traj.total_tokens == estimate_tokens("hello") + estimate_tokens("hi there")


def test_parse_claude_trajectory_cwd(tmp_path):
    import json

    from trajectoriz import parse_claude_trajectory

    f = tmp_path / "session.jsonl"
    f.write_text(
        json.dumps({"type": "system", "cwd": "/home/user/repo"}) + "\n"
        + json.dumps({"type": "user", "sessionId": "s1",
                      "message": {"content": "hello"}}) + "\n"
    )
    traj = parse_claude_trajectory(f)
    assert traj.cwd == "/home/user/repo"


def test_parse_claude_trajectory_cwd_missing(tmp_path):
    import json

    from trajectoriz import parse_claude_trajectory

    f = tmp_path / "session.jsonl"
    f.write_text(json.dumps({"type": "user", "message": {"content": "hi"}}) + "\n")
    traj = parse_claude_trajectory(f)
    assert traj.cwd == ""


def test_parse_codex_trajectory_cwd(tmp_path):
    import json

    from trajectoriz import parse_codex_trajectory

    f = tmp_path / "rollout-001.jsonl"
    f.write_text(
        json.dumps({"type": "session_meta", "payload": {"id": "s1", "cwd": "/work/project"}}) + "\n"
        + json.dumps({"type": "event_msg", "payload": {"type": "user_message",
                       "message": "hello"}}) + "\n"
    )
    traj = parse_codex_trajectory(f)
    assert traj.cwd == "/work/project"
    assert traj.event_types == ["session_meta", "user_message"]
    assert traj.terminal_event == "user_message"


def test_parse_copilot_event_trajectory_cwd(tmp_path):
    import json

    from trajectoriz import parse_copilot_event_trajectory

    f = tmp_path / "events.jsonl"
    f.write_text(
        json.dumps({"type": "session.start",
                    "data": {"sessionId": "s1", "cwd": "/home/user/project"}}) + "\n"
        + json.dumps({"type": "user.message", "data": {"content": "fix it"}}) + "\n"
    )
    traj = parse_copilot_event_trajectory(f)
    assert traj.cwd == "/home/user/project"
    assert traj.event_types == ["session.start", "user.message"]
    assert traj.terminal_event == "user.message"


def test_parse_agent_probe_trajectory_cwd(tmp_path):
    import json

    from trajectoriz import parse_agent_probe_trajectory

    f = tmp_path / "session.jsonl"
    f.write_text(
        json.dumps({"type": "session_start", "session_id": "s1",
                    "model": "gpt-4", "cwd": "/srv/myapp"}) + "\n"
        + json.dumps({"type": "user", "content": "do the thing"}) + "\n"
    )
    traj = parse_agent_probe_trajectory(f)
    assert traj.cwd == "/srv/myapp"


def _agentknit_journal(path, secret: str = "s3cr3t-value") -> None:
    """Write an agentknit (second generation) journal: wire messages, no usage."""
    call = "call_1"
    events = [
        {"type": "turn_start", "ts": "2026-09-04T13:18:19", "task": "read the keyring"},
        {"type": "message", "ts": "2026-09-04T13:18:19",
         "msg": {"role": "user", "content": "read the keyring"}},
        {"type": "message", "ts": "2026-09-04T13:18:25", "msg": {
            "role": "assistant", "content": "", "tool_calls": [
                {"id": call, "type": "function", "function": {
                    "name": "exec_shell",
                    "arguments": json.dumps({"command": "secret-tool lookup service login2"}),
                }},
            ],
        }},
        {"type": "tool_start", "ts": "2026-09-04T13:18:25", "call_id": call,
         "name": "exec_shell", "args": {"command": "secret-tool lookup service login2"}},
        {"type": "tool_end", "ts": "2026-09-04T13:18:26", "call_id": call,
         "result": f"secret = {secret}"},
        {"type": "message", "ts": "2026-09-04T13:18:26",
         "msg": {"role": "tool", "tool_call_id": call, "content": f"secret = {secret}"}},
        {"type": "message", "ts": "2026-09-04T13:18:30",
         "msg": {"role": "assistant", "content": "Got the key."}},
        {"type": "turn_end", "ts": "2026-09-04T13:18:31"},
    ]
    path.write_text("\n".join(json.dumps(e) for e in events) + "\n")


def test_parse_agentknit_journal(tmp_path):
    """The second-generation journal must yield steps, not an empty trajectory."""
    from trajectoriz import parse_agent_probe_trajectory

    f = tmp_path / "abcd_journal.jsonl"
    _agentknit_journal(f)
    traj = parse_agent_probe_trajectory(f)

    assert [s["source"] for s in traj.steps] == ["user", "agent", "agent"]
    assert traj.steps[0]["message"] == "read the keyring"
    assert traj.total_tool_calls == 1
    # Wire arguments arrive JSON-encoded; they must be usable as a dict.
    assert traj.steps[1]["tool_calls"][0]["arguments"]["command"].startswith("secret-tool")
    # Each tool call carries its own timestamp (HH:MM browsing aid).
    assert traj.steps[1]["tool_calls"][0]["ts"] == "2026-09-04T13:18:25"
    assert "s3cr3t-value" in traj.steps[1]["observation"]["results"][0]["content"]
    assert traj.steps[2]["message"] == "Got the key."


def test_parse_agentknit_journal_names_the_endpoint(tmp_path):
    from trajectoriz import parse_agent_probe_trajectory

    model_dir = tmp_path / "glm-5.3"
    model_dir.mkdir()
    f = model_dir / "abcd_journal.jsonl"
    _agentknit_journal(f)
    (model_dir / "abcd_messages.json").write_text(json.dumps({
        "metadata": {"endpoint": "https://api.z.ai/api/coding/paas/v4",
                     "model": "glm-5.3", "session_id": "abcd"},
        "messages": [{"role": "user", "content": "read the keyring"}],
    }))

    traj = parse_agent_probe_trajectory(f)
    assert traj.model_name == "glm-5.3"
    assert traj.session_id == "abcd"
    assert traj.extra_agent["endpoint"] == "https://api.z.ai/api/coding/paas/v4"


def test_parse_agentknit_journal_falls_back_to_the_model_directory(tmp_path):
    from trajectoriz import parse_agent_probe_trajectory

    model_dir = tmp_path / "glm-5.2"
    model_dir.mkdir()
    f = model_dir / "abcd_journal.jsonl"
    _agentknit_journal(f)
    assert parse_agent_probe_trajectory(f).model_name == "glm-5.2"


def test_first_user_message_agentknit_journal(tmp_path):
    from trajectoriz import get_first_user_message_agent_probe

    f = tmp_path / "abcd_journal.jsonl"
    _agentknit_journal(f)
    ts, text = get_first_user_message_agent_probe(f)
    assert text == "read the keyring"
    assert ts == "2026-09-04T13:18:19"


def test_parse_cache_is_invalidated_by_parser_revision(tmp_path, monkeypatch):
    """A parser fix must not keep serving the older parse of an unchanged file."""
    import trajectoriz

    f = tmp_path / "abcd_journal.jsonl"
    _agentknit_journal(f)
    record = trajectoriz.TrajectoryRecord(
        "ap-x", "agent_probe", "2026-09-04T13:18:19", "read the keyring", f
    )
    cache = tmp_path / "cache"
    first = trajectoriz.parse_record(record, cache_dir=str(cache))
    assert first is not None and first.steps

    monkeypatch.setattr(trajectoriz, "PARSER_REVISION", trajectoriz.PARSER_REVISION + 1)
    calls = []
    real = trajectoriz.parse_agent_probe_trajectory

    def counting(path, fallback_timestamp=""):
        calls.append(path)
        return real(path, fallback_timestamp)

    monkeypatch.setattr(trajectoriz, "parse_agent_probe_trajectory", counting)
    trajectoriz.parse_record(record, cache_dir=str(cache))
    assert calls, "a new parser revision must re-parse rather than reuse the cache"


def test_parse_agent_probe_trajectory_outcome_events(tmp_path):
    from trajectoriz import parse_agent_probe_trajectory

    f = tmp_path / "session.jsonl"
    f.write_text(
        "\n".join(
            json.dumps(event)
            for event in [
                {"type": "session_start", "session_id": "s1"},
                {"type": "user", "content": "do the thing"},
                {"type": "error", "message": "retrying"},
                {"type": "compaction"},
                {"type": "fatal_error", "message": "failed"},
                {"type": "token_limit"},
                {"type": "usage", "prompt_tokens": 2, "completion_tokens": 3},
            ]
        )
        + "\n"
    )

    traj = parse_agent_probe_trajectory(f)

    assert traj.terminal_event == "token_limit"
    assert traj.event_types == [
        "session_start", "user", "error", "compaction", "fatal_error", "token_limit", "usage"
    ]
    assert traj.error_count == 1
    assert traj.fatal_error_count == 1
    assert traj.token_limit_count == 1
    assert traj.compaction_count == 1


def test_parse_copilot_event_trajectory_total_tokens(tmp_path):
    import json

    from trajectoriz import estimate_tokens, parse_copilot_event_trajectory

    f = tmp_path / "events.jsonl"
    f.write_text(
        json.dumps({"type": "session.start", "data": {"sessionId": "s1"}}) + "\n"
        + json.dumps({"type": "user.message", "data": {"content": "fix the bug"}}) + "\n"
        + json.dumps({"type": "assistant.message", "data": {"content": "fixed it"}}) + "\n"
        + json.dumps({"type": "session.shutdown", "data": {}}) + "\n"
    )
    traj = parse_copilot_event_trajectory(f)
    assert traj.total_prompt_tokens == 0
    assert traj.total_tokens == estimate_tokens("fix the bug") + estimate_tokens("fixed it")


def test_iter_local_records_relative_dir_uses_process_cwd(tmp_path, monkeypatch):
    import os

    import trajectoriz as tz

    home = tmp_path / "home"
    project = tmp_path / "project"
    home.mkdir()
    project.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.chdir(project)

    session_dir = tz.claude_project_dir(os.getcwd())
    session_dir.mkdir(parents=True)
    (session_dir / "session.jsonl").write_text(json.dumps({
        "type": "user",
        "sessionId": "s1",
        "timestamp": "2026-11-14T07:00:00Z",
        "message": {"content": "fix the relative path"},
    }) + "\n")

    records = list(tz.iter_local_records("."))
    assert len(records) == 1
    assert records[0].first_msg == "fix the relative path"


def test_iter_local_records_skips_backup_copy_of_live_session(tmp_path, monkeypatch):
    import trajectoriz as tz
    from trajectoriz import TrajectoryRecord

    live = tmp_path / "live" / "session-state" / "s1" / "events.jsonl"
    backup = tmp_path / "backup" / "copilot" / "session-state" / "s1" / "events.jsonl"
    only_backup = tmp_path / "backup" / "copilot" / "session-state" / "s0" / "events.jsonl"

    def rec(p):
        return TrajectoryRecord(str(p), "copilot", "2026-01-01T00:00:00Z", "hi", p)

    monkeypatch.setattr(tz, "_iter_live_local_records", lambda cwd: iter([rec(live)]))
    monkeypatch.setattr(
        tz, "_iter_extra_folder_records", lambda cwd, skip_folders=(): iter([rec(backup), rec(only_backup)])
    )
    assert [r.source for r in tz.iter_local_records("/repo")] == [live, only_backup]


def test_opencode_session_without_model_takes_it_from_its_messages(tmp_path):
    import json
    import sqlite3

    from trajectoriz import iter_opencode_sessions

    conn = sqlite3.connect(str(tmp_path / "opencode.db"))
    conn.execute(
        "CREATE TABLE session (id TEXT, time_created INTEGER, time_updated INTEGER, "
        "model TEXT, directory TEXT, agent TEXT, cost REAL, tokens_input INTEGER, "
        "tokens_output INTEGER, tokens_reasoning INTEGER, tokens_cache_read INTEGER, "
        "tokens_cache_write INTEGER)"
    )
    conn.execute("CREATE TABLE message (id TEXT, session_id TEXT, time_created INTEGER, data TEXT)")
    conn.execute("CREATE TABLE part (id TEXT, message_id TEXT, time_created INTEGER, data TEXT)")
    for sid, model in (("old", None), ("new", "{\"id\":\"glm-5.3\"}")):
        conn.execute("INSERT INTO session VALUES (?, 1, 2, ?, '/r', 'build', 0, 0, 0, 0, 0, 0)", (sid, model))
    asst = lambda m: json.dumps({"role": "assistant", "providerID": "github-copilot", "modelID": m})
    rows = [("a", "old", asst("claude-sonnet-4.6")), ("b", "old", asst("claude-sonnet-4.6")),
            ("c", "old", asst("gpt-5-mini")), ("d", "new", asst("gpt-5-mini"))]
    conn.executemany("INSERT INTO message VALUES (?, ?, 1, ?)", rows)
    conn.commit()
    conn.close()

    models = {s.id: s.model for s in iter_opencode_sessions(opencode_dir=str(tmp_path))}
    assert models["old"] == "github-copilot/claude-sonnet-4.6"  # empty session.model: most used message model
    assert models["new"] == "{\"id\":\"glm-5.3\"}"  # a recorded session model is kept


def test_a_line_over_the_limit_is_skipped_and_the_rest_is_read(tmp_path, monkeypatch):
    import trajectoriz as tz

    def user(text):
        return json.dumps({"type": "user", "sessionId": "s", "message": {"content": text}})

    path = tmp_path / "s.jsonl"
    limit = len(user("")) + 100
    monkeypatch.setattr(tz, "MAX_LINE_BYTES", limit + 1)  # + 1: the newline
    path.write_text("\n".join([user("x" * 101), user("y" * 100), user("x" * 5000), user("last")]))

    messages = [s["message"] for s in tz.parse_claude_trajectory(path).steps]
    assert messages == ["y" * 100, "last"]
    assert tz._detect_jsonl_format(path) == "claude"
    assert tz.get_first_user_message_claude(path)[1] == "y" * 100

    path.write_text(user("x" * 5000))  # too long, and no newline at the end of the file
    assert tz.parse_claude_trajectory(path).steps == []


def test_a_claude_entry_is_kept_without_what_the_parser_ignores():
    from trajectoriz import _cc_used_fields

    entry = {
        "type": "user", "timestamp": "t", "sessionId": "s", "cwd": "/p", "toolUseResult": {"stdout": "big"},
        "message": {"role": "user", "content": "hi", "id": "m"},
    }
    kept = {"type": "user", "timestamp": "t", "sessionId": "s", "cwd": "/p", "message": {"content": "hi"}}
    assert _cc_used_fields(entry) == kept
    assert _cc_used_fields({"type": "file-history-snapshot", "message": {"content": "x"}, "snapshot": {}}) == {
        "type": "file-history-snapshot"
    }


def test_opencode_messages_are_read_only_for_sessions_without_model_and_once(tmp_path, monkeypatch):
    """Reading every message of a 600 MB store took 10 s, on every scan."""
    import sqlite3

    import trajectoriz as tz

    monkeypatch.setattr("trajectoriz.Path.home", lambda: tmp_path)
    conn = sqlite3.connect(str(tmp_path / "opencode.db"))
    conn.execute(
        "CREATE TABLE session (id TEXT, time_created INT, time_updated INT, model TEXT, directory TEXT, "
        "agent TEXT, cost REAL, tokens_input INT, tokens_output INT, tokens_reasoning INT, "
        "tokens_cache_read INT, tokens_cache_write INT)"
    )
    conn.execute("CREATE TABLE message (id TEXT, session_id TEXT, time_created INT, data TEXT)")
    conn.execute("CREATE TABLE part (id TEXT, message_id TEXT, time_created INT, data TEXT)")
    for sid, model in (("named", "m0"), ("old", None), ("silent", None)):
        conn.execute("INSERT INTO session (id, time_updated, model) VALUES (?, 1, ?)", (sid, model))

    def answer(sid, model):
        conn.execute(
            "INSERT INTO message VALUES ('m', ?, 1, ?)",
            (sid, json.dumps({"role": "assistant", "providerID": "p", "modelID": model})),
        )

    answer("named", "ignored")
    answer("old", "m1")
    conn.commit()

    looked_up = []
    real = tz._opencode_message_model
    monkeypatch.setattr(
        tz, "_opencode_message_model", lambda c, sid: looked_up.append(sid) or real(c, sid)
    )

    def models():
        return {s.id: s.model for s in tz.iter_opencode_sessions(opencode_dir=str(tmp_path))}

    assert models() == {"named": "m0", "old": "p/m1", "silent": None}
    assert sorted(looked_up) == ["old", "silent"]
    looked_up.clear()
    assert models() == {"named": "m0", "old": "p/m1", "silent": None}
    assert looked_up == []

    # A session that goes on is looked up again; the last name wins a tie.
    answer("old", "m2")
    conn.execute("UPDATE session SET time_updated = 2 WHERE id = 'old'")
    conn.commit()
    assert models()["old"] == "p/m2"
    conn.close()


@pytest.mark.parametrize("also_in_folders", [False, True])
def test_sessions_of_claude_config_dir_are_found_once(tmp_path, monkeypatch, also_in_folders):
    """CLAUDE_CONFIG_DIR adds a store to ~/.claude, also when `folders` names it too."""
    import trajectoriz as tz

    repo = str(tmp_path / "repo")
    monkeypatch.setattr(tz.Path, "home", classmethod(lambda cls: tmp_path))
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path / ".claude-work"))
    for name in (".claude", ".claude-work"):
        d = tz.claude_project_dir(repo, tmp_path / name)
        d.mkdir(parents=True)
        (d / f"s{name}.jsonl").write_text(json.dumps({
            "type": "user", "timestamp": "2026-12-29T07:40:22Z", "cwd": repo,
            "message": {"role": "user", "content": name},
        }) + "\n")
    if also_in_folders:
        (tmp_path / ".config").mkdir()
        (tmp_path / ".config" / "trajectoriz.yaml").write_text(
            f"folders:\n  - {tmp_path / '.claude-work' / 'projects'}\n")
    for records in (tz.iter_local_records(repo), tz.iter_all_records()):
        assert sorted(r.first_msg for r in records) == [".claude", ".claude-work"]
