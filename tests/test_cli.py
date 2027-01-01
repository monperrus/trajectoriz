"""Tests for trajectoriz.cli content search and step-jump features."""

import argparse
import json

import pytest

from trajectoriz import cli
from trajectoriz.cli import _render_step


def _base_step(**kwargs) -> dict:
    base = {"step_id": 1, "source": "agent", "timestamp": None, "tool_calls": [], "observation": None, "message": None}
    base.update(kwargs)
    return base


def test_render_step_tool_call_before_message():
    step = _base_step(
        tool_calls=[{"function_name": "read_file", "arguments": {"path": "/foo"}}],
        message="Here is the result.",
        observation={"results": [{"content": "file contents"}]},
    )
    rendered = _render_step(step)
    tc_pos = rendered.index("**Tool call:**")
    msg_pos = rendered.index("Here is the result.")
    assert tc_pos < msg_pos, "tool call should appear before message"


def test_render_step_empty_content_shows_placeholder():
    step = _base_step(
        tool_calls=[{"function_name": "run", "arguments": {}}],
        observation={"results": [{"content": ""}]},
    )
    rendered = _render_step(step)
    assert "*empty output*" in rendered


def test_render_step_none_content_shows_placeholder():
    step = _base_step(
        tool_calls=[{"function_name": "run", "arguments": {}}],
        observation={"results": [{"content": None}]},
    )
    rendered = _render_step(step)
    assert "*empty output*" in rendered


def test_render_step_none_observation_no_error():
    step = _base_step(observation=None)
    rendered = _render_step(step)
    assert "**Tool result:**" not in rendered


def test_render_step_message_only():
    step = _base_step(source="user", message="Hello agent.")
    rendered = _render_step(step)
    assert "USER" in rendered
    assert "Hello agent." in rendered
    assert "**Tool call:**" not in rendered


def test_main_without_args_shows_help(monkeypatch, capsys):
    monkeypatch.setattr(cli.sys, "argv", ["trajectoriz-cli"])

    cli.main()

    out = capsys.readouterr().out
    assert "usage: trajectoriz-cli" in out
    assert "Search and browse past agent trajectories." in out


def test_main_help_hides_delete_command(monkeypatch, capsys):
    monkeypatch.setattr(cli.sys, "argv", ["trajectoriz-cli", "--help"])

    with pytest.raises(SystemExit) as exc:
        cli.main()

    assert exc.value.code == 0
    out = capsys.readouterr().out
    assert "delete" not in out


def _write_claude_trajectory(path):
    """Write a small Claude Code trajectory JSONL with a tool call/result deep in it."""
    lines = [
        {"type": "user", "sessionId": "s1", "timestamp": "2024-01-01T00:00:00Z",
         "message": {"content": "fix the bug"}},
        {"type": "assistant", "timestamp": "2024-01-01T00:01:00Z", "message": {
            "model": "claude-sonnet-4-6",
            "content": [
                {"type": "text", "text": "Let me look into this."},
                {"type": "tool_use", "id": "call-1", "name": "Bash",
                 "input": {"command": "cat config.yaml"}},
            ],
        }},
        {"type": "user", "timestamp": "2024-01-01T00:02:00Z", "message": {
            "content": [
                {"type": "tool_result", "tool_use_id": "call-1",
                 "content": "model: claude-sonnet-4-6 # direct call config"},
            ],
        }},
        {"type": "assistant", "timestamp": "2024-01-01T00:03:00Z", "message": {
            "model": "claude-sonnet-4-6",
            "content": [{"type": "text", "text": "Found it, the config pins sonnet."}],
        }},
    ]
    path.write_text("\n".join(json.dumps(l) for l in lines) + "\n")


# ── _make_snippet ───────────────────────────────────────────────────────────


def test_make_snippet_no_match():
    assert cli._make_snippet("hello world", ["xyz"]) == ""


def test_make_snippet_with_context():
    text = "a" * 60 + "needle" + "b" * 60
    snippet = cli._make_snippet(text, ["needle"])
    assert "needle" in snippet
    assert snippet.startswith("…")
    assert snippet.endswith("…")
    assert len(snippet) < len(text)


def test_make_snippet_or_picks_first():
    text = "alpha is here and beta is further along"
    snippet = cli._make_snippet(text, ["beta", "alpha"])
    assert "alpha" in snippet


# ── _parse_terms ────────────────────────────────────────────────────────────


def test_parse_terms_single():
    assert cli._parse_terms("foo") == [["foo"]]


def test_parse_terms_or():
    assert cli._parse_terms(r"foo\|bar\|baz") == [["foo"], ["bar"], ["baz"]]


def test_parse_terms_lowercases():
    assert cli._parse_terms(r"Foo\|BAR") == [["foo"], ["bar"]]


def test_parse_terms_and_within_clause():
    assert cli._parse_terms("salary KTH overhead") == [["salary", "kth", "overhead"]]


def test_parse_terms_and_or_combined():
    assert cli._parse_terms(r"foo bar\|baz") == [["foo", "bar"], ["baz"]]


# ── _matches_any ─────────────────────────────────────────────────────────────


def test_matches_any_single_hit():
    assert cli._matches_any("hello world", [["world"]])


def test_matches_any_or():
    assert cli._matches_any("hello world", [["zzz"], ["world"]])
    assert not cli._matches_any("hello world", [["zzz"], ["xxx"]])


def test_matches_any_and_all_present():
    assert cli._matches_any("hello world foo", [["hello", "foo"]])
    assert not cli._matches_any("hello world", [["hello", "foo"]])


# ── _step_search_blobs ──────────────────────────────────────────────────────


def test_step_search_blobs_collects_all_fields():
    step = {
        "message": "hello",
        "reasoning_content": "thinking about it",
        "tool_calls": [{"function_name": "Bash", "arguments": {"command": "ls -la sonnet"}}],
        "observation": {"results": [{"content": "result text with sonnet"}]},
    }
    blobs = cli._step_search_blobs(step)
    assert "hello" in blobs
    assert "thinking about it" in blobs
    assert any("sonnet" in b for b in blobs if "command" in b)
    assert "result text with sonnet" in blobs


# ── _cached_parse ────────────────────────────────────────────────────────────


def test_cached_parse_reuses_cache(tmp_path):
    cache_dir = tmp_path / "cache"
    calls = {"n": 0}

    def parse_fn():
        calls["n"] += 1
        return {"value": calls["n"]}

    r1 = cli._cached_parse("key1", 100.0, parse_fn, cache_dir=cache_dir)
    r2 = cli._cached_parse("key1", 100.0, parse_fn, cache_dir=cache_dir)
    assert calls["n"] == 1
    assert r1 == r2 == {"value": 1}


def test_cached_parse_invalidated_by_mtime(tmp_path):
    cache_dir = tmp_path / "cache"
    calls = {"n": 0}

    def parse_fn():
        calls["n"] += 1
        return {"value": calls["n"]}

    cli._cached_parse("key1", 100.0, parse_fn, cache_dir=cache_dir)
    cli._cached_parse("key1", 200.0, parse_fn, cache_dir=cache_dir)
    assert calls["n"] == 2


# ── _parse_record ────────────────────────────────────────────────────────────


def test_parse_record_claude(tmp_path):
    f = tmp_path / "session.jsonl"
    _write_claude_trajectory(f)
    rec = cli.TrajRecord("cl-abc", "claude", "2024-01-01T00:00:00Z", "fix the bug", f)

    traj = cli._parse_record(rec, cache_dir=tmp_path / "cache")
    assert traj is not None
    # The pure tool_result user message is folded into step 2's observation,
    # so 4 entries collapse to 3 steps.
    assert len(traj.steps) == 3


def test_parse_record_unsupported_returns_none(tmp_path):
    rec = cli.TrajRecord("oc-abc", "opencode", "", "hi",
                          {"type": "opencode", "session_id": "x", "model": "m", "dir": "/repo"})
    assert cli._parse_record(rec, cache_dir=tmp_path / "cache") is None


# ── cmd_search_content ───────────────────────────────────────────────────────


def test_cmd_search_content_finds_deep_match(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cli, "_cache_dir", lambda _=None: tmp_path / "cache")

    f = tmp_path / "session.jsonl"
    _write_claude_trajectory(f)
    rec = cli.TrajRecord("cl-abc", "claude", "2024-01-01T00:00:00Z", "fix the bug", f)

    args = argparse.Namespace(query="sonnet", page=1, page_size=50, last=False)
    cli.cmd_search_content(args, [["sonnet"]], [rec])

    out = capsys.readouterr().out
    assert "cl-abc" in out
    assert "## Search:" in out
    # The match is in step 2 (tool result observation) or step 3 (closing message).
    assert "| 2 |" in out or "| 3 |" in out


def test_cmd_search_content_or_query(tmp_path, monkeypatch, capsys):
    """OR query: matching either term finds the trajectory."""
    monkeypatch.setattr(cli, "_cache_dir", lambda _=None: tmp_path / "cache")

    f = tmp_path / "session.jsonl"
    _write_claude_trajectory(f)
    rec = cli.TrajRecord("cl-abc", "claude", "2024-01-01T00:00:00Z", "fix the bug", f)

    # "sonnet" is in the trajectory; "zzz_missing" is not — OR should still match
    args = argparse.Namespace(query=r"zzz_missing\|sonnet", page=1, page_size=50, last=False)
    cli.cmd_search_content(args, cli._parse_terms(args.query), [rec])

    out = capsys.readouterr().out
    assert "cl-abc" in out


def test_cmd_advanced_tools_dir_json(monkeypatch, capsys):
    rec = cli.TrajRecord("cl-abc", "claude", "2024-01-01T00:00:00Z", "fix the bug", object())
    parsed = cli.tz.ParsedTrajectory(
        steps=[
            {
                "source": "agent",
                "tool_calls": [
                    {"function_name": "Bash", "arguments": {"command": "python script.py"}},
                    {"function_name": "Bash", "arguments": {"command": "git status"}},
                ],
            },
            {
                "source": "agent",
                "tool_calls": [
                    {"function_name": "run_command", "arguments": {"cmd": "python -m pytest"}},
                ],
            },
        ]
    )

    monkeypatch.setattr(cli, "_local_records", lambda path: [rec])
    monkeypatch.setattr(cli, "_parse_record", lambda record: parsed)

    args = argparse.Namespace(id=None, dir="/tmp/repo", json=True)
    cli.cmd_advanced_tools(args)

    out = json.loads(capsys.readouterr().out)
    assert out == {
        "scope": {"type": "dir", "path": "/tmp/repo"},
        "programs": [
            {"program": "python", "count": 2},
            {"program": "git", "count": 1},
        ],
    }


def test_cmd_advanced_tools_id_json(monkeypatch, capsys):
    rec = cli.TrajRecord("cl-abc", "claude", "2024-01-01T00:00:00Z", "fix the bug", object())
    parsed = cli.tz.ParsedTrajectory(
        steps=[
            {
                "source": "agent",
                "tool_calls": [
                    {"function_name": "shell", "arguments": {"command": "/usr/bin/make test"}},
                ],
            },
        ]
    )

    monkeypatch.setattr(cli, "_find_record", lambda record_id: rec if record_id == "cl-abc" else None)
    monkeypatch.setattr(cli, "_parse_record", lambda record: parsed)

    args = argparse.Namespace(id="cl-abc", dir=None, json=True)
    cli.cmd_advanced_tools(args)

    out = json.loads(capsys.readouterr().out)
    assert out == {
        "scope": {"type": "id", "id": "cl-abc"},
        "programs": [
            {"program": "make", "count": 1},
        ],
    }


def test_cmd_search_content_no_match(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cli, "_cache_dir", lambda _=None: tmp_path / "cache")

    f = tmp_path / "session.jsonl"
    _write_claude_trajectory(f)
    rec = cli.TrajRecord("cl-abc", "claude", "2024-01-01T00:00:00Z", "fix the bug", f)

    args = argparse.Namespace(query="zzz_not_present", page=1, page_size=50, last=False)
    cli.cmd_search_content(args, [["zzz_not_present"]], [rec])

    out = capsys.readouterr().out
    assert "No trajectories found" in out


# ── trajectory ID lookup ─────────────────────────────────────────────────────


def test_find_record_resolves_unique_id_prefix(monkeypatch):
    rec = cli.TrajRecord("zz-prefix001", "agent_probe", "2026-11-14", "research", object())
    monkeypatch.setattr(cli, "_all_records", lambda: iter([rec]))

    assert cli._find_record("zz-prefix") is rec


def test_find_record_rejects_ambiguous_id_prefix(monkeypatch):
    records = [
        cli.TrajRecord("zz-prefix001", "agent_probe", "2026-11-14", "research", object()),
        cli.TrajRecord("zz-prefix002", "agent_probe", "2026-11-14", "other", object()),
    ]
    monkeypatch.setattr(cli, "_all_records", lambda: iter(records))

    assert cli._find_record("zz-prefix") is None


def test_find_record_does_not_resolve_native_id_prefix(monkeypatch):
    rec = cli.TrajRecord("cl-abc", "claude", "2024-01-01", "fix it", object())
    monkeypatch.setattr(cli, "_all_records", lambda: iter([rec]))
    monkeypatch.setattr(cli, "_native_id", lambda record: "session-abcdef")

    assert cli._find_record("session-abc") is None


def _index_claude_session(tmp_path, monkeypatch):
    """A session known to the index but out of reach of a live scan."""
    from trajectoriz import _fts

    session = tmp_path / "elsewhere" / "s1.jsonl"
    session.parent.mkdir()
    session.write_text(json.dumps({
        "type": "user", "timestamp": "2026-12-29T07:40:22Z", "cwd": str(tmp_path),
        "message": {"role": "user", "content": "which skills"},
    }) + "\n")
    rec = cli.TrajRecord("cl-0a1b2c3d", "claude", "2026-12-29T07:40:22Z", "which skills", session)
    db = tmp_path / "fts.db"
    _fts.build_index([rec], db_path=db)
    monkeypatch.setattr(_fts, "fts_db_path", lambda cache_dir=None: db)
    monkeypatch.setattr(cli, "_all_records", lambda: iter([]))
    monkeypatch.setattr(cli.tz, "iter_all_records", lambda: iter([]))
    return session


@pytest.mark.parametrize("target", ["cl-0a1b2c3d", "cl-0a1b"])
def test_find_record_falls_back_to_the_index(tmp_path, monkeypatch, target):
    session = _index_claude_session(tmp_path, monkeypatch)
    rec = cli._find_record(target)
    assert rec is not None and rec.source == session


def test_find_record_ignores_an_indexed_session_whose_file_is_gone(tmp_path, monkeypatch):
    _index_claude_session(tmp_path, monkeypatch).unlink()
    assert cli._find_record("cl-0a1b2c3d") is None


def test_find_record_unknown_id_is_not_found(tmp_path, monkeypatch):
    _index_claude_session(tmp_path, monkeypatch)
    assert cli._find_record("cl-ffffffff") is None


# ── cmd_show --step ──────────────────────────────────────────────────────────


def test_cmd_show_step_jumps_to_correct_page(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cli, "_cache_dir", lambda _=None: tmp_path / "cache")

    f = tmp_path / "session.jsonl"
    _write_claude_trajectory(f)
    rec = cli.TrajRecord("cl-abc", "claude", "2024-01-01T00:00:00Z", "fix the bug", f)
    monkeypatch.setattr(cli, "_all_records", lambda: iter([rec]))

    # 3 steps total, page_size=2 -> step 3 should land on page 2.
    args = argparse.Namespace(id="cl-abc", page=1, page_size=2, step=3, full=False, last=False)
    cli.cmd_show(args)

    out = capsys.readouterr().out
    assert "page 2/2" in out
    assert "Step 3" in out


# ── cmd_show without an ID (latest local session) ────────────────────────────


def test_latest_local_record_picks_most_recent(monkeypatch):
    older = cli.TrajRecord("cl-old", "claude", "2024-01-01T00:00:00Z", "old", object())
    newer = cli.TrajRecord("cl-new", "claude", "2024-06-01T00:00:00Z", "new", object())
    monkeypatch.setattr(cli, "_local_records", lambda cwd: iter([older, newer]))

    assert cli._latest_local_record("/repo") is newer


def test_latest_local_record_skips_empty_agent_probe(monkeypatch):
    empty = cli.TrajRecord("ap-empty", "agent_probe", "2024-06-01T00:00:00Z", "", object())
    real = cli.TrajRecord("cl-real", "claude", "2024-01-01T00:00:00Z", "real", object())
    monkeypatch.setattr(cli, "_local_records", lambda cwd: iter([empty, real]))

    assert cli._latest_local_record("/repo") is real


def test_latest_local_record_none_when_empty(monkeypatch):
    monkeypatch.setattr(cli, "_local_records", lambda cwd: iter([]))

    assert cli._latest_local_record("/repo") is None


def test_cmd_show_without_id_shows_latest_local(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cli, "_cache_dir", lambda _=None: tmp_path / "cache")

    f = tmp_path / "session.jsonl"
    _write_claude_trajectory(f)
    rec = cli.TrajRecord("cl-abc", "claude", "2024-01-01T00:00:00Z", "fix the bug", f)
    monkeypatch.setattr(cli, "_local_records", lambda cwd: iter([rec]))

    args = argparse.Namespace(id=None, page=1, page_size=20, step=None, full=False, last=False)
    cli.cmd_show(args)

    out = capsys.readouterr().out
    assert "# Trajectory `cl-abc`" in out


def test_cmd_show_without_id_no_local_records(monkeypatch, capsys):
    monkeypatch.setattr(cli, "_local_records", lambda cwd: iter([]))

    args = argparse.Namespace(id=None, page=1, page_size=20, step=None, full=False, last=False)
    with pytest.raises(SystemExit):
        cli.cmd_show(args)

    err = capsys.readouterr().err
    assert "No trajectories found" in err


def _write_claude_trajectory_with_cwd(path, cwd="/home/user/myrepo"):
    """Write a Claude trajectory JSONL that includes a cwd in the first entry."""
    lines = [
        {"type": "system", "cwd": cwd},
        {"type": "user", "sessionId": "s1", "timestamp": "2024-06-01T10:00:00Z",
         "message": {"content": "refactor the module"}},
        {"type": "assistant", "timestamp": "2024-06-01T10:00:01Z", "message": {
            "model": "claude-sonnet-4-6",
            "content": [{"type": "text", "text": "Done."}],
            "usage": {"input_tokens": 20, "output_tokens": 5},
        }},
    ]
    path.write_text("\n".join(json.dumps(l) for l in lines) + "\n")


def test_show_header_includes_cwd(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cli, "_cache_dir", lambda _=None: tmp_path / "cache")

    f = tmp_path / "session.jsonl"
    _write_claude_trajectory_with_cwd(f, cwd="/home/user/myrepo")
    rec = cli.TrajRecord("cl-xyz", "claude", "2024-06-01T10:00:00Z", "refactor the module", f)
    monkeypatch.setattr(cli, "_all_records", lambda: iter([rec]))

    args = argparse.Namespace(id="cl-xyz", page=1, page_size=20, step=None, full=False, last=False)
    cli.cmd_show(args)

    out = capsys.readouterr().out
    assert "**Directory:** /home/user/myrepo" in out


def test_cmd_info_prints_json(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cli, "_cache_dir", lambda _=None: tmp_path / "cache")

    f = tmp_path / "session.jsonl"
    _write_claude_trajectory_with_cwd(f, cwd="/home/user/myrepo")
    rec = cli.TrajRecord("cl-xyz", "claude", "2024-06-01T10:00:00Z", "refactor the module", f)
    monkeypatch.setattr(cli, "_all_records", lambda: iter([rec]))

    args = argparse.Namespace(id="cl-xyz")
    cli.cmd_info(args)

    out = capsys.readouterr().out
    data = json.loads(out)
    assert data["id"] == "cl-xyz"
    assert data["agent"] == "claude"
    assert data["directory"] == "/home/user/myrepo"
    assert data["model"] == "claude-sonnet-4-6"
    assert data["timestamp"] == "2024-06-01T10:00:00Z"
    assert data["first_message"] == "refactor the module"
    # info must not include steps
    assert "steps" not in data or isinstance(data["steps"], int)


def test_cmd_info_not_found(monkeypatch, capsys):
    monkeypatch.setattr(cli, "_all_records", lambda: iter([]))

    args = argparse.Namespace(id="cl-missing")
    with pytest.raises(SystemExit):
        cli.cmd_info(args)

    out = capsys.readouterr().out
    data = json.loads(out)
    assert "error" in data


def test_main_info_command(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cli, "_cache_dir", lambda _=None: tmp_path / "cache")

    f = tmp_path / "session.jsonl"
    _write_claude_trajectory_with_cwd(f, cwd="/srv/app")
    rec = cli.TrajRecord("cl-abc", "claude", "2024-06-01T00:00:00Z", "fix it", f)
    monkeypatch.setattr(cli, "_all_records", lambda: iter([rec]))
    monkeypatch.setattr(cli.sys, "argv", ["trajectoriz-cli", "info", "cl-abc"])

    cli.main()

    out = capsys.readouterr().out
    data = json.loads(out)
    assert data["directory"] == "/srv/app"


def test_cmd_show_step_out_of_range(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cli, "_cache_dir", lambda _=None: tmp_path / "cache")

    f = tmp_path / "session.jsonl"
    _write_claude_trajectory(f)
    rec = cli.TrajRecord("cl-abc", "claude", "2024-01-01T00:00:00Z", "fix the bug", f)
    monkeypatch.setattr(cli, "_all_records", lambda: iter([rec]))

    args = argparse.Namespace(id="cl-abc", page=1, page_size=2, step=99, full=False, last=False)
    with pytest.raises(SystemExit):
        cli.cmd_show(args)

    err = capsys.readouterr().err
    assert "out of range" in err


# ── cmd_stats ────────────────────────────────────────────────────────────────


def test_cmd_stats_empty(monkeypatch, capsys):
    monkeypatch.setattr(cli, "_all_records", lambda: iter([]))
    # Also mock _local_records so that --all=False uses the mocked data
    monkeypatch.setattr(cli, "_local_records", lambda _: iter([]))

    args = argparse.Namespace(all=False)
    cli.cmd_stats(args)

    out = capsys.readouterr().out
    data = json.loads(out)
    assert data["total_trajectories"] == 0
    assert data["agents"] == {}


def test_cmd_stats_with_trajectories(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cli, "_cache_dir", lambda _=None: tmp_path / "cache")

    f1 = tmp_path / "session1.jsonl"
    _write_claude_trajectory_with_cwd(f1, cwd="/home/user/repo1")
    rec1 = cli.TrajRecord("cl-abc", "claude", "2024-06-01T00:00:00Z", "fix it", f1)

    f2 = tmp_path / "session2.jsonl"
    _write_claude_trajectory_with_cwd(f2, cwd="/home/user/repo2")
    rec2 = cli.TrajRecord("cl-def", "claude", "2024-06-02T00:00:00Z", "add feature", f2)

    monkeypatch.setattr(cli, "_all_records", lambda: iter([rec1, rec2]))

    args = argparse.Namespace(all=True)
    cli.cmd_stats(args)

    out = capsys.readouterr().out
    data = json.loads(out)
    assert data["total_trajectories"] == 2
    assert data["parsed_trajectories"] == 2
    assert data["agents"] == {"claude": 2}
    assert data["total_tool_calls"] >= 0
    assert data["total_tokens"] >= 0


def test_main_stats_command(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cli, "_cache_dir", lambda _=None: tmp_path / "cache")

    f = tmp_path / "session.jsonl"
    _write_claude_trajectory_with_cwd(f, cwd="/srv/app")
    rec = cli.TrajRecord("cl-abc", "claude", "2024-06-01T00:00:00Z", "fix it", f)
    monkeypatch.setattr(cli, "_all_records", lambda: iter([rec]))
    monkeypatch.setattr(cli, "_local_records", lambda _: iter([rec]))
    monkeypatch.setattr(cli.sys, "argv", ["trajectoriz-cli", "stats"])

    cli.main()

    out = capsys.readouterr().out
    data = json.loads(out)
    assert data["total_trajectories"] == 1
    assert data["agents"] == {"claude": 1}


# ── cmd_search: metadata-first default ───────────────────────────────────────


def _search_args(**over):
    base = dict(
        query="", page=1, page_size=50, last=False, dir=None, local=True,
        content=False, fast=False, backend=None,
    )
    base.update(over)
    return argparse.Namespace(**base)


def test_search_defaults_to_metadata_and_does_not_parse(tmp_path, monkeypatch, capsys):
    """The default path must answer from records alone — no trajectory parsing."""
    f = tmp_path / "session.jsonl"
    _write_claude_trajectory(f)
    rec = cli.TrajRecord("cl-abc", "claude", "2024-01-01T00:00:00Z", "fix the bug", f)
    monkeypatch.setattr(cli, "_local_records", lambda _cwd: [rec])

    def no_parsing(*_a, **_kw):
        raise AssertionError("the default search must not parse trajectories")

    monkeypatch.setattr(cli, "_parse_record", no_parsing)

    cli.cmd_search(_search_args(query="fix the bug"))

    out = capsys.readouterr().out
    assert "cl-abc" in out
    assert "First message" in out, "metadata search renders the first-message table"


def test_search_default_misses_step_content_and_says_so(tmp_path, monkeypatch, capsys):
    f = tmp_path / "session.jsonl"
    _write_claude_trajectory(f)
    rec = cli.TrajRecord("cl-abc", "claude", "2024-01-01T00:00:00Z", "fix the bug", f)
    monkeypatch.setattr(cli, "_local_records", lambda _cwd: [rec])

    cli.cmd_search(_search_args(query="sonnet"))  # only inside a step

    out = capsys.readouterr().out
    assert "No trajectories found" in out
    assert "--content" in out, "should point at the exhaustive search"


def test_search_with_content_flag_searches_steps(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cli, "_cache_dir", lambda _=None: tmp_path / "cache")
    f = tmp_path / "session.jsonl"
    _write_claude_trajectory(f)
    rec = cli.TrajRecord("cl-abc", "claude", "2024-01-01T00:00:00Z", "fix the bug", f)
    monkeypatch.setattr(cli, "_local_records", lambda _cwd: [rec])

    cli.cmd_search(_search_args(query="sonnet", content=True, backend="grep"))

    out = capsys.readouterr().out
    assert "cl-abc" in out
    assert "Snippet" in out, "content search renders the step/snippet table"


def test_search_still_accepts_the_old_fast_flag(tmp_path, monkeypatch, capsys):
    """--fast is now the default; the flag stays accepted for compatibility."""
    f = tmp_path / "session.jsonl"
    _write_claude_trajectory(f)
    rec = cli.TrajRecord("cl-abc", "claude", "2024-01-01T00:00:00Z", "fix the bug", f)
    monkeypatch.setattr(cli, "_local_records", lambda _cwd: [rec])

    cli.cmd_search(_search_args(query="fix the bug", fast=True))

    assert "cl-abc" in capsys.readouterr().out


def _reindex_args(**overrides):
    import argparse

    defaults = dict(dir=None, local=False)
    defaults.update(overrides)
    return argparse.Namespace(**defaults)


def test_cmd_reindex_dir_indexes_only_local_records(tmp_path, monkeypatch, capsys):
    import trajectoriz._fts as fts

    f = tmp_path / "session.jsonl"
    _write_claude_trajectory(f)
    rec = cli.TrajRecord("cl-abc", "claude", "2024-01-01T00:00:00Z", "fix the bug", f)
    monkeypatch.setattr(cli.tz, "iter_local_records", lambda cwd, skip_folders=(): [rec])
    monkeypatch.setattr(cli.tz, "iter_all_records", lambda: pytest.fail("must not index all"))
    monkeypatch.setattr(fts, "fts_db_path", lambda cache_dir=None: tmp_path / "fts.db")

    cli.cmd_reindex(_reindex_args(dir=str(tmp_path)))

    out = capsys.readouterr().out
    assert "indexed" in out
    matches = fts.search_fts([["sonnet"]], db_path=tmp_path / "fts.db")
    assert any(m[0].id == "cl-abc" for m in matches)


def test_cmd_reindex_refuses_while_another_indexing_runs(tmp_path, monkeypatch, capsys):
    import fcntl

    import trajectoriz._fts as fts

    db = tmp_path / "fts.db"
    monkeypatch.setattr(fts, "fts_db_path", lambda cache_dir=None: db)
    monkeypatch.setattr(cli.tz, "iter_local_records", lambda cwd, skip_folders=(): pytest.fail("must not scan"))

    # flock locks belong to the open file description: a second open() in this
    # process conflicts exactly like another process would.
    with open(cli._index_lock_path(db), "w") as holder:
        fcntl.flock(holder, fcntl.LOCK_EX | fcntl.LOCK_NB)
        holder.write("4242\n")
        holder.flush()
        with pytest.raises(SystemExit) as exc:
            cli.cmd_reindex(_reindex_args(dir=str(tmp_path)))

    assert exc.value.code == cli.EXIT_INDEXING_BUSY
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "already running" in captured.err and "4242" in captured.err
    assert not db.exists()


def test_cmd_reindex_runs_again_once_the_other_indexing_ended(tmp_path, monkeypatch, capsys):
    import trajectoriz._fts as fts

    db = tmp_path / "fts.db"
    monkeypatch.setattr(fts, "fts_db_path", lambda cache_dir=None: db)
    monkeypatch.setattr(cli.tz, "iter_local_records", lambda cwd, skip_folders=(): [])

    cli.cmd_reindex(_reindex_args(dir=str(tmp_path)))
    cli.cmd_reindex(_reindex_args(dir=str(tmp_path)))  # lock released by the first

    assert capsys.readouterr().out.count("indexed") == 2


def test_cmd_reindex_help_registered(monkeypatch, capsys):
    monkeypatch.setattr(cli.sys, "argv", ["trajectoriz-cli", "reindex", "--help"])
    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert exc.value.code == 0
    out = capsys.readouterr().out
    assert "--local" in out and "--dir" in out



def _list(monkeypatch, capsys, records, **kw):
    monkeypatch.setattr(cli, "_all_records", lambda: iter(records))
    args = argparse.Namespace(dir=None, all=True, since=None, date=None, page=1,
                              page_size=50, last=False)
    for k, v in kw.items():
        setattr(args, k, v)
    cli.cmd_list(args)
    return capsys.readouterr().out


def test_list_hides_agent_probe_sessions_without_user_message(monkeypatch, capsys):
    from trajectoriz import TrajectoryRecord

    records = [
        TrajectoryRecord("ap-empty", "agent_probe", "2026-08-16T20:13:18", "", {}),
        TrajectoryRecord("ap-full", "agent_probe", "2026-08-16T20:14:00", "do it", {}),
        TrajectoryRecord("cl-empty", "claude", "2026-08-16T20:15:00", "", {}),
    ]
    out = _list(monkeypatch, capsys, records)
    assert "ap-full" in out and "cl-empty" in out
    assert "ap-empty" not in out


def test_list_prefers_session_summary(monkeypatch, capsys):
    from trajectoriz import TrajectoryRecord

    records = [
        TrajectoryRecord("cl-summary", "claude", "2026-11-14T05:38:23",
                         "original task", {}, "Fix parser support"),
        TrajectoryRecord("cx-prompt", "codex", "2026-11-14T05:39:00",
                         "Fix the CLI", {}),
    ]
    out = _list(monkeypatch, capsys, records)
    assert "Fix parser support" in out
    assert "original task" not in out
    assert "Fix the CLI" in out
    assert "| Summary |" in out


def test_list_extracts_claude_summary_not_compaction(monkeypatch, capsys, tmp_path):
    path = tmp_path / "session.jsonl"
    path.write_text(
        json.dumps({"type": "user", "isCompactSummary": True,
                    "message": {"content": "old compacted context"}}) + "\n"
        + json.dumps({"type": "system", "subtype": "away_summary",
                      "content": "Fixed the parser. Next, run the full suite. "
                                 "(disable recaps in /config)"}) + "\n"
    )
    records = [cli.TrajRecord("cl-summary", "claude", "2026-11-14T05:38:23",
                              "original task", path)]

    out = _list(monkeypatch, capsys, records)
    assert "Fixed the parser. Next, run the full suite." in out
    assert "old compacted context" not in out
    assert "original task" not in out


def test_list_uses_claude_title_without_recap(monkeypatch, capsys, tmp_path):
    path = tmp_path / "session.jsonl"
    path.write_text(json.dumps({"type": "ai-title", "aiTitle": "Fix parser support"}) + "\n")
    records = [cli.TrajRecord("cl-title", "claude", "2026-11-14T05:38:23",
                              "original task", path)]

    out = _list(monkeypatch, capsys, records)
    assert "Fix parser support" in out
    assert "original task" not in out


def test_list_uses_codex_thread_name(monkeypatch, capsys, tmp_path):
    codex_home = tmp_path / ".codex"
    rollout = (codex_home / "sessions/2026/11/14/"
               "rollout-2026-11-14T00-00-00-01a1d873-f94e-7a50-b9cd-152af1c2efbd.jsonl")
    rollout.parent.mkdir(parents=True)
    (codex_home / "session_index.jsonl").write_text(
        json.dumps({"id": "01a1d873-f94e-7a50-b9cd-152af1c2efbd",
                    "thread_name": "Fix parser support"}) + "\n"
    )
    monkeypatch.setattr(cli.tz, "_memo", lambda path, kind, compute: compute())
    record = cli.TrajRecord("cx-summary", "codex", "2026-11-14T05:39:00",
                            "original task", rollout)

    out = _list(monkeypatch, capsys, [record])
    assert "Fix parser support" in out
    assert "original task" not in out


def test_codex_name_falls_back_to_state_db(tmp_path):
    import sqlite3
    import trajectoriz as tz

    codex_home = tmp_path / ".codex"
    rollout = (codex_home / "sessions/2026/11/14/"
               "rollout-2026-11-14T00-00-00-01a1d873-f94e-7a50-b9cd-152af1c2efbd.jsonl")
    rollout.parent.mkdir(parents=True)
    conn = sqlite3.connect(codex_home / "state_5.sqlite")
    conn.execute("CREATE TABLE threads (id TEXT, name TEXT)")
    conn.execute("INSERT INTO threads VALUES "
                 "('01a1d873-f94e-7a50-b9cd-152af1c2efbd', 'Name from state DB')")
    conn.commit()
    conn.close()

    assert tz._codex_session_summary(rollout) == "Name from state DB"


def test_list_ignores_codex_compaction(monkeypatch, capsys, tmp_path):
    path = tmp_path / "rollout.jsonl"
    path.write_text(json.dumps({"type": "compacted", "payload": {
        "message": "old compacted context"}}) + "\n")
    record = cli.TrajRecord("cx-ordinary", "codex", "2026-11-14T05:39:00",
                            "original task", path)
    monkeypatch.setattr(cli.tz, "_scan_codex_name", lambda path: "")

    out = _list(monkeypatch, capsys, [record])
    assert "original task" in out
    assert "old compacted context" not in out


def test_list_filters_exact_noisy_test_prompt(monkeypatch, capsys):
    from trajectoriz import TrajectoryRecord

    records = [
        TrajectoryRecord("cl-noise", "claude", "2026-11-14T05:38:23", "Reply with exactly: ok", {}),
        TrajectoryRecord("cl-real", "claude", "2026-11-14T05:39:00", "Fix the CLI", {}),
        TrajectoryRecord("ap-noise", "agent_probe", "2026-11-14T05:40:00", "  reply with exactly: OK\n", {}),
    ]
    out = _list(monkeypatch, capsys, records)
    assert "cl-real" in out
    assert "cl-noise" not in out and "ap-noise" not in out


def test_noisy_test_filter_keeps_real_tasks_quoting_the_prompt():
    import trajectoriz as tz

    quoted = tz.TrajectoryRecord(
        "cl-quoted", "claude", "2026-11-14T05:39:00",
        'Filter smoke tests whose prompt is "Reply with exactly: ok"', {},
    )
    assert not tz.is_noisy_test_record(quoted)


def test_noisy_test_filter_only_hides_from_discovery(monkeypatch):
    import trajectoriz as tz

    noise = tz.TrajectoryRecord("cl-noise", "claude", "", "Reply with exactly: ok", {})
    real = tz.TrajectoryRecord("cl-real", "claude", "", "Fix the CLI", {})
    assert [r.id for r in tz.iter_visible_records([noise, real])] == ["cl-real"]

    # Raw records remain available for explicit show/info and deletion.
    monkeypatch.setattr(tz, "iter_all_records", lambda: iter([noise, real]))
    assert cli._find_record("cl-noise") is noise
    assert cli._find_record("cl-real") is real


def test_reindex_removes_previously_indexed_noisy_test_prompt(tmp_path, monkeypatch):
    from trajectoriz._fts import build_index

    f = tmp_path / "session.jsonl"
    _write_claude_trajectory(f)
    noise = cli.TrajRecord(
        "cl-noise", "claude", "2024-01-01T00:00:00Z", "Reply with exactly: ok", f,
    )
    db = tmp_path / "fts.db"
    # Seed the state left by a version without the noise filter, then reindex.
    monkeypatch.setattr(cli.tz, "is_noisy_test_record", lambda _record: False)
    build_index([noise], db_path=db)
    monkeypatch.undo()
    import sqlite3
    conn = sqlite3.connect(db)
    assert conn.execute("SELECT count(*) FROM records").fetchone()[0] == 1
    conn.close()
    build_index([noise], db_path=db, force=True)
    conn = sqlite3.connect(db)
    assert conn.execute("SELECT count(*) FROM records").fetchone()[0] == 0
    assert conn.execute("SELECT count(*) FROM steps_fts").fetchone()[0] == 0
    conn.close()


def test_grep_and_stale_sqlite_search_hide_noisy_test_prompt(tmp_path):
    import trajectoriz as tz
    from trajectoriz._fts import search_fts
    from trajectoriz._search import GrepBackend

    noise = tz.TrajectoryRecord("cl-noise", "claude", "", "Reply with exactly: ok", None)
    real = tz.TrajectoryRecord("cl-real", "claude", "", "Fix the CLI", None)
    assert GrepBackend().search([noise, real], [["reply"]]) == []

    import sqlite3
    db = tmp_path / "stale-fts.db"
    conn = sqlite3.connect(db)
    conn.executescript("""
        CREATE TABLE records (traj_id TEXT PRIMARY KEY, agent TEXT, timestamp TEXT,
                              first_msg TEXT, source_json TEXT, source_mtime REAL);
        CREATE VIRTUAL TABLE steps_fts USING fts5(
            content, traj_id UNINDEXED, step_id UNINDEXED, tokenize='unicode61');
        INSERT INTO records VALUES ('cl-noise', 'claude', '', 'Reply with exactly: ok', '{}', 0);
        INSERT INTO steps_fts VALUES ('Reply with exactly: ok', 'cl-noise', 1);
    """)
    conn.commit()
    conn.close()
    assert search_fts([["reply"]], db_path=db) == []


def test_list_dates_epoch_timestamps(monkeypatch, capsys):
    import datetime

    from trajectoriz import TrajectoryRecord

    epoch_ms = 1772000000000
    day = datetime.datetime.fromtimestamp(epoch_ms / 1000).strftime("%Y-%m-%d")
    records = [
        TrajectoryRecord("oc-epoch", "opencode", str(epoch_ms), "hi", {}),
        TrajectoryRecord("cl-old", "claude", "2020-01-01T00:00:00Z", "old", {}),
    ]
    out = _list(monkeypatch, capsys, records, date=day)
    assert "oc-epoch" in out and day in out and "cl-old" not in out
    out = _list(monkeypatch, capsys, records, since="2021-01-01")
    assert "oc-epoch" in out and "cl-old" not in out
