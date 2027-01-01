# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- `secrets --matcher`: the scan asks [hushproxy](https://github.com/monperrus/hushproxy)'s matcher which secrets
  each file holds, so it can run where the keyring is out of reach, in a sandbox. It also finds encoded forms
  (base64, URL, hex, JSON).

### Fixed

- `show`, `info` and the other commands that take an ID also find a session that only the index knows, such as
  one from `folders` when a sandbox hides `~/.config/trajectoriz.yaml`. `search` printed IDs they then refused.
- The sessions in `$CLAUDE_CONFIG_DIR` are listed along with those in `~/.claude`.
- `secrets`: the context of a leak no longer shows another secret that stands next to it.
- Parsing a Claude session keeps only the fields it reads: 280 MiB instead of 667 for a 205 MB session.
- Reading a session with a huge line no longer takes gigabytes of memory (2.1 GiB for a 203 MB tool
  output): a line over 40 MiB is skipped, the rest of the session is read.
- `secrets`: a secret cut from a tool output before it was sent is no longer a leak when the log is
  a mirrored copy: the sent conversation is also looked for in `~/.local/share/agent_probe/` and
  `~/.local/state/trajectoriz/sent-messages/<host>/`.
- `secrets`: a sent conversation that was compacted, or lacks tool results the log has, no longer
  hides a leak.
- `refresh` and `reindex` no longer read the whole FTS index once per changed
  trajectory: its rows are deleted by rowid, found in the new `step_ranges` table
  (filled once, on the first indexing with this version).
- Searches no longer fail with "database is locked" while `refresh` or `reindex`
  writes the FTS index: the index runs in SQLite's WAL mode, and indexing commits
  every 200 trajectories, so another writer waits for one batch, not a whole pass.

### Added

- `_fts.search_sessions`: the sessions that match, newest first, reading the text of the requested
  window only. `commit`, in 84,000 steps, no longer takes 1.8 GB of memory.
- `reindex --purge ID...` erases sessions' old text from the FTS index file and the
  parse cache, for a session that held a leaked secret. FTS5's `secure-delete` option,
  far too slow on a big index, is switched off when found on.
- `memory_exclude` in `~/.config/trajectoriz.yaml` lists extra folders that the memory
  mount and `reindex --dir`/`--local` skip without walking them; the global `reindex`,
  `refresh` and `search` still cover them.
- `trajectoriz-cli reindex` and `refresh` refuse to start, with exit code 75,
  while another indexing is running, so concurrent agent sessions no longer
  pile up indexers that saturate the CPU.
- `trajectoriz-cli show` without an ID shows the most recent trajectory of the
  current directory, so `show --last` reaches the end of the latest session
  without a prior `list`.
- `trajectoriz-cli list` displays native session recaps/titles: Claude Code's
  `away_summary` or title and Codex's thread name, falling back to the first
  user message. Compaction checkpoints are not treated as session summaries.
- `trajectoriz-cli secrets --since/--until/--date YYYY-MM-DD` restricts the scan
  to trajectories of that period (epoch timestamps and timestamp-less journals
  are dated too).
- `trajectoriz-cli reindex` incrementally updates the SQLite FTS index without
  touching recoll, with `--local` / `--dir PATH` to scope the rebuild to one
  folder — fast enough to run at agent startup.

- Public source-agnostic record parsing API via `TrajectoryRecord`, `iter_records()`,
  `iter_all_records()`, `iter_local_records()`, and `parse_record()`.
- `trajectoriz.atif` module translating parsed trajectories (Claude Code, Codex,
  Copilot, agentknit, or any `parse_record()` result) to ATIF v1.7.
- `trajectoriz-cli memory` mounts a read-only FUSE filesystem exposing each local
  trajectory as an ATIF v1.7 JSON file (`trajectoriz[fuse]` extra), with
  `--unmount` to recover a mountpoint whose daemon died.
- `trajectoriz-cli secrets` reports OS keyring secrets that appear in cleartext in
  local trajectories: every keyring value is searched verbatim (no entropy or
  pattern heuristics) across trajectory files, the agentknit `*_messages.json`
  request payloads and the SQLite session stores. Each finding names the model
  endpoint the conversation was sent to, and is reported by keyring label plus
  SHA-256 fingerprint with redacted context — the value itself is never printed.
  The command exits 1 on any hit.
- `agent_probe_sidecar()` locates the `*_messages.json` payload agentknit writes
  beside a journal, and `parse_agent_probe_trajectory` reads the model, session id
  and endpoint from it (`ParsedTrajectory.extra_agent["endpoint"]`).

### Changed

- Listings, metadata/content search, statistics and other trajectory discovery now hide
  known automated test artefacts whose complete first message is `Reply with exactly:
  ok` (surrounding whitespace and letter case ignored). Exact matching preserves real
  tasks that quote the prompt; explicit `show`/`info` by ID and deletion still work.
  Stale SQLite and recoll indexes are filtered at query time, and reindexing removes
  previously indexed artefacts.
- **`search` now searches first messages, IDs and agents by default** instead of the
  full content of every step; pass `--content` (or `--grep`) for the exhaustive
  search. Locating a session no longer parses trajectories. `--fast` is still
  accepted and is now a no-op.
- The memory filesystem serves a `README.md` explaining the directory, the ATIF
  payload shape and how to locate a session with `search` instead of grepping.
- Store scans are much faster: the per-file probes (format, working directory,
  first user message) are memoized on disk and invalidated by mtime, and a
  project's scan no longer reads first messages for files it filters out.
  Scanning a machine with ~12k trajectory files went from ~9.5s to ~0.5s,
  speeding up `list`, `blame`, `search --local` and the memory filesystem.

### Fixed

- The `memory` mount rescans the trajectory stores at most 10% of the time: a listing
  stays fresh at least 9 scan lengths. Polled every second (file managers, the GNOME
  volume monitor), a mount used to rescan back to back at half a core or more.
- `get_cwd_from_trajectory` reads Codex CLI's working directory from
  `session_meta.payload.cwd`; it returned "" for every Codex rollout, so
  `--cwd` filters and extra-folder scans skipped Codex sessions. Cached cwd
  probes are invalidated.
- Claude Code sessions that open with a local slash-command transcript such as
  `/clear` now use the next substantive user prompt in lists and metadata search;
  command-only sessions have an empty first message. Cached probes are invalidated.
- agent_probe journals without a user message (most of them: sessions that only
  hold `session_start`/`session_end`) had an empty timestamp, so they sorted last
  and were dropped by `list --since/--date`. They are now dated by their first
  event; the cached probe result is invalidated once.
- `list --since/--date`, and the dates shown and sorted on by `list`, `search`,
  `blame` and `secrets`, now handle epoch timestamps (opencode, codex_db) and
  date timestamp-less records by file mtime, via the new
  `normalize_timestamp()`, `record_datetime()` and `record_date()` helpers.
- `list` hides agent_probe sessions without a user message (empty sessions).
- **The memory filesystem could deadlock the whole machine.** Store scans walked
  into FUSE mounts — `~/.local/share/agent_probe` is often a symlink into a repo,
  and that repo can hold a memory mount — so a daemon scanning its stores from
  inside a request waited on a reply it was itself supposed to send. The kernel
  holds the mount's inode lock for the duration, so every process that then
  touched the directory (git, pytest, ripgrep, a language server, the agent's own
  file tools) ended up in uninterruptible `D` state, unkillable even by SIGKILL.
  Three changes: store walks skip FUSE mountpoints (read from `/proc/self/mountinfo`,
  never by stat'ing a mountpoint that may hang) and the daemon's own mountpoint;
  the scan runs off the request path with a deadline, so no handler can block
  indefinitely; and `memory --unmount` now aborts a wedged FUSE connection, which
  is the only thing that releases processes already stuck on it.
- `ls -l`, `find` and git no longer render every trajectory in a mount just to
  learn its size: the ATIF payload size is memoized on disk with the other
  per-file probes. Stat'ing a 108-file mount went from 1.9s to 0.1s.
- **agent_probe sessions were being missed**: the store was walked at a fixed
  depth (`*/*/*.jsonl`), which skipped the 499 sessions filed one level up or in
  the store root, including every agentknit run. The walk is now recursive.
- agentknit's second-generation journal (`turn_start` / `message` / `tool_start` /
  `tool_end`) is parsed instead of yielding an empty trajectory, so its steps,
  tool calls, first user message and model are all available.
- The on-disk parse cache is keyed by a parser revision. A trajectory file does
  not change when a parser learns to read more of it, so stale entries used to
  keep serving the older, poorer parse indefinitely.
- The memory filesystem no longer rescans every trajectory store on each
  `getattr`, `open` and `read`: a listing is shared between operations and each
  file's ATIF payload is rendered once per open. Browsing a mount went from
  minutes to milliseconds.

## [0.1.0] - 2025-05-31

### Added

- Initial release.
- Functions to locate trajectory files for Claude Code, Codex CLI, pi coding agent, Cursor, and Copilot CLI.
