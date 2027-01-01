"""Keep the sessions of whoever runs the tests out of them."""

import pytest


@pytest.fixture(autouse=True)
def _no_ambient_claude_store(monkeypatch):
    # Claude Code sets it for its own commands: a test that replaces HOME would still scan the real store.
    monkeypatch.delenv("CLAUDE_CONFIG_DIR", raising=False)
