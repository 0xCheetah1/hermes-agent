"""Checks for workflow drafts must traverse the normal terminal guard path."""

from __future__ import annotations

import json

import pytest

from tools import skill_drafts, terminal_tool


def test_verify_uses_terminal_handler_and_runtime_identity(monkeypatch):
    draft = skill_drafts.save_candidate("approval-routed-check", "# Procedure", check="true")
    calls = []

    def fake_handler(args, **kwargs):
        calls.append((args, kwargs))
        return json.dumps({"output": "observed", "exit_code": 0, "error": None})

    monkeypatch.setattr(terminal_tool, "_handle_terminal", fake_handler)
    result = skill_drafts.verify_and_record(
        draft["draft_id"], "runtime-task", session_id="session-9")
    assert result["_last_check_passed"] is True
    assert calls == [({"command": "true", "timeout": 120, "workdir": None},
                      {"task_id": "runtime-task", "session_id": "session-9"})]


def test_approval_blocked_check_records_no_failure_or_success(monkeypatch):
    draft = skill_drafts.save_candidate("approval-blocked-check", "# Procedure", check="dangerous-command")

    def blocked_handler(_args, **_kwargs):
        return json.dumps({"output": "terminal approval required", "exit_code": None,
                           "error": "approval_required"})

    monkeypatch.setattr(terminal_tool, "_handle_terminal", blocked_handler)
    with pytest.raises(skill_drafts.DraftCheckNotExecuted):
        skill_drafts.verify_and_record(draft["draft_id"], "runtime-task")
    fresh = skill_drafts.get_draft(draft["draft_id"])
    assert fresh is not None
    assert skill_drafts.inspect(fresh)["successes"] == 0
    assert skill_drafts.inspect(fresh)["failures"] == []
