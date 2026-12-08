"""The agent-facing workflow-evidence tool uses runtime task IDs."""

from __future__ import annotations

import json

import model_tools
import pytest
from tools import skill_drafts
from tools import terminal_tool
from tools.registry import registry


@pytest.fixture(autouse=True)
def _allow_safe_test_checks(monkeypatch):
    monkeypatch.setattr(terminal_tool, "_handle_terminal", lambda _args, **_kw:
                        json.dumps({"output": "test-pass", "exit_code": 0, "error": None}))


def test_skill_draft_verify_records_runtime_task_id():
    draft = skill_drafts.save_candidate(
        "runtime-evidence", "# procedure", task_id="candidate", check="true")
    entry = registry.get_entry("skill_draft")
    assert entry is not None
    result = json.loads(entry.handler({"action": "verify", "draft_id": draft["draft_id"]},
                                      task_id="runtime-task-42", session_id="session-7"))
    assert result["success"] is True
    assert result["passed"] is True
    assert result["draft"]["success_tasks"] == ["runtime-task-42"]
    fresh = skill_drafts.get_draft(draft["draft_id"])
    assert fresh is not None
    assert skill_drafts.inspect(fresh)["successes"] == 1


def test_normal_tool_dispatch_supplies_runtime_task_id():
    draft = skill_drafts.save_candidate("normal-dispatch", "# Procedure", check="true")
    result = model_tools.handle_function_call(
        "skill_draft", {"action": "verify", "draft_id": draft["draft_id"]},
        task_id="dispatcher-task-7", skip_pre_tool_call_hook=True,
        skip_tool_request_middleware=True, skip_tool_execution_middleware=True)
    parsed = json.loads(result)
    assert parsed["passed"] is True
    assert parsed["draft"]["success_tasks"] == ["dispatcher-task-7"]


def test_skill_draft_failure_records_runtime_task_and_first_mismatch():
    entry = registry.get_entry("skill_draft")
    assert entry is not None
    result = json.loads(entry.handler({
        "action": "failure", "name": "known-skill", "detail": "step failed",
        "first_mismatch": "expected 200, received 403"},
        task_id="runtime-task-43", session_id="session-8"))
    assert result["success"] is True
    failure = skill_drafts.failures_for("known-skill")[-1]
    assert failure["task_id"] == "runtime-task-43"
    assert failure["first_mismatch"] == "expected 200, received 403"
