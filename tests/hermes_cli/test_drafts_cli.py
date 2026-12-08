"""Operator-only confirmation for workflows without objective checks."""

from __future__ import annotations

from types import SimpleNamespace

from hermes_cli import drafts as drafts_cli
from tools import skill_drafts


def test_confirm_refuses_noninteractive_model_invocation(monkeypatch):
    draft = skill_drafts.save_candidate("manual-confirm", "# Procedure", check="")
    monkeypatch.setattr(drafts_cli.sys.stdin, "isatty", lambda: False)
    args = SimpleNamespace(name="manual-confirm", task="task-1", detail="operator verified")
    result = drafts_cli._cmd_confirm(args)
    assert result != 0
    fresh = skill_drafts.get_draft(draft["draft_id"])
    assert fresh is not None
    assert skill_drafts.inspect(fresh)["successes"] == 0


def test_confirm_records_only_after_interactive_yes(monkeypatch):
    draft = skill_drafts.save_candidate("manual-confirm", "# Procedure", check="")
    monkeypatch.setattr(drafts_cli.sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr("builtins.input", lambda _prompt: "YES")
    args = SimpleNamespace(name="manual-confirm", task="task-2", detail="operator verified")
    assert drafts_cli._cmd_confirm(args) == 0
    fresh = skill_drafts.get_draft(draft["draft_id"])
    assert fresh is not None
    assert skill_drafts.distinct_successes(fresh) == ["task-2"]
