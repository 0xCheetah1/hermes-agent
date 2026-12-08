"""Workflow learning gate: provisional drafts and the four-success promotion rule.

Cases the operator asked to see verified:

1. a draft survives a restart and can be retrieved,
2. repeated attempts on one task count once,
3. three successes cannot promote,
4. the fourth distinct task can,
5. a material revision starts a fresh count,
6. a failed skill can produce a draft revision without overwriting the existing skill.

Plus the two invariants behind them: the model's own "it worked" is not evidence, and the
background-review create path saves a draft instead of writing a skill until eligible.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from tools import skill_drafts
from tools import terminal_tool
from tools.skill_provenance import set_current_write_origin, reset_current_write_origin, BACKGROUND_REVIEW

REPO = Path(__file__).resolve().parents[2]
NAME = "draft-gate-workflow"
CONTENT = """---
name: draft-gate-workflow
description: Use when verifying the draft promotion gate. Writes a marker.
---
# Draft gate workflow
1. Write a marker file.
2. Assert it exists.
"""


@pytest.fixture(autouse=True)
def _run_completion_checks_in_isolated_test_process(monkeypatch):
    """Keep evidence semantics hermetic; terminal approval routing is tested separately."""
    def run_isolated(args, **_kwargs):
        proc = subprocess.run(args["command"], shell=True, cwd=args.get("workdir"),
                              capture_output=True, text=True, timeout=args.get("timeout", 120))
        return json.dumps({"output": (proc.stdout or "") + (proc.stderr or ""),
                           "exit_code": proc.returncode, "error": None})

    monkeypatch.setattr(terminal_tool, "_handle_terminal", run_isolated)


def _make_draft(content=CONTENT, steps="1. write marker\n2. assert", check="true",
                prerequisites="nothing", task_id="task-1"):
    return skill_drafts.save_candidate(NAME, content, task_id=task_id,
                                       prerequisites=prerequisites, steps=steps, check=check)


def _add_successes(draft, tasks, kind="check"):
    for task in tasks:
        draft = skill_drafts.record_success(draft["draft_id"], task, kind=kind, detail="check ran")
    return draft


# --- 1. persistence -------------------------------------------------------


def test_draft_survives_restart_and_is_retrievable():
    _make_draft()
    code = (
        "import json\n"
        "from tools import skill_drafts\n"
        "d = skill_drafts.load_for_task(%r)\n"
        "print(json.dumps(skill_drafts.inspect(d) if d else None))\n" % NAME
    )
    proc = subprocess.run([sys.executable, "-c", code], cwd=REPO, capture_output=True,
                          text=True, env={**os.environ})
    assert proc.returncode == 0, proc.stderr
    info = json.loads(proc.stdout.strip().splitlines()[-1])
    assert info is not None, "draft did not survive a fresh process"
    assert info["name"] == NAME
    assert info["state"] == "provisional"
    assert info["successes"] == 0


def test_draft_is_stored_outside_the_skill_directory():
    draft = _make_draft()
    path = Path(skill_drafts._entry_path(NAME, draft["material_hash"]))
    assert path.exists()
    assert path.parent.name == skill_drafts.DRAFTS_DIRNAME
    assert not (path.parent.parent / NAME).exists(), "draft leaked into the skill tree"


# --- 2. dedupe ------------------------------------------------------------


def test_repeated_attempts_on_one_task_count_once():
    draft = _make_draft(task_id="task-1")
    draft = skill_drafts.save_candidate(NAME, CONTENT, task_id="task-1",
                                        prerequisites="nothing", steps="1. write marker\n2. assert",
                                        check="true")
    assert len(draft["candidates"]) == 1, "same task recorded twice as a candidate"
    _add_successes(draft, ["task-1", "task-1", "task-1"])
    fresh = skill_drafts.load_for_task(NAME)
    assert skill_drafts.distinct_successes(fresh) == ["task-1"]
    assert skill_drafts.is_eligible(fresh) is False


def test_model_assertion_is_not_evidence():
    draft = _make_draft()
    with pytest.raises(ValueError):
        skill_drafts.record_success(draft["draft_id"], "task-1", kind="asserted")
    with pytest.raises(ValueError):
        skill_drafts.record_success(draft["draft_id"], "", kind="check")


# --- 3/4. threshold -------------------------------------------------------


def test_three_successes_do_not_promote():
    draft = _make_draft()
    _add_successes(draft, ["task-1", "task-2", "task-3"])
    fresh = skill_drafts.load_for_task(NAME)
    assert skill_drafts.inspect(fresh)["successes"] == 3
    assert skill_drafts.is_eligible(fresh) is False


def test_fourth_distinct_task_promotes():
    draft = _make_draft()
    _add_successes(draft, ["task-1", "task-2", "task-3"])
    draft = _add_successes(skill_drafts.load_for_task(NAME), ["task-4"])
    fresh = skill_drafts.load_for_task(NAME)
    info = skill_drafts.inspect(fresh)
    assert info["successes"] == 4
    assert info["eligible"] is True
    assert draft["draft_id"] == fresh["draft_id"]


def test_user_confirmation_counts_when_no_objective_check_exists():
    draft = _make_draft(check="")
    _add_successes(draft, ["t1", "t2", "t3"], kind="user_confirmed")
    _add_successes(skill_drafts.load_for_task(NAME), ["t4"], kind="user_confirmed")
    assert skill_drafts.is_eligible(skill_drafts.load_for_task(NAME)) is True


# --- 5. material revision -------------------------------------------------


def test_material_revision_starts_a_fresh_count():
    draft = _make_draft()
    _add_successes(draft, ["task-1", "task-2", "task-3"])
    assert skill_drafts.is_eligible(skill_drafts.load_for_task(NAME)) is False

    revised = skill_drafts.save_candidate(NAME, CONTENT, task_id="task-4",
                                          prerequisites="nothing",
                                          steps="1. write marker\n2. assert\n3. cleanup",
                                          check="true")
    assert revised["revision"] == draft["revision"] + 1
    assert revised["draft_id"] != draft["draft_id"]
    assert skill_drafts.inspect(revised)["successes"] == 0
    assert skill_drafts.is_eligible(revised) is False

    # The earlier revision keeps its own evidence and stays inspectable.
    old = skill_drafts.get_draft(draft["draft_id"])
    assert skill_drafts.inspect(old)["successes"] == 3
    assert skill_drafts.inspect(old)["revision"] == draft["revision"]


# --- 6. failed skill -> linked revision -----------------------------------


def _write_skill(name: str, body: str) -> Path:
    root = skill_drafts._skills_root() / name
    root.mkdir(parents=True, exist_ok=True)
    path = root / "SKILL.md"
    path.write_text(body, encoding="utf-8")
    return path


def test_failed_skill_yields_linked_revision_without_overwrite():
    original = "---\nname: failing-skill\ndescription: Use when testing. Old steps.\n---\n# Old\n1. broken step\n"
    path = _write_skill("failing-skill", original)

    skill_drafts.record_skill_failure("failing-skill", "task-9", "step 2 returned 403",
                                      first_mismatch="403 Forbidden")
    assert skill_drafts.review_flags()["failing-skill"]["failures"] == 1
    assert skill_drafts.failures_for("failing-skill")[0]["first_mismatch"] == "403 Forbidden"

    revision = skill_drafts.create_revision_from_failure(
        "failing-skill", original.replace("1. broken step", "1. fixed step"),
        task_id="task-9", steps="1. fixed step", check="", detail="step 2 returned 403")

    assert path.read_text(encoding="utf-8") == original, "the existing skill was overwritten"
    assert revision["parent_skill"] == "failing-skill"
    assert skill_drafts.inspect(revision)["state"] == "provisional"
    assert skill_drafts.inspect(revision)["successes"] == 0
    assert skill_drafts.review_flags()["failing-skill"]["failures"] == 1, "flag lost on revision"


def test_working_alternative_is_credited_only_when_its_check_passes(tmp_path):
    marker = tmp_path / "alternative-ok"
    revision = skill_drafts.create_revision_from_failure(
        "failing-skill", CONTENT, task_id="task-10", check=f"test -f {marker}",
        detail="alternative workflow")
    info = skill_drafts.inspect(revision)
    assert info["successes"] == 0
    assert info["promotion_blocked"] is True

    marker.write_text("ok", encoding="utf-8")
    verified = skill_drafts.verify_and_record(revision["draft_id"], "task-10")
    assert skill_drafts.inspect(verified)["successes"] == 1
    assert skill_drafts.inspect(verified)["promotion_blocked"] is True


# --- gate wiring ----------------------------------------------------------


def test_background_create_is_drafted_not_written():
    from tools.skill_manager_guards import _promotion_evidence_guard

    token = set_current_write_origin(BACKGROUND_REVIEW)
    try:
        refusal = _promotion_evidence_guard("create", "gated-skill", content=CONTENT,
                                            task_id="task-1", session_id="s1")
    finally:
        reset_current_write_origin(token)
    assert refusal is not None and refusal["success"] is False
    assert refusal["_draft_id"]
    assert refusal["_successes"] == 0 and refusal["_required"] == 4
    assert not (skill_drafts._skills_root() / "gated-skill").exists()

    # Promote the draft to eligible, then the same create passes the gate.
    draft = skill_drafts.load_for_task("gated-skill")
    _add_successes(draft, ["t1", "t2", "t3", "t4"])
    token = set_current_write_origin(BACKGROUND_REVIEW)
    try:
        assert _promotion_evidence_guard("create", "gated-skill", content=CONTENT) is None
    finally:
        reset_current_write_origin(token)


def test_foreground_create_and_existing_skill_patch_are_not_gated():
    from tools.skill_manager_guards import _promotion_evidence_guard

    assert _promotion_evidence_guard("create", "user-skill", content=CONTENT) is None
    token = set_current_write_origin(BACKGROUND_REVIEW)
    try:
        assert _promotion_evidence_guard("patch", "some-existing-skill",
                                         content=CONTENT) is None
    finally:
        reset_current_write_origin(token)


def test_verify_runs_the_check_and_records_the_observed_result(tmp_path):
    marker = tmp_path / "marker"
    command = f"test -f {marker} && cat {marker}"
    draft = _make_draft(check=command)
    failed = skill_drafts.verify_and_record(draft["draft_id"], "task-1")
    assert skill_drafts.distinct_successes(failed) == [], "a failing check counted as success"
    assert failed["failures"][0]["task_id"] == "task-1"

    marker.write_text("ok", encoding="utf-8")
    passed = skill_drafts.verify_and_record(draft["draft_id"], "task-1")
    assert skill_drafts.distinct_successes(passed) == ["task-1"]
    assert passed["successes"][0]["kind"] == "check"
    assert "ok" in passed["successes"][0]["evidence"]


# --- draft failure semantics (failure keeps credit, blocks promotion) ------


def _failing_then_passing(tmp_path):
    marker = tmp_path / "ok"
    return f"test -f {marker}", marker


def test_draft_failure_keeps_prior_successes_and_blocks_promotion(tmp_path):
    command, marker = _failing_then_passing(tmp_path)
    draft = _make_draft(check=command)
    marker.write_text("ok", encoding="utf-8")
    _add_successes(draft, ["t1", "t2", "t3", "t4"])
    marker.unlink()

    failed = skill_drafts.verify_and_record(draft["draft_id"], "t5")
    info = skill_drafts.inspect(failed)
    assert info["successes"] == 4, "a failed task erased earlier verified successes"
    assert [f["task_id"] for f in info["failures"]] == ["t5"]
    assert info["promotion_blocked"] is True
    assert info["eligible"] is False, "a failed draft promoted on a complete count"


def test_failed_task_earns_zero_credit_but_its_retry_counts_once(tmp_path):
    command, marker = _failing_then_passing(tmp_path)
    draft = _make_draft(check=command)

    skill_drafts.verify_and_record(draft["draft_id"], "t1")  # fails: marker absent
    marker.write_text("ok", encoding="utf-8")
    skill_drafts.verify_and_record(draft["draft_id"], "t1")  # retry succeeds
    skill_drafts.verify_and_record(draft["draft_id"], "t1")  # repeated retry

    info = skill_drafts.inspect(skill_drafts.load_for_task(NAME))
    assert info["successes"] == 1, "one task must contribute exactly one success"
    assert info["success_tasks"] == ["t1"]
    assert info["failures"], "the failed attempt must stay on record"


def test_out_of_scope_failure_is_recorded_without_blocking(tmp_path):
    command, _ = _failing_then_passing(tmp_path)
    draft = _make_draft(check=command)
    marked = skill_drafts.verify_and_record(draft["draft_id"], "t0", out_of_scope=True)
    assert skill_drafts.inspect(marked)["out_of_scope_failures"] == 1
    assert skill_drafts.inspect(marked)["promotion_blocked"] is False
    assert skill_drafts.inspect(marked)["failures"][0]["out_of_scope"] is True


def test_explaining_the_failure_unblocks_promotion(tmp_path):
    command, _ = _failing_then_passing(tmp_path)
    draft = _make_draft(check=command)
    _add_successes(draft, ["t1", "t2", "t3"])
    skill_drafts.verify_and_record(draft["draft_id"], "t4")
    assert skill_drafts.is_eligible(skill_drafts.load_for_task(NAME)) is False

    with pytest.raises(ValueError):
        skill_drafts.explain_failure(draft["draft_id"], "t4", "   ")

    explained = skill_drafts.explain_failure(
        draft["draft_id"], "t4", "the service was down for maintenance; procedure unchanged")
    info = skill_drafts.inspect(explained)
    assert info["promotion_blocked"] is False
    assert info["successes"] == 3
    assert info["eligible"] is False  # 3 of 4: explained, not promoted


def test_validated_revision_starts_at_one_of_four_and_keeps_old_evidence(tmp_path):
    command, marker = _failing_then_passing(tmp_path)
    draft = _make_draft(check=command)
    marker.write_text("ok", encoding="utf-8")
    _add_successes(draft, ["t1", "t2", "t3"])
    marker.unlink()
    skill_drafts.verify_and_record(draft["draft_id"], "t4")  # marker removed -> fails

    revised = skill_drafts.create_revised_draft(
        NAME, CONTENT.replace("2. Assert it exists.", "2. Assert it exists, then clean up."),
        task_id="t4", steps="1. write marker\n2. assert + clean\n3. done", check="true",
        detail="old step left state that broke the next run", previous_draft_id=draft["draft_id"])

    old = skill_drafts.get_draft(draft["draft_id"])
    new = skill_drafts.get_draft(revised["draft_id"])
    old_info, new_info = skill_drafts.inspect(old), skill_drafts.inspect(new)
    assert new_info["successes"] == 1, "a validated revision must start at one success"
    assert new_info["revision"] == old_info["revision"] + 1
    assert new_info["promotion_blocked"] is False
    assert old_info["successes"] == 3, "the superseded revision lost its evidence"
    assert old_info["failures"], "the superseded revision lost its recorded failure"
    assert old_info["state"] == "superseded"
    assert new["material"]["steps"].startswith("1. write marker")
    assert new["revision_of"] == draft["draft_id"]


def test_revised_draft_gets_credit_only_after_its_check_passes(tmp_path):
    marker = tmp_path / "revised-ok"
    draft = _make_draft(check="true")
    revised = skill_drafts.create_revised_draft(
        NAME, CONTENT.replace("2. Assert it exists.", "2. Assert revised marker exists."),
        task_id="t2", steps="write revised marker", check=f"test -f {marker}",
        detail="alternative procedure", previous_draft_id=draft["draft_id"])

    info = skill_drafts.inspect(revised)
    assert info["successes"] == 0, "a model-supplied claim credited an unchecked revision"
    assert info["promotion_blocked"] is True
    assert info["failures"][-1]["task_id"] == "t2"

    marker.write_text("verified", encoding="utf-8")
    passed = skill_drafts.verify_and_record(revised["draft_id"], "t2")
    assert skill_drafts.inspect(passed)["successes"] == 1
    assert skill_drafts.inspect(passed)["promotion_blocked"] is True


def test_background_create_reuses_draft_with_same_content_and_explicit_material_fields():
    from tools.skill_manager_guards import _promotion_evidence_guard

    original = skill_drafts.save_candidate(NAME, CONTENT, task_id="task-1",
        prerequisites="needs marker path", steps="write marker", check="test -f marker")
    token = set_current_write_origin(BACKGROUND_REVIEW)
    try:
        refusal = _promotion_evidence_guard("create", NAME, content=CONTENT, task_id="task-1")
    finally:
        reset_current_write_origin(token)
    assert refusal is not None
    revisions = skill_drafts.list_drafts(NAME)
    assert len(revisions) == 1, "write path forked a duplicate revision despite identical content"
    assert revisions[0]["draft_id"] == original["draft_id"]


def test_provisional_drafts_are_discoverable_and_labeled_when_loaded():
    draft = _make_draft()
    from tools.skills_tool import skill_view, skills_list

    listed = json.loads(skills_list())
    assert any(row.get("name") == f"draft:{NAME}" for row in listed.get("drafts", []))

    loaded = json.loads(skill_view(f"draft:{NAME}"))
    assert loaded["success"] is True
    assert loaded["state"] == "provisional"
    assert "PROVISIONAL DRAFT" in loaded["content"]
    assert draft["draft_id"] in loaded["content"]


def test_repeated_proposals_do_not_fork_a_new_revision():
    from tools.skill_manager_guards import _promotion_evidence_guard

    token = set_current_write_origin(BACKGROUND_REVIEW)
    try:
        for _ in range(3):
            refusal = _promotion_evidence_guard("create", "repeat-skill", content=CONTENT,
                                                task_id="task-1")
            assert refusal is not None
    finally:
        reset_current_write_origin(token)
    drafts = skill_drafts.list_drafts("repeat-skill")
    assert len(drafts) == 1, f"each attempt forked a revision: {len(drafts)}"
    assert len(drafts[0]["candidates"]) == 1
