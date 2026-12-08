"""Provisional workflow drafts — the evidence gate in front of agent-learned skills.

A reusable procedure the agent discovers is first written here as a DRAFT, outside the
regular skill directory, so it can be retrieved on later tasks (and after restarts) while
it is still unproven. A draft is labelled provisional when loaded, and only becomes a
regular skill once the same material revision has a verified success on more than three
distinct runtime tasks.

Evidence rules (why this module exists):

* A success is recorded ONLY by the runtime — ``run_check()`` executing the draft's own
  completion check, or an explicit user confirmation. The model saying "it worked" is
  never evidence.
* Task ids deduplicate retries, resumed runs and repeated reflection passes: one task
  contributes at most one success per revision.
* Material changes (steps, prerequisites, success check, content) produce a NEW revision
  with a fresh count; the old revision keeps its own evidence and stays inspectable.
* A regular skill that fails under its stated prerequisites is recorded as a failure and
  flagged for review; a working alternative is saved as a draft revision linked to the
  skill (``parent_skill``), never as an overwrite of the skill.

Storage: ``<skills_root>/.drafts/<name>__<material-hash>.json`` (one file per material
revision) plus ``.drafts/.failures.jsonl`` and ``.drafts/.review_flags.json``. The leading
dot keeps the directory out of skill discovery, so a draft can never be loaded as if it
were a skill.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import threading
import uuid
from contextlib import contextmanager, suppress
from datetime import datetime, timezone, UTC
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

from hermes_constants import get_hermes_home
from utils import atomic_write_text

logger = logging.getLogger(__name__)

# "more than three successes" — four distinct tasks on the same material revision.
PROMOTION_THRESHOLD = 4
DRAFTS_DIRNAME = ".drafts"
FAILURES_FILENAME = ".failures.jsonl"
FLAGS_FILENAME = ".review_flags.json"
# Only these prove something happened. "asserted" is kept as a rejectable value so a bad
# caller fails loudly instead of silently inflating the count.
SUCCESS_KINDS = frozenset({"check", "user_confirmed"})

_FILE_LOCK = threading.Lock()
_NAME_RE = re.compile(r"[^a-z0-9_-]+")


# --- locations ---------------------------------------------------------------


def _skills_root() -> Path:
    return get_hermes_home() / "skills"


def drafts_dir() -> Path:
    """Draft store: beside the skills, outside discovery (leading dot)."""
    return _skills_root() / DRAFTS_DIRNAME


def _ensure_dir() -> Path:
    d = drafts_dir()
    d.mkdir(parents=True, exist_ok=True)
    return d


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _slug(name: str) -> str:
    return _NAME_RE.sub("-", (name or "").strip().lower()).strip("-") or "unnamed"


@contextmanager
def _locked() -> Iterator[None]:
    """Serialize read-modify-write of the draft store inside this process.

    Cross-process writers are rare (one agent per profile in practice); the atomic
    replacement below keeps a torn file impossible even if two do race.
    """
    with _FILE_LOCK:
        yield


# --- material ----------------------------------------------------------------


def normalize_material(content: str, prerequisites: str = "", steps: str = "",
                       check: str = "") -> Dict[str, str]:
    """The four fields whose change is MATERIAL (a change starts a fresh success count)."""
    return {
        "content": (content or "").strip(),
        "prerequisites": (prerequisites or "").strip(),
        "steps": (steps or "").strip(),
        "check": (check or "").strip(),
    }


def material_hash(material: Dict[str, str]) -> str:
    blob = json.dumps(material, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return "sha256:" + hashlib.sha256(blob).hexdigest()


def _entry_path(name: str, mhash: str) -> Path:
    return drafts_dir() / f"{_slug(name)}__{mhash.split(':')[1][:12]}.json"


# --- read / write ------------------------------------------------------------


def _read(path: Path) -> Optional[Dict[str, Any]]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except (OSError, ValueError):
        logger.warning("unreadable draft %s", path, exc_info=True)
        return None
    return data if isinstance(data, dict) else None


def _write(draft: Dict[str, Any]) -> Dict[str, Any]:
    draft["updated_at"] = _now()
    path = _entry_path(draft["name"], draft["material_hash"])
    _ensure_dir()
    atomic_write_text(path, json.dumps(draft, indent=1, ensure_ascii=False) + "\n")
    return draft


def _draft_files() -> List[Path]:
    try:
        return sorted(p for p in drafts_dir().glob("*.json") if not p.name.startswith("."))
    except OSError:
        return []


def list_drafts(name: Optional[str] = None) -> List[Dict[str, Any]]:
    """Every draft revision, newest first, optionally filtered to one skill name."""
    out = []
    for path in _draft_files():
        draft = _read(path)
        if not draft:
            continue
        if name and draft.get("name") != name:
            continue
        draft.setdefault("state", "provisional")
        out.append(draft)
    out.sort(key=lambda d: d.get("updated_at") or "", reverse=True)
    return out


def get_draft(draft_id: str) -> Optional[Dict[str, Any]]:
    for draft in list_drafts():
        if draft.get("draft_id") == draft_id:
            return draft
    return None


def find_for_material(name: str, content: str, prerequisites: str = "", steps: str = "",
                      check: str = "") -> Optional[Dict[str, Any]]:
    """The draft whose material revision matches this exact material, if any."""
    mhash = material_hash(normalize_material(content, prerequisites, steps, check))
    return next((d for d in list_drafts(name) if d.get("material_hash") == mhash), None)


def find_for_content(name: str, content: str) -> Optional[Dict[str, Any]]:
    """The draft carrying this exact procedure text, regardless of the declared check/steps.

    The write path only ever sees the submitted SKILL.md body, never a separate
    prerequisites/steps/check triple, so it must match on the text it has. A draft whose
    steps or check were tightened through the CLI is still THE draft for this procedure —
    otherwise every create attempt would fork a near-duplicate revision at 0/4 and the
    workflow could never accumulate evidence.
    """
    text = (content or "").strip()
    matches = [d for d in list_drafts(name)
               if (d.get("material") or {}).get("content", "").strip() == text]
    if not matches:
        return None
    matches.sort(key=lambda d: (d.get("state") == "provisional", d.get("updated_at") or ""),
                 reverse=True)
    return matches[0]


def load_for_task(name: str, draft_id: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """Retrieve a draft for use on a task (works after a restart: pure disk read)."""
    if draft_id:
        return get_draft(draft_id)
    candidates = [d for d in list_drafts(name) if d.get("state") != "superseded"]
    return candidates[0] if candidates else None


def save_candidate(name: str, content: str, *, task_id: Optional[str] = None,
                   session_id: Optional[str] = None, prerequisites: str = "", steps: str = "",
                   check: str = "", parent_skill: Optional[str] = None,
                   origin: str = "background_review") -> Dict[str, Any]:
    """Record (or refresh) the draft for this material revision and note the attempt.

    The attempt is a CANDIDATE, not a success: eligibility counts only evidence the
    runtime observed (see ``record_success``).
    """
    material = normalize_material(content, prerequisites, steps, check)
    mhash = material_hash(material)
    with _locked():
        path = _entry_path(name, mhash)
        draft = _read(path)
        created = draft is None
        if created:
            revision = 1 + max((d.get("revision", 0) for d in list_drafts(name)), default=0)
            draft = {
                "draft_id": "d_" + uuid.uuid4().hex[:12],
                "name": name,
                "parent_skill": parent_skill,
                "revision": revision,
                "material": material,
                "material_hash": mhash,
                "created_at": _now(),
                "state": "provisional",
                "origin": origin,
                "candidates": [],
                "successes": [],
                "failures": [],
                "promoted_skill": None,
            }
        draft.setdefault("candidates", [])
        seen = {c.get("task_id") for c in draft["candidates"]}
        if task_id and task_id not in seen:
            draft["candidates"].append({"task_id": task_id, "session_id": session_id, "at": _now()})
        return dict(_write(draft), _created=created)


# --- evidence ----------------------------------------------------------------


def note_candidate(draft_id: str, task_id: Optional[str] = None,
                   session_id: Optional[str] = None) -> Dict[str, Any]:
    """Note an attempt on an EXISTING revision without forking a new one.

    The model re-proposing the same procedure is not a material change: it adds a candidate
    (a task that is trying the draft) and nothing else. Creating a new revision here would
    reset the count to zero on every attempt and the workflow could never be promoted.
    """
    with _locked():
        draft = get_draft(draft_id)
        if draft is None:
            raise KeyError(f"unknown draft {draft_id}")
        candidates = draft.setdefault("candidates", [])
        seen = {c.get("task_id") for c in candidates}
        if task_id and task_id not in seen:
            candidates.append({"task_id": task_id, "session_id": session_id, "at": _now()})
        return _write(draft)


def distinct_successes(draft: Dict[str, Any]) -> List[str]:
    ids = [s.get("task_id") for s in draft.get("successes", []) if s.get("task_id")]
    return list(dict.fromkeys(ids))


def is_eligible(draft: Dict[str, Any]) -> bool:
    """Eligible = four distinct verified successes AND no unresolved in-scope failure.

    A failure under the draft's stated prerequisites blocks promotion until the failure is
    explained or a revised procedure is validated: the count can be complete and the draft
    still must not become a skill, or the library would ship a procedure already known to
    break.
    """
    if draft.get("promotion_blocked"):
        return False
    return len(distinct_successes(draft)) >= PROMOTION_THRESHOLD


def record_success(draft_id: str, task_id: str, *, kind: str = "check",
                   detail: str = "", evidence: str = "") -> Dict[str, Any]:
    """Record ONE runtime-observed success for ``task_id`` on the draft's revision.

    ``kind`` is ``check`` (a completion check passed) or ``user_confirmed`` (explicit user
    confirmation when the workflow has no objective check). Anything else is rejected —
    in particular the model's own assertion is not evidence. A task id counts once.
    """
    if kind not in SUCCESS_KINDS:
        raise ValueError(f"success kind {kind!r} is not runtime evidence; use {sorted(SUCCESS_KINDS)}")
    if not task_id:
        raise ValueError("task_id is required: evidence without a task id cannot be deduplicated")
    with _locked():
        draft = get_draft(draft_id)
        if draft is None:
            raise KeyError(f"unknown draft {draft_id}")
        if draft.get("state") == "promoted":
            return draft
        existing = {s.get("task_id") for s in draft.setdefault("successes", [])}
        if task_id not in existing:
            draft["successes"].append({"task_id": task_id, "kind": kind, "detail": detail,
                                       "evidence": (evidence or "")[:2000], "at": _now()})
        return _write(draft)


class DraftCheckNotExecuted(RuntimeError):
    """The normal terminal guard did not execute the completion check."""


def run_check(command: str, *, timeout: int = 120, cwd: Optional[str] = None,
              task_id: Optional[str] = None, session_id: Optional[str] = None) -> Tuple[bool, str]:
    """Run a draft's completion check through Hermes terminal approval guards."""
    if not (command or "").strip():
        return False, "no completion check defined"
    from tools.terminal_tool import _handle_terminal

    try:
        raw = _handle_terminal({"command": command, "timeout": timeout, "workdir": cwd},
                               task_id=task_id, session_id=session_id)
        result = json.loads(raw)
    except Exception as exc:
        raise DraftCheckNotExecuted(f"completion check did not run: {exc}") from exc
    if not isinstance(result, dict) or not isinstance(result.get("exit_code"), int):
        reason = result.get("error") or result.get("output") or "terminal returned no exit status"
        raise DraftCheckNotExecuted(f"completion check did not run: {reason}")
    output = str(result.get("output") or "")
    if result.get("error"):
        output = (output + "\\n" + str(result["error"])).strip()
    return result["exit_code"] == 0, output


def verify_and_record(draft_id: str, task_id: str, *, command: Optional[str] = None,
                      cwd: Optional[str] = None, timeout: int = 120,
                      out_of_scope: bool = False, session_id: Optional[str] = None) -> Dict[str, Any]:
    """Run the draft's check and record the outcome the runtime observed.

    A pass records one success for ``task_id`` (a retry of the same task adds nothing: the
    id counts once, so the failed attempt earned zero credit and the retry earns the one).

    A failure keeps every earlier verified success, records the first meaningful mismatch,
    and — when the task was INSIDE the draft's stated scope — blocks promotion until the
    failure is explained (``explain_failure``) or a revised procedure is validated
    (``create_revised_draft``). ``out_of_scope=True`` records only the applicability
    mismatch: the draft was never claimed to cover that task, so nothing is blocked.
    """
    draft = get_draft(draft_id)
    if draft is None:
        raise KeyError(f"unknown draft {draft_id}")
    cmd = command or (draft.get("material") or {}).get("check", "")
    ok, out = run_check(cmd, timeout=timeout, cwd=cwd, task_id=task_id, session_id=session_id)
    if ok:
        recorded = record_success(draft_id, task_id, kind="check", detail=cmd, evidence=out)
        recorded["_last_check_passed"] = True
        return recorded
    with _locked():
        draft = get_draft(draft_id) or draft
        mismatch = _first_mismatch(out)
        draft.setdefault("failures", []).append({
            "task_id": task_id, "detail": cmd, "first_mismatch": mismatch,
            "out_of_scope": bool(out_of_scope), "at": _now()})
        if not out_of_scope:
            draft["promotion_blocked"] = True
            draft["block_reason"] = mismatch or "completion check failed"
        recorded = _write(draft)
        recorded["_last_check_passed"] = False
        return recorded


def explain_failure(draft_id: str, task_id: Optional[str], explanation: str) -> Dict[str, Any]:
    """Resolve the block: say why the failure happened without changing the procedure.

    Promotion is unblocked only with a real explanation on record — an empty one is refused,
    otherwise the block is one no-op away from meaningless.
    """
    if not (explanation or "").strip():
        raise ValueError("an explanation is required to unblock promotion")
    with _locked():
        draft = get_draft(draft_id)
        if draft is None:
            raise KeyError(f"unknown draft {draft_id}")
        draft.setdefault("explanations", []).append(
            {"task_id": task_id, "explanation": explanation.strip()[:2000], "at": _now()})
        draft["promotion_blocked"] = False
        draft["block_reason"] = None
        return _write(draft)


def record_out_of_scope(draft_id: str, task_id: Optional[str], mismatch: str) -> Dict[str, Any]:
    """The task was outside the draft's stated scope: record it, leave promotion unblocked."""
    with _locked():
        draft = get_draft(draft_id)
        if draft is None:
            raise KeyError(f"unknown draft {draft_id}")
        draft.setdefault("failures", []).append(
            {"task_id": task_id, "detail": "", "first_mismatch": (mismatch or "")[:400],
             "out_of_scope": True, "at": _now()})
        return _write(draft)


def create_revised_draft(name: str, content: str, *, task_id: str, prerequisites: str = "",
                        steps: str = "", check: str = "", detail: str = "",
                        previous_draft_id: Optional[str] = None,
                        cwd: Optional[str] = None, session_id: Optional[str] = None) -> Dict[str, Any]:
    """A materially different approach worked: save it as a NEW revision carrying 1 success.

    The revised procedure is new material, so its count starts at this task's one verified
    success rather than inheriting the old revision's evidence. The superseded revision is
    kept intact (its successes AND its failure) so the store shows where it worked and where
    it broke.
    """
    revised = save_candidate(name, content, task_id=task_id, prerequisites=prerequisites,
                             steps=steps, check=check, origin="revised_after_failure")
    if previous_draft_id:
        with _locked():
            current = get_draft(revised["draft_id"]) or revised
            current["revision_of"] = previous_draft_id
            revised = _write(current)
    # A changed procedure earns its first success only when its own objective check passes.
    # A missing check is not a success; the operator must explicitly confirm it later.
    if check:
        revised = verify_and_record(revised["draft_id"], task_id, command=check, cwd=cwd,
                                    session_id=session_id)
    with _locked():
        current = get_draft(revised["draft_id"]) or revised
        with_draft = _write(current)
    for old in list_drafts(name):
        if old["draft_id"] == revised["draft_id"]:
            continue
        if old.get("material_hash") == revised["material_hash"]:
            continue
        if old.get("state") == "provisional":
            with _locked():
                old["state"] = "superseded"
                old["superseded_by"] = revised["draft_id"]
                _write(old)
    return with_draft


def _first_mismatch(output: str) -> str:
    for line in (output or "").splitlines():
        text = line.strip()
        if text and not text.lower().startswith(("traceback", "warning")):
            return text[:400]
    return (output or "").strip()[:400]


def mark_promoted(draft_id: str, skill_name: str) -> Optional[Dict[str, Any]]:
    with _locked():
        draft = get_draft(draft_id)
        if draft is None:
            return None
        draft["state"] = "promoted"
        draft["promoted_skill"] = skill_name
        draft["promoted_at"] = _now()
        return _write(draft)


def mark_promoted_by_material(name: str, content: str, prerequisites: str = "", steps: str = "",
                              check: str = "") -> Optional[str]:
    """Mark the matching provisional draft promoted after the skill write succeeded."""
    draft = (find_for_material(name, content, prerequisites, steps, check)
             or find_for_content(name, content))
    if draft and draft.get("state") == "provisional":
        mark_promoted(draft["draft_id"], name)
    return draft.get("draft_id") if draft else None


# --- skill failures + review flags ------------------------------------------


def _append_jsonl(path: Path, entry: Dict[str, Any]) -> None:
    _ensure_dir()
    with suppress(OSError):
        with path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, ensure_ascii=False) + "\n")


def record_skill_failure(skill_name: str, task_id: Optional[str], detail: str,
                         first_mismatch: str = "", *, source: str = "skill") -> Dict[str, Any]:
    """A regular skill failed under its stated prerequisites: record it and flag review."""
    entry = {"skill": skill_name, "task_id": task_id, "detail": (detail or "")[:2000],
             "first_mismatch": (first_mismatch or "")[:400], "source": source, "at": _now()}
    _append_jsonl(_ensure_dir() / FAILURES_FILENAME, entry)
    flags = review_flags()
    record = flags.setdefault(skill_name, {"failures": 0, "first_at": entry["at"]})
    record["failures"] = int(record.get("failures", 0)) + 1
    record["last_at"] = entry["at"]
    record["last_detail"] = entry["detail"][:400]
    atomic_write_text(drafts_dir() / FLAGS_FILENAME, json.dumps(flags, indent=1, ensure_ascii=False) + "\n")
    return entry


def review_flags() -> Dict[str, Any]:
    try:
        data = json.loads((drafts_dir() / FLAGS_FILENAME).read_text(encoding="utf-8"))
    except (FileNotFoundError, OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def failures_for(skill_name: Optional[str] = None) -> List[Dict[str, Any]]:
    out = []
    try:
        with (drafts_dir() / FAILURES_FILENAME).open(encoding="utf-8") as fh:
            for line in fh:
                with suppress(ValueError):
                    entry = json.loads(line)
                    if isinstance(entry, dict) and (skill_name is None or entry.get("skill") == skill_name):
                        out.append(entry)
    except (FileNotFoundError, OSError):
        return []
    return out


def create_revision_from_failure(skill_name: str, content: str, *, task_id: Optional[str] = None,
                                 prerequisites: str = "", steps: str = "", check: str = "",
                                 detail: str = "") -> Dict[str, Any]:
    """Save a working alternative as a draft REVISION linked to the existing skill.

    The skill itself is untouched: the draft rides alongside it until a replacement
    qualifies, so the flagged skill stays available.
    """
    draft = save_candidate(skill_name, content, task_id=task_id, prerequisites=prerequisites,
                           steps=steps, check=check, parent_skill=skill_name,
                           origin="failure_revision")
    if detail:
        with _locked():
            current = get_draft(draft["draft_id"]) or draft
            current.setdefault("context", {})["parent_failure"] = detail[:1000]
            draft = _write(current)
    if check and task_id:
        draft = verify_and_record(draft["draft_id"], task_id, command=check)
    return draft


# --- inspection --------------------------------------------------------------


def inspect(draft: Dict[str, Any]) -> Dict[str, Any]:
    """Everything the user needs to judge a draft: revision, count, failures, state."""
    successes = distinct_successes(draft)
    return {
        "name": draft.get("name"),
        "draft_id": draft.get("draft_id"),
        "revision": draft.get("revision"),
        "state": draft.get("state", "provisional"),
        "parent_skill": draft.get("parent_skill"),
        "promoted_skill": draft.get("promoted_skill"),
        "successes": len(successes),
        "required": PROMOTION_THRESHOLD,
        "eligible": is_eligible(draft),
        "success_tasks": successes,
        "candidate_tasks": [c.get("task_id") for c in draft.get("candidates", [])],
        "failures": draft.get("failures", []),
        "out_of_scope_failures": sum(1 for f in draft.get("failures", []) if f.get("out_of_scope")),
        "promotion_blocked": bool(draft.get("promotion_blocked")),
        "block_reason": draft.get("block_reason"),
        "has_check": bool((draft.get("material") or {}).get("check")),
        "updated_at": draft.get("updated_at"),
    }


SKILL_DRAFT_SCHEMA = {
    "name": "skill_draft",
    "description": "Inspect provisional workflow drafts and record runtime-verified outcomes or skill failures.",
    "parameters": {
        "type": "object",
        "properties": {
            "action": {"type": "string", "enum": ["list", "show", "verify", "failure", "out_of_scope", "explain", "revise"]},
            "name": {"type": "string", "description": "Draft or existing skill name."},
            "draft_id": {"type": "string", "description": "Exact draft id; preferred for older revisions."},
            "detail": {"type": "string", "description": "Observed result, explanation, or failure detail."},
            "first_mismatch": {"type": "string", "description": "First meaningful mismatch observed."},
            "content": {"type": "string", "description": "Complete material for a revised procedure."},
            "prerequisites": {"type": "string"},
            "steps": {"type": "string"},
            "check": {"type": "string", "description": "Objective completion check for a revised procedure."},
        },
        "required": ["action"],
    },
}


def skill_draft_tool(args: Dict[str, Any], *, task_id: Optional[str] = None,
                     session_id: Optional[str] = None) -> str:
    """Agent-facing draft lifecycle. Evidence always uses the runtime task id, never a model argument."""
    action = args.get("action")
    name = args.get("name")
    draft_id = args.get("draft_id")
    if action == "list":
        return json.dumps({"success": True, "drafts": [inspect(d) for d in list_drafts()
                          if d.get("state") == "provisional"]}, ensure_ascii=False)
    if action == "show":
        draft = get_draft(draft_id) if draft_id else load_for_task(name or "")
        if draft is None:
            return json.dumps({"success": False, "error": "draft not found"})
        return json.dumps({"success": True, "draft": inspect(draft), "material": draft.get("material", {})},
                          ensure_ascii=False)
    if not task_id:
        return json.dumps({"success": False, "error": "runtime task id unavailable; evidence was not recorded"})
    if action == "verify":
        draft = get_draft(draft_id) if draft_id else load_for_task(name or "")
        if draft is None:
            return json.dumps({"success": False, "error": "draft not found"})
        if not (draft.get("material") or {}).get("check"):
            return json.dumps({"success": False,
                               "error": "draft has no objective check; require explicit user confirmation"})
        try:
            updated = verify_and_record(draft["draft_id"], task_id, session_id=session_id)
        except DraftCheckNotExecuted as exc:
            return json.dumps({"success": False, "recorded": False, "error": str(exc)},
                              ensure_ascii=False)
        info = inspect(updated)
        passed = bool(updated.get("_last_check_passed"))
        latest_failure = info["failures"][-1] if info["failures"] and not passed else None
        return json.dumps({"success": True, "passed": passed, "draft": info,
                           "failure": latest_failure}, ensure_ascii=False)
    if action == "failure":
        if not name or not args.get("detail"):
            return json.dumps({"success": False, "error": "failure requires name and detail"})
        entry = record_skill_failure(name, task_id, args["detail"],
                                     first_mismatch=args.get("first_mismatch", ""))
        return json.dumps({"success": True, "failure": entry, "review_flag": review_flags().get(name)},
                          ensure_ascii=False)
    if action == "out_of_scope":
        draft = get_draft(draft_id) if draft_id else load_for_task(name or "")
        if draft is None:
            return json.dumps({"success": False, "error": "draft not found"})
        updated = record_out_of_scope(draft["draft_id"], task_id, args.get("detail", ""))
        return json.dumps({"success": True, "draft": inspect(updated)}, ensure_ascii=False)
    if action == "explain":
        draft = get_draft(draft_id) if draft_id else load_for_task(name or "")
        if draft is None:
            return json.dumps({"success": False, "error": "draft not found"})
        updated = explain_failure(draft["draft_id"], task_id, args.get("detail", ""))
        return json.dumps({"success": True, "draft": inspect(updated)}, ensure_ascii=False)
    if action == "revise":
        if not name or not isinstance(args.get("content"), str) or not args["content"].strip():
            return json.dumps({"success": False, "error": "revision requires name and complete content"})
        try:
            updated = create_revised_draft(
                name, args["content"], task_id=task_id, prerequisites=args.get("prerequisites", ""),
                steps=args.get("steps", ""), check=args.get("check", ""), detail=args.get("detail", ""),
                previous_draft_id=draft_id, cwd=None, session_id=session_id)
        except DraftCheckNotExecuted as exc:
            candidate = find_for_material(name, args["content"], args.get("prerequisites", ""),
                                          args.get("steps", ""), args.get("check", ""))
            return json.dumps({"success": False, "recorded": False, "error": str(exc),
                               "draft": inspect(candidate) if candidate else None}, ensure_ascii=False)
        return json.dumps({"success": True, "draft": inspect(updated)}, ensure_ascii=False)
    return json.dumps({"success": False, "error": f"unknown action: {action}"})


from tools.registry import registry

registry.register(
    name="skill_draft", toolset="skills", schema=SKILL_DRAFT_SCHEMA,
    handler=lambda args, **kw: skill_draft_tool(
        args, task_id=kw.get("task_id"), session_id=kw.get("session_id")),
    emoji="🧪")
