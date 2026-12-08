"""CLI subcommand: `hermes drafts <subcommand>`.

Inspect and feed the provisional-draft store that sits in front of agent-learned skills
(see ``tools/skill_drafts.py``): a draft's revision, its verified success count, the
recorded failures, and whether it is eligible to become a regular skill.

The commands that COUNT evidence are the ones the runtime runs, never the model saying it
worked: ``verify`` executes the draft's own completion check, ``confirm`` records an
explicit user confirmation for a workflow with no objective check.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional


def _store():
    from tools import skill_drafts

    return skill_drafts


def _resolve(name: str):
    drafts = _store()
    draft = drafts.load_for_task(name)
    if draft is None:
        print(f"No draft named '{name}'. `hermes drafts list` shows what exists.", file=sys.stderr)
    return draft


def _print_rows(drafts) -> None:
    if not drafts:
        print("No drafts.")
        return
    print(f"{'name':38s} {'rev':>3s} {'successes':>9s} {'state':11s} {'check':5s} draft_id")
    for draft in drafts:
        info = _store().inspect(draft)
        print(f"{info['name'][:38]:38s} {info['revision']!s:>3s} "
              f"{str(info['successes']) + '/' + str(info['required']):>9s} "
              f"{info['state']:11s} {'yes' if info['has_check'] else 'no':5s} {info['draft_id']}")


def _cmd_list(args) -> int:
    _print_rows(_store().list_drafts(args.name))
    return 0


def _cmd_show(args) -> int:
    draft = _resolve(args.name)
    if draft is None:
        return 1
    info = _store().inspect(draft)
    for key in ("name", "draft_id", "revision", "state", "parent_skill", "promoted_skill",
                "successes", "required", "eligible", "promotion_blocked", "block_reason",
                "out_of_scope_failures", "has_check", "updated_at"):
        print(f"{key:14s} {info[key]}")
    print(f"{'success_tasks':14s} {', '.join(info['success_tasks']) or '-'}")
    print(f"{'candidate_tasks':14s} {', '.join(info['candidate_tasks']) or '-'}")
    if info["failures"]:
        print("failures:")
        for failure in info["failures"]:
            print(f"  - task={failure.get('task_id')} {failure.get('first_mismatch', '')[:160]}")
    print("\nprerequisites:\n" + (draft.get("material", {}).get("prerequisites") or "(none)"))
    print("\ncompletion check:\n" + (draft.get("material", {}).get("check") or "(none — needs --confirm)"))
    return 0


def _cmd_verify(args) -> int:
    draft = _resolve(args.name)
    if draft is None:
        return 1
    try:
        out = _store().verify_and_record(draft["draft_id"], args.task, command=args.command,
                                         cwd=args.cwd, timeout=args.timeout)
    except _store().DraftCheckNotExecuted as exc:
        print(f"CHECK NOT RUN; no evidence recorded: {exc}", file=sys.stderr)
        return 2
    info = _store().inspect(out)
    print(f"verified {info['name']} revision {info['revision']}: "
          f"{info['successes']}/{info['required']} successes"
          f" ({'eligible' if info['eligible'] else 'not eligible yet'})")
    if not out.get("_last_check_passed"):
        last = info["failures"][-1] if info["failures"] else {}
        print(f"FAILED task={last.get('task_id')}: {last.get('first_mismatch')}", file=sys.stderr)
        return 1
    return 0


def _cmd_confirm(args) -> int:
    if not sys.stdin.isatty():
        print("confirmation must be entered by the operator in an interactive terminal; no evidence recorded.",
              file=sys.stderr)
        return 2
    draft = _resolve(args.name)
    if draft is None:
        return 1
    answer = input(f"Did the procedure '{args.name}' work on task {args.task}? Type YES to confirm: ")
    if answer.strip() != "YES":
        print("confirmation not received; no evidence recorded.", file=sys.stderr)
        return 1
    out = _store().record_success(draft["draft_id"], args.task, kind="user_confirmed",
                                  detail=args.detail or "user confirmed the workflow worked")
    info = _store().inspect(out)
    print(f"recorded user confirmation for {info['name']} revision {info['revision']}: "
          f"{info['successes']}/{info['required']}")
    return 0


def _cmd_fail(args) -> int:
    drafts = _store()
    entry = drafts.record_skill_failure(args.skill, args.task, args.detail,
                                        first_mismatch=args.mismatch or "")
    print(f"recorded failure for skill '{args.skill}' (task {args.task or '-'}): "
          f"{entry['detail'][:120]}")
    flags = drafts.review_flags()
    print(f"'{args.skill}' is flagged for review — {flags[args.skill]['failures']} recorded failure(s). "
          f"The skill stays available until a replacement qualifies.")
    if args.revision:
        content = Path(args.revision).read_text(encoding="utf-8")
        draft = drafts.create_revision_from_failure(args.skill, content, task_id=args.task,
                                                    check=args.check or "", detail=args.detail)
        print(f"saved working alternative as draft revision {draft['draft_id']} "
              f"(revision {draft['revision']}, parent_skill={args.skill}); "
              f"the skill itself was not modified.")
    return 0


def _cmd_explain(args) -> int:
    draft = _resolve(args.name)
    if draft is None:
        return 1
    out = _store().explain_failure(draft["draft_id"], args.task, args.detail)
    info = _store().inspect(out)
    print(f"explained the failure on {info['name']} revision {info['revision']}; promotion_blocked="
          f"{info['promotion_blocked']} ({info['successes']}/{info['required']} successes kept)")
    return 0


def _cmd_out_of_scope(args) -> int:
    draft = _resolve(args.name)
    if draft is None:
        return 1
    out = _store().record_out_of_scope(draft["draft_id"], args.task, args.mismatch)
    info = _store().inspect(out)
    print(f"recorded an out-of-scope mismatch for {info['name']} revision {info['revision']} "
          f"(promotion_blocked={info['promotion_blocked']}); the draft's own evidence is unchanged")
    return 0


def _cmd_revise(args) -> int:
    draft = _resolve(args.name)
    if draft is None:
        return 1
    content = Path(args.content_file).read_text(encoding="utf-8")
    try:
        revised = _store().create_revised_draft(args.name, content, task_id=args.task,
                                                prerequisites=args.prerequisites or "",
                                                steps=args.steps or "", check=args.check or "",
                                                detail=args.detail or "",
                                                previous_draft_id=draft["draft_id"], cwd=args.cwd)
    except _store().DraftCheckNotExecuted as exc:
        print(f"revision saved without verification; no success recorded: {exc}", file=sys.stderr)
        return 2
    info = _store().inspect(revised)
    print(f"saved revised procedure as revision {info['revision']} ({info['draft_id']}) with "
          f"{info['successes']}/{info['required']} verified successes; the previous revision keeps "
          f"its evidence and its recorded failure.")
    return 0


def _cmd_flags(args) -> int:
    flags = _store().review_flags()
    if not flags:
        print("No skills flagged for review.")
        return 0
    for name, record in sorted(flags.items()):
        print(f"{name:40s} failures={record.get('failures', 0):3d}  last={record.get('last_at')}")
        if record.get("last_detail"):
            print(f"    {record['last_detail'][:160]}")
    return 0


def _cmd_promote(args) -> int:
    draft = _resolve(args.name)
    if draft is None:
        return 1
    info = _store().inspect(draft)
    if not info["eligible"]:
        print(f"{info['name']} is not eligible: {info['successes']}/{info['required']} verified "
              f"successes on this revision. Record more with `hermes drafts verify` / `confirm`.",
              file=sys.stderr)
        return 1
    if not args.apply:
        print(f"{info['name']} is eligible ({info['successes']}/{info['required']}). "
              f"Re-run with --apply to create the skill from this draft.")
        return 0
    content = draft.get("material", {}).get("content", "")
    from tools.skill_manager_tool import skill_manage

    result = json.loads(skill_manage(action="create", name=info["name"], content=content))
    print(json.dumps(result, indent=1)[:1200])
    if result.get("success"):
        _store().mark_promoted(draft["draft_id"], info["name"])
        return 0
    return 1


_SUBCOMMANDS = [
    ("list", "List drafts with revision, success count and state", _cmd_list,
     (("name",), {"nargs": "?", "default": None, "help": "only this skill name"})),
    ("show", "Inspect one draft: revision, successes, failures, check", _cmd_show,
     (("name",), {"help": "draft / skill name"})),
    ("verify", "Run the draft's completion check and record the result", _cmd_verify,
     (("name",), {"help": "draft / skill name"}),
     (("--task",), {"required": True, "help": "runtime task id (one success per task)"}),
     (("--command",), {"default": None, "help": "override the draft's check command"}),
     (("--cwd",), {"default": None, "help": "working directory for the check"}),
     (("--timeout",), {"type": int, "default": 120, "help": "seconds"})),
    ("confirm", "Record an explicit user confirmation (no objective check)", _cmd_confirm,
     (("name",), {"help": "draft / skill name"}),
     (("--task",), {"required": True, "help": "runtime task id"}),
     (("--detail",), {"default": None, "help": "what the user confirmed"})),
    ("explain", "Explain an in-scope draft failure to unblock promotion", _cmd_explain,
     (("name",), {"help": "draft / skill name"}),
     (("--task",), {"default": None, "help": "the task that failed"}),
     (("--detail",), {"required": True, "help": "why it failed without changing the procedure"})),
    ("out-of-scope", "Record that a task was outside the draft's stated scope", _cmd_out_of_scope,
     (("name",), {"help": "draft / skill name"}),
     (("--task",), {"default": None, "help": "runtime task id"}),
     (("--mismatch",), {"required": True, "help": "which prerequisite did not fit"})),
    ("revise", "Save a materially different approach as a new revision (1/4)", _cmd_revise,
     (("name",), {"help": "draft / skill name"}),
     (("--task",), {"required": True, "help": "task the revised procedure worked on"}),
     (("--content-file",), {"required": True, "help": "file holding the revised SKILL.md"}),
     (("--prerequisites",), {"default": None, "help": "revised prerequisites"}),
     (("--steps",), {"default": None, "help": "revised core steps"}),
     (("--check",), {"default": None, "help": "revised completion check (runs to verify)"}),
     (("--detail",), {"default": None, "help": "what changed and why"}),
     (("--cwd",), {"default": None, "help": "working directory for the check"})),
    ("fail", "Record a skill failure, flag it for review, optionally save a revision", _cmd_fail,
     (("skill",), {"help": "existing skill that failed"}),
     (("--task",), {"default": None, "help": "runtime task id"}),
     (("--detail",), {"required": True, "help": "what went wrong"}),
     (("--mismatch",), {"default": None, "help": "first meaningful mismatch observed"}),
     (("--revision",), {"default": None, "help": "file with the working alternative's SKILL.md"}),
     (("--check",), {"default": None, "help": "completion check for that revision"})),
    ("flags", "Skills flagged for review after a recorded failure", _cmd_flags),
    ("promote", "Check eligibility, or create the skill from an eligible draft", _cmd_promote,
     (("name",), {"help": "draft / skill name"}),
     (("--apply",), {"action": "store_true", "help": "create the skill now"})),
]


def register_cli(parent: argparse.ArgumentParser) -> None:
    """Attach `drafts` subcommands to *parent*."""
    parent.set_defaults(func=lambda a: (parent.print_help(), 0)[1])
    subs = parent.add_subparsers(dest="drafts_command")
    for name, help_text, handler, *arguments in _SUBCOMMANDS:
        sub = subs.add_parser(name, help=help_text)
        for flags, arg_kwargs in arguments:
            sub.add_argument(*flags, **arg_kwargs)
        sub.set_defaults(func=handler)


def cli_main(argv: Optional[list] = None) -> int:
    parser = argparse.ArgumentParser(prog="hermes drafts")
    register_cli(parser)
    args = parser.parse_args(argv)
    return int(args.func(args) or 0)


if __name__ == "__main__":  # pragma: no cover
    sys.exit(cli_main())
