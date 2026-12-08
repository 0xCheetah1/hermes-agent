"""``hermes drafts`` subcommand parser."""

from __future__ import annotations

import logging


def build_drafts_parser(subparsers) -> None:
    """Attach the ``drafts`` subcommand to ``subparsers``."""
    drafts_parser = subparsers.add_parser(
        "drafts", help="Provisional workflow drafts — inspect evidence, verify, promote",
        description="Agent-learned workflows are saved as provisional drafts outside the skill "
            "directory and only become skills after runtime-verified success on four distinct "
            "tasks. This inspects each draft's revision, success count and recorded failures, "
            "runs a draft's completion check to record evidence, and promotes an eligible draft.")
    try:
        from hermes_cli.drafts import register_cli as _register_drafts_cli

        _register_drafts_cli(drafts_parser)
    except Exception as _exc:  # pragma: no cover - defensive, mirrors the curator wiring
        logging.getLogger("hermes_cli.main").debug("drafts CLI wiring failed: %s", _exc)
