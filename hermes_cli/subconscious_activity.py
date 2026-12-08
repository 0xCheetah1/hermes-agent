"""UI-only subconscious activity text for the terminal surfaces.

The subconscious plugin runs in the gateway, so its lifecycle updates arrive over the session
event stream (``ctx.emit_to_session``).  This module deliberately knows nothing about plugin
state, model prompts, or conversation history: it turns one small status payload into a single
footer line.  A CLI that is not a viewer of the session simply never sees the event.
"""
from __future__ import annotations

from typing import Any, Mapping

STATUS_EVENT = "plugin.subconscious.status"
ICON = "🧠"

ACTIVE_STATES = frozenset({"started", "exploring"})
TERMINAL_STATES = frozenset({"insight", "silent", "failed", "cancelled"})

_LABELS = {
    "started": "Subconscious reasoning started",
    "exploring": "Knowledge exploration in progress",
    "insight": "Insight delivered",
    "silent": "Completed without useful insight",
    "failed": "Failed",
    "cancelled": "Cancelled",
}


def _display_config(display: Mapping[str, Any] | None) -> tuple[bool, bool, float]:
    raw = (display or {}).get("subconscious_indicator")
    cfg = raw if isinstance(raw, Mapping) else {}
    enabled = bool(cfg.get("enabled", True))
    show_elapsed = bool(cfg.get("show_elapsed", True))
    try:
        hold = float(cfg.get("hold_seconds", 8.0))
    except (TypeError, ValueError):
        hold = 8.0
    return enabled, show_elapsed, min(60.0, max(0.0, hold))


def config_for_display(display: Mapping[str, Any] | None) -> tuple[bool, bool, float]:
    """``(enabled, show_elapsed, hold_seconds)`` from ``display.subconscious_indicator``."""
    return _display_config(display)


def _elapsed(ms: Any) -> str:
    try:
        seconds = max(0.0, float(ms) / 1000.0)
    except (TypeError, ValueError):
        return ""
    if seconds >= 60.0:
        return f"{int(seconds // 60)}m{int(seconds % 60):02d}s"
    return f"{seconds:.1f}s"


def render_status(payload: Mapping[str, Any] | None, *,
                  show_elapsed: bool = True) -> str:
    """Return the footer text for one status payload, or ``""`` for an unknown state.

    No payload field is ever copied verbatim except the fixed state label: the event is
    UI-only and must not become a path for document text, source paths, or model output.
    """
    if not isinstance(payload, Mapping):
        return ""
    state = str(payload.get("state") or "").strip().lower()
    label = _LABELS.get(state)
    if not label:
        return ""
    if state == "insight" and payload.get("shadow"):
        label = "Insight ready (shadow)"
    elif state == "insight" and payload.get("delivered") is False:
        label = "Insight ready"
    text = f"{ICON} {label}"
    if show_elapsed and state in TERMINAL_STATES:
        elapsed = _elapsed(payload.get("elapsed_ms"))
        if elapsed:
            text += f" · {elapsed}"
    return text


def is_active(payload: Mapping[str, Any] | None) -> bool:
    return isinstance(payload, Mapping) and str(payload.get("state") or "").lower() in ACTIVE_STATES


def state_of(payload: Mapping[str, Any] | None) -> str:
    return str(payload.get("state") or "").strip().lower() if isinstance(payload, Mapping) else ""
