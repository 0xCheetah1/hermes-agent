"""Lightweight provenance for external knowledge used by an agent.

The tracker is deliberately passive: it records a small event when a known source is
loaded, injected, delivered or retrieved, then associates later tool calls that name that
source.  It never calls a model, never writes to a prompt or tool result, and never runs
retrieval itself.

Storage reuses the profile's existing ``state.db``.  The event table is created on first
use and is read by the daily metacognitive evaluator.  If the store is locked or absent,
every operation fails open; provenance must never affect an agent turn.
"""
from __future__ import annotations

import json
import logging
import os
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional

logger = logging.getLogger(__name__)

SOURCE_META: dict[str, tuple[str, str]] = {
    "skill": ("📚", "Skill"),
    "recall": ("💡", "Recall"),
    "subconscious": ("🧠", "Subconscious"),
    "vault": ("🔍", "Vault"),
}

_SOURCE_ALIASES = {
    "skill": "skill", "skills": "skill",
    "recall": "recall", "recognition": "recall", "cue": "recall",
    "subconscious": "subconscious", "insight": "subconscious",
    "vault": "vault", "clawmem": "vault", "retrieval": "vault",
}

_DDL = """
CREATE TABLE IF NOT EXISTS knowledge_provenance (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  ts REAL NOT NULL,
  session_id TEXT NOT NULL,
  source TEXT NOT NULL,
  source_doc TEXT NOT NULL DEFAULT '',
  source_ref TEXT NOT NULL DEFAULT '',
  detail TEXT NOT NULL DEFAULT '',
  utilization TEXT NOT NULL DEFAULT 'unknown',
  evidence TEXT NOT NULL DEFAULT '',
  actions TEXT NOT NULL DEFAULT '[]'
);
CREATE INDEX IF NOT EXISTS idx_knowledge_provenance_session_ts
  ON knowledge_provenance(session_id, ts);
CREATE INDEX IF NOT EXISTS idx_knowledge_provenance_ts
  ON knowledge_provenance(ts);
"""

_LOCK = threading.RLock()
_READY: set[str] = set()
_RECENT: dict[str, list[dict[str, Any]]] = {}
_DEDUPED: dict[tuple[str, str, str, str], float] = {}
_MAX_RECENT = 64
_MAX_ACTIONS = 8
_GENERIC_NAMES = frozenset({
    "skill.md", "index.md", "readme.md", "source.md", "notes.md", "note.md",
    "overview.md", "summary.md", "main.md",
})


def _config() -> dict[str, Any]:
    try:
        from hermes_cli.config import load_config_readonly
        raw = (load_config_readonly() or {}).get("knowledge_provenance")
        return raw if isinstance(raw, dict) else {}
    except Exception:
        return {}


def enabled() -> bool:
    return bool(_config().get("enabled", True))


def show_indicators() -> bool:
    return enabled() and bool(_config().get("show_indicators", True))


def _float(cfg: Mapping[str, Any], key: str, default: float) -> float:
    try:
        return float(cfg.get(key, default))
    except (TypeError, ValueError):
        return default


def _home() -> Path:
    try:
        from hermes_constants import get_hermes_home
        return Path(get_hermes_home())
    except Exception:
        return Path(os.environ.get("HERMES_HOME", "~/.hermes")).expanduser()


def _db_path(home: Optional[Path] = None) -> Path:
    return (home or _home()) / "state.db"


def _connect(home: Optional[Path] = None) -> Optional[sqlite3.Connection]:
    path = _db_path(home)
    if not path.is_file():
        return None
    try:
        conn = sqlite3.connect(f"file:{path}?mode=rw", uri=True, timeout=1.5)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA busy_timeout=1500")
        key = str(path)
        if key not in _READY:
            conn.executescript(_DDL)
            conn.commit()
            _READY.add(key)
        return conn
    except sqlite3.Error as exc:
        logger.debug("knowledge provenance store unavailable: %s", exc)
        return None


def _db_write(sql: str, params: tuple[Any, ...], home: Optional[Path] = None) -> Any:
    with _LOCK:
        conn = _connect(home)
        if conn is None:
            return None
        try:
            cur = conn.execute(sql, params)
            conn.commit()
            return cur
        except sqlite3.Error as exc:
            logger.debug("knowledge provenance write skipped: %s", exc)
            return None
        finally:
            conn.close()


def _short(value: Any, limit: int = 500) -> str:
    text = " ".join(str(value or "").replace("\x00", "").split())
    return text[:limit]


def _display_doc(value: Any) -> str:
    """A short terminal label: the last two path components, never a full private path."""
    text = _short(value, 180)
    if not text:
        return ""
    parts = [part for part in text.replace("\\", "/").split("/") if part]
    return "/".join(parts[-2:]) if len(parts) >= 2 else parts[0] if parts else text


def normalize_source(source: Any) -> str:
    return _SOURCE_ALIASES.get(str(source or "").strip().lower(), "")


def render_indicator(payload: Mapping[str, Any] | None) -> str:
    """Return a short terminal line for a provenance event; no payload text is copied."""
    if not isinstance(payload, Mapping):
        return ""
    source = normalize_source(payload.get("source"))
    icon, label = SOURCE_META.get(source, ("", ""))
    if not icon:
        return ""
    doc = _display_doc(payload.get("doc")) or _short(payload.get("ref"), 80)
    text = f"{icon} {label}"
    if doc:
        text += f" · {doc}"
    return text


def _publish_indicator(session_id: str, source: str, source_doc: str,
                       source_ref: str) -> None:
    if not show_indicators():
        return
    icon, label = SOURCE_META.get(source, ("", ""))
    if not icon:
        return
    try:
        from gateway.session_plugin_rpc import publish_session_event
        publish_session_event(
            session_id,
            "knowledge.provenance",
            {
                "source": source,
                "icon": icon,
                "label": label,
                "doc": _display_doc(source_doc),
                "ref": _short(source_ref, 120),
            },
        )
    except Exception:
        pass


def record(
    *,
    session_id: str,
    source: str,
    source_doc: str = "",
    source_ref: str = "",
    detail: str = "",
    utilization: str = "unknown",
    evidence: str = "",
    home: Optional[Path] = None,
    ts: Optional[float] = None,
) -> Optional[int]:
    """Record one source event; returns its row id, or None when disabled/deduped/failed.

    ``source_doc`` is the path/key the agent can later name; ``source_ref`` is the skill
    name, cue id, query or insight hash.  No document text or model output is stored.
    """
    cfg = _config()
    if not cfg.get("enabled", True) or not session_id:
        return None
    source = normalize_source(source)
    if source not in SOURCE_META:
        return None
    now = float(ts if ts is not None else time.time())
    doc = _short(source_doc, 500)
    ref = _short(source_ref, 240)
    detail = _short(detail, 500)
    evidence = _short(evidence, 500)
    utilization = str(utilization or "unknown").strip().lower()
    if utilization not in {"unknown", "confirmed", "inferred", "unused"}:
        utilization = "unknown"
    dedupe = _float(cfg, "dedupe_seconds", 300.0)
    # A skill is identified by its name; slash activation and skill_view can report
    # different path spellings for the same load within one session.
    key = (str(session_id), source, "" if source == "skill" else doc, ref)
    global _DEDUPED
    with _LOCK:
        last = _DEDUPED.get(key, 0.0)
        if dedupe > 0 and now - last < dedupe:
            return None
        _DEDUPED[key] = now
        if len(_DEDUPED) > 2048:
            cutoff = now - max(60.0, dedupe * 2)
            _DEDUPED = {k: v for k, v in _DEDUPED.items() if v >= cutoff}

    cur = _db_write(
        "INSERT INTO knowledge_provenance"
        "(ts,session_id,source,source_doc,source_ref,detail,utilization,evidence,actions) "
        "VALUES (?,?,?,?,?,?,?,?,?)",
        (now, str(session_id), source, doc, ref, detail, utilization, evidence, "[]"),
        home=home,
    )
    event_id = int(cur.lastrowid) if cur is not None and cur.lastrowid is not None else None
    if event_id is None:
        return None
    event = {
        "id": event_id, "ts": now, "session_id": str(session_id), "source": source,
        "doc": doc, "ref": ref, "utilization": utilization, "actions": [],
    }
    with _LOCK:
        events = _RECENT.setdefault(str(session_id), [])
        events.append(event)
        _RECENT[str(session_id)] = events[-_MAX_RECENT:]
    _publish_indicator(str(session_id), source, doc, ref)
    return event_id


def _patterns(event: Mapping[str, Any]) -> Iterable[str]:
    seen: set[str] = set()
    for value in (event.get("doc"), event.get("ref")):
        text = str(value or "").strip()
        if len(text) < 4:
            continue
        candidates = [text]
        parts = [part for part in text.replace("\\", "/").split("/") if part]
        if len(parts) >= 2:
            candidates.append(parts[-1])
            candidates.append(parts[-2] + "/" + parts[-1])
        for candidate in candidates:
            candidate = candidate.strip().lower()
            basename = candidate.rsplit("/", 1)[-1]
            if candidate == basename and basename in _GENERIC_NAMES:
                continue
            if candidate in seen:
                continue
            if len(candidate) >= 4:
                seen.add(candidate)
    return seen


def _action_text(tool_name: str, args: Any) -> str:
    try:
        payload = json.dumps(args or {}, ensure_ascii=False, default=str)
    except Exception:
        payload = str(args or "")
    return f"{tool_name or ''}\n{payload}"[:6000].lower()


def _append_action(event: dict[str, Any], tool_name: str, evidence: str,
                   max_actions: int = _MAX_ACTIONS) -> str:
    actions = list(event.get("actions") or [])
    actions.append({
        "ts": round(time.time(), 3),
        "tool": _short(tool_name, 80),
        "evidence": _short(evidence, 220),
    })
    actions = actions[-max(1, int(max_actions)):]
    event["actions"] = actions
    return json.dumps(actions, ensure_ascii=False)


def record_action(
    *,
    session_id: str,
    tool_name: str,
    args: Any = None,
    result: Any = None,
    home: Optional[Path] = None,
) -> None:
    """Associate one tool call with a recent source event when it names that source.

    This is intentionally conservative: only an explicit path/key/name match marks an
    event ``confirmed``.  Mere temporal proximity is left for the evaluator to report as
    inferred influence, never as causation.
    """
    cfg = _config()
    if not cfg.get("enabled", True) or not cfg.get("capture_actions", True) or not session_id:
        return
    influence = _float(cfg, "influence_window_seconds", 900.0)
    max_actions = max(1, int(_float(cfg, "max_actions", 8)))
    now = time.time()
    with _LOCK:
        events = _RECENT.get(str(session_id)) or []
        if not events:
            return
        events = [event for event in events if now - float(event.get("ts") or 0.0) <= influence]
        _RECENT[str(session_id)] = events
        if not events:
            return
        text = _action_text(tool_name, args)
        for event in list(events):
            matched = next((pattern for pattern in _patterns(event) if pattern in text), "")
            if not matched:
                continue
            actions_json = _append_action(event, tool_name, f"source match: {matched}", max_actions)
            event["utilization"] = "confirmed"
            _db_write(
                "UPDATE knowledge_provenance SET utilization=?, evidence=?, actions=? "
                "WHERE id=?",
                (
                    "confirmed",
                    f"{tool_name} referenced {_short(matched, 160)}",
                    actions_json,
                    int(event["id"]),
                ),
                home=home,
            )


def record_skill_tool(
    *,
    session_id: str,
    tool_name: str,
    args: Mapping[str, Any] | None,
    result: Any,
    home: Optional[Path] = None,
) -> None:
    """Record a successful ``skill_view`` tool call (the source document is its path)."""
    if not session_id or not result:
        return
    try:
        payload = json.loads(result) if isinstance(result, str) else result
    except Exception:
        return
    if not isinstance(payload, Mapping) or not payload.get("success"):
        return
    name = str(payload.get("name") or (args or {}).get("name") or "").strip()
    doc = str(payload.get("path") or payload.get("skill_dir") or name).strip()
    record(session_id=session_id, source="skill", source_doc=doc, source_ref=name,
           detail="skill_view", utilization="confirmed", evidence="explicit skill load",
           home=home)


def _vault_doc_from_result(result: Any) -> str:
    """First source path/key from a ClawMem-style JSON result, bounded and best-effort."""
    try:
        payload = json.loads(result) if isinstance(result, str) else result
    except Exception:
        return ""
    if not isinstance(payload, Mapping):
        return ""
    candidates: list[Any] = []
    for key in ("path", "doc", "doc_key", "source", "file", "key"):
        if payload.get(key):
            candidates.append(payload[key])
    for key in ("results", "documents", "hits"):
        rows = payload.get(key)
        if isinstance(rows, list):
            for row in rows[:5]:
                if isinstance(row, Mapping):
                    for field in ("path", "doc", "doc_key", "source", "file", "key"):
                        if row.get(field):
                            candidates.append(row[field])
                            break
    return _short(candidates[0] if candidates else "", 500)


def record_vault_tool(
    *,
    session_id: str,
    tool_name: str,
    args: Mapping[str, Any] | None,
    result: Any,
    home: Optional[Path] = None,
) -> None:
    """Record a direct knowledge-vault retrieval (ClawMem MCP tool)."""
    if not session_id or "clawmem" not in str(tool_name or "").lower():
        return
    data = args if isinstance(args, dict) else {}
    doc = _vault_doc_from_result(result)
    if not doc:
        doc = str(data.get("path") or data.get("doc_key") or data.get("file") or "").strip()
    query = str(data.get("query") or data.get("q") or data.get("concept") or "").strip()
    record(session_id=session_id, source="vault", source_doc=doc, source_ref=query or tool_name,
           detail=tool_name, utilization="confirmed", evidence="explicit vault retrieval",
           home=home)


def record_vault_terminal(
    *,
    session_id: str,
    command: str,
    home: Optional[Path] = None,
) -> None:
    """Record a direct ``clawmem get/search`` invocation made through the shell."""
    if not session_id or not command:
        return
    try:
        import shlex
        tokens = shlex.split(command, posix=True)
    except Exception:
        return
    for index, token in enumerate(tokens):
        if Path(token).name != "clawmem" or index + 1 >= len(tokens):
            continue
        action = tokens[index + 1].strip().lower()
        if action not in {"get", "show", "read", "search", "query"}:
            return
        value = tokens[index + 2].strip() if index + 2 < len(tokens) else ""
        if action in {"search", "query"}:
            record(session_id=session_id, source="vault", source_doc="", source_ref=value,
                   detail=f"terminal clawmem {action}", utilization="confirmed",
                   evidence="explicit vault retrieval", home=home)
        elif value:
            record(session_id=session_id, source="vault", source_doc=value, source_ref=action,
                   detail="terminal clawmem get", utilization="confirmed",
                   evidence="explicit vault retrieval", home=home)
        return


def on_tool_result(
    *,
    session_id: str,
    tool_name: str,
    args: Any = None,
    result: Any = None,
    home: Optional[Path] = None,
) -> None:
    """Best-effort core hook for all tool results."""
    try:
        if not enabled() or not session_id:
            return
        name = str(tool_name or "")
        if name in {"skill_view", "skills_list"}:
            if name == "skill_view":
                record_skill_tool(session_id=session_id, tool_name=name, args=args, result=result, home=home)
        elif "clawmem" in name.lower():
            record_vault_tool(session_id=session_id, tool_name=name, args=args, result=result, home=home)
        elif name == "terminal":
            command = str((args or {}).get("command") or "") if isinstance(args, dict) else ""
            record_vault_terminal(session_id=session_id, command=command, home=home)
        record_action(session_id=session_id, tool_name=name, args=args, result=result, home=home)
    except Exception:
        logger.debug("knowledge provenance tool hook failed open", exc_info=True)
