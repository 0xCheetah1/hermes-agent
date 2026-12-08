"""Recognition observability panel for the classic CLI footer.

A small right-aligned panel (compact / expanded / hidden) that shows what the recognition plugin
actually did, read from its ``runtime.sqlite``. Rules this module keeps:

* Telemetry only. Every number is a row the plugin wrote; nothing is estimated or invented.
  Similarity is cosine similarity, never presented as accuracy.
* No work on the agent path or the render path. A daemon thread polls the database read-only and
  stores a snapshot; rendering only formats that snapshot (no I/O, no LLM call).
* Per profile and per session. The display mode is stored under the profile's HERMES_HOME; the
  session figures are filtered by this CLI's session id, the 24 h line by the profile name.
* Display only. Hiding the panel changes nothing about recognition, the subconscious or the
  inline ``[associative recall]`` hints and 🧠/📚 notifications, which are rendered elsewhere.
"""

from __future__ import annotations

import json
import os
import sqlite3
import statistics
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

MODES = ("compact", "expanded", "hidden")
COMPACT_W, EXPANDED_W = 30, 66
MIN_COLS_COMPACT, MIN_COLS_EXPANDED = 80, 110     # narrower terminals collapse to the icon
POLL_SECONDS, HIDDEN_POLL_SECONDS = 1.5, 4.0
DELIVERED = ("injected", "injected_cached", "doc_fallback")
GREY, GREEN, YELLOW, RED = "#808080", "#3fb950", "#d4a72c", "#f85149"
ICON_COLOR = {"grey": GREY, "green": GREEN, "yellow": YELLOW, "red": RED}
GREEN_FOR, RED_FOR = 8.0, 30.0                    # seconds an event keeps the icon green / red


# ------------------------------------------------------------------ paths and preferences
def runtime_db_path() -> Path:
    override = os.environ.get("RECOGNITION_RUNTIME_DB")
    if override:
        return Path(override).expanduser()
    home = Path(os.environ.get("RECOGNITION_HOME", "~/.hermes/recognition")).expanduser()
    return home / "runtime.sqlite"


def knowledge_db_path() -> Path:
    home = Path(os.environ.get("RECOGNITION_HOME", "~/.hermes/recognition")).expanduser()
    try:
        cfg = json.loads((home / "config.json").read_text())
        return Path(str(cfg.get("db_path") or home / "recognition.sqlite")).expanduser()
    except Exception:
        return home / "recognition.sqlite"


def profile_name() -> str:
    home = os.environ.get("HERMES_HOME", "")
    return home.rstrip("/").rsplit("/", 1)[-1] if "/profiles/" in home else "default"


def prefs_path() -> Path:
    try:
        from hermes_constants import get_hermes_home
        return Path(get_hermes_home()) / "recognition_panel.json"
    except Exception:
        return Path(os.environ.get("HERMES_HOME", "~/.hermes")).expanduser() / "recognition_panel.json"


def load_mode() -> str:
    try:
        mode = json.loads(prefs_path().read_text()).get("mode")
        return mode if mode in MODES else "compact"
    except Exception:
        return "compact"


def save_mode(mode: str) -> None:
    try:
        prefs_path().write_text(json.dumps({"mode": mode}))
    except OSError:
        pass


# ------------------------------------------------------------------ telemetry reads (poller thread only)
def _ro(path: Path, timeout: float = 0.3) -> sqlite3.Connection:
    conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=timeout)
    conn.row_factory = sqlite3.Row
    return conn


def _detail(raw: Any) -> dict:
    try:
        value = json.loads(raw or "{}")
        return value if isinstance(value, dict) else {}
    except Exception:
        return {}


def read_snapshot(db: Path, session_id: str, profile: str, now: Optional[float] = None) -> dict[str, Any]:
    """Everything the panel shows, from rows that exist. ``ok`` is False when the DB cannot be read."""
    now = now or time.time()
    snap: dict[str, Any] = {"ok": False, "error": "", "events": [], "counts": {}, "delivered": 0, "cached": 0,
                            "p50": None, "p95": None, "last_score": None, "last_ts": 0.0, "last_decision": "",
                            "profile_24h": {"delivered": 0, "timeouts": 0, "errors": 0}, "at": now}
    if not db.exists():
        snap["error"] = "no runtime.sqlite yet"
        return snap
    try:
        conn = _ro(db)
        try:
            has_fb = bool(conn.execute("SELECT 1 FROM sqlite_master WHERE name='feedback'").fetchone())
            fb = "f.verdict" if has_fb else "NULL"
            join = "LEFT JOIN feedback f ON f.decision_id=d.id" if has_fb else ""
            rows = conn.execute(
                f"SELECT d.id, d.ts, d.tool, d.decision, d.cue_id, d.doc_key, d.score, d.vec, d.latency_ms, "
                f"d.detail, {fb} AS verdict FROM decisions d {join} WHERE d.session_id=? "
                f"ORDER BY d.id DESC LIMIT 60", (session_id or "",)).fetchall()
            since = now - 86400
            for r in conn.execute("SELECT decision, count(*) n FROM decisions WHERE ts>? AND detail LIKE ? "
                                  "GROUP BY decision", (since, f'%"profile": "{profile}"%')):
                key = r["decision"]
                if key in DELIVERED:
                    snap["profile_24h"]["delivered"] += r["n"]
                elif key == "timeout":
                    snap["profile_24h"]["timeouts"] += r["n"]
                elif key == "error":
                    snap["profile_24h"]["errors"] += r["n"]
        finally:
            conn.close()
    except sqlite3.Error as exc:
        snap["error"] = f"{exc.__class__.__name__}: {exc}"[:80]
        return snap
    events: list[dict[str, Any]] = []
    lat: list[float] = []
    for r in rows:
        d = _detail(r["detail"])
        sim = float(r["vec"] or 0.0) or float(r["score"] or 0.0)
        ev = {"id": r["id"], "ts": r["ts"], "tool": r["tool"] or "", "decision": r["decision"],
              "doc": r["doc_key"] or "", "sim": sim if r["decision"] in DELIVERED or r["decision"] == "subconscious_event" else 0.0,
              "latency_ms": float(r["latency_ms"] or 0.0), "concept": d.get("concept", ""), "section": d.get("section", ""),
              "hint": d.get("hint", ""), "error": d.get("error", ""), "verdict": r["verdict"] or ""}
        events.append(ev)
        snap["counts"][ev["decision"]] = snap["counts"].get(ev["decision"], 0) + 1
        if ev["decision"] == "injected" and ev["latency_ms"] > 0 and len(lat) < 40:
            lat.append(ev["latency_ms"])
    snap["events"] = [e for e in events if e["decision"] != "subconscious_event"][:30]
    snap["delivered"] = sum(snap["counts"].get(k, 0) for k in DELIVERED)
    snap["cached"] = snap["counts"].get("injected_cached", 0)
    snap["subconscious_events"] = snap["counts"].get("subconscious_event", 0)
    if lat:
        ordered = sorted(lat)
        snap["p50"] = statistics.median(ordered)
        snap["p95"] = ordered[min(len(ordered) - 1, int(0.95 * len(ordered)))]
    delivered_events = [e for e in events if e["decision"] in DELIVERED]
    if delivered_events:
        snap["last_score"] = delivered_events[0]["sim"]
    if events:
        snap["last_ts"], snap["last_decision"] = events[0]["ts"], events[0]["decision"]
    snap["ok"] = True
    return snap


def read_coverage(db: Path) -> Optional[tuple[int, int]]:
    """(embedded cues, all cues) from the knowledge DB; slow on a cold cache, so poller-only and cached."""
    try:
        conn = _ro(db, timeout=1.0)
        try:
            return (int(conn.execute("SELECT count(*) FROM cue_vectors").fetchone()[0]),
                    int(conn.execute("SELECT count(*) FROM cues").fetchone()[0]))
        finally:
            conn.close()
    except sqlite3.Error:
        return None


def write_feedback(db: Path, decision_id: int, verdict: str) -> bool:
    """Record a manual relevance verdict (''=clear). Writes only the panel's own ``feedback`` table."""
    try:
        conn = sqlite3.connect(str(db), timeout=1.5)
        try:
            conn.execute("CREATE TABLE IF NOT EXISTS feedback (decision_id INTEGER PRIMARY KEY, "
                         "verdict TEXT NOT NULL, ts REAL NOT NULL)")
            if verdict:
                conn.execute("INSERT OR REPLACE INTO feedback(decision_id, verdict, ts) VALUES (?,?,?)",
                             (int(decision_id), verdict, time.time()))
            else:
                conn.execute("DELETE FROM feedback WHERE decision_id=?", (int(decision_id),))
            conn.commit()
            return True
        finally:
            conn.close()
    except (sqlite3.Error, ValueError):
        return False


# ------------------------------------------------------------------ state and rendering (no I/O)
def brain_state(snap: dict[str, Any], subconscious_active: bool, now: Optional[float] = None) -> str:
    """grey idle · green recognition triggered · yellow subconscious processing · red error."""
    now = now or time.time()
    last_age = now - float(snap.get("last_ts") or 0.0)
    if not snap.get("ok") and snap.get("error") and "no runtime" not in snap["error"]:
        return "red"
    if snap.get("last_decision") in ("error", "timeout") and last_age <= RED_FOR:
        return "red"
    if subconscious_active:
        return "yellow"
    if snap.get("last_decision") in DELIVERED and last_age <= GREEN_FOR:
        return "green"
    return "grey"


def _bar(sim: Optional[float], cells: int = 10) -> str:
    if sim is None:
        return "·" * cells
    filled = max(0, min(cells, round(float(sim) * cells)))
    return "█" * filled + "░" * (cells - filled)


def _fit(text: str, width: int) -> str:
    text = str(text).replace("\n", " ")
    return text if len(text) <= width else text[: max(0, width - 1)] + "…"


def _wrap(text: str, width: int, max_lines: int) -> list[str]:
    words, lines, cur = str(text).split(), [], ""
    for w in words:
        if len(cur) + len(w) + (1 if cur else 0) > width:
            lines.append(cur); cur = w
        else:
            cur = f"{cur} {w}".strip()
    if cur:
        lines.append(cur)
    if len(lines) > max_lines:
        lines = lines[:max_lines]; lines[-1] = _fit(lines[-1] + "…", width)
    return lines


Frag = list[tuple[str, str]]


def effective_mode(mode: str, cols: int) -> str:
    """Narrow terminals collapse to the icon; expanded needs more room than compact."""
    if mode == "hidden" or cols < MIN_COLS_COMPACT:
        return "hidden"
    if mode == "expanded" and cols < MIN_COLS_EXPANDED:
        return "compact"
    return mode


def render_lines(snap: dict[str, Any], mode: str, cols: int, rows: int, sub: tuple[Optional[bool], str],
                 selected: int = 0, now: Optional[float] = None, coverage: Optional[tuple[int, int]] = None) -> list[Frag]:
    """Panel body as styled lines. Pure: only formats ``snap``; each line is padded to one width."""
    now = now or time.time()
    mode = effective_mode(mode, cols)
    sub_active, sub_text = sub
    state = brain_state(snap, bool(sub_active), now)
    color = ICON_COLOR[state]
    if mode == "hidden":
        return [[(f"fg:{color}", "🧠"), (f"fg:{GREY}", " /recpanel")]]
    width = COMPACT_W if mode == "compact" else EXPANDED_W
    inner = width - 2
    lines: list[Frag] = []
    word = {"grey": "idle", "green": "triggered", "yellow": "subconscious", "red": "error"}[state]
    lines.append([(f"fg:{color} bold", "🧠 "), ("bold", "Recognition "), (f"fg:{color}", f"● {word}")])
    if not snap.get("ok"):
        lines.append([(f"fg:{RED if 'no runtime' not in snap.get('error', '') else GREY}",
                       _fit(snap.get("error") or "no telemetry", inner))])
    sim = snap.get("last_score")
    lines.append([(f"fg:{GREY}", "sim  "), (f"fg:{GREEN}", _bar(sim)),
                  ("", f" {sim:.2f}" if sim is not None else " —")])
    cached = f" ({snap['cached']} cached)" if snap.get("cached") else ""
    lines.append([(f"fg:{GREY}", "hints "), ("", f"{snap.get('delivered', 0)}{cached}")])
    if sub_active is None:
        sub_label = "n/a"
    elif sub_active:
        sub_label = _fit(sub_text or "working", inner - 8)
    else:
        sub_label = "idle"
    lines.append([(f"fg:{GREY}", "subcon "), (f"fg:{YELLOW}" if sub_active else "", sub_label)])
    p50 = snap.get("p50")
    to = snap["counts"].get("timeout", 0) if snap.get("counts") else 0
    er = snap["counts"].get("error", 0) if snap.get("counts") else 0
    lines.append([(f"fg:{GREY}", "latency "), ("", f"{p50:.0f}ms" if p50 is not None else "—"),
                  (f"fg:{GREY}", f" · {to} t/o" + (f" · {er} err" if er else ""))])
    if mode == "compact":
        lines.append([(f"fg:{GREY}", "F8/Alt+M · /recpanel <mode>")])
        return _pad(lines, width)

    # ---- expanded: session counters, coverage, recent events, selected event detail
    c = snap.get("counts", {})
    lines.append([(f"fg:{GREY}", _fit(f"session: {snap.get('delivered', 0)} delivered · {c.get('no_match', 0)} none · "
                                       f"{to} timeouts · {er} errors", inner))])
    p95 = snap.get("p95")
    cov = f"{100.0 * coverage[0] / coverage[1]:.0f}% ({coverage[0]:,}/{coverage[1]:,})" if coverage and coverage[1] else "—"
    p50_txt = f"{p50:.0f}ms" if p50 is not None else "—"
    p95_txt = f"{p95:.0f}ms" if p95 is not None else "—"
    lines.append([(f"fg:{GREY}", _fit(f"latency p50 {p50_txt} p95 {p95_txt} · vector coverage {cov}", inner))])
    day = snap.get("profile_24h", {})
    lines.append([(f"fg:{GREY}", _fit(f"profile 24h: {day.get('delivered', 0)} delivered · {day.get('timeouts', 0)} "
                                       f"timeouts · {day.get('errors', 0)} errors", inner))])
    lines.append([(f"fg:{GREY}", "─" * inner)])
    events = snap.get("events", [])
    budget = max(3, min(8, rows // 2 - len(lines) - 6))
    start = max(0, min(selected - budget + 1, len(events) - budget)) if len(events) > budget else 0
    for i in range(start, min(len(events), start + budget)):
        e = events[i]
        mark = {"useful": ("✓", GREEN), "irrelevant": ("✗", RED)}.get(e["verdict"], ("·", GREY))
        stamp = time.strftime("%H:%M:%S", time.localtime(e["ts"]))
        sim_txt = f"{e['sim']:.2f}" if e["sim"] else "  — "
        text = f"{'▸' if i == selected else ' '}{stamp} {e['decision'][:9]:9} {sim_txt} {_fit(e['tool'], 8)}"
        lines.append([(f"fg:{mark[1]}", mark[0]), ("reverse" if i == selected else "", _fit(text, inner - 1))])
    if not events:
        lines.append([(f"fg:{GREY}", "no recognition events in this session yet")])
    elif 0 <= selected < len(events):
        e = events[selected]
        lines.append([(f"fg:{GREY}", "─" * inner)])
        src = e["doc"] + (f" §{e['section']}" if e["section"] else "")
        if src.strip():
            lines.append([(f"fg:{GREY}", "source "), ("", _fit(src, inner - 7))])
        if e["concept"]:
            lines.append([(f"fg:{GREY}", "cue    "), ("", _fit(e["concept"], inner - 7))])
        if e["error"]:
            lines.append([(f"fg:{RED}", _fit(e["error"], inner))])
        for text in _wrap(e["hint"], inner - 2, 3):
            lines.append([("", " " + text)])
        verdict = e["verdict"] or "unreviewed"
        lines.append([(f"fg:{GREY}", _fit(f"{verdict} · similarity is not accuracy · /recpanel useful|irrelevant", inner))])
    return _pad(lines, width)


def _pad(lines: list[Frag], width: int) -> list[Frag]:
    try:
        from prompt_toolkit.utils import get_cwidth as cw
    except Exception:
        cw = len
    out = []
    for frags in lines:
        used = sum(cw(t) for _, t in frags)
        out.append(list(frags) + ([("", " " * (width - used))] if used < width else []))
    return out


# ------------------------------------------------------------------ the CLI mixin
class CLIRecognitionPanelMixin:
    """Adds the panel through the existing ``_get_extra_tui_widgets`` / keybinding extension hooks."""

    _rec_state_ready = False

    def _rec_init(self) -> None:
        if self._rec_state_ready:
            return
        self._rec_mode = load_mode()
        self._rec_snap: dict[str, Any] = {"ok": False, "error": "no runtime.sqlite yet (starting)", "events": [],
                                          "counts": {}, "at": 0.0}
        self._rec_coverage: Optional[tuple[int, int]] = None
        self._rec_cov_at = 0.0
        self._rec_selected = 0
        self._rec_state_ready = True
        threading.Thread(target=self._rec_poll_loop, name="recognition-panel", daemon=True).start()

    # -- poller (own thread; never touches the agent or the renderer)
    def _rec_poll_loop(self) -> None:
        last = None
        while not getattr(self, "_should_exit", False):
            try:
                snap = read_snapshot(runtime_db_path(), str(getattr(self, "session_id", "") or ""), profile_name())
                if time.time() - self._rec_cov_at > 3600:
                    self._rec_cov_at = time.time()          # slow on a cold 9 GB DB: never block snapshots
                    threading.Thread(target=self._rec_refresh_coverage, name="recognition-panel-cov", daemon=True).start()
                key = json.dumps([snap.get("events", [])[:12], snap.get("counts"), snap.get("ok"), snap.get("error")],
                                 sort_keys=True, default=str)
                self._rec_snap = snap
                if key != last:
                    last = key
                    self._rec_selected = min(self._rec_selected, max(0, len(snap.get("events", [])) - 1))
                    invalidate = getattr(self, "_invalidate", None)
                    if callable(invalidate):
                        invalidate(min_interval=0.5)
            except Exception:
                pass
            time.sleep(HIDDEN_POLL_SECONDS if self._rec_mode == "hidden" else POLL_SECONDS)

    def _rec_refresh_coverage(self) -> None:
        self._rec_coverage = read_coverage(knowledge_db_path()) or self._rec_coverage

    # -- rendering helpers (called from prompt_toolkit; no I/O)
    def _rec_size(self) -> tuple[int, int]:
        try:
            from prompt_toolkit.application import get_app
            size = get_app().output.get_size()
            return size.columns, size.rows
        except Exception:
            import shutil
            size = shutil.get_terminal_size((100, 30))
            return size.columns, size.lines

    def _rec_sub(self) -> tuple[Optional[bool], str]:
        check = getattr(self, "_subconscious_activity_active", None)   # present when the subconscious status line exists
        if not callable(check):
            return None, ""
        try:
            active = bool(check())
        except Exception:
            return None, ""
        return active, str(getattr(self, "_subconscious_activity_text", "") or "")

    def _rec_lines(self) -> list[Frag]:
        cols, rows = self._rec_size()
        return render_lines(self._rec_snap, self._rec_mode, cols, rows, self._rec_sub(), self._rec_selected,
                            coverage=self._rec_coverage)

    def _rec_fragments(self):
        out: Frag = []
        for i, line in enumerate(self._rec_lines()):
            if i:
                out.append(("", "\n"))
            out.extend(line)
        return out

    def _rec_height(self):
        from prompt_toolkit.layout.dimension import Dimension
        return Dimension.exact(max(1, len(self._rec_lines())))

    # -- extension hooks
    def _get_extra_tui_widgets(self) -> list:
        extra = super()._get_extra_tui_widgets()
        try:
            from prompt_toolkit.layout import Window, WindowAlign
            from prompt_toolkit.layout.controls import FormattedTextControl
            self._rec_init()
            widget = Window(FormattedTextControl(self._rec_fragments), height=self._rec_height,
                            align=WindowAlign.RIGHT, wrap_lines=False)
            return [widget, *extra]
        except Exception:        # a broken panel must never take the CLI down
            return extra

    def _register_extra_tui_keybindings(self, kb, *, input_area) -> None:
        super()._register_extra_tui_keybindings(kb, input_area=input_area)
        from prompt_toolkit.filters import Condition
        idle = Condition(lambda: not (getattr(self, "_clarify_state", None) or getattr(self, "_approval_state", None)))
        # F8 is swallowed by some terminals/multiplexers; Alt+M (Esc then m) is the portable fallback.
        kb.add("f8", filter=idle)(lambda event: self._rec_cycle_mode())
        kb.add("escape", "m", filter=idle)(lambda event: self._rec_cycle_mode())
        kb.add("f9", filter=idle)(lambda event: self._rec_next_event())

    # -- actions
    def _rec_set_mode(self, mode: str) -> None:
        self._rec_init()
        self._rec_mode = mode
        save_mode(mode)
        invalidate = getattr(self, "_invalidate", None)
        if callable(invalidate):
            invalidate(min_interval=0.0)

    def _rec_cycle_mode(self) -> None:
        self._rec_init()
        self._rec_set_mode(MODES[(MODES.index(self._rec_mode) + 1) % len(MODES)])

    def _rec_next_event(self) -> None:
        self._rec_init()
        n = len(self._rec_snap.get("events", []))
        if n:
            self._rec_selected = (self._rec_selected + 1) % n
            invalidate = getattr(self, "_invalidate", None)
            if callable(invalidate):
                invalidate(min_interval=0.0)

    def _rec_mark(self, verdict: str) -> str:
        events = self._rec_snap.get("events", [])
        if not events or not (0 <= self._rec_selected < len(events)):
            return "no event selected"
        event = events[self._rec_selected]
        threading.Thread(target=write_feedback, args=(runtime_db_path(), event["id"], verdict), daemon=True).start()
        event["verdict"] = verdict          # optimistic display; the next poll shows the stored value
        return f"event #{event['id']}: {verdict or 'cleared'}"

    def _handle_recpanel_command(self, cmd: str) -> None:
        """/recpanel [compact|expanded|hidden|toggle|next|useful|irrelevant|clear]"""
        self._rec_init()
        arg = (cmd.split(None, 1)[1].strip().lower() if len(cmd.split(None, 1)) > 1 else "toggle")
        if arg in MODES:
            self._rec_set_mode(arg); msg = f"recognition panel: {arg}"
        elif arg == "toggle":
            self._rec_cycle_mode(); msg = f"recognition panel: {self._rec_mode}"
        elif arg == "next":
            self._rec_next_event(); msg = "next event"
        elif arg in ("useful", "irrelevant"):
            msg = self._rec_mark(arg)
        elif arg == "clear":
            msg = self._rec_mark("")
        else:
            msg = "usage: /recpanel [compact|expanded|hidden|toggle|next|useful|irrelevant|clear]"
        try:
            from cli import _cprint
            _cprint(msg)
        except Exception:
            pass
