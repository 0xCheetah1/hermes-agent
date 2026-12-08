"""Recognition panel: telemetry reads, icon state, rendering, per-profile prefs, feedback, no render I/O."""
import json
import sqlite3
import time

import pytest

from hermes_cli import recognition_panel as P

SCHEMA = """CREATE TABLE decisions (id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL, session_id TEXT, tool TEXT,
fingerprint TEXT, decision TEXT, cue_id TEXT, doc_key TEXT, score REAL, fts REAL, vec REAL, latency_ms REAL, detail TEXT);
CREATE TABLE feedback (decision_id INTEGER PRIMARY KEY, verdict TEXT NOT NULL, ts REAL NOT NULL);"""


def make_db(path, rows):
    conn = sqlite3.connect(path)
    conn.executescript(SCHEMA)
    for r in rows:
        conn.execute("INSERT INTO decisions(ts,session_id,tool,fingerprint,decision,cue_id,doc_key,score,fts,vec,latency_ms,detail)"
                     " VALUES (?,?,?,?,?,?,?,?,?,?,?,?)", r)
    conn.commit(); conn.close()
    return path


def row(sess="s1", decision="injected", vec=0.62, lat=150.0, ago=1.0, profile="naruto", **detail):
    d = {"profile": profile, **detail}
    return (time.time() - ago, sess, "terminal", "fp", decision, "c1", "h1-kg/x.md", vec, 0.0, vec, lat, json.dumps(d))


def test_snapshot_is_session_scoped_and_counts_only_real_rows(tmp_path):
    db = make_db(tmp_path / "r.sqlite", [
        row("s1", concept="IDOR", hint="[associative recall] IDOR"), row("s1", "injected_cached"),
        row("s1", "timeout", vec=0, lat=600), row("s2", "injected"), row("s2", "injected")])
    snap = P.read_snapshot(db, "s1", "naruto")
    assert snap["ok"] and snap["delivered"] == 2 and snap["cached"] == 1
    assert snap["counts"]["timeout"] == 1
    assert all(e["id"] for e in snap["events"]) and len(snap["events"]) == 3     # s2 rows never leak in
    assert snap["profile_24h"]["delivered"] == 4 and snap["profile_24h"]["timeouts"] == 1
    other = P.read_snapshot(db, "s1", "madara")                                   # profile isolation on the 24h line
    assert other["profile_24h"]["delivered"] == 0


def test_missing_or_unreadable_db_is_reported_not_faked(tmp_path):
    snap = P.read_snapshot(tmp_path / "none.sqlite", "s", "default")
    assert not snap["ok"] and snap["delivered"] == 0 and snap["last_score"] is None
    bad = tmp_path / "bad.sqlite"; bad.write_text("not a database")
    assert not P.read_snapshot(bad, "s", "default")["ok"]


@pytest.mark.parametrize("decision,age,sub,expected", [
    ("injected", 100, False, "grey"), ("injected", 2, False, "green"), ("injected", 2, True, "yellow"),
    ("error", 3, True, "red"), ("timeout", 3, False, "red"), ("error", 100, False, "grey")])
def test_brain_state_priority(tmp_path, decision, age, sub, expected):
    db = make_db(tmp_path / "r.sqlite", [row("s1", decision, ago=age)])
    assert P.brain_state(P.read_snapshot(db, "s1", "naruto"), sub) == expected


def test_unreadable_telemetry_turns_icon_red(tmp_path):
    bad = tmp_path / "bad.sqlite"; bad.write_text("garbage")
    assert P.brain_state(P.read_snapshot(bad, "s", "p"), False) == "red"


def text_of(lines):
    return "\n".join("".join(t for _, t in line) for line in lines)


def test_compact_panel_size_and_contents(tmp_path):
    db = make_db(tmp_path / "r.sqlite", [row(vec=0.62), row("s1", "injected_cached")])
    lines = P.render_lines(P.read_snapshot(db, "s1", "naruto"), "compact", 120, 40, (False, ""))
    assert len(lines) == 3                                   # floats over the footer's top three rows
    widths = {sum(len(t) for _, t in l) for l in lines}
    assert max(widths) <= P.COMPACT_W + 2
    txt = text_of(lines)
    assert "0.62" in txt and "hints" in txt and "subcon idle" in txt and "150ms" in txt


def test_no_telemetry_shows_dashes_not_numbers(tmp_path):
    lines = P.render_lines(P.read_snapshot(tmp_path / "x", "s", "p"), "compact", 120, 40, (None, ""))
    txt = text_of(lines)
    assert "subcon n/a" in txt and "—" in txt and "0.00" not in txt


def test_narrow_terminal_collapses_to_icon_only(tmp_path):
    db = make_db(tmp_path / "r.sqlite", [row()])
    snap = P.read_snapshot(db, "s1", "naruto")
    assert len(P.render_lines(snap, "compact", 70, 40, (False, ""))) == 1
    assert P.effective_mode("expanded", 100) == "compact" and P.effective_mode("expanded", 140) == "expanded"
    assert len(P.render_lines(snap, "hidden", 200, 40, (False, ""))) == 1


def test_expanded_lists_events_source_and_hint(tmp_path):
    db = make_db(tmp_path / "r.sqlite", [row(concept="Mass assignment", section="PUT /profile",
                                                 hint="[associative recall] role escalation via PUT")])
    snap = P.read_snapshot(db, "s1", "naruto")
    txt = text_of(P.render_lines(snap, "expanded", 160, 50, (True, "reasoning"), coverage=(64425, 332811)))
    assert "h1-kg/x.md" in txt and "Mass assignment" in txt and "role escalation" in txt
    assert "19%" in txt and "unreviewed" in txt and "not accuracy" in txt and "reasoning" in txt


def test_mode_is_remembered_per_profile(tmp_path, monkeypatch):
    for name, mode in (("naruto", "compact"), ("madara", "hidden")):
        home = tmp_path / name; home.mkdir()
        monkeypatch.setattr(P, "prefs_path", lambda h=home: h / "recognition_panel.json")
        P.save_mode(mode)
    for name, mode in (("naruto", "compact"), ("madara", "hidden")):
        monkeypatch.setattr(P, "prefs_path", lambda h=tmp_path / name: h / "recognition_panel.json")
        assert P.load_mode() == mode
    monkeypatch.setattr(P, "prefs_path", lambda: tmp_path / "fresh" / "recognition_panel.json")
    assert P.load_mode() == "hidden"          # off by default: the classic CLI cannot pin a corner panel


def test_feedback_roundtrip_and_clear(tmp_path):
    db = make_db(tmp_path / "r.sqlite", [row()])
    ev = P.read_snapshot(db, "s1", "naruto")["events"][0]
    assert P.write_feedback(db, ev["id"], "useful")
    assert P.read_snapshot(db, "s1", "naruto")["events"][0]["verdict"] == "useful"
    assert P.write_feedback(db, ev["id"], "irrelevant")
    assert P.read_snapshot(db, "s1", "naruto")["events"][0]["verdict"] == "irrelevant"
    assert P.write_feedback(db, ev["id"], "")
    assert P.read_snapshot(db, "s1", "naruto")["events"][0]["verdict"] == ""


def test_rendering_does_no_database_io(tmp_path, monkeypatch):
    db = make_db(tmp_path / "r.sqlite", [row()])
    snap = P.read_snapshot(db, "s1", "naruto")

    def boom(*a, **k):
        raise AssertionError("render touched sqlite")
    monkeypatch.setattr(sqlite3, "connect", boom)
    for mode in P.MODES:
        assert P.render_lines(snap, mode, 140, 40, (False, ""))


class _Base:
    def _build_tui_layout_children(self, **kw):
        from prompt_toolkit.layout import Window
        return [Window(height=1)]
    def _register_extra_tui_keybindings(self, kb, *, input_area): kb.setdefault("base", True)


class _Cli(P.CLIRecognitionPanelMixin, _Base):
    _should_exit = True        # poller exits immediately
    session_id = "s1"


def test_panel_is_a_float_over_the_footer_not_a_layout_row(tmp_path, monkeypatch):
    from prompt_toolkit.layout import FloatContainer
    monkeypatch.setattr(P, "prefs_path", lambda: tmp_path / "p.json")
    cli = _Cli()
    children = cli._build_tui_layout_children()
    assert len(children) == 1 and isinstance(children[0], FloatContainer)     # existing footer wrapped, nothing added to it
    assert len(children[0].floats) == 1                                      # the overlay box


def test_resting_modes_toggle_and_expanded_is_not_persisted(tmp_path, monkeypatch):
    monkeypatch.setattr(P, "prefs_path", lambda: tmp_path / "p.json")
    cli = _Cli()
    cli._rec_init()
    opened = []
    cli._rec_open_expanded = lambda: opened.append(1)
    assert cli._rec_mode == "hidden"                                         # default
    cli._rec_cycle_mode(); assert cli._rec_mode == "compact"
    cli._rec_cycle_mode(); assert cli._rec_mode == "hidden"
    cli._handle_recpanel_command("/recpanel compact")
    cli._handle_recpanel_command("/recpanel expanded")
    assert opened and cli._rec_mode == "compact"
    assert json.loads((tmp_path / "p.json").read_text())["mode"] == "compact"
    (tmp_path / "p.json").write_text(json.dumps({"mode": "expanded"}))
    assert P.load_mode() == "hidden"                                         # "expanded" is never a resting mode


def test_expanded_shows_agent_responses_and_silenced_repeats(tmp_path):
    db = make_db(tmp_path / "r.sqlite", [row(), row(decision="suppressed_topic", vec=0.0)])
    conn = sqlite3.connect(db)
    conn.execute("CREATE TABLE topic_ledger (id INTEGER PRIMARY KEY, session_id TEXT, status TEXT)")
    conn.executemany("INSERT INTO topic_ledger(session_id,status) VALUES ('s1',?)", [("tried_found",), ("delivered",), ("later",)])
    conn.commit(); conn.close()
    txt = text_of(P.render_lines(P.read_snapshot(db, "s1", "naruto"), "expanded", 160, 50, (False, "")))
    assert "tried 1 (found 1)" in txt and "later 1" in txt and "no reply 1" in txt and "repeats silenced 1" in txt
