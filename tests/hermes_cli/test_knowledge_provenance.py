"""Tests for lightweight knowledge provenance: storage, association and UI-only paint."""
from __future__ import annotations

import sqlite3
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from agent import knowledge_provenance as provenance
from hermes_cli.cli_status_bar_mixin import CLIStatusBarMixin


class _FakeCLI(CLIStatusBarMixin):
    def __init__(self, enabled=True):
        self._knowledge_provenance_enabled = enabled
        self._knowledge_provenance_hold = 8.0
        self._knowledge_provenance_text = ""
        self._knowledge_provenance_until = 0.0
        self._knowledge_provenance_timer = None
        self._subconscious_indicator_enabled = False
        self._subconscious_activity_text = ""
        self._subconscious_activity_until = 0.0
        self._spinner_text = ""
        self._tool_start_time = 0.0
        self.invalidated = 0

    def _invalidate(self, min_interval=0.25):
        self.invalidated += 1

    def _spinner_token_flow(self):
        return ""


def _config(**overrides):
    base = {"enabled": True, "show_indicators": True, "capture_actions": True,
            "dedupe_seconds": 0.0, "hold_seconds": 8.0, "max_actions": 8}
    base.update(overrides)
    return base


class KnowledgeProvenanceTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.home = Path(self._tmp.name)
        (self.home / "state.db").touch()
        provenance._DEDUPED.clear()
        provenance._RECENT.clear()

    def tearDown(self):
        self._tmp.cleanup()

    def test_source_icons_and_display_truncation(self):
        self.assertEqual(
            provenance.render_indicator({"source": "skill", "doc": "skills/bug/api/SKILL.md"}),
            "📚 Skill · api/SKILL.md",
        )
        self.assertEqual(
            provenance.render_indicator({"source": "recall", "doc": "targets/foo/notes.md"}),
            "💡 Recall · foo/notes.md",
        )
        self.assertEqual(provenance.render_indicator({"source": "subconscious"}), "🧠 Subconscious")
        self.assertEqual(provenance.render_indicator({"source": "vault", "doc": "x.md"}), "🔍 Vault · x.md")
        self.assertEqual(provenance.render_indicator({"source": "unknown"}), "")

    def test_record_and_explicit_action_becomes_confirmed(self):
        with patch.object(provenance, "_config", return_value=_config()):
            event_id = provenance.record(
                session_id="s1", source="recall", source_doc="skills/foo/SKILL.md",
                source_ref="cue1", home=self.home,
            )
            self.assertIsNotNone(event_id)
            provenance.record_action(
                session_id="s1", tool_name="read_file",
                args={"path": "skills/foo/SKILL.md"}, home=self.home,
            )
        conn = sqlite3.connect(self.home / "state.db")
        row = conn.execute(
            "SELECT utilization,evidence,actions FROM knowledge_provenance WHERE id=?",
            (event_id,),
        ).fetchone()
        conn.close()
        self.assertEqual(row[0], "confirmed")
        self.assertIn("read_file referenced", row[1])
        self.assertIn("read_file", row[2])

    def test_dedupe_and_disabled_do_not_write(self):
        with patch.object(provenance, "_config", return_value=_config(dedupe_seconds=300)):
            first = provenance.record(session_id="s1", source="skill",
                                      source_doc="skills/a/SKILL.md", source_ref="a", home=self.home)
            second = provenance.record(session_id="s1", source="skill",
                                       source_doc="skills/a/SKILL.md", source_ref="a", home=self.home)
        self.assertIsNotNone(first)
        self.assertIsNone(second)
        with patch.object(provenance, "_config", return_value=_config(enabled=False)):
            self.assertIsNone(provenance.record(session_id="s1", source="skill",
                                                source_doc="skills/b/SKILL.md", source_ref="b",
                                                home=self.home))

    def test_ui_event_contains_no_document_text(self):
        published = []
        with patch.object(provenance, "_config", return_value=_config()), \
                patch("gateway.session_plugin_rpc.publish_session_event",
                      side_effect=lambda sid, event, payload: published.append((sid, event, payload))):
            provenance.record(
                session_id="s1", source="vault", source_doc="targets/foo/notes.md",
                source_ref="query", detail="SECRET BODY THAT MUST NOT BE PAINTED",
                home=self.home,
            )
        self.assertEqual(len(published), 1)
        sid, event, payload = published[0]
        self.assertEqual((sid, event), ("s1", "knowledge.provenance"))
        self.assertEqual(payload["source"], "vault")
        self.assertNotIn("SECRET", str(payload))

    def test_cli_paints_and_clears_source_indicator(self):
        cli = _FakeCLI()
        cli._on_knowledge_provenance({"source": "skill", "doc": "skills/foo/SKILL.md"})
        self.assertIn("📚 Skill · foo/SKILL.md", cli._render_spinner_text())
        cli._clear_knowledge_provenance()
        self.assertEqual(cli._render_spinner_text(), "")

    def test_cli_respects_disabled_indicator(self):
        cli = _FakeCLI(enabled=False)
        cli._on_knowledge_provenance({"source": "vault", "doc": "secret/notes.md"})
        self.assertEqual(cli._render_spinner_text(), "")

    def test_gateway_frame_reaches_the_cli_and_is_ui_only(self):
        import queue
        from hermes_cli import gateway_tools_notify
        from hermes_cli.gateway_agent import _HANDLERS

        class State:
            adopted = {}
            pending = []
            pending_seq = 0
            queued_inputs = {}
            recovered_seq = 0
            missed = set()

        class Conn:
            epoch = 1

            def __init__(self):
                self.events = queue.Queue()

            def state(self, _session_id):
                return State()

        conn = Conn()
        store = SimpleNamespace(connection=conn)
        cli = SimpleNamespace(session_id="s1", _pending_input=queue.Queue(), seen=[])
        cli._on_knowledge_provenance = lambda payload: cli.seen.append(payload)
        conn.events.put({"params": {
            "session_id": "s1", "type": "knowledge.provenance",
            "payload": {"source": "vault", "doc": "targets/foo/notes.md"},
        }})
        gateway_tools_notify.queue_admitted_turn(cli, store)
        self.assertEqual(cli.seen, [{"source": "vault", "doc": "targets/foo/notes.md"}])
        self.assertIn("knowledge.provenance", _HANDLERS)


if __name__ == "__main__":
    unittest.main()
