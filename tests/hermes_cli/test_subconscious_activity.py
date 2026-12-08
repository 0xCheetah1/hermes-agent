"""UI-only tests for the subconscious 🧠 footer line."""
from __future__ import annotations

import queue
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from hermes_cli import subconscious_activity as activity
from hermes_cli.cli_status_bar_mixin import CLIStatusBarMixin


class _FakeCLI(CLIStatusBarMixin):
    def __init__(self):
        self._subconscious_indicator_enabled = True
        self._subconscious_indicator_show_elapsed = True
        self._subconscious_indicator_hold = 8.0
        self._subconscious_activity_text = ""
        self._subconscious_activity_started = 0.0
        self._subconscious_activity_until = 0.0
        self._subconscious_activity_timer = None
        self._spinner_text = ""
        self._tool_start_time = 0.0
        self.invalidated = 0

    def _invalidate(self, min_interval=0.25):
        self.invalidated += 1

    def _spinner_token_flow(self):
        return ""


class SubconsciousActivityTests(unittest.TestCase):
    def test_status_text_is_fixed_and_elapsed(self):
        self.assertEqual(activity.render_status({"state": "started"}),
                         "🧠 Subconscious reasoning started")
        self.assertEqual(activity.render_status({"state": "exploring"}),
                         "🧠 Knowledge exploration in progress")
        self.assertEqual(activity.render_status({"state": "insight", "elapsed_ms": 12345}),
                         "🧠 Insight delivered · 12.3s")
        self.assertEqual(activity.render_status({"state": "silent", "elapsed_ms": 8100}),
                         "🧠 Completed without useful insight · 8.1s")
        self.assertEqual(activity.render_status({"state": "failed", "elapsed_ms": 12000}),
                         "🧠 Failed · 12.0s")
        self.assertEqual(activity.render_status({"state": "cancelled", "elapsed_ms": 900}),
                         "🧠 Cancelled · 0.9s")

    def test_shadow_and_ready_are_not_claimed_as_delivered(self):
        self.assertIn("shadow", activity.render_status(
            {"state": "insight", "elapsed_ms": 1000, "shadow": True}))
        self.assertEqual(activity.render_status(
            {"state": "insight", "delivered": False, "elapsed_ms": 1000}),
            "🧠 Insight ready · 1.0s")

    def test_payload_text_is_never_copied(self):
        text = activity.render_status({"state": "insight", "elapsed_ms": 1000,
                                       "detail": "SECRET /targets/private.md"})
        self.assertNotIn("SECRET", text)
        self.assertNotIn("targets", text)

    def test_config_can_disable_and_tune_hold(self):
        self.assertEqual(activity.config_for_display(
            {"subconscious_indicator": {"enabled": False, "hold_seconds": 2.5}}),
            (False, True, 2.5))

    def test_cli_renders_activity_and_clears_terminal_result(self):
        cli = _FakeCLI()
        cli._on_subconscious_activity({"state": "started"})
        self.assertIn("🧠 Subconscious reasoning started", cli._render_spinner_text())
        cli._on_subconscious_activity({"state": "insight", "elapsed_ms": 12345})
        self.assertIn("🧠 Insight delivered · 12.3s", cli._render_spinner_text())
        cli._clear_subconscious_activity()
        self.assertEqual(cli._render_spinner_text(), "")

    def test_modern_activity_text_keeps_subconscious_line(self):
        from hermes_cli.cli_modern_layout import activity_text
        cli = _FakeCLI()
        cli._agent_running = False
        cli._command_running = False
        cli._on_subconscious_activity({"state": "exploring"})
        self.assertIn("🧠 Knowledge exploration in progress", activity_text(cli))

    def test_gateway_status_frame_reaches_the_cli(self):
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
        cli._on_subconscious_activity = lambda payload: cli.seen.append(payload)
        conn.events.put({"params": {
            "session_id": "s1", "type": "plugin.subconscious.status",
            "payload": {"state": "insight", "elapsed_ms": 12345},
        }})
        gateway_tools_notify.queue_admitted_turn(cli, store)
        self.assertEqual(cli.seen, [{"state": "insight", "elapsed_ms": 12345}])
        self.assertIn("plugin.subconscious.status", _HANDLERS)


if __name__ == "__main__":
    unittest.main()
