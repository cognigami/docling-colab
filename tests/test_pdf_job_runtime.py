import io
import json
import tempfile
import threading
import unittest
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import Mock, patch
from zipfile import ZipFile

from scripts.pdf_job_runtime import (
    AdmissionStopped,
    CommandFailed,
    CommandRunner,
    RuntimeBudget,
    budget_limits,
    command_failure_signal,
    owned_runtime_seconds,
    page_features,
    route_page,
)
from scripts.pdf_job_store import JobStore


class RuntimeTests(unittest.TestCase):
    def setUp(self):
        root = Path(".cache/tests")
        root.mkdir(parents=True, exist_ok=True)
        temporary = tempfile.TemporaryDirectory(dir=root)
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).absolute()
        (self.root / "jobs").mkdir()
        (self.root / "output").mkdir()
        self.store = JobStore.create(
            self.root / "jobs",
            "runtime-test",
            {
                "output": str(self.root / "output"),
                "max_runtime_seconds": 600,
                "max_total_tokens": 100000,
            },
        )

    def test_command_uses_no_shell_or_process_signals_and_hides_auth_output(self):
        process = Mock(returncode=1)
        process.stdout = io.StringIO("private auth URL\n")
        process.stderr = io.StringIO("private credential")
        process.wait.return_value = 1
        with (
            patch(
                "scripts.pdf_job_runtime.subprocess.Popen", return_value=process
            ) as spawn,
            self.assertRaises(CommandFailed),
        ):
            CommandRunner(self.store)(["known-program", "argument with spaces"], "test")
        self.assertEqual(
            spawn.call_args.args[0], ["known-program", "argument with spaces"]
        )
        self.assertNotIn("shell", spawn.call_args.kwargs)
        self.assertNotIn("timeout", spawn.call_args.kwargs)
        process.kill.assert_not_called()
        process.terminate.assert_not_called()
        log = (self.root / "output/job.log").read_text()
        self.assertNotIn("private", log)
        self.assertEqual(self.store.events()[-1]["kind"], "command_failed")

    def test_heartbeat_is_drained_before_terminal_line(self):
        heard = threading.Event()
        real_event = self.store.event

        def event(kind, *args, **kwargs):
            result = real_event(kind, *args, **kwargs)
            if kind == "heartbeat":
                heard.set()
            return result

        process = Mock(returncode=0)

        def wait():
            self.assertTrue(heard.wait(2))
            return 0

        process.stdout = io.StringIO("safe result")
        process.stderr = io.StringIO("")
        process.wait.side_effect = wait
        with (
            patch.object(self.store, "event", side_effect=event),
            patch("scripts.pdf_job_runtime.subprocess.Popen", return_value=process),
        ):
            self.assertEqual(
                CommandRunner(self.store, heartbeat_seconds=0.01)(["program"], "work"),
                "safe result",
            )
        self.store.set_state("COMPLETE", "Complete")
        self.assertTrue(
            (self.root / "output/job.log").read_text().endswith("Complete\n")
        )

    def test_stopped_admission_still_allows_owned_cleanup(self):
        stopped = threading.Event()
        stopped.set()
        runner = CommandRunner(self.store, stopped)
        with patch("scripts.pdf_job_runtime.subprocess.Popen") as spawn:
            with self.assertRaises(AdmissionStopped):
                runner(["program"], "extract")
            spawn.assert_not_called()
            process = Mock(returncode=0)
            process.stdout = io.StringIO("stopped")
            process.stderr = io.StringIO("")
            process.wait.return_value = 0
            spawn.return_value = process
            self.assertEqual(runner(["program"], "stop"), "stopped")

    def test_only_typed_remote_progress_enters_logs_and_is_not_a_checkpoint(self):
        process = Mock(returncode=0)
        process.stdout = io.StringIO(
            "private auth URL\nPROJECT: chunk_1; PREFLIGHT: {}\nPIPELINE_LOADING\nPAGE_START: 3\nPAGE_COMPLETE: 3; 2.0s\n"
        )
        process.stderr = io.StringIO("private credential")
        process.wait.return_value = 0
        with patch("scripts.pdf_job_runtime.subprocess.Popen", return_value=process):
            CommandRunner(self.store)(["program"], "extract")
        events = self.store.events(page=3)
        self.assertEqual(len(events), 2)
        self.assertFalse(events[-1]["data"]["durable"])
        self.assertEqual(self.store.summary()["checkpoints"], 0)
        log = (self.root / "output/job.log").read_text()
        self.assertNotIn("private", log)
        self.assertIn("awaiting durable checkpoint", log)

    def test_budget_counts_ownership_intervals_not_paused_time(self):
        rows = [
            {
                "id": 1,
                "kind": "remote",
                "timestamp": "2026-01-01T00:00:00+00:00",
                "data": {},
            },
            {
                "id": 2,
                "kind": "remote",
                "timestamp": "2026-01-01T00:00:10+00:00",
                "data": {},
            },
            {
                "id": 3,
                "kind": "remote_cleared",
                "timestamp": "2026-01-01T00:00:30+00:00",
                "data": {},
            },
            {
                "id": 4,
                "kind": "remote",
                "timestamp": "2026-01-01T01:00:00+00:00",
                "data": {},
            },
            {
                "id": 5,
                "kind": "budget_grant",
                "timestamp": "2026-01-01T01:00:00+00:00",
                "data": {"runtime_seconds": 60, "tokens": 500},
            },
        ]
        fake = Mock()
        fake.events.side_effect = lambda after=0, limit=200: [
            r for r in rows if r["id"] > after
        ]
        fake.spec.return_value = {
            "max_runtime_seconds": 600,
            "max_total_tokens": 100000,
        }
        now = datetime(2026, 1, 1, 1, 0, 5, tzinfo=UTC)
        self.assertEqual(owned_runtime_seconds(fake, now), 35)
        self.assertEqual(budget_limits(fake), (660, 100500))

    def test_cancel_watchdog_only_uses_backend_provider_stop(self):
        self.store.set_remote("owned", "endpoint")
        self.store.request("cancel")
        stopped = threading.Event()
        backend = Mock()

        def stop():
            self.store.clear_remote()
            stopped.set()

        backend.stop.side_effect = stop
        runner = CommandRunner(self.store)
        with RuntimeBudget(self.store, backend, runner, interval=0.01):
            self.assertTrue(stopped.wait(2))
        backend.stop.assert_called_once()
        self.assertTrue(runner.stopped.is_set())
        self.assertIsNone(self.store.remote())

    def test_stream_callback_is_ordered_and_assignment_retry_is_forced_off(self):
        process = Mock(returncode=0)
        process.stdout = io.StringIO("first\nsecond\n")
        process.stderr = io.StringIO("private auth detail")
        process.wait.return_value = 0
        runner = CommandRunner(self.store)
        seen = []
        with patch(
            "scripts.pdf_job_runtime.subprocess.Popen", return_value=process
        ) as spawn:
            runner.stream(["program"], "extract_stream", seen.append)
        self.assertEqual(seen, ["first\n", "second\n"])
        self.assertEqual(spawn.call_args.kwargs["env"]["COLAB_CLI_ASSIGN_RETRIES"], "0")
        self.assertIs(runner.assignment_retries_disabled, True)
        self.assertNotIn("private auth", (self.root / "output/job.log").read_text())

    def test_stream_callback_failure_is_not_hidden_or_retried(self):
        process = Mock(returncode=0)
        process.stdout = io.StringIO("first\nsecond\n")
        process.stderr = io.StringIO("")
        process.wait.return_value = 0
        callback = Mock(side_effect=ValueError("bad checkpoint"))
        with (
            patch("scripts.pdf_job_runtime.subprocess.Popen", return_value=process),
            self.assertRaises(ValueError),
        ):
            CommandRunner(self.store).stream(["program"], "extract_stream", callback)
        callback.assert_called_once()
        process.kill.assert_not_called()

    def test_only_exact_allocate_refusal_marker_can_assert_single_post_refusal(self):
        marker = "[colab] Allocation refused (precondition failed). temporary usage or capacity limit"
        self.assertEqual(
            command_failure_signal("allocate", "", marker)[0], "allocation_refused"
        )
        self.assertNotEqual(
            command_failure_signal("install", "", marker)[0], "allocation_refused"
        )
        self.assertEqual(
            command_failure_signal(
                "allocate", "", "request timed out; outcome unknown"
            )[0],
            "unknown",
        )

    def test_reclamation_hint_can_cover_transfer_or_setup_but_is_not_ownership_proof(
        self,
    ):
        for stage in ("checkpoint_ack", "install", "upload", "probe"):
            self.assertEqual(
                command_failure_signal(stage, "", "backend not found")[0],
                "runtime_disconnected",
            )

    def test_stall_safeguard_is_not_a_fabricated_free_tier_budget(self):
        self.store.set_remote("owned", "endpoint")
        runner = CommandRunner(self.store)
        runner.last_progress = -1e9
        backend = Mock()
        stopped = threading.Event()

        def stop():
            self.store.clear_remote()
            stopped.set()

        backend.stop.side_effect = stop
        with RuntimeBudget(self.store, backend, runner, interval=0.01) as guard:
            self.assertTrue(stopped.wait(2))
        self.assertTrue(guard.stalled)
        self.assertFalse(guard.exhausted)

    def test_metadata_selection_is_conservative_and_overridable(self):
        spec = {
            "review": "auto",
            "force_review": [],
            "skip_review": [],
            "native_text_chars": {"1": 500},
        }
        clean = {"pictures": 0, "tables": 0, "structure_seen": True}
        text = "A complete readable native paragraph."
        self.assertFalse(route_page(1, text, clean, spec)["selected"])
        self.assertTrue(
            route_page(1, text, {**clean, "pictures": 1, "confidence": 1.0}, spec)[
                "selected"
            ]
        )
        self.assertTrue(
            route_page(1, text, {**clean, "tables": 1}, spec)["preserve_baseline"]
        )
        self.assertFalse(
            route_page(1, text, {**clean, "structure_seen": False}, spec)["selected"]
        )
        spec["native_text_chars"]["1"] = 0
        self.assertFalse(route_page(1, text, clean, spec)["selected"])
        self.assertTrue(
            route_page(1, "garbled\ufffd text in the document", clean, spec)["selected"]
        )
        self.assertFalse(
            route_page(1, "", {**clean, "uniform": True}, spec)["selected"]
        )
        spec["force_review"] = [1]
        self.assertTrue(route_page(1, text, clean, spec)["selected"])
        spec["skip_review"] = [1]
        self.assertFalse(
            route_page(1, text, {**clean, "pictures": 1}, spec)["selected"]
        )

    def test_picture_routing_ignores_tiny_and_margin_regions_not_large_figures(self):
        def picture(box):
            return {
                "prov": [
                    {
                        "page_no": 1,
                        "bbox": dict(zip(("l", "r", "t", "b"), box))
                        | {"coord_origin": "TOPLEFT"},
                    }
                ]
            }

        pictures = [
            picture(box)
            for box in (
                (49, 51, 49, 51),
                (20, 60, 2, 12),
                (10, 90, 88, 99),
                (20, 70, 30, 70),
                (0, 100, 0, 30),
            )
        ] + [{}]
        archive = self.root / "geometry.zip"
        with ZipFile(archive, "w") as zipped:
            zipped.writestr(
                "pages/page_0001.json",
                json.dumps(
                    {
                        "body": {},
                        "pictures": pictures,
                        "tables": [],
                        "pages": {"1": {"size": {"width": 100, "height": 100}}},
                    }
                ),
            )
        feature = page_features(archive, [1])[1]
        self.assertEqual(feature["pictures"], 6)
        self.assertEqual(feature["meaningful_pictures"], 2)
        self.assertEqual(feature["unlocated_pictures"], 1)
        spec = {
            "review": "auto",
            "force_review": [],
            "skip_review": [],
            "native_text_chars": {"1": 0},
        }
        self.assertTrue(
            route_page(1, "Readable OCR text that is long enough.", feature, spec)[
                "selected"
            ]
        )
        feature["meaningful_pictures"] = 0
        self.assertFalse(
            route_page(1, "Readable OCR text that is long enough.", feature, spec)[
                "selected"
            ]
        )

    def test_recognition_metadata_missing_or_malformed_is_recorded(self):
        archive = self.root / "diagnostics.zip"
        with ZipFile(archive, "w") as zipped:
            zipped.writestr(
                "project/pages/page_0001.json",
                json.dumps({"body": {}, "pictures": [{}], "tables": []}),
            )
        result = page_features(archive, [1, 2])
        self.assertEqual(result[1]["pictures"], 1)
        self.assertTrue(result[1]["structure_seen"])
        self.assertFalse(result[2]["structure_seen"])
        with ZipFile(archive, "w") as zipped:
            zipped.writestr(
                "pages/page_0001.json",
                json.dumps({"body": {}, "pictures": "bad", "tables": []}),
            )
        with self.assertRaises(ValueError):
            page_features(archive, [1])
