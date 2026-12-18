"""Offline checkpoint/Contents-ACK protocol; no authentication or model inference."""

import builtins
import json
import os
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch
from zipfile import ZipFile

from scripts import extract_document as job
from tests import test_batches as batches
from tests import test_extract_document as legacy
from tests import test_standard_pipeline as standard


class FakeClock:
    def __init__(self, on_sleep=None):
        self.now = 0.0
        self.sleeps = []
        self.on_sleep = on_sleep

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.now += seconds
        if self.on_sleep is not None:
            self.on_sleep()


class ControlTests(legacy.LocalFiles):
    def setUp(self):
        super().setUp()
        self.control = self.root / "c0000.json"

    def test_exact_actions_and_delayed_public_filesystem_upload(self):
        for action in ("continue", "pause", "cancel"):
            with self.subTest(action=action):
                self.control.unlink(missing_ok=True)

                clock = FakeClock()

                def upload(clock=clock, action=action):
                    if len(clock.sleeps) == 3:
                        self.control.write_text(json.dumps({"action": action}))

                clock.on_sleep = upload
                self.assertEqual(
                    job.wait_for_control(self.control, clock=clock, sleep=clock.sleep),
                    action,
                )
                self.assertEqual(clock.sleeps, [0.2, 0.2, 0.2])

    def test_empty_and_partial_uploads_wait_for_complete_exact_actions(self):
        for action in ("continue", "pause", "cancel"):
            with self.subTest(action=action):
                complete = json.dumps({"action": action})
                stages = ["", "{", '{"action":', complete[:-2], complete]
                self.control.write_text(stages[0])
                clock = FakeClock()

                def upload(clock=clock, stages=stages):
                    self.control.write_text(stages[len(clock.sleeps)])

                clock.on_sleep = upload
                self.assertEqual(
                    job.wait_for_control(self.control, clock=clock, sleep=clock.sleep),
                    action,
                )
                self.assertEqual(clock.sleeps, [0.2] * 4)

    def test_malformed_json_is_rejected_at_original_deadline_with_diagnostic(self):
        for text in (
            "",
            " ",
            "{",
            '{"action":"cont',
            '{"action":continue}',
            '{"action":"continue"} trailing',
        ):
            with self.subTest(text=text):
                self.control.write_text(text)
                clock = FakeClock()
                with self.assertRaisesRegex(
                    RuntimeError,
                    "Timed out.*invalid JSON.*line 1 column.*outputs retained.*no next batch",
                ) as raised:
                    job.wait_for_control(
                        self.control, timeout=0.55, clock=clock, sleep=clock.sleep
                    )
                self.assertIn(str(self.control), str(raised.exception))
                self.assertIsInstance(raised.exception.__cause__, json.JSONDecodeError)
                self.assertEqual(clock.now, 0.55)
                self.assertEqual(len(clock.sleeps), 3)
                self.assertTrue(all(0 < seconds <= 0.2 for seconds in clock.sleeps))

    def test_partial_upload_progress_does_not_reset_deadline_or_accept_late_ack(self):
        self.control.write_text("")
        stages = ["{", '{"action":', '{"action":"continue"}']
        clock = FakeClock()

        def upload():
            self.control.write_text(stages[len(clock.sleeps) - 1])

        clock.on_sleep = upload
        with self.assertRaisesRegex(RuntimeError, "Timed out.*invalid JSON"):
            job.wait_for_control(
                self.control, timeout=0.55, clock=clock, sleep=clock.sleep
            )
        self.assertEqual(clock.now, 0.55)
        self.assertEqual(len(clock.sleeps), 3)
        self.assertEqual(self.control.read_text(), '{"action":"continue"}')

    def test_decode_time_counts_against_original_deadline(self):
        self.control.write_text("")
        clock = FakeClock()

        def slow_decode(*args, **kwargs):
            clock.now += 0.1
            raise json.JSONDecodeError("Expecting value", "", 0)

        with (
            patch.object(job.json, "load", side_effect=slow_decode),
            self.assertRaisesRegex(RuntimeError, "Timed out.*invalid JSON"),
        ):
            job.wait_for_control(
                self.control, timeout=0.15, clock=clock, sleep=clock.sleep
            )
        self.assertEqual(clock.now, 0.15)
        self.assertEqual(len(clock.sleeps), 1)
        self.assertAlmostEqual(clock.sleeps[0], 0.05)

    def test_complete_json_read_at_deadline_is_not_accepted(self):
        self.control.write_text('{"action":"continue"}')
        clock = FakeClock()

        def slow_decode(*args, **kwargs):
            clock.now = 0.15
            return {"action": "continue"}

        with (
            patch.object(job.json, "load", side_effect=slow_decode),
            self.assertRaisesRegex(RuntimeError, "Timed out.*no next batch"),
        ):
            job.wait_for_control(
                self.control, timeout=0.15, clock=clock, sleep=clock.sleep
            )
        self.assertEqual(clock.now, 0.15)
        self.assertEqual(clock.sleeps, [])

    def test_extra_duplicate_and_nonstring_controls_fail_immediately(self):
        for text in (
            "null",
            "[]",
            '"continue"',
            "{}",
            '{"action":"resume"}',
            '{"action":"Continue"}',
            '{"action":null}',
            '{"action":true}',
            '{"action":[]}',
            '{"action":"continue","project":"other"}',
            '{"action":"continue","action":"pause"}',
        ):
            with self.subTest(text=text):
                self.control.write_text(text)
                clock = FakeClock()
                with self.assertRaisesRegex(
                    RuntimeError, "Invalid checkpoint acknowledgment"
                ):
                    job.wait_for_control(self.control, clock=clock, sleep=clock.sleep)
                self.assertEqual(clock.sleeps, [])
        self.control.write_bytes(b"\xff")
        with self.assertRaisesRegex(RuntimeError, "Invalid checkpoint acknowledgment"):
            job.wait_for_control(self.control)

    def test_missing_ack_is_bounded_to_120_seconds_without_real_waiting(self):
        clock = FakeClock()
        with self.assertRaisesRegex(
            RuntimeError, "Timed out.*outputs retained.*no next batch"
        ):
            job.wait_for_control(self.control, clock=clock, sleep=clock.sleep)
        self.assertEqual(clock.now, 120.0)
        self.assertTrue(all(0 < seconds <= 0.2 for seconds in clock.sleeps))
        self.assertLessEqual(len(clock.sleeps), 601)
        for timeout in (0, -1, 121, float("inf"), float("nan")):
            with self.subTest(timeout=timeout), self.assertRaises(ValueError):
                job.wait_for_control(self.control, timeout=timeout)

    def test_directory_or_symlink_is_not_an_ack(self):
        self.control.mkdir()
        with self.assertRaisesRegex(RuntimeError, "Invalid checkpoint acknowledgment"):
            job.wait_for_control(self.control)
        self.control.rmdir()
        target = self.root / "other.json"
        target.write_text('{"action":"continue"}')
        self.control.symlink_to(target)
        with self.assertRaisesRegex(RuntimeError, "symlink"):
            job.wait_for_control(self.control)
        self.assertEqual(target.read_text(), '{"action":"continue"}')


class StreamExecutionTests(batches.LocalPdf):
    # Reuse only the fake conversion boundary, not inherited nonstream tests.
    convert_page = batches.BatchExecutionTests.convert_page
    assert_batch = batches.BatchExecutionTests.assert_batch

    def setUp(self):
        super().setUp()
        standard.StandardConverterTests.setUp(self)
        sys.modules["docling.datamodel.base_models"].ConversionStatus = SimpleNamespace(
            SUCCESS="success"
        )
        self.vlm_preset.return_value = SimpleNamespace(
            model_spec=SimpleNamespace(extra_generation_config={})
        )
        self.converter.convert.side_effect = self.convert_page
        self.raw_build = job.build_converter
        self.build = self.enterContext(
            patch.object(job, "build_converter", wraps=self.raw_build)
        )
        self.control_root = self.root / "harvest-control"
        self.control_dir = self.control_root / "pilot"
        self.events = []
        original_print = builtins.print

        def observe(*args, **kwargs):
            text = str(args[0]) if args else ""
            if text.startswith("HARVEST_CHECKPOINT: "):
                self.assertIs(kwargs.get("flush"), True)
                checkpoint = json.loads(text.removeprefix("HARVEST_CHECKPOINT: "))
                self.assertEqual(set(checkpoint), {"label", "project", "pages"})
                # Both ZIPs must be sealed and readable before the event/ACK.
                project = checkpoint["project"]
                transfer = self.output_root / f".{project}-transfer.zip"
                with ZipFile(transfer) as archive:
                    self.assertIsNone(archive.testzip())
                    self.assertEqual(
                        set(archive.namelist()),
                        {
                            f"{project}/document.md",
                            *(
                                f"{project}/pages/page_{page:04d}.md"
                                for page in checkpoint["pages"]
                            ),
                        },
                    )
                    for name in archive.namelist():
                        self.assertEqual(
                            archive.read(name), (self.output_root / name).read_bytes()
                        )
                self.assertFalse((self.output_root / f".{project}-run.log").exists())
                with ZipFile(
                    self.output_root / f".{project}-diagnostics.zip"
                ) as archive:
                    self.assertIsNone(archive.testzip())
                    self.assertIn("run.log", archive.namelist())
                self.events.append(checkpoint)
            elif text.startswith("HARVEST_STOPPED: "):
                self.assertIs(kwargs.get("flush"), True)
                self.events.append(json.loads(text.removeprefix("HARVEST_STOPPED: ")))
            return original_print(*args, **kwargs)

        self.enterContext(patch("builtins.print", side_effect=observe))

    def run_stream(self, selections=None, **kwargs):
        return job.run_batches(
            self.source,
            self.output_root,
            "pilot",
            selections or [("c0000", "1"), ("c0001", "2")],
            stream=True,
            control_root=self.control_root,
            diagnostics=True,
            **kwargs,
        )

    def test_many_units_one_model_gated_until_durable_ack_then_own_cleanup(self):
        selections = [(f"c{number:04d}", str(number + 1)) for number in range(6)]
        cache = self.root / "model-cache"
        cache.mkdir()
        (cache / "weights").write_bytes(b"untouched")
        self.output_root.mkdir()
        unrelated = self.output_root / ".other-transfer.zip"
        unrelated.write_bytes(b"untouched")
        original_wait = job.wait_for_control
        waits = []

        def wait(path):
            index = len(waits)
            waits.append(path)
            expected = {
                "label": f"c{index:04d}",
                "project": f"pilot_c{index:04d}",
                "pages": [index + 1],
            }
            self.assertEqual(self.events[-1], expected)
            self.assertEqual(path, self.control_dir / f"c{index:04d}.json")
            path.write_text("")

            def upload_after_commit():
                # During every poll, no next page starts and no output is deleted.
                self.assertEqual(self.converter.convert.call_count, index + 1)
                self.assertTrue((self.output_root / expected["project"]).is_dir())
                self.assertTrue(
                    (
                        self.output_root / f".{expected['project']}-transfer.zip"
                    ).is_file()
                )
                stages = ["{", '{"action":"con', '{"action":"continue"}']
                path.write_text(stages[len(clock.sleeps) - 1])

            clock = FakeClock(upload_after_commit)
            action = original_wait(path, clock=clock, sleep=clock.sleep)
            self.assertEqual(clock.sleeps, [0.2, 0.2, 0.2])
            return action

        def build_after_control_dir(plan, seconds):
            self.assertTrue(self.control_dir.is_dir())
            return self.raw_build(plan, seconds)

        self.build.side_effect = build_after_control_dir
        with patch.object(job, "wait_for_control", side_effect=wait):
            transfers = self.run_stream(selections)
        self.assertEqual(len(transfers), 6)
        self.assertEqual(len(waits), 6)
        self.assertEqual(len(self.events), 6)
        self.build.assert_called_once()
        self.converter.initialize_pipeline.assert_called_once()
        self.assertEqual(self.converter.convert.call_count, 6)
        self.assertTrue(all(not transfer.exists() for transfer in transfers))
        for label, _ in selections:
            self.assertFalse((self.output_root / f"pilot_{label}").exists())
            self.assertFalse(
                (self.output_root / f".pilot_{label}-diagnostics.zip").exists()
            )
        self.assertEqual(unrelated.read_bytes(), b"untouched")
        self.assertEqual((cache / "weights").read_bytes(), b"untouched")
        self.assertEqual(self.source.read_bytes(), self.original)

    def test_pause_and_cancel_return_normally_without_another_page_or_cleanup(self):
        original_wait = job.wait_for_control
        for action in ("pause", "cancel"):
            with self.subTest(action=action):
                # Separate, non-overlapping project roots for each invocation.
                self.output_root = self.root / action
                self.control_root = self.root / f"{action}-controls"
                self.control_dir = self.control_root / "pilot"
                self.events.clear()
                self.converter.convert.reset_mock()

                def wait(path, action=action):
                    path.write_text(json.dumps({"action": action}))
                    return original_wait(path)

                with patch.object(job, "wait_for_control", side_effect=wait):
                    transfers = self.run_stream()
                self.assertEqual(len(transfers), 1)
                self.assertEqual(self.converter.convert.call_count, 1)
                self.assertEqual(self.events[-1], {"reason": action})
                self.assert_batch("pilot_c0000", [1], transfers[0])
                self.assertTrue(
                    (self.output_root / ".pilot_c0000-diagnostics.zip").is_file()
                )
                self.assertFalse((self.output_root / "pilot_c0001").exists())
                self.assertFalse((self.control_dir / "c0001.json").exists())

    def test_opt_out_retains_outputs_without_creating_controls_or_waiting(self):
        with patch.object(job, "wait_for_control") as wait:
            transfers = job.run_batches(
                self.source,
                self.output_root,
                "pilot",
                [("c0000", "1"), ("c0001", "2")],
                diagnostics=True,
                control_root=self.control_root,
            )
        wait.assert_not_called()
        self.assertEqual(self.events, [])
        self.assertFalse(self.control_root.exists())
        self.assertTrue(all(transfer.is_file() for transfer in transfers))
        self.build.assert_called_once()
        self.converter.initialize_pipeline.assert_called_once()

    def test_checkpoint_uses_planned_sorted_source_pages_not_label_suffix_guessing(
        self,
    ):
        with patch.object(job, "wait_for_control", return_value="pause"):
            self.run_stream([("last", "6,4"), ("first", "1-2")])
        self.assertEqual(
            self.events[0],
            {
                "label": "last",
                "project": "pilot_last",
                "pages": [4, 6],
            },
        )
        self.assertEqual(self.converter.convert.call_count, 2)
        self.build.assert_called_once()

    def test_bad_ack_and_timeout_retain_checkpoint_and_never_start_next_unit(self):
        original_wait = job.wait_for_control
        for mode in ("bad", "timeout", "malformed"):
            with self.subTest(mode=mode):
                self.output_root = self.root / mode
                self.control_root = self.root / f"{mode}-controls"
                self.control_dir = self.control_root / "pilot"
                self.events.clear()
                self.converter.convert.reset_mock()

                def wait(path, mode=mode):
                    if mode == "bad":
                        path.write_text('{"action":"continue","extra":true}')
                    elif mode == "malformed":
                        path.write_text('{"action":"con')
                    clock = FakeClock()
                    try:
                        return original_wait(path, clock=clock, sleep=clock.sleep)
                    finally:
                        self.assertEqual(clock.now, 0.0 if mode == "bad" else 120.0)

                with (
                    patch.object(job, "wait_for_control", side_effect=wait),
                    self.assertRaisesRegex(RuntimeError, "acknowledgment"),
                ):
                    self.run_stream()
                self.assertEqual(self.converter.convert.call_count, 1)
                self.assertEqual(len(self.events), 1)
                self.assert_batch(
                    "pilot_c0000", [1], self.output_root / ".pilot_c0000-transfer.zip"
                )
                self.assertFalse((self.output_root / "pilot_c0001").exists())

    def test_later_collision_and_stale_ack_block_all_loading(self):
        self.output_root.mkdir()
        collision = self.output_root / ".pilot_c0001-diagnostics.zip"
        collision.write_bytes(b"prior evidence")
        with self.assertRaises(FileExistsError):
            self.run_stream()
        self.assertFalse(self.control_root.exists())
        self.build.assert_not_called()
        collision.unlink()
        self.control_dir.mkdir(parents=True)
        stale = self.control_dir / "c0001.json"
        stale.write_text('{"action":"continue"}')
        with self.assertRaisesRegex(FileExistsError, "Previous checkpoint"):
            self.run_stream()
        self.assertEqual(stale.read_text(), '{"action":"continue"}')
        self.build.assert_not_called()
        self.assertEqual(self.events, [])

    def test_symlinked_control_directory_is_rejected_before_loading(self):
        elsewhere = self.root / "elsewhere"
        elsewhere.mkdir()
        self.control_root.symlink_to(elsewhere, target_is_directory=True)
        with self.assertRaisesRegex(FileExistsError, "must not use symlinks"):
            self.run_stream()
        self.build.assert_not_called()
        self.assertFalse((elsewhere / "pilot").exists())

    def test_failed_conversion_never_emits_checkpoint_or_waits(self):
        self.converter.convert.side_effect = RuntimeError("inference failed")
        with (
            patch.object(job, "wait_for_control") as wait,
            self.assertRaisesRegex(RuntimeError, "inference failed"),
        ):
            self.run_stream()
        wait.assert_not_called()
        self.assertEqual(self.events, [])
        self.assertTrue((self.output_root / "pilot_c0000/failure.log").exists())
        self.assertFalse((self.output_root / "pilot_c0001").exists())

    def test_diagnostic_seal_failure_never_emits_checkpoint_even_with_transfer(self):
        def fail_diagnostic(path, *args, **kwargs):
            if path.name.endswith("-diagnostics.zip"):
                raise OSError("diagnostic seal failed")
            return ZipFile(path, *args, **kwargs)

        with (
            patch.object(job, "ZipFile", side_effect=fail_diagnostic),
            patch.object(job, "wait_for_control") as wait,
            self.assertRaisesRegex(OSError, "diagnostic seal failed"),
        ):
            self.run_stream()
        wait.assert_not_called()
        self.assertEqual(self.events, [])
        self.assertTrue((self.output_root / ".pilot_c0000-transfer.zip").exists())
        self.assertTrue((self.output_root / "pilot_c0000/failure.log").exists())
        self.assertFalse((self.output_root / "pilot_c0001").exists())

    def test_continue_leaves_preexisting_tree_for_runtime_release(self):
        output = self.output_root / "pilot_c0000"
        output.mkdir(parents=True)
        source_copy = output / "source.pdf"
        source_copy.write_bytes(self.original)
        with patch.object(job, "wait_for_control", return_value="continue"):
            self.run_stream([("c0000", "1")])
        self.assertEqual(source_copy.read_bytes(), self.original)
        self.assertTrue((output / "document.md").is_file())
        self.assertTrue((self.output_root / ".pilot_c0000-transfer.zip").is_file())

    def test_continue_leaves_unexpected_tree_entry_and_archives_untouched(self):
        def host_ack(path):
            (self.output_root / "pilot_c0000" / "unknown").write_bytes(b"retain")
            return "continue"

        with patch.object(job, "wait_for_control", side_effect=host_ack):
            self.run_stream([("c0000", "1")])
        self.assertEqual(
            (self.output_root / "pilot_c0000/unknown").read_bytes(), b"retain"
        )
        self.assertTrue((self.output_root / ".pilot_c0000-transfer.zip").is_file())
        self.assertTrue((self.output_root / ".pilot_c0000-diagnostics.zip").is_file())


class StreamEntryPointTests(legacy.LocalFiles):
    def test_opt_in_passed_only_to_batch_api(self):
        with (
            patch.dict(
                os.environ,
                {
                    "DOCLING_INPUT": str(self.source),
                    "DOCLING_PROJECT": "pilot",
                    "DOCLING_BATCHES": "c0000=1;c0001=2",
                    "DOCLING_STREAM": "1",
                },
                clear=True,
            ),
            patch.object(job, "run_batches") as run,
            patch.object(job, "run_job") as single,
        ):
            job.main()
        self.assertIs(run.call_args.kwargs["stream"], True)
        self.assertEqual(
            run.call_args.kwargs["batches"], [("c0000", "1"), ("c0001", "2")]
        )
        single.assert_not_called()

    def test_explicit_zero_preserves_legacy_batch_dispatch_signature(self):
        with (
            patch.dict(
                os.environ,
                {
                    "DOCLING_INPUT": str(self.source),
                    "DOCLING_BATCHES": "c0000=1",
                    "DOCLING_STREAM": "0",
                },
                clear=True,
            ),
            patch.object(job, "run_batches") as run,
        ):
            job.main()
        self.assertNotIn("stream", run.call_args.kwargs)

    def test_invalid_opt_in_or_absent_batches_fail_before_dispatch(self):
        for settings in (
            {"DOCLING_STREAM": "1"},
            {"DOCLING_STREAM": "true", "DOCLING_BATCHES": "c0000=1"},
            {"DOCLING_STREAM": "1", "DOCLING_BATCHES": "c0000=1", "DOCLING_PAGES": "1"},
        ):
            with (
                self.subTest(settings=settings),
                patch.dict(
                    os.environ,
                    {"DOCLING_INPUT": str(self.source), **settings},
                    clear=True,
                ),
                patch.object(job, "run_batches") as run,
                patch.object(job, "run_job") as single,
                self.assertRaises(ValueError),
            ):
                job.main()
            run.assert_not_called()
            single.assert_not_called()


if __name__ == "__main__":
    unittest.main()
