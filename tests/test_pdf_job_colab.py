"""Offline public-CLI adapter tests; fake commands never contact Colab."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

from scripts.pdf_job_colab import (
    ColabBackend,
    ColabBackendError,
    ColabCommandError,
    ColabUnavailable,
    OwnershipUnknown,
)
from scripts.pdf_job_runtime import AdmissionStopped, CommandFailed


class FakeStore:
    def __init__(self, directory, source):
        self.directory = directory
        self.configuration = {
            "source": str(source),
            "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
            "pipeline": "standard",
            "layout": "layout_egret_large",
            "page_seconds": 180,
        }
        self.identity = None
        self.attempts = []
        self.history = []

    def status(self):
        return {"id": "adapter_test"}

    def spec(self):
        return dict(self.configuration)

    def start_attempt(self, key, stage, pages):
        self.attempts.append({"key": key, "stage": stage, "pages": pages})
        return len(self.attempts)

    def finish_attempt(self, attempt, state, data=None):
        self.attempts[attempt - 1].update(state=state, data=data)

    def event(self, *args, **kwargs):
        self.history.append((args, kwargs))

    def set_remote(self, name, runtime_id=None, data=None):
        self.identity = {
            "name": name,
            "runtime_id": runtime_id,
            "data": dict(data or {}),
        }
        self.history.append(("remote", dict(self.identity)))

    def remote(self):
        return self.identity

    def clear_remote(self):
        self.history.append(("clear",))
        self.identity = None


class FakeCommand:
    def __init__(self, store):
        self.store = store
        self.calls = []
        self.name = None
        self.endpoint = "owned-endpoint"
        self.hardware = "T4"
        self.pid = 100
        self.free = 15_000_000_000
        self.total = 16_000_000_000
        self.allocated = 0
        self.reserved = 0
        self.alive = False
        self.fail = None
        self.restart_changes_pid = True
        self.stop_removes = True
        self.extra_sessions = []
        self.page_override = None
        self.unsafe_archive = False
        self.project = None
        self.pages = None
        self.probe_override = None
        self.session_override = None
        self.on_upload = None
        self.partial_download = False
        self.failure = None
        self.on_failure = None
        self.stream_env = None
        self.sealed = set()
        self.acks = []
        self.on_ack = None
        self.announcements = None
        self.omit_stopped = False
        self.after_stream = None
        self.model_loads = 0

    def stream(self, argv, stage, on_line):
        self(argv, stage)
        args = argv[6:]
        env = dict(
            value.split("=", 1)
            for index, value in enumerate(args)
            if index and args[index - 1] == "--env"
        )
        self.stream_env = env
        assert env["DOCLING_STREAM"] == "1"
        assert "DOCLING_PAGES" not in env
        self.model_loads += 1
        on_line("PIPELINE_LOADING\n")
        on_line("PIPELINE_READY\n")
        for index, chunk in enumerate(env["DOCLING_BATCHES"].split(";")):
            label, pages = chunk.split("=")
            self.project = f"{env['DOCLING_PROJECT']}_{label}"
            self.pages = list(map(int, pages.split(",")))
            # Simulate the remote seal barrier for BOTH artifacts before stdout.
            self.sealed.add(self.project)
            data = {"label": label, "project": self.project, "pages": self.pages}
            lines = (
                self.announcements(data, index)
                if self.announcements
                else ["HARVEST_CHECKPOINT: " + json.dumps(data)]
            )
            on_line("arbitrary document/auth output: never parse or persist\n")
            before = len(self.acks)
            for line in lines:
                on_line(line + "\n")
            # No next unit without the host's public HTTP upload.
            assert len(self.acks) == before + 1
            remote_path, ack = self.acks[-1]
            assert remote_path == (
                f"/content/harvest-control/{env['DOCLING_PROJECT']}/{label}.json"
            )
            if ack["action"] != "continue":
                if not self.omit_stopped:
                    on_line("HARVEST_STOPPED: " + json.dumps({"reason": ack["action"]}))
                break
        if self.after_stream:
            self.after_stream(on_line)
        return "not a protocol transcript; callbacks are authoritative"

    def row(self, name=None, endpoint=None, hardware=None, status=False):
        row = f"[{name or self.name}] {endpoint or self.endpoint} | Hardware: {hardware or self.hardware} | Shape: Standard | Variant: GPU"
        return row + (" | Status: IDLE" if status else "")

    def __call__(self, argv, stage):
        assert isinstance(argv, list) and all(isinstance(value, str) for value in argv)
        assert argv[1:6] == ["run", "--locked", "--project", str(REPO), "colab"]
        args = argv[6:]
        self.calls.append((stage, args))
        if stage == "allocate":
            assert self.store.remote()["data"]["allocation_pending"] is True
            assert self.store.remote()["runtime_id"] is None
            self.name = args[2]
            assert args == ["new", "-s", self.name, "--gpu", "T4"]
        if stage == self.fail:
            if self.on_failure:
                self.on_failure()
            if self.partial_download:
                Path(args[-1]).write_bytes(b"partial transport")
            raise self.failure or OSError("sensitive CLI output must not leak")
        if stage == "allocate":
            self.alive = True
            return "[colab] Session READY."
        if args[0] == "status":
            return self.row(status=True)
        if args[0] == "sessions":
            if self.session_override is not None:
                return self.session_override
            rows = ([self.row()] if self.alive else []) + self.extra_sessions
            return (
                "\n".join(rows)
                if rows
                else "[colab] No active sessions found on server."
            )
        if args[0] == "stop":
            assert args == ["stop", "-s", self.endpoint]
            assert self.store.remote() is not None
            if self.stop_removes:
                self.alive = False
            return "[colab] Session terminated."
        if args[0] == "restart-kernel":
            if self.restart_changes_pid:
                self.pid += 1
            return ""
        if stage == "probe":
            assert Path(args[4]) == REPO / "scripts/colab_smoke.py"
            if self.probe_override is not None:
                return self.probe_override
            memory = {
                "free": self.free,
                "total": self.total,
                "allocated": self.allocated,
                "reserved": self.reserved,
            }
            return f"[colab] Running script...\nKERNEL_PID: {self.pid}\nCUDA available: True\nGPU: Tesla T4\nCUDA_MEMORY_BYTES: {json.dumps(memory)}\nSMOKE_TEST_COMPLETE\n[colab] Complete."
        if stage == "extract":
            env = dict(
                value.split("=", 1)
                for index, value in enumerate(args)
                if index and args[index - 1] == "--env"
            )
            self.project = env["DOCLING_PROJECT"]
            self.pages = list(map(int, env["DOCLING_PAGES"].split(",")))
            return "human extraction output, not parsed"
        if stage == "upload" and self.on_upload:
            self.on_upload()
        if stage == "checkpoint_ack":
            ack = json.loads(Path(args[-2]).read_text(encoding="utf-8"))
            assert set(ack) == {"action"}
            if self.on_ack:
                self.on_ack(args[-1], ack)
            self.acks.append((args[-1], ack))
        if args[0] == "download":
            if self.stream_env is not None and not stage.startswith("recover_failure_"):
                assert self.project in self.sealed
                assert args[-2].startswith(f"/content/pdf/.{self.project}-")
            target = Path(args[-1])
            if stage.startswith("recover_failure_"):
                if target.suffix == ".zip":
                    with ZipFile(target, "x") as archive:
                        archive.writestr("run.log", "retained runner evidence")
                else:
                    with target.open("x", encoding="utf-8") as stream:
                        stream.write("retained runner evidence")
                return "Downloaded"
            with ZipFile(target, "x") as archive:
                if stage == "download_transfer":
                    pages = (
                        self.pages if self.page_override is None else self.page_override
                    )
                    combined = "\n\n".join(
                        f"<!-- Source page {page} -->\n\nPage {page}" for page in pages
                    )
                    archive.writestr(f"{self.project}/document.md", combined)
                    for page in pages:
                        archive.writestr(
                            f"{self.project}/pages/page_{page:04d}.md", f"Page {page}"
                        )
                    if self.unsafe_archive:
                        archive.writestr(f"{self.project}/../escape.md", "unsafe")
                else:
                    for page in self.pages:
                        archive.writestr(
                            f"pages/page_{page:04d}.json",
                            '{"schema_name":"DoclingDocument"}',
                        )
                        archive.writestr(
                            f"pages/page_{page:04d}.predictions.json", "{}"
                        )
            return "Downloaded"
        return "OK"


REPO = Path(__file__).resolve().parents[1]


class ColabBackendTests(unittest.TestCase):
    def setUp(self):
        fixtures = REPO / ".cache/tests"
        fixtures.mkdir(parents=True, exist_ok=True)
        self.temporary = tempfile.TemporaryDirectory(
            prefix="pdf-job-colab-", dir=fixtures
        )
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.source = self.root / "Original Source.bin"
        self.source.write_bytes(b"synthetic bytes; not PDF content")
        self.store = FakeStore(self.root, self.source)
        self.command = FakeCommand(self.store)
        self.backend = self.make_backend()

    def make_backend(self):
        return ColabBackend(
            self.store, repo=REPO, uv=Path("/configured/uv"), command=self.command
        )

    def stages(self):
        return [stage for stage, _ in self.command.calls]

    def test_constructor_has_no_commands_and_requires_executor(self):
        self.assertEqual(self.command.calls, [])
        with self.assertRaises(TypeError):
            ColabBackend(self.store, repo=REPO, uv=Path("uv"), command=None)

    def test_one_owned_t4_install_and_original_basename_upload(self):
        self.backend.ensure()
        self.backend.ensure()
        self.assertEqual(
            self.stages(),
            [
                "allocate",
                "allocation_status",
                "install",
                "upload",
                "probe",
                "reconcile_sessions",
            ],
        )
        remote = self.store.remote()
        self.assertEqual(remote["name"], "harvest_adapter_test_1")
        self.assertEqual(remote["runtime_id"], self.command.endpoint)
        self.assertEqual(
            remote["data"]["source_sha256_before"],
            remote["data"]["source_sha256_after"],
        )
        upload = self.command.calls[3][1]
        self.assertEqual(
            upload[-2:], [str(self.source), "/content/Original Source.bin"]
        )
        self.assertTrue(remote["data"]["baseline"]["context_initialized"])
        self.assertGreater(
            remote["data"]["baseline"]["memory"]["total"]
            - remote["data"]["baseline"]["memory"]["free"],
            0,
        )

    def test_explicit_pipeline_environment_and_validated_artifacts(self):
        result = self.backend.extract([2, 7], "chunk-one")
        self.assertEqual(result["pages"], [2, 7])
        self.assertTrue(result["archive"].is_file())
        self.assertTrue(result["diagnostics"].is_file())
        self.assertTrue((result["baseline_project"] / "pages/page_0007.md").is_file())
        args = next(args for stage, args in self.command.calls if stage == "extract")
        self.assertIn("DOCLING_PIPELINE=standard", args)
        self.assertIn("DOCLING_LAYOUT=layout_egret_large", args)
        self.assertIn("DOCLING_DIAGNOSTICS=1", args)
        self.assertIn("DOCLING_PAGE_SECONDS=180", args)
        self.assertIn("DOCLING_PAGES=2,7", args)
        self.assertEqual(args[args.index("--timeout") + 1], "900")
        self.assertNotIn("DOCLING_BATCHES", " ".join(args))

    def test_second_chunk_restarts_and_checks_memory_before_extractor(self):
        first = self.backend.extract([1], "same-key")
        second = self.backend.extract([2], "same-key")
        self.assertNotEqual(first["archive"], second["archive"])
        index = self.stages().index("restart")
        self.assertEqual(
            self.stages()[index : index + 3], ["restart", "probe", "extract"]
        )
        self.assertNotEqual(first["probe"]["pid"], second["probe"]["pid"])
        self.assertEqual(self.stages().count("allocate"), 1)
        self.assertEqual(self.stages().count("install"), 1)
        self.assertEqual(self.stages().count("upload"), 1)

    def test_restart_guards_block_next_model(self):
        for attribute, value in (
            ("restart_changes_pid", False),
            ("allocated", 1),
            ("reserved", 1),
            ("free", 14_000_000_000),
            ("total", 17_000_000_000),
        ):
            with self.subTest(attribute=attribute):
                # Separate fixture/store for each independently poisoned backend.
                directory = self.root / attribute
                directory.mkdir()
                store = FakeStore(directory, self.source)
                command = FakeCommand(store)
                backend = ColabBackend(store, repo=REPO, uv=Path("uv"), command=command)
                backend.extract([1], "first")
                setattr(command, attribute, value)
                with self.assertRaises(ColabBackendError):
                    backend.extract([2], "second")
                stages = [stage for stage, _ in command.calls]
                self.assertEqual(stages.count("extract"), 1)
                self.assertEqual(stages[-1], "probe")
                with self.assertRaises(ColabBackendError):
                    backend.ensure()
                self.assertEqual(stages, [stage for stage, _ in command.calls])

    def test_command_error_queues_no_probe_download_retry_or_diagnostic(self):
        self.command.fail = "extract"
        with self.assertRaises(ColabCommandError) as raised:
            self.backend.extract([1], "first")
        self.assertNotIn("sensitive", str(raised.exception))
        self.assertEqual(self.stages()[-1], "extract")
        before = list(self.command.calls)
        with self.assertRaises(ColabBackendError):
            self.backend.extract([2], "second")
        self.assertEqual(self.command.calls, before)
        self.assertEqual(self.store.attempts[-1]["state"], "UNKNOWN")
        self.backend.stop()
        self.assertEqual(
            self.stages()[-3:], ["reconcile_sessions", "stop", "stop_confirm"]
        )
        self.assertIsNone(self.store.remote())

    def test_partial_download_is_preserved_and_not_retried(self):
        self.command.fail = "download_transfer"
        self.command.partial_download = True
        with self.assertRaises(ColabCommandError):
            self.backend.extract([1], "partial")
        partial = list((self.root / "attempts").glob("*/transfer.zip"))
        self.assertEqual(len(partial), 1)
        self.assertEqual(partial[0].read_bytes(), b"partial transport")
        self.assertEqual(self.stages()[-1], "download_transfer")

    def test_failure_recovery_only_downloads_and_keeps_original_exception(self):
        self.command.fail = "extract"
        original = None
        try:
            self.backend.extract([1], "failed")
        except ColabCommandError as error:
            original = error
            before = len(self.command.calls)
            recovered = self.backend.recover_failure_evidence()
            self.assertIs(error, original)
            self.assertEqual(
                error.args,
                ("Colab command failed during extract; reconcile before continuing",),
            )
        self.assertIsNotNone(original)
        self.assertEqual(len(recovered), 3)
        self.assertTrue(all(path.is_file() for path in recovered))
        recovery_calls = self.command.calls[before:]
        self.assertEqual([args[0] for _, args in recovery_calls], ["download"] * 3)
        project = self.store.attempts[-1]["data"]["project"]
        self.assertEqual(
            [args[-2] for _, args in recovery_calls],
            [
                f"/content/pdf/.{project}-run.log",
                f"/content/pdf/.{project}-diagnostics.zip",
                f"/content/pdf/{project}/failure.log",
            ],
        )
        self.assertEqual(self.stages().count("extract"), 1)
        self.assertTrue(self.backend._poisoned)
        second = self.backend.recover_failure_evidence()
        self.assertNotEqual(recovered[0].parent, second[0].parent)
        self.assertTrue(all(path.read_bytes() for path in recovered))
        with self.assertRaises(ColabBackendError):
            self.backend.ensure()

    def test_missing_failure_file_does_not_mask_original_or_discard_partial(self):
        self.command.fail = "extract"
        with self.assertRaises(ColabCommandError):
            self.backend.extract([1], "failed")
        self.command.fail = "recover_failure_run_log"
        self.command.partial_download = True
        recovered = self.backend.recover_failure_evidence()
        self.assertEqual(
            [path.name for path in recovered], ["diagnostics.zip", "failure.log"]
        )
        partial = recovered[0].parent / "run.log"
        self.assertEqual(partial.read_bytes(), b"partial transport")
        self.assertTrue(self.backend._poisoned)
        warnings = [
            item
            for item in self.store.history
            if item[0]
            == (
                "failure_evidence_unavailable",
                "Failure evidence unavailable; original failure retained",
            )
        ]
        self.assertTrue(warnings)
        self.assertNotIn("sensitive", str(warnings))

    def test_recovery_without_failed_chunk_or_after_stop_submits_nothing(self):
        self.assertEqual(self.backend.recover_failure_evidence(), [])
        self.assertEqual(self.command.calls, [])
        self.command.fail = "extract"
        with self.assertRaises(ColabCommandError):
            self.backend.extract([1], "failed")
        self.backend.stop()
        before = list(self.command.calls)
        self.assertEqual(self.backend.recover_failure_evidence(), [])
        self.assertEqual(self.command.calls, before)

    def test_allocation_failure_has_no_project_evidence_to_recover(self):
        self.command.fail = "allocate"
        with self.assertRaises(OwnershipUnknown):
            self.backend.ensure()
        before = list(self.command.calls)
        self.assertEqual(self.backend.recover_failure_evidence(), [])
        self.assertEqual(self.command.calls, before)
        self.assertTrue(self.backend._poisoned)

    def test_closed_admission_stops_evidence_retrieval_without_replacing_failure(self):
        self.command.fail = "extract"
        with self.assertRaises(ColabCommandError):
            self.backend.extract([1], "failed")
        original_command = self.command
        admitted = []

        def closed(argv, stage):
            admitted.append((argv, stage))
            raise AdmissionStopped("private caller context")

        self.backend.command = closed
        self.assertEqual(self.backend.recover_failure_evidence(), [])
        self.assertEqual(len(admitted), 1)
        self.assertEqual(admitted[0][0][6], "download")
        self.assertTrue(self.backend._poisoned)
        self.backend.command = original_command
        self.assertEqual(self.stages()[-1], "extract")

    def test_wrong_or_missing_source_page_coverage_is_rejected(self):
        self.command.page_override = [1, 3]
        with self.assertRaisesRegex(ColabBackendError, "source page IDs"):
            self.backend.extract([1, 2], "coverage")
        self.assertEqual(self.store.attempts[-1]["state"], "UNKNOWN")
        self.assertIsNotNone(self.store.remote())

    def test_unsafe_transfer_uses_existing_collector_rejection(self):
        self.command.unsafe_archive = True
        with self.assertRaisesRegex(ValueError, "Unexpected transfer member"):
            self.backend.extract([1], "unsafe")
        self.assertFalse((self.root / "escape.md").exists())
        self.assertEqual(self.stages()[-1], "download_diagnostics")

    def test_stop_requires_server_absence_before_clearing(self):
        self.backend.ensure()
        self.command.stop_removes = False
        with self.assertRaises(OwnershipUnknown):
            self.backend.stop()
        self.assertIsNotNone(self.store.remote())
        self.assertNotIn(("clear",), self.store.history)
        self.command.stop_removes = True
        self.backend.stop()
        self.assertIsNone(self.store.remote())
        self.assertEqual(self.store.history[-1], ("clear",))
        self.assertFalse(any("--all" in args for _, args in self.command.calls))

    def test_new_backend_stops_confirms_existing_runtime_before_fresh_allocation(self):
        self.backend.ensure()
        old = self.store.remote()["name"]
        before = len(self.command.calls)
        replacement = self.make_backend()
        replacement.ensure()
        self.assertEqual(
            self.stages()[before : before + 4],
            ["reconcile_sessions", "stop", "stop_confirm", "allocate"],
        )
        self.assertNotEqual(self.store.remote()["name"], old)

    def test_failed_allocation_with_unbound_orphan_stays_blocked(self):
        self.command.fail = "allocate"
        with self.assertRaises(OwnershipUnknown):
            self.backend.ensure()
        self.command.extra_sessions = [
            self.command.row(name="?", endpoint="unknown-orphan")
        ]
        with self.assertRaises(OwnershipUnknown):
            self.make_backend().ensure()
        self.assertEqual(self.stages().count("allocate"), 1)
        self.assertNotIn("stop", self.stages())
        self.assertIsNone(self.store.remote()["runtime_id"])

    def test_pending_exact_name_can_be_bound_and_stopped(self):
        self.store.set_remote(
            "harvest_adapter_test_9", None, {"allocation_pending": True}
        )
        self.command.name = "harvest_adapter_test_9"
        self.command.alive = True
        self.backend.reconcile()
        self.assertEqual(self.stages(), ["reconcile_sessions", "stop", "stop_confirm"])
        self.assertIsNone(self.store.remote())

    def test_unowned_name_and_reassigned_endpoint_never_stopped(self):
        self.store.set_remote("someone_else", "other")
        with self.assertRaises(OwnershipUnknown):
            self.backend.stop()
        self.assertEqual(self.command.calls, [])
        self.store.set_remote("harvest_adapter_test_1", self.command.endpoint)
        self.command.name = "someone_else"
        self.command.alive = True
        with self.assertRaises(OwnershipUnknown):
            self.backend.stop()
        self.assertNotIn("stop", self.stages())

    def test_other_server_sessions_are_not_stopped_or_required_absent(self):
        self.backend.ensure()
        self.command.extra_sessions = [
            self.command.row(name="unrelated", endpoint="unrelated-id")
        ]
        self.backend.stop()
        self.assertIsNone(self.store.remote())
        stops = [args for stage, args in self.command.calls if stage == "stop"]
        self.assertEqual(stops, [["stop", "-s", self.command.endpoint]])

    def test_changed_or_unsupported_hardware_never_falls_back(self):
        self.command.hardware = "L4"
        with self.assertRaises(ColabBackendError):
            self.backend.ensure()
        self.assertEqual(self.stages(), ["allocate", "allocation_status"])
        self.assertIsNotNone(self.store.remote())

    def test_invalid_probe_blocks_first_model(self):
        self.command.probe_override = "CUDA available: False\nSMOKE_TEST_COMPLETE"
        with self.assertRaises(ColabBackendError):
            self.backend.extract([1], "no-cuda")
        self.assertNotIn("extract", self.stages())

    def test_vlm_omits_layout_without_changing_model(self):
        self.store.configuration.update(pipeline="vlm", layout=None)
        self.backend.extract([1], "vlm")
        args = next(args for stage, args in self.command.calls if stage == "extract")
        self.assertIn("DOCLING_PIPELINE=vlm", args)
        self.assertFalse(any(value.startswith("DOCLING_LAYOUT=") for value in args))
        self.assertFalse(
            any(
                "MODEL" in value or "TOKEN" in value or "KEY=" in value
                for value in args
            )
        )

    def test_source_hash_checked_before_allocation_and_after_upload(self):
        self.source.write_bytes(b"changed")
        with self.assertRaises(ColabBackendError):
            self.backend.ensure()
        self.assertEqual(self.command.calls, [])
        self.source.write_bytes(b"synthetic bytes; not PDF content")
        self.command.on_upload = lambda: self.source.write_bytes(
            b"changed while uploading"
        )
        with self.assertRaises(ColabBackendError):
            self.backend.ensure()
        self.assertEqual(self.stages()[-1], "upload")
        self.assertNotIn("probe", self.stages())

    def test_invalid_chunks_and_configuration_do_not_allocate(self):
        for pages in ([], [0], [True], [2, 1], [1, 1], list(range(1, 7))):
            with self.subTest(pages=pages), self.assertRaises(ValueError):
                self.backend.extract(pages, "bad")
        self.store.configuration["pipeline"] = "cpu"
        with self.assertRaises(ValueError):
            self.backend.ensure()
        self.assertEqual(self.command.calls, [])

    def isolated(self, name):
        directory = self.root / name
        directory.mkdir()
        store = FakeStore(directory, self.source)
        command = FakeCommand(store)
        backend = ColabBackend(store, repo=REPO, uv=Path("uv"), command=command)
        return backend, store, command

    def classified_failure(self, stage, reason, retry_after=None):
        error = CommandFailed(stage, 1)
        error.reason = reason
        error.retry_after = retry_after
        return error

    def test_stream_single_load_sealed_chunks_and_ack_only_after_commit(self):
        committed = []
        results = []

        def checkpoint(key, result):
            self.assertEqual(len(self.command.acks), len(committed))
            self.assertTrue(result["archive"].is_file())
            self.assertTrue(result["diagnostics"].is_file())
            self.assertTrue((result["baseline_project"] / "document.md").is_file())
            self.assertEqual(
                set(result),
                {"archive", "diagnostics", "baseline_project", "pages", "probe"},
            )
            committed.append(key)  # Stands in for the parent's fsynced DB commit.
            results.append(result)
            return "continue"

        def ack(path, data):
            self.assertEqual(len(committed), len(self.command.acks) + 1)
            self.assertEqual(data, {"action": "continue"})

        self.command.on_ack = ack
        # Labels map by durable key order, not by source page number. Remote
        # batch planning requires disjoint pages across the pending chunks.
        chunks = [("baseline_0000", [1, 3]), ("baseline_0001", [2, 4])]
        result = self.backend.extract_pending(chunks, checkpoint)
        self.assertEqual(
            result, {"action": "continue", "completed": [key for key, _ in chunks]}
        )
        self.assertEqual(committed, ["baseline_0000", "baseline_0001"])
        self.assertEqual(self.command.model_loads, 1)
        for stage in ("allocate", "install", "upload", "probe", "extract_stream"):
            self.assertEqual(self.stages().count(stage), 1)
        self.assertNotIn("restart", self.stages())
        self.assertNotIn("extract", self.stages())
        self.assertEqual(self.stages().count("checkpoint_ack"), 2)
        self.assertEqual(
            self.command.stream_env["DOCLING_BATCHES"], "c0000=1,3;c0001=2,4"
        )
        self.assertEqual(self.command.stream_env["DOCLING_PROJECT"], "stream_1_2")
        self.assertEqual(self.command.stream_env["DOCLING_PIPELINE"], "standard")
        self.assertEqual(
            self.command.stream_env["DOCLING_LAYOUT"], "layout_egret_large"
        )
        self.assertEqual(self.command.stream_env["DOCLING_DIAGNOSTICS"], "1")
        self.assertEqual(self.command.stream_env["DOCLING_PAGE_SECONDS"], "180")
        self.assertNotEqual(results[0]["archive"], results[1]["archive"])
        self.assertEqual(
            [result["baseline_project"].name for result in results],
            ["stream_1_2_c0000", "stream_1_2_c0001"],
        )
        self.assertIsNotNone(self.store.remote())  # Parent releases T4 before Sol.
        self.assertTrue(
            all(attempt["state"] == "SUCCEEDED" for attempt in self.store.attempts)
        )
        self.assertNotIn("arbitrary document/auth", str(self.store.history))
        self.assertEqual(chunks, [("baseline_0000", [1, 3]), ("baseline_0001", [2, 4])])

    def test_stream_pause_cancel_and_resume_only_missing_on_fresh_runtime(self):
        for action in ("pause", "cancel"):
            with self.subTest(action=action):
                backend, store, command = self.isolated(action)
                checkpoints = []

                def checkpoint(key, result, checkpoints=checkpoints, action=action):
                    checkpoints.append(key)
                    return action

                chunks = [("baseline_0000", [1]), ("baseline_0001", [2])]
                result = backend.extract_pending(chunks, checkpoint)
                self.assertEqual(
                    result, {"action": action, "completed": ["baseline_0000"]}
                )
                self.assertEqual(checkpoints, ["baseline_0000"])
                self.assertEqual(len(command.acks), 1)
                self.assertEqual(command.acks[0][1], {"action": action})
                self.assertEqual(len(command.sealed), 1)
                self.assertFalse(
                    any(a["key"] == "baseline_0001" for a in store.attempts)
                )
                old_name = store.remote()["name"]
                backend.stop()
                command.stream_env = None
                resumed = ColabBackend(store, repo=REPO, uv=Path("uv"), command=command)
                resumed.extract_pending([chunks[1]], lambda key, result: "continue")
                self.assertNotEqual(store.remote()["name"], old_name)
                self.assertEqual(command.stream_env["DOCLING_BATCHES"], "c0000=2")
                self.assertEqual(command.model_loads, 2)
                self.assertNotIn("restart", [stage for stage, _ in command.calls])

    def test_stream_second_invocation_restarts_once_not_between_units(self):
        first = self.backend.extract_pending([("first", [1])], lambda *_: "continue")
        prefix = self.command.stream_env["DOCLING_PROJECT"]
        second = self.backend.extract_pending(
            [("second", [2]), ("third", [3])], lambda *_: "continue"
        )
        self.assertEqual(first["completed"], ["first"])
        self.assertEqual(second["completed"], ["second", "third"])
        self.assertNotEqual(self.command.stream_env["DOCLING_PROJECT"], prefix)
        self.assertEqual(self.stages().count("restart"), 1)
        self.assertEqual(self.stages().count("probe"), 2)
        self.assertEqual(self.stages().count("allocate"), 1)
        self.assertEqual(self.command.model_loads, 2)

    def test_stream_rejects_duplicate_out_of_order_or_mismatched_protocol(self):
        variants = {
            "duplicate": lambda d: [d, d],
            "out_of_order": lambda d: [{**d, "label": "c0001"}],
            "unknown": lambda d: [{**d, "label": "c9999"}],
            "wrong_project": lambda d: [{**d, "project": "another_runtime_c0000"}],
            "wrong_pages": lambda d: [{**d, "pages": [2]}],
            "bool_pages": lambda d: [{**d, "pages": [True]}],
            "extra_fields": lambda d: [{**d, "action": "continue"}],
            "wrong_type": lambda d: [[d]],
        }
        for name, transform in variants.items():
            with self.subTest(name=name):
                backend, store, command = self.isolated(name)
                command.announcements = lambda data, index, fn=transform: [
                    "HARVEST_CHECKPOINT: " + json.dumps(value) for value in fn(data)
                ]
                committed = []

                def checkpoint(key, result, committed=committed):
                    committed.append(key)
                    return "continue"

                with self.assertRaises(ColabBackendError):
                    backend.extract_pending([("one", [1]), ("two", [2])], checkpoint)
                self.assertEqual(committed, ["one"] if name == "duplicate" else [])
                self.assertEqual(len(command.acks), 1 if name == "duplicate" else 0)
                self.assertTrue(backend._poisoned)
                before = list(command.calls)
                with self.assertRaises(ColabBackendError):
                    backend.extract_pending([("two", [2])], checkpoint)
                self.assertEqual(command.calls, before)
                self.assertEqual(store.attempts[1]["state"], "UNKNOWN")

    def test_stream_malformed_json_duplicate_keys_or_missing_prefix_space(self):
        for index, line in enumerate(
            (
                "HARVEST_CHECKPOINT: not-json",
                'HARVEST_CHECKPOINT: {"label":"c0000","label":"c0000"}',
                'HARVEST_CHECKPOINT:{"label":"c0000"}',
                'HARVEST_STOPPED: {"reason":"pause"}',
            )
        ):
            with self.subTest(line=line):
                backend, _, command = self.isolated(f"json_{index}")
                command.announcements = lambda d, i, value=line: [value]
                with self.assertRaises(ColabBackendError):
                    backend.extract_pending([("one", [1])], lambda *_: "continue")
                self.assertEqual(command.acks, [])

    def test_stream_requires_completion_or_matching_stop_and_rejects_late_units(self):
        for name in (
            "missing_stop",
            "wrong_stop",
            "duplicate_stop",
            "late_checkpoint",
            "no_checkpoint",
        ):
            with self.subTest(name=name):
                backend, _, command = self.isolated(name)
                decision = "continue" if name == "no_checkpoint" else "pause"
                command.omit_stopped = name in {"missing_stop", "wrong_stop"}
                if name == "wrong_stop":
                    command.after_stream = lambda cb: cb(
                        'HARVEST_STOPPED: {"reason":"cancel"}'
                    )
                if name == "duplicate_stop":
                    command.after_stream = lambda cb: cb(
                        'HARVEST_STOPPED: {"reason":"pause"}'
                    )
                if name == "late_checkpoint":
                    command.after_stream = lambda cb: cb("HARVEST_CHECKPOINT: {}")
                if name == "no_checkpoint":
                    # A successful CLI exit without checkpoints is not success.
                    command.stream = lambda argv, stage, on_line: "ordinary output"
                with self.assertRaises(ColabBackendError):
                    backend.extract_pending(
                        [("one", [1])], lambda *_, decision=decision: decision
                    )
                self.assertTrue(backend._poisoned)

    def test_stream_callback_failure_and_bad_action_never_ack_or_reload(self):
        for name in ("caller_bug", "bad_action"):
            with self.subTest(name=name):
                backend, _, command = self.isolated(name)
                bug = TypeError("private caller context")

                def checkpoint(key, result, name=name, bug=bug):
                    if name == "caller_bug":
                        raise bug

                with self.assertRaises(
                    TypeError if name == "caller_bug" else ColabBackendError
                ) as raised:
                    backend.extract_pending([("one", [1]), ("two", [2])], checkpoint)
                if name == "caller_bug":
                    self.assertIs(raised.exception, bug)
                self.assertNotIsInstance(raised.exception, ColabUnavailable)
                self.assertEqual(command.acks, [])
                self.assertEqual(command.model_loads, 1)
                self.assertTrue(backend._poisoned)
                before = list(command.calls)
                with self.assertRaises(ColabBackendError):
                    backend.ensure()
                self.assertEqual(command.calls, before)

    def test_stream_ack_failure_preserves_committed_unit_and_no_second_unit(self):
        self.command.fail = "checkpoint_ack"
        committed = []

        def checkpoint(key, result):
            committed.append(key)
            return "continue"

        with self.assertRaises(ColabCommandError):
            self.backend.extract_pending([("one", [1]), ("two", [2])], checkpoint)
        self.assertEqual(committed, ["one"])
        self.assertEqual(self.store.attempts[2]["state"], "SUCCEEDED")
        self.assertEqual(self.store.attempts[1]["state"], "UNKNOWN")
        self.assertEqual(self.command.acks, [])
        self.assertEqual(self.stages()[-1], "checkpoint_ack")
        self.assertEqual(self.command.model_loads, 1)

    def test_stream_partial_failure_retains_durable_first_unit_and_exact_failure_context(
        self,
    ):
        committed = []
        results = []

        def announce(data, index):
            if index == 1:
                raise OSError("private remote failure output")
            return ["HARVEST_CHECKPOINT: " + json.dumps(data)]

        def checkpoint(key, result):
            committed.append(key)
            results.append(result)
            return "continue"

        self.command.announcements = announce
        with self.assertRaises(ColabCommandError):
            self.backend.extract_pending([("one", [1]), ("two", [2])], checkpoint)
        self.assertEqual(committed, ["one"])
        self.assertTrue(results[0]["archive"].is_file())
        self.assertEqual(self.store.attempts[2]["state"], "SUCCEEDED")
        self.assertEqual(self.store.attempts[3]["state"], "UNKNOWN")
        self.assertEqual(self.command.model_loads, 1)
        before = len(self.command.calls)
        recovered = self.backend.recover_failure_evidence()
        self.assertEqual(len(recovered), 3)
        paths = [args[-2] for _, args in self.command.calls[before:]]
        self.assertTrue(all("stream_1_2_c0001" in path for path in paths))
        self.assertTrue(
            all(args[0] == "download" for _, args in self.command.calls[before:])
        )
        self.assertTrue(self.backend._poisoned)
        self.assertNotIn("private remote", str(self.store.history))

    def test_successful_stream_has_no_failed_chunk_evidence_to_recover(self):
        self.backend.extract_pending([("one", [1])], lambda *_: "continue")
        before = list(self.command.calls)
        self.assertEqual(self.backend.recover_failure_evidence(), [])
        self.assertEqual(self.command.calls, before)

    def test_stream_artifact_or_source_failures_prevent_commit_and_ack(self):
        for name in ("coverage", "unsafe_archive", "download", "source"):
            with self.subTest(name=name):
                backend, _, command = self.isolated(name)
                if name == "coverage":
                    command.page_override = [2]
                elif name == "unsafe_archive":
                    command.unsafe_archive = True
                elif name == "download":
                    command.fail = "download_diagnostics"
                else:

                    def changed(data, index):
                        self.source.write_bytes(b"changed after extraction")
                        return ["HARVEST_CHECKPOINT: " + json.dumps(data)]

                    command.announcements = changed
                committed = []
                with self.assertRaises((ColabBackendError, ValueError)):
                    backend.extract_pending(
                        [("one", [1])],
                        lambda *args, committed=committed: committed.append(args),
                    )
                self.assertEqual(committed, [])
                self.assertEqual(command.acks, [])
                self.assertTrue(backend._poisoned)
                self.source.write_bytes(b"synthetic bytes; not PDF content")

    def test_stream_vlm_and_empty_invalid_or_nonstream_executor_do_not_allocate(self):
        self.assertIsNone(self.backend.extract_pending([], lambda *_: "continue"))
        for chunks in (
            [("one", [1]), ("one", [2])],
            [("one", [1]), ("two", [1])],
            [("one", [])],
            [("one", [True])],
            [("one", [2, 1])],
            [("one", list(range(1, 7)))],
            [("", [1])],
            [["one", [1]]],
        ):
            with self.assertRaises(ValueError):
                self.backend.extract_pending(chunks, lambda *_: "continue")
        with self.assertRaises(TypeError):
            self.backend.extract_pending([("one", [1])], None)
        original = self.backend.command
        self.backend.command = lambda argv, stage: "OK"
        with self.assertRaises(TypeError):
            self.backend.extract_pending([("one", [1])], lambda *_: "continue")
        self.assertEqual(self.command.calls, [])
        self.backend.command = original
        self.store.configuration.update(pipeline="vlm", layout=None)
        self.backend.extract_pending([("one", [1])], lambda *_: "continue")
        self.assertEqual(self.command.stream_env["DOCLING_PIPELINE"], "vlm")
        self.assertNotIn("DOCLING_LAYOUT", self.command.stream_env)
        self.assertFalse(any("MODEL" in key for key in self.command.stream_env))

    def test_classified_refusals_preserve_fields_but_unbound_ownership_blocks_retry(
        self,
    ):
        for reason in (
            "resource_unavailable",
            "rate_limited",
            "runtime_disconnected",
            "allocation_refused",
            "unknown",
        ):
            with self.subTest(reason=reason):
                backend, store, command = self.isolated(reason)
                command.fail = "allocate"
                command.failure = self.classified_failure("allocate", reason, 30)
                with self.assertRaises(OwnershipUnknown) as raised:
                    backend.ensure()
                self.assertEqual(raised.exception.reason, reason)
                self.assertEqual(raised.exception.retry_after, 30)
                self.assertNotIsInstance(raised.exception, ColabUnavailable)
                self.assertIsNone(store.remote()["runtime_id"])
                self.assertEqual([stage for stage, _ in command.calls], ["allocate"])
                # Even an exact empty public listing cannot prove that the CLI's
                # earlier uncertain POST did not allocate an unnamed endpoint.
                with self.assertRaises(OwnershipUnknown):
                    backend.reconcile()
                self.assertIsNotNone(store.remote())
                replacement = ColabBackend(
                    store, repo=REPO, uv=Path("uv"), command=command
                )
                with self.assertRaises(OwnershipUnknown):
                    replacement.ensure()
                self.assertEqual([s for s, _ in command.calls].count("allocate"), 1)

    def test_exact_refusal_with_explicit_no_assignment_retry_guarantee_is_limited(self):
        self.command.assignment_retries_disabled = True
        self.command.fail = "allocate"
        self.command.failure = self.classified_failure(
            "allocate", "allocation_refused", 45
        )
        with self.assertRaises(ColabUnavailable) as raised:
            self.backend.ensure()
        self.assertEqual(raised.exception.reason, "resource_unavailable")
        self.assertEqual(raised.exception.retry_after, 45)
        self.assertEqual(self.stages(), ["allocate"])
        self.assertEqual(self.store.attempts[0]["state"], "LIMITED")
        self.assertIsNone(self.store.remote())
        self.assertTrue(self.backend._poisoned)
        self.assertNotIn("stop", self.stages())
        self.assertNotIn("reconcile_sessions", self.stages())
        # Waiting/fresh admission belongs to the parent, never this instance.
        before = list(self.command.calls)
        with self.assertRaises(ColabBackendError):
            self.backend.ensure()
        self.assertEqual(self.command.calls, before)
        self.command.fail = None
        replacement = self.make_backend()
        replacement.ensure()
        self.assertEqual(self.stages().count("allocate"), 2)
        self.assertEqual(self.store.remote()["name"], "harvest_adapter_test_2")

    def test_exact_refusal_without_boolean_true_retry_guarantee_stays_unknown(self):
        for name, capability in (
            ("absent", None),
            ("false", False),
            ("integer", 1),
            ("text", "True"),
        ):
            with self.subTest(name=name):
                backend, store, command = self.isolated(name)
                if name != "absent":
                    command.assignment_retries_disabled = capability
                command.fail = "allocate"
                command.failure = self.classified_failure(
                    "allocate", "allocation_refused", 20
                )
                with self.assertRaises(OwnershipUnknown) as raised:
                    backend.ensure()
                self.assertEqual(raised.exception.reason, "allocation_refused")
                self.assertEqual(raised.exception.retry_after, 20)
                self.assertEqual(store.attempts[0]["state"], "UNKNOWN")
                self.assertIsNotNone(store.remote())
                self.assertIsNone(store.remote()["runtime_id"])
                self.assertEqual([stage for stage, _ in command.calls], ["allocate"])

    def test_no_retry_guarantee_does_not_promote_other_admission_hints(self):
        for reason in (
            "resource_unavailable",
            "rate_limited",
            "runtime_disconnected",
            "unknown",
        ):
            with self.subTest(reason=reason):
                backend, store, command = self.isolated(reason)
                command.assignment_retries_disabled = True
                command.fail = "allocate"
                command.failure = self.classified_failure("allocate", reason, 20)
                with self.assertRaises(OwnershipUnknown) as raised:
                    backend.ensure()
                self.assertEqual(raised.exception.reason, reason)
                self.assertEqual(store.attempts[0]["state"], "UNKNOWN")
                self.assertIsNotNone(store.remote())
                self.assertEqual([stage for stage, _ in command.calls], ["allocate"])

    def test_refusal_only_clears_its_own_unchanged_pending_allocation_record(self):
        for name in ("different_name", "different_attempt", "not_pending"):
            with self.subTest(name=name):
                backend, store, command = self.isolated(name)
                command.assignment_retries_disabled = True
                command.fail = "allocate"
                command.failure = self.classified_failure(
                    "allocate", "allocation_refused"
                )

                def changed_record(case=name, target=store):
                    record = target.remote()
                    data = dict(record["data"])
                    remote_name = record["name"]
                    if case == "different_name":
                        remote_name = "harvest_adapter_test_999"
                    elif case == "different_attempt":
                        data["attempt_id"] = 999
                    else:
                        data["allocation_pending"] = False
                    target.set_remote(remote_name, None, data)

                command.on_failure = changed_record
                with self.assertRaises(OwnershipUnknown):
                    backend.ensure()
                self.assertEqual(store.attempts[0]["state"], "UNKNOWN")
                self.assertIsNotNone(store.remote())
                self.assertNotIn(("clear",), store.history)

    def test_refusal_hint_outside_allocate_never_clears_ownership_as_limited(self):
        for stage in ("allocation_status", "install"):
            with self.subTest(stage=stage):
                backend, store, command = self.isolated(stage)
                command.assignment_retries_disabled = True
                command.fail = stage
                command.failure = self.classified_failure(
                    stage, "allocation_refused", 20
                )
                expected = (
                    OwnershipUnknown
                    if stage == "allocation_status"
                    else ColabCommandError
                )
                with self.assertRaises(expected) as raised:
                    backend.ensure()
                self.assertEqual(raised.exception.reason, "allocation_refused")
                self.assertNotIsInstance(raised.exception, ColabUnavailable)
                if stage == "install":
                    self.assertEqual(raised.exception.stage, "install")
                    self.assertEqual(store.remote()["runtime_id"], command.endpoint)
                else:
                    self.assertIsNone(store.remote()["runtime_id"])
                self.assertEqual(store.attempts[0]["state"], "UNKNOWN")
                self.assertNotIn(("clear",), store.history)

    def test_safe_unavailable_and_command_fields_do_not_include_raw_messages(self):
        error = ColabUnavailable("rate_limited", 2.5)
        self.assertEqual((error.reason, error.retry_after), ("rate_limited", 2.5))
        for delay in (True, -1, float("inf"), float("nan"), "private auth URL"):
            self.assertIsNone(
                ColabUnavailable("resource_unavailable", delay).retry_after
            )
        for reason in ("private auth URL", "allocation_refused"):
            with self.assertRaisesRegex(ValueError, "explicit temporary"):
                ColabUnavailable(reason)
        self.command.fail = "install"
        self.command.failure = self.classified_failure(
            "install", "private auth URL", "secret"
        )
        with self.assertRaises(ColabCommandError) as raised:
            self.backend.ensure()
        self.assertEqual(raised.exception.reason, "unknown")
        self.assertIsNone(raised.exception.retry_after)
        self.assertNotIn("private", str(raised.exception))
        self.assertNotIn("secret", str(self.store.history))
        self.assertNotIn("auth URL", str(self.store.history))
        self.assertIsNotNone(self.store.remote()["runtime_id"])

    def test_programming_errors_are_not_temporary_refusals(self):
        self.command.fail = "allocate"
        self.command.failure = TypeError("caller implementation bug")
        with self.assertRaises(TypeError):
            self.backend.ensure()
        self.assertTrue(self.backend._poisoned)
        self.assertIsNotNone(self.store.remote())

    def test_idle_reclamation_proven_by_known_endpoint_absence_without_stop(self):
        self.backend.ensure()
        self.command.alive = False
        self.command.extra_sessions = [
            self.command.row(name="unrelated", endpoint="unrelated-id")
        ]
        with self.assertRaises(ColabUnavailable) as raised:
            self.backend.ensure()
        self.assertEqual(raised.exception.reason, "runtime_disconnected")
        self.assertIsNone(raised.exception.retry_after)
        self.assertIsNone(self.store.remote())
        self.assertNotIn("stop", self.stages())
        before = list(self.command.calls)
        with self.assertRaises(ColabBackendError):
            self.backend.ensure()
        self.assertEqual(self.command.calls, before)
        replacement = self.make_backend()
        replacement.ensure()
        self.assertEqual(self.stages().count("allocate"), 2)

    def test_disconnected_failure_requires_public_known_endpoint_absence(self):
        for name in (
            "gone",
            "present",
            "ambiguous",
            "generic_failure",
            "resource_refusal",
        ):
            with self.subTest(name=name):
                backend, store, command = self.isolated(name)
                command.fail = "extract_stream"
                reason = {
                    "generic_failure": "unknown",
                    "resource_refusal": "resource_unavailable",
                }.get(name, "runtime_disconnected")
                command.failure = self.classified_failure("extract_stream", reason, 15)
                if name != "present":
                    command.on_failure = lambda cmd=command: setattr(
                        cmd, "alive", False
                    )
                if name == "ambiguous":
                    command.session_override = "[colab] malformed listing"
                expected = ColabUnavailable if name == "gone" else ColabCommandError
                with self.assertRaises(expected) as raised:
                    backend.extract_pending([("one", [1])], lambda *_: "continue")
                self.assertEqual(raised.exception.reason, reason)
                self.assertEqual(raised.exception.retry_after, 15)
                self.assertEqual(store.remote() is None, name == "gone")
                self.assertNotIn("stop", [s for s, _ in command.calls])
                self.assertTrue(backend._poisoned)

    def test_disconnected_checkpoint_transfer_also_needs_reclamation_confirmation(self):
        self.command.fail = "download_transfer"
        self.command.failure = self.classified_failure(
            "download_transfer", "runtime_disconnected", 10
        )
        self.command.on_failure = lambda: setattr(self.command, "alive", False)
        with self.assertRaises(ColabUnavailable) as raised:
            self.backend.extract_pending([("one", [1])], lambda *_: "continue")
        self.assertEqual(raised.exception.retry_after, 10)
        self.assertEqual(self.command.acks, [])
        self.assertIsNone(self.store.remote())
        self.assertEqual(self.stages()[-1], "reconcile_sessions")

    def test_idle_is_not_reclamation_and_name_disagreement_retains_ownership(self):
        self.backend.ensure()
        self.backend.ensure()
        self.assertIsNotNone(self.store.remote())
        self.command.name = "someone_else"
        with self.assertRaises(OwnershipUnknown):
            self.backend.ensure()
        self.assertIsNotNone(self.store.remote())
        self.assertNotIn("stop", self.stages())

    def test_malformed_stop_listing_never_clears_ownership(self):
        self.backend.ensure()
        self.command.session_override = "[colab] No active sessions."
        with self.assertRaises(OwnershipUnknown):
            self.backend.stop()
        self.assertIsNotNone(self.store.remote())
        self.assertNotIn("stop", self.stages())


if __name__ == "__main__":
    unittest.main()
