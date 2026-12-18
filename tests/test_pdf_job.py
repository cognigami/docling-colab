"""Synthetic PDFs and injected local fakes only: no launchd, SDK, auth or Colab.

These tests exercise coordination contracts, not production service readiness.
All temporary artifacts stay beneath the repository's .cache/tests directory.
"""

import contextlib
import dataclasses
import io
import json
import sys
import tempfile
import threading
import unittest
import uuid
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

import pypdfium2
from PIL import Image, ImageDraw

from scripts import pdf_job as job
from scripts.pdf_job_store import JobStore, JobStoreError, OwnedError


class Crash(BaseException):
    """An interruption bypassing the coordinator's ordinary failure handler."""


class FakeCommand:
    def __init__(self, store):
        self.store = store
        self.stopped = threading.Event()

    def __call__(self, argv, stage):
        raise AssertionError(
            f"No real command is authorized in coordinator tests: {stage}"
        )


class FakeBackend:
    def __init__(self, owner, store, **kwargs):
        self.owner, self.store = owner, store
        self.command = kwargs["command"]
        self.owner.backends.append(self)

    def extract(self, pages, key):
        self.owner.operations.append(("extract", list(pages)))
        if self.store.remote() is None:
            self.store.set_remote("fake_owned", "fake_endpoint")
        attempt = self.store.start_attempt(key, "extract", pages)
        directory = self.store.directory / "fake_baselines" / uuid.uuid4().hex
        base = directory / "baseline"
        (base / "pages").mkdir(parents=True)
        actual = pages[:-1] if self.owner.missing_page else pages
        combined = []
        for page in actual:
            text = self.owner.texts.get(
                page,
                f"# Baseline page {page}\n\nClean native prose with sufficient detail and structure.\n\n[Native link](https://example.org/native)\n",
            )
            (base / "pages" / f"page_{page:04d}.md").write_text(text, encoding="utf-8")
            combined.append(f"<!-- Source page {page} -->\n\n{text.strip()}")
        (base / "document.md").write_text(
            "\n\n".join(combined) + "\n", encoding="utf-8"
        )
        archive, diagnostics = directory / "transfer.zip", directory / "diagnostics.zip"
        with ZipFile(archive, "x") as output:
            for path in base.rglob("*.md"):
                output.write(path, "baseline/" + path.relative_to(base).as_posix())
        with ZipFile(diagnostics, "x") as output:
            for page in pages:
                features = {
                    "body": {},
                    "pictures": [],
                    "tables": [],
                    "pages": {str(page): {"size": {"width": 100, "height": 100}}},
                }
                if page in self.owner.visual_pages:
                    features["pictures"].append(
                        {
                            "prov": [
                                {
                                    "page_no": page,
                                    "bbox": {
                                        "l": 20,
                                        "r": 80,
                                        "t": 20,
                                        "b": 80,
                                        "coord_origin": "TOPLEFT",
                                    },
                                }
                            ]
                        }
                    )
                if page in self.owner.table_pages:
                    features["tables"].append({})
                output.writestr(f"pages/page_{page:04d}.json", json.dumps(features))
        self.store.finish_attempt(attempt, "SUCCEEDED")
        if self.owner.after_baseline:
            self.owner.after_baseline(self.store, pages)
        return {
            "archive": archive,
            "diagnostics": diagnostics,
            "baseline_project": base,
            "pages": list(pages),
        }

    def extract_pending(self, chunks, on_checkpoint):
        for key, pages in chunks:
            if on_checkpoint(key, self.extract(pages, key)) != "continue":
                break

    def reconcile(self):
        self.owner.operations.append(("reconcile", self.store.remote()["name"]))
        self.stop()

    def stop(self):
        if self.store.remote() is not None:
            self.owner.operations.append(("stop", self.store.remote()["name"]))
            if self.owner.cleanup_failure:
                raise RuntimeError("synthetic unconfirmed stop")
            self.store.clear_remote()


class CoordinatorTests(unittest.TestCase):
    def setUp(self):
        fixtures = job.ROOT / ".cache" / "tests"
        fixtures.mkdir(parents=True, exist_ok=True)
        temporary = tempfile.TemporaryDirectory(prefix="pdf-coordinator-", dir=fixtures)
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.source = self.root / "Synthetic Source.pdf"
        self.sdk = self.root / "public-sdk.mjs"
        self.sdk.write_text("// Synthetic public entry; never imported.\n")
        self.write_source(3)
        self.operations, self.backends, self.model_calls = [], [], []
        self.texts, self.visual_pages, self.table_pages = {}, set(), set()
        self.after_baseline = self.after_model = None
        self.missing_page = self.cleanup_failure = False
        self.model_fail = self.model_crash = self.model_tamper = False
        self.usage_missing = False
        self.legacy_json = False
        self.provider_limits = 0
        self.after_rejection = None
        self.unknown_provider_error = False

    def write_source(self, count, *, blank=False):
        if blank:
            pdf = pypdfium2.PdfDocument.new()
            try:
                for _ in range(count):
                    page = pdf.new_page(100, 60)
                    page.close()
                pdf.save(str(self.source))
            finally:
                pdf.close()
            return
        images = []
        for number in range(count):
            image = Image.new("RGB", (100, 60), "white")
            ImageDraw.Draw(image).rectangle((10 + number, 10, 40, 40), fill="black")
            images.append(image)
        try:
            images[0].save(self.source, "PDF", save_all=True, append_images=images[1:])
        finally:
            for image in images:
                image.close()

    def create(self, *, native=200, **options):
        # Synthetic routing metadata permits clean-prose and visual branches in
        # one tiny PDF. Rendering/source identity still use the actual PDF.
        original = job.inspect_source

        def inspect(*args, **kwargs):
            plan = original(*args, **kwargs)
            return dataclasses.replace(
                plan,
                pages=tuple(
                    dataclasses.replace(page, native_text_chars=native)
                    for page in plan.pages
                ),
            )

        defaults = {
            "project": "synthetic_book",
            "jobs_root": self.root / "jobs",
            "output_root": self.root / "pdf",
            "review": "auto",
            "sdk": self.sdk,
            "node": Path(sys.executable),
            "uv": Path(sys.executable),
        }
        with patch.object(job, "inspect_source", side_effect=inspect):
            return job.create_job(self.source, **(defaults | options))

    def backend(self, store, **kwargs):
        return FakeBackend(self, store, **kwargs)

    def model(self, argv, stage):
        self.assertEqual(stage, "sol")
        self.assertEqual(argv[-4:], ["--format", "markdown", "--thinking", "low"])
        arguments = dict(zip(argv[2::2], argv[3::2], strict=True))
        manifest = Path(arguments["--inputs"])
        inputs = job._json(manifest)
        self.assertEqual(len(inputs["regions"]), 1)
        self.assertEqual(len(inputs["base_pages"]), 1)
        page = inputs["regions"][0]["page"]
        self.model_calls.append(page)
        directory = Path(arguments["--output"])
        directory.mkdir(exist_ok=False)
        if self.model_crash:
            raise Crash()
        if self.model_fail:
            (directory / "status.json").write_text('{"status":"failed"}')
            raise job.CommandFailed("sol", 1)
        metadata = {
            "inputsPath": str(manifest),
            "inputs_sha256": job._sha(manifest),
            "sdkPath": arguments["--sdk"],
            "nodeVersion": "v22.0.0",
            "model": "openai-codex/gpt-6.1-sol",
            "format": "json" if self.legacy_json else "markdown",
            "thinking": "low",
            "regions": [
                {
                    key: region[key]
                    for key in ("id", "image_sha256", "draft_sha256", "size")
                }
                for region in inputs["regions"]
            ],
        }
        text = f"Automatic literal page {page}\n\nA visible relation."
        if self.legacy_json:
            text = json.dumps(
                {
                    "regions": [
                        {
                            "id": f"page{page:04d}",
                            "transcription": f"Recovered literal page {page}",
                            "corrections": [],
                            "relationships": ["A visible relation."],
                            "uncertain": ["Tiny text remains uncertain."]
                            if page == 2
                            else [],
                        }
                    ]
                }
            )[:-2]
        job._write_json(directory / "request-metadata.json", metadata)
        (directory / "response.txt").write_text(text, encoding="utf-8")
        job._write_json(
            directory / "raw-response.json",
            {
                "role": "assistant",
                "stopReason": "stop",
                "provider": "openai-codex",
                "model": "gpt-6.1-sol",
                "content": [{"type": "text", "text": text}],
            },
        )
        job._write_json(
            directory / "status.json",
            {
                "status": "complete",
                "format": "markdown",
                "modelRequests": 1,
                "elapsed_ms": 12,
                "inputs_sha256": job._sha(manifest),
                "response_sha256": job._sha(directory / "response.txt"),
                "raw_response_sha256": job._sha(directory / "raw-response.json"),
                "metadata_sha256": job._sha(directory / "request-metadata.json"),
            },
        )
        if self.provider_limits:
            self.provider_limits -= 1
            (directory / "response.txt").write_text("")
            (directory / "raw-response.json").write_text(
                json.dumps(
                    {
                        "role": "assistant",
                        "stopReason": "error",
                        "provider": "openai-codex",
                        "model": "gpt-6.1-sol",
                        "content": [],
                        "usage": {"output": 0, "input": 0, "totalTokens": 0},
                    }
                )
            )
            (directory / "usage.json").write_text(
                json.dumps({"input": 0, "output": 0, "totalTokens": 0})
            )
            (directory / "status.json").write_text(
                json.dumps(
                    {
                        "status": "failed",
                        "reason": "provider_limited",
                        "stage": "save_response",
                        "requestCount": 1,
                        "known_rejected": True,
                        "retry_after_seconds": None,
                    }
                )
            )
            if self.after_rejection:
                self.after_rejection()
            raise job.CommandFailed("sol", 1)
        if self.unknown_provider_error:
            (directory / "status.json").write_text(
                json.dumps(
                    {
                        "status": "failed",
                        "reason": "worker_error",
                        "stage": "save_response",
                        "requestCount": 1,
                    }
                )
            )
            raise job.CommandFailed("sol", 1)
        if self.legacy_json:
            (directory / "status.json").write_text(
                json.dumps(
                    {
                        "status": "failed",
                        "reason": "worker_error",
                        "stage": "validate_response",
                        "requestCount": 1,
                        "error_name": "SyntaxError",
                    }
                )
            )
        if not self.usage_missing:
            job._write_json(
                directory / "usage.json",
                {
                    "input": 100,
                    "output": 40,
                    "cacheRead": 10,
                    "cacheWrite": 0,
                    "reasoning": 5,
                    "totalTokens": 150,
                },
            )
        if self.model_tamper:
            (directory / "response.txt").write_text("tampered raw text")
        if self.after_model:
            self.after_model(page)
        if self.legacy_json:
            raise job.CommandFailed("sol", 1)
        return ""

    def run_fake(self, store, *, cleanup=None, waiter=job.wait_until_due):
        with (
            patch("subprocess.Popen", side_effect=AssertionError("No host commands")),
            patch("os.kill", side_effect=AssertionError("No host signals")),
        ):
            return job.run_job(
                store.directory,
                backend_factory=self.backend,
                command_factory=FakeCommand,
                model_runner=self.model,
                artifact_cleanup=cleanup,  # Fixtures remain only until the test's temporary directory is removed.
                waiter=waiter,
            )

    def extracted(self):
        return [value for operation, value in self.operations if operation == "extract"]

    def events(self, store, kind=None):
        return [
            event
            for event in job.all_events(store)
            if kind is None or event["kind"] == kind
        ]

    def output(self, store):
        return Path(store.spec()["output"])

    def test_mixed_automatic_routes_publish_without_approvals_or_agent_gate(self):
        self.visual_pages = {2}
        self.texts[3] = "bad\ufffdOCR"
        store = self.create()
        original = self.source.read_bytes()
        self.assertEqual(self.run_fake(store), "COMPLETE")
        self.assertEqual(self.model_calls, [2, 3])
        routes = {event["page"]: event["data"] for event in self.events(store, "route")}
        self.assertFalse(routes[1]["selected"])
        self.assertIn("visual_content", routes[2]["reasons"])
        self.assertIn("suspicious_text", routes[3]["reasons"])
        output = self.output(store)
        files = {
            path.relative_to(output).as_posix()
            for path in output.rglob("*")
            if path.is_file()
        }
        self.assertEqual(
            files,
            {
                "job.log",
                "document.md",
                *(f"pages/page_{p:04d}.md" for p in (1, 2, 3)),
                *(f"assets/page_{p:04d}.png" for p in (1, 2, 3)),
            },
        )
        self.assertIn("# Baseline page 1", (output / "pages/page_0001.md").read_text())
        self.assertIn(
            "Automatic literal page 2", (output / "pages/page_0002.md").read_text()
        )
        self.assertNotIn("Reviewed", (output / "document.md").read_text())
        self.assertIn("Complete —", (output / "job.log").read_text().splitlines()[-1])
        self.assertEqual(self.source.read_bytes(), original)
        self.assertFalse(list(store.directory.rglob("*approval*")))
        stop = next(i for i, entry in enumerate(self.operations) if entry[0] == "stop")
        self.assertGreaterEqual(stop, 1)
        usage = self.events(store, "usage")
        self.assertTrue(
            all(event["data"]["cost_is_invoice"] is False for event in usage)
        )
        self.assertEqual(job._token_usage(store), 300)

    def test_tables_keep_baseline_structure_and_add_only_visual_notes(self):
        self.table_pages = {1}
        self.texts[1] = "| A | B |\n|---|---|\n| 1 | 2 |\n"
        store = self.create()
        self.assertEqual(self.run_fake(store), "COMPLETE")
        page = (self.output(store) / "pages/page_0001.md").read_text()
        self.assertIn("| 1 | 2 |", page)
        self.assertIn("Automated content", page)
        self.assertNotIn("Automated transcription", page)

    def test_exact_uniform_source_skips_auto_but_all_and_force_override(self):
        self.write_source(1, blank=True)
        self.texts[1] = ""
        store = self.create()
        self.assertEqual(self.run_fake(store), "COMPLETE")
        self.assertEqual(self.model_calls, [])
        self.assertIn(
            "uniform_source_view", self.events(store, "route")[0]["data"]["reasons"]
        )
        forced = self.create(project="forced", force_review="1")
        self.assertEqual(self.run_fake(forced), "COMPLETE")
        self.assertEqual(self.model_calls, [1])
        all_pages = self.create(project="all_pages", review="all")
        self.assertEqual(self.run_fake(all_pages), "COMPLETE")
        self.assertEqual(self.model_calls, [1, 1])

    def test_creation_defaults_preserve_granite_and_frozen_identity(self):
        store = self.create()
        spec = store.spec()
        self.assertEqual(spec["pipeline"], "vlm")
        self.assertIsNone(spec["layout"])
        self.assertEqual(spec["source_sha256"], job._sha(self.source))
        self.assertEqual(spec["python"], str(job._absolute(sys.executable)))
        self.assertEqual(spec["repo"], str(job.ROOT))
        self.assertEqual(spec["receipt_version"], 1)
        self.assertEqual(spec["pages"], [1, 2, 3])
        self.assertEqual(self.operations, [])
        self.assertTrue((self.output(store) / "job.log").is_file())

    def test_creation_validates_before_any_output_or_job_writes(self):
        for options in (
            {"chunk_size": 6},
            {"pages": "0"},
            {"force_review": "1", "skip_review": "1"},
            {"pipeline": "standard", "layout": "unsupported"},
            {"max_runtime_minutes": float("nan")},
            {"sdk": None},
            {"max_total_tokens": -1},
            {"project": "../unsafe"},
        ):
            with self.subTest(options=options):
                with self.assertRaises((ValueError, FileNotFoundError)):
                    self.create(**options)
                self.assertFalse((self.root / "jobs").exists())
                self.assertFalse((self.root / "pdf").exists())

    def test_existing_empty_output_is_never_adopted(self):
        destination = self.root / "pdf" / "synthetic_book"
        destination.mkdir(parents=True)
        with self.assertRaises(FileExistsError):
            self.create()
        self.assertEqual(list(destination.iterdir()), [])
        self.assertFalse((self.root / "jobs").exists())

    def test_symlinked_data_paths_rejected_but_executable_symlinks_preserved(self):
        linked = self.root / "linked.pdf"
        linked.symlink_to(self.source)
        with self.assertRaises(ValueError):
            job.create_job(linked, review="none", uv=Path(sys.executable))
        actual = self.root / "real_jobs"
        actual.mkdir()
        linked_jobs = self.root / "linked_jobs"
        linked_jobs.symlink_to(actual, target_is_directory=True)
        with self.assertRaises(ValueError):
            self.create(jobs_root=linked_jobs)
        executable = self.root / "trusted_python"
        executable.symlink_to(sys.executable)
        store = self.create(node=executable, uv=executable)
        self.assertEqual(store.spec()["uv"], str(executable))
        self.assertEqual(store.spec()["node"], str(executable))

    def test_standard_pixel_cap_preflight_precedes_writes(self):
        original = job.inspect_source

        def large(*args, **kwargs):
            plan = original(*args, **kwargs)
            return dataclasses.replace(
                plan,
                pages=(dataclasses.replace(plan.pages[0], size_points=(6000, 6000)),),
            )

        with (
            patch.object(job, "inspect_source", side_effect=large),
            self.assertRaises(ValueError),
        ):
            job.create_job(
                self.source,
                project="large",
                pipeline="standard",
                layout="layout_egret_large",
                jobs_root=self.root / "jobs",
                output_root=self.root / "pdf",
                review="none",
                uv=Path(sys.executable),
            )
        self.assertFalse((self.root / "jobs").exists())
        self.assertFalse((self.root / "pdf").exists())

    def test_store_initialization_failure_retains_fresh_output_evidence(self):
        with (
            patch.object(
                job.JobStore,
                "create",
                side_effect=RuntimeError("synthetic initialization failure"),
            ),
            self.assertRaises(RuntimeError),
        ):
            self.create()
        self.assertTrue((self.root / "pdf/synthetic_book").is_dir())

    def test_default_job_keeps_granite_and_does_not_request_hosted_review(self):
        store = job.create_job(
            self.source,
            jobs_root=self.root / "jobs",
            output_root=self.root / "pdf",
            uv=Path(sys.executable),
        )
        self.assertEqual(store.spec()["pipeline"], "vlm")
        self.assertEqual(store.spec()["review"], "none")
        self.assertEqual(store.spec()["sdk"], "")
        self.assertEqual(store.spec()["node"], "")

    def test_persisted_other_runtime_blocks_new_allocation_without_blocking_controls(
        self,
    ):
        store = self.create(review="none")
        output = self.root / "other-output"
        output.mkdir()
        other = JobStore.create(
            store.directory.parent, "orphan-owner", {"output": str(output)}
        )
        other.set_remote("other-owned", "other-endpoint")
        with patch.object(
            job.time, "sleep", side_effect=lambda _: store.request("pause")
        ):
            self.assertEqual(self.run_fake(store), "PAUSED")
        self.assertEqual(self.extracted(), [])
        self.assertIsNotNone(other.remote())
        other.clear_remote()
        store.request("resume")
        self.assertEqual(self.run_fake(store), "COMPLETE")

    def test_reconciliation_of_self_does_not_authorize_allocation_over_another_owner(
        self,
    ):
        store = self.create(review="none")
        output = self.root / "other-output"
        output.mkdir()
        other = JobStore.create(
            store.directory.parent, "other-owner", {"output": str(output)}
        )
        other.set_remote("other-owned", "other-endpoint")
        store.set_remote("self-owned", "self-endpoint")
        self.assertEqual(self.run_fake(store), "BLOCKED")
        self.assertIsNone(store.remote())
        self.assertEqual(other.remote()["name"], "other-owned")
        self.assertEqual(self.extracted(), [])

    def test_cancelled_remote_unit_is_not_reported_as_an_ordinary_failure(self):
        store = self.create(review="none")

        def interrupted(backend, pages, key):
            backend.store.set_remote("fake_owned", "fake_endpoint")
            backend.store.request("cancel")
            raise job.CommandFailed("extract", 1)

        with patch.object(FakeBackend, "extract", interrupted):
            self.assertEqual(self.run_fake(store), "CANCELLED")
        self.assertIsNone(store.remote())
        self.assertFalse((self.output(store) / "document.md").exists())

    def test_inactive_pause_and_cancel_finish_locally_without_allocating_resources(
        self,
    ):
        store = self.create(review="none")
        with (
            patch.object(job, "_admit") as admit,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            job.main(["pause", str(store.directory)])
            self.assertEqual(store.status()["state"], "PAUSED")
            job.main(["cancel", str(store.directory)])
            self.assertEqual(store.status()["state"], "CANCELLED")
        admit.assert_not_called()

    def test_inactive_owned_runtime_control_admits_cleanup_only(self):
        store = self.create(review="none")
        store.set_remote("fake_owned", "fake_endpoint")
        with (
            patch.object(job, "_admit") as admit,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            job.main(["pause", str(store.directory)])
        admit.assert_called_once()
        self.assertEqual(store.status()["desired_state"], "PAUSED")
        self.assertEqual(self.run_fake(store), "PAUSED")
        self.assertIsNone(store.remote())
        self.assertEqual(self.extracted(), [])

    def test_failed_worker_cli_exits_nonzero_without_invoking_dependencies(self):
        store = self.create(review="none")
        with (
            patch.object(job, "run_job", return_value="FAILED"),
            contextlib.redirect_stdout(io.StringIO()),
            self.assertRaises(SystemExit) as exit_status,
        ):
            job.main(["run", str(store.directory)])
        self.assertEqual(exit_status.exception.code, 1)

    def test_baseline_pause_finishes_checkpoint_and_resume_skips_completed_unit(self):
        store = self.create(review="none", chunk_size=1)
        self.after_baseline = lambda owned, pages: owned.request("pause")
        self.assertEqual(self.run_fake(store), "PAUSED")
        self.assertIsNotNone(store.get_checkpoint("baseline_0000"))
        self.assertIsNone(store.remote())
        self.assertEqual(self.extracted(), [[1]])
        self.after_baseline = None
        store.request("resume")
        self.assertEqual(self.run_fake(store), "COMPLETE")
        self.assertEqual(self.extracted(), [[1], [2], [3]])

    def test_model_pause_finishes_one_page_checkpoint_and_resume_skips_it(self):
        store = self.create(review="all")
        self.after_model = lambda page: store.request("pause")
        self.assertEqual(self.run_fake(store), "PAUSED")
        self.assertIsNotNone(store.get_checkpoint("sol_page0001"))
        prepared = store.get_checkpoint("prepare_0000")
        snapshot = {
            record["path"]: record["sha256"] for record in prepared["artifacts"]
        }
        self.assertIsNone(store.remote())
        self.after_model = None
        store.request("resume")
        self.assertEqual(self.run_fake(store), "COMPLETE")
        self.assertEqual(self.model_calls, [1, 2, 3])
        self.assertEqual(
            snapshot,
            {
                record["path"]: record["sha256"]
                for record in store.get_checkpoint("prepare_0000")["artifacts"]
            },
        )

    def test_cancel_drains_current_sdk_unit_and_does_not_publish(self):
        store = self.create(review="all")
        self.after_model = lambda page: store.request("cancel")
        self.assertEqual(self.run_fake(store), "CANCELLED")
        self.assertEqual(self.model_calls, [1])
        self.assertIsNotNone(store.get_checkpoint("sol_page0001"))
        self.assertFalse((self.output(store) / "document.md").exists())
        before = len(self.events(store))
        self.assertEqual(self.run_fake(store), "CANCELLED")
        self.assertEqual(len(self.events(store)), before)

    def test_cancel_can_reconcile_owned_remote_even_when_source_no_longer_matches(self):
        store = self.create(review="all")
        store.set_remote("fake_owned", "fake_endpoint")
        self.source.write_bytes(b"changed synthetic source")
        store.request("cancel")
        self.assertEqual(self.run_fake(store), "CANCELLED")
        self.assertIsNone(store.remote())
        self.assertEqual(self.extracted(), [])
        self.assertEqual(self.model_calls, [])
        self.assertIn(("reconcile", "fake_owned"), self.operations)

    def test_crash_after_baseline_checkpoint_reconciles_remote_then_skips_chunk(self):
        store = self.create(review="none", chunk_size=1)
        original = JobStore.checkpoint

        def checkpoint(owned, key, *args, **kwargs):
            result = original(owned, key, *args, **kwargs)
            if key == "baseline_0000":
                raise Crash()
            return result

        with patch.object(JobStore, "checkpoint", checkpoint), self.assertRaises(Crash):
            self.run_fake(store)
        # Simulate persisted ownership after actual process death (whose finally
        # blocks would not run). Only this fake job's remote is reconciled.
        store.set_remote("fake_owned", "fake_endpoint")
        self.assertEqual(self.run_fake(store), "COMPLETE")
        self.assertEqual(self.extracted(), [[1], [2], [3]])
        reconcile = self.operations.index(("reconcile", "fake_owned"))
        second = self.operations.index(("extract", [2]))
        self.assertLess(reconcile, second)

    def test_unknown_sdk_attempt_is_not_blindly_resubmitted(self):
        store = self.create(review="all")
        self.model_crash = True
        with self.assertRaises(Crash):
            self.run_fake(store)
        self.model_crash = False
        self.assertEqual(self.run_fake(store), "COMPLETE_WITH_WARNINGS")
        self.assertEqual(self.model_calls, [1, 2, 3])  # page 1 was NOT requested twice.
        checkpoint = store.get_checkpoint("sol_page0001")
        self.assertEqual(checkpoint["data"]["warning"], "unknown_previous_request")
        self.assertGreaterEqual(job._token_usage(store), job.TOKEN_RESERVATION)
        page = (self.output(store) / "pages/page_0001.md").read_text()
        self.assertIn("Baseline page 1", page)
        self.assertNotIn("Automated transcription", page)

    def test_source_or_recipe_change_blocks_before_remote_or_model_work(self):
        store = self.create(review="all")
        original = self.source.read_bytes()
        self.source.write_bytes(original + b"\n% identity changed\n")
        self.assertEqual(self.run_fake(store), "BLOCKED")
        self.assertEqual(self.operations, [])
        self.source.write_bytes(original)
        with patch.object(job, "recipe_fingerprint", return_value="changed"):
            self.assertEqual(self.run_fake(store), "BLOCKED")
        self.assertEqual(self.operations, [])
        self.assertEqual(self.model_calls, [])
        self.assertEqual(store.spec()["source_sha256"], job._sha(self.source))

    def baseline_only(self, **options):
        store = self.create(
            **({"project": f"repair_{uuid.uuid4().hex}", "review": "none"} | options)
        )
        with (
            patch.object(job, "_render", side_effect=ValueError("preparation failed")),
            patch.object(
                job.time,
                "sleep",
                side_effect=AssertionError(
                    "Unexpected resource wait in baseline-only fixture"
                ),
            ),
        ):
            self.assertEqual(self.run_fake(store), "BLOCKED")
        self.assertIsNone(store.remote())
        return store

    def test_explicit_baseline_repair_preserves_provenance_and_reuses_without_gpu(self):
        store = self.baseline_only(chunk_size=1)
        original = store.spec()
        saved = [store.get_checkpoint(f"baseline_{index:04d}") for index in range(3)]
        artifacts = {
            item["path"]: (store.directory / item["path"]).read_bytes()
            for checkpoint in saved
            for item in checkpoint["artifacts"]
        }
        operations = list(self.operations)
        unknown = store.start_attempt("colab_stream", "extract_stream", [1, 2, 3])
        store.finish_attempt(unknown, "UNKNOWN")
        with patch.object(job, "recipe_fingerprint", return_value="fixed-recipe"):
            # Ordinary resume is still strict, even with a complete valid baseline.
            self.assertEqual(self.run_fake(store), "BLOCKED")
            self.assertEqual(self.operations, operations)
            self.assertEqual(store.spec(), original)
            status = job.repair_baseline(store.directory)
            self.assertEqual(status["state"], "BLOCKED")
            self.assertEqual(status["desired_state"], "RUNNING")
            self.assertEqual(status["unknown_attempts"], 1)  # Not relabeled success.
            expected = original | {
                "recipe_fingerprint": "fixed-recipe",
                "baseline_recipe_fingerprint": original["recipe_fingerprint"],
            }
            self.assertEqual(store.spec(), expected)
            event = self.events(store, "baseline_recipe_repaired")
            self.assertEqual(len(event), 1)
            self.assertEqual(
                event[0]["data"]["previous_recipe_fingerprint"],
                original["recipe_fingerprint"],
            )
            self.assertEqual(
                event[0]["data"]["current_recipe_fingerprint"], "fixed-recipe"
            )
            self.assertEqual(
                [store.get_checkpoint(f"baseline_{index:04d}") for index in range(3)],
                saved,
            )
            for path, content in artifacts.items():
                self.assertEqual((store.directory / path).read_bytes(), content)
            self.assertEqual(self.operations, operations)
            self.assertEqual(self.model_calls, [])
            with self.assertRaises(JobStoreError):
                job.repair_baseline(store.directory)  # No duplicate adoption event.
            store.request("resume")
            self.assertEqual(self.run_fake(store), "COMPLETE")
        self.assertEqual(self.operations, operations)
        self.assertEqual(self.model_calls, [])

    def test_baseline_repair_cli_only_prepares_and_does_not_admit(self):
        store = self.baseline_only()
        store.request("pause")
        with (
            patch.object(job, "recipe_fingerprint", return_value="fixed-recipe"),
            patch.object(job, "_admit", side_effect=AssertionError("No admission")),
            patch.object(job, "run_job", side_effect=AssertionError("No execution")),
            patch.object(job, "ColabBackend", side_effect=AssertionError("No cloud")),
            patch("subprocess.Popen", side_effect=AssertionError("No commands")),
            contextlib.redirect_stdout(io.StringIO()) as output,
        ):
            job.main(["repair-baseline", str(store.directory)])
        self.assertEqual(json.loads(output.getvalue())["state"], "BLOCKED")
        self.assertEqual(store.status()["desired_state"], "PAUSED")
        self.assertEqual(self.model_calls, [])

    def test_baseline_repair_rejects_incomplete_corrupt_or_mismatched_checkpoints(self):
        for defect in ("missing", "corrupt", "order", "unbound", "extra"):
            with self.subTest(defect=defect):
                store = self.baseline_only(chunk_size=1)
                checkpoint = store.get_checkpoint("baseline_0000")
                with store._connect() as con:
                    if defect == "missing":
                        con.execute("DELETE FROM checkpoints WHERE key='baseline_0002'")
                    elif defect == "order":
                        con.execute(
                            "UPDATE checkpoints SET pages='[2]' WHERE key='baseline_0000'"
                        )
                    elif defect == "unbound":
                        page_path = str(
                            Path(checkpoint["data"]["baseline_project"])
                            / "pages/page_0001.md"
                        )
                        artifacts = [
                            item
                            for item in checkpoint["artifacts"]
                            if str(store.directory / item["path"]) != page_path
                        ]
                        con.execute(
                            "UPDATE checkpoints SET artifacts=? WHERE key='baseline_0000'",
                            (json.dumps(artifacts),),
                        )
                if defect == "corrupt":
                    (store.directory / checkpoint["artifacts"][0]["path"]).write_bytes(
                        b"changed"
                    )
                elif defect == "extra":
                    store.checkpoint("baseline_9999", "baseline", [1], [], data={})
                before_spec, before_events = store.spec(), self.events(store)
                with (
                    patch.object(
                        job, "recipe_fingerprint", return_value="fixed-recipe"
                    ),
                    self.assertRaises((ValueError, JobStoreError)),
                ):
                    job.repair_baseline(store.directory)
                self.assertEqual(store.spec(), before_spec)
                self.assertEqual(self.events(store), before_events)

    def test_baseline_repair_rejects_changed_source_or_software(self):
        for identity in ("source", "software", "python", "repo"):
            with self.subTest(identity=identity):
                store = self.baseline_only()
                spec, before = store.spec(), self.events(store)
                source, sdk = self.source.read_bytes(), self.sdk.read_bytes()
                if identity == "source":
                    self.source.write_bytes(source + b"changed")
                elif identity == "software":
                    self.sdk.write_bytes(sdk + b"changed")
                else:
                    spec[identity] += ".different"
                    with store._connect() as con:
                        con.execute("UPDATE job SET spec=?", (json.dumps(spec),))
                try:
                    with (
                        patch.object(
                            job, "recipe_fingerprint", return_value="fixed-recipe"
                        ),
                        self.assertRaises(ValueError),
                    ):
                        job.repair_baseline(store.directory)
                    self.assertEqual(store.spec(), spec)
                    self.assertEqual(self.events(store), before)
                finally:
                    self.source.write_bytes(source)
                    self.sdk.write_bytes(sdk)

    def test_baseline_repair_rejects_active_owner_model_downstream_and_terminal_state(
        self,
    ):
        defects = (
            "claim",
            "remote",
            "active",
            "model",
            "prepare",
            "sol",
            "render",
            "publication_archive",
            "published",
            "discarded",
            "publication_ready",
            "RUNNING",
            "QUEUED",
            "WAITING_FOR_SOL",
            "REPAIRING",
            "COMPLETE",
            "COMPLETE_WITH_WARNINGS",
            "CANCELLED",
            "cancel_request",
        )
        for defect in defects:
            with self.subTest(defect=defect):
                store = self.baseline_only()
                if defect == "remote":
                    store.set_remote("owned", "endpoint")
                elif defect in {"active", "model"}:
                    attempt = store.start_attempt(
                        "baseline_0000" if defect == "active" else "sol_page0001",
                        "extract" if defect == "active" else "sol",
                        [1],
                    )
                    if defect == "model":
                        store.finish_attempt(attempt, "FAILED")
                elif defect in {
                    "prepare",
                    "sol",
                    "render",
                    "publication_archive",
                    "published",
                }:
                    store.checkpoint(defect, defect, [1], [], data={})
                elif defect in {"discarded", "publication_ready"}:
                    store.event(
                        "artifacts_discarded" if defect == "discarded" else defect,
                        "not repairable",
                    )
                elif defect == "cancel_request":
                    store.request("cancel")
                elif defect != "claim":
                    store.set_state(defect, "not inactive baseline")
                spec, events = store.spec(), self.events(store)
                with (
                    store.claim() if defect == "claim" else contextlib.nullcontext(),
                    patch.object(
                        job, "recipe_fingerprint", return_value="fixed-recipe"
                    ),
                    self.assertRaises(
                        OwnedError if defect == "claim" else JobStoreError
                    ),
                ):
                    job.repair_baseline(store.directory)
                self.assertEqual(store.spec(), spec)
                self.assertEqual(self.events(store), events)
                if defect == "remote":
                    # Subcases share a jobs root. Do not queue the next fixture
                    # behind this deliberately injected, nonexistent runtime.
                    store.clear_remote()

    def test_duplicate_claim_returns_without_any_state_or_resource_mutation(self):
        store = self.create()
        before = self.events(store)
        log = (self.output(store) / "job.log").read_bytes()
        with store.claim():
            self.assertEqual(self.run_fake(store), "already_running")
        self.assertEqual(self.events(store), before)
        self.assertEqual((self.output(store) / "job.log").read_bytes(), log)
        self.assertEqual(self.operations, [])

    def test_queued_resource_waits_cooperatively_without_stopping_other_job(self):
        import fcntl
        import os

        store = self.create()
        path = store.directory.parent / ".colab.lock"
        fd = os.open(path, os.O_CREAT | os.O_RDWR, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            with patch.object(
                job.time, "sleep", side_effect=lambda _: store.request("pause")
            ):
                self.assertEqual(self.run_fake(store), "PAUSED")
        finally:
            os.close(fd)
        self.assertEqual(self.operations, [])
        self.assertEqual(
            len(
                [
                    event
                    for event in self.events(store, "state")
                    if event["data"]["state"] == "QUEUED"
                ]
            ),
            1,
        )

    def test_default_caps_are_not_invented_free_tier_entitlements(self):
        store = self.create(review="none")
        self.assertEqual(job.budget_limits(store), (None, None))
        self.assertIsNone(store.spec()["max_runtime_seconds"])
        self.assertIsNone(store.spec()["max_total_tokens"])

    def test_temporary_colab_refusal_waits_then_resumes_without_a_budget_grant(self):
        store = self.create(review="none")
        failures = [2]
        waits = []

        class Unavailable(FakeBackend):
            def extract_pending(backend, chunks, callback):
                if failures[0]:
                    failures[0] -= 1
                    raise job.ColabUnavailable("resource_unavailable")
                return super().extract_pending(chunks, callback)

        def wait(owner, resource):
            waits.append(resource)
            self.assertIsNone(owner.remote())
            self.assertEqual(owner.status()["state"], "WAITING_FOR_COLAB")

        with patch.object(
            self, "backend", lambda owner, **kwargs: Unavailable(self, owner, **kwargs)
        ):
            self.assertEqual(self.run_fake(store, waiter=wait), "COMPLETE")
        self.assertEqual(waits, ["colab", "colab"])
        self.assertEqual(self.extracted(), [[1, 2, 3]])
        self.assertEqual(len(self.events(store, "resource_wait")), 2)
        self.assertEqual(len(self.events(store, "resource_available")), 1)

    def test_runtime_reclaimed_after_checkpoint_repeats_only_missing_pages(self):
        store = self.create(review="none", chunk_size=1)
        reclaimed = [False]

        class Reclaimed(FakeBackend):
            def extract_pending(backend, chunks, callback):
                for key, pages in chunks:
                    if pages == [2] and not reclaimed[0]:
                        reclaimed[0] = True
                        backend.store.clear_remote()  # Fake public server-confirmed disappearance.
                        raise job.ColabUnavailable("runtime_disconnected")
                    if callback(key, backend.extract(pages, key)) != "continue":
                        break

        with patch.object(
            self, "backend", lambda owner, **kwargs: Reclaimed(self, owner, **kwargs)
        ):
            self.assertEqual(self.run_fake(store, waiter=lambda *_: None), "COMPLETE")
        self.assertEqual(self.extracted(), [[1], [2], [3]])

    def test_sol_admission_limit_waits_without_publishing_a_fallback_or_holding_t4(
        self,
    ):
        store = self.create(review="all")
        self.provider_limits = 1
        waits = []

        def wait(owner, resource):
            waits.append(resource)
            self.assertIsNone(owner.remote())
            self.assertIsNone(owner.get_checkpoint("sol_page0001"))
            self.assertFalse((self.output(owner) / "document.md").exists())

        self.assertEqual(self.run_fake(store, waiter=wait), "COMPLETE")
        self.assertEqual(waits, ["sol"])
        self.assertEqual(self.model_calls, [1, 1, 2, 3])
        self.assertEqual(job._token_usage(store), 450)
        self.assertEqual(self.extracted(), [[1, 2, 3]])

    def test_interrupted_definite_model_refusal_keeps_wait_and_does_not_become_unknown(
        self,
    ):
        store = self.create(review="all")
        self.provider_limits = 1

        def crash():
            raise Crash()

        self.after_rejection = crash
        with self.assertRaises(Crash):
            self.run_fake(store)
        self.after_rejection = None
        waits = []
        self.assertEqual(
            self.run_fake(store, waiter=lambda owner, resource: waits.append(resource)),
            "COMPLETE",
        )
        self.assertEqual(waits, ["sol"])
        self.assertEqual(self.model_calls, [1, 1, 2, 3])
        self.assertEqual(store.summary()["unknown_attempts"], 0)
        self.assertEqual(job._token_usage(store), 450)

    def test_saved_allocation_refusal_finishes_pending_bookkeeping_and_waits(self):
        store = self.create(review="none")
        attempt = store.start_attempt("colab_runtime", "allocation", [])
        store.set_remote(
            "refused-own-name",
            None,
            {"allocation_pending": True, "attempt_id": attempt},
        )
        store.finish_attempt(
            attempt,
            "LIMITED",
            {
                "known_rejected": True,
                "runtime_name": "refused-own-name",
                "reason": "resource_unavailable",
                "retry_after": 10,
            },
        )
        waits = []

        def wait(owner, resource):
            self.assertIsNone(owner.remote())
            waits.append(resource)

        self.assertEqual(self.run_fake(store, waiter=wait), "COMPLETE")
        self.assertEqual(waits, ["colab"])
        events = self.events(store, "resource_wait")
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["data"]["source_attempt_id"], attempt)
        self.assertEqual(self.extracted(), [[1, 2, 3]])

    def test_completed_baseline_does_not_wait_for_unneeded_colab_reallocation(self):
        store = self.create(review="none")

        class Ended(FakeBackend):
            def extract_pending(backend, chunks, callback):
                super().extract_pending(chunks, callback)
                backend.store.clear_remote()
                raise job.ColabUnavailable("runtime_disconnected")

        with patch.object(
            self, "backend", lambda owner, **kwargs: Ended(self, owner, **kwargs)
        ):
            self.assertEqual(
                self.run_fake(
                    store, waiter=lambda *_: self.fail("No work needs Colab")
                ),
                "COMPLETE",
            )
        self.assertEqual(self.extracted(), [[1, 2, 3]])

    def test_unrecognized_provider_failure_blocks_instead_of_repeating_across_book(
        self,
    ):
        store = self.create(review="all")
        self.unknown_provider_error = True
        self.assertEqual(self.run_fake(store), "BLOCKED")
        self.assertEqual(self.model_calls, [1])
        self.assertFalse((self.output(store) / "document.md").exists())
        self.unknown_provider_error = False
        store.request("resume")
        self.assertEqual(self.run_fake(store), "COMPLETE_WITH_WARNINGS")
        self.assertEqual(
            self.model_calls, [1, 2, 3]
        )  # Unknown request is never automatically replayed.

    def test_saved_complete_result_after_crash_is_reused_without_another_model_call(
        self,
    ):
        store = self.create(review="all")

        def crash(page):
            if page == 1:
                raise Crash()

        self.after_model = crash
        with self.assertRaises(Crash):
            self.run_fake(store)
        self.after_model = None
        self.assertEqual(self.run_fake(store), "COMPLETE")
        self.assertEqual(self.model_calls, [1, 2, 3])

    def test_pause_interrupts_resource_wait_with_progress_preserved(self):
        store = self.create(review="none")

        class Unavailable(FakeBackend):
            def extract_pending(backend, chunks, callback):
                raise job.ColabUnavailable("resource_unavailable")

        def wait(owner, resource):
            owner.request("pause")
            raise job.WaitInterrupted("PAUSED")

        with patch.object(
            self, "backend", lambda owner, **kwargs: Unavailable(self, owner, **kwargs)
        ):
            self.assertEqual(self.run_fake(store, waiter=wait), "PAUSED")
        self.assertEqual(self.extracted(), [])
        self.assertFalse(store.summary()["intermediates_discarded"])

    def test_optional_token_budget_warns_but_required_baseline_is_published(self):
        store = self.create(review="all", max_total_tokens=0)
        self.assertEqual(self.run_fake(store), "COMPLETE_WITH_WARNINGS")
        self.assertEqual(self.model_calls, [])
        self.assertEqual(self.extracted(), [[1, 2, 3]])
        self.assertTrue((self.output(store) / "document.md").is_file())
        self.assertTrue((self.output(store) / "failure.log").is_file())
        self.assertIn(
            "Complete with warnings —",
            (self.output(store) / "job.log").read_text().splitlines()[-1],
        )

    def test_required_runtime_budget_blocks_until_explicit_grant_without_spec_mutation(
        self,
    ):
        store = self.create(review="none", max_runtime_minutes=1)
        original = store.spec()
        self.assertEqual(self.run_fake(store), "BLOCKED")
        self.assertEqual(self.operations, [])
        store.event(
            "budget_grant",
            "Synthetic authorized extra budget",
            data={"runtime_seconds": 3600, "tokens": 0},
        )
        store.request("resume")
        self.assertEqual(self.run_fake(store), "COMPLETE")
        self.assertEqual(store.spec(), original)

    def test_missing_required_page_cannot_count_as_complete(self):
        store = self.create(review="none")
        self.missing_page = True
        self.assertEqual(self.run_fake(store), "FAILED")
        self.assertIsNone(store.get_checkpoint("baseline_0000"))
        self.assertFalse((self.output(store) / "document.md").exists())
        self.assertTrue((self.output(store) / "failure.log").is_file())
        self.assertIsNone(store.remote())

    def test_unconfirmed_owned_cleanup_blocks_publication(self):
        store = self.create(review="none")
        self.cleanup_failure = True
        self.assertEqual(self.run_fake(store), "BLOCKED")
        self.assertIsNotNone(store.remote())
        self.assertFalse((self.output(store) / "document.md").exists())
        self.cleanup_failure = False
        self.assertEqual(self.run_fake(store), "COMPLETE")
        self.assertEqual(self.extracted(), [[1, 2, 3]])

    def test_reported_setup_and_completed_format_failures_are_not_lost_requests(self):
        self.model_fail = True
        original = self.model
        for count, stage in ((0, "configure"), (1, "validate_response")):
            store = self.create(project=f"known_failure_{count}", review="all")

            def known_failure(argv, phase, count=count, stage=stage):
                try:
                    return original(argv, phase)
                except job.CommandFailed:
                    directory = Path(argv[argv.index("--output") + 1])
                    (directory / "status.json").write_text(
                        json.dumps(
                            {
                                "status": "failed",
                                "requestCount": count,
                                "stage": stage,
                            }
                        )
                    )
                    raise

            with patch.object(self, "model", known_failure):
                self.assertEqual(
                    self.run_fake(store),
                    "BLOCKED" if stage == "configure" else "COMPLETE_WITH_WARNINGS",
                )
            self.assertEqual(store.summary()["unknown_attempts"], 0)
            self.assertEqual(job._unknown_sol(store), set())
            if stage == "configure":
                self.assertEqual(job._token_usage(store), 0)
                self.assertFalse((self.output(store) / "document.md").exists())
                continue
            code = (
                "sol_format_invalid"
                if stage == "validate_response"
                else "sol_unavailable"
            )
            self.assertIn(code, (self.output(store) / "failure.log").read_text())
            warnings = store.events(kind="warning")
            self.assertTrue(
                any(event["data"].get("code") == code for event in warnings)
            )

    def test_optional_failure_is_checkpointed_and_baseline_survives(self):
        store = self.create(review="all")
        self.model_fail = True
        self.assertEqual(self.run_fake(store), "COMPLETE_WITH_WARNINGS")
        self.assertEqual(self.model_calls, [1, 2, 3])
        self.assertTrue(store.get_checkpoint("sol_page0001")["data"]["failed"])
        self.assertEqual(job._token_usage(store), 150_000)
        self.assertIn(
            "Baseline page 2", (self.output(store) / "pages/page_0002.md").read_text()
        )
        self.model_fail = False
        self.assertEqual(self.run_fake(store), "COMPLETE_WITH_WARNINGS")
        self.assertEqual(self.model_calls, [1, 2, 3])

    def test_failed_optional_page_is_not_retried_after_nonterminal_resume(self):
        store = self.create(review="all")
        self.model_fail = True
        original = JobStore.checkpoint

        def checkpoint(owned, key, *args, **kwargs):
            result = original(owned, key, *args, **kwargs)
            if key == "sol_page0001":
                owned.request("pause")
            return result

        with patch.object(JobStore, "checkpoint", checkpoint):
            self.assertEqual(self.run_fake(store), "PAUSED")
        self.model_fail = False
        store.request("resume")
        self.assertEqual(self.run_fake(store), "COMPLETE_WITH_WARNINGS")
        self.assertEqual(self.model_calls, [1, 2, 3])
        self.assertTrue(store.get_checkpoint("sol_page0001")["data"]["failed"])

    def test_complete_but_tampered_receipt_hard_blocks_instead_of_fallback(self):
        store = self.create(review="all")
        self.model_tamper = True
        self.assertEqual(self.run_fake(store), "BLOCKED")
        self.assertFalse((self.output(store) / "document.md").exists())
        self.assertIsNone(store.get_checkpoint("render_0000"))
        self.assertIsNotNone(store.get_checkpoint("sol_page0001"))
        before = list(self.model_calls)
        self.assertEqual(self.run_fake(store), "BLOCKED")
        self.assertEqual(self.model_calls, before)

    def test_missing_usage_is_reserved_and_explicitly_not_measured(self):
        store = self.create(review="all")
        self.usage_missing = True
        self.assertEqual(self.run_fake(store), "COMPLETE")
        self.assertEqual(job._token_usage(store), 150_000)
        self.assertTrue(
            all(not event["data"]["measured"] for event in self.events(store, "usage"))
        )

    def test_archive_link_before_checkpoint_crash_resumes_identical_archive(self):
        store = self.create(review="none", chunk_size=1)
        original = JobStore.checkpoint

        def checkpoint(owned, key, *args, **kwargs):
            if key == "publication_archive":
                raise Crash()
            return original(owned, key, *args, **kwargs)

        with patch.object(JobStore, "checkpoint", checkpoint), self.assertRaises(Crash):
            self.run_fake(store)
        archive = store.directory / "publication.zip"
        before = archive.read_bytes()
        self.assertIsNone(store.get_checkpoint("publication_archive"))
        self.assertEqual(self.run_fake(store), "COMPLETE")
        self.assertEqual(archive.read_bytes(), before)
        self.assertEqual(self.extracted(), [[1], [2], [3]])
        with ZipFile(archive) as output:
            self.assertEqual(len(output.namelist()), 7)
            self.assertFalse(
                any(
                    name.endswith((".json", ".zip", ".log"))
                    for name in output.namelist()
                )
            )

    def test_collector_commit_before_published_checkpoint_is_idempotently_resumed(self):
        store = self.create(review="none")
        original = job.collect_extraction

        def collected(*args, **kwargs):
            original(*args, **kwargs)
            raise Crash()

        with (
            patch.object(job, "collect_extraction", side_effect=collected),
            self.assertRaises(Crash),
        ):
            self.run_fake(store)
        self.assertTrue((self.output(store) / "document.md").exists())
        self.assertIsNone(store.get_checkpoint("published"))
        self.assertEqual(self.run_fake(store), "COMPLETE")
        self.assertIsNotNone(store.get_checkpoint("published"))
        self.assertEqual(self.extracted(), [[1, 2, 3]])

    def test_completed_job_discards_intermediates_but_keeps_outputs_and_query_state(
        self,
    ):
        store = self.create(review="all")
        source = self.source.read_bytes()
        self.assertEqual(
            self.run_fake(store, cleanup=job.discard_intermediates), "COMPLETE"
        )
        self.assertTrue(store.summary()["intermediates_discarded"])
        self.assertEqual(store.summary()["progress"]["published_pages"], 3)
        self.assertEqual(self.source.read_bytes(), source)
        self.assertTrue((self.output(store) / "document.md").exists())
        self.assertTrue(
            {p.name for p in store.directory.iterdir()}
            <= {".lock", "job.sqlite3", "job.sqlite3-wal", "job.sqlite3-shm"}
        )
        self.assertIn(
            "Complete —", (self.output(store) / "job.log").read_text().splitlines()[-1]
        )

    def test_cancelled_job_discards_nonresumable_intermediates(self):
        store = self.create(review="none")
        self.after_baseline = lambda owner, pages: owner.request("cancel")
        self.assertEqual(
            self.run_fake(store, cleanup=job.discard_intermediates), "CANCELLED"
        )
        self.assertTrue(store.summary()["intermediates_discarded"])
        self.assertFalse((store.directory / "fake_baselines").exists())
        self.assertFalse((self.output(store) / "document.md").exists())

    def test_interrupted_postpublication_cleanup_resumes_without_checkpoint_artifacts(
        self,
    ):
        store = self.create(review="none")

        def interrupted(owner):
            job.discard_intermediates(owner)
            raise Crash()

        with self.assertRaises(Crash):
            self.run_fake(store, cleanup=interrupted)
        document = self.output(store) / "document.md"
        document.write_text("Human correction after published output\n")
        self.assertEqual(
            self.run_fake(store, cleanup=job.discard_intermediates), "COMPLETE"
        )
        self.assertEqual(
            document.read_text(), "Human correction after published output\n"
        )
        self.assertEqual(self.extracted(), [[1, 2, 3]])

    def test_local_recovery_uses_saved_records_replaces_reading_copy_and_discards_raw(
        self,
    ):
        self.legacy_json = True
        store = self.create(review="all")
        self.assertEqual(self.run_fake(store), "COMPLETE_WITH_WARNINGS")
        calls = list(self.model_calls)
        with patch("subprocess.Popen", side_effect=AssertionError("No new commands")):
            status = job.recover_job(store.directory)
        self.assertEqual(self.model_calls, calls)
        self.assertEqual(status["state"], "COMPLETE_WITH_WARNINGS")
        self.assertEqual(status["unknown_attempts"], 0)
        self.assertTrue(status["intermediates_discarded"])
        for page in (1, 2, 3):
            self.assertIn(
                f"Recovered literal page {page}",
                (self.output(store) / f"pages/page_{page:04d}.md").read_text(),
            )
        warning = (self.output(store) / "failure.log").read_text()
        self.assertNotIn("sol_unavailable", warning)
        self.assertNotIn("sol_format_invalid", warning)
        self.assertIn("source_uncertainty", warning)
        self.assertFalse(list(store.directory.rglob("raw-response.json")))
        self.assertFalse(list(store.directory.rglob("*backup*")))

    def test_interrupted_repair_cannot_finalize_the_previous_publication(self):
        self.legacy_json = True
        store = self.create(review="all")
        self.assertEqual(self.run_fake(store), "COMPLETE_WITH_WARNINGS")
        original = job.os.replace
        page = self.output(store) / "pages/page_0001.md"

        def interrupted(source, target):
            original(source, target)
            if target == page:
                raise Crash()

        with (
            patch.object(job.os, "replace", side_effect=interrupted),
            self.assertRaises(Crash),
        ):
            job.recover_job(store.directory)
        self.assertEqual(
            self.run_fake(store, cleanup=job.discard_intermediates), "REPAIRING"
        )
        self.assertFalse(store.summary()["intermediates_discarded"])
        self.assertEqual(
            job.recover_job(store.directory)["state"], "COMPLETE_WITH_WARNINGS"
        )
        self.assertEqual(self.model_calls, [1, 2, 3])

    def test_local_recovery_does_not_overwrite_unexpected_human_edits(self):
        self.legacy_json = True
        store = self.create(review="all")
        self.assertEqual(self.run_fake(store), "COMPLETE_WITH_WARNINGS")
        page = self.output(store) / "pages/page_0001.md"
        page.write_text("Human correction\n")
        with self.assertRaises(ValueError):
            job.recover_job(store.directory)
        self.assertEqual(page.read_text(), "Human correction\n")

    def test_resolved_failure_log_is_removed_without_a_backup(self):
        store = self.create(review="none")
        failure = self.output(store) / "failure.log"
        failure.write_text("earlier failure evidence\n")
        self.assertEqual(self.run_fake(store), "COMPLETE")
        self.assertFalse(failure.exists())
        evidence = list((store.directory / "failure_evidence").glob("*.log"))
        self.assertEqual(evidence, [])

    def test_completed_job_never_overwrites_later_human_corrections_or_checks_recipe(
        self,
    ):
        store = self.create(review="none")
        self.assertEqual(self.run_fake(store), "COMPLETE")
        document = self.output(store) / "document.md"
        document.write_text("Human correction after completion\n")
        self.source.write_bytes(b"human changed or moved the original later")
        before = self.events(store)
        with patch.object(
            job,
            "recipe_fingerprint",
            side_effect=AssertionError("No recipe check after complete"),
        ):
            self.assertEqual(self.run_fake(store), "COMPLETE")
        self.assertEqual(document.read_text(), "Human correction after completion\n")
        self.assertEqual(self.events(store), before)

    def test_terminal_log_is_repaired_without_new_events_or_work(self):
        store = self.create(review="none")
        self.assertEqual(self.run_fake(store), "COMPLETE")
        path = self.output(store) / "job.log"
        complete = path.read_bytes()
        path.write_bytes(b"\n".join(complete.splitlines()[:-1]) + b"\n")
        before = self.events(store)
        self.assertEqual(self.run_fake(store), "COMPLETE")
        self.assertEqual(path.read_bytes(), complete)
        self.assertEqual(self.events(store), before)

    def test_controls_and_bounded_queries_are_structured_and_terminal_controls_noop(
        self,
    ):
        store = self.create(
            review="none", max_runtime_minutes=60, max_total_tokens=1_000_000
        )
        directory = str(store.directory)
        with contextlib.redirect_stdout(io.StringIO()) as stream:
            job.main(["status", directory])
        status = json.loads(stream.getvalue())
        self.assertIn("usage", status)
        self.assertIn("checkpoints", status)
        with contextlib.redirect_stdout(io.StringIO()) as stream:
            job.main(
                [
                    "events",
                    directory,
                    "--after",
                    "0",
                    "--limit",
                    "1",
                    "--kind",
                    "created",
                ]
            )
        self.assertEqual(len(json.loads(stream.getvalue())), 1)
        with contextlib.redirect_stdout(io.StringIO()):
            job.main(["pause", directory])
        self.assertEqual(store.status()["desired_state"], "PAUSED")
        with (
            patch.object(job, "_admit") as admit,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            job.main(
                [
                    "resume",
                    directory,
                    "--extra-runtime-minutes",
                    "2",
                    "--extra-tokens",
                    "123",
                ]
            )
        admit.assert_called_once()
        self.assertEqual(job.budget_limits(store), (3720, 1_000_123))
        self.assertEqual(self.run_fake(store), "COMPLETE")
        before = self.events(store)
        with (
            patch.object(job, "_admit") as admit,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            for action in ("pause", "resume", "cancel"):
                job.main([action, directory])
        admit.assert_not_called()
        self.assertEqual(self.events(store), before)

    def test_start_reports_identity_and_detaches_without_waiting_for_model(self):
        with (
            patch.object(job.pdf_job_launchd, "launch") as launch,
            patch.object(job, "run_job", side_effect=AssertionError("Must detach")),
            contextlib.redirect_stdout(io.StringIO()) as stream,
        ):
            job.main(
                [
                    "start",
                    str(self.source),
                    "--project",
                    "cli_book",
                    "--review",
                    "none",
                    "--uv",
                    sys.executable,
                    "--jobs-root",
                    str(self.root / "jobs"),
                    "--output-root",
                    str(self.root / "pdf"),
                ]
            )
        identity = json.loads(stream.getvalue())
        self.assertEqual(set(identity), {"job_id", "workdir", "project", "log"})
        self.assertTrue(Path(identity["log"]).is_file())
        launch.assert_called_once()
        self.assertEqual(
            launch.call_args.kwargs["python"], job._absolute(sys.executable)
        )


if __name__ == "__main__":
    unittest.main()
