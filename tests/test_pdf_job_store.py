import json
import shutil
import unittest
import uuid
from pathlib import Path

from scripts.pdf_job_store import CheckpointError, JobStore, JobStoreError, OwnedError


class JobStoreTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(".cache/tests").absolute() / f"job-store-{uuid.uuid4().hex}"
        self.root.mkdir(parents=True)
        self.jobs = self.root / "jobs"
        self.jobs.mkdir()
        self.output = self.root / "output"
        self.output.mkdir()
        self.store = JobStore.create(
            self.jobs, "job-1", {"output": str(self.output), "test": True}
        )

    def tearDown(self):
        shutil.rmtree(self.root)

    def test_create_reopen_and_requests(self):
        store = JobStore.open(self.store.directory)
        self.assertEqual(store.spec()["test"], True)
        self.assertEqual(store.status()["id"], "job-1")
        store.set_state("RUNNING", "started")
        self.assertEqual(store.request("pause")["desired_state"], "PAUSED")
        self.assertEqual(store.status()["state"], "RUNNING")
        self.assertEqual(store.request("resume")["desired_state"], "RUNNING")
        self.assertEqual(store.request("cancel")["desired_state"], "CANCELLED")
        self.assertNotEqual(store.status()["state"], "COMPLETE")
        with self.assertRaises(ValueError):
            store.request("stop")
        with self.assertRaises(ValueError):
            JobStore.create(self.jobs, "../bad", {"output": str(self.output)})
        with self.assertRaises(FileExistsError):
            JobStore.create(self.jobs, "other", {"output": str(self.output)})

    def test_terminal_controls_and_conditional_metadata_cannot_follow_complete(self):
        self.store.set_state("PAUSED", "Paused")
        self.assertIsNotNone(
            self.store.event("budget_grant", "Grant", unless_terminal=True)
        )
        self.store.set_state("COMPLETE", "Complete")
        before = (self.output / "job.log").read_bytes()
        for action in ("pause", "resume", "cancel"):
            self.assertEqual(self.store.request(action)["state"], "COMPLETE")
        self.assertIsNone(
            self.store.event("budget_grant", "Late grant", unless_terminal=True)
        )
        self.assertIsNone(
            self.store.event("launch_admitted", "Late admission", active_only=True)
        )
        self.assertEqual((self.output / "job.log").read_bytes(), before)

    def test_durable_other_runtime_owners_survive_worker_lease_release(self):
        output = self.root / "other-output"
        output.mkdir()
        other = JobStore.create(self.jobs, "job-2", {"output": str(output)})
        other.set_remote("owned-runtime", "endpoint")
        owners = JobStore.remote_owners(self.jobs, exclude=self.store.directory)
        self.assertEqual(owners, [{"job_id": "job-2", "runtime_name": "owned-runtime"}])
        with other.claim():
            self.assertEqual(
                JobStore.remote_owners(self.jobs, exclude=self.store.directory), owners
            )
        other.clear_remote()
        self.assertEqual(
            JobStore.remote_owners(self.jobs, exclude=self.store.directory), []
        )
        pending = self.jobs / "initializing-job"
        pending.mkdir()
        (pending / ".initializing").touch()
        (pending / "job.sqlite3").touch()
        self.assertEqual(
            JobStore.remote_owners(self.jobs, exclude=self.store.directory), []
        )
        (pending / ".initializing").unlink()
        with self.assertRaises(JobStoreError):
            JobStore.remote_owners(self.jobs, exclude=self.store.directory)

    def test_log_repair_and_event_queries(self):
        first = self.store.event(
            "page", "first\nline", page=1, data={"secret": "not-in-log"}
        )
        second = self.store.event("page", "second", page=2)
        log = self.output / "job.log"
        content = log.read_bytes()
        self.assertNotIn(b"not-in-log", content)
        self.assertIn(b"first line", content)
        lines = content.splitlines(keepends=True)
        log.write_bytes(b"".join(lines[:-1]) + b"partial")
        self.store.sync_log()
        self.store.sync_log()
        self.assertEqual(log.read_bytes(), content)
        self.assertEqual([e["id"] for e in self.store.events(after=first)], [second])
        self.assertEqual(
            self.store.events(kind="page", page=1)[0]["data"], {"secret": "not-in-log"}
        )
        for i in range(205):
            self.store.event("many", str(i))
        self.assertEqual(len(self.store.events(limit=500)), 200)
        log.write_bytes(lines[1] + lines[0])
        with self.assertRaises(JobStoreError):
            self.store.sync_log()

    def test_checkpoints_and_invalid_artifacts(self):
        artifact = self.store.directory / "page.md"
        artifact.write_text("content")
        outside = self.root / "source.pdf"
        outside.write_bytes(b"original")
        cp = self.store.checkpoint("page", "extract", [1], [artifact], {"x": 1})
        self.assertEqual(cp["artifacts"][0]["path"], "page.md")
        self.assertEqual(cp["artifacts"][0]["size"], 7)
        self.assertEqual(
            self.store.checkpoint("page", "extract", [1], [artifact], {"x": 1}), cp
        )
        other = self.store.directory / "other.md"
        other.write_text("different")
        with self.assertRaises(CheckpointError):
            self.store.checkpoint("page", "extract", [1], [other], {"x": 1})
        self.assertEqual(self.store.get_checkpoint("page"), cp)
        with self.assertRaises(CheckpointError):
            self.store.checkpoint(
                "page", "extract", [1], [self.store.directory / "missing"]
            )
        self.assertEqual(self.store.get_checkpoint("page"), cp)
        with self.assertRaises(CheckpointError):
            self.store.checkpoint("outside", "extract", [], [outside])
        with self.assertRaises(CheckpointError):
            self.store.checkpoint(
                "db", "extract", [], [self.store.directory / "job.sqlite3"]
            )
        artifact.write_text("tampered")
        with self.assertRaises(CheckpointError):
            self.store.get_checkpoint("page")
        self.assertEqual(self.store.get_checkpoint("page", verify=False), cp)
        artifact.unlink()
        with self.assertRaises(CheckpointError):
            self.store.get_checkpoint("page")
        artifact.symlink_to(outside)
        with self.assertRaises(CheckpointError):
            self.store.get_checkpoint("page")
        self.assertEqual(outside.read_bytes(), b"original")

    def baseline_repair_fixture(self):
        spec = self.store.spec() | {
            "pages": [1],
            "chunk_size": 1,
            "recipe_fingerprint": "original",
        }
        with self.store._connect() as con:
            con.execute("UPDATE job SET spec=?", (json.dumps(spec),))
        artifact = self.store.directory / "page.md"
        artifact.write_text("original baseline")
        checkpoint = self.store.checkpoint("baseline_0000", "baseline", [1], [artifact])
        self.store.set_state("BLOCKED", "requires explicit repair")
        return spec, [checkpoint]

    def test_baseline_recipe_adoption_is_conditional_and_preserves_original_provenance(
        self,
    ):
        spec, checkpoints = self.baseline_repair_fixture()
        before_events = self.store.events(limit=200)
        before_status = self.store.status()
        before_bytes = (self.store.directory / "page.md").read_bytes()
        with self.store.claim():
            self.store._adopt_baseline_recipe(spec, "fixed", checkpoints)
        adopted = self.store.spec()
        self.assertEqual(
            adopted,
            spec
            | {
                "recipe_fingerprint": "fixed",
                "baseline_recipe_fingerprint": "original",
            },
        )
        self.assertEqual(self.store.get_checkpoint("baseline_0000"), checkpoints[0])
        self.assertEqual((self.store.directory / "page.md").read_bytes(), before_bytes)
        self.assertEqual(self.store.status()["state"], before_status["state"])
        self.assertEqual(
            self.store.status()["desired_state"], before_status["desired_state"]
        )
        events = self.store.events(after=before_events[-1]["id"])
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["kind"], "baseline_recipe_repaired")
        self.assertEqual(events[0]["data"]["previous_recipe_fingerprint"], "original")
        self.assertEqual(events[0]["data"]["current_recipe_fingerprint"], "fixed")
        with self.store.claim():
            self.store._adopt_baseline_recipe(adopted, "next-fix", checkpoints)
        self.assertEqual(self.store.spec()["baseline_recipe_fingerprint"], "original")
        self.assertEqual(self.store.spec()["recipe_fingerprint"], "next-fix")

    def test_baseline_recipe_adoption_rejects_stale_spec_without_event(self):
        spec, checkpoints = self.baseline_repair_fixture()
        changed = spec | {"max_total_tokens": 123}
        with self.store._connect() as con:
            con.execute("UPDATE job SET spec=?", (json.dumps(changed),))
        before = self.store.events(limit=200)
        with self.store.claim(), self.assertRaises(JobStoreError):
            self.store._adopt_baseline_recipe(spec, "fixed", checkpoints)
        self.assertEqual(self.store.spec(), changed)
        self.assertEqual(self.store.events(limit=200), before)

    def test_baseline_recipe_adoption_rechecks_database_after_byte_verification(self):
        spec, checkpoints = self.baseline_repair_fixture()
        # A verified snapshot cannot authorize newly inserted downstream work.
        self.store.checkpoint("prepare_0000", "prepare", [1], [], data={})
        before = self.store.events(limit=200)
        with self.store.claim(), self.assertRaises(JobStoreError):
            self.store._adopt_baseline_recipe(spec, "fixed", checkpoints)
        self.assertEqual(self.store.spec(), spec)
        self.assertEqual(self.store.events(limit=200), before)

    def test_baseline_recipe_adoption_rechecks_cancellation_without_event(self):
        spec, checkpoints = self.baseline_repair_fixture()
        with self.store.claim():
            # Control requests do not take the worker claim.
            self.store.request("cancel")
            before = self.store.events(limit=200)
            with self.assertRaises(JobStoreError):
                self.store._adopt_baseline_recipe(spec, "fixed", checkpoints)
        self.assertEqual(self.store.spec(), spec)
        self.assertEqual(self.store.events(limit=200), before)
        self.assertEqual(self.store.status()["desired_state"], "CANCELLED")

    def test_symlink_job_directory_is_rejected(self):
        alias = self.root / "alias"
        alias.symlink_to(self.store.directory, target_is_directory=True)
        with self.assertRaises(JobStoreError):
            JobStore.open(alias)
        self.assertEqual(self.store.status()["id"], "job-1")

    def test_ownership_attempt_recovery_remote(self):
        other = JobStore.open(self.store.directory)
        with self.store.claim():
            with self.assertRaises(OwnedError), other.claim():
                pass
            attempt = self.store.start_attempt("batch", "extract", [1, 2])
            self.store.set_remote("runtime", "runtime-id", {"owned": True})
            recovered = self.store.recover_inflight()
            self.assertEqual(recovered[0]["id"], attempt)
            self.assertEqual(recovered[0]["state"], "UNKNOWN")
            self.assertEqual(self.store.summary()["unknown_attempts"], 1)
            self.assertEqual(self.store.remote()["runtime_id"], "runtime-id")
            self.store.clear_remote()
            self.assertIsNone(self.store.remote())
        with other.claim():
            pass


if __name__ == "__main__":
    unittest.main()
