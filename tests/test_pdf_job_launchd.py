import os
import plistlib
import shutil
import subprocess
import unittest
import uuid
from pathlib import Path
from unittest.mock import patch

from scripts import pdf_job_launchd as launcher
from scripts.pdf_job_store import JobStore


class LauncherTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(".cache/tests").absolute() / f"launchd-{uuid.uuid4().hex}"
        self.root.mkdir(parents=True)
        self.addCleanup(shutil.rmtree, self.root)
        jobs = self.root / "jobs"
        jobs.mkdir()
        output = self.root / "output"
        output.mkdir()
        self.repo = self.root / "repo"
        self.repo.mkdir()
        self.python = self.root / "python"
        self.python.write_text("test executable placeholder")
        self.python.chmod(0o700)
        self.venv_python = self.root / "venv-python"
        self.venv_python.symlink_to(self.python)
        self.store = JobStore.create(
            jobs,
            "job-1",
            {
                "output": str(output),
                "repo": str(self.repo),
                "python": str(self.venv_python),
            },
        )
        self.job = self.store.directory
        self.calls = []
        self.platform = patch.object(launcher.sys, "platform", "darwin")
        self.platform.start()
        self.addCleanup(self.platform.stop)

    def fake(self, argv):
        self.calls.append(argv)
        return subprocess.CompletedProcess(argv, 0, "", "")

    def start(self, command=None, **kwargs):
        return launcher.launch(
            self.job,
            repo=kwargs.get("repo", self.repo),
            python=kwargs.get("python", self.venv_python),
            command=command or self.fake,
        )

    def test_unique_attempts_and_whitelist(self):
        with patch.dict(
            os.environ,
            {
                "PATH": "/safe",
                "HOME": "/home/test",
                "API_KEY": "secret",
                "ACCESS_TOKEN": "secret2",
            },
            clear=True,
        ):
            first = self.start()
            second = self.start()
        self.assertNotEqual(first["label"], second["label"])
        self.assertEqual(first["state"], "bootstrap_requested")
        self.assertEqual(len(self.calls), 2)
        for call, result in zip(self.calls, (first, second)):
            self.assertEqual(call[:3], ["launchctl", "bootstrap", f"gui/{os.getuid()}"])
            raw = Path(call[3]).read_bytes()
            self.assertNotIn(b"secret", raw)
            plist = plistlib.loads(raw)
            self.assertEqual(plist["Label"], result["label"])
            self.assertEqual(
                plist["ProgramArguments"],
                [str(self.venv_python), "-m", "scripts.pdf_job", "run", str(self.job)],
            )
            self.assertEqual(plist["WorkingDirectory"], str(self.repo))
            self.assertTrue(plist["RunAtLoad"])
            self.assertFalse(plist["KeepAlive"])
            self.assertEqual(plist["ProcessType"], "Background")
            self.assertEqual(
                plist["EnvironmentVariables"], {"PATH": "/safe", "HOME": "/home/test"}
            )
            self.assertNotIn("job.log", plist["StandardOutPath"])
        self.assertNotEqual(self.calls[0][3], self.calls[1][3])
        status = launcher.inspect(
            self.job, command=lambda _: self.fail("no manager inspection")
        )
        self.assertFalse(status["lease_owned"])
        self.assertEqual(status["last_launch"]["label"], second["label"])
        self.assertEqual(status["last_launch"]["kind"], "launch_admitted")

    def test_fast_worker_completion_remains_the_last_human_log_entry(self):
        def finish_immediately(argv):
            self.store.set_state("COMPLETE", "Complete")
            return subprocess.CompletedProcess(argv, 0, "", "")

        result = self.start(finish_immediately)
        self.assertEqual(result["state"], "bootstrap_requested")
        log = Path(self.store.spec()["output"]) / "job.log"
        self.assertTrue(log.read_text().endswith("Complete\n"))
        self.assertEqual(self.store.events()[-1]["kind"], "state")

    def test_completion_before_admission_event_prevents_bootstrap(self):
        original = JobStore.event

        def complete_before_request(store, kind, *args, **kwargs):
            if kind == "launch_requested":
                store.set_state("COMPLETE", "Complete")
            return original(store, kind, *args, **kwargs)

        with patch.object(JobStore, "event", complete_before_request):
            result = self.start()
        self.assertEqual(result["state"], "COMPLETE")
        self.assertEqual(self.calls, [])
        self.assertTrue(
            (Path(self.store.spec()["output"]) / "job.log")
            .read_text()
            .endswith("Complete\n")
        )

    def test_lease_owned_is_noop(self):
        with self.store.claim():
            result = self.start()
            self.assertEqual(result["state"], "already_running")
            self.assertTrue(launcher.inspect(self.job)["lease_owned"])
        self.assertEqual(self.calls, [])

    def test_failed_bootstrap_never_retries(self):
        def failure(argv):
            self.calls.append(argv)
            return subprocess.CompletedProcess(argv, 5, "", "private text")

        with self.assertRaises(launcher.LaunchUnknown) as caught:
            self.start(failure)
        self.assertEqual(caught.exception.exitcode, 5)
        self.assertNotIn("private text", str(caught.exception))
        self.assertEqual(len(self.calls), 1)
        self.assertEqual(
            launcher.inspect(self.job)["last_launch"]["kind"], "launch_requested"
        )

    def test_spec_mismatch_blocks(self):
        with self.assertRaises(launcher.LaunchError):
            self.start(python=self.python)
        other = self.root / "other"
        other.mkdir()
        with self.assertRaises(launcher.LaunchError):
            self.start(repo=other)
        self.assertEqual(self.calls, [])

    def test_occupied_and_symlink_plist_protected(self):
        class Fixed:
            hex = "123456789abc" + "0" * 20

        plist = self.job / "launchd-123456789abc.plist"
        plist.write_text("occupied")
        with patch.object(launcher.uuid, "uuid4", return_value=Fixed()):
            with self.assertRaises(launcher.LaunchError):
                self.start()
            self.assertEqual(plist.read_text(), "occupied")
            plist.unlink()
            plist.symlink_to(self.python)
            with self.assertRaises(launcher.LaunchError):
                self.start()
        self.assertEqual(self.calls, [])

    def test_unsupported_and_symlink_job_dir(self):
        with patch.object(launcher.sys, "platform", "linux"):
            with self.assertRaises(launcher.LaunchError):
                self.start()
            with self.assertRaises(launcher.LaunchError):
                launcher.inspect(self.job)
        link = self.root / "job-link"
        link.symlink_to(self.job)
        with self.assertRaises(launcher.LaunchError):
            launcher.launch(
                link, repo=self.repo, python=self.venv_python, command=self.fake
            )
        self.assertEqual(self.calls, [])
