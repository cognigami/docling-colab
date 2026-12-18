"""Synthetic clocks and local stores only; never allocation/model requests."""

import tempfile
import unittest
from pathlib import Path

from scripts.pdf_job_retry import (
    WaitInterrupted,
    pending_wait,
    record_available,
    retry_delay,
    schedule_wait,
    wait_until_due,
)
from scripts.pdf_job_store import JobStore


class RetryTests(unittest.TestCase):
    def setUp(self):
        root = Path(".cache/tests").absolute()
        root.mkdir(parents=True, exist_ok=True)
        temporary = tempfile.TemporaryDirectory(dir=root, prefix="retry-")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        jobs, output = self.root / "jobs", self.root / "output"
        jobs.mkdir()
        output.mkdir()
        self.store = JobStore.create(jobs, "retry-test", {"output": str(output)})

    def test_exponential_backoff_is_bounded_not_a_reset_prediction(self):
        self.assertEqual(
            [retry_delay(i, jitter=0) for i in range(1, 8)],
            [900, 1800, 3600, 7200, 14400, 14400, 14400],
        )
        self.assertEqual(retry_delay(20, jitter=1), 14400)
        self.assertEqual(retry_delay(1, jitter=-1), 810)
        for value in (0, -1, True, 1.2):
            with self.assertRaises(ValueError):
                retry_delay(value)

    def test_provider_delay_is_never_shortened_to_local_backoff_cap(self):
        self.assertGreaterEqual(retry_delay(1, 86400, jitter=1), 86400)
        self.assertEqual(retry_delay(8, 60, jitter=0), 60)
        for value in (-1, float("nan"), True):
            with self.assertRaises(ValueError):
                retry_delay(1, value)

    def test_wait_schedule_is_durable_and_resets_only_on_observed_admission(self):
        first = schedule_wait(
            self.store,
            "colab",
            "resource_unavailable",
            now=100,
            jitter=0,
            source_attempt_id=1,
        )
        self.assertEqual(first["not_before"], 1000)
        self.assertFalse(first["quota_reset_known"])
        reopened = JobStore.open(self.store.directory)
        self.assertEqual(pending_wait(reopened, "colab"), first)
        self.assertEqual(
            schedule_wait(
                reopened, "colab", "resource_unavailable", now=1000, jitter=0
            )["attempt"],
            2,
        )
        record_available(reopened, "colab")
        self.assertIsNone(pending_wait(reopened, "colab"))
        self.assertEqual(
            schedule_wait(
                reopened, "colab", "runtime_disconnected", now=3000, jitter=0
            )["attempt"],
            1,
        )

    def test_wait_uses_local_clock_not_provider_polling(self):
        schedule_wait(
            self.store, "sol", "provider_admission_rejected", 5, now=0, jitter=0
        )
        clock = [0]
        sleeps = []

        def sleep(seconds):
            sleeps.append(seconds)
            clock[0] += seconds

        wait_until_due(self.store, "sol", now=lambda: clock[0], sleep=sleep)
        self.assertEqual(sleeps, [2, 2, 1])

    def test_pause_or_cancel_interrupts_the_wait_without_allocation(self):
        schedule_wait(self.store, "colab", "resource_unavailable", now=0, jitter=0)
        for action, desired in (("pause", "PAUSED"), ("cancel", "CANCELLED")):
            self.store.request(action)
            with self.assertRaises(WaitInterrupted) as caught:
                wait_until_due(
                    self.store,
                    "colab",
                    now=lambda: 0,
                    sleep=lambda _: self.fail("must not sleep"),
                )
            self.assertEqual(caught.exception.desired, desired)
            self.store.request("resume")
