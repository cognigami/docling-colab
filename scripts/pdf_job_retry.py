"""Polite availability retries, never an estimate of a provider's remaining quota."""

import math
import random
import time
from datetime import UTC, datetime

from scripts.pdf_job_runtime import all_events

RESOURCES = {"colab": "WAITING_FOR_COLAB", "sol": "WAITING_FOR_SOL"}


class ProviderLimited(RuntimeError):
    def __init__(self, resource, reason, retry_after=None):
        if resource not in RESOURCES:
            raise ValueError("Unsupported resource")
        super().__init__(f"{resource} temporarily unavailable")
        self.resource, self.reason, self.retry_after = resource, reason, retry_after


class WaitInterrupted(RuntimeError):
    def __init__(self, desired):
        super().__init__("Resource wait interrupted")
        self.desired = desired


def pending_wait(store, resource):
    if resource not in RESOURCES:
        raise ValueError("Unsupported resource")
    pending = None
    for event in all_events(store):
        data = event["data"] or {}
        if data.get("resource") != resource:
            continue
        if event["kind"] == "resource_wait":
            pending = data
        elif event["kind"] in {"resource_available", "resource_not_needed"}:
            pending = None
    return pending


def retry_delay(attempt, retry_after=None, *, jitter=None):
    """15m, 30m, 1h, 2h, then at most 4h; explicit provider delay takes precedence.

    Jitter avoids synchronized clients. A provider's Retry-After is a lower bound,
    not a claim that admission will succeed at that time. Fallback delay is only
    our next polite attempt, never a predicted reset time.
    """
    if type(attempt) is not int or attempt < 1:
        raise ValueError("Invalid retry attempt")
    jitter = random.uniform(-1, 1) if jitter is None else jitter
    if type(jitter) not in (int, float) or not -1 <= jitter <= 1:
        raise ValueError("Invalid jitter")
    if retry_after is not None:
        if (
            type(retry_after) not in (int, float)
            or not math.isfinite(retry_after)
            or retry_after < 0
        ):
            raise ValueError("Invalid provider retry delay")
        return max(5, retry_after + max(0, jitter) * min(30, retry_after * 0.1))
    base = min(14400, 900 * 2 ** min(attempt - 1, 4))
    return min(14400, base * (1 + 0.1 * jitter))


def schedule_wait(
    store,
    resource,
    reason,
    retry_after=None,
    *,
    now=None,
    jitter=None,
    source_attempt_id=None,
):
    previous = pending_wait(store, resource)
    attempt = 1 if previous is None else previous["attempt"] + 1
    delay = retry_delay(attempt, retry_after, jitter=jitter)
    now = time.time() if now is None else now
    try:
        next_attempt_at = datetime.fromtimestamp(now + delay, UTC).isoformat()
    except (OverflowError, OSError, ValueError):
        raise ValueError("Provider retry deadline is out of range") from None
    data = {
        "resource": resource,
        "attempt": attempt,
        "reason": reason,
        "source_attempt_id": source_attempt_id,
        "delay_seconds": delay,
        "not_before": now + delay,
        "next_attempt_at": next_attempt_at,
        "provider_reported_delay": retry_after is not None,
        "quota_reset_known": False,
    }
    store.event(
        "resource_wait",
        f"Waiting for {resource}; next admission no earlier than {next_attempt_at} (availability not guaranteed)",
        data=data,
    )
    store.set_state(
        RESOURCES[resource],
        f"Waiting for {resource}; checkpoints retained, no compute held",
    )
    return data


def wait_until_due(store, resource, *, now=None, sleep=None):
    pending = pending_wait(store, resource)
    if pending is None:
        return
    now, sleep = now or time.time, sleep or time.sleep
    if (
        pending["not_before"] > now()
        and store.status()["desired_state"] == "RUNNING"
        and store.status()["state"] != RESOURCES[resource]
    ):
        store.set_state(
            RESOURCES[resource],
            f"Waiting for {resource}; persisted admission retry deadline remains in force",
        )
    while True:
        desired = store.status()["desired_state"]
        if desired != "RUNNING":
            raise WaitInterrupted(desired)
        remaining = pending["not_before"] - now()
        if remaining <= 0:
            return
        sleep(min(2, remaining))  # Local cooperative control only; no provider poll.


def clear_unused_wait(store, resource):
    if pending_wait(store, resource) is not None:
        store.event(
            "resource_not_needed",
            f"No further {resource} admission needed for committed work",
            data={"resource": resource},
        )


def record_available(store, resource):
    if pending_wait(store, resource) is not None:
        store.event(
            "resource_available",
            f"{resource} admission succeeded; remaining quota remains unknown",
            data={"resource": resource},
        )
