"""Execution and selection helpers for durable jobs; no model calls at import."""

import json
import math
import os
import re
import subprocess
import threading
import time
from datetime import UTC, datetime
from pathlib import Path
from zipfile import ZipFile


class CommandFailed(RuntimeError):
    def __init__(self, stage, returncode, *, reason="unknown", retry_after=None):
        super().__init__(f"Command failed during {stage} (exit {returncode})")
        self.stage, self.returncode = stage, returncode
        self.reason, self.retry_after = reason, retry_after


def command_failure_signal(stage, stdout, stderr):
    """Classify explicit CLI signals in memory; never log arbitrary auth output.

    These are hints, not proof of runtime absence or rejected allocation. The
    backend must establish ownership/outcome before permitting another attempt.
    """
    text = stdout + "\n" + stderr
    reason = "unknown"
    if (
        stage == "allocate"
        and "[colab] Allocation refused (precondition failed)." in text
    ):
        reason = "allocation_refused"
    elif stage == "allocate" and re.search(
        r"resource[_ -]exhausted|gpu (?:usage |allocation )?(?:limit|quota)|gpu.*(?:unavailable|not available)|no (?:available )?gpu",
        text,
        re.IGNORECASE,
    ):
        reason = "resource_unavailable"
    elif re.search(
        r"(?:HTTP|status(?: code)?)[\s:=]+429\b|rate_limit_exceeded|too many requests",
        text,
        re.IGNORECASE,
    ):
        reason = "rate_limited"
    elif re.search(
        r"runtime.*(?:disconnect|terminated|not found)|backend.*(?:disconnect|terminated|not found)|websocket.*clos",
        text,
        re.IGNORECASE,
    ):
        reason = "runtime_disconnected"
    retry = re.search(
        r"\b(?:retry[_ -]after(?:[_ -]seconds)?)\s*[=:]?\s*(\d+(?:\.\d+)?)\s*(?:seconds|s)?\b",
        text,
        re.IGNORECASE,
    )
    seconds = float(retry[1]) if retry and reason != "unknown" else None
    return reason, seconds if seconds is not None and math.isfinite(seconds) else None


class AdmissionStopped(RuntimeError):
    pass


class CommandRunner:
    """Wait normally; never signal/kill a child or mistake timeout for remote stop."""

    def __init__(self, store, stopped=None, *, heartbeat_seconds=20):
        self.store = store
        self.stopped = stopped or threading.Event()
        self.heartbeat_seconds = heartbeat_seconds
        self.last_progress = time.monotonic()
        self.assignment_retries_disabled = True

    def __call__(self, argv, stage):
        return self._run(argv, stage)

    def stream(self, argv, stage, on_line):
        return self._run(argv, stage, on_line=on_line)

    def _run(self, argv, stage, *, on_line=None):
        cleanup = stage in {
            "reconcile_sessions",
            "stop",
            "stop_confirm",
            "allocation_status",
        }
        if self.stopped.is_set() and not cleanup:
            raise AdmissionStopped("New work stopped; owned resources need cleanup")
        self.store.event(
            "command_started",
            f"Starting {stage}",
            stage=stage,
            data={"executable": Path(argv[0]).name},
        )
        finished = threading.Event()
        start = time.monotonic()
        self.last_progress = start

        def heartbeat():
            while not finished.wait(self.heartbeat_seconds):
                self.store.event(
                    "heartbeat",
                    f"Waiting for {stage} ({int(time.monotonic() - start)}s)",
                    stage=stage,
                )

        thread = threading.Thread(target=heartbeat, daemon=True)
        thread.start()
        try:
            environment = {
                **os.environ,
                "PYTHONUNBUFFERED": "1",
                "COLAB_CLI_REQUEST_TIMEOUT": "90",
                "COLAB_CLI_ASSIGN_RETRIES": "0",  # One allocation POST: refusals must not hide earlier uncertain retries.
            }
            # No shell, process-group controller, timeout-kill, or credential export.
            process = subprocess.Popen(
                argv,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                env=environment,
            )
            output, errors, reader_errors = [], [], []

            def read_stdout():
                try:
                    for line in process.stdout:
                        output.append(line)
                        try:
                            self._progress(line, stage)
                            if on_line is not None and not reader_errors:
                                on_line(line)
                        except Exception as error:  # noqa: BLE001 — rethrown after draining pipes.
                            reader_errors.append(error)
                except Exception as error:  # noqa: BLE001 — rethrown on the owner thread.
                    reader_errors.append(error)

            def discard_stderr():
                try:
                    while chunk := process.stderr.read(8192):
                        errors.append(chunk)
                        if sum(map(len, errors)) > 65536:
                            del errors[:-1]
                except Exception as error:  # noqa: BLE001 — rethrown on the owner thread.
                    reader_errors.append(error)

            readers = [
                threading.Thread(target=read_stdout),
                threading.Thread(target=discard_stderr),
            ]
            for reader in readers:
                reader.start()
            process.wait()
            for reader in readers:
                reader.join()
            process.stdout.close()
            process.stderr.close()
            if reader_errors:
                raise reader_errors[0]
            stdout = "".join(output)
            if process.returncode:
                # CLI auth prompts/errors may contain sensitive URLs: do not persist them.
                self.store.event(
                    "command_failed",
                    f"{stage} failed (exit {process.returncode})",
                    level="ERROR",
                    stage=stage,
                    data={"returncode": process.returncode},
                )
                reason, retry_after = command_failure_signal(
                    stage, stdout, "".join(errors)
                )
                raise CommandFailed(
                    stage, process.returncode, reason=reason, retry_after=retry_after
                )
            self.store.event(
                "command_finished",
                f"Finished {stage}",
                stage=stage,
                data={"elapsed_seconds": round(time.monotonic() - start, 3)},
            )
            self.last_progress = time.monotonic()
            return stdout
        finally:
            finished.set()
            thread.join()  # No late heartbeat may follow the terminal Complete line.

    def _progress(self, line, stage):
        # Only our script's typed protocol enters human logs, never arbitrary CLI
        # output, document text, authentication prompts, URLs or request headers.
        line = line.strip()
        page = re.fullmatch(
            r"PAGE_(START|COMPLETE): ([1-9][0-9]*)(?:; ([0-9]+(?:\.[0-9]+)?)s)?", line
        )
        if page:
            self.last_progress = time.monotonic()
            number = int(page[2])
            action = (
                "started"
                if page[1] == "START"
                else "finished remotely; awaiting durable checkpoint"
            )
            self.store.event(
                "remote_progress",
                f"Source page {number} {action}",
                stage=stage,
                page=number,
                data={
                    "reported_event": page[1],
                    "durable": False,
                    "elapsed_seconds": float(page[3]) if page[3] else None,
                },
            )
        elif re.match(r"^PROJECT: [a-z0-9_]+; PREFLIGHT: ", line):
            self.last_progress = time.monotonic()
            self.store.event(
                "remote_started", "Requested extraction reached the kernel", stage=stage
            )
        elif line in {"PIPELINE_LOADING", "PIPELINE_READY"}:
            self.last_progress = time.monotonic()
            self.store.event(
                "remote_progress", line.replace("_", " ").capitalize(), stage=stage
            )


def all_events(store):
    after = 0
    while rows := store.events(after=after, limit=200):
        yield from rows
        after = rows[-1]["id"]


def budget_limits(store):
    spec = store.spec()
    runtime = spec["max_runtime_seconds"]
    tokens = spec["max_total_tokens"]
    for event in all_events(store):
        if event["kind"] == "budget_grant":
            if runtime is not None:
                runtime += event["data"].get("runtime_seconds", 0)
            if tokens is not None:
                tokens += event["data"].get("tokens", 0)
    return runtime, tokens


def owned_runtime_seconds(store, now=None):
    """Conservative allocation-request to confirmed-stop intervals, including crashes."""
    now = now or datetime.now(UTC)
    total, opened = 0.0, None
    for event in all_events(store):
        timestamp = datetime.fromisoformat(event["timestamp"])
        if event["kind"] == "remote" and opened is None:
            opened = timestamp
        elif event["kind"] == "remote_cleared" and opened is not None:
            total += (timestamp - opened).total_seconds()
            opened = None
    if opened is not None:
        total += (now - opened).total_seconds()
    return max(0.0, total)


class RuntimeBudget:
    """A watchdog uses ONLY the supported provider stop API, never OS signalling.

    The CLI setup cell is not covered by its idle timeout. Provider-stop requests
    reserve cleanup time; their latency/confirmation is not a hard remote deadline.
    """

    def __init__(
        self, store, backend, command_runner, *, interval=2, stall_seconds=1200
    ):
        self.store, self.backend, self.runner = store, backend, command_runner
        self.interval = interval
        self.finished = threading.Event()
        self.cleanup_lock = threading.Lock()
        self.exhausted = False
        self.stalled = False
        self.stall_seconds = stall_seconds
        self.cleanup_error = None

    def stop(self):
        with self.cleanup_lock:
            self.backend.stop()

    def _watch(self):
        requested = False
        while not self.finished.wait(self.interval):
            remote = self.store.remote()
            if remote is None or requested:
                continue
            limit, _ = budget_limits(self.store)
            expired = limit is not None and owned_runtime_seconds(self.store) >= max(
                0, limit - 90
            )
            progress = getattr(self.runner, "last_progress", None)
            stalled = (
                progress is not None
                and time.monotonic() - progress >= self.stall_seconds
            )
            cancelled = self.store.status()["desired_state"] == "CANCELLED"
            if not expired and not cancelled and not stalled:
                continue
            requested = True
            self.exhausted, self.stalled = expired, stalled
            self.runner.stopped.set()
            self.store.event(
                "resource_stop_requested",
                "Stopping owned T4 for safeguard/cancellation/stalled progress",
                level="WARNING",
                data={"budget_exhausted": expired, "stalled": stalled},
            )
            try:
                self.stop()
            except Exception as error:  # noqa: BLE001 — report cleanup failure to the owner thread.
                self.cleanup_error = type(error).__name__
                self.store.event(
                    "cleanup_unknown",
                    "Owned runtime termination is unconfirmed",
                    level="ERROR",
                    data={"error_type": self.cleanup_error},
                )

    def __enter__(self):
        self.thread = threading.Thread(target=self._watch, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *error):
        self.finished.set()
        self.thread.join()


def _meaningful_picture(picture, document, page):
    """Cheap routing geometry, not a semantic picture classifier.

    Ignore tiny regions and modest header/footer artwork. Large figures always
    qualify. Missing geometry is unknown, not evidence that Sol is necessary.
    """
    valid = False
    provenances = picture.get("prov", [])
    dimensions = document.get("pages", {})
    if not isinstance(provenances, list) or not isinstance(dimensions, dict):
        return None
    for provenance in provenances:
        if not isinstance(provenance, dict) or provenance.get("page_no") != page:
            continue
        page_info = dimensions.get(str(page), {})
        size = page_info.get("size", {}) if isinstance(page_info, dict) else {}
        bbox = provenance.get("bbox", {})
        if not isinstance(size, dict) or not isinstance(bbox, dict):
            continue
        numbers = [
            size.get("width"),
            size.get("height"),
            *(bbox.get(k) for k in ("l", "r", "t", "b")),
        ]
        if any(type(v) not in (int, float) or not math.isfinite(v) for v in numbers):
            continue
        width, height, left, right, top, bottom = numbers
        if (
            width <= 0
            or height <= 0
            or bbox.get("coord_origin") not in {"TOPLEFT", "BOTTOMLEFT"}
        ):
            continue
        left, right = max(0, left), min(width, right)
        top, bottom = sorted((max(0, min(height, top)), max(0, min(height, bottom))))
        if right <= left or bottom <= top:
            continue
        valid = True
        area = (right - left) * (bottom - top) / (width * height)
        centre = (top + bottom) / (2 * height)
        if area >= 0.25 or (area >= 0.02 and 0.2 <= centre <= 0.8):
            return True
    return False if valid else None


def page_features(diagnostics, pages):
    """Read recognition metadata only; missing structure routes conservatively."""
    features = {
        page: {
            "pictures": 0,
            "meaningful_pictures": 0,
            "unlocated_pictures": 0,
            "tables": 0,
            "structure_seen": False,
        }
        for page in pages
    }
    with ZipFile(diagnostics) as archive:
        for member in archive.infolist():
            match = re.search(r"(?:^|/)pages/page_([0-9]+)\.json$", member.filename)
            if not match or int(match[1]) not in features:
                continue
            value = json.loads(archive.read(member))
            if not isinstance(value, dict) or "body" not in value:
                continue
            page = int(match[1])
            for field in ("pictures", "tables"):
                if not isinstance(value.get(field), list):
                    raise ValueError("Invalid recognized-document structure")  # noqa: TRY004 — external JSON schema validation.
                features[page][field] += len(value[field])
            for picture in value["pictures"]:
                if not isinstance(picture, dict):
                    raise ValueError("Invalid recognized picture")  # noqa: TRY004 — invalid external JSON schema.
                meaningful = _meaningful_picture(picture, value, page)
                features[page]["meaningful_pictures"] += meaningful is True
                features[page]["unlocated_pictures"] += meaningful is None
            features[page]["structure_seen"] = True
    return features


def route_page(page, text, features, spec):
    if (
        features.get("uniform")
        and page not in spec["force_review"]
        and spec["review"] != "all"
    ):
        return {
            "selected": False,
            "reasons": ["uniform_source_view"],
            "preserve_baseline": False,
        }
    reasons = []
    if features.get("meaningful_pictures", features["pictures"]):
        reasons.append("visual_content")
    if features["tables"]:
        reasons.append("table_notes_only")
    if "\ufffd" in text or re.search(r"([^\s])\1{11,}", text) or len(text.strip()) < 20:
        reasons.append("suspicious_text")
    if page in spec["force_review"]:
        reasons.append("explicit_force")
    selected = spec["review"] == "all" or bool(reasons)
    if spec["review"] == "none" or page in spec["skip_review"]:
        return {
            "selected": False,
            "reasons": ["explicit_skip"],
            "preserve_baseline": bool(features["tables"]),
        }
    reasons = reasons or ["clean_baseline"]
    if not features["structure_seen"]:
        reasons.append("structure_unavailable")
    if features["pictures"] and not features.get(
        "meaningful_pictures", features["pictures"]
    ):
        reasons.append("no_qualifying_picture_geometry")
    return {
        "selected": selected,
        "reasons": reasons,
        "preserve_baseline": bool(features["tables"]),
    }
