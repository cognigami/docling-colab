"""Owned T4 adapter for the public Colab CLI, with injected command execution.

The caller holds the JobStore lease and supplies command(argv, stage) plus
command.stream(argv, stage, on_line), including its heartbeat/stall policy.
No commands run at import or construction. Command errors poison the instance;
fresh admission requires confirmed owned-runtime termination/absence or a proven
allocation refusal. Neither IDLE nor a client timeout proves remote termination.
Checkpoints, retries, publication, and failure-log recovery policy belong to the
coordinator.
"""

import hashlib
import json
import math
import re
from collections.abc import Callable
from pathlib import Path

from scripts.collect_extraction import collect_extraction
from scripts.pdf_job_runtime import AdmissionStopped, CommandFailed


class ColabBackendError(RuntimeError):
    """Safe local error; never includes raw CLI output or exception text."""


_REASONS = {
    "unknown",
    "resource_unavailable",
    "rate_limited",
    "runtime_disconnected",
    "allocation_refused",
}
_ACTIONS = {"continue", "pause", "cancel"}


def _classification(reason, retry_after):
    """Keep only the runner's public enum and a finite, nonnegative delay."""
    reason = reason if isinstance(reason, str) and reason in _REASONS else "unknown"
    if (
        type(retry_after) not in {int, float}
        or (type(retry_after) is float and not math.isfinite(retry_after))
        or retry_after < 0
    ):
        retry_after = None
    return reason, retry_after


class OwnershipUnknown(ColabBackendError):
    """An assignment cannot be bound safely to this job; never retry admission."""

    def __init__(self, message, *, reason="unknown", retry_after=None):
        super().__init__(message)
        self.reason, self.retry_after = _classification(reason, retry_after)


class ColabCommandError(ColabBackendError):
    def __init__(self, message, *, stage=None, reason="unknown", retry_after=None):
        super().__init__(message)
        self.stage = stage
        self.reason, self.retry_after = _classification(reason, retry_after)


class ColabUnavailable(ColabBackendError):
    """Sanitized temporary unavailability, not proof of a quota reset time.

    Admission requires the exact public allocation-refused classification AND
    the command adapter's guarantee that supported assignment retries are off.
    Without both, uncertain allocation stays OwnershipUnknown. Disconnection
    requires public sessions proof that the persisted endpoint is gone. The
    coordinator owns waiting and fresh admission.
    """

    def __init__(self, reason, retry_after=None):
        reason, retry_after = _classification(reason, retry_after)
        if reason not in {
            "resource_unavailable",
            "rate_limited",
            "runtime_disconnected",
        }:
            raise ValueError("An explicit temporary unavailability reason is required")
        self.reason, self.retry_after = reason, retry_after
        super().__init__(f"Colab temporarily unavailable: {reason}")


_SESSION = re.compile(
    r"^\[(?P<name>[^\]\r\n]+)\] (?P<endpoint>[^\s|]+)"
    r" \| Hardware: (?P<hardware>[^|]+) \| Shape: (?P<shape>[^|]+)"
    r" \| Variant: (?P<variant>[^|]+?)(?: \| Status: (?P<status>IDLE|BUSY \([^\r\n]+\)))?$"
)
_EMPTY = "[colab] No active sessions found on server."
_MIB = 1024 * 1024


def _sessions(output: str) -> list[dict]:
    lines = [line.strip() for line in output.splitlines() if line.strip()]
    if lines == [_EMPTY]:
        return []
    rows = []
    for line in lines:
        match = _SESSION.fullmatch(line)
        if match is None or match["status"] is not None:
            raise OwnershipUnknown("Unrecognized server session listing")
        rows.append(
            {
                key: value.strip() if value else value
                for key, value in match.groupdict().items()
            }
        )
    if not rows or len({row["endpoint"] for row in rows}) != len(rows):
        raise OwnershipUnknown("Ambiguous server session listing")
    return rows


def _status(output: str, name: str) -> dict:
    rows = []
    for line in output.splitlines():
        match = _SESSION.fullmatch(line.strip())
        if match and match["name"] == name:
            rows.append(match.groupdict())
    if len(rows) != 1 or rows[0]["status"] != "IDLE":
        raise OwnershipUnknown("Owned session status is absent, ambiguous or not ready")
    _t4(rows[0])
    return rows[0]


def _t4(row: dict) -> None:
    if row["hardware"].strip() != "T4" or row["variant"].strip() != "GPU":
        raise ColabBackendError("Owned runtime is not a T4 GPU; no fallback allowed")


def _probe(output: str) -> dict:
    """Read only the standalone colab_smoke.py's explicit public labels."""
    lines = [line.strip() for line in output.splitlines()]

    def one(prefix):
        values = [line[len(prefix) :] for line in lines if line.startswith(prefix)]
        if len(values) != 1:
            raise ColabBackendError("Incomplete or ambiguous kernel probe")
        return values[0]

    if lines.count("SMOKE_TEST_COMPLETE") != 1 or one("CUDA available: ") != "True":
        raise ColabBackendError("Kernel probe did not complete with CUDA")
    gpu = one("GPU: ")
    if gpu not in {"Tesla T4", "NVIDIA Tesla T4", "NVIDIA T4", "T4"}:
        raise ColabBackendError("Kernel probe is not a T4; no fallback allowed")
    try:
        pid = int(one("KERNEL_PID: "))
        memory = json.loads(one("CUDA_MEMORY_BYTES: "))
        if not isinstance(memory, dict) or set(memory) != {
            "free",
            "total",
            "allocated",
            "reserved",
        }:
            raise ValueError
        if any(type(value) is not int or value < 0 for value in memory.values()):
            raise ValueError
        if pid < 1 or not 0 < memory["free"] <= memory["total"]:
            raise ValueError
    except (ValueError, TypeError):
        raise ColabBackendError("Invalid kernel memory probe") from None
    if memory["allocated"] != 0 or memory["reserved"] != 0:
        raise ColabBackendError("Kernel allocator has not recovered")
    return {"pid": pid, "gpu": gpu, "memory": memory, "context_initialized": True}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class ColabBackend:
    def __init__(
        self, store, *, repo: Path, uv: Path, command: Callable[[list[str], str], str]
    ):
        self.store = store
        self.repo = Path(repo).absolute()
        self.uv = Path(uv)
        if not callable(command):
            raise TypeError("A command executor must be supplied")
        self.command = command
        self._active = False
        self._poisoned = False
        self._baseline = None
        self._last_pid = None
        self._used = False
        self._phase_id = None
        self._failure_context = None
        job_id = store.status()["id"]
        self._prefix = f"harvest_{job_id[:24]}_"

    def _call(self, args: list[str], stage: str, on_line=None) -> str:
        argv = [
            str(self.uv),
            "run",
            "--locked",
            "--project",
            str(self.repo),
            "colab",
            *args,
        ]
        try:
            if on_line is not None:
                return self.command.stream(argv, stage, on_line)
            return self.command(argv, stage)
        except (OSError, CommandFailed, AdmissionStopped) as error:
            reason, retry_after = _classification(
                getattr(error, "reason", "unknown"),
                getattr(error, "retry_after", None),
            )
            self._poisoned = True
            self.store.event(
                "colab_command_failed",
                "Public Colab command failed; reconcile ownership",
                level="ERROR",
                stage=stage,
                data={"reason": reason, "retry_after": retry_after},
            )
            raise ColabCommandError(
                f"Colab command failed during {stage}; reconcile before continuing",
                stage=stage,
                reason=reason,
                retry_after=retry_after,
            ) from None

    def _source(self) -> Path:
        spec = self.store.spec()
        source = Path(spec["source"])
        if not source.is_absolute() or source.is_symlink() or not source.is_file():
            raise ColabBackendError("Source must be an unchanged absolute regular file")
        if _sha256(source) != spec["source_sha256"]:
            raise ColabBackendError("Source SHA256 differs from the job specification")
        return source

    def _configuration(self) -> dict:
        spec = self.store.spec()
        pipeline = spec["pipeline"]
        if pipeline not in {"standard", "vlm"}:
            raise ValueError("An explicit standard or vlm pipeline is required")
        if pipeline == "standard" and spec.get("layout") not in {
            "layout_egret_large",
            "layout_heron_default",
        }:
            raise ValueError("An explicit supported standard layout is required")
        if pipeline == "vlm" and spec.get("layout") is not None:
            raise ValueError("Layout is standard-only")
        seconds = spec.get("page_seconds", 600)
        if type(seconds) is not int or not 1 <= seconds <= 3600:
            raise ValueError("page_seconds must be an integer in 1..3600")
        return spec

    def _owned(self) -> dict:
        remote = self.store.remote()
        if remote is None or not re.fullmatch(
            re.escape(self._prefix) + r"[1-9][0-9]*", remote["name"]
        ):
            raise OwnershipUnknown("Remote record is not this job's owned session")
        return remote

    def _exec(self, script: Path, name: str, stage: str, env=None, on_line=None) -> str:
        args = ["exec", "-s", name, "-f", str(script), "--timeout", "900"]
        for key, value in (env or {}).items():
            args.extend(["--env", f"{key}={value}"])
        return self._call(args, stage, on_line)

    def _present(self, remote: dict, rows: list[dict]) -> bool:
        """Check endpoint identity, not local status/IDLE or an unbound name."""
        endpoint = remote["runtime_id"]
        if endpoint is None:
            raise OwnershipUnknown("Pending allocation has no confirmed endpoint")
        named = [row for row in rows if row["name"] == remote["name"]]
        matches = [row for row in rows if row["endpoint"] == endpoint]
        if any(row["endpoint"] != endpoint for row in named) or any(
            row["name"] not in {remote["name"], "?"} for row in matches
        ):
            raise OwnershipUnknown("Owned session name and endpoint disagree")
        if matches:
            _t4(matches[0])
        return bool(matches)

    def _require_present(self, remote: dict, retry_after=None) -> None:
        rows = _sessions(self._call(["sessions"], "reconcile_sessions"))
        if not self._present(remote, rows):
            # No stop against an absent or unrelated endpoint. This proof permits
            # a future backend to allocate, never an implicit retry by this one.
            self._active = False
            self._poisoned = True
            self.store.clear_remote()
            raise ColabUnavailable("runtime_disconnected", retry_after)

    def _raise_if_reclaimed(self, error) -> None:
        if (
            isinstance(error, ColabCommandError)
            and error.reason == "runtime_disconnected"
            and self.store.remote() is not None
            and self.store.remote()["runtime_id"] is not None
        ):
            try:
                self._require_present(self._owned(), error.retry_after)
            except ColabUnavailable:
                raise
            except ColabBackendError:
                # A failed/ambiguous listing is not evidence of reclamation.
                pass

    def _check_kernel(self, name: str, directory: Path) -> dict:
        output = self._exec(self.repo / "scripts/colab_smoke.py", name, "probe")
        probe = _probe(output)
        if self._baseline is not None:
            memory, baseline = probe["memory"], self._baseline["memory"]
            if probe["pid"] == self._last_pid:
                raise ColabBackendError(
                    "Official restart did not change the kernel PID"
                )
            if (
                memory["total"] != baseline["total"]
                or memory["free"] < baseline["free"] - 64 * _MIB
            ):
                raise ColabBackendError(
                    "Kernel context memory did not recover to baseline"
                )
        with (directory / "probe.json").open("x", encoding="utf-8") as stream:
            json.dump(probe, stream, sort_keys=True)
        self._last_pid = probe["pid"]
        return probe

    def ensure(self) -> None:
        if self._poisoned:
            raise ColabBackendError(
                "Backend requires explicit reconciliation after failure"
            )
        if self._active:
            try:
                self._require_present(self._owned())
            except Exception:
                self._poisoned = True
                raise
            return
        if self.store.remote() is not None:
            self.reconcile()
        self._configuration()
        source = self._source()
        attempt = self.store.start_attempt("colab_runtime", "allocation", [])
        self._phase_id = attempt
        directory = self.store.directory / "attempts" / f"{attempt:06d}_colab"
        directory.mkdir(parents=True, exist_ok=False)
        name = f"{self._prefix}{attempt}"
        data = {"allocation_pending": True, "attempt_id": attempt}
        self.store.set_remote(name, None, data)
        try:
            self._call(["new", "-s", name, "--gpu", "T4"], "allocate")
            row = _status(self._call(["status", "-s", name], "allocation_status"), name)
            # Preserve the endpoint even when later installation/probing fails.
            data = {"allocation_pending": False, "attempt_id": attempt}
            self.store.set_remote(name, row["endpoint"], data)
            self._call(
                [
                    "install",
                    "-s",
                    name,
                    "-r",
                    str(self.repo / "requirements/colab-docling.txt"),
                ],
                "install",
            )
            before = _sha256(source)
            if before != self.store.spec()["source_sha256"]:
                raise ColabBackendError("Source changed before upload")
            data["source_sha256_before"] = before
            self.store.set_remote(name, row["endpoint"], data)
            self._call(
                ["upload", "-s", name, str(source), f"/content/{source.name}"], "upload"
            )
            after = _sha256(source)
            data["source_sha256_after"] = after
            self.store.set_remote(name, row["endpoint"], data)
            if before != after:
                raise ColabBackendError("Source changed during upload")
            self._baseline = self._check_kernel(name, directory)
            data["baseline"] = self._baseline
            self.store.set_remote(name, row["endpoint"], data)
            self._active = True
            self.store.finish_attempt(attempt, "SUCCEEDED")
        except Exception as error:
            self._poisoned = True
            if (
                isinstance(error, ColabCommandError)
                and error.stage == "allocate"
                and error.reason == "allocation_refused"
                and getattr(self.command, "assignment_retries_disabled", False) is True
            ):
                pending = self._owned()
                if (
                    pending["name"] == name
                    and pending["runtime_id"] is None
                    and pending["data"].get("allocation_pending") is True
                    and pending["data"].get("attempt_id") == attempt
                ):
                    # The adapter forces supported COLAB_CLI_ASSIGN_RETRIES=0;
                    # its exact public refusal marker identifies the single
                    # failed POST's 412 path, before any assignment was returned.
                    # No sessions preflight or stop against an unbound endpoint.
                    self.store.finish_attempt(
                        attempt,
                        "LIMITED",
                        {
                            "reason": "resource_unavailable",
                            "known_rejected": True,
                            "runtime_name": name,
                            "retry_after": error.retry_after,
                        },
                    )
                    self.store.clear_remote()
                    raise ColabUnavailable(
                        "resource_unavailable", error.retry_after
                    ) from None
            self.store.finish_attempt(attempt, "UNKNOWN", {"stage": "allocation"})
            if isinstance(error, ColabCommandError):
                if self._owned()["runtime_id"] is None:
                    # Without the explicit no-retry guarantee, a final refusal
                    # may follow an earlier uncertain POST. Other hints/timeouts
                    # and an empty listing never prove non-allocation either.
                    raise OwnershipUnknown(
                        "Allocation outcome is unbound; operator reconciliation required",
                        reason=error.reason,
                        retry_after=error.retry_after,
                    ) from None
                self._raise_if_reclaimed(error)
            raise

    def extract(self, pages: list[int], key: str) -> dict:
        if (
            not pages
            or len(pages) > 5
            or any(type(page) is not int or page < 1 for page in pages)
            or pages != sorted(set(pages))
        ):
            raise ValueError(
                "Chunks require 1..5 unique ascending positive page numbers"
            )
        if not isinstance(key, str) or not key:
            raise ValueError("A chunk checkpoint key is required")
        spec = self._configuration()
        source = self._source()
        self.ensure()
        remote = self._owned()
        attempt = self.store.start_attempt(key, "extract", pages)
        directory = self.store.directory / "attempts" / f"{attempt:06d}_extract"
        directory.mkdir(parents=True, exist_ok=False)
        project = f"chunk_{self._phase_id}_{attempt}"
        try:
            probe = self._baseline
            if self._used:
                self._call(["restart-kernel", "-s", remote["name"]], "restart")
                probe = self._check_kernel(remote["name"], directory)
            env = {
                "DOCLING_INPUT": f"/content/{source.name}",
                "DOCLING_PROJECT": project,
                "DOCLING_OUTPUT_ROOT": "/content/pdf",
                "DOCLING_PAGES": ",".join(map(str, pages)),
                "DOCLING_PIPELINE": spec["pipeline"],
                "DOCLING_DIAGNOSTICS": "1",
                "DOCLING_PAGE_SECONDS": str(spec.get("page_seconds", 600)),
            }
            if spec["pipeline"] == "standard":
                env["DOCLING_LAYOUT"] = spec["layout"]
            self._used = True
            self._exec(
                self.repo / "scripts/extract_document.py",
                remote["name"],
                "extract",
                env,
            )
            result = self._collect_chunk(remote, project, pages, directory, probe)
            self.store.finish_attempt(attempt, "SUCCEEDED")
            return result
        except Exception as error:
            # Do not enqueue a probe, retry, download, restart or new allocation.
            # Keep any partial transport and collected files as failure evidence.
            self._poisoned = True
            self._failure_context = (project, directory, dict(remote))
            self.store.finish_attempt(
                attempt,
                "UNKNOWN",
                {
                    "project": project,
                    "artifacts": str(directory.relative_to(self.store.directory)),
                },
            )
            self._raise_if_reclaimed(error)
            raise

    def _collect_chunk(self, remote, project, pages, directory, probe) -> dict:
        archive = directory / "transfer.zip"
        diagnostics = directory / "diagnostics.zip"
        for kind, target in (("transfer", archive), ("diagnostics", diagnostics)):
            # Public ContentsClient transport, never exec into the busy kernel.
            self._call(
                [
                    "download",
                    "-s",
                    remote["name"],
                    f"/content/pdf/.{project}-{kind}.zip",
                    str(target),
                ],
                f"download_{kind}",
            )
            if target.is_symlink() or not target.is_file():
                raise ColabBackendError("Download did not produce a regular artifact")
        document = collect_extraction(archive, directory / "base", project)
        actual = sorted(
            int(path.stem.removeprefix("page_"))
            for path in (document.parent / "pages").iterdir()
        )
        if actual != pages:
            raise ColabBackendError(
                "Downloaded source page IDs differ from the requested chunk"
            )
        self._source()
        return {
            "archive": archive,
            "diagnostics": diagnostics,
            "baseline_project": document.parent,
            "pages": list(pages),
            "probe": probe,
        }

    def extract_pending(
        self, chunks: list[tuple[str, list[int]]], on_checkpoint: Callable
    ) -> dict | None:
        """One invocation/LoadedPipeline, synchronously acknowledged durable units.

        command.stream(argv, stage, on_line) must deliver stdout lines in order,
        wait for each callback, propagate callback failures, and drain/wait for
        the CLI without killing it. on_checkpoint(key, result) durably commits
        the ordinary extract result BEFORE returning continue/pause/cancel.
        Only then is the public CLI upload allowed to acknowledge that unit.

        Returns {action, completed: [keys]} or None for no pending chunks. A
        pause/cancel requires the matching remote HARVEST_STOPPED announcement.
        The coordinator must release the owned T4 before any Sol work. Errors
        poison this instance; resume reconciles ownership and uses a fresh VM
        with only missing chunks, never replaying this invocation automatically.
        """
        if not isinstance(chunks, list) or not callable(on_checkpoint):
            raise TypeError("A chunk list and checkpoint callback are required")
        pending = []
        keys, seen_pages = set(), set()
        for chunk in chunks:
            if not isinstance(chunk, tuple) or len(chunk) != 2:
                raise ValueError("Chunks must be checkpoint-key/page-list pairs")
            key, pages = chunk
            if (
                not isinstance(key, str)
                or not key
                or not isinstance(pages, list)
                or not 1 <= len(pages) <= 5
                or any(type(page) is not int or page < 1 for page in pages)
                or pages != sorted(set(pages))
                or key in keys
                or seen_pages.intersection(pages)
            ):
                raise ValueError(
                    "Chunks require unique keys and 1..5 disjoint ascending pages"
                )
            keys.add(key)
            seen_pages.update(pages)
            pending.append((key, list(pages)))
        if not pending:
            return None
        if not callable(getattr(self.command, "stream", None)):
            raise TypeError("Streaming requires command.stream(argv, stage, on_line)")
        spec = self._configuration()
        source = self._source()
        self.ensure()
        remote = dict(self._owned())
        attempt = self.store.start_attempt(
            "colab_stream",
            "extract_stream",
            sorted({p for _, ps in pending for p in ps}),
        )
        directory = self.store.directory / "attempts" / f"{attempt:06d}_stream"
        directory.mkdir(parents=True, exist_ok=False)
        prefix = f"stream_{self._phase_id}_{attempt}"
        completed = []
        action = "continue"
        stopped = False
        unit = None
        callback_error = None

        def prepare(index):
            key, pages = pending[index]
            number = self.store.start_attempt(key, "extract", pages)
            target = self.store.directory / "attempts" / f"{number:06d}_extract"
            target.mkdir(parents=True, exist_ok=False)
            label = f"c{index:04d}"
            project = f"{prefix}_{label}"
            self._failure_context = (project, target, dict(remote))
            return {
                "attempt": number,
                "directory": target,
                "label": label,
                "project": project,
                "pages": pages,
                "key": key,
                "committed": False,
            }

        def object_pairs(pairs):
            obj = {}
            for key, value in pairs:
                if key in obj:
                    raise ValueError
                obj[key] = value
            return obj

        def protocol(line):
            nonlocal unit, action, stopped
            if not isinstance(line, str):
                raise ColabBackendError("Invalid stream line")
            line = line.rstrip("\r\n")
            if not line.startswith(("HARVEST_CHECKPOINT:", "HARVEST_STOPPED:")):
                return
            kind, separator, raw = line.partition(": ")
            try:
                if not separator:
                    raise ValueError
                data = json.loads(raw, object_pairs_hook=object_pairs)
            except (ValueError, TypeError):
                raise ColabBackendError("Malformed stream protocol") from None
            if kind == "HARVEST_STOPPED":
                if (
                    stopped
                    or action == "continue"
                    or not isinstance(data, dict)
                    or set(data) != {"reason"}
                    or data["reason"] != action
                ):
                    raise ColabBackendError("Unexpected stream stop announcement")
                stopped = True
                return
            if (
                kind != "HARVEST_CHECKPOINT"
                or stopped
                or action != "continue"
                or unit is None
                or not isinstance(data, dict)
                or set(data) != {"label", "project", "pages"}
                or data["label"] != unit["label"]
                or data["project"] != unit["project"]
                or not isinstance(data["pages"], list)
                or any(type(page) is not int for page in data["pages"])
                or data["pages"] != unit["pages"]
            ):
                raise ColabBackendError(
                    "Unexpected stream checkpoint identity or order"
                )
            result = self._collect_chunk(
                remote, unit["project"], unit["pages"], unit["directory"], probe
            )
            decision = on_checkpoint(unit["key"], result)
            if not isinstance(decision, str) or decision not in _ACTIONS:
                raise ColabBackendError(
                    "Checkpoint callback returned an invalid action"
                )
            # The callback owns the durable commit. A later acknowledgement or
            # stream failure must not relabel this already durable unit UNKNOWN.
            unit["committed"] = True
            self.store.finish_attempt(unit["attempt"], "SUCCEEDED")
            completed.append(unit["key"])
            action = decision
            ack = unit["directory"] / "ack.json"
            with ack.open("x", encoding="utf-8") as stream:
                json.dump({"action": action}, stream)
            self._call(
                [
                    "upload",
                    "-s",
                    remote["name"],
                    str(ack),
                    f"/content/harvest-control/{prefix}/{unit['label']}.json",
                ],
                "checkpoint_ack",
            )
            unit = (
                prepare(len(completed))
                if action == "continue" and len(completed) < len(pending)
                else None
            )

        def on_line(line):
            nonlocal callback_error
            if callback_error is not None:
                raise callback_error
            try:
                protocol(line)
            except Exception as error:
                callback_error = error
                raise

        try:
            probe = self._baseline
            if self._used:
                self._call(["restart-kernel", "-s", remote["name"]], "restart")
                probe = self._check_kernel(remote["name"], directory)
            unit = prepare(0)
            env = {
                "DOCLING_INPUT": f"/content/{source.name}",
                "DOCLING_PROJECT": prefix,
                "DOCLING_OUTPUT_ROOT": "/content/pdf",
                "DOCLING_BATCHES": ";".join(
                    f"c{index:04d}=" + ",".join(map(str, pages))
                    for index, (_, pages) in enumerate(pending)
                ),
                "DOCLING_STREAM": "1",
                "DOCLING_PIPELINE": spec["pipeline"],
                "DOCLING_DIAGNOSTICS": "1",
                "DOCLING_PAGE_SECONDS": str(spec.get("page_seconds", 600)),
            }
            if spec["pipeline"] == "standard":
                env["DOCLING_LAYOUT"] = spec["layout"]
            self._used = True
            self._exec(
                self.repo / "scripts/extract_document.py",
                remote["name"],
                "extract_stream",
                env,
                on_line,
            )
            if callback_error is not None:
                raise callback_error
            if (action == "continue" and len(completed) != len(pending)) or (
                action != "continue" and not stopped
            ):
                raise ColabBackendError(
                    "Stream ended before its checkpoint protocol completed"
                )
            self._source()
            self.store.finish_attempt(attempt, "SUCCEEDED", {"action": action})
            self._failure_context = None
            return {"action": action, "completed": completed}
        except Exception as error:
            self._poisoned = True
            if unit is not None and not unit["committed"]:
                self.store.finish_attempt(
                    unit["attempt"],
                    "UNKNOWN",
                    {
                        "project": unit["project"],
                        "artifacts": str(
                            unit["directory"].relative_to(self.store.directory)
                        ),
                    },
                )
            self.store.finish_attempt(attempt, "UNKNOWN")
            self._raise_if_reclaimed(callback_error or error)
            if callback_error is not None:
                raise callback_error from None
            raise

    def recover_failure_evidence(self) -> list[Path]:
        """Best-effort HTTP file downloads, never a kernel execution or retry.

        The coordinator may call this in its extraction exception handler before
        provider stop, subject to admission/budget. CLI download uses the public
        contents transport, not exec's kernel setup. Missing files and failed
        transfers remain safe metadata warnings; partial local files are retained.
        This method never clears the poisoned state or raises a replacement for
        the extraction failure. It cannot recover another backend's old attempt.
        """

        def warning(reason, path=None):
            try:
                self.store.event(
                    "failure_evidence_unavailable",
                    "Failure evidence unavailable; original failure retained",
                    level="WARNING",
                    stage="recover_failure_evidence",
                    data={"reason": reason, "artifact": str(path) if path else None},
                )
            except Exception:  # noqa: BLE001 — secondary telemetry cannot mask the original failure.
                return

        if self._failure_context is None:
            warning("no_failed_extraction")
            return []
        project, directory, identity = self._failure_context
        try:
            remote = self._owned()
            if (
                remote["name"] != identity["name"]
                or remote["runtime_id"] != identity["runtime_id"]
                or remote["runtime_id"] is None
            ):
                warning("owned_runtime_unavailable")
                return []
            # Fresh directory for every explicit recovery call, including calls
            # after partial download. Never overwrite earlier failure evidence.
            index = 1
            while True:
                evidence = directory / (
                    "failure_evidence" if index == 1 else f"failure_evidence_{index}"
                )
                try:
                    evidence.mkdir(exist_ok=False)
                    break
                except FileExistsError:
                    index += 1
        except Exception:  # noqa: BLE001 — secondary evidence recovery retains the original failure.
            warning("owned_runtime_or_directory_unavailable")
            return []
        recovered = []
        files = (
            (f"/content/pdf/.{project}-run.log", "run.log"),
            (f"/content/pdf/.{project}-diagnostics.zip", "diagnostics.zip"),
            (f"/content/pdf/{project}/failure.log", "failure.log"),
        )
        for remote_path, filename in files:
            target = evidence / filename
            stage = f"recover_failure_{filename.replace('.', '_')}"
            argv = [
                str(self.uv),
                "run",
                "--locked",
                "--project",
                str(self.repo),
                "colab",
                "download",
                "-s",
                remote["name"],
                remote_path,
                str(target),
            ]
            try:
                # Bypass _call solely to keep best-effort retrieval errors from
                # replacing the original error or changing backend lifecycle.
                self.command(argv, stage)
                if target.is_symlink() or not target.is_file():
                    warning("download_missing_regular_file", target)
                    continue
                recovered.append(target)
            except Exception as error:  # noqa: BLE001 — best-effort evidence, never a replacement failure.
                # Admission is an injected caller policy, not a runtime status
                # guess. Do not submit more commands after admission closes.
                if isinstance(error, AdmissionStopped):
                    warning("runner_admission_stopped", target)
                    return recovered
                warning("download_failed_or_remote_file_absent", target)
        return recovered

    def reconcile(self) -> None:
        """Official stop and server absence confirmation; never reuse a kernel."""
        self.stop()

    def stop(self) -> None:
        if self.store.remote() is None:
            return
        # Even a failed confirmation must prevent this instance reusing a kernel.
        self._active = False
        self._poisoned = True
        remote = self._owned()
        rows = _sessions(self._call(["sessions"], "reconcile_sessions"))
        named = [row for row in rows if row["name"] == remote["name"]]
        endpoint = remote["runtime_id"]
        if endpoint is None:
            if len(named) != 1:
                raise OwnershipUnknown(
                    "Pending allocation cannot be bound to an owned endpoint; operator reconciliation required"
                )
            _t4(named[0])
            endpoint = named[0]["endpoint"]
            self.store.set_remote(remote["name"], endpoint, remote["data"])
        matches = [row for row in rows if row["endpoint"] == endpoint]
        if any(row["endpoint"] != endpoint for row in named) or any(
            row["name"] not in {remote["name"], "?"} for row in matches
        ):
            raise OwnershipUnknown("Owned session name and endpoint disagree")
        if matches:
            self._call(["stop", "-s", endpoint], "stop")
            rows = _sessions(self._call(["sessions"], "stop_confirm"))
        if any(
            row["endpoint"] == endpoint or row["name"] == remote["name"] for row in rows
        ):
            raise OwnershipUnknown("Server has not confirmed owned runtime termination")
        self.store.clear_remote()
        self._active = False
        self._poisoned = False
        self._baseline = None
        self._last_pid = None
        self._used = False
        self._phase_id = None
