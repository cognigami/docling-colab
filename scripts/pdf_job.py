"""Durable, cooperative PDF coordinator. No services run at import or creation.

The injected model_runner has the same (argv, stage) interface as CommandRunner.
A completed local checkpoint prevents resubmission; an interrupted remote request
is UNKNOWN, not proof that inference did not happen. Optional UNKNOWN Sol units
are retained as warnings rather than automatically submitted again.
"""

import argparse
import contextlib
import fcntl
import hashlib
import json
import math
import os
import shutil
import sys
import time
import traceback
import uuid
from datetime import datetime
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from scripts import pdf_job_launchd, review_document
from scripts.collect_extraction import collect_extraction
from scripts.extract_document import (
    check_new_output,
    default_project,
    inspect_source,
    parse_pages,
)
from scripts.pdf_job_colab import ColabBackend, ColabUnavailable, OwnershipUnknown
from scripts.pdf_job_retry import (
    ProviderLimited,
    WaitInterrupted,
    clear_unused_wait,
    pending_wait,
    record_available,
    schedule_wait,
    wait_until_due,
)
from scripts.pdf_job_runtime import (
    AdmissionStopped,
    CommandFailed,
    CommandRunner,
    RuntimeBudget,
    all_events,
    budget_limits,
    owned_runtime_seconds,
    page_features,
    route_page,
)
from scripts.pdf_job_store import JobStore, JobStoreError, OwnedError

ROOT = Path(__file__).resolve().parents[1]
RECIPE_FILES = (
    "scripts/extract_document.py",
    "requirements/colab-docling.txt",
    "scripts/vision_prompts.json",
    "scripts/pi_vision_worker.mjs",
    "scripts/review_document.py",
    "scripts/collect_extraction.py",
    "scripts/colab_smoke.py",
    "scripts/pdf_job.py",
    "scripts/pdf_job_store.py",
    "scripts/pdf_job_runtime.py",
    "scripts/pdf_job_colab.py",
    "scripts/pdf_job_launchd.py",
    "scripts/pdf_job_retry.py",
    "uv.lock",
)
TERMINAL = {"COMPLETE", "COMPLETE_WITH_WARNINGS", "CANCELLED"}
TOKEN_RESERVATION = 50_000  # Admission proxy, not a quota or invoice estimate.


def _absolute(path):
    # Do not resolve trusted executable symlinks: that can escape a venv.
    return Path(os.path.abspath(path))


def _guard(path):
    path = _absolute(path)
    if any(item.is_symlink() for item in (path, *path.parents)):
        raise ValueError("Symlinked data path is not allowed")
    for parent in path.parents:
        if parent.exists() and not parent.is_dir():
            raise ValueError("Non-directory data-path ancestor")
    return path


def _sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def recipe_fingerprint(repo=ROOT):
    return hashlib.sha256(
        json.dumps(
            {name: _sha(Path(repo) / name) for name in RECIPE_FILES},
            sort_keys=True,
            separators=(",", ":"),
        ).encode()
    ).hexdigest()


def _executable(value, name):
    value = value if value is not None else shutil.which(name)
    if value is None:
        raise ValueError(f"Configure the {name} executable")
    path = _absolute(value)
    if not path.is_file() or not os.access(path, os.X_OK):
        raise ValueError(f"Invalid {name} executable")
    return str(path)


def _software_identity(sdk, node, uv):
    files = {"sdk_entry": sdk, "node": node, "uv": uv}
    if sdk:
        package = Path(sdk).parent.parent / "package.json"
        if package.is_file():
            files["sdk_package"] = str(package)
    return {
        "python": sys.version.split()[0],
        "files": {name: _sha(path) for name, path in files.items() if path},
    }


def create_job(
    source: Path,
    *,
    project=None,
    pages="all",
    output_root=Path("pdf"),
    jobs_root=Path("jobs"),
    pipeline="vlm",
    layout=None,
    review="none",
    force_review="",
    skip_review="",
    sdk: Path | None = None,
    node: Path | None = None,
    uv: Path | None = None,
    chunk_size=5,
    max_runtime_minutes=None,
    max_total_tokens=None,
    page_seconds=600,
) -> JobStore:
    """Validate everything locally before creating an exclusive output/job pair."""
    source, jobs_root, output_root = map(_guard, (source, jobs_root, output_root))
    if not source.is_file():
        raise ValueError("Source must be a regular PDF")
    before = _sha(source)
    project = default_project(source) if project is None else project
    output = _guard(check_new_output(output_root, project, source=source))
    if output.exists():
        raise FileExistsError("A job requires a fresh project directory, even if empty")
    if jobs_root.exists() and not jobs_root.is_dir():
        raise ValueError("Jobs root must be a directory")
    if (
        output == jobs_root
        or output in jobs_root.parents
        or jobs_root in output.parents
        or jobs_root == source
        or output in source.parents
        or jobs_root in source.parents
    ):
        raise ValueError("Source, job storage and output must be separate")
    if review not in {"auto", "all", "none"}:
        raise ValueError("Review must be auto, all or none")
    for value, label, lower, upper in (
        (chunk_size, "chunk_size", 1, 5),
        (page_seconds, "page_seconds", 1, 3600),
    ):
        if type(value) is not int or not lower <= value <= upper:
            raise ValueError(f"Invalid {label}")
    if max_total_tokens is not None and (
        type(max_total_tokens) is not int or not 0 <= max_total_tokens <= 10**12
    ):
        raise ValueError("Invalid max_total_tokens")
    if max_runtime_minutes is not None and (
        type(max_runtime_minutes) not in (int, float)
        or not math.isfinite(max_runtime_minutes)
        or max_runtime_minutes <= 0
        or not math.isfinite(max_runtime_minutes * 60)
    ):
        raise ValueError("Optional runtime safeguard must be positive and finite")
    plan = inspect_source(source, pages, pipeline=pipeline, layout=layout)
    if plan.kind != "pdf":
        raise ValueError("Durable jobs currently support PDF sources only")
    selected = [page.number for page in plan.pages]
    if not selected or selected[-1] > 9999:
        raise ValueError("Selected source pages must be in 1..9999")
    if any(
        math.prod(math.ceil(size * 2) for size in page.size_points) > 100_000_000
        for page in plan.pages
    ):
        raise ValueError("Original-page rendering exceeds the 100M pixel limit")
    forced = parse_pages(force_review, plan.page_count) if force_review else []
    skipped = parse_pages(skip_review, plan.page_count) if skip_review else []
    if set(forced) & set(skipped) or not set(forced + skipped) <= set(selected):
        raise ValueError(
            "Force/skip selections must be disjoint subsets of requested pages"
        )
    uv_path = _executable(uv, "uv")
    node_path = (
        _executable(node, "node") if review != "none" or node is not None else ""
    )
    sdk_path = ""
    if sdk is not None:
        sdk_path = str(_absolute(sdk))
        if not Path(sdk_path).is_file():
            raise ValueError("SDK must name the installed public entry file")
    if review != "none" and not sdk_path:
        raise ValueError("Review requires an explicit public Pi SDK entry path")
    fingerprint = recipe_fingerprint()
    if _sha(source) != before:
        raise ValueError("Source changed during preflight")
    spec = {
        "source": str(source),
        "source_sha256": before,
        "output": str(output),
        "repo": str(ROOT),
        "python": str(_absolute(sys.executable)),
        "pages": selected,
        "native_text_chars": {
            str(page.number): page.native_text_chars or 0 for page in plan.pages
        },
        "pipeline": pipeline,
        "layout": plan.layout_preset,
        "review": review,
        "force_review": forced,
        "skip_review": skipped,
        "sdk": sdk_path,
        "node": node_path,
        "uv": uv_path,
        "chunk_size": chunk_size,
        "max_runtime_seconds": max_runtime_minutes * 60
        if max_runtime_minutes is not None
        else None,
        "max_total_tokens": max_total_tokens,
        "page_seconds": page_seconds,
        "receipt_version": 1,
        "recipe_fingerprint": fingerprint,
        "model": "openai-codex/gpt-6.1-sol",
        "thinking": "low",
        "software": _software_identity(sdk_path, node_path, uv_path),
    }
    # Exclusive mkdir is the ownership boundary. Failures leave evidence, not cleanup.
    output.parent.mkdir(parents=True, exist_ok=True)
    jobs_root.mkdir(parents=True, exist_ok=True)
    output.mkdir(exist_ok=False)
    return JobStore.create(jobs_root, uuid.uuid4().hex, spec)


def _files(directory):
    directory = _guard(directory)
    result = []
    for path in sorted(directory.rglob("*")):
        if path.is_symlink():
            raise ValueError("Symlinked job artifact")
        if path.is_file():
            result.append(path)
    return result


def _fresh(store, label):
    directory = store.directory / "work" / f"{label}_{uuid.uuid4().hex}"
    directory.parent.mkdir(parents=True, exist_ok=True)
    return directory


def _json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _write_json(path, value):
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(value, stream, sort_keys=True, indent=2)
        stream.write("\n")


def _desired(store):
    desired = store.status()["desired_state"]
    if desired != "RUNNING":
        raise _Drain(
            desired,
            "Cancelled cooperatively"
            if desired == "CANCELLED"
            else "Paused after checkpoint",
        )


class _Drain(Exception):
    def __init__(self, state, message):
        self.state, self.message = state, message
        super().__init__(message)


class _BaselineIncomplete(RuntimeError):
    pass


@contextlib.contextmanager
def _resource(store):
    root = _guard(store.directory.parent)
    fd = os.open(root / ".colab.lock", os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    queued = False
    try:
        while True:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                pass
            else:
                others = JobStore.remote_owners(root, exclude=store.directory)
                if not others or store.remote() is not None:
                    break  # Existing owners may acquire the lease to reconcile themselves.
                fcntl.flock(fd, fcntl.LOCK_UN)
            if store.remote() is None:
                _desired(store)
            if not queued:
                store.set_state(
                    "QUEUED",
                    "Queued for the managed T4 resource or its persisted owner",
                )
                queued = True
            time.sleep(0.2)
        yield
    finally:
        os.close(fd)


def _baseline(store, spec, chunks, backend, command):
    if store.status()["desired_state"] != "RUNNING":
        if store.remote() is not None:
            with _resource(store), RuntimeBudget(store, backend, command) as watchdog:
                try:
                    with watchdog.cleanup_lock:
                        backend.reconcile()
                finally:
                    watchdog.stop()
        _desired(store)
    pending = any(
        store.get_checkpoint(f"baseline_{index:04d}") is None
        for index in range(len(chunks))
    )
    if not pending and store.remote() is None:
        return
    with _resource(store), RuntimeBudget(store, backend, command) as watchdog:
        try:
            if store.remote() is not None:
                with watchdog.cleanup_lock:
                    backend.reconcile()  # Stop/confirm the SAME owned remote before any retry.
            _desired(store)
            if JobStore.remote_owners(store.directory.parent, exclude=store.directory):
                raise _Drain(
                    "BLOCKED",
                    "Another job's owned runtime needs reconciliation before new allocation",
                )
            store.set_state("RUNNING", "Extracting required baseline pages")
            units = [
                (f"baseline_{index:04d}", pages)
                for index, pages in enumerate(chunks)
                if store.get_checkpoint(f"baseline_{index:04d}") is None
            ]
            limit, _ = budget_limits(store)
            if limit is not None and owned_runtime_seconds(store) >= max(0, limit - 90):
                raise _Drain(
                    "BLOCKED",
                    "Explicit runtime safeguard reached; this is not a provider quota balance",
                )
            committed = []

            def checkpoint_unit(key, result):
                if len(committed) >= len(units) or key != units[len(committed)][0]:
                    raise ValueError("Unexpected baseline checkpoint order")
                pages = units[len(committed)][1]
                if result["pages"] != pages:
                    raise _BaselineIncomplete(
                        "Baseline did not return every required page"
                    )
                for name in ("baseline_project", "diagnostics", "archive"):
                    _guard(result[name]).relative_to(store.directory)
                base = Path(result["baseline_project"])
                actual = sorted(
                    int(path.stem[5:]) for path in (base / "pages").glob("page_*.md")
                )
                if actual != pages:
                    raise _BaselineIncomplete("Missing required baseline page")
                artifacts = set()
                for directory in {
                    Path(result["archive"]).parent,
                    Path(result["diagnostics"]).parent,
                    base,
                }:
                    if directory == store.directory:
                        raise ValueError(
                            "Baseline artifacts need their own attempt directory"
                        )
                    artifacts.update(_files(directory))
                store.checkpoint(
                    key,
                    "baseline",
                    pages,
                    sorted(artifacts),
                    data={
                        name: str(result[name])
                        for name in ("baseline_project", "diagnostics", "archive")
                    }
                    | {"pages": pages},
                )
                committed.append(key)
                record_available(store, "colab")
                desired = store.status()["desired_state"]
                return {
                    "RUNNING": "continue",
                    "PAUSED": "pause",
                    "CANCELLED": "cancel",
                }[desired]

            if units:
                backend.extract_pending(units, checkpoint_unit)
            _desired(store)
            if len(committed) != len(units):
                raise _BaselineIncomplete(
                    "Stream ended before every required checkpoint was committed"
                )
        except Exception as error:
            if store.status()["desired_state"] == "CANCELLED":
                raise _Drain(
                    "CANCELLED", "Cancelled; unfinished remote work was not published"
                ) from None
            if (
                not isinstance(error, (_Drain, ColabUnavailable))
                and not watchdog.exhausted
                and not command.stopped.is_set()
            ):
                recover = getattr(backend, "recover_failure_evidence", None)
                if recover is not None:
                    recovered = recover()
                    if recovered:
                        store.event(
                            "failure_evidence_retained",
                            "Remote failure evidence retained locally",
                            data={
                                "artifacts": [
                                    str(path.relative_to(store.directory))
                                    for path in recovered
                                ]
                            },
                        )
            if watchdog.exhausted:
                raise _Drain(
                    "BLOCKED", "Required baseline paused at the runtime budget"
                ) from None
            raise
        finally:
            # Serialized with watchdog cleanup, joined before ANY terminal status.
            watchdog.stop()
    if watchdog.cleanup_error or store.remote() is not None:
        raise RuntimeError("Owned remote termination is unconfirmed")
    if watchdog.exhausted:
        raise _Drain("BLOCKED", "Required baseline reached the runtime budget")


def _unknown_sol(store):
    keys, unknown = {}, set()
    for event in all_events(store):
        data = event["data"] or {}
        if event["kind"] == "attempt_started":
            keys[data["attempt_id"]] = data["key"]
        elif event["kind"] == "attempt_unknown" or (
            event["kind"] == "attempt_finished" and data.get("state") == "UNKNOWN"
        ):
            unknown.add(keys.get(data["attempt_id"]))
        elif event["kind"] == "attempt_resolved":
            unknown.discard(keys.get(data["attempt_id"]))
    return unknown


def _token_usage(store):
    charges = {}
    for event in all_events(store):
        data = event["data"] or {}
        if event["kind"] in {"usage_reserved", "usage"}:
            charges[data["attempt_id"]] = data["charged_tokens"]
    return sum(charges.values())


def _record_usage(
    store, attempt, directory, page, *, known_rejected=False, known_unsubmitted=False
):
    path = directory / "usage.json"
    try:
        usage = _json(path) if path.is_file() and not path.is_symlink() else {}
    except (OSError, ValueError):
        usage = {}
    if not isinstance(usage, dict):
        usage = {}
    fields = ("input", "output", "cacheRead", "cacheWrite", "reasoning", "totalTokens")
    measured = {
        key: value
        for key in fields
        if type(value := usage.get(key)) in (int, float)
        and math.isfinite(value)
        and value >= 0
    }
    known = measured.get("totalTokens", 0) > 0
    data = {
        **measured,
        "attempt_id": attempt,
        "measured": known,
        "cost_is_invoice": False,
        "known_rejected": known_rejected,
        "known_unsubmitted": known_unsubmitted,
        "charged_tokens": measured["totalTokens"]
        if known
        else (0 if known_rejected or known_unsubmitted else TOKEN_RESERVATION),
    }
    store.event(
        "usage",
        "Recorded SDK usage"
        if known
        else (
            "Request not admitted/submitted; released pending token proxy"
            if known_rejected or known_unsubmitted
            else "Usage unknown; reserved 50000 proxy tokens"
        ),
        page=page,
        data=data,
    )
    return data


def _subset(manifest, page):
    inputs = _json(manifest)
    value = {
        **inputs,
        "regions": [region for region in inputs["regions"] if region["page"] == page],
        "base_pages": [base for base in inputs["base_pages"] if base["page"] == page],
    }
    if len(value["regions"]) != 1 or len(value["base_pages"]) != 1:
        raise ValueError("Prepared input does not cover one required page")
    path = manifest.parent / f"inputs_page{page:04d}.json"
    if path.exists():
        if path.is_symlink() or _json(path) != value:
            raise ValueError("Immutable page input changed")
    else:
        _write_json(path, value)
    return path


def _known_provider_limit(status, directory, subset, spec):
    if not (
        status.get("status") == "failed"
        and status.get("reason") == "provider_limited"
        and status.get("known_rejected") is True
        and type(status.get("requestCount")) is int
        and status["requestCount"] == 1
    ):
        return False
    metadata = _json(_guard(directory / "request-metadata.json"))
    raw = _json(_guard(directory / "raw-response.json"))
    provider, model = spec["model"].split("/", 1)
    if (
        metadata.get("inputsPath") != str(subset)
        or metadata.get("inputs_sha256") != _sha(subset)
        or metadata.get("model") != spec["model"]
        or metadata.get("thinking") != spec["thinking"]
        or not isinstance(raw, dict)
        or raw.get("role") != "assistant"
        or raw.get("stopReason") != "error"
        or raw.get("provider") != provider
        or raw.get("model") != model
        or raw.get("usage", {}).get("output") != 0
        or not isinstance(raw.get("content"), list)
        or any(
            block.get("type") != "text" or block.get("text") != ""
            for block in raw["content"]
        )
    ):
        raise ValueError("Provider refusal does not bind an empty rejected request")
    return True


def _sol(store, spec, manifest, page, command, unknown):
    key = f"sol_page{page:04d}"
    checkpoint = store.get_checkpoint(key)
    if checkpoint:
        return checkpoint["data"]
    subset = _subset(manifest, page)
    if key in unknown or (
        budget_limits(store)[1] is not None
        and _token_usage(store) + TOKEN_RESERVATION > budget_limits(store)[1]
    ):
        reason = "unknown_previous_request" if key in unknown else "token_budget"
        data = {"failed": True, "page": page, "warning": reason}
        store.event(
            "warning",
            f"Optional Sol skipped ({reason}); baseline and source pixels retained",
            page=page,
            level="WARNING",
            data={"code": reason},
        )
        store.checkpoint(key, "sol", [page], [subset], data=data)
        return data
    directory = _fresh(store, f"sol_page{page:04d}")  # Worker owns exclusive mkdir.
    attempt = store.start_attempt(
        key, "sol", [page], data={"result_dir": str(directory), "inputs": str(subset)}
    )
    store.event(
        "usage_reserved",
        "Reserved optional-request proxy tokens",
        page=page,
        data={
            "attempt_id": attempt,
            "charged_tokens": TOKEN_RESERVATION,
            "measured": False,
        },
    )
    argv = [
        spec["node"],
        str(Path(spec["repo"]) / "scripts/pi_vision_worker.mjs"),
        "--inputs",
        str(subset),
        "--output",
        str(directory),
        "--sdk",
        spec["sdk"],
        "--prompts",
        str(Path(spec["repo"]) / "scripts/vision_prompts.json"),
        "--format",
        "markdown",
        "--thinking",
        "low",
    ]
    failed = False
    try:
        command(argv, "sol")
    except (OSError, CommandFailed, AdmissionStopped):
        # A complete result is still supplied to the strict assembler. Binding
        # failures must never be disguised as an optional availability failure.
        failed = True
    status_path = directory / "status.json"
    invalid = status_path.is_symlink()
    try:
        status = _json(status_path) if status_path.exists() and not invalid else {}
        if not isinstance(status, dict):
            invalid = True
            status = {}
    except (OSError, ValueError):
        invalid, status = True, {}
    limited = not invalid and _known_provider_limit(status, directory, subset, spec)
    known_unsubmitted = (
        status.get("status") == "failed"
        and type(status.get("requestCount")) is int
        and status["requestCount"] == 0
    )
    usage = _record_usage(
        store,
        attempt,
        directory,
        page,
        known_rejected=limited,
        known_unsubmitted=known_unsubmitted,
    )
    if limited:
        store.finish_attempt(
            attempt,
            "LIMITED",
            data={
                "result_dir": str(directory),
                "inputs": str(subset),
                "known_rejected": True,
                "reason": "provider_admission_rejected",
                "retry_after": status.get("retry_after_seconds"),
            },
        )
        raise ProviderLimited(
            "sol", "provider_admission_rejected", status.get("retry_after_seconds")
        )
    if not invalid and (
        not status
        or (
            status.get("status") == "failed"
            and status.get("stage") in {"configure", "generation", "save_response"}
        )
    ):
        store.finish_attempt(
            attempt,
            "FAILED" if known_unsubmitted else "UNKNOWN",
            data={"result_dir": str(directory), "inputs": str(subset)},
        )
        raise _Drain(
            "BLOCKED",
            "Sol unavailable before submission or request outcome uncertain; stopped rather than repeat calls across the document",
        )
    if status.get("status") == "complete" or status.get("stage") == "validate_response":
        record_available(store, "sol")
    complete = invalid or status.get("status") == "complete"
    data = {
        "page": page,
        "result_dir": str(directory),
        "usage": usage,
        "failed": not complete,
    }
    if invalid:
        data["binding_error"] = True
    format_failed = (
        status.get("status") == "failed" and status.get("stage") == "validate_response"
    )
    if not complete:
        code = "sol_format_invalid" if format_failed else "sol_unavailable"
        data["warning"] = code
        store.event(
            "warning",
            f"Optional Sol not applied ({code}); baseline and source pixels retained",
            page=page,
            level="WARNING",
            data={
                "code": code,
                "artifact_directory": str(directory.relative_to(store.directory)),
            },
        )
    try:
        artifacts = _files(directory) if directory.exists() else []
    except ValueError:
        # Persist a hard-block marker without following or checkpointing unsafe
        # paths. Resume must not turn an invalid supplied result into a fallback.
        artifacts = []
        data.update(failed=False, binding_error=True)
    store.checkpoint(key, "sol", [page], [subset, *artifacts], data=data)
    known_failure = status.get("status") == "failed" and (
        status.get("requestCount") == 0
        or (
            status.get("requestCount") == 1
            and status.get("stage") == "validate_response"
        )
    )
    store.finish_attempt(
        attempt,
        "SUCCEEDED"
        if complete
        else ("UNKNOWN" if failed and not known_failure else "FAILED"),
    )
    return data


def _blank(manifest, page):
    from PIL import Image

    inputs = _json(manifest)
    region = next(region for region in inputs["regions"] if region["page"] == page)
    # Exact spatial uniformity only; no classifier, threshold or inferred blankness.
    with (
        Image.open(manifest.parent / region["image"]) as image,
        image.convert("RGB") as rgb,
    ):
        return all(low == high for low, high in rgb.getextrema())


def _render(store, spec, chunks, command, unknown):
    renders = []
    for index, pages in enumerate(chunks):
        _desired(store)
        key = f"render_{index:04d}"
        rendered = store.get_checkpoint(key)
        if rendered:
            renders.append(rendered["data"])
            continue
        baseline = store.get_checkpoint(f"baseline_{index:04d}")["data"]
        prepare_key = f"prepare_{index:04d}"
        prepared = store.get_checkpoint(prepare_key)
        if prepared is None:
            destination = _fresh(store, f"prepare_{index:04d}")
            manifest = review_document.prepare(
                Path(spec["source"]),
                [Path(baseline["baseline_project"])],
                destination,
                ",".join(map(str, pages)),
                spec["source_sha256"],
            )
            prepared = store.checkpoint(
                prepare_key,
                "prepare",
                pages,
                _files(destination),
                data={"manifest": str(manifest)},
            )
        manifest = Path(prepared["data"]["manifest"])
        features = page_features(baseline["diagnostics"], pages)
        selected, preserve, results = [], [], []
        failed_reasons = {}
        for page in pages:
            _desired(store)
            text = (manifest.parent / "base_pages" / f"page_{page:04d}.md").read_text(
                encoding="utf-8"
            )
            features[page]["uniform"] = _blank(manifest, page)
            route = route_page(page, text, features[page], spec)
            store.event(
                "route",
                "Page route: " + ", ".join(route["reasons"]),
                page=page,
                data=route,
            )
            name = f"page{page:04d}"
            if route["preserve_baseline"]:
                preserve.append(name)
            if route["selected"]:
                selected.append(name)
                result = _sol(store, spec, manifest, page, command, unknown)
                if result["failed"]:
                    failed_reasons[page] = result.get("warning", "sol_unavailable")
                if not result["failed"]:
                    if result.get("binding_error"):
                        raise ValueError(
                            "Invalid supplied worker receipt; retained for reconciliation"
                        )
                    directory = Path(result["result_dir"])
                    metadata = _json(directory / "request-metadata.json")
                    if (
                        metadata.get("model") != "openai-codex/gpt-6.1-sol"
                        or metadata.get("thinking") != "low"
                    ):
                        raise ValueError(
                            "Worker receipt does not identify the fixed requested Sol/low configuration"
                        )
                    results.append(directory)
                _desired(store)
        destination = _fresh(store, f"render_{index:04d}")
        destination.mkdir()
        assembled = review_document.assemble_automatic(
            manifest,
            results,
            destination / "chunk.zip",
            f"chunk_{index:04d}",
            expected_review_ids=selected,
            preserve_baseline_ids=preserve,
        )
        for warning in assembled["warnings"]:
            reason = failed_reasons.get(warning["page"])
            if warning["code"] == "sol_unavailable" and reason in {
                "sol_format_invalid",
                "token_budget",
                "unknown_previous_request",
            }:
                warning.update(
                    code=reason,
                    message=f"Optional Sol not applied ({reason}); baseline and original pixels retained.",
                )
        rendered = store.checkpoint(
            key, "render", pages, _files(destination), data=assembled
        )
        renders.append(rendered["data"])
    return renders


def _merge(store, spec, renders, *, checkpoint=True):
    existing = store.get_checkpoint("publication_archive") if checkpoint else None
    if existing:
        return existing["data"]
    files, warnings = {}, []
    project = Path(spec["output"]).name
    for index, rendered in enumerate(renders):
        pages = store.get_checkpoint(f"render_{index:04d}")["pages"]
        prefix = f"chunk_{index:04d}/"
        expected = {
            "document.md",
            *(f"pages/page_{p:04d}.md" for p in pages),
            *(f"assets/page_{p:04d}.png" for p in pages),
        }
        with ZipFile(rendered["archive"]) as archive:
            if len(archive.namelist()) != len(expected) or set(archive.namelist()) != {
                prefix + name for name in expected
            }:
                raise ValueError(
                    "Chunk payload differs from the strict reading-copy contract"
                )
            for name in sorted(expected - {"document.md"}):
                if name in files:
                    raise ValueError("Duplicate source page in chunk archives")
                files[name] = archive.read(prefix + name)
        warnings.extend(rendered["warnings"])
    actual = sorted(
        int(Path(name).stem[5:]) for name in files if name.startswith("pages/")
    )
    if actual != spec["pages"]:
        raise ValueError("Missing required source pages")
    combined = []
    for page in spec["pages"]:
        text = files[f"pages/page_{page:04d}.md"].decode("utf-8").strip()
        old = f"](../assets/page_{page:04d}.png)"
        if text.count(old) != 1 or f"assets/page_{page:04d}.png" not in files:
            raise ValueError("Missing controlled original-page image")
        body = text.replace(old, f"](assets/page_{page:04d}.png)", 1)
        combined.append(f"<!-- Source page {page} -->\n\n{body}")
    files["document.md"] = ("\n\n".join(combined) + "\n").encode()
    temporary = _fresh(store, "publication").with_suffix(".zip")
    target = store.directory / "publication.zip" if checkpoint else temporary
    with ZipFile(temporary, "x", compression=ZIP_DEFLATED) as archive:
        for name, content in sorted(files.items()):
            info = ZipInfo(f"{project}/{name}", date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = ZIP_DEFLATED
            info.external_attr = 0o100600 << 16
            archive.writestr(info, content)
    if checkpoint:
        try:
            os.link(
                temporary, target
            )  # Complete archive becomes visible exclusively/atomically.
        except FileExistsError:
            if target.is_symlink() or _sha(target) != _sha(temporary):
                raise ValueError(
                    "Existing publication archive differs; retained for reconciliation"
                ) from None
    data = {"archive": str(target), "warnings": warnings}
    if not checkpoint:
        return data
    return store.checkpoint(
        "publication_archive", "publication", spec["pages"], [target], data=data
    )["data"]


def _failure_log(store, message=None):
    output = _guard(store.spec()["output"])
    path = output / "failure.log"
    if path.is_symlink() or (path.exists() and not path.is_file()):
        raise ValueError("Invalid failure evidence path")
    if message is None:
        if path.exists():
            path.unlink()  # Resolved warnings are removed, not archived.
    else:
        temporary = _fresh(store, "failure").with_suffix(".log")
        with temporary.open("x", encoding="utf-8") as stream:
            stream.write(message + "\n")
        os.replace(temporary, path)


def discard_intermediates(store):
    """Keep current reading output and queryable state, not old generated copies.

    Caller holds the worker lease after acknowledged publication or cancellation
    with resources stopped. Pause/failure checkpoints remain resumable; publication releases its
    temporary inputs, replies, transport archives and launcher logs.
    """
    if store.remote() is not None or store.summary()["running_attempts"]:
        raise ValueError("Cannot discard active job artifacts")
    keep = {".lock", "job.sqlite3", "job.sqlite3-wal", "job.sqlite3-shm"}
    files = _files(store.directory)  # Validate all symlinks before deleting anything.
    removed, size = 0, 0
    for path in files:
        if path.parent == store.directory and path.name in keep:
            continue
        size += path.stat().st_size
        path.unlink()
        removed += 1
    for path in sorted(
        store.directory.rglob("*"), key=lambda p: len(p.parts), reverse=True
    ):
        if path.is_dir():
            path.rmdir()
    store.event(
        "artifacts_discarded",
        "Removed temporary artifacts; no backup copies retained",
        data={"files": removed, "bytes": size},
    )


def _finalize(store, publication, cleanup):
    for resource in ("colab", "sol"):
        clear_unused_wait(store, resource)
    warnings = publication["warnings"]
    _failure_log(
        store,
        "\n".join(f"Page {w['page']}: {w['code']} — {w['message']}" for w in warnings)
        if warnings
        else None,
    )
    if cleanup is not None:
        cleanup(store)
    store.set_state(publication["state"], publication["message"])


def _replace_reading_copy(store, archive, previous_archive):
    """Explicit local repair, not a normal no-overwrite collection or a backup."""
    spec = store.spec()
    output = _guard(spec["output"])
    staging = _fresh(store, "repair_publish")
    staging.mkdir()
    document = collect_extraction(archive, staging, output.name)
    replacements = []
    with ZipFile(previous_archive) as previous:
        for candidate in _files(document.parent):
            relative = candidate.relative_to(document.parent)
            target = _guard(output / relative)
            new_bytes = candidate.read_bytes()
            old_bytes = previous.read(f"{output.name}/{relative.as_posix()}")
            if not target.is_file() or target.read_bytes() not in (
                old_bytes,
                new_bytes,
            ):
                raise ValueError(
                    "Current reading copy has unexpected edits; refusing replacement"
                )
            if target.read_bytes() != new_bytes:
                replacements.append((candidate, target))
    # All existing files are checked before any replacement. If interrupted,
    # rerunning accepts either the previous or the exact new bytes, never edits.
    store.set_state(
        "REPAIRING", "Recovering saved content locally; no new inference or backups"
    )
    for candidate, target in sorted(
        replacements, key=lambda pair: pair[1] == output / "document.md"
    ):
        os.replace(candidate, target)


def recover_job(job_dir, *, artifact_cleanup=discard_intermediates):
    """Recover a saved, single-page legacy JSON wrapper failure without inference."""
    store = JobStore.open(_guard(job_dir))
    with store.claim():
        if store.summary()["intermediates_discarded"]:
            raise ValueError("Saved intermediates have already been discarded")
        if store.remote() is not None or store.summary()["running_attempts"]:
            raise ValueError("Cannot repair a job with active resources or requests")
        if store.status()["state"] not in TERMINAL | {
            "REPAIRING",
            "PAUSED",
            "BLOCKED",
            "FAILED",
        }:
            raise ValueError(
                "Local recovery requires an inactive job with saved publication checkpoints"
            )
        spec = store.spec()
        if _sha(_guard(spec["source"])) != spec["source_sha256"]:
            raise ValueError("Source identity changed")
        chunks = [
            spec["pages"][i : i + spec["chunk_size"]]
            for i in range(0, len(spec["pages"]), spec["chunk_size"])
        ]
        keys = [
            f"{stage}_{i:04d}"
            for i in range(len(chunks))
            for stage in ("baseline", "prepare", "render")
        ]
        keys += [f"sol_page{page:04d}" for page in spec["pages"]]
        keys += ["publication_archive", "published"]
        checkpoints, hashes = {}, {}
        for key in keys:
            checkpoint = store.get_checkpoint(
                key
            )  # Verify before trusting its digests.
            if checkpoint is None:
                raise ValueError("Missing saved checkpoint required for local recovery")
            checkpoints[key] = checkpoint
            hashes.update(
                {
                    str(store.directory / item["path"]): item["sha256"]
                    for item in checkpoint["artifacts"]
                }
            )
        routes = {
            event["page"]: event["data"]
            for event in all_events(store)
            if event["kind"] == "route"
        }
        renders, recovered = [], []
        for index, pages in enumerate(chunks):
            directories = []
            for page in pages:
                data = checkpoints[f"sol_page{page:04d}"]["data"]
                directory = Path(data["result_dir"])
                metadata = _json(directory / "request-metadata.json")
                if (
                    metadata.get("model") != spec["model"]
                    or metadata.get("thinking") != spec["thinking"]
                ):
                    raise ValueError("Saved model configuration does not match the job")
                if _json(directory / "status.json")["status"] == "failed":
                    recovered.append(data["usage"]["attempt_id"])
                directories.append(directory)
            destination = _fresh(store, "recovered_chunk")
            destination.mkdir()
            renders.append(
                review_document.assemble_automatic(
                    Path(checkpoints[f"prepare_{index:04d}"]["data"]["manifest"]),
                    directories,
                    destination / "chunk.zip",
                    f"chunk_{index:04d}",
                    expected_review_ids=[f"page{page:04d}" for page in pages],
                    preserve_baseline_ids=[
                        f"page{page:04d}"
                        for page in pages
                        if routes.get(page, {}).get("preserve_baseline")
                    ],
                    recovery_hashes=hashes,
                )
            )
        publication = _merge(store, spec, renders, checkpoint=False)
        if any(
            w["code"] in {"sol_unavailable", "sol_proposal_rejected"}
            for w in publication["warnings"]
        ):
            raise ValueError("Saved proposals could not all be recovered safely")
        _replace_reading_copy(
            store,
            Path(publication["archive"]),
            Path(checkpoints["publication_archive"]["data"]["archive"]),
        )
        for attempt in recovered:
            store.resolve_attempt(attempt)
        store.event(
            "local_recovery",
            "Recovered saved model content without new calls or backup copies",
            data={
                "recovered_results": len(recovered),
                "pages": len(spec["pages"]),
                "new_model_calls": 0,
            },
        )
        state = "COMPLETE_WITH_WARNINGS" if publication["warnings"] else "COMPLETE"
        ready = {
            "state": state,
            "warnings": publication["warnings"],
            "message": (
                "Complete with warnings" if publication["warnings"] else "Complete"
            )
            + f" — {len(spec['pages'])} pages; {len(recovered)} saved results recovered locally; no new inference",
        }
        store.event(
            "publication_ready",
            "Repaired reading copy published; removing intermediates",
            data=ready,
        )
        _finalize(store, ready, artifact_cleanup)
        return store.summary()


def repair_baseline(job_dir):
    """Explicitly adopt this recipe for an inactive, fully saved baseline only.

    Offline preparation, not admission: keep state, desired state, configuration,
    caps, artifacts and original extraction provenance. Resume remains strict.
    """
    store = JobStore.open(_guard(job_dir))
    with store.claim():
        spec = store.spec()
        current = recipe_fingerprint()
        # Validate all ordinary identities against the explicitly selected current
        # recipe, never expose an integrity-bypass flag to ordinary resume.
        if _absolute(spec["repo"]) != ROOT or _absolute(spec["python"]) != _absolute(
            sys.executable
        ):
            raise ValueError(
                "Repair must use the bound repository and Python executable"
            )
        _validate_resume({**spec, "recipe_fingerprint": current})
        pages, size = spec["pages"], spec["chunk_size"]
        if (
            not pages
            or any(type(page) is not int or not 1 <= page <= 9999 for page in pages)
            or pages != sorted(set(pages))
            or type(size) is not int
            or not 1 <= size <= 5
        ):
            raise ValueError("Invalid frozen baseline page selection")
        checkpoints = []
        for index, start in enumerate(range(0, len(pages), size)):
            chunk = pages[start : start + size]
            checkpoint = store.get_checkpoint(f"baseline_{index:04d}")
            if (
                checkpoint is None
                or checkpoint["stage"] != "baseline"
                or checkpoint["pages"] != chunk
                or (checkpoint["data"] or {}).get("pages") != chunk
            ):
                raise ValueError("Missing or mismatched required baseline checkpoint")
            data = checkpoint["data"]
            base = _guard(data["baseline_project"])
            base.relative_to(store.directory)
            actual = sorted(path.name for path in (base / "pages").glob("page_*.md"))
            if actual != [f"page_{page:04d}.md" for page in chunk]:
                raise ValueError(
                    "Baseline page files do not match the frozen selection"
                )
            bound = {item["path"] for item in checkpoint["artifacts"]}
            required = [
                base / "document.md",
                *[base / "pages" / f"page_{page:04d}.md" for page in chunk],
                _guard(data["diagnostics"]),
                _guard(data["archive"]),
            ]
            if any(
                path.relative_to(store.directory).as_posix() not in bound
                for path in required
            ):
                raise ValueError(
                    "Baseline checkpoint does not bind its required artifacts"
                )
            checkpoints.append(checkpoint)
        # Check identity again after potentially lengthy artifact verification.
        _validate_resume({**spec, "recipe_fingerprint": current})
        store._adopt_baseline_recipe(spec, current, checkpoints)
        return store.summary()


def _validate_resume(spec, *, check_identity=True):
    required = {
        "source",
        "source_sha256",
        "output",
        "repo",
        "python",
        "pages",
        "native_text_chars",
        "pipeline",
        "layout",
        "review",
        "force_review",
        "skip_review",
        "sdk",
        "node",
        "uv",
        "chunk_size",
        "max_runtime_seconds",
        "max_total_tokens",
        "page_seconds",
        "receipt_version",
        "recipe_fingerprint",
    }
    if not required <= spec.keys() or spec["receipt_version"] != 1:
        raise ValueError("Unsupported frozen job specification; no automatic migration")
    if check_identity:
        try:
            if _sha(_guard(spec["source"])) != spec["source_sha256"]:
                raise ValueError("Source identity changed")
            if recipe_fingerprint(spec["repo"]) != spec["recipe_fingerprint"]:
                raise ValueError("Extraction recipe changed")
            if _software_identity(spec["sdk"], spec["node"], spec["uv"]) != spec.get(
                "software"
            ):
                raise ValueError("Bound local software changed")
        except OSError:
            raise ValueError("Source or extraction recipe is unavailable") from None
    _guard(spec["output"])


def _resume_model_attempts(store, spec):
    store.recover_inflight()
    for row in store.interrupted_attempts():
        details = row["data"] or {}
        if (
            not details.get("result_dir")
            or not details.get("inputs")
            or len(row["pages"]) != 1
        ):
            continue
        existing = store.get_checkpoint(row["key"])
        if existing is not None:
            if (existing["data"] or {}).get("failed") is False and not existing[
                "data"
            ].get("binding_error"):
                store.resolve_attempt(row["id"])
                record_available(store, "sol")
            continue
        directory, subset = _guard(details["result_dir"]), _guard(details["inputs"])
        directory.relative_to(store.directory)
        subset.relative_to(store.directory)
        path = directory / "status.json"
        if not path.is_file() or path.is_symlink():
            continue
        status = _json(path)
        if not isinstance(status, dict):
            raise ValueError("Invalid interrupted worker status")  # noqa: TRY004 — malformed saved JSON.
        page = row["pages"][0]
        if _known_provider_limit(status, directory, subset, spec):
            _record_usage(store, row["id"], directory, page, known_rejected=True)
            store.resolve_attempt(row["id"], state="LIMITED")
        elif status.get("status") == "complete":
            usage = _record_usage(store, row["id"], directory, page)
            store.checkpoint(
                row["key"],
                "sol",
                [page],
                [subset, *_files(directory)],
                data={
                    "page": page,
                    "result_dir": str(directory),
                    "usage": usage,
                    "failed": False,
                },
            )
            store.resolve_attempt(row["id"])
            record_available(store, "sol")


def _schedule_saved_limits(store, spec):
    scheduled = {
        (e["data"] or {}).get("source_attempt_id")
        for e in all_events(store)
        if e["kind"] == "resource_wait"
    }
    count = 0
    for row in store.attempts_in_state("LIMITED"):
        if row["id"] in scheduled:
            continue
        data = row["data"] or {}
        if row["stage"] == "allocation" and data.get("known_rejected") is True:
            remote = store.remote()
            if (
                remote is not None
                and remote["name"] == data.get("runtime_name")
                and remote["runtime_id"] is None
                and (remote["data"] or {}).get("attempt_id") == row["id"]
            ):
                store.clear_remote()  # Durably recorded single-POST refusal, not an unknown assignment.
            resource, reason, retry = (
                "colab",
                "resource_unavailable",
                data.get("retry_after"),
            )
        elif row["stage"] == "sol" and data.get("result_dir") and data.get("inputs"):
            directory, subset = _guard(data["result_dir"]), _guard(data["inputs"])
            directory.relative_to(store.directory)
            subset.relative_to(store.directory)
            status = _json(directory / "status.json")
            if not _known_provider_limit(status, directory, subset, spec):
                raise ValueError("Saved provider refusal is not verifiable")
            resource, reason, retry = (
                "sol",
                "provider_admission_rejected",
                status.get("retry_after_seconds"),
            )
        else:
            continue
        schedule_wait(
            store,
            resource,
            reason,
            retry,
            source_attempt_id=row["id"],
            now=datetime.fromisoformat(row["updated_at"]).timestamp(),
        )
        count += 1
    return count


def _run_pass(
    store, backend_factory, command_factory, model_runner, artifact_cleanup, waiter
):
    """One owned pass; only verified resource refusals permit another pass."""
    history = list(all_events(store))
    ready = [e for e in history if e["kind"] == "publication_ready"]
    repair_started = max(
        (
            e["id"]
            for e in history
            if e["kind"] == "state" and (e["data"] or {}).get("state") == "REPAIRING"
        ),
        default=0,
    )
    if ready and ready[-1]["id"] > repair_started:
        _finalize(store, ready[-1]["data"], artifact_cleanup)
        return store.status()["state"]
    if repair_started:
        return (
            "REPAIRING"  # Only explicit recover may finish an interrupted replacement.
        )
    spec = store.spec()
    _validate_resume(spec, check_identity=store.status()["desired_state"] == "RUNNING")
    _resume_model_attempts(store, spec)
    _schedule_saved_limits(store, spec)
    waited = False
    if store.status()["desired_state"] == "RUNNING":
        if store.remote() is not None and any(
            pending_wait(store, resource) for resource in ("colab", "sol")
        ):
            recovery_command = command_factory(store)
            recovery_backend = backend_factory(
                store,
                repo=Path(spec["repo"]),
                uv=Path(spec["uv"]),
                command=recovery_command,
            )
            with (
                _resource(store),
                RuntimeBudget(store, recovery_backend, recovery_command) as watchdog,
            ):
                try:
                    with watchdog.cleanup_lock:
                        recovery_backend.reconcile()
                finally:
                    watchdog.stop()
        if pending_wait(store, "colab") is not None and all(
            store.get_checkpoint(f"baseline_{i:04d}") is not None
            for i in range(math.ceil(len(spec["pages"]) / spec["chunk_size"]))
        ):
            clear_unused_wait(store, "colab")
        for resource in ("colab", "sol"):
            if pending_wait(store, resource) is not None:
                try:
                    waiter(store, resource)
                    waited = True
                except WaitInterrupted as interrupted:
                    raise _Drain(
                        interrupted.desired,
                        "Paused while waiting for resources"
                        if interrupted.desired == "PAUSED"
                        else "Cancelled while waiting for resources",
                    ) from None
    if waited:
        _validate_resume(
            spec, check_identity=store.status()["desired_state"] == "RUNNING"
        )
    unknown = _unknown_sol(store)
    command = command_factory(store)
    backend = backend_factory(
        store, repo=Path(spec["repo"]), uv=Path(spec["uv"]), command=command
    )
    chunks = [
        spec["pages"][i : i + spec["chunk_size"]]
        for i in range(0, len(spec["pages"]), spec["chunk_size"])
    ]
    _baseline(store, spec, chunks, backend, command)
    if store.remote() is not None:
        raise RuntimeError("Owned runtime must be stopped before hosted review")
    _desired(store)
    _validate_resume(spec)
    store.set_state("RUNNING", "Preparing automatic reading copy")
    rendered = _render(store, spec, chunks, model_runner or command, unknown)
    _desired(store)
    _validate_resume(spec)
    publication = _merge(store, spec, rendered)
    project = Path(spec["output"]).name
    collect_extraction(
        Path(publication["archive"]), Path(spec["output"]).parent, project
    )
    if store.get_checkpoint("published") is None:
        receipt = store.directory / f"published_{uuid.uuid4().hex}.json"
        _write_json(
            receipt,
            {
                "project": project,
                "pages": spec["pages"],
                "archive_sha256": _sha(publication["archive"]),
            },
        )
        store.checkpoint(
            "published",
            "published",
            spec["pages"],
            [receipt, Path(publication["archive"])],
            data={"receipt": str(receipt)},
        )
    warnings = publication["warnings"]
    for warning in warnings:
        store.event(
            "warning",
            "Reading copy warning: " + warning["code"],
            page=warning["page"],
            level="WARNING",
            data=warning,
        )
    state = "COMPLETE_WITH_WARNINGS" if warnings else "COMPLETE"
    publication = {
        "state": state,
        "warnings": warnings,
        "message": ("Complete with warnings" if warnings else "Complete")
        + f" — {len(spec['pages'])} required pages published to {spec['output']}",
    }
    store.event(
        "publication_ready",
        "Reading copy published; removing intermediates",
        data=publication,
    )
    _finalize(store, publication, artifact_cleanup)
    return store.status()["state"]


def run_job(
    job_dir,
    *,
    backend_factory=ColabBackend,
    command_factory=CommandRunner,
    model_runner=None,
    artifact_cleanup=discard_intermediates,
    waiter=wait_until_due,
):
    """Own a job across bounded resource waits; never poll allocation continuously."""
    store = JobStore.open(_guard(job_dir))
    try:
        with store.claim():
            store.sync_log()
            if store.status()["state"] in TERMINAL:
                return store.status()["state"]
            while True:
                try:
                    return _run_pass(
                        store,
                        backend_factory,
                        command_factory,
                        model_runner,
                        artifact_cleanup,
                        waiter,
                    )
                except (ProviderLimited, ColabUnavailable) as limited:
                    if store.remote() is not None:
                        store.set_state(
                            "BLOCKED",
                            "Availability uncertain while runtime ownership remains unresolved",
                        )
                        return store.status()["state"]
                    resource = (
                        limited.resource
                        if isinstance(limited, ProviderLimited)
                        else "colab"
                    )
                    try:
                        if not _schedule_saved_limits(store, store.spec()):
                            schedule_wait(
                                store, resource, limited.reason, limited.retry_after
                            )
                    except (OSError, ValueError, JobStoreError):
                        store.set_state(
                            "BLOCKED",
                            "Provider retry evidence is unavailable or invalid; no automatic retry",
                        )
                        return store.status()["state"]
                    continue
                except _Drain as drain:
                    if store.remote() is not None:
                        store.set_state(
                            "BLOCKED", "Owned runtime termination is unconfirmed"
                        )
                    else:
                        try:
                            if (
                                drain.state == "CANCELLED"
                                and artifact_cleanup is not None
                            ):
                                artifact_cleanup(store)
                        except (OSError, ValueError, JobStoreError):
                            store.set_state(
                                "BLOCKED",
                                "Cancellation stopped work but intermediate cleanup is incomplete",
                            )
                        else:
                            store.set_state(drain.state, drain.message)
                except Exception as error:  # noqa: BLE001 — terminal job boundary; never publish on failure.
                    # Safe diagnostics: never persist raw CLI/auth exceptions or model text.
                    store.event(
                        "job_error",
                        "Required job stage failed",
                        level="ERROR",
                        data={
                            "error_type": type(error).__name__,
                            "frames": [
                                {
                                    "file": frame.filename,
                                    "line": frame.lineno,
                                    "function": frame.name,
                                }
                                for frame in traceback.extract_tb(error.__traceback__)[
                                    -8:
                                ]
                            ],
                        },
                    )
                    _failure_log(
                        store,
                        f"Incomplete job: {type(error).__name__}; see durable job events/checkpoints.",
                    )
                    blocked = store.remote() is not None or isinstance(
                        error, (ValueError, JobStoreError, OwnershipUnknown)
                    )
                    store.set_state(
                        "BLOCKED" if blocked else "FAILED",
                        f"Failed/Incomplete — {type(error).__name__}; evidence retained",
                    )
                return store.status()["state"]
    except OwnedError:
        return "already_running"


def _admit(store, foreground):
    if store.status()["state"] in TERMINAL:
        return store.status()["state"]
    if foreground:
        state = run_job(store.directory)
        if state in {"FAILED", "BLOCKED"}:
            raise SystemExit(1)
        return state
    spec = store.spec()
    return pdf_job_launchd.launch(
        store.directory, repo=Path(spec["repo"]), python=Path(spec["python"])
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    start = commands.add_parser("start")
    start.add_argument("source", type=Path)
    for name, default in (
        ("project", None),
        ("pages", "all"),
        ("layout", None),
        ("force-review", ""),
        ("skip-review", ""),
    ):
        start.add_argument("--" + name, default=default)
    start.add_argument("--pipeline", choices=("vlm", "standard"), default="vlm")
    start.add_argument("--review", choices=("auto", "all", "none"), default="none")
    for name, default in (
        ("sdk", None),
        ("node", None),
        ("uv", None),
        ("jobs-root", Path("jobs")),
        ("output-root", Path("pdf")),
    ):
        start.add_argument("--" + name, type=Path, default=default)
    start.add_argument("--chunk-size", type=int, default=5)
    start.add_argument("--max-runtime-minutes", type=float, default=None)
    start.add_argument("--max-total-tokens", type=int, default=None)
    start.add_argument("--page-seconds", type=int, default=600)
    start.add_argument("--foreground", action="store_true")
    for name in (
        "run",
        "status",
        "events",
        "pause",
        "resume",
        "cancel",
        "recover",
        "repair-baseline",
    ):
        child = commands.add_parser(name)
        child.add_argument("job_dir", type=Path)
        if name == "events":
            child.add_argument("--after", type=int, default=0)
            child.add_argument("--limit", type=int, default=50)
            child.add_argument("--kind")
            child.add_argument("--page", type=int)
        if name == "resume":
            child.add_argument("--foreground", action="store_true")
            child.add_argument("--extra-runtime-minutes", type=float, default=0)
            child.add_argument("--extra-tokens", type=int, default=0)
    args = vars(parser.parse_args(argv))
    action = args.pop("command")
    if action == "start":
        foreground = args.pop("foreground")
        store = create_job(**args)
        status = store.status()
        print(
            json.dumps(
                {
                    "job_id": status["id"],
                    "workdir": str(store.directory),
                    "project": store.spec()["output"],
                    "log": str(Path(store.spec()["output"]) / "job.log"),
                }
            ),
            flush=True,
        )
        _admit(store, foreground)
        return
    job_dir = args.pop("job_dir")
    if action == "recover":
        print(json.dumps(recover_job(job_dir)))
        return
    if action == "repair-baseline":
        print(json.dumps(repair_baseline(job_dir)))
        return
    if action == "run":
        state = run_job(job_dir)
        print(json.dumps({"state": state}))
        if state in {"FAILED", "BLOCKED"}:
            raise SystemExit(1)
        return
    store = JobStore.open(_guard(job_dir))
    store.sync_log()
    if action == "status":
        print(
            json.dumps(
                {
                    **store.summary(),
                    "usage": {
                        "admission_proxy_tokens": _token_usage(store),
                        "owned_runtime_seconds": owned_runtime_seconds(store),
                        "limits": budget_limits(store),
                        "limits_are": "optional local safeguards, not provider quota",
                    },
                    "resource_waits": {
                        resource: pending_wait(store, resource)
                        for resource in ("colab", "sol")
                    },
                    "provider_quota_remaining": None,
                }
            )
        )
    elif action == "events":
        if args["after"] < 0 or not 1 <= args["limit"] <= 200:
            parser.error("events requires after>=0 and limit in 1..200")
        print(json.dumps(store.events(**args)))
    elif store.status()["state"] in TERMINAL:
        print(
            json.dumps(store.summary())
        )  # No append after the terminal Complete line.
    else:
        if action == "resume":
            minutes, tokens = args["extra_runtime_minutes"], args["extra_tokens"]
            if (
                not math.isfinite(minutes)
                or not math.isfinite(minutes * 60)
                or minutes < 0
                or tokens < 0
            ):
                parser.error("Additional budgets must be nonnegative and finite")
            limits = budget_limits(store)
            if (minutes and limits[0] is None) or (tokens and limits[1] is None):
                parser.error(
                    "No corresponding local safeguard is configured; grants cannot restore provider quota"
                )
            if minutes or tokens:
                store.event(
                    "budget_grant",
                    "Local safeguard increased; provider quota unchanged",
                    data={"runtime_seconds": minutes * 60, "tokens": tokens},
                    unless_terminal=True,
                )
        status = store.request(action)
        if action == "resume":
            _admit(store, args["foreground"])
        elif status["state"] not in TERMINAL:
            cleanup_needed = False
            try:
                with store.claim():
                    if store.status()["state"] not in TERMINAL:
                        if store.remote() is None:
                            if action == "cancel":
                                store.recover_inflight()
                                discard_intermediates(store)
                            store.set_state(
                                "PAUSED" if action == "pause" else "CANCELLED",
                                "Paused" if action == "pause" else "Cancelled",
                            )
                        else:
                            cleanup_needed = True
            except OwnedError:
                cleanup_needed = False  # The active worker will drain/reconcile.
            if cleanup_needed:
                _admit(store, False)  # Cleanup only; desired state forbids new work.
        print(json.dumps(store.summary()))


if __name__ == "__main__":
    main()
