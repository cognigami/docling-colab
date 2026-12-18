"""Admit detached PDF controller attempts in the current macOS GUI session.

The database and its worker lease, not launchd's diagnostic output, are the
source of job state. A successful bootstrap is admission, not worker startup.
"""

import os
import plistlib
import re
import stat
import subprocess
import sys
import uuid
from pathlib import Path

from scripts.pdf_job_store import JobStore, OwnedError


class LaunchError(Exception):
    """Unsupported platform or unsafe launcher configuration."""


class LaunchUnknown(LaunchError):
    """Bootstrap admission could not be established; no retry was attempted."""

    def __init__(self, label, exitcode=None):
        self.label = label
        self.exitcode = exitcode
        super().__init__(
            f"launch admission unknown (label={label}, exitcode={exitcode})"
        )


def _platform():
    if sys.platform != "darwin":
        raise LaunchError("PDF job launchd requires macOS")


def _directory(path):
    path = Path(path)
    if not path.is_absolute() or ".." in path.parts:
        raise LaunchError("directory must be absolute and normalized")
    if any(p.is_symlink() for p in (path, *path.parents)) or not path.is_dir():
        raise LaunchError("directory must exist and have no symlink components")
    return path


def _python_path(path):
    # Resolving the final venv symlink would change Python's environment.
    path = Path(path)
    if not path.is_absolute() or ".." in path.parts:
        raise LaunchError("python path must be absolute and normalized")
    if any(parent.is_symlink() for parent in path.parents):
        raise LaunchError("symlinked python parent is not trusted")
    if not path.is_file() or not os.access(path, os.X_OK):
        raise LaunchError("python must target an existing executable regular file")
    return path


def _identity(job_dir):
    job_dir = _directory(job_dir)
    store = JobStore.open(job_dir)
    job_id = store.status()["id"]
    if not isinstance(job_id, str) or not re.fullmatch(
        r"[a-z0-9][a-z0-9_-]{0,63}", job_id
    ):
        raise LaunchError("invalid job id")
    return job_dir, store, job_id


def _owned(store):
    try:
        with store.claim():
            return False
    except OwnedError:
        return True


def _run(argv):
    return subprocess.run(argv, capture_output=True, text=True, check=False)


def inspect(job_dir: Path, command=None) -> dict:
    """Return database state, a momentary lease observation and last admission event.

    ``command`` is accepted for compatibility but never called. Lease ownership
    can change immediately after this observation.
    """
    _platform()
    _, store, _ = _identity(job_dir)
    status = store.status()
    last = None
    # events() is paginated; retain the last launch event without a manager query.
    after = 0
    while True:
        events = store.events(after=after, limit=200)
        if not events:
            break
        for event in events:
            if event["kind"] in {"launch_requested", "launch_admitted"}:
                last = {"kind": event["kind"], **(event["data"] or {})}
        after = events[-1]["id"]
    return {**status, "lease_owned": _owned(store), "last_launch": last}


def launch(job_dir: Path, *, repo: Path, python: Path, command=None) -> dict:
    """Request one new launchd service; never alter desired job state.

    command accepts list[str] and returns a CompletedProcess-like object with
    returncode; the default invokes launchctl without shell or timeout.
    """
    _platform()
    job_dir, store, job_id = _identity(job_dir)
    repo = _directory(repo)
    python = _python_path(python)
    spec = store.spec()
    if spec.get("repo") != str(repo) or spec.get("python") != str(python):
        raise LaunchError("repo or python does not match the persisted job spec")
    domain = f"gui/{os.getuid()}"
    if _owned(store):
        return {"domain": domain, "state": "already_running"}

    suffix = uuid.uuid4().hex[:12]
    label = f"dev.harvests.pdf.{job_id}.{suffix}"
    plist = job_dir / f"launchd-{suffix}.plist"
    stdout = job_dir / f"controller-{suffix}.stdout.log"
    stderr = job_dir / f"controller-{suffix}.stderr.log"
    # Do not point launchd at a pre-existing or symlinked output path.
    for path in (stdout, stderr):
        try:
            path.lstat()
        except FileNotFoundError:
            continue
        raise LaunchError("controller output path is already occupied")
    env = {
        key: os.environ[key]
        for key in (
            "PATH",
            "HOME",
            "USER",
            "LANG",
            "LC_ALL",
            "PI_CODING_AGENT_DIR",
            "UV_CACHE_DIR",
        )
        if key in os.environ
    }
    content = plistlib.dumps(
        {
            "Label": label,
            "ProgramArguments": [
                str(python),
                "-m",
                "scripts.pdf_job",
                "run",
                str(job_dir),
            ],
            "WorkingDirectory": str(repo),
            "RunAtLoad": True,
            "KeepAlive": False,
            "ProcessType": "Background",
            "StandardOutPath": str(stdout),
            "StandardErrorPath": str(stderr),
            "EnvironmentVariables": env,
        },
        sort_keys=True,
    )
    try:
        fd = os.open(plist, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    except OSError as exc:
        raise LaunchError("cannot exclusively create job-owned plist") from exc
    with os.fdopen(fd, "wb") as stream:
        if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
            raise LaunchError("job plist is not a regular file")
        stream.write(content)
        stream.flush()
        os.fsync(stream.fileno())
    data = {"label": label, "domain": domain, "plist": str(plist)}
    admission = store.event(
        "launch_requested",
        "Launch admission requested",
        data=data,
        unless_terminal=True,
    )
    if admission is None:
        return {"state": store.status()["state"], "label": None}
    try:
        result = (command or _run)(["launchctl", "bootstrap", domain, str(plist)])
    except (OSError, subprocess.SubprocessError):
        raise LaunchUnknown(label) from None
    if result.returncode != 0:
        raise LaunchUnknown(label, result.returncode)
    try:
        store.event(
            "launch_admitted", "Launch admitted by manager", data=data, active_only=True
        )
    except Exception:  # noqa: BLE001 — accepted admission is uncertain if its local acknowledgement fails.
        # The manager accepted the request; never report this as a safe retry.
        raise LaunchUnknown(label, 0) from None
    return {"label": label, "domain": domain, "state": "bootstrap_requested"}
