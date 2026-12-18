"""Durable local state for a PDF job. The database is authoritative."""

import contextlib
import fcntl
import hashlib
import json
import os
import re
import sqlite3
from datetime import UTC, datetime
from pathlib import Path


class JobStoreError(Exception):
    pass


class OwnedError(JobStoreError):
    pass


class CheckpointError(JobStoreError):
    pass


def _now():
    return datetime.now(UTC).isoformat()


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def _regular(path):
    return path.is_file() and not path.is_symlink()


class JobStore:
    def __init__(self, directory):
        self.directory = Path(directory).absolute()
        if any(p.is_symlink() for p in (self.directory, *self.directory.parents)):
            raise JobStoreError("symlinked job directory")
        self._db = self.directory / "job.sqlite3"
        self._lock = self.directory / ".lock"
        if not _regular(self._db) or not _regular(self._lock):
            raise JobStoreError("invalid job database or lock")

    @classmethod
    def create(cls, jobs_root: Path, job_id: str, spec: dict):
        if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,63}", job_id):
            raise ValueError("invalid job id")
        root = Path(jobs_root).absolute()
        if not root.is_dir() or any(p.is_symlink() for p in (root, *root.parents)):
            raise ValueError("jobs root must be an existing non-symlink directory")
        output = Path(spec["output"])
        if not output.is_absolute() or not output.is_dir() or output.is_symlink():
            raise ValueError("output must be an existing absolute directory")
        # Refuse symlinks anywhere in the output path, including the log itself.
        if any(p.is_symlink() for p in (output, *output.parents)):
            raise ValueError("symlinked output path")
        directory = root / job_id
        directory.mkdir(parents=False, exist_ok=False)
        initializing = directory / ".initializing"
        initializing.touch(exist_ok=False)
        log = output / "job.log"
        # Initialization failures leave their incomplete directory as evidence.
        fd = os.open(log, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
        os.close(fd)
        fd = os.open(directory / ".lock", os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        os.close(fd)
        db = directory / "job.sqlite3"
        con = sqlite3.connect(db)
        try:
            con.executescript("""
                PRAGMA journal_mode=WAL;
                PRAGMA synchronous=FULL;
                CREATE TABLE job (id TEXT PRIMARY KEY, spec TEXT NOT NULL,
                    state TEXT NOT NULL, desired_state TEXT NOT NULL,
                    created_at TEXT NOT NULL, updated_at TEXT NOT NULL);
                CREATE TABLE events (id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL, kind TEXT NOT NULL, level TEXT NOT NULL,
                    stage TEXT, page INTEGER, message TEXT NOT NULL, data TEXT);
                CREATE TABLE checkpoints (key TEXT PRIMARY KEY, stage TEXT NOT NULL,
                    pages TEXT NOT NULL, artifacts TEXT NOT NULL, data TEXT, updated_at TEXT NOT NULL);
                CREATE TABLE attempts (id INTEGER PRIMARY KEY AUTOINCREMENT,
                    key TEXT NOT NULL, stage TEXT NOT NULL, pages TEXT NOT NULL,
                    state TEXT NOT NULL, data TEXT, created_at TEXT NOT NULL, updated_at TEXT NOT NULL);
                CREATE TABLE remote (singleton INTEGER PRIMARY KEY CHECK(singleton=1),
                    name TEXT NOT NULL, runtime_id TEXT, data TEXT);
            """)
            now = _now()
            con.execute(
                "INSERT INTO job VALUES (?, ?, ?, ?, ?, ?)",
                (job_id, _json(spec), "PENDING", "RUNNING", now, now),
            )
            con.commit()
        finally:
            con.close()
        store = cls(directory)
        store.event("created", "Job created")
        initializing.unlink()
        return store

    @classmethod
    def remote_owners(cls, jobs_root: Path, *, exclude: Path):
        """Persisted ownership survives the loss of the worker's resource lease."""
        owners = []
        for directory in Path(jobs_root).iterdir():
            if directory == exclude or not directory.is_dir():
                continue
            marker = directory / ".initializing"
            if marker.is_symlink():
                raise JobStoreError("Invalid initialization marker")
            if marker.exists() or not (directory / "job.sqlite3").exists():
                continue  # Creation cannot allocate a runtime before returning.
            try:
                remote = cls.open(directory).remote()
            except sqlite3.Error as error:
                raise JobStoreError(
                    "Cannot establish persisted runtime ownership"
                ) from error
            if remote is not None:
                owners.append(
                    {"job_id": directory.name, "runtime_name": remote["name"]}
                )
        return owners

    @classmethod
    def open(cls, job_dir: Path):
        return cls(job_dir)

    @contextlib.contextmanager
    def _connect(self):
        if not _regular(self._db):
            raise JobStoreError("invalid job database")
        con = sqlite3.connect(self._db, timeout=30)
        con.row_factory = sqlite3.Row
        try:
            con.execute("PRAGMA busy_timeout=30000")
            con.execute("PRAGMA synchronous=FULL")
            yield con
            con.commit()
        except BaseException:
            con.rollback()
            raise
        finally:
            con.close()

    def spec(self):
        with self._connect() as con:
            return json.loads(con.execute("SELECT spec FROM job").fetchone()[0])

    def _adopt_baseline_recipe(self, expected_spec, fingerprint, checkpoints):
        """Commit an explicit baseline repair; caller holds claim and verifies bytes.

        Recheck mutable database eligibility in the same transaction as the
        conditional spec update. Never rewrite checkpoints or extraction history.
        """
        previous = expected_spec["recipe_fingerprint"]
        if fingerprint == previous:
            raise JobStoreError("Job already uses the current recipe")
        spec = dict(expected_spec)
        spec["baseline_recipe_fingerprint"] = spec.get(
            "baseline_recipe_fingerprint", previous
        )
        spec["recipe_fingerprint"] = fingerprint
        with self._connect() as con:
            con.execute("BEGIN IMMEDIATE")
            row = con.execute("SELECT spec,state,desired_state FROM job").fetchone()
            if json.loads(row["spec"]) != expected_spec:
                raise JobStoreError("Frozen job specification changed during repair")
            if row["state"] not in {"PAUSED", "BLOCKED", "FAILED", "INCOMPLETE"} or row[
                "desired_state"
            ] not in {"RUNNING", "PAUSED"}:
                raise JobStoreError(
                    "Baseline repair requires an inactive nonterminal job"
                )
            if con.execute("SELECT 1 FROM remote").fetchone() is not None:
                raise JobStoreError("Baseline repair forbids owned runtimes")
            if (
                con.execute(
                    "SELECT 1 FROM attempts WHERE state='RUNNING' "
                    "OR stage NOT IN ('allocation','extract','extract_stream')"
                ).fetchone()
                is not None
            ):
                raise JobStoreError(
                    "Baseline repair forbids active or downstream attempts"
                )
            for event in con.execute("SELECT kind,data FROM events"):
                if event["kind"] in {"artifacts_discarded", "publication_ready"} or (
                    event["kind"] == "state"
                    and (json.loads(event["data"]) if event["data"] else {}).get(
                        "state"
                    )
                    == "REPAIRING"
                ):
                    raise JobStoreError(
                        "Publication or discarded intermediates forbid baseline repair"
                    )
            saved = []
            for checkpoint in con.execute("SELECT * FROM checkpoints ORDER BY key"):
                checkpoint = dict(checkpoint)
                for field in ("pages", "artifacts", "data"):
                    checkpoint[field] = (
                        json.loads(checkpoint[field])
                        if checkpoint[field] is not None
                        else None
                    )
                saved.append(checkpoint)
            pages, size = expected_spec["pages"], expected_spec["chunk_size"]
            chunks = [pages[i : i + size] for i in range(0, len(pages), size)]
            if (
                not chunks
                or saved != checkpoints
                or len(saved) != len(chunks)
                or any(
                    checkpoint["key"] != f"baseline_{index:04d}"
                    or checkpoint["stage"] != "baseline"
                    or checkpoint["pages"] != chunk
                    or not checkpoint["artifacts"]
                    for index, (checkpoint, chunk) in enumerate(
                        zip(saved, chunks, strict=True)
                    )
                )
            ):
                raise JobStoreError(
                    "Baseline repair requires only complete verified baseline checkpoints"
                )
            cur = con.execute(
                "UPDATE job SET spec=?,updated_at=? WHERE spec=?",
                (_json(spec), _now(), row["spec"]),
            )
            if cur.rowcount != 1:
                raise JobStoreError("Frozen job specification changed during repair")
            self._event(
                con,
                "baseline_recipe_repaired",
                "Explicit offline recipe adoption; original baseline extraction retained; resume separately",
                data={
                    "previous_recipe_fingerprint": previous,
                    "current_recipe_fingerprint": fingerprint,
                    "baseline_recipe_fingerprint": spec["baseline_recipe_fingerprint"],
                    "baseline_pages": len(pages),
                    "baseline_checkpoints": len(checkpoints),
                },
            )
        self.sync_log()

    def status(self):
        with self._connect() as con:
            row = dict(
                con.execute(
                    "SELECT id,state,desired_state,created_at,updated_at FROM job"
                ).fetchone()
            )
        return row

    @staticmethod
    def _event(con, kind, message, level="INFO", stage=None, page=None, data=None):
        message = " ".join(str(message).splitlines())
        cur = con.execute(
            "INSERT INTO events(timestamp,kind,level,stage,page,message,data) VALUES (?,?,?,?,?,?,?)",
            (
                _now(),
                kind,
                level,
                stage,
                page,
                message,
                _json(data) if data is not None else None,
            ),
        )
        return cur.lastrowid

    def event(
        self,
        kind,
        message,
        *,
        level="INFO",
        stage=None,
        page=None,
        data=None,
        active_only=False,
        unless_terminal=False,
    ):
        with self._connect() as con:
            result = None
            if active_only or unless_terminal:
                con.execute("BEGIN IMMEDIATE")
                state = con.execute("SELECT state FROM job").fetchone()[0]
            else:
                state = None
            suppressed = {"COMPLETE", "COMPLETE_WITH_WARNINGS", "CANCELLED"}
            if active_only:
                suppressed.update({"PAUSED", "BLOCKED", "FAILED", "INCOMPLETE"})
            if state not in suppressed:
                result = self._event(con, kind, message, level, stage, page, data)
        self.sync_log()
        return result

    def set_state(self, state, message, **data):
        with self._connect() as con:
            con.execute("UPDATE job SET state=?,updated_at=?", (state, _now()))
            self._event(con, "state", message, data={"state": state, **data})
        self.sync_log()

    def request(self, action):
        desired = {"pause": "PAUSED", "resume": "RUNNING", "cancel": "CANCELLED"}
        if action not in desired:
            raise ValueError("action must be pause, resume or cancel")
        with self._connect() as con:
            con.execute("BEGIN IMMEDIATE")
            state = con.execute("SELECT state FROM job").fetchone()[0]
            if state not in {"COMPLETE", "COMPLETE_WITH_WARNINGS", "CANCELLED"}:
                con.execute(
                    "UPDATE job SET desired_state=?,updated_at=?",
                    (desired[action], _now()),
                )
                self._event(
                    con,
                    "request",
                    f"Requested {action}",
                    data={"desired_state": desired[action]},
                )
        self.sync_log()
        return self.status()

    def events(self, after=0, limit=50, kind=None, page=None):
        if limit < 1:
            raise ValueError("limit must be positive")
        sql = "SELECT * FROM events WHERE id>?"
        args = [after]
        if kind is not None:
            sql += " AND kind=?"
            args.append(kind)
        if page is not None:
            sql += " AND page=?"
            args.append(page)
        sql += " ORDER BY id LIMIT ?"
        args.append(min(limit, 200))
        with self._connect() as con:
            rows = [dict(row) for row in con.execute(sql, args)]
        for row in rows:
            row["data"] = json.loads(row["data"]) if row["data"] is not None else None
        return rows

    def sync_log(self):
        output = Path(self.spec()["output"])
        if any(p.is_symlink() for p in (output, *output.parents)):
            raise JobStoreError("symlinked output path")
        path = output / "job.log"
        try:
            fd = os.open(path, os.O_RDWR | os.O_NOFOLLOW)
        except OSError as exc:
            raise JobStoreError("invalid job log") from exc
        with os.fdopen(fd, "r+b") as log:
            fcntl.flock(log, fcntl.LOCK_EX)
            if not _regular(path):
                raise JobStoreError("invalid job log")
            content = log.read()
            end = content.rfind(b"\n") + 1
            if end != len(content):
                log.truncate(end)
            ids = []
            for line in content[:end].splitlines():
                match = re.match(rb"^\S+ event=(\d+) ", line)
                if not match:
                    raise JobStoreError("invalid job log line")
                ids.append(int(match.group(1)))
            # A valid log is an ordered prefix. Refuse corruption rather than reorder.
            with self._connect() as con:
                rows = [
                    dict(row) for row in con.execute("SELECT * FROM events ORDER BY id")
                ]
            expected = [row["id"] for row in rows]
            if ids != expected[: len(ids)]:
                raise JobStoreError("job log is not an event prefix")
            log.seek(end)
            for row in rows[len(ids) :]:
                stage = str(row["stage"] or "-").replace("\n", " ").replace("\r", " ")
                page = row["page"] if row["page"] is not None else "-"
                level = str(row["level"]).replace("\n", " ").replace("\r", " ")
                line = f"{row['timestamp']} event={row['id']} {level} stage={stage} page={page} {row['message']}\n"
                log.write(line.encode("utf-8"))
            log.flush()
            os.fsync(log.fileno())

    @contextlib.contextmanager
    def claim(self):
        fd = os.open(self._lock, os.O_RDWR | os.O_NOFOLLOW)
        try:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise OwnedError("job is already owned by another worker") from exc
            yield self
        finally:
            os.close(fd)

    def _artifact(self, path):
        path = Path(path)
        root = self.directory.absolute()
        path = path.absolute() if path.is_absolute() else root / path
        try:
            relative = path.relative_to(root)
            if any(p.is_symlink() for p in (root, *root.parents)):
                raise ValueError
            if not relative.parts or ".." in relative.parts:
                raise ValueError
            if relative.parts[0] in {
                "job.sqlite3",
                "job.sqlite3-wal",
                "job.sqlite3-shm",
                ".lock",
                "job.log",
            }:
                raise ValueError
            current = root
            for part in relative.parts:
                current = current / part
                if current.is_symlink():
                    raise ValueError
            if not _regular(path):
                raise ValueError
            digest = hashlib.sha256()
            size = 0
            with path.open("rb") as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(block)
                    size += len(block)
            return {
                "path": relative.as_posix(),
                "sha256": digest.hexdigest(),
                "size": size,
            }
        except (OSError, ValueError) as exc:
            raise CheckpointError(f"invalid checkpoint artifact: {path}") from exc

    def checkpoint(self, key, stage, pages, artifacts, data=None):
        records = [self._artifact(path) for path in artifacts]
        previous = self.get_checkpoint(key)
        if previous is not None:
            wanted = {
                "stage": stage,
                "pages": pages,
                "artifacts": records,
                "data": data,
            }
            if any(previous[field] != value for field, value in wanted.items()):
                raise CheckpointError("completed checkpoint cannot be replaced")
            return previous
        # The remote ACK may discard its copy: flush owned artifact data/names
        # before the FULL-synchronous SQLite commit acknowledges this checkpoint.
        directories = {self.directory}
        for record in records:
            path = self.directory / record["path"]
            with path.open("rb") as stream:
                os.fsync(stream.fileno())
            parent = path.parent
            while parent.is_relative_to(self.directory):
                directories.add(parent)
                if parent == self.directory:
                    break
                parent = parent.parent
        for directory in sorted(
            directories, key=lambda path: len(path.parts), reverse=True
        ):
            descriptor = os.open(directory, os.O_RDONLY | os.O_NOFOLLOW)
            try:
                os.fsync(descriptor)
            finally:
                os.close(descriptor)
        now = _now()
        with self._connect() as con:
            con.execute(
                "INSERT INTO checkpoints VALUES (?,?,?,?,?,?)",
                (
                    key,
                    stage,
                    _json(pages),
                    _json(records),
                    _json(data) if data is not None else None,
                    now,
                ),
            )
            self._event(
                con,
                "checkpoint",
                f"Checkpoint {key}",
                stage=stage,
                data={"key": key, "artifacts": records},
            )
        self.sync_log()
        return self.get_checkpoint(key)

    def get_checkpoint(self, key, verify=True):
        with self._connect() as con:
            row = con.execute(
                "SELECT * FROM checkpoints WHERE key=?", (key,)
            ).fetchone()
        if row is None:
            return None
        result = dict(row)
        for field in ("pages", "artifacts", "data"):
            result[field] = (
                json.loads(result[field]) if result[field] is not None else None
            )
        if verify:
            for artifact in result["artifacts"]:
                if self._artifact(artifact["path"]) != artifact:
                    raise CheckpointError(
                        f"checkpoint artifact changed: {artifact['path']}"
                    )
        return result

    def start_attempt(self, key, stage, pages, data=None):
        now = _now()
        with self._connect() as con:
            cur = con.execute(
                "INSERT INTO attempts(key,stage,pages,state,data,created_at,updated_at) VALUES (?,?,?,?,?,?,?)",
                (
                    key,
                    stage,
                    _json(pages),
                    "RUNNING",
                    _json(data) if data is not None else None,
                    now,
                    now,
                ),
            )
            result = cur.lastrowid
            self._event(
                con,
                "attempt_started",
                f"Attempt {result} started",
                stage=stage,
                data={"attempt_id": result, "key": key},
            )
        self.sync_log()
        return result

    def finish_attempt(self, attempt_id, state, data=None):
        with self._connect() as con:
            cur = con.execute(
                "UPDATE attempts SET state=?,data=?,updated_at=? WHERE id=? AND state='RUNNING'",
                (state, _json(data) if data is not None else None, _now(), attempt_id),
            )
            if cur.rowcount != 1:
                raise JobStoreError("attempt is not running")
            self._event(
                con,
                "attempt_finished",
                f"Attempt {attempt_id}: {state}",
                data={"attempt_id": attempt_id, "state": state},
            )
        self.sync_log()

    def resolve_attempt(self, attempt_id, *, state="RECOVERED"):
        """Resolve saved completion or definitive admission refusal, never a retry."""
        if state not in {"RECOVERED", "LIMITED"}:
            raise ValueError("Invalid recovered attempt state")
        with self._connect() as con:
            row = con.execute(
                "SELECT stage,state FROM attempts WHERE id=?", (attempt_id,)
            ).fetchone()
            if (
                row is None
                or row["stage"] != "sol"
                or row["state"] not in {"UNKNOWN", "FAILED", state}
            ):
                raise JobStoreError("Only failed/unknown Sol attempts can be recovered")
            if row["state"] != state:
                con.execute(
                    "UPDATE attempts SET state=?,updated_at=? WHERE id=?",
                    (state, _now(), attempt_id),
                )
                self._event(
                    con,
                    "attempt_resolved",
                    f"Attempt {attempt_id}: {state.lower()} from saved evidence",
                    data={"attempt_id": attempt_id, "state": state},
                )
        self.sync_log()

    def attempts_in_state(self, state):
        with self._connect() as con:
            rows = [
                dict(row)
                for row in con.execute(
                    "SELECT * FROM attempts WHERE state=? ORDER BY id", (state,)
                )
            ]
        for row in rows:
            row["pages"] = json.loads(row["pages"])
            row["data"] = json.loads(row["data"]) if row["data"] is not None else None
        return rows

    def interrupted_attempts(self, stage="sol"):
        rows = [
            row for row in self.attempts_in_state("UNKNOWN") if row["stage"] == stage
        ]
        return rows

    def recover_inflight(self):
        with self._connect() as con:
            rows = [
                dict(row)
                for row in con.execute(
                    "SELECT * FROM attempts WHERE state='RUNNING' ORDER BY id"
                )
            ]
            for row in rows:
                con.execute(
                    "UPDATE attempts SET state='UNKNOWN',updated_at=? WHERE id=?",
                    (_now(), row["id"]),
                )
                self._event(
                    con,
                    "attempt_unknown",
                    f"Attempt {row['id']} outcome unknown",
                    stage=row["stage"],
                    data={"attempt_id": row["id"]},
                )
                row["state"] = "UNKNOWN"
                row["pages"] = json.loads(row["pages"])
                row["data"] = (
                    json.loads(row["data"]) if row["data"] is not None else None
                )
        self.sync_log()
        return rows

    def set_remote(self, name, runtime_id=None, data=None):
        with self._connect() as con:
            con.execute(
                "INSERT OR REPLACE INTO remote VALUES (1,?,?,?)",
                (name, runtime_id, _json(data) if data is not None else None),
            )
            self._event(
                con,
                "remote",
                "Remote ownership recorded",
                data={"name": name, "runtime_id": runtime_id},
            )
        self.sync_log()

    def remote(self):
        with self._connect() as con:
            row = con.execute(
                "SELECT name,runtime_id,data FROM remote WHERE singleton=1"
            ).fetchone()
        if row is None:
            return None
        result = dict(row)
        result["data"] = (
            json.loads(result["data"]) if result["data"] is not None else None
        )
        return result

    def clear_remote(self):
        with self._connect() as con:
            con.execute("DELETE FROM remote")
            self._event(con, "remote_cleared", "Remote ownership cleared")
        self.sync_log()

    def summary(self):
        result = self.status()
        with self._connect() as con:
            result["checkpoints"] = con.execute(
                "SELECT COUNT(*) FROM checkpoints"
            ).fetchone()[0]
            result["running_attempts"] = con.execute(
                "SELECT COUNT(*) FROM attempts WHERE state='RUNNING'"
            ).fetchone()[0]
            result["unknown_attempts"] = con.execute(
                "SELECT COUNT(*) FROM attempts WHERE state='UNKNOWN'"
            ).fetchone()[0]
            result["intermediates_discarded"] = bool(
                con.execute(
                    "SELECT EXISTS(SELECT 1 FROM events WHERE kind='artifacts_discarded')"
                ).fetchone()[0]
            )
            stages = {}
            for row in con.execute("SELECT stage,pages FROM checkpoints"):
                stages[row["stage"]] = stages.get(row["stage"], 0) + len(
                    json.loads(row["pages"])
                )
        result["progress"] = {
            "requested_pages": len(self.spec().get("pages", [])),
            "baseline_pages_checkpointed": stages.get("baseline", 0),
            "optional_units_checkpointed": stages.get("sol", 0),
            "rendered_pages": stages.get("render", 0),
            "published_pages": stages.get("published", 0),
        }
        result["owned_runtime"] = self.remote()
        return result
