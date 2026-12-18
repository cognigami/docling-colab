"""Prepare whole-page inputs and assemble automatic reading copies.

The historical explicitly approved assembly API remains available separately.

No inference, authentication, fetching, PDF mutation, or final-project publication.
The caller explicitly associates baseline Markdown with the PDF; hashes detect
stale inputs, not the historical origin or accuracy of that Markdown.
"""

import argparse
import hashlib
import html
import io
import json
import math
import os
import re
import string
import tempfile
from pathlib import Path
from urllib.parse import urlsplit
from zipfile import ZIP_DEFLATED, ZipFile

from PIL import Image

from scripts.collect_extraction import markdown_text
from scripts.extract_document import inspect_source, publish_text, validate_slug

ASSOCIATION = "Baseline associated with source explicitly by caller; origin not proven."
MARKER = re.compile(r"<!-- Source page ([0-9]+) -->")
HASH = re.compile(r"[0-9a-f]{64}")


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _regular(path: Path) -> Path:
    """Reject symlinks in every component, including directory ancestors."""
    path = path.absolute()
    if any(part.is_symlink() for part in (path, *path.parents)):
        raise ValueError(f"Symlink input/path is forbidden: {path}")
    if not path.is_file():
        raise ValueError(f"Expected a regular file: {path}")
    return path.resolve()


def _new_target(path: Path) -> Path:
    path = path.absolute()
    if path.exists() or path.is_symlink():
        raise FileExistsError(f"Never overwrite existing output: {path}")
    if any(part.is_symlink() for part in path.parents):
        raise ValueError("Output ancestors must not be symlinks")
    if not path.parent.is_dir():
        raise ValueError("Output parent must already exist")
    return path


def _keys(value, required: set[str], optional: set[str] | None = None) -> None:
    if (
        not isinstance(value, dict)
        or not required <= value.keys()
        or value.keys() - required - (optional or set())
    ):
        raise ValueError("Unexpected or missing JSON keys")


def _pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def _json(data: bytes):
    def invalid_constant(value):
        raise ValueError(f"Non-JSON numeric constant: {value}")

    return json.loads(
        data.decode("utf-8"), object_pairs_hook=_pairs, parse_constant=invalid_constant
    )


def _digest(value) -> str:
    if not isinstance(value, str) or not HASH.fullmatch(value):
        raise ValueError("Expected a lowercase SHA256 digest")
    return value


def _page(value) -> int:
    if type(value) is not int or not 1 <= value <= 9999:
        raise ValueError("Page number must be an integer in 1..9999")
    return value


def _draft(data: bytes, number: int) -> str:
    text = markdown_text(data, f"page_{number:04d}.md", allow_blank=True)
    markers = list(MARKER.finditer(text))
    # Per-page extractor files normally have no marker. A wrapper is accepted
    # only when it unambiguously names this exact source page.
    if "<!-- Source page" in MARKER.sub("", text) or (
        markers and (len(markers) != 1 or int(markers[0][1]) != number)
    ):
        raise ValueError("Invalid baseline source-page markers")
    return MARKER.sub("", text)


def native_uris(text: str) -> list[str]:
    """Deterministic HTTP(S) URLs present in baseline text, never guessed/fetched.

    Recognizes ordinary Markdown destinations/autolinks and bare URLs. Balanced
    parentheses belong to a URI; unmatched closing Markdown delimiters do not.
    This does not assert that a baseline URL was verified against PDF annotations.
    """
    found = []
    punctuation = r"!\"#$%&'()*+,-./:;<=>?@[\]^_`{|}~"
    # Look for starts, not whole greedy matches: a URL-valued link label must
    # not consume `](destination)` and hide the actual destination afterward.
    for match in re.finditer(r"https?://", text, flags=re.IGNORECASE):
        end, characters, opened = match.end(), list(match[0]), []
        while end < len(text):
            char = text[end]
            if char.isspace() or char in '<>"`':
                break
            if char == "\\" and end + 1 < len(text) and text[end + 1] in punctuation:
                characters.append(text[end + 1])
                end += 2
                continue
            if char in "([":
                opened.append(char)
            elif char in ")]":
                if not opened or opened[-1] != {")": "(", "]": "["}[char]:
                    break
                opened.pop()
            characters.append(char)
            end += 1
        uri = "".join(characters)
        parsed = urlsplit(uri)
        if (
            not parsed.netloc
            or parsed.scheme not in ("http", "https")
            or any(ord(char) < 32 or char in '\\<>"' for char in uri)
        ):
            raise ValueError("Unsupported or unsafe baseline HTTP(S) URI")
        if uri not in found:
            found.append(uri)
    return found


def _unchanged(snapshots: dict[Path, bytes]) -> None:
    for path, data in snapshots.items():
        if _regular(path).read_bytes() != data:
            raise ValueError(f"Input changed during review operation: {path}")


def prepare(
    source: Path,
    base_projects: list[Path],
    output: Path,
    pages: str,
    expected_source_sha256: str,
) -> Path:
    """Return NEW_DIR/inputs.json for 1..5 whole PDF pages, rendered at 144 DPI.

    All baselines are selected and validated before rendering or writing. Copied
    base pages retain their exact bytes; drafts remove only a source-page marker.
    The complete inputs manifest is published last. Failed publication removes
    only files/directories created by this call, never an existing destination.
    """
    import pypdfium2

    output = _new_target(output)
    source = _regular(source)
    source_bytes = source.read_bytes()
    digest = sha256(source_bytes)
    if digest != _digest(expected_source_sha256):
        raise ValueError("Source hash does not match expected_source_sha256")
    if not source_bytes.startswith(b"%PDF-"):
        raise ValueError("Whole-page review supports PDF sources only")
    plan = inspect_source(source, pages)
    numbers = [_page(page.number) for page in plan.pages]
    if not 1 <= len(numbers) <= 5:
        raise ValueError("Whole-page review requires 1..5 selected pages")
    if not base_projects:
        raise ValueError("At least one explicitly associated baseline is required")
    roots = []
    for project in base_projects:
        project = project.absolute()
        if any(part.is_symlink() for part in (project, *project.parents)):
            raise ValueError("Baseline projects must not use symlinks")
        if not project.is_dir():
            raise ValueError("Baseline project must be a directory")
        roots.append(project.resolve())
    if len(set(roots)) != len(roots):
        raise ValueError("Duplicate baseline projects")
    snapshots = {source: source_bytes}
    selected = []
    for number in numbers:
        candidates = []
        for root in roots:
            directory = root / "pages"
            if directory.is_symlink():
                raise ValueError("Baseline pages directory must not be a symlink")
            candidate = directory / f"page_{number:04d}.md"
            if candidate.exists() or candidate.is_symlink():
                candidate = _regular(candidate)
                if not candidate.is_relative_to(root):
                    raise ValueError("Baseline page must be contained in its project")
                candidates.append(candidate)
        if len(candidates) != 1:
            raise ValueError(f"Page {number} requires exactly one baseline page")
        path = candidates[0]
        data = path.read_bytes()
        draft = _draft(data, number)
        uris = native_uris(draft)
        snapshots[path] = data
        selected.append((number, path, data, draft, uris))
    _unchanged(snapshots)

    # Staging is exclusively owned and lives under the output parent, not /tmp.
    with tempfile.TemporaryDirectory(prefix=".review-", dir=output.parent) as temporary:
        staging = Path(temporary)
        for directory in ("crops", "drafts", "base_pages"):
            (staging / directory).mkdir()
        regions, bases = [], []
        pdf = pypdfium2.PdfDocument(source_bytes)
        try:
            for number, path, data, draft, uris in selected:
                name = f"page{number:04d}"
                image_name = f"crops/{name}.png"
                draft_name = f"drafts/{name}.txt"
                base_name = f"base_pages/page_{number:04d}.md"
                page = pdf[number - 1]
                try:
                    bitmap = page.render(scale=2)
                    try:
                        image = bitmap.to_pil()
                        try:
                            with (staging / image_name).open("xb") as stream:
                                image.save(stream, format="PNG")
                            size = list(image.size)
                        finally:
                            image.close()
                    finally:
                        bitmap.close()
                finally:
                    page.close()
                publish_text(staging / draft_name, draft)
                with (staging / base_name).open("xb") as stream:
                    stream.write(data)
                regions.append(
                    {
                        "id": name,
                        "page": number,
                        "image": image_name,
                        "draft": draft_name,
                        "image_sha256": sha256((staging / image_name).read_bytes()),
                        "draft_sha256": sha256((staging / draft_name).read_bytes()),
                        "size": size,
                    }
                )
                bases.append(
                    {
                        "page": number,
                        "path": base_name,
                        "original_path": str(path),
                        "sha256": sha256(data),
                        "native_uris": uris,
                    }
                )
        finally:
            pdf.close()
        manifest = {
            "source": {"path": str(source), "sha256": digest},
            "source_sha256": digest,
            "render_scale": 2,
            "association": ASSOCIATION,
            "base_pages": bases,
            "regions": regions,
        }
        publish_text(staging / "inputs.json", json.dumps(manifest, indent=2) + "\n")
        _unchanged(snapshots)
        created_dirs, published = [], []
        try:
            # mkdir is exclusive: even an existing empty directory is a collision.
            output.mkdir()
            created_dirs.append(output)
            for directory in ("crops", "drafts", "base_pages"):
                target = output / directory
                target.mkdir()
                created_dirs.append(target)
                for path in sorted((staging / directory).iterdir()):
                    destination = target / path.name
                    os.link(path, destination)
                    published.append(destination)
            os.link(staging / "inputs.json", output / "inputs.json")
            published.append(output / "inputs.json")
        except BaseException:
            for path in reversed(published):
                path.unlink()
            for directory in reversed(created_dirs):
                directory.rmdir()
            raise
    return output / "inputs.json"


def _read_bound(root: Path, name, expected: str, snapshots: dict) -> bytes:
    if not isinstance(name, str):
        raise TypeError("Input path must be a string")
    path = _regular(root / name)
    if not path.is_relative_to(root) or str(path.relative_to(root)) != name:
        raise ValueError("Input path must be a canonical contained relative path")
    data = path.read_bytes()
    if sha256(data) != _digest(expected):
        raise ValueError("Review input hash mismatch")
    snapshots[path] = data
    return data


def _text(value) -> str:
    if not isinstance(value, str) or any(
        ord(char) < 32 and char not in "\n\r\t" for char in value
    ):
        raise ValueError("Expected plain text without control characters")
    return value


def _literal(text: str) -> str:
    """Escape literal text, never model HTML, Markdown images, links or lists.

    Escape original backslashes too: source punctuation, repeated list numbering
    and unusual grammar render unchanged. Hard breaks retain source line breaks;
    leading whitespace is entity-encoded so it cannot create a Markdown block.
    This is a literal transcription, not a reconstruction of PDF typography.
    """
    lines = []
    for line in text.replace("\r\n", "\n").replace("\r", "\n").split("\n"):
        leading = len(line) - len(line.lstrip(" \t"))
        escaped = "".join(f"&#{ord(char)};" for char in line[:leading])
        for char in line[leading:]:
            if char in "&<>":
                escaped += html.escape(char, quote=False)
            elif char in string.punctuation:
                escaped += "\\" + char
            else:
                escaped += char
        lines.append(escaped)
    return "  \n".join(lines)


def _page_markdown(number, transcription, relationships, uncertain, uris, prefix):
    sections = [
        f"## Source page {number}",
        f"![Original source page {number}]({prefix}assets/page_{number:04d}.png)",
        "### Reviewed transcription\n\n" + _literal(transcription),
        "### Reviewed visual notes (model-generated)\n\n"
        + _literal("\n\n".join(relationships)),
        "### Uncertainties\n\n" + _literal("\n\n".join(uncertain)),
    ]
    if uris:
        sections.append(
            "### Source links\n\n"
            + "\n".join(
                f"- [Source link {index}](<{uri}>)" for index, uri in enumerate(uris, 1)
            )
        )
    return "\n\n".join(sections) + "\n"


def _validate_prepared(inputs: dict, manifest: Path, snapshots: dict):
    """Shared immutable PDF/cache validation for automatic and legacy assembly."""
    _keys(
        inputs,
        {
            "source",
            "source_sha256",
            "render_scale",
            "association",
            "base_pages",
            "regions",
        },
    )
    _keys(inputs["source"], {"path", "sha256"})
    source_digest = _digest(inputs["source"]["sha256"])
    if (
        inputs["source_sha256"] != source_digest
        or type(inputs["render_scale"]) is not int
        or inputs["render_scale"] != 2
        or inputs["association"] != ASSOCIATION
    ):
        raise ValueError("Unsupported whole-page review manifest")
    source_path = inputs["source"]["path"]
    if not isinstance(source_path, str) or not Path(source_path).is_absolute():
        raise ValueError("Source path must be absolute")
    source = _regular(Path(source_path))
    source_data = source.read_bytes()
    if sha256(source_data) != source_digest or not source_data.startswith(b"%PDF-"):
        raise ValueError("Current source does not match the prepared PDF")
    snapshots[source] = source_data
    regions, bases = inputs["regions"], inputs["base_pages"]
    if (
        not isinstance(regions, list)
        or not 1 <= len(regions) <= 5
        or not isinstance(bases, list)
        or len(bases) != len(regions)
    ):
        raise ValueError("Expected 1..5 whole-page regions with baselines")
    prepared, numbers = {}, []
    for region, base in zip(regions, bases, strict=True):
        _keys(
            region,
            {"id", "page", "image", "draft", "image_sha256", "draft_sha256", "size"},
        )
        _keys(base, {"page", "path", "original_path", "sha256", "native_uris"})
        number = _page(region["page"])
        name = f"page{number:04d}"
        if (
            region["id"] != name
            or type(base["page"]) is not int
            or base["page"] != number
            or name in prepared
            or region["image"] != f"crops/{name}.png"
            or region["draft"] != f"drafts/{name}.txt"
            or base["path"] != f"base_pages/page_{number:04d}.md"
        ):
            raise ValueError("Mismatched or duplicate whole-page input")
        numbers.append(number)
        image_data = _read_bound(
            manifest.parent, region["image"], region["image_sha256"], snapshots
        )
        size = region["size"]
        if (
            not isinstance(size, list)
            or len(size) != 2
            or any(type(v) is not int or v <= 0 for v in size)
        ):
            raise ValueError("Invalid whole-page image size")
        with Image.open(io.BytesIO(image_data)) as image:
            if (
                image.format != "PNG"
                or list(image.size) != size
                or getattr(image, "n_frames", 1) != 1
            ):
                raise ValueError("Expected a single original full-page PNG")
            image.verify()
        with Image.open(io.BytesIO(image_data)) as image:
            image.load()
        base_data = _read_bound(
            manifest.parent, base["path"], base["sha256"], snapshots
        )
        original_path = base["original_path"]
        if not isinstance(original_path, str) or not Path(original_path).is_absolute():
            raise ValueError("Original baseline path must be absolute")
        draft = _draft(base_data, number)
        draft_data = _read_bound(
            manifest.parent, region["draft"], region["draft_sha256"], snapshots
        )
        if draft_data != draft.encode("utf-8") or base["native_uris"] != native_uris(
            draft
        ):
            raise ValueError("Draft or native URI list differs from cached baseline")
        prepared[name] = (number, image_data, base["native_uris"], draft)
    if numbers != sorted(numbers):
        raise ValueError("Pages must be in source order")
    plan = inspect_source(source, ",".join(str(number) for number in numbers))
    for information, region in zip(plan.pages, regions, strict=True):
        if list(information.render_pixels) != region["size"]:
            raise ValueError("PNG dimensions do not match the whole source page")
    return source_digest, prepared


def _publish_archive(files, archive, project, snapshots):
    _unchanged(snapshots)
    with tempfile.NamedTemporaryFile(
        prefix=".review-", dir=archive.parent
    ) as temporary:
        with ZipFile(temporary, "w", compression=ZIP_DEFLATED) as transfer:
            for name, data in files.items():
                transfer.writestr(f"{project}/{name}", data)
        temporary.flush()
        _unchanged(snapshots)
        os.link(temporary.name, archive)
    return archive


def assemble(
    manifest: Path,
    response: Path,
    approvals: Path,
    archive: Path,
    project: str,
) -> Path:
    """Exclusively publish a ZIP only after every selected page is approved.

    Approvals bind exact inputs.json and normalized response bytes plus the source
    digest. This is stale-input protection, not a signature/authentication system.
    Approval bytes and all inputs are snapshotted/rechecked during this operation;
    approvals cannot be hashed into their own referenced inputs without a cycle.
    """
    project = validate_slug(project)
    archive = _new_target(archive)
    snapshots = {}
    for path in (manifest, response, approvals):
        path = _regular(path)
        snapshots[path] = path.read_bytes()
    manifest, response, approvals = (
        _regular(path) for path in (manifest, response, approvals)
    )
    if len({manifest, response, approvals}) != 3:
        raise ValueError("Manifest, response and approvals must be distinct files")
    inputs = _json(snapshots[manifest])
    proposal = _json(snapshots[response])
    approval = _json(snapshots[approvals])
    source_digest, prepared = _validate_prepared(inputs, manifest, snapshots)
    _keys(approval, {"source_sha256", "inputs_sha256", "response_sha256", "pages"})
    if (
        approval["source_sha256"] != source_digest
        or approval["inputs_sha256"] != sha256(snapshots[manifest])
        or approval["response_sha256"] != sha256(snapshots[response])
    ):
        raise ValueError("Approval does not bind current source/inputs/response")
    _keys(proposal, {"regions"})

    def indexed(entries, required, optional=None):
        if not isinstance(entries, list):
            raise TypeError("Expected an explicit list for every selected page")
        result = {}
        for entry in entries:
            _keys(entry, required, optional)
            name = entry["id"]
            if not isinstance(name, str) or name not in prepared or name in result:
                raise ValueError("Unknown or duplicate page id")
            result[name] = entry
        if result.keys() != prepared.keys():
            raise ValueError(
                "Every selected page requires a response and explicit approval"
            )
        return result

    replies = indexed(
        proposal["regions"],
        {"id", "transcription", "corrections", "relationships", "uncertain"},
    )
    accepted = indexed(approval["pages"], {"id", "approved"}, {"transcription"})
    files, combined = {}, []
    for name, (number, image_data, uris, _) in prepared.items():
        reply, review = replies[name], accepted[name]
        if review["approved"] is not True:
            raise ValueError("Every selected whole page must be explicitly approved")
        transcription = _text(reply["transcription"])
        fields = [transcription]
        for key in ("corrections", "relationships", "uncertain"):
            if not isinstance(reply[key], list):
                raise TypeError("Response notes must be lists of strings")
            fields.extend(_text(value) for value in reply[key])
        if "transcription" in review:
            transcription = _text(review["transcription"])
            fields.append(transcription)
        if not transcription.strip():
            raise ValueError("Reviewed transcription must not be empty")
        if any(uri not in uris for text in fields for uri in native_uris(text)):
            raise ValueError(
                "Review introduced an HTTP(S) URI absent from the baseline"
            )
        arguments = (
            number,
            transcription,
            reply["relationships"],
            reply["uncertain"],
            uris,
        )
        files[f"pages/page_{number:04d}.md"] = _page_markdown(
            *arguments, prefix="../"
        ).encode("utf-8")
        body = _page_markdown(*arguments, prefix="").strip()
        combined.append(f"<!-- Source page {number} -->\n\n{body}")
        files[f"assets/page_{number:04d}.png"] = image_data
    files["document.md"] = ("\n\n".join(combined) + "\n").encode("utf-8")
    return _publish_archive(files, archive, project, snapshots)


def _selected_ids(value, known: dict, label: str) -> set[str]:
    if not isinstance(value, list) or any(not isinstance(name, str) for name in value):
        raise ValueError(f"{label} must be a list of known unique IDs")
    if len(value) != len(set(value)) or not set(value) <= known.keys():
        raise ValueError(f"{label} must contain only known unique IDs")
    return set(value)


class ModelProposalError(ValueError):
    """Bound optional model content was rejected, not its ownership/integrity."""

    def __init__(self, ids, reason):
        self.ids = tuple(ids)
        self.reason = reason
        super().__init__(reason)


PROPOSAL_REJECTED_MESSAGE = "Optional Sol proposal rejected; baseline Markdown and original source pixels retained."


def _parse_worker_proposal(data, covered, *, recover_wrapper=False):
    try:
        proposal = _json(data)
    except json.JSONDecodeError as error:
        if not recover_wrapper or len(covered) != 1 or error.pos != len(error.doc):
            raise
        # The only permitted repair closes a fully formed single-page record's
        # outer regions array/object. Strict parsing/schema validation still apply;
        # original saved bytes and the failed worker status are never rewritten.
        proposal = _json(data + b"]}")
    _keys(proposal, {"regions"})
    if not isinstance(proposal["regions"], list):
        raise ValueError("Worker proposal regions must be a list")  # noqa: TRY004 — external JSON schema validation.
    replies = {}
    for reply in proposal["regions"]:
        _keys(
            reply, {"id", "transcription", "corrections", "relationships", "uncertain"}
        )
        name = reply["id"]
        if not isinstance(name, str) or name not in covered or name in replies:
            raise ValueError("Raw JSON contains an unknown or duplicate region")
        if not _text(reply["transcription"]).strip():
            raise ValueError("Automatic transcription must not be empty")
        for key in ("corrections", "relationships", "uncertain"):
            if not isinstance(reply[key], list):
                raise ValueError("Automatic notes must be lists of strings")  # noqa: TRY004 — external JSON schema validation.
            for value in reply[key]:
                _text(value)
        replies[name] = reply
    if replies.keys() != covered.keys():
        raise ValueError("Raw JSON IDs do not match worker metadata")
    return replies


def _check_recovery_hashes(snapshots, recovery_hashes, required=()):
    if recovery_hashes is None:
        if required:
            raise ValueError(
                "Failed worker recovery requires verified checkpoint hashes"
            )
        return
    for path in required:
        if str(path) not in recovery_hashes:
            raise ValueError(
                "Recovery checkpoint does not cover failed worker artifacts"
            )
    for path, data in snapshots.items():
        if str(path) in recovery_hashes and sha256(data) != recovery_hashes[str(path)]:
            raise ValueError("Recovery checkpoint artifact hash mismatch")


def _result_proposals(directory, inputs, expected, snapshots, recovery_hashes=None):
    """Bind fixed worker artifacts; optional recovery trusts caller-verified checkpoints."""
    directory = directory.absolute()
    if not directory.is_dir() or any(
        path.is_symlink() for path in (directory, *directory.parents)
    ):
        raise ValueError("Worker result must be a non-symlink directory")
    data = {}
    for name in (
        "status.json",
        "request-metadata.json",
        "raw-response.json",
        "response.txt",
    ):
        path = _regular(directory / name)
        data[name] = path.read_bytes()
        snapshots[path] = data[name]
    status = _json(data["status.json"])
    recovering = isinstance(status, dict) and status.get("status") == "failed"
    _check_recovery_hashes(
        snapshots,
        recovery_hashes,
        tuple(_regular(directory / name) for name in data) if recovering else (),
    )
    if recovering:
        _keys(
            status,
            {"status", "reason", "stage", "requestCount", "error_name"},
            {"code", "location", "detail"},
        )
        if (
            status["reason"] != "worker_error"
            or status["stage"] != "validate_response"
            or type(status["requestCount"]) is not int
            or status["requestCount"] != 1
            or status["error_name"] != "SyntaxError"
        ):
            raise ValueError("Worker failure is not eligible for wrapper recovery")
    else:
        _keys(
            status,
            {
                "status",
                "format",
                "inputs_sha256",
                "response_sha256",
                "raw_response_sha256",
                "metadata_sha256",
                "modelRequests",
                "elapsed_ms",
            },
        )
        if (
            status["status"] != "complete"
            or status["format"] not in ("json", "markdown")
            or type(status["modelRequests"]) is not int
            or status["modelRequests"] != 1
            or type(status["elapsed_ms"]) not in (int, float)
            or not math.isfinite(status["elapsed_ms"])
            or status["elapsed_ms"] < 0
        ):
            raise ValueError("Result is not a complete bound worker run")
        for key, filename in (
            ("response_sha256", "response.txt"),
            ("raw_response_sha256", "raw-response.json"),
            ("metadata_sha256", "request-metadata.json"),
        ):
            if _digest(status[key]) != sha256(data[filename]):
                raise ValueError("Worker receipt artifact hash mismatch")
    metadata = _json(data["request-metadata.json"])
    _keys(
        metadata,
        {
            "inputsPath",
            "inputs_sha256",
            "sdkPath",
            "nodeVersion",
            "model",
            "format",
            "regions",
        },
        {"thinking", "systemPrompt", "formatPrompt", "maxTokensRequested", "timeoutMs"},
    )
    if (
        metadata["format"] not in ("json", "markdown")
        or (recovering and metadata["format"] != "json")
        or (not recovering and metadata["format"] != status["format"])
        or not isinstance(metadata["model"], str)
        or metadata["model"].count("/") != 1
    ):
        raise ValueError("Worker metadata must identify its requested format/model")
    provider, model = metadata["model"].split("/")
    if (
        not provider
        or not model
        or any(
            not isinstance(metadata[key], str) or not metadata[key]
            for key in ("sdkPath", "nodeVersion", "inputsPath")
        )
    ):
        raise ValueError("Worker binding metadata is incomplete")
    worker_path = Path(metadata["inputsPath"])
    if not worker_path.is_absolute():
        raise ValueError("Worker inputsPath must be absolute")
    worker_path = _regular(worker_path)
    worker_bytes = worker_path.read_bytes()
    snapshots[worker_path] = worker_bytes
    if _digest(metadata["inputs_sha256"]) != sha256(worker_bytes) or (
        not recovering and metadata["inputs_sha256"] != status["inputs_sha256"]
    ):
        raise ValueError("Worker input manifest receipt hash mismatch")
    worker_inputs = _json(worker_bytes)
    _keys(worker_inputs, set(inputs))
    for key in ("source", "source_sha256", "render_scale", "association"):
        if worker_inputs[key] != inputs[key]:
            raise ValueError("Worker input source does not match the current source")
    regions = metadata["regions"]
    supplied = worker_inputs["regions"]
    if (
        not isinstance(regions, list)
        or not isinstance(supplied, list)
        or not 1 <= len(regions) <= 5
        or len(regions) != len(supplied)
    ):
        raise ValueError("Worker must bind a nonempty exact input subset")
    canonical = {region["id"]: region for region in inputs["regions"]}
    covered = {}
    for record, original in zip(regions, supplied, strict=True):
        _keys(record, {"id", "image_sha256", "draft_sha256", "size"})
        _keys(original, set(inputs["regions"][0]))
        _page(original["page"])
        name = record["id"]
        if (
            not isinstance(name, str)
            or name not in expected
            or name in covered
            or original != canonical[name]
        ):
            raise ValueError(
                "Worker covered an unexpected, duplicate or mismatched region"
            )
        if any(record[key] != original[key] for key in record):
            raise ValueError("Worker metadata region does not match its input")
        if not isinstance(record["size"], list) or any(
            type(value) is not int for value in record["size"]
        ):
            raise ValueError("Worker size must contain exact integer dimensions")
        for key in ("image", "draft"):
            _read_bound(
                worker_path.parent, original[key], original[f"{key}_sha256"], snapshots
            )
        covered[name] = record
    raw = _json(data["raw-response.json"])
    if (
        not isinstance(raw, dict)
        or raw.get("toolCalls")
        or raw.get("tool_calls")
        or any(
            raw.get(key) != value
            for key, value in {
                "role": "assistant",
                "stopReason": "stop",
                "provider": provider,
                "model": model,
            }.items()
        )
    ):
        raise ValueError("Raw response is not the completed requested assistant model")
    content = raw.get("content")
    if not isinstance(content, list) or any(
        not isinstance(block, dict) or block.get("type") not in ("text", "thinking")
        for block in content
    ):
        raise ValueError("Raw response contains tool calls or unsupported content")
    texts = [block.get("text") for block in content if block["type"] == "text"]
    if any(not isinstance(text, str) for text in texts):
        raise ValueError("Raw assistant text blocks must contain strings")
    if "\n".join(texts).encode("utf-8") != data["response.txt"]:
        raise ValueError("Raw assistant text does not match response.txt")
    _check_recovery_hashes(snapshots, recovery_hashes)
    # Only content parsing occurs inside this downgrade boundary. Every receipt,
    # source, ownership, model identity and raw-text binding check above stays hard.
    try:
        if metadata["format"] == "markdown":
            if len(covered) != 1:
                raise ValueError("Markdown output requires exactly one covered page")
            text = _text(markdown_text(data["response.txt"], "response.txt"))
            if re.search(
                r"(?<!\\)(?:\\\\)*(?:!\[|<(?:img|image|svg|picture|object|embed)\b)",
                text,
                flags=re.IGNORECASE,
            ):
                raise ValueError("Model Markdown must not add active images")
            if "<!-- Source page" in text:
                raise ValueError("Model Markdown must not add host page markers")
            return {next(iter(covered)): {"markdown": text}}
        return _parse_worker_proposal(
            data["response.txt"], covered, recover_wrapper=recovering
        )
    except (ValueError, TypeError, KeyError) as error:
        raise ModelProposalError(
            covered, "Bound model proposal failed validation"
        ) from error


def _automatic_page(number, baseline, reply, uris, preserve, prefix):
    sections = [
        f"![Original source page {number}]({prefix}assets/page_{number:04d}.png)"
    ]
    if reply is None or preserve:
        if re.search(r"(?<!\\)!\[|(?<!\\)<img\b", baseline, flags=re.IGNORECASE):
            raise ValueError(
                "Baseline contains an image outside the controlled PNG contract"
            )
        sections.append(baseline)
    if reply is not None:
        sections.append(
            "Model-generated text and visual notes; completion does not guarantee fidelity."
        )
        if "markdown" in reply:
            sections.append(
                "### Automated content (model-generated)\n\n" + reply["markdown"]
            )
        else:
            if not preserve:
                sections.append(
                    "### Automated transcription (model-generated)\n\n"
                    + _literal(reply["transcription"])
                )
            sections.append(
                "### Automated visual notes (model-generated)\n\n"
                + _literal("\n\n".join(reply["relationships"]))
            )
            sections.append(
                "### Uncertainties (model-generated)\n\n"
                + _literal("\n\n".join(reply["uncertain"]))
            )
    if uris:
        sections.append(
            "### Source links\n\n"
            + "\n".join(
                f"- [Source link {index}](<{uri}>)" for index, uri in enumerate(uris, 1)
            )
        )
    return "\n\n".join(sections) + "\n"


def assemble_automatic(
    manifest: Path,
    result_dirs: list[Path],
    archive: Path,
    project: str,
    *,
    expected_review_ids: list[str],
    preserve_baseline_ids: list[str] | None = None,
    recovery_hashes: dict[str, str] | None = None,
) -> dict:
    """Finalize a reading-copy ZIP without an approval gate or extra model call.

    Missing optional results retain baseline Markdown plus pixels and produce
    sol_unavailable warnings. Receipt/source/raw binding failures stay hard.
    Well-bound but invalid model proposals retain baseline/pixels with explicit
    sol_proposal_rejected warnings, never promote rejected generated content.
    Markdown replies are opaque single-page content, not structured JSON notes.
    recovery_hashes is an explicit caller trust boundary: absolute artifact paths
    mapped to SHA256 values from VERIFIED JobStore checkpoints, not new worker
    claims. All four failed artifacts must be covered. Any supplied checkpoints
    for bound source/manifest/cache snapshots must also match. Only a normal-stop
    validate_response SyntaxError from one request can recover an EOF omission of
    the outer JSON ]}, in memory; original artifacts remain unchanged. Complete
    runs always require their normal digest receipts, even with recovery enabled.
    Return warnings as {page: int, code: str, message: str} log-ready events.
    """
    if recovery_hashes is not None:
        if not isinstance(recovery_hashes, dict):
            raise ValueError("recovery_hashes must be an absolute-path digest map")
        for path, digest in recovery_hashes.items():
            if (
                not isinstance(path, str)
                or not Path(path).is_absolute()
                or str(Path(path)) != path
                or ".." in Path(path).parts
            ):
                raise ValueError(
                    "Recovery checkpoint paths must be canonical absolute paths"
                )
            _digest(digest)
        recovery_hashes = dict(recovery_hashes)
    archive, project = _new_target(archive), validate_slug(project)
    manifest = _regular(manifest)
    snapshots = {manifest: manifest.read_bytes()}
    inputs = _json(snapshots[manifest])
    _, prepared = _validate_prepared(inputs, manifest, snapshots)
    expected = _selected_ids(expected_review_ids, prepared, "expected_review_ids")
    preserve = _selected_ids(
        [] if preserve_baseline_ids is None else preserve_baseline_ids,
        prepared,
        "preserve_baseline_ids",
    )
    if not isinstance(result_dirs, list):
        raise ValueError("result_dirs must be a list")  # noqa: TRY004 — preserve the validation API's ValueError contract.
    replies, rejected, covered = {}, set(), set()
    for directory in result_dirs:
        try:
            result = _result_proposals(
                directory, inputs, expected, snapshots, recovery_hashes
            )
            ids = set(result)
        except ModelProposalError as error:
            ids = set(error.ids)
            rejected.update(ids)
            result = {}
        if covered & ids:
            raise ValueError("Multiple worker results cover the same page")
        covered.update(ids)
        replies.update(result)
    files, combined, warnings = {}, [], []
    for name, (number, image_data, uris, baseline) in prepared.items():
        reply = replies.get(name)
        if reply is not None:
            fields = (
                [reply["markdown"]]
                if "markdown" in reply
                else [
                    reply["transcription"],
                    *reply["corrections"],
                    *reply["relationships"],
                    *reply["uncertain"],
                ]
            )
            try:
                # Markdown entities/escapes can produce active URL destinations;
                # check those too, without deriving semantic fields from prose.
                if "markdown" in reply:
                    fields.append(
                        re.sub(
                            r"\\([!\"#$%&'()*+,\-./:;<=>?@\[\]\\^_`{|}~])",
                            r"\1",
                            html.unescape(reply["markdown"]),
                        )
                    )
                invalid_uri = any(
                    uri not in uris for text in fields for uri in native_uris(text)
                )
            except ValueError:
                invalid_uri = True
            if invalid_uri:
                rejected.add(name)
                reply = None
        if name in rejected:
            warnings.append(
                {
                    "page": number,
                    "code": "sol_proposal_rejected",
                    "message": PROPOSAL_REJECTED_MESSAGE,
                }
            )
        elif name in expected and reply is None:
            warnings.append(
                {
                    "page": number,
                    "code": "sol_unavailable",
                    "message": "Optional Sol output unavailable; baseline Markdown and original source pixels retained.",
                }
            )
        if reply is not None and reply.get("uncertain"):
            warnings.append(
                {
                    "page": number,
                    "code": "source_uncertainty",
                    "message": "\n".join(reply["uncertain"]),
                }
            )
        arguments = (number, baseline, reply, uris, name in preserve)
        files[f"pages/page_{number:04d}.md"] = _automatic_page(
            *arguments, prefix="../"
        ).encode("utf-8")
        body = _automatic_page(*arguments, prefix="").strip()
        combined.append(f"<!-- Source page {number} -->\n\n{body}")
        files[f"assets/page_{number:04d}.png"] = image_data
    files["document.md"] = ("\n\n".join(combined) + "\n").encode("utf-8")
    _check_recovery_hashes(snapshots, recovery_hashes)
    _publish_archive(files, archive, project, snapshots)
    return {"archive": str(archive), "warnings": warnings}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="stage", required=True)
    preparation = commands.add_parser("prepare")
    preparation.add_argument("--source", type=Path, required=True)
    preparation.add_argument(
        "--base-project", type=Path, action="append", required=True
    )
    preparation.add_argument("--output", type=Path, required=True)
    preparation.add_argument("--pages", required=True)
    preparation.add_argument("--expected-source-sha256", required=True)
    assembly = commands.add_parser("assemble")
    for flag in ("manifest", "response", "approvals", "archive"):
        assembly.add_argument(f"--{flag}", type=Path, required=True)
    assembly.add_argument("--project", required=True)
    args = parser.parse_args(argv)
    try:
        if args.stage == "prepare":
            result = prepare(
                args.source,
                args.base_project,
                args.output,
                args.pages,
                args.expected_source_sha256,
            )
        else:
            result = assemble(
                args.manifest, args.response, args.approvals, args.archive, args.project
            )
    except (OSError, ValueError, TypeError, KeyError) as error:
        parser.exit(2, f"error: {error}\n")
    print(result)


if __name__ == "__main__":
    main()
