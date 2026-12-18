"""Self-contained Docling job on Colab T4, exporting combined/page Markdown."""

import contextlib
import json
import logging
import math
import os
import re
import shutil
import sys
import tempfile
import time
import traceback
from dataclasses import asdict, dataclass
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

MODEL_PRESET = "granite_docling_v2_2b"
MODEL_ID = "ibm-granite/granite-docling-v2-2b"
SUPPORTED_TASKS = {"ocr", "layout", "table", "picture", "detailed", "formula", "code"}
DEFAULT_LAYOUT = "layout_heron_default"
SUPPORTED_LAYOUTS = (DEFAULT_LAYOUT, "layout_egret_large")


@dataclass(frozen=True)
class PageInfo:
    number: int
    size_points: tuple[float, float]
    rotation: int | None
    native_text_chars: int | None
    render_pixels: tuple[int, int] | None


@dataclass(frozen=True)
class ExtractionPlan:
    kind: str
    page_count: int
    pages: tuple[PageInfo, ...]
    scale: float | None
    tasks: tuple[str, ...] | None
    image_dpi: tuple[float, float] | None = None
    image_orientation: int | None = None
    pipeline: str = "vlm"
    layout_preset: str | None = None

    @property
    def prompt(self) -> str | None:
        if self.pipeline == "standard":
            return None
        if self.tasks is None:
            return "<doclang>"
        return f"<doclang> [{', '.join(f'<{task}>' for task in self.tasks)}]"

    def report(self) -> dict:
        report = {**asdict(self), "prompt": self.prompt}
        if self.pipeline == "standard":
            report["stage_render_scales"] = {"layout": 1.0, "table": 2.0, "ocr": 3.0}
        return report


def validate_slug(value: str, label: str = "project") -> str:
    if not isinstance(value, str) or not re.fullmatch(
        r"[a-z0-9]+(?:_[a-z0-9]+)*", value
    ):
        raise ValueError(f"{label} must be a nonempty lowercase underscore name")
    return value


def default_project(source: Path) -> str:
    """Derive the default project from the original source filename."""
    return validate_slug(re.sub(r"[^a-z0-9]+", "_", source.stem.lower()).strip("_"))


def project_directory(output_root: Path, project: str) -> Path:
    validate_slug(project)
    for parent in (output_root, *output_root.parents):
        if (parent.exists() or parent.is_symlink()) and not parent.is_dir():
            raise FileExistsError(f"Output root has a non-directory ancestor: {parent}")
    output = output_root / project
    if output.is_symlink() or (output.exists() and not output.is_dir()):
        raise FileExistsError(f"Output is not a regular directory: {output}")
    return output


def check_new_output(output_root: Path, project: str, *, source: Path) -> Path:
    """Reject existing content before allocating a runtime or starting inference."""
    output = project_directory(output_root, project)
    for name in ("document.md", "pages", "assets"):
        target = output / name
        if target.exists() or target.is_symlink():
            raise FileExistsError(f"Existing content must not be overwritten: {target}")
    failure = output / "failure.log"
    if source.resolve() == failure.resolve():
        raise ValueError("Source cannot also be the output failure.log")
    if failure.is_symlink() or (failure.exists() and not failure.is_file()):
        raise FileExistsError(f"Failure-log path is not a regular file: {failure}")
    return output


def job_paths(
    source: Path, output_root: Path, project: str, diagnostics: bool = False
) -> tuple[Path, Path, Path]:
    output = check_new_output(output_root, project, source=source)
    transfer = output_root / f".{project}-transfer.zip"
    log = output_root / f".{project}-run.log"
    scratch = [transfer, log]
    if diagnostics:
        scratch.append(output_root / f".{project}-diagnostics.zip")
    if any(path.exists() or path.is_symlink() for path in scratch):
        raise FileExistsError(
            "Previous job scratch exists; reconcile that job before retrying"
        )
    return output, transfer, log


def parse_batches(spec: str) -> list[tuple[str, str]]:
    """Parse explicit named clumps, without inventing a page-selection policy."""
    batches = []
    labels = set()
    for part in spec.split(";"):
        if part.count("=") != 1:
            raise ValueError("Batches must be label=pages separated by semicolons")
        label, pages = (value.strip() for value in part.split("=", 1))
        validate_slug(label, "batch label")
        if not pages or label in labels:
            raise ValueError("Batch labels must be unique and page selections nonempty")
        labels.add(label)
        batches.append((label, pages))
    return batches


def parse_pages(spec: str, page_count: int) -> list[int]:
    if page_count < 1:
        raise ValueError("Source has no pages")
    if spec == "all":
        return list(range(1, page_count + 1))
    pages = []
    for part in spec.split(","):
        if not re.fullmatch(r"[0-9]+(?:-[0-9]+)?", part):
            raise ValueError(
                "Pages must be 'all' or comma-separated 1-based pages/ranges"
            )
        bounds = [int(value) for value in part.split("-")]
        first, last = bounds[0], bounds[-1]
        if first < 1 or last < first or last > page_count:
            raise ValueError(f"Page range {part!r} is outside 1..{page_count}")
        pages.extend(range(first, last + 1))
    if len(pages) != len(set(pages)):
        raise ValueError("Requested pages overlap")
    return sorted(pages)


def parse_tasks(value: str) -> tuple[str, ...] | None:
    if value == "full":
        return None
    tasks = tuple(dict.fromkeys(part.strip() for part in value.split(",")))
    if not tasks or any(task not in SUPPORTED_TASKS for task in tasks):
        raise ValueError(
            "Tasks must be 'full' or supported task names: "
            + ", ".join(sorted(SUPPORTED_TASKS))
        )
    return tasks


def inspect_source(
    source: Path,
    pages: str = "all",
    tasks: str = "full",
    pipeline: str = "vlm",
    layout: str | None = None,
) -> ExtractionPlan:
    """Select rendering/task options without model inference or modifying input."""
    if pipeline not in ("vlm", "standard"):
        raise ValueError("Pipeline must be 'vlm' or 'standard'")
    if pipeline == "standard" and tasks != "full":
        raise ValueError("DocLang task filters apply only to the VLM pipeline")
    if layout is not None and (
        pipeline != "standard" or layout not in SUPPORTED_LAYOUTS
    ):
        raise ValueError("Layout must select a supported standard-pipeline preset")
    selected_tasks = parse_tasks(tasks)
    if not source.is_file():
        raise FileNotFoundError(f"Source is not a regular file: {source}")
    with source.open("rb") as stream:
        signature = stream.read(8)
    if signature.startswith(b"%PDF-"):
        import pypdfium2

        pdf = pypdfium2.PdfDocument(str(source))
        try:
            count = len(pdf)
            information = []
            for number in parse_pages(pages, count):
                page = pdf[number - 1]
                try:
                    size = page.get_size()
                    if any(not math.isfinite(value) or value <= 0 for value in size):
                        raise ValueError(f"Invalid geometry on source page {number}")
                    text = page.get_textpage()
                    try:
                        chars = text.count_chars()
                    finally:
                        text.close()
                    information.append(
                        PageInfo(
                            number,
                            size,
                            page.get_rotation(),
                            chars,
                            tuple(math.ceil(value * 2) for value in size)
                            if pipeline == "vlm"
                            else None,
                        )
                    )
                finally:
                    page.close()
            return ExtractionPlan(
                "pdf",
                count,
                tuple(information),
                2.0 if pipeline == "vlm" else None,
                selected_tasks,
                pipeline=pipeline,
                layout_preset=(layout or DEFAULT_LAYOUT)
                if pipeline == "standard"
                else None,
            )
        finally:
            pdf.close()
    if signature == b"\x89PNG\r\n\x1a\n" or signature.startswith(b"\xff\xd8\xff"):
        if pipeline == "standard":
            raise ValueError(
                "The standard pipeline option currently supports PDFs only"
            )
        from PIL import Image

        with Image.open(source) as image:
            if getattr(image, "n_frames", 1) != 1:
                raise ValueError("Only single-page PNG/JPEG images are supported")
            image.verify()
        parse_pages(pages, 1)
        with Image.open(source) as image:
            dpi = image.info.get("dpi")
            if dpi in (None, (0, 0), (1, 1)):
                dpi = (72.0, 72.0)
            if not isinstance(dpi, tuple) or len(dpi) != 2:
                raise ValueError(f"Invalid image DPI metadata: {dpi!r}")
            try:
                dpi = tuple(float(value) for value in dpi)
            except (TypeError, ValueError) as error:
                raise ValueError(f"Invalid image DPI metadata: {dpi!r}") from error
            if any(not math.isfinite(value) or value <= 0 for value in dpi):
                raise ValueError(f"Invalid image DPI metadata: {dpi!r}")
            orientation = image.getexif().get(274, 1)
            pixels = image.size[::-1] if orientation in (5, 6, 7, 8) else image.size
            oriented_dpi = dpi[::-1] if pixels != image.size else dpi
            # Cancel DPI-driven downsampling. Equal axes preserve original pixels;
            # unequal axes retain physical aspect ratio and upsample the other axis.
            scale = max(dpi) / 72.0
            size = tuple(
                value * 72.0 / resolution
                for value, resolution in zip(pixels, oriented_dpi)
            )
            rendered = tuple(max(1, round(value * scale)) for value in size)
        return ExtractionPlan(
            "image",
            1,
            (PageInfo(1, size, None, None, rendered),),
            scale,
            selected_tasks,
            dpi,
            orientation,
        )
    raise ValueError(
        "Source must contain PDF, PNG, or JPEG data, regardless of its extension"
    )


def plan_batches(
    source: Path,
    output_root: Path,
    project: str,
    batches: list[tuple[str, str]],
    *,
    tasks: str = "full",
    pipeline: str = "vlm",
    diagnostics: bool = False,
    layout: str | None = None,
) -> list[tuple[str, str, ExtractionPlan]]:
    """Validate every clump and destination before any pipeline is initialized."""
    validate_slug(project)
    if not batches:
        raise ValueError("At least one named batch is required")
    planned = []
    labels = set()
    seen_pages = set()
    for label, pages in batches:
        validate_slug(label, "batch label")
        if label in labels:
            raise ValueError("Batch labels must be unique")
        labels.add(label)
        batch_project = f"{project}_{label}"
        job_paths(source, output_root, batch_project, diagnostics)
        plan = inspect_source(source, pages, tasks, pipeline, layout)
        selected = {page.number for page in plan.pages}
        if seen_pages & selected:
            raise ValueError("Batch page selections overlap")
        seen_pages.update(selected)
        planned.append((batch_project, pages, plan))
    return planned


@contextlib.contextmanager
def conversion_source(source: Path, kind: str, scratch_root: Path):
    """Neutralize Docling's reserved suffix overrides without renaming the input."""
    if not source.name.lower().endswith((".dclx", ".dclg", ".dclg.xml")):
        yield source
        return
    with tempfile.TemporaryDirectory(
        prefix=".docling-input-", dir=scratch_root
    ) as temporary:
        canonical = Path(temporary) / ("source.pdf" if kind == "pdf" else "source.png")
        shutil.copyfile(source, canonical)
        yield canonical


class Tee:
    def __init__(self, stream, log):
        self.stream, self.log = stream, log

    def write(self, text):
        self.stream.write(text)
        self.log.write(text)
        self.flush()
        return len(text)

    def flush(self):
        self.stream.flush()
        self.log.flush()

    def isatty(self):
        return False


@contextlib.contextmanager
def job_logging(path: Path):
    with (
        path.open("x", encoding="utf-8", buffering=1) as log,
        contextlib.redirect_stdout(Tee(sys.stdout, log)),
        contextlib.redirect_stderr(Tee(sys.stderr, log)),
    ):
        root = logging.getLogger()
        handlers, level = root.handlers[:], root.level
        root.handlers = [logging.StreamHandler(sys.stderr)]
        root.setLevel(logging.INFO)
        try:
            yield
        except BaseException:
            traceback.print_exc()
            raise
        finally:
            root.handlers, root.level = handlers, level


def build_converter(plan: ExtractionPlan, page_seconds: int):
    import torch
    from docling.datamodel.accelerator_options import (
        AcceleratorDevice,
        AcceleratorOptions,
    )
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.settings import settings
    from docling.document_converter import (
        DocumentConverter,
        ImageFormatOption,
        PdfFormatOption,
    )

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; no CPU fallback")
    gpu = torch.cuda.get_device_name(0)
    if "T4" not in gpu:
        raise RuntimeError(f"A T4 GPU is required, but found: {gpu}")
    settings.perf.page_batch_size = 1
    accelerator = AcceleratorOptions(
        device=AcceleratorDevice.CUDA, cuda_use_flash_attention2=False
    )
    if plan.pipeline == "standard":
        from docling.datamodel.object_detection_engine_options import (
            TransformersObjectDetectionEngineOptions,
        )
        from docling.datamodel.pipeline_options import (
            LayoutObjectDetectionOptions,
            OcrMode,
            RapidOcrOptions,
            TableFormerMode,
            TableStructureOptions,
            ThreadedPdfPipelineOptions,
        )
        from docling.pipeline.standard_pdf_pipeline import StandardPdfPipeline

        selected_layout = plan.layout_preset or DEFAULT_LAYOUT
        print(
            f"PIPELINE: standard; GPU: {gpu}; layout: {selected_layout}/float32; table: accurate/matching; OCR: RapidOCR/torch/en/CUDA; stage batches: 1",
            flush=True,
        )
        options = ThreadedPdfPipelineOptions(
            accelerator_options=accelerator,
            do_table_structure=True,
            table_structure_options=TableStructureOptions(
                mode=TableFormerMode.ACCURATE, do_cell_matching=True
            ),
            do_ocr=True,
            ocr_options=RapidOcrOptions(
                backend="torch",
                lang=["iso:en"],
                mode=OcrMode.PDF_AWARE_LAYOUT_REGIONS,
                scale=3.0,
            ),
            layout_options=LayoutObjectDetectionOptions.from_preset(
                selected_layout,
                engine_options=TransformersObjectDetectionEngineOptions(
                    torch_dtype="float32", compile_model=False
                ),
            ),
            ocr_batch_size=1,
            layout_batch_size=1,
            table_batch_size=1,
            max_pages_in_flight=1,
            document_timeout=float(page_seconds),
        )
        pipeline_type = StandardPdfPipeline
    else:
        from docling.datamodel.pipeline_options import (
            DocLangOptions,
            VlmConvertOptions,
            VlmPipelineOptions,
        )
        from docling.datamodel.vlm_engine_options import TransformersVlmEngineOptions
        from docling.pipeline.vlm_pipeline import VlmPipeline

        print(
            f"MODEL: {MODEL_ID}; GPU: {gpu}; dtype: float32; page batch: 1", flush=True
        )
        vlm = VlmConvertOptions.from_preset(
            MODEL_PRESET,
            engine_options=TransformersVlmEngineOptions(
                device=AcceleratorDevice.CUDA,
                torch_dtype="float32",
                quantized=False,
                load_in_8bit=False,
                compile_model=False,
            ),
        )
        vlm.scale = plan.scale
        vlm.batch_size = 1
        vlm.doclang = DocLangOptions(tasks=plan.tasks)
        vlm.model_spec.extra_generation_config["max_time"] = float(page_seconds)
        options = VlmPipelineOptions(accelerator_options=accelerator, vlm_options=vlm)
        pipeline_type = VlmPipeline
    input_format = InputFormat.IMAGE if plan.kind == "image" else InputFormat.PDF
    format_type = ImageFormatOption if plan.kind == "image" else PdfFormatOption
    converter = DocumentConverter(
        allowed_formats=[input_format],
        format_options={
            input_format: format_type(
                pipeline_cls=pipeline_type, pipeline_options=options
            )
        },
    )
    print("PIPELINE_LOADING", flush=True)
    converter.initialize_pipeline(input_format)
    print("PIPELINE_READY", flush=True)
    return converter


class LoadedPipeline:
    """One lazy converter per configuration; kernel lifecycle owns GPU cleanup."""

    def __init__(self):
        self._converter = None
        self._key = None
        self._invalid = False

    def invalidate(self) -> None:
        self._invalid = True

    def get(self, plan: ExtractionPlan, page_seconds: int):
        if self._invalid:
            raise RuntimeError(
                "Pipeline is unusable after failure; reconcile the job and restart its Colab kernel"
            )
        layout = (
            (plan.layout_preset or DEFAULT_LAYOUT)
            if plan.pipeline == "standard"
            else None
        )
        key = (plan.kind, plan.pipeline, plan.scale, plan.tasks, layout, page_seconds)
        if self._key is not None and self._key != key:
            raise ValueError(
                "A loaded pipeline cannot change configuration; restart the Colab kernel before another invocation"
            )
        if self._converter is None:
            self._key = key
            try:
                self._converter = build_converter(plan, page_seconds)
            except BaseException:
                self.invalidate()
                raise
        else:
            print(f"PIPELINE_REUSED: {key}", flush=True)
        return self._converter


def export_markdown(document, *, traverse_pictures: bool = False) -> str:
    """Keep headerless table rows as body data in a render-only table copy."""
    from docling_core.transforms.serializer.markdown import (
        MarkdownDocSerializer,
        MarkdownParams,
        MarkdownTableSerializer,
    )
    from docling_core.types.doc import TableCell

    class HeaderlessTableSerializer(MarkdownTableSerializer):
        def serialize(self, *, item, doc_serializer, doc, **kwargs):
            data = item.data
            if (
                data.num_rows > 0
                and data.num_cols > 0
                and not any(cell.column_header for cell in data.table_cells)
            ):
                header = [
                    TableCell(
                        text="",
                        column_header=True,
                        start_row_offset_idx=0,
                        end_row_offset_idx=1,
                        start_col_offset_idx=col,
                        end_col_offset_idx=col + 1,
                    )
                    for col in range(data.num_cols)
                ]
                shifted = [
                    cell.model_copy(
                        update={
                            "start_row_offset_idx": cell.start_row_offset_idx + 1,
                            "end_row_offset_idx": cell.end_row_offset_idx + 1,
                        }
                    )
                    for cell in data.table_cells
                ]
                render_data = data.model_copy(
                    update={
                        "num_rows": data.num_rows + 1,
                        "table_cells": header + shifted,
                    }
                )
                item = item.model_copy(update={"data": render_data})
            return super().serialize(
                item=item, doc_serializer=doc_serializer, doc=doc, **kwargs
            )

    return (
        MarkdownDocSerializer(
            doc=document,
            table_serializer=HeaderlessTableSerializer(),
            params=MarkdownParams(traverse_pictures=traverse_pictures),
        )
        .serialize()
        .text
    )


@contextlib.contextmanager
def capture_diagnostics(output_root: Path, project: str, log: Path, enabled: bool):
    """Retain opt-in structured evidence separately from published Markdown."""
    if not enabled:
        yield None
        return
    destination = output_root / f".{project}-diagnostics.zip"
    with tempfile.TemporaryDirectory(
        prefix=f".{project}-diagnostics-", dir=output_root
    ) as temporary:
        root = Path(temporary)
        (root / "pages").mkdir()
        try:
            yield root
        finally:
            with ZipFile(destination, "x", compression=ZIP_DEFLATED) as archive:
                for path in sorted((root / "pages").iterdir()):
                    archive.write(path, arcname=f"pages/{path.name}")
                if log.is_file():
                    archive.write(log, arcname="run.log")
            print(f"DIAGNOSTICS_READY: {destination}", flush=True)


def publish_text(path: Path, text: str) -> None:
    """Publish complete UTF-8 bytes atomically without replacing an existing file."""
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent
    ) as temporary:
        temporary.write(text)
        temporary.flush()
        os.link(temporary.name, path)


def run_job(
    source: Path,
    output_root: Path,
    project: str,
    pages: str = "all",
    page_seconds: int = 600,
    tasks: str = "full",
    pipeline: str = "vlm",
    diagnostics: bool = False,
    layout: str | None = None,
    loaded_pipeline: LoadedPipeline | None = None,
) -> Path:
    output, transfer, log = job_paths(source, output_root, project, diagnostics)
    if not 1 <= page_seconds <= 3600:
        raise ValueError(
            "Per-page generation budget must be between 1 and 3600 seconds"
        )
    owner = loaded_pipeline if loaded_pipeline is not None else LoadedPipeline()
    failure = output / "failure.log"
    output_root.mkdir(parents=True, exist_ok=True)
    try:
        with (
            capture_diagnostics(output_root, project, log, diagnostics) as evidence,
            job_logging(log),
            contextlib.ExitStack() as working,
        ):
            plan = inspect_source(source, pages, tasks, pipeline, layout)
            selected = [page.number for page in plan.pages]
            print(
                f"PROJECT: {project}; PREFLIGHT: {json.dumps(plan.report())}",
                flush=True,
            )
            effective_source = working.enter_context(
                conversion_source(source, plan.kind, output_root)
            )
            converter = owner.get(plan, page_seconds)
            from docling.datamodel.base_models import ConversionStatus

            output.mkdir(parents=True, exist_ok=True)
            (output / "pages").mkdir()
            content = []
            for page in selected:
                started = time.monotonic()
                print(f"PAGE_START: {page}", flush=True)
                result = converter.convert(
                    effective_source, page_range=(page, page), raises_on_error=True
                )
                if len(result.pages) != 1:
                    raise RuntimeError(
                        f"Expected one source page, got {len(result.pages)}"
                    )
                if evidence is not None:
                    (evidence / "pages" / f"page_{page:04d}.json").write_text(
                        result.document.model_dump_json(indent=2), encoding="utf-8"
                    )
                    predictions = result.pages[0].predictions
                    (
                        evidence / "pages" / f"page_{page:04d}.predictions.json"
                    ).write_text(
                        predictions.model_dump_json(indent=2), encoding="utf-8"
                    )
                    parsed = getattr(result.pages[0], "parsed_page", None)
                    if parsed is not None:
                        (
                            evidence / "pages" / f"page_{page:04d}.native.json"
                        ).write_text(parsed.model_dump_json(indent=2), encoding="utf-8")
                    if plan.pipeline == "vlm":
                        response = predictions.vlm_response
                        if response is not None:
                            (
                                evidence / "pages" / f"page_{page:04d}.doclang"
                            ).write_text(response.text, encoding="utf-8")
                if result.status != ConversionStatus.SUCCESS:
                    raise RuntimeError(
                        f"Source page {page} is incomplete: {result.status}; {getattr(result, 'errors', [])}"
                    )
                if plan.pipeline == "vlm":
                    response = result.pages[0].predictions.vlm_response
                    if response is None or not response.text.strip().endswith(
                        "</doclang>"
                    ):
                        raise RuntimeError(
                            f"Source page {page} is incomplete: {result.status}"
                        )
                markdown = export_markdown(
                    result.document, traverse_pictures=plan.pipeline == "standard"
                )
                publish_text(output / "pages" / f"page_{page:04d}.md", markdown)
                content.append((page, markdown))
                print(
                    f"PAGE_COMPLETE: {page}; {time.monotonic() - started:.1f}s",
                    flush=True,
                )
                del result
            if not any(text.strip() for _, text in content):
                raise RuntimeError("Completed document has no Markdown content")
            combined = "\n\n".join(
                f"<!-- Source page {page} -->\n\n{text.strip()}"
                for page, text in content
            )
            publish_text(output / "document.md", combined + "\n")
            # ZIP is transport-only; no JSON, raw model output, or successful log.
            with ZipFile(transfer, "x", compression=ZIP_DEFLATED) as archive:
                for name in [
                    "document.md",
                    *(f"pages/page_{page:04d}.md" for page in selected),
                ]:
                    archive.write(output / name, arcname=f"{project}/{name}")
            print(f"TRANSFER_READY: {transfer}", flush=True)
    except BaseException:
        owner.invalidate()
        if log.is_file():
            output.mkdir(parents=True, exist_ok=True)
            log.replace(
                failure
            )  # Fresh failure replaces only the previous failure log.
        raise
    else:
        log.unlink()
        failure.unlink(missing_ok=True)
    return transfer


def wait_for_control(
    path: Path,
    *,
    timeout: float = 120.0,
    clock=None,
    sleep=None,
) -> str:
    """Wait briefly for a public-Contents ACK, never for another kernel cell.

    Public Contents uploads may expose empty/partial JSON; retry decoding only
    within the original deadline. Invalid uploads fail closed. The caller retains
    the checkpoint on error; the host must commit it before uploading this object.
    Clock/sleep injection keeps protocol tests independent of wall-clock time.
    """
    if not math.isfinite(timeout) or not 0 < timeout <= 120:
        raise ValueError(
            "Control timeout must be greater than 0 and at most 120 seconds"
        )
    clock = time.monotonic if clock is None else clock
    sleep = time.sleep if sleep is None else sleep
    deadline = clock() + timeout
    last_json_error = None

    def unique_object(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("Duplicate control field")
            result[key] = value
        return result

    while True:
        remaining = deadline - clock()
        if remaining <= 0:
            detail = (
                f"; invalid JSON at last read: {last_json_error}"
                if last_json_error is not None
                else ""
            )
            raise RuntimeError(
                f"Timed out waiting for checkpoint acknowledgment: {path}{detail}; "
                "outputs retained; no next batch started"
            ) from last_json_error
        if path.is_symlink():
            raise RuntimeError(f"Invalid checkpoint acknowledgment (symlink): {path}")
        try:
            with path.open(encoding="utf-8") as control:
                message = json.load(control, object_pairs_hook=unique_object)
        except (FileNotFoundError, json.JSONDecodeError) as error:
            # A public Contents upload can create/truncate before writing JSON.
            # Syntax errors may be partial uploads, never permission to proceed.
            if isinstance(error, json.JSONDecodeError):
                last_json_error = error
            remaining = deadline - clock()
            if remaining > 0:
                sleep(min(0.2, remaining))
            continue
        except (OSError, ValueError) as error:
            raise RuntimeError(
                f"Invalid checkpoint acknowledgment: {path}: {error}"
            ) from error
        if (
            not isinstance(message, dict)
            or set(message) != {"action"}
            or not isinstance(message["action"], str)
            or message["action"] not in ("continue", "pause", "cancel")
        ):
            raise RuntimeError(
                f"Invalid checkpoint acknowledgment: {path}; expected exactly "
                '{"action": "continue"|"pause"|"cancel"}'
            )
        if clock() >= deadline:
            continue
        return message["action"]


def cleanup_stream_batch(
    source: Path,
    output: Path,
    transfer: Path,
    log: Path,
    pages: list[int],
    *,
    diagnostics: bool,
    new_output: bool,
) -> None:
    """After continue only, reclaim an unambiguous, newly created batch tree.

    Any uncertainty leaves everything for runtime release. Never follow links or
    remove a pre-existing directory, source, or an unexpected output-tree entry.
    """
    root = output.parent
    archive = root / f".{output.name}-diagnostics.zip"
    files = [transfer, log, *([archive] if diagnostics else [])]
    expected = {
        output / "document.md",
        *(output / "pages" / f"page_{page:04d}.md" for page in pages),
    }
    if not new_output or any(
        path.is_symlink() for path in (root, *root.parents, output)
    ):
        return
    if not output.is_dir() or source.resolve().is_relative_to(output.resolve()):
        return
    entries = set(output.rglob("*"))
    if entries != expected | {output / "pages"}:
        return
    if any(path.is_symlink() for path in entries | set(files)):
        return
    if any(not path.is_file() for path in expected):
        return
    if any(
        path.resolve() == source.resolve() or (path.exists() and not path.is_file())
        for path in files
    ):
        return
    # All paths came from the prevalidated job, not from acknowledgment content.
    # Best-effort reclamation must not turn an already committed unit into failure.
    try:
        shutil.rmtree(output)
        for path in files:
            path.unlink(missing_ok=True)
    except OSError as error:
        print(f"STREAM_CLEANUP_WARNING: {output}: {error}", flush=True)


def run_batches(
    source: Path,
    output_root: Path,
    project: str,
    batches: list[tuple[str, str]],
    page_seconds: int = 600,
    tasks: str = "full",
    pipeline: str = "vlm",
    diagnostics: bool = False,
    layout: str | None = None,
    *,
    stream: bool = False,
    control_root: Path = Path("/content/harvest-control"),
) -> list[Path]:
    """Share one pipeline; opt-in streaming gates each sealed unit on a host ACK.

    Stream control lives under the caller's project, not its suffixed batches.
    Returned transfer handles may have been reclaimed after continue ACKs.
    Another extractor invocation still requires an official kernel restart.
    """
    if not 1 <= page_seconds <= 3600:
        raise ValueError(
            "Per-page generation budget must be between 1 and 3600 seconds"
        )
    planned = plan_batches(
        source,
        output_root,
        project,
        batches,
        tasks=tasks,
        pipeline=pipeline,
        diagnostics=diagnostics,
        layout=layout,
    )
    control_directory = control_root / project
    managed = []
    if stream:
        if any(
            path.is_symlink()
            for path in (control_directory, *control_directory.parents)
        ):
            raise FileExistsError("Stream control directory must not use symlinks")
        # Reject stale ACKs and plan every cleanup target before any model load.
        for (label, _), (batch_project, _, _) in zip(batches, planned, strict=True):
            control = control_directory / f"{label}.json"
            if control.exists() or control.is_symlink():
                raise FileExistsError(
                    f"Previous checkpoint acknowledgment exists: {control}"
                )
            output, transfer, log = job_paths(
                source, output_root, batch_project, diagnostics
            )
            managed.append((output, transfer, log, not output.exists()))
        control_directory.mkdir(parents=True, exist_ok=True)
    owner = LoadedPipeline()
    transfers = []
    for index, ((label, _), (batch_project, pages, plan)) in enumerate(
        zip(batches, planned, strict=True)
    ):
        print(f"BATCH_START: {batch_project}; pages: {pages}", flush=True)
        transfers.append(
            run_job(
                source,
                output_root,
                batch_project,
                pages=pages,
                page_seconds=page_seconds,
                tasks=tasks,
                pipeline=pipeline,
                diagnostics=diagnostics,
                layout=layout,
                loaded_pipeline=owner,
            )
        )
        print(f"BATCH_COMPLETE: {batch_project}", flush=True)
        if stream:
            selected = [page.number for page in plan.pages]
            # run_job has exited both ZIP contexts (including diagnostics) here.
            print(
                "HARVEST_CHECKPOINT: "
                + json.dumps(
                    {"label": label, "project": batch_project, "pages": selected}
                ),
                flush=True,
            )
            action = wait_for_control(control_directory / f"{label}.json")
            if action in ("pause", "cancel"):
                print("HARVEST_STOPPED: " + json.dumps({"reason": action}), flush=True)
                break
            output, transfer, log, new_output = managed[index]
            cleanup_stream_batch(
                source,
                output,
                transfer,
                log,
                selected,
                diagnostics=diagnostics,
                new_output=new_output,
            )
    return transfers


def main() -> None:
    source = Path(os.environ["DOCLING_INPUT"])
    project = os.environ.get("DOCLING_PROJECT")
    diagnostics = os.environ.get("DOCLING_DIAGNOSTICS", "0")
    if diagnostics not in ("0", "1"):
        raise ValueError("DOCLING_DIAGNOSTICS must be 0 or 1")
    stream = os.environ.get("DOCLING_STREAM", "0")
    if stream not in ("0", "1"):
        raise ValueError("DOCLING_STREAM must be 0 or 1")
    common = {
        "source": source,
        "output_root": Path(os.environ.get("DOCLING_OUTPUT_ROOT", "/content/pdf")),
        "project": default_project(source) if project is None else project,
        "page_seconds": int(os.environ.get("DOCLING_PAGE_SECONDS", "600")),
        "tasks": os.environ.get("DOCLING_TASKS", "full"),
        "pipeline": os.environ.get("DOCLING_PIPELINE", "vlm"),
        "diagnostics": diagnostics == "1",
        "layout": os.environ.get("DOCLING_LAYOUT"),
    }
    batches = os.environ.get("DOCLING_BATCHES")
    pages = os.environ.get("DOCLING_PAGES", "all")
    if batches is not None:
        if pages != "all":
            raise ValueError("Choose DOCLING_BATCHES or DOCLING_PAGES, not both")
        if stream == "1":
            run_batches(batches=parse_batches(batches), stream=True, **common)
        else:
            run_batches(batches=parse_batches(batches), **common)
    else:
        if stream == "1":
            raise ValueError("DOCLING_STREAM=1 requires DOCLING_BATCHES")
        run_job(pages=pages, **common)


if __name__ == "__main__":
    main()
