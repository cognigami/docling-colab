"""Offline standard-pipeline policy and runner checks; no ML imports/inference."""

import contextlib
import io
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch
from zipfile import ZipFile

from scripts import extract_document as job

ROOT = Path(__file__).resolve().parents[1]


def module(name, **exports):
    result = ModuleType(name)
    result.__dict__.update(exports)
    return result


def standard_plan(pages=(1, 2)):
    return job.ExtractionPlan(
        kind="pdf",
        page_count=2,
        pages=tuple(
            job.PageInfo(number, (300.0, 600.0), 0, 0, None) for number in pages
        ),
        scale=None,
        tasks=None,
        pipeline="standard",
    )


class LocalFiles(unittest.TestCase):
    def setUp(self):
        cache = ROOT / ".cache/tests"
        cache.mkdir(parents=True, exist_ok=True)
        temporary = tempfile.TemporaryDirectory(dir=cache)
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.source = self.root / "source.pdf"
        self.output_root = self.root / "pdf"
        self.enterContext(contextlib.redirect_stdout(io.StringIO()))
        self.enterContext(contextlib.redirect_stderr(io.StringIO()))


class StandardPolicyTests(LocalFiles):
    def setUp(self):
        super().setUp()
        import pypdfium2

        pdf = pypdfium2.PdfDocument.new()
        page = pdf.new_page(300, 600)
        page.close()
        pdf.save(str(self.source))
        pdf.close()

    def test_standard_pdf_keeps_source_and_does_not_claim_a_doclang_prompt(self):
        original = self.source.read_bytes()
        plan = job.inspect_source(self.source, pipeline="standard")
        self.assertEqual(plan.pipeline, "standard")
        self.assertEqual(plan.kind, "pdf")
        self.assertEqual(plan.page_count, 1)
        self.assertEqual(plan.pages[0].native_text_chars, 0)
        self.assertIsNone(plan.scale)
        self.assertIsNone(plan.tasks)
        self.assertIsNone(plan.prompt)
        report = plan.report()
        self.assertEqual(report["pipeline"], "standard")
        self.assertIsNone(report["prompt"])
        self.assertIsNone(report["scale"])
        self.assertEqual(
            report["stage_render_scales"], {"layout": 1.0, "table": 2.0, "ocr": 3.0}
        )
        self.assertIsNone(plan.pages[0].render_pixels)
        self.assertEqual(self.source.read_bytes(), original)

    def test_default_pipeline_retains_vlm_rendering_and_prompt(self):
        plan = job.inspect_source(self.source)
        self.assertEqual(plan.pipeline, "vlm")
        self.assertEqual(plan.scale, 2.0)
        self.assertEqual(plan.prompt, "<doclang>")

    def test_explicit_layout_selection_is_standard_only_and_reported(self):
        selected = job.inspect_source(
            self.source, pipeline="standard", layout="layout_egret_large"
        )
        self.assertEqual(selected.layout_preset, "layout_egret_large")
        self.assertEqual(selected.report()["layout_preset"], "layout_egret_large")
        self.assertEqual(
            job.inspect_source(self.source, pipeline="standard").layout_preset,
            "layout_heron_default",
        )
        for kwargs in (
            {"layout": "layout_egret_large"},
            {"pipeline": "standard", "layout": "invented_model"},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                job.inspect_source(self.source, **kwargs)

    def test_unknown_pipeline_and_standard_task_filter_are_rejected(self):
        for kwargs in (
            {"pipeline": "automatic"},
            {"pipeline": "standard", "tasks": "table,layout"},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                job.inspect_source(self.source, **kwargs)

    def test_standard_rejects_image_content_even_with_pdf_filename(self):
        from PIL import Image

        Image.new("RGB", (80, 40)).save(self.source, format="PNG")
        original = self.source.read_bytes()
        with self.assertRaises(ValueError):
            job.inspect_source(self.source, pipeline="standard")
        self.assertEqual(self.source.read_bytes(), original)


class StandardConverterTests(unittest.TestCase):
    def setUp(self):
        self.cuda = Mock(return_value=True)
        self.gpu = Mock(return_value="Tesla T4")
        self.accelerator = Mock()
        self.options = Mock()
        self.ocr = Mock()
        self.table = Mock()
        self.layout = Mock()
        self.engine = Mock()
        self.format = Mock()
        self.converter = Mock()
        self.converter_type = Mock(return_value=self.converter)
        self.standard_pipeline = type("StandardPdfPipeline", (), {})
        self.vlm_pipeline = type("VlmPipeline", (), {})
        self.vlm_options = Mock()
        self.vlm_preset = Mock()
        self.doclang = Mock()
        self.vlm_engine = Mock()
        self.settings = SimpleNamespace(perf=SimpleNamespace(page_batch_size=4))
        exports = {
            "torch": module(
                "torch",
                cuda=SimpleNamespace(is_available=self.cuda, get_device_name=self.gpu),
            ),
            "docling": module("docling"),
            "docling.datamodel": module("docling.datamodel"),
            "docling.datamodel.accelerator_options": module(
                "accelerator_options",
                AcceleratorDevice=SimpleNamespace(CUDA="cuda"),
                AcceleratorOptions=self.accelerator,
            ),
            "docling.datamodel.base_models": module(
                "base_models", InputFormat=SimpleNamespace(PDF="pdf", IMAGE="image")
            ),
            "docling.datamodel.pipeline_options": module(
                "pipeline_options",
                ThreadedPdfPipelineOptions=self.options,
                RapidOcrOptions=self.ocr,
                OcrMode=SimpleNamespace(PDF_AWARE_LAYOUT_REGIONS="pdf_aware"),
                TableStructureOptions=self.table,
                TableFormerMode=SimpleNamespace(ACCURATE="accurate"),
                LayoutObjectDetectionOptions=SimpleNamespace(from_preset=self.layout),
                DocLangOptions=self.doclang,
                VlmConvertOptions=SimpleNamespace(from_preset=self.vlm_preset),
                VlmPipelineOptions=self.vlm_options,
            ),
            "docling.datamodel.object_detection_engine_options": module(
                "object_detection_engine_options",
                TransformersObjectDetectionEngineOptions=self.engine,
            ),
            "docling.datamodel.vlm_engine_options": module(
                "vlm_engine_options", TransformersVlmEngineOptions=self.vlm_engine
            ),
            "docling.datamodel.settings": module("settings", settings=self.settings),
            "docling.document_converter": module(
                "document_converter",
                DocumentConverter=self.converter_type,
                PdfFormatOption=self.format,
                ImageFormatOption=Mock(),
            ),
            "docling.pipeline": module("docling.pipeline"),
            "docling.pipeline.standard_pdf_pipeline": module(
                "standard_pdf_pipeline", StandardPdfPipeline=self.standard_pipeline
            ),
            "docling.pipeline.vlm_pipeline": module(
                "vlm_pipeline", VlmPipeline=self.vlm_pipeline
            ),
        }
        self.enterContext(patch.dict(sys.modules, exports))
        self.enterContext(contextlib.redirect_stdout(io.StringIO()))

    def test_explicit_cuda_stages_accurate_matching_and_per_conversion_budget(self):
        self.assertIs(job.build_converter(standard_plan(), 180), self.converter)
        self.assertEqual(self.accelerator.call_args.kwargs["device"], "cuda")
        self.ocr.assert_called_once()
        ocr = self.ocr.call_args.kwargs
        self.assertEqual(ocr["backend"], "torch")
        self.assertEqual(ocr["lang"], ["iso:en"])
        self.assertEqual(ocr["mode"], "pdf_aware")
        self.table.assert_called_once_with(mode="accurate", do_cell_matching=True)
        self.engine.assert_called_once_with(torch_dtype="float32", compile_model=False)
        self.layout.assert_called_once_with(
            "layout_heron_default", engine_options=self.engine.return_value
        )
        options = self.options.call_args.kwargs
        self.assertTrue(options["do_ocr"])
        self.assertTrue(options["do_table_structure"])
        self.assertIs(options["accelerator_options"], self.accelerator.return_value)
        self.assertIs(options["ocr_options"], self.ocr.return_value)
        self.assertIs(options["table_structure_options"], self.table.return_value)
        self.assertIs(options["layout_options"], self.layout.return_value)
        for name in ("ocr_batch_size", "layout_batch_size", "table_batch_size"):
            self.assertEqual(options[name], 1)
        self.assertEqual(options["max_pages_in_flight"], 1)
        self.assertEqual(options["document_timeout"], 180.0)
        self.assertIs(
            self.format.call_args.kwargs["pipeline_cls"], self.standard_pipeline
        )
        self.assertIs(
            self.format.call_args.kwargs["pipeline_options"], self.options.return_value
        )
        self.converter_type.assert_called_once_with(
            allowed_formats=["pdf"], format_options={"pdf": self.format.return_value}
        )
        self.converter.initialize_pipeline.assert_called_once_with("pdf")
        self.vlm_preset.assert_not_called()
        self.vlm_options.assert_not_called()
        self.doclang.assert_not_called()
        self.vlm_engine.assert_not_called()

    def test_explicit_egret_choice_reaches_the_layout_engine(self):
        selected = replace(standard_plan(), layout_preset="layout_egret_large")
        job.build_converter(selected, 180)
        self.layout.assert_called_once_with(
            "layout_egret_large", engine_options=self.engine.return_value
        )
        self.table.assert_called_once_with(mode="accurate", do_cell_matching=True)
        self.assertEqual(self.ocr.call_args.kwargs["backend"], "torch")

    def test_standard_requires_cuda_and_t4_before_initializing_models(self):
        for available, name in ((False, "Tesla T4"), (True, "NVIDIA A100")):
            with self.subTest(available=available, name=name):
                self.cuda.return_value = available
                self.gpu.return_value = name
                with self.assertRaises(RuntimeError):
                    job.build_converter(standard_plan(), 180)
        self.ocr.assert_not_called()
        self.table.assert_not_called()
        self.layout.assert_not_called()
        self.converter_type.assert_not_called()


def standard_result(text="Page content", *, page=1, status="success"):
    return SimpleNamespace(
        status=status,
        pages=[SimpleNamespace(page_no=page, predictions=SimpleNamespace())],
        document=SimpleNamespace(markdown=text),
        errors=[],
    )


class StandardJobTests(LocalFiles):
    def setUp(self):
        super().setUp()
        self.source.write_bytes(b"%PDF-1.7\nmock PDF")
        self.inspect = self.enterContext(
            patch.object(job, "inspect_source", return_value=standard_plan())
        )
        self.converter = Mock()
        self.converter.convert.side_effect = (
            lambda source, page_range, raises_on_error: standard_result(
                f"Page {page_range[0]}", page=page_range[0]
            )
        )
        self.build = self.enterContext(
            patch.object(job, "build_converter", return_value=self.converter)
        )
        self.export = self.enterContext(
            patch.object(
                job,
                "export_markdown",
                side_effect=lambda document, **kwargs: document.markdown,
            )
        )
        self.enterContext(
            patch.dict(
                sys.modules,
                {
                    "docling": module("docling"),
                    "docling.datamodel": module("docling.datamodel"),
                    "docling.datamodel.base_models": module(
                        "base_models",
                        ConversionStatus=SimpleNamespace(SUCCESS="success"),
                    ),
                },
            )
        )

    def run_job(self, **kwargs):
        return job.run_job(
            self.source,
            self.output_root,
            "standard_check",
            pipeline="standard",
            **kwargs,
        )

    def test_standard_success_needs_no_vlm_response_and_preserves_page_assembly(self):
        transfer = self.run_job()
        self.inspect.assert_called_once_with(
            self.source, "all", "full", "standard", None
        )
        self.build.assert_called_once_with(standard_plan(), 600)
        self.assertEqual(
            [
                call.kwargs["page_range"]
                for call in self.converter.convert.call_args_list
            ],
            [(1, 1), (2, 2)],
        )
        for call in self.converter.convert.call_args_list:
            self.assertTrue(call.kwargs["raises_on_error"])
        for call in self.export.call_args_list:
            self.assertEqual(call.kwargs, {"traverse_pictures": True})
        output = self.output_root / "standard_check"
        self.assertEqual(
            (output / "document.md").read_text(),
            "<!-- Source page 1 -->\n\nPage 1\n\n<!-- Source page 2 -->\n\nPage 2\n",
        )
        self.assertEqual((output / "pages/page_0002.md").read_text(), "Page 2")
        with ZipFile(transfer) as archive:
            self.assertEqual(
                set(archive.namelist()),
                {
                    "standard_check/document.md",
                    "standard_check/pages/page_0001.md",
                    "standard_check/pages/page_0002.md",
                },
            )

    def test_standard_partial_page_preserves_completed_page_and_failure_evidence(self):
        self.converter.convert.side_effect = [
            standard_result("Completed page", page=1),
            standard_result("Partial content", page=2, status="partial"),
        ]
        with self.assertRaises(RuntimeError):
            self.run_job()
        output = self.output_root / "standard_check"
        self.assertEqual((output / "pages/page_0001.md").read_text(), "Completed page")
        self.assertFalse((output / "pages/page_0002.md").exists())
        self.assertFalse((output / "document.md").exists())
        self.assertTrue((output / "failure.log").is_file())
        self.assertEqual(self.export.call_count, 1)

    def test_standard_rejects_missing_or_multiple_returned_pages(self):
        self.inspect.return_value = standard_plan((1,))
        for count in (0, 2):
            with self.subTest(count=count):
                self.output_root = self.root / f"page_count_{count}"
                result = standard_result()
                result.pages *= count
                self.converter.convert.side_effect = None
                self.converter.convert.return_value = result
                with self.assertRaises(RuntimeError):
                    self.run_job(pages="1")
                self.assertFalse(
                    (self.output_root / "standard_check/document.md").exists()
                )
        self.export.assert_not_called()

    def test_standard_failure_status_is_not_accepted_as_complete(self):
        self.inspect.return_value = standard_plan((1,))
        self.converter.convert.side_effect = None
        self.converter.convert.return_value = standard_result(status="failure")
        with self.assertRaises(RuntimeError):
            self.run_job(pages="1")
        self.export.assert_not_called()
        self.assertFalse((self.output_root / "standard_check/document.md").exists())

    def test_vlm_still_requires_complete_doclang_and_disables_picture_traversal(self):
        plan = standard_plan((1,))
        self.inspect.return_value = job.ExtractionPlan(
            plan.kind, plan.page_count, plan.pages, 2.0, None
        )
        self.converter.convert.side_effect = None
        for name, raw in (
            ("truncated", "<doclang>cut"),
            ("complete", "<doclang>text</doclang>"),
        ):
            with self.subTest(name=name):
                result = standard_result()
                result.pages[0].predictions.vlm_response = SimpleNamespace(text=raw)
                self.converter.convert.return_value = result
                root = self.root / name
                if name == "truncated":
                    with self.assertRaises(RuntimeError):
                        job.run_job(self.source, root, "vlm_check", pages="1")
                    self.export.assert_not_called()
                    self.assertFalse((root / "vlm_check/document.md").exists())
                else:
                    job.run_job(self.source, root, "vlm_check", pages="1")
                    self.assertEqual(
                        self.export.call_args.kwargs, {"traverse_pictures": False}
                    )

    def test_standard_blank_page_allowed_but_all_empty_document_rejected(self):
        self.converter.convert.side_effect = [
            standard_result("", page=1),
            standard_result("Text", page=2),
        ]
        self.run_job()
        self.assertEqual(
            (self.output_root / "standard_check/pages/page_0001.md").read_text(), ""
        )
        self.output_root = self.root / "blank_output"
        self.inspect.return_value = standard_plan((1,))
        self.converter.convert.side_effect = [standard_result("")]
        with self.assertRaisesRegex(RuntimeError, "no Markdown"):
            self.run_job(pages="1")
        self.assertFalse((self.output_root / "standard_check/document.md").exists())


if __name__ == "__main__":
    unittest.main()
