import contextlib
import io
import os
import sys
import tempfile
import unittest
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


class LocalFiles(unittest.TestCase):
    def setUp(self):
        cache = ROOT / ".cache/tests"
        cache.mkdir(parents=True, exist_ok=True)
        temporary = tempfile.TemporaryDirectory(dir=cache)
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.source = self.root / "Weekly Profile.pdf"
        self.source.write_bytes(b"%PDF-1.7\nmock PDF")
        self.output_root = self.root / "pdf"
        self.enterContext(contextlib.redirect_stdout(io.StringIO()))
        self.enterContext(contextlib.redirect_stderr(io.StringIO()))


def plan(kind="pdf", count=4, pages="all", tasks="full", scale=None):
    return job.ExtractionPlan(
        kind,
        count,
        tuple(
            job.PageInfo(number, (300.0, 600.0), 0, 0, (600, 1200))
            for number in job.parse_pages(pages, count)
        ),
        (1.0 if kind == "image" else 2.0) if scale is None else scale,
        job.parse_tasks(tasks),
    )


class InputTests(LocalFiles):
    def test_project_name_is_safe_single_component(self):
        self.assertEqual(job.validate_slug("weekly_profile"), "weekly_profile")
        for name in (
            "",
            "../other",
            "a/b",
            "a\\b",
            ".",
            "Weekly Profile",
            "a__b",
            "_hidden",
        ):
            with self.subTest(name=name), self.assertRaises(ValueError):
                job.validate_slug(name)

    def test_default_project_comes_from_original_filename(self):
        self.assertEqual(
            job.default_project(Path("pdf/Weekly Profile.pdf")), "weekly_profile"
        )
        self.assertEqual(
            job.default_project(Path("pdf/Weekly--Profile Process.PNG")),
            "weekly_profile_process",
        )
        with self.assertRaises(ValueError):
            job.default_project(Path("!!!.pdf"))

    def test_pages_are_unique_bounded_and_in_source_order(self):
        self.assertEqual(job.parse_pages("all", 4), [1, 2, 3, 4])
        self.assertEqual(job.parse_pages("4,1-2", 4), [1, 2, 4])
        for spec in ("", "0", "5", "3-1", "1,1", "1-3,2", "1, 2", "-1"):
            with self.subTest(spec=spec), self.assertRaises(ValueError):
                job.parse_pages(spec, 4)
        with self.assertRaises(ValueError):
            job.parse_pages("all", 0)

    def test_pdf_geometry_and_native_text_are_inspected(self):
        import pypdfium2

        pdf = pypdfium2.PdfDocument.new()
        page = pdf.new_page(300, 600)
        page.set_rotation(90)
        page.close()
        pdf.save(str(self.source))
        pdf.close()
        before = self.source.read_bytes()
        inspected = job.inspect_source(self.source)
        self.assertEqual(inspected.kind, "pdf")
        self.assertEqual(inspected.page_count, 1)
        self.assertEqual(inspected.scale, 2.0)
        self.assertEqual(inspected.pages[0].rotation, 90)
        self.assertEqual(inspected.pages[0].size_points, (600, 300))
        self.assertEqual(inspected.pages[0].render_pixels, (1200, 600))
        self.assertEqual(inspected.pages[0].native_text_chars, 0)
        self.assertEqual(inspected.prompt, "<doclang>")
        self.assertEqual(self.source.read_bytes(), before)

    def test_image_detection_uses_contents_not_extension(self):
        from PIL import Image

        Image.new("RGB", (80, 40)).save(self.source, format="PNG")
        inspected = job.inspect_source(self.source)
        self.assertEqual(inspected.kind, "image")
        self.assertEqual(inspected.page_count, 1)
        self.assertEqual(inspected.scale, 1.0)
        self.assertEqual(inspected.pages[0].render_pixels, (80, 40))

    def test_unknown_input_is_not_modified(self):
        self.source.write_bytes(b"not a document")
        with self.assertRaisesRegex(ValueError, "PDF, PNG, or JPEG"):
            job.inspect_source(self.source)
        self.assertEqual(self.source.read_bytes(), b"not a document")


class ConverterTests(unittest.TestCase):
    def setUp(self):
        self.cuda = Mock(return_value=True)
        self.gpu = Mock(return_value="Tesla T4")
        self.settings = SimpleNamespace(perf=SimpleNamespace(page_batch_size=4))
        self.vlm = SimpleNamespace(
            scale=2, model_spec=SimpleNamespace(extra_generation_config={})
        )
        self.preset = Mock(return_value=self.vlm)
        self.doclang = Mock()
        self.engine = Mock()
        self.pipeline = Mock()
        self.accelerator = Mock()
        self.pdf_format = Mock()
        self.image_format = Mock()
        self.converter = Mock()
        self.converter_type = Mock(return_value=self.converter)
        self.vlm_pipeline = type("VlmPipeline", (), {})
        exports = {
            "torch": module(
                "torch",
                cuda=SimpleNamespace(is_available=self.cuda, get_device_name=self.gpu),
            ),
            "docling": module("docling"),
            "docling.datamodel": module("docling.datamodel"),
            "docling.datamodel.accelerator_options": module(
                "accelerator",
                AcceleratorDevice=SimpleNamespace(CUDA="cuda"),
                AcceleratorOptions=self.accelerator,
            ),
            "docling.datamodel.base_models": module(
                "base_models", InputFormat=SimpleNamespace(PDF="pdf", IMAGE="image")
            ),
            "docling.datamodel.pipeline_options": module(
                "pipeline_options",
                DocLangOptions=self.doclang,
                VlmConvertOptions=SimpleNamespace(from_preset=self.preset),
                VlmPipelineOptions=self.pipeline,
            ),
            "docling.datamodel.settings": module("settings", settings=self.settings),
            "docling.datamodel.vlm_engine_options": module(
                "engine_options", TransformersVlmEngineOptions=self.engine
            ),
            "docling.document_converter": module(
                "converter",
                DocumentConverter=self.converter_type,
                PdfFormatOption=self.pdf_format,
                ImageFormatOption=self.image_format,
            ),
            "docling.pipeline": module("docling.pipeline"),
            "docling.pipeline.vlm_pipeline": module(
                "vlm_pipeline", VlmPipeline=self.vlm_pipeline
            ),
        }
        self.enterContext(patch.dict(sys.modules, exports))
        self.enterContext(contextlib.redirect_stdout(io.StringIO()))

    def test_exact_model_float32_single_page_and_pdf_initialization(self):
        self.assertIs(job.build_converter(plan(), 600), self.converter)
        self.assertEqual(self.preset.call_args.args, ("granite_docling_v2_2b",))
        arguments = self.engine.call_args.kwargs
        self.assertEqual(arguments["device"], "cuda")
        self.assertEqual(arguments["torch_dtype"], "float32")
        for name in ("quantized", "load_in_8bit", "compile_model"):
            self.assertFalse(arguments[name])
        self.assertEqual(self.settings.perf.page_batch_size, 1)
        self.assertEqual(self.vlm.scale, 2)
        self.assertEqual(self.vlm.model_spec.extra_generation_config["max_time"], 600.0)
        self.converter.initialize_pipeline.assert_called_once_with("pdf")
        self.assertIs(
            self.pdf_format.call_args.kwargs["pipeline_cls"], self.vlm_pipeline
        )
        self.assertFalse(self.accelerator.call_args.kwargs["cuda_use_flash_attention2"])

    def test_image_pipeline_uses_scale_one(self):
        job.build_converter(plan("image", count=1), 180)
        self.assertEqual(self.vlm.scale, 1)
        self.image_format.assert_called_once()
        self.pdf_format.assert_not_called()
        self.converter.initialize_pipeline.assert_called_once_with("image")

    def test_preflight_selected_scale_and_supported_tasks_reach_inference(self):
        selected = plan("image", count=1, scale=300 / 72, tasks="table,layout")
        job.build_converter(selected, 180)
        self.assertAlmostEqual(self.vlm.scale, 300 / 72)
        self.assertEqual(self.vlm.batch_size, 1)
        self.doclang.assert_called_once_with(tasks=("table", "layout"))

    def test_cuda_and_t4_never_fall_back(self):
        self.cuda.return_value = False
        with self.assertRaisesRegex(RuntimeError, "no CPU fallback"):
            job.build_converter(plan(), 600)
        self.cuda.return_value = True
        self.gpu.return_value = "NVIDIA A100"
        with self.assertRaisesRegex(RuntimeError, "T4 GPU is required"):
            job.build_converter(plan(), 600)
        self.converter_type.assert_not_called()


def result(text="Extracted text", status="success", raw="<doclang>text</doclang>"):
    response = SimpleNamespace(text=raw)
    page = SimpleNamespace(predictions=SimpleNamespace(vlm_response=response))
    document = SimpleNamespace(export_to_markdown=lambda: text)
    return SimpleNamespace(status=status, document=document, pages=[page])


class JobTests(LocalFiles):
    def setUp(self):
        super().setUp()
        self.inspect = self.enterContext(
            patch.object(
                job,
                "inspect_source",
                side_effect=lambda source, pages, tasks, pipeline, layout: plan(
                    pages=pages, tasks=tasks
                ),
            )
        )
        self.enterContext(
            patch.object(
                job,
                "export_markdown",
                side_effect=lambda document, **kwargs: document.export_to_markdown(),
            )
        )
        self.converter = Mock()
        self.converter.convert.side_effect = (
            lambda source, page_range, raises_on_error: result(f"Page {page_range[0]}")
        )
        self.build = self.enterContext(
            patch.object(job, "build_converter", return_value=self.converter)
        )
        exports = {
            "docling": module("docling"),
            "docling.datamodel": module("docling.datamodel"),
            "docling.datamodel.base_models": module(
                "base_models", ConversionStatus=SimpleNamespace(SUCCESS="success")
            ),
        }
        self.enterContext(patch.dict(sys.modules, exports))

    def run_job(self, **kwargs):
        return job.run_job(self.source, self.output_root, "weekly_profile", **kwargs)

    def test_all_pages_one_model_flat_directory_content_only(self):
        transfer = self.run_job()
        self.build.assert_called_once_with(plan(), 600)
        self.assertEqual(
            [
                call.kwargs["page_range"]
                for call in self.converter.convert.call_args_list
            ],
            [(1, 1), (2, 2), (3, 3), (4, 4)],
        )
        output = self.output_root / "weekly_profile"
        self.assertEqual(
            {path.name for path in output.iterdir()}, {"document.md", "pages"}
        )
        self.assertEqual((output / "pages/page_0002.md").read_text(), "Page 2")
        self.assertEqual(
            (output / "document.md").read_text().count("<!-- Source page"), 4
        )
        self.assertEqual(transfer.parent, self.output_root)
        self.assertFalse((self.output_root / ".weekly_profile-run.log").exists())
        with ZipFile(transfer) as archive:
            self.assertEqual(len(archive.namelist()), 5)
            self.assertEqual(
                archive.read("weekly_profile/document.md"),
                (output / "document.md").read_bytes(),
            )
            self.assertTrue(all(name.endswith(".md") for name in archive.namelist()))

    def test_content_round_trips_through_collector_without_intermediates(self):
        from scripts.collect_extraction import collect_extraction

        transfer = self.run_job(pages="2,4")
        destination = collect_extraction(
            transfer, self.root / "collected", "weekly_profile"
        )
        self.assertEqual(
            destination, self.root / "collected/weekly_profile/document.md"
        )
        self.assertEqual(
            destination.read_bytes(),
            (self.output_root / "weekly_profile/document.md").read_bytes(),
        )
        self.assertEqual(
            {path.name for path in destination.parent.iterdir()},
            {"document.md", "pages"},
        )
        self.assertEqual(
            (destination.parent / "pages/page_0004.md").read_text(), "Page 4"
        )

    def test_existing_unrelated_results_are_left_unchanged(self):
        previous = self.output_root / "weekly_profile/weekly_profile_process"
        previous.mkdir(parents=True)
        original = previous / "document.md"
        original.write_text("old image result")
        self.run_job(pages="1")
        self.assertEqual(original.read_text(), "old image result")
        with self.assertRaises(FileExistsError):
            self.run_job(pages="1")
        self.assertEqual(
            (self.output_root / "weekly_profile/document.md").read_text(),
            "<!-- Source page 1 -->\n\nPage 1\n",
        )

    def test_source_failure_log_collision_is_rejected_before_any_job(self):
        source = self.output_root / "weekly_profile/failure.log"
        source.parent.mkdir(parents=True)
        original = self.source.read_bytes()
        source.write_bytes(original)
        for failure in (None, RuntimeError("model fails")):
            with self.subTest(failure=failure):
                self.build.side_effect = failure
                with self.assertRaisesRegex(ValueError, "Source cannot"):
                    job.run_job(source, self.output_root, "weekly_profile")
                self.assertEqual(source.read_bytes(), original)
        self.build.assert_not_called()

    def test_reserved_input_suffix_is_neutralized_and_source_preserved(self):
        original = self.source.read_bytes()
        self.source = self.root / "source.dclg.xml"
        self.source.write_bytes(original)
        received = []

        def convert(source, page_range, raises_on_error):
            received.append(source)
            self.assertEqual(source.suffix, ".pdf")
            self.assertEqual(source.read_bytes(), original)
            return result("Extracted")

        self.converter.convert.side_effect = convert
        self.run_job(pages="1")
        self.assertEqual(self.source.read_bytes(), original)
        self.assertFalse(received[0].exists())

    def test_image_dispatch(self):
        self.inspect.side_effect = None
        self.inspect.return_value = plan("image", count=1)
        self.run_job()
        self.build.assert_called_once_with(plan("image", count=1), 600)

    def test_invalid_selection_logs_failure_without_loading_model(self):
        with self.assertRaises(ValueError):
            self.run_job(pages="5")
        self.assertIn(
            "outside 1..4",
            (self.output_root / "weekly_profile/failure.log").read_text(),
        )
        self.build.assert_not_called()

    def test_unsupported_tasks_fail_before_loading_a_model(self):
        with self.assertRaisesRegex(ValueError, "Tasks must"):
            self.run_job(tasks="check your work")
        self.build.assert_not_called()
        self.assertTrue((self.output_root / "weekly_profile/failure.log").exists())

    def test_failure_preserves_completed_content_and_log_but_not_combined_document(
        self,
    ):
        self.converter.convert.side_effect = [
            result("Café"),
            RuntimeError("inference failed"),
        ]
        with self.assertRaisesRegex(RuntimeError, "inference failed"):
            self.run_job(pages="1-2")
        output = self.output_root / "weekly_profile"
        self.assertEqual((output / "pages/page_0001.md").read_text(), "Café")
        self.assertIn("inference failed", (output / "failure.log").read_text())
        self.assertFalse((output / "document.md").exists())
        self.assertFalse((self.output_root / ".weekly_profile-run.log").exists())

    def test_fresh_failure_supersedes_only_the_previous_failure_log(self):
        output = self.output_root / "weekly_profile"
        output.mkdir(parents=True)
        (output / "failure.log").write_text("old failure")
        self.build.side_effect = RuntimeError("fresh failure")
        with self.assertRaisesRegex(RuntimeError, "fresh failure"):
            self.run_job()
        log = (output / "failure.log").read_text()
        self.assertIn("fresh failure", log)
        self.assertNotIn("old failure", log)

    def test_success_clears_previous_failure_log(self):
        output = self.output_root / "weekly_profile"
        output.mkdir(parents=True)
        (output / "failure.log").write_text("previous failure")
        self.run_job(pages="1")
        self.assertFalse((output / "failure.log").exists())
        self.assertFalse((self.output_root / ".weekly_profile-run.log").exists())

    def test_partial_or_truncated_output_is_rejected(self):
        for status, raw in (("partial", "<doclang>cut"), ("success", "!!!!")):
            with self.subTest(status=status):
                self.converter.convert.side_effect = None
                self.converter.convert.return_value = result(status=status, raw=raw)
                root = self.root / status
                with self.assertRaisesRegex(RuntimeError, "incomplete"):
                    job.run_job(self.source, root, "weekly_profile", pages="1")
                self.assertFalse((root / "weekly_profile/document.md").exists())
                self.assertTrue((root / "weekly_profile/failure.log").is_file())

    def test_blank_pages_allowed_but_no_empty_final_content(self):
        self.converter.convert.side_effect = [result(""), result("Text")]
        transfer = self.run_job(pages="1-2")
        self.assertTrue(transfer.is_file())
        self.converter.convert.side_effect = [result("")]
        with self.assertRaisesRegex(RuntimeError, "no Markdown"):
            job.run_job(self.source, self.root / "other", "blank", pages="1")
        self.assertFalse((self.root / "other/blank/document.md").exists())
        self.assertTrue((self.root / "other/blank/failure.log").is_file())

    def test_main_derives_project_when_omitted(self):
        with (
            patch.dict(
                os.environ, {"DOCLING_INPUT": "/content/Weekly Profile.pdf"}, clear=True
            ),
            patch.object(job, "run_job") as run,
        ):
            job.main()
        self.assertEqual(run.call_args.kwargs["project"], "weekly_profile")
        self.assertEqual(run.call_args.kwargs["pages"], "all")

    def test_main_needs_only_source_and_project(self):
        environment = {
            "DOCLING_INPUT": "/content/a file;data.pdf",
            "DOCLING_PROJECT": "weekly_profile",
        }
        with (
            patch.dict(os.environ, environment, clear=True),
            patch.object(job, "run_job") as run,
        ):
            job.main()
        run.assert_called_once_with(
            source=Path(environment["DOCLING_INPUT"]),
            output_root=Path("/content/pdf"),
            project="weekly_profile",
            pages="all",
            page_seconds=600,
            tasks="full",
            pipeline="vlm",
            diagnostics=False,
            layout=None,
        )


if __name__ == "__main__":
    unittest.main()
