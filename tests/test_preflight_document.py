import contextlib
import io
import json
import unittest
from unittest.mock import patch

import pypdfium2
from PIL import Image

from scripts import extract_document as job
from scripts import preflight_document as preflight
from tests.test_extract_document import LocalFiles


class PreflightTests(LocalFiles):
    def image(self, *, size=(80, 40), dpi=None, orientation=None, kind="PNG"):
        options = {}
        if dpi is not None:
            options["dpi"] = dpi
        if orientation is not None:
            exif = Image.Exif()
            exif[274] = orientation
            options["exif"] = exif
        with Image.new("RGB", size) as image:
            image.save(self.source, format=kind, **options)

    def test_high_dpi_changes_inference_scale_without_downsampling_or_source_edits(
        self,
    ):
        self.image(dpi=(300, 300))
        original = self.source.read_bytes()
        plan = job.inspect_source(self.source)
        self.assertAlmostEqual(plan.scale, 300 / 72, places=4)
        self.assertEqual(plan.pages[0].render_pixels, (80, 40))
        self.assertEqual(self.source.read_bytes(), original)
        self.assertIsNone(plan.pages[0].native_text_chars)
        self.assertEqual(plan.prompt, "<doclang>")

    def test_exif_orientation_and_unequal_dpi_keep_physical_aspect_without_downsampling(
        self,
    ):
        self.image(dpi=(300, 150), orientation=6, kind="JPEG")
        plan = job.inspect_source(self.source)
        self.assertEqual(plan.image_orientation, 6)
        self.assertEqual(plan.image_dpi, (300, 150))
        self.assertAlmostEqual(plan.scale, 300 / 72)
        self.assertEqual(plan.pages[0].render_pixels, (80, 80))
        self.assertEqual(plan.pages[0].size_points, (19.2, 19.2))

    def test_missing_or_placeholder_dpi_uses_72_and_honors_orientation(self):
        for dpi in (None, (1, 1), (0, 0)):
            with self.subTest(dpi=dpi):
                self.image(dpi=dpi, orientation=8, kind="JPEG")
                plan = job.inspect_source(self.source)
                self.assertEqual(plan.scale, 1)
                self.assertEqual(plan.image_dpi, (72, 72))
                self.assertEqual(plan.pages[0].render_pixels, (40, 80))

    def test_mixed_pdf_geometry_and_selection_do_not_trigger_task_filtering(self):
        pdf = pypdfium2.PdfDocument.new()
        try:
            for width, height in ((300, 600), (600, 300)):
                page = pdf.new_page(width, height)
                page.close()
            pdf.save(str(self.source))
        finally:
            pdf.close()
        plan = job.inspect_source(self.source)
        self.assertEqual(plan.page_count, 2)
        self.assertEqual(
            [p.render_pixels for p in plan.pages], [(600, 1200), (1200, 600)]
        )
        self.assertIsNone(plan.tasks)
        selected = job.inspect_source(self.source, pages="2", tasks="table,layout")
        self.assertEqual([p.number for p in selected.pages], [2])
        self.assertEqual(selected.prompt, "<doclang> [<table>, <layout>]")
        with self.assertRaises(ValueError):
            job.inspect_source(self.source, pages="3")

    def test_only_exact_model_supported_task_vocabulary_is_accepted(self):
        self.assertIsNone(job.parse_tasks("full"))
        self.assertEqual(job.parse_tasks("table, layout,table"), ("table", "layout"))
        self.assertEqual(job.parse_tasks("detailed"), ("detailed",))
        for invalid in (
            "",
            "full,table",
            "caption",
            "classification",
            "check your work",
            "<table>",
        ):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                job.parse_tasks(invalid)

    def test_local_cli_selects_defaults_and_writes_no_outputs(self):
        self.image(dpi=(300, 300))
        output = self.root / "collected"
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            preflight.main([str(self.source), "--output-root", str(output)])
        report = json.loads(stdout.getvalue())
        self.assertEqual(report["project"], "weekly_profile")
        self.assertEqual(report["output"], str(output / "weekly_profile"))
        self.assertAlmostEqual(report["scale"], 300 / 72, places=4)
        self.assertEqual(report["prompt"], "<doclang>")
        self.assertFalse(output.exists())

    def test_cli_override_and_requested_tasks_propagate(self):
        self.image()
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            preflight.main(
                [
                    str(self.source),
                    "--project",
                    "another_project",
                    "--output-root",
                    str(self.root / "out"),
                    "--tasks",
                    "table,layout",
                ]
            )
        report = json.loads(stdout.getvalue())
        self.assertEqual(report["project"], "another_project")
        self.assertEqual(report["tasks"], ["table", "layout"])

    def test_existing_content_is_blocked_before_inspection_and_is_unchanged(self):
        output = self.root / "out/weekly_profile"
        output.mkdir(parents=True)
        document = output / "document.md"
        document.write_text("Existing extraction")
        with (
            patch.object(preflight, "inspect_source") as inspect,
            self.assertRaises(SystemExit) as error,
        ):
            preflight.main([str(self.source), "--output-root", str(output.parent)])
        self.assertEqual(error.exception.code, 2)
        inspect.assert_not_called()
        self.assertEqual(document.read_text(), "Existing extraction")

    def test_output_root_and_ancestors_must_be_directories(self):
        self.image()
        blocked = self.root / "not_a_directory"
        blocked.write_text("unchanged")
        for output in (blocked, blocked / "nested/out"):
            with self.subTest(output=output), self.assertRaises(SystemExit) as error:
                preflight.main([str(self.source), "--output-root", str(output)])
            self.assertEqual(error.exception.code, 2)
        self.assertEqual(blocked.read_text(), "unchanged")

    def test_source_cannot_occupy_the_failure_log_path(self):
        source = self.root / "out/weekly_profile/failure.log"
        source.parent.mkdir(parents=True)
        with Image.new("RGB", (80, 40)) as image:
            image.save(source, format="PNG")
        original = source.read_bytes()
        with self.assertRaises(SystemExit) as error:
            preflight.main(
                [
                    str(source),
                    "--project",
                    "weekly_profile",
                    "--output-root",
                    str(source.parent.parent),
                ]
            )
        self.assertEqual(error.exception.code, 2)
        self.assertEqual(source.read_bytes(), original)

    def test_reserved_suffix_uses_temporary_canonical_name_with_identical_bytes(self):
        self.image(dpi=(300, 300))
        original = self.source.read_bytes()
        for suffix in (".dclx", ".DCLG", ".dclg.xml"):
            with self.subTest(suffix=suffix):
                source = self.root / ("source" + suffix)
                source.write_bytes(original)
                with job.conversion_source(source, "image", self.root) as canonical:
                    self.assertEqual(canonical.suffix, ".png")
                    self.assertEqual(canonical.read_bytes(), original)
                    self.assertEqual(
                        job.inspect_source(canonical).pages[0].render_pixels, (80, 40)
                    )
                self.assertFalse(canonical.exists())
                self.assertEqual(source.read_bytes(), original)
                with (
                    self.assertRaisesRegex(RuntimeError, "simulated"),
                    job.conversion_source(source, "image", self.root) as canonical,
                ):
                    raise RuntimeError("simulated")
                self.assertFalse(canonical.exists())
                self.assertEqual(source.read_bytes(), original)

    def test_invalid_pages_and_tasks_do_not_require_docling_or_a_model(self):
        self.image()
        for flag, value in (("--pages", "2"), ("--tasks", "classification")):
            with self.subTest(flag=flag), self.assertRaises(SystemExit) as error:
                preflight.main(
                    [
                        str(self.source),
                        "--output-root",
                        str(self.root / "out"),
                        flag,
                        value,
                    ]
                )
            self.assertEqual(error.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
