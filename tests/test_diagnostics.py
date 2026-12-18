import json
import os
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch
from zipfile import ZipFile

from docling_core.types.doc import DocItemLabel, DoclingDocument

from scripts import extract_document as job
from tests.test_extract_document import LocalFiles, module


class DiagnosticTests(LocalFiles):
    def setUp(self):
        super().setUp()
        self.document = DoclingDocument(name="diagnostic_page")
        self.document.add_text(label=DocItemLabel.PARAGRAPH, text="Preserved text")
        self.converter = Mock()
        self.build = self.enterContext(
            patch.object(job, "build_converter", return_value=self.converter)
        )
        self.inspect = self.enterContext(patch.object(job, "inspect_source"))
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

    def configure(
        self,
        pipeline="standard",
        raw="<doclang>Preserved text</doclang>",
        status="success",
    ):
        self.inspect.return_value = job.ExtractionPlan(
            "pdf",
            1,
            (job.PageInfo(1, (300, 600), 0, 14, None),),
            None if pipeline == "standard" else 2.0,
            None,
            pipeline=pipeline,
        )
        predictions = SimpleNamespace(
            vlm_response=None if pipeline == "standard" else SimpleNamespace(text=raw),
            model_dump_json=lambda **kwargs: json.dumps({"layout": {"clusters": []}}),
        )
        page = SimpleNamespace(
            predictions=predictions,
            parsed_page=SimpleNamespace(
                model_dump_json=lambda **kwargs: '{"word_cells": []}'
            ),
        )
        self.converter.convert.return_value = SimpleNamespace(
            status=status, document=self.document, pages=[page], errors=[]
        )

    def run_job(self, **kwargs):
        return job.run_job(self.source, self.output_root, "diagnostic_test", **kwargs)

    def test_opt_in_standard_evidence_is_separate_from_content(self):
        self.configure()
        transfer = self.run_job(pipeline="standard", diagnostics=True)
        diagnostic = self.output_root / ".diagnostic_test-diagnostics.zip"
        with ZipFile(diagnostic) as archive:
            self.assertEqual(
                set(archive.namelist()),
                {
                    "pages/page_0001.json",
                    "pages/page_0001.predictions.json",
                    "pages/page_0001.native.json",
                    "run.log",
                },
            )
            captured = DoclingDocument.model_validate_json(
                archive.read("pages/page_0001.json")
            )
            self.assertEqual(captured.model_dump(), self.document.model_dump())
            self.assertEqual(
                json.loads(archive.read("pages/page_0001.predictions.json")),
                {"layout": {"clusters": []}},
            )
            self.assertEqual(
                json.loads(archive.read("pages/page_0001.native.json")),
                {"word_cells": []},
            )
            self.assertIn("TRANSFER_READY", archive.read("run.log").decode())
        with ZipFile(transfer) as archive:
            self.assertEqual(
                set(archive.namelist()),
                {"diagnostic_test/document.md", "diagnostic_test/pages/page_0001.md"},
            )
        self.assertEqual(
            {p.name for p in (self.output_root / "diagnostic_test").iterdir()},
            {"document.md", "pages"},
        )
        self.assertFalse(
            any(
                p.is_dir() and p.name.startswith(".diagnostic_test-diagnostics-")
                for p in self.output_root.iterdir()
            )
        )

    def test_vlm_raw_response_and_recognized_document_are_both_retained(self):
        raw = "<doclang>Preserved text</doclang>"
        self.configure(pipeline="vlm", raw=raw)
        self.run_job(diagnostics=True)
        with ZipFile(self.output_root / ".diagnostic_test-diagnostics.zip") as archive:
            self.assertEqual(archive.read("pages/page_0001.doclang").decode(), raw)
            self.assertEqual(
                json.loads(archive.read("pages/page_0001.json"))["schema_name"],
                "DoclingDocument",
            )

    def test_failed_generation_retains_evidence_and_full_traceback(self):
        self.configure(pipeline="vlm", raw="<doclang>cut")
        with self.assertRaisesRegex(RuntimeError, "incomplete"):
            self.run_job(diagnostics=True)
        with ZipFile(self.output_root / ".diagnostic_test-diagnostics.zip") as archive:
            self.assertEqual(archive.read("pages/page_0001.doclang"), b"<doclang>cut")
            self.assertIn("RuntimeError", archive.read("run.log").decode())
            self.assertIn("incomplete", archive.read("run.log").decode())
        output = self.output_root / "diagnostic_test"
        self.assertTrue((output / "failure.log").exists())
        self.assertFalse((output / "document.md").exists())

    def test_existing_evidence_is_never_overwritten(self):
        self.output_root.mkdir(parents=True)
        diagnostic = self.output_root / ".diagnostic_test-diagnostics.zip"
        diagnostic.write_bytes(b"existing evidence")
        with self.assertRaises(FileExistsError):
            self.run_job(diagnostics=True)
        self.assertEqual(diagnostic.read_bytes(), b"existing evidence")
        self.inspect.assert_not_called()
        self.build.assert_not_called()

    def test_released_native_page_is_optional_but_predictions_are_retained(self):
        self.configure()
        self.converter.convert.return_value.pages[0].parsed_page = None
        self.run_job(pipeline="standard", diagnostics=True)
        with ZipFile(self.output_root / ".diagnostic_test-diagnostics.zip") as archive:
            self.assertNotIn("pages/page_0001.native.json", archive.namelist())
            self.assertIn("pages/page_0001.predictions.json", archive.namelist())
            self.assertIn("pages/page_0001.json", archive.namelist())

    def test_diagnostics_are_disabled_by_default(self):
        self.configure()
        self.run_job(pipeline="standard")
        self.assertFalse(
            (self.output_root / ".diagnostic_test-diagnostics.zip").exists()
        )

    def test_main_rejects_ambiguous_diagnostic_flag_before_job(self):
        with (
            patch.dict(
                os.environ,
                {"DOCLING_INPUT": str(self.source), "DOCLING_DIAGNOSTICS": "yes"},
                clear=True,
            ),
            patch.object(job, "run_job") as run,
            self.assertRaisesRegex(ValueError, "0 or 1"),
        ):
            job.main()
        run.assert_not_called()


if __name__ == "__main__":
    unittest.main()
