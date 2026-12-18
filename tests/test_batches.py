"""Offline batch planning, single-pipeline ownership, and publication contracts."""

import contextlib
import io
import json
import os
import sys
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from zipfile import ZipFile

from scripts import extract_document as job
from scripts import preflight_document as preflight
from tests import test_extract_document as legacy
from tests import test_standard_pipeline as standard


def tree(root):
    """Include empty directories as well as file bytes in preservation checks."""
    return {
        str(path.relative_to(root)): None if path.is_dir() else path.read_bytes()
        for path in root.rglob("*")
    }


class BatchSyntaxTests(unittest.TestCase):
    def test_labels_and_page_specs_preserve_declared_batch_order(self):
        self.assertEqual(
            job.parse_batches("early=6-8;charts=330-332;diagrams=222,440"),
            [("early", "6-8"), ("charts", "330-332"), ("diagrams", "222,440")],
        )
        self.assertEqual(
            job.parse_batches(" early = 6-8 ; charts = 330-332 "),
            [("early", "6-8"), ("charts", "330-332")],
        )
        self.assertEqual(job.parse_batches("whole=all"), [("whole", "all")])

    def test_empty_malformed_duplicate_and_unsafe_labels_are_rejected(self):
        for spec in (
            "",
            " ",
            ";",
            "early=1;",
            ";early=1",
            "early=1;;late=2",
            "early",
            "=1",
            "early=",
            "early=   ",
            "early=1=2",
            "early=1;early=2",
            "Early=1",
            "../early=1",
            "a/b=1",
            "a\\b=1",
            "a__b=1",
            "_hidden=1",
            "two words=1",
        ):
            with self.subTest(spec=spec), self.assertRaises(ValueError):
                job.parse_batches(spec)


class LocalPdf(legacy.LocalFiles):
    def setUp(self):
        super().setUp()
        import pypdfium2

        pdf = pypdfium2.PdfDocument.new()
        try:
            for _ in range(6):
                page = pdf.new_page(300, 600)
                page.close()
            pdf.save(str(self.source))
        finally:
            pdf.close()
        self.original = self.source.read_bytes()


class BatchPlanningTests(LocalPdf):
    def setUp(self):
        super().setUp()
        self.build = self.enterContext(patch.object(job, "build_converter"))

    def test_plans_preserve_batch_order_but_sort_source_pages_without_writes(self):
        before = tree(self.root)
        planned = job.plan_batches(
            self.source,
            self.output_root,
            "pilot",
            [("late", "6,4"), ("early", "1-2")],
            tasks="detailed",
        )
        self.assertEqual(
            [(project, pages) for project, pages, _ in planned],
            [("pilot_late", "6,4"), ("pilot_early", "1-2")],
        )
        self.assertEqual(
            [[page.number for page in plan.pages] for _, _, plan in planned],
            [[4, 6], [1, 2]],
        )
        for _, _, plan in planned:
            self.assertIsInstance(plan, job.ExtractionPlan)
            self.assertEqual(plan.page_count, 6)
            self.assertEqual(plan.pipeline, "vlm")
            self.assertEqual(plan.scale, 2.0)
            self.assertEqual(plan.tasks, ("detailed",))
        self.assertEqual(tree(self.root), before)
        self.build.assert_not_called()

    def test_standard_layout_and_tasks_are_planned_without_models(self):
        planned = job.plan_batches(
            self.source,
            self.output_root,
            "pilot",
            [("tables", "2")],
            pipeline="standard",
            layout="layout_egret_large",
        )
        plan = planned[0][2]
        self.assertEqual(plan.pipeline, "standard")
        self.assertEqual(plan.layout_preset, "layout_egret_large")
        self.assertIsNone(plan.scale)
        self.assertIsNone(plan.tasks)
        self.assertFalse(self.output_root.exists())
        self.assertEqual(self.source.read_bytes(), self.original)
        self.build.assert_not_called()

    def test_all_selections_and_labels_are_validated_before_any_batch_output(self):
        invalid_batches = (
            [],
            [("early", "1"), ("early", "2")],
            [("early", "1"), ("../late", "2")],
            [("early", "1-2"), ("late", "2-3")],
            [("early", "all"), ("late", "6")],
            [("early", "1"), ("late", "7")],
            [("early", "1"), ("late", "0")],
            [("early", "1"), ("late", "4-3")],
            [("early", "1"), ("late", "3,3")],
            [("early", "1"), ("late", "2, 3")],
            [("early", "1"), ("late", "")],
        )
        for batches in invalid_batches:
            with self.subTest(batches=batches):
                before = tree(self.root)
                with self.assertRaises(ValueError):
                    job.run_batches(self.source, self.output_root, "pilot", batches)
                self.assertEqual(tree(self.root), before)
        self.build.assert_not_called()

    def test_later_collision_blocks_every_batch_and_preserves_evidence(self):
        for index, (relative, directory, diagnostics) in enumerate(
            (
                ("pilot_late/document.md", False, False),
                ("pilot_late/pages", True, False),
                ("pilot_late/pages", False, False),
                ("pilot_late/assets", True, False),
                ("pilot_late/assets", False, False),
                ("pilot_late/failure.log", True, False),
                (".pilot_late-transfer.zip", False, False),
                (".pilot_late-run.log", False, False),
                (".pilot_late-diagnostics.zip", False, True),
            )
        ):
            with self.subTest(relative=relative):
                output_root = self.root / f"blocked_{index}"
                blocker = output_root / relative
                blocker.parent.mkdir(parents=True, exist_ok=True)
                if directory:
                    blocker.mkdir()
                else:
                    blocker.write_bytes(b"existing evidence must survive")
                before = tree(self.root)
                with self.assertRaises(FileExistsError):
                    job.run_batches(
                        self.source,
                        output_root,
                        "pilot",
                        [("early", "1"), ("late", "2")],
                        diagnostics=diagnostics,
                    )
                self.assertEqual(tree(self.root), before)
        self.build.assert_not_called()

    def test_source_failure_log_collision_in_later_batch_is_non_destructive(self):
        source = self.output_root / "pilot_late/failure.log"
        source.parent.mkdir(parents=True)
        source.write_bytes(self.original)
        before = tree(self.root)
        with self.assertRaises(ValueError):
            job.run_batches(
                source, self.output_root, "pilot", [("early", "1"), ("late", "2")]
            )
        self.assertEqual(tree(self.root), before)
        self.build.assert_not_called()

    def test_non_directory_output_ancestor_is_rejected_without_writes(self):
        blocker = self.root / "blocked"
        blocker.write_bytes(b"unchanged")
        before = tree(self.root)
        with self.assertRaises(FileExistsError):
            job.plan_batches(
                self.source, blocker / "nested/pdf", "pilot", [("early", "1")]
            )
        self.assertEqual(tree(self.root), before)
        self.build.assert_not_called()

    def test_job_paths_are_pure_and_share_output_and_scratch_guards(self):
        before = tree(self.root)
        self.assertEqual(
            job.job_paths(self.source, self.output_root, "pilot_early"),
            (
                self.output_root / "pilot_early",
                self.output_root / ".pilot_early-transfer.zip",
                self.output_root / ".pilot_early-run.log",
            ),
        )
        self.assertEqual(tree(self.root), before)
        self.output_root.mkdir()
        evidence = self.output_root / ".pilot_early-diagnostics.zip"
        evidence.write_bytes(b"retained diagnostics")
        with self.assertRaises(FileExistsError):
            job.job_paths(
                self.source, self.output_root, "pilot_early", diagnostics=True
            )
        self.assertEqual(evidence.read_bytes(), b"retained diagnostics")
        self.build.assert_not_called()


class LoadedPipelineTests(unittest.TestCase):
    def test_lazy_get_builds_once_despite_different_selected_pages_and_geometry(self):
        holder = job.LoadedPipeline()
        first = legacy.plan(pages="1")
        second = replace(
            legacy.plan(count=10, pages="8-10"),
            pages=(job.PageInfo(8, (600, 300), 90, 27, (1200, 600)),),
        )
        with patch.object(job, "build_converter") as build:
            build.assert_not_called()
            self.assertIs(holder.get(first, 600), build.return_value)
            self.assertIs(holder.get(second, 600), build.return_value)
            self.assertIs(holder.get(first, 600), build.return_value)
            build.assert_called_once_with(first, 600)

    def test_every_model_configuration_dimension_rejects_reinitialization(self):
        base = legacy.plan(pages="1")
        standard_base = standard.standard_plan((1,))
        changes = (
            (base, replace(base, kind="image"), 600),
            (base, replace(base, scale=3.0), 600),
            (base, replace(base, tasks=("detailed",)), 600),
            (base, standard_base, 600),
            (base, base, 180),
            (
                standard_base,
                replace(standard_base, layout_preset="layout_egret_large"),
                600,
            ),
        )
        for first, changed, seconds in changes:
            with self.subTest(changed=changed, seconds=seconds):
                holder = job.LoadedPipeline()
                with patch.object(job, "build_converter") as build:
                    holder.get(first, 600)
                    with self.assertRaises(ValueError):
                        holder.get(changed, seconds)
                    build.assert_called_once_with(first, 600)

    def test_omitted_and_explicit_default_standard_layout_are_compatible(self):
        implicit = standard.standard_plan((1,))
        explicit = replace(
            standard.standard_plan((2,)), layout_preset="layout_heron_default"
        )
        for first, second in ((implicit, explicit), (explicit, implicit)):
            with self.subTest(first=first):
                holder = job.LoadedPipeline()
                with patch.object(job, "build_converter") as build:
                    converter = holder.get(first, 600)
                    self.assertIs(holder.get(second, 600), converter)
                    build.assert_called_once_with(first, 600)

    def test_invalidate_is_permanent_before_or_after_loading(self):
        for initialized in (False, True):
            with self.subTest(initialized=initialized):
                holder = job.LoadedPipeline()
                with patch.object(job, "build_converter") as build:
                    if initialized:
                        holder.get(legacy.plan(), 600)
                    holder.invalidate()
                    for _ in range(2):
                        with self.assertRaises((RuntimeError, ValueError)):
                            holder.get(legacy.plan(), 600)
                    self.assertEqual(build.call_count, int(initialized))

    def test_initialization_failure_poisoning_prevents_retry(self):
        holder = job.LoadedPipeline()
        with patch.object(
            job, "build_converter", side_effect=RuntimeError("init failed")
        ) as build:
            with self.assertRaises(RuntimeError):
                holder.get(legacy.plan(), 600)
            build.side_effect = None
            for selected in (legacy.plan(), legacy.plan(pages="2")):
                with self.assertRaises((RuntimeError, ValueError)):
                    holder.get(selected, 600)
            build.assert_called_once()


class BatchExecutionTests(LocalPdf):
    def setUp(self):
        super().setUp()
        # Mock only the Torch/full-Docling model boundary. Planning, the holder,
        # build_converter, serialization, publication, and ZIP creation stay real.
        standard.StandardConverterTests.setUp(self)
        sys.modules["docling.datamodel.base_models"].ConversionStatus = SimpleNamespace(
            SUCCESS="success"
        )
        self.vlm_preset.return_value = SimpleNamespace(
            model_spec=SimpleNamespace(extra_generation_config={})
        )
        self.converter.convert.side_effect = self.convert_page
        self.build = self.enterContext(
            patch.object(job, "build_converter", wraps=job.build_converter)
        )

    def convert_page(self, source, page_range, raises_on_error):
        from docling_core.types.doc import DocItemLabel, DoclingDocument

        self.assertEqual(source.read_bytes(), self.original)
        self.assertTrue(raises_on_error)
        number = page_range[0]
        document = DoclingDocument(name=f"source_page_{number}")
        document.add_text(label=DocItemLabel.PARAGRAPH, text=f"Café page {number}")
        predictions = SimpleNamespace(
            model_dump_json=lambda **kwargs: '{"layout": {"clusters": []}}'
        )
        if not self.options.called:
            predictions.vlm_response = SimpleNamespace(text="<doclang>text</doclang>")
        return SimpleNamespace(
            status="success",
            document=document,
            pages=[SimpleNamespace(page_no=number, predictions=predictions)],
            errors=[],
        )

    def assert_batch(self, project, numbers, transfer):
        output = self.output_root / project
        expected = (
            "\n\n".join(
                f"<!-- Source page {number} -->\n\nCafé page {number}"
                for number in numbers
            )
            + "\n"
        )
        self.assertEqual((output / "document.md").read_text(), expected)
        self.assertEqual(
            {path.name for path in output.iterdir()}, {"document.md", "pages"}
        )
        names = {f"page_{number:04d}.md" for number in numbers}
        self.assertEqual({path.name for path in (output / "pages").iterdir()}, names)
        self.assertEqual(transfer, self.output_root / f".{project}-transfer.zip")
        with ZipFile(transfer) as archive:
            self.assertEqual(
                set(archive.namelist()),
                {
                    f"{project}/document.md",
                    *(f"{project}/pages/{name}" for name in names),
                },
            )
            for name in archive.namelist():
                self.assertEqual(
                    archive.read(name), (self.output_root / name).read_bytes()
                )
        self.assertFalse((self.output_root / f".{project}-run.log").exists())

    def test_three_completed_vlm_batches_initialize_one_converter(self):
        with patch.object(job, "run_job", wraps=job.run_job) as run:
            transfers = job.run_batches(
                self.source,
                self.output_root,
                "pilot",
                [("early", "1-2"), ("charts", "6,4"), ("diagrams", "3,5")],
                tasks="detailed",
            )
        self.assertEqual(len(transfers), 3)
        for project, pages, transfer in zip(
            ("pilot_early", "pilot_charts", "pilot_diagrams"),
            ((1, 2), (4, 6), (3, 5)),
            transfers,
            strict=True,
        ):
            self.assert_batch(project, pages, transfer)
        self.build.assert_called_once()
        self.converter_type.assert_called_once()
        self.converter.initialize_pipeline.assert_called_once_with("pdf")
        self.assertEqual(self.build.call_args.args[0].tasks, ("detailed",))
        self.assertEqual(self.build.call_args.args[1], 600)
        holders = [call.kwargs["loaded_pipeline"] for call in run.call_args_list]
        self.assertEqual(len(holders), 3)
        self.assertIsInstance(holders[0], job.LoadedPipeline)
        self.assertTrue(all(holder is holders[0] for holder in holders))
        self.assertEqual(
            [
                call.kwargs["page_range"]
                for call in self.converter.convert.call_args_list
            ],
            [(1, 1), (2, 2), (4, 4), (6, 6), (3, 3), (5, 5)],
        )
        self.assertEqual(self.source.read_bytes(), self.original)

    def test_standard_batches_share_pipeline_without_vlm_predictions(self):
        transfers = job.run_batches(
            self.source,
            self.output_root,
            "pilot",
            [("early", "1"), ("late", "6")],
            pipeline="standard",
            layout="layout_egret_large",
            page_seconds=180,
        )
        self.assert_batch("pilot_early", (1,), transfers[0])
        self.assert_batch("pilot_late", (6,), transfers[1])
        self.build.assert_called_once()
        self.converter.initialize_pipeline.assert_called_once_with("pdf")
        self.layout.assert_called_once_with(
            "layout_egret_large", engine_options=self.engine.return_value
        )
        self.vlm_preset.assert_not_called()
        self.assertEqual(self.source.read_bytes(), self.original)

    def test_opt_in_diagnostics_remain_separate_for_each_completed_batch(self):
        transfers = job.run_batches(
            self.source,
            self.output_root,
            "pilot",
            [("early", "1"), ("late", "6")],
            diagnostics=True,
        )
        for project, number, transfer in zip(
            ("pilot_early", "pilot_late"), (1, 6), transfers, strict=True
        ):
            self.assert_batch(project, (number,), transfer)
            with ZipFile(self.output_root / f".{project}-diagnostics.zip") as archive:
                self.assertEqual(
                    set(archive.namelist()),
                    {
                        f"pages/page_{number:04d}.json",
                        f"pages/page_{number:04d}.predictions.json",
                        f"pages/page_{number:04d}.doclang",
                        "run.log",
                    },
                )
        self.build.assert_called_once()
        self.converter.initialize_pipeline.assert_called_once()

    def test_later_failure_preserves_first_batch_and_poisons_shared_holder(self):
        def fail_on_four(source, page_range, raises_on_error):
            if page_range == (4, 4):
                raise RuntimeError("inference failed")
            return self.convert_page(source, page_range, raises_on_error)

        self.converter.convert.side_effect = fail_on_four
        with (
            patch.object(job, "run_job", wraps=job.run_job) as run,
            self.assertRaises(RuntimeError),
        ):
            job.run_batches(
                self.source,
                self.output_root,
                "pilot",
                [("early", "1-2"), ("charts", "3-4"), ("later", "5-6")],
            )
        self.assert_batch(
            "pilot_early", (1, 2), self.output_root / ".pilot_early-transfer.zip"
        )
        partial = self.output_root / "pilot_charts"
        self.assertEqual((partial / "pages/page_0003.md").read_text(), "Café page 3")
        self.assertTrue((partial / "failure.log").is_file())
        self.assertFalse((partial / "document.md").exists())
        self.assertFalse((partial / "pages/page_0004.md").exists())
        self.assertFalse((self.output_root / ".pilot_charts-transfer.zip").exists())
        self.assertFalse((self.output_root / "pilot_later").exists())
        self.assertFalse((self.output_root / ".pilot_later-run.log").exists())
        self.assertEqual(run.call_count, 2)
        holder = run.call_args.kwargs["loaded_pipeline"]
        with self.assertRaises((RuntimeError, ValueError)):
            holder.get(job.inspect_source(self.source, "5-6"), 600)
        self.build.assert_called_once()
        self.converter.initialize_pipeline.assert_called_once()
        self.assertEqual(self.converter.convert.call_count, 4)
        self.assertEqual(self.source.read_bytes(), self.original)

    def test_initialization_failure_does_not_retry_or_start_later_batch(self):
        self.converter.initialize_pipeline.side_effect = RuntimeError(
            "initialization failed"
        )
        with (
            patch.object(job, "run_job", wraps=job.run_job) as run,
            self.assertRaises(RuntimeError),
        ):
            job.run_batches(
                self.source,
                self.output_root,
                "pilot",
                [("early", "1"), ("late", "2")],
            )
        self.assertEqual(run.call_count, 1)
        holder = run.call_args.kwargs["loaded_pipeline"]
        self.converter.initialize_pipeline.side_effect = None
        with self.assertRaises((RuntimeError, ValueError)):
            holder.get(job.inspect_source(self.source, "2"), 600)
        self.build.assert_called_once()
        self.converter.initialize_pipeline.assert_called_once()
        self.converter.convert.assert_not_called()
        self.assertTrue((self.output_root / "pilot_early/failure.log").is_file())
        self.assertFalse((self.output_root / "pilot_late").exists())
        self.assertEqual(self.source.read_bytes(), self.original)

    def test_run_job_accepts_explicit_holder_across_separate_calls(self):
        holder = job.LoadedPipeline()
        for label, number in (("early", 1), ("late", 6)):
            project = f"pilot_{label}"
            transfer = job.run_job(
                self.source,
                self.output_root,
                project,
                pages=str(number),
                loaded_pipeline=holder,
            )
            self.assert_batch(project, (number,), transfer)
        self.build.assert_called_once()
        self.converter.initialize_pipeline.assert_called_once()

    def test_rejected_incomplete_generation_also_poisons_explicit_holder(self):
        holder = job.LoadedPipeline()
        incomplete = self.convert_page(self.source, (1, 1), True)
        incomplete.pages[0].predictions.vlm_response.text = "<doclang>truncated"
        self.converter.convert.side_effect = None
        self.converter.convert.return_value = incomplete
        with self.assertRaises(RuntimeError):
            job.run_job(
                self.source,
                self.output_root,
                "pilot_early",
                pages="1",
                loaded_pipeline=holder,
            )
        with self.assertRaises((RuntimeError, ValueError)):
            holder.get(job.inspect_source(self.source, "2"), 600)
        self.build.assert_called_once()
        self.assertFalse((self.output_root / "pilot_early/document.md").exists())


class BatchEntryPointTests(LocalPdf):
    def test_main_dispatches_batches_and_forwards_explicit_configuration(self):
        environment = {
            "DOCLING_INPUT": str(self.source),
            "DOCLING_PROJECT": "pilot",
            "DOCLING_OUTPUT_ROOT": str(self.output_root),
            "DOCLING_BATCHES": "early=1-2;charts=4,6",
            "DOCLING_PAGES": "all",
            "DOCLING_PAGE_SECONDS": "180",
            "DOCLING_PIPELINE": "standard",
            "DOCLING_LAYOUT": "layout_egret_large",
            "DOCLING_DIAGNOSTICS": "1",
        }
        with (
            patch.dict(os.environ, environment, clear=True),
            patch.object(job, "run_batches") as batches,
            patch.object(job, "run_job") as single,
        ):
            job.main()
        batches.assert_called_once_with(
            source=self.source,
            output_root=self.output_root,
            project="pilot",
            batches=[("early", "1-2"), ("charts", "4,6")],
            page_seconds=180,
            tasks="full",
            pipeline="standard",
            diagnostics=True,
            layout="layout_egret_large",
        )
        single.assert_not_called()

    def test_main_batch_defaults_derive_project_and_forward_tasks(self):
        with (
            patch.dict(
                os.environ,
                {
                    "DOCLING_INPUT": str(self.source),
                    "DOCLING_BATCHES": "early=1",
                    "DOCLING_TASKS": "detailed",
                },
                clear=True,
            ),
            patch.object(job, "run_batches") as batches,
        ):
            job.main()
        batches.assert_called_once_with(
            source=self.source,
            output_root=Path("/content/pdf"),
            project="weekly_profile",
            batches=[("early", "1")],
            page_seconds=600,
            tasks="detailed",
            pipeline="vlm",
            diagnostics=False,
            layout=None,
        )

    def test_main_rejects_nondefault_pages_alongside_batches_before_dispatch(self):
        with (
            patch.dict(
                os.environ,
                {
                    "DOCLING_INPUT": str(self.source),
                    "DOCLING_BATCHES": "early=1",
                    "DOCLING_PAGES": "1",
                },
                clear=True,
            ),
            patch.object(job, "run_batches") as batches,
            patch.object(job, "run_job") as single,
            self.assertRaises(ValueError),
        ):
            job.main()
        batches.assert_not_called()
        single.assert_not_called()

    def test_preflight_reports_batch_plans_and_targets_without_writes_or_models(self):
        stdout = io.StringIO()
        before = tree(self.root)
        with (
            patch.object(job, "build_converter") as build,
            contextlib.redirect_stdout(stdout),
        ):
            preflight.main(
                [
                    str(self.source),
                    "--project",
                    "pilot",
                    "--output-root",
                    str(self.output_root),
                    "--batches",
                    "early=1-2;charts=6,4",
                    "--tasks",
                    "detailed",
                ]
            )
        reports = json.loads(stdout.getvalue())
        self.assertEqual(
            [report["project"] for report in reports], ["pilot_early", "pilot_charts"]
        )
        self.assertEqual(
            [report["output"] for report in reports],
            [
                str(self.output_root / "pilot_early"),
                str(self.output_root / "pilot_charts"),
            ],
        )
        self.assertEqual(
            [[page["number"] for page in report["pages"]] for report in reports],
            [[1, 2], [4, 6]],
        )
        self.assertTrue(all(report["tasks"] == ["detailed"] for report in reports))
        self.assertEqual(tree(self.root), before)
        build.assert_not_called()

    def test_preflight_rejects_invalid_batch_requests_without_writes(self):
        for extra in (
            ["--batches", "early=1;late=2", "--pages", "1"],
            ["--batches", "early=1-2;late=2-3"],
            ["--batches", "early=1;late=7"],
        ):
            with self.subTest(extra=extra):
                before = tree(self.root)
                with (
                    patch.object(job, "build_converter") as build,
                    self.assertRaises(SystemExit) as error,
                ):
                    preflight.main(
                        [
                            str(self.source),
                            "--project",
                            "pilot",
                            "--output-root",
                            str(self.output_root),
                            *extra,
                        ]
                    )
                self.assertEqual(error.exception.code, 2)
                self.assertEqual(tree(self.root), before)
                build.assert_not_called()


if __name__ == "__main__":
    unittest.main()
