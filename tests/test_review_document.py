"""CPU-only whole-page review/approval tests; no inference or cloud operations."""

import copy
import html
import json
import re
import unittest
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

import pypdfium2
from PIL import Image

from scripts import review_document as review
from scripts.collect_extraction import collect_extraction
from tests.test_extract_document import LocalFiles

URI = "https://www.youtube.com/watch?v=example&list=native&index=2"


def snapshot(root):
    return {
        str(path.relative_to(root)): (
            ("symlink", str(path.readlink()))
            if path.is_symlink()
            else None
            if path.is_dir()
            else path.read_bytes()
        )
        for path in root.rglob("*")
    }


class ReviewFiles(LocalFiles):
    def setUp(self):
        super().setUp()
        self.write_pdf()
        self.baseline = self.root / "baseline"
        (self.baseline / "pages").mkdir(parents=True)
        for number in (1, 2):
            self.base_page(number).write_text(
                f"<!-- Source page {number} -->\n\n"
                f"## Uncorrected Tower page {number}\n\n"
                f"[Native link]({URI})\n\n<!-- image -->\n",
                encoding="utf-8",
            )
        self.output = self.root / "prepared"
        self.manifest = self.output / "inputs.json"
        self.response = self.root / "response.json"
        self.approvals = self.root / "approvals.json"
        self.archive = self.root / "reviewed.zip"
        self.project = "reviewed_test"
        self.original = self.source.read_bytes()
        self.source_hash = review.sha256(self.original)

    def base_page(self, number):
        return self.baseline / "pages" / f"page_{number:04d}.md"

    def write_pdf(self, count=2):
        pdf = pypdfium2.PdfDocument.new()
        try:
            for number in range(1, count + 1):
                page = pdf.new_page(100, 60)
                if number == 2:
                    page.set_rotation(90)
                page.close()
            pdf.save(str(self.source))
        finally:
            pdf.close()

    def prepare(self, **kwargs):
        return review.prepare(
            kwargs.get("source", self.source),
            kwargs.get("base_projects", [self.baseline]),
            kwargs.get("output", self.output),
            kwargs.get("pages", "1-2"),
            kwargs.get("expected_source_sha256", self.source_hash),
        )

    def write_response(self, payload=None):
        if payload is None:
            payload = {
                "regions": [
                    {
                        "id": f"page{number:04d}",
                        "transcription": f"Literal source page {number}",
                        "corrections": ["RAW_CORRECTION_NOT_FOR_PUBLICATION"],
                        "relationships": ["A visible arrow joins the two labels."],
                        "uncertain": ["Tiny ticks remain unreadable."],
                    }
                    for number in (1, 2)
                ]
            }
        self.response.write_text(json.dumps(payload), encoding="utf-8")
        return payload

    def write_approvals(self, payload=None):
        if payload is None:
            payload = {
                "source_sha256": self.source_hash,
                "inputs_sha256": review.sha256(self.manifest.read_bytes()),
                "response_sha256": review.sha256(self.response.read_bytes()),
                "pages": [
                    {"id": f"page{number:04d}", "approved": True} for number in (1, 2)
                ],
            }
        self.approvals.write_text(json.dumps(payload), encoding="utf-8")
        return payload

    def assemble(self):
        return review.assemble(
            self.manifest, self.response, self.approvals, self.archive, self.project
        )

    def ready(self):
        self.prepare()
        self.write_response()
        self.write_approvals()


class PrepareTests(ReviewFiles):
    def test_prepare_accepts_url_labels_and_escaped_bare_native_urls_without_rewriting_baseline(
        self,
    ):
        text = (
            r"[https://youtu.be/\_video](https://youtu.be/_video)"
            + "\n"
            + r"https://example.test/?si=a\_b\_"
        )
        self.base_page(1).write_text(text, encoding="utf-8")
        before = snapshot(self.baseline)
        self.prepare()
        manifest = json.loads(self.manifest.read_bytes())
        self.assertEqual(
            manifest["base_pages"][0]["native_uris"],
            ["https://youtu.be/_video", "https://example.test/?si=a_b_"],
        )
        self.assertEqual((self.output / "base_pages/page_0001.md").read_text(), text)
        self.assertEqual(snapshot(self.baseline), before)

    def test_whole_rotated_pages_and_exact_baselines_are_bound_without_mutation(self):
        originals = snapshot(self.baseline)
        self.assertEqual(self.prepare(), self.manifest)
        manifest = json.loads(self.manifest.read_bytes())
        self.assertEqual(
            manifest["source"], {"path": str(self.source), "sha256": self.source_hash}
        )
        self.assertEqual(manifest["render_scale"], 2)
        self.assertIn("origin not proven", manifest["association"])
        self.assertEqual(
            [region["size"] for region in manifest["regions"]], [[200, 120], [120, 200]]
        )
        for number, (region, base) in enumerate(
            zip(manifest["regions"], manifest["base_pages"], strict=True), 1
        ):
            self.assertEqual(region["id"], f"page{number:04d}")
            self.assertNotIn("crop_px", region)
            self.assertEqual(base["native_uris"], [URI])
            self.assertEqual(
                (self.output / base["path"]).read_bytes(),
                self.base_page(number).read_bytes(),
            )
            self.assertEqual(
                base["sha256"], review.sha256(self.base_page(number).read_bytes())
            )
            self.assertEqual(base["original_path"], str(self.base_page(number)))
            draft = (self.output / region["draft"]).read_text()
            self.assertEqual(
                draft, review.MARKER.sub("", self.base_page(number).read_text())
            )
            self.assertIn(f"[Native link]({URI})", draft)
            self.assertIn("<!-- image -->", draft)
            with Image.open(self.output / region["image"]) as image:
                self.assertEqual(image.format, "PNG")
                self.assertEqual(list(image.size), region["size"])
                image.verify()
            for key in ("draft", "image"):
                self.assertEqual(
                    region[f"{key}_sha256"],
                    review.sha256((self.output / region[key]).read_bytes()),
                )
        self.assertEqual(snapshot(self.baseline), originals)
        self.assertEqual(self.source.read_bytes(), self.original)

    def test_no_marker_is_valid_but_wrong_duplicate_and_malformed_markers_fail(self):
        self.base_page(1).write_text("Unmarked baseline text", encoding="utf-8")
        self.prepare(pages="1")
        self.assertEqual(
            (self.output / "drafts/page0001.txt").read_text(), "Unmarked baseline text"
        )
        for index, text in enumerate(
            (
                "<!-- Source page 1 -->\nwrong page",
                "<!-- Source page 2 -->\n<!-- Source page 2 -->\nduplicate",
                "<!-- Source page two -->\nmalformed",
            )
        ):
            with self.subTest(text=text):
                self.base_page(2).write_text(text, encoding="utf-8")
                output = self.root / f"invalid_{index}"
                before = snapshot(self.root)
                with patch.object(pypdfium2.PdfPage, "render") as render:
                    with self.assertRaises(ValueError):
                        self.prepare(output=output)
                    render.assert_not_called()
                self.assertEqual(snapshot(self.root), before)

    def test_missing_and_duplicate_even_identical_baselines_are_rejected(self):
        other = self.root / "other"
        (other / "pages").mkdir(parents=True)
        (other / "pages/page_0002.md").write_bytes(self.base_page(2).read_bytes())
        for projects in (
            [other],
            [self.baseline, other],
            [self.baseline, self.baseline],
        ):
            with self.subTest(projects=projects):
                before = snapshot(self.root)
                with self.assertRaises(ValueError):
                    self.prepare(base_projects=projects)
                self.assertEqual(snapshot(self.root), before)
        (other / "pages/page_0002.md").write_text(
            "different baseline", encoding="utf-8"
        )
        with self.assertRaises(ValueError):
            self.prepare(base_projects=[self.baseline, other])

    def test_source_hash_format_selection_and_bounded_policy_fail_without_writes(self):
        for kwargs in (
            {"expected_source_sha256": "0" * 64},
            {"expected_source_sha256": True},
            {"pages": "0"},
            {"pages": "1,1"},
            {"pages": "3"},
            {"base_projects": []},
        ):
            with self.subTest(kwargs=kwargs):
                before = snapshot(self.root)
                with self.assertRaises(ValueError):
                    self.prepare(**kwargs)
                self.assertEqual(snapshot(self.root), before)
        self.write_pdf(count=6)
        before = snapshot(self.root)
        with self.assertRaisesRegex(ValueError, "1..5"):
            self.prepare(
                pages="all",
                expected_source_sha256=review.sha256(self.source.read_bytes()),
            )
        self.assertEqual(snapshot(self.root), before)
        image_path = self.root / "source.png"
        with Image.new("RGB", (10, 10)) as image:
            image.save(image_path)
        before = snapshot(self.root)
        with self.assertRaisesRegex(ValueError, "PDF"):
            self.prepare(
                source=image_path,
                expected_source_sha256=review.sha256(image_path.read_bytes()),
            )
        self.assertEqual(snapshot(self.root), before)

    def test_existing_output_and_symlink_inputs_are_not_touched(self):
        self.output.mkdir()
        before = snapshot(self.root)
        with self.assertRaises(FileExistsError):
            self.prepare()
        self.assertEqual(snapshot(self.root), before)
        linked = self.root / "linked.pdf"
        linked.symlink_to(self.source)
        with self.assertRaises(ValueError):
            self.prepare(source=linked, output=self.root / "other")
        page = self.base_page(2)
        page.unlink()
        page.symlink_to(self.base_page(1))
        before = snapshot(self.root)
        with self.assertRaises(ValueError):
            self.prepare(output=self.root / "other")
        self.assertEqual(snapshot(self.root), before)

    def test_render_failure_and_mid_publication_failure_roll_back_only_owned_output(
        self,
    ):
        before = snapshot(self.root)
        with (
            patch.object(
                pypdfium2.PdfPage, "render", side_effect=RuntimeError("render failed")
            ),
            self.assertRaises(RuntimeError),
        ):
            self.prepare()
        self.assertEqual(snapshot(self.root), before)
        real_link = review.os.link

        def fail_late(source, target):
            if Path(target) == self.output / "inputs.json":
                raise OSError("publication failed")
            return real_link(source, target)

        with (
            patch.object(review.os, "link", side_effect=fail_late),
            self.assertRaises(OSError),
        ):
            self.prepare()
        self.assertEqual(snapshot(self.root), before)

    def test_source_changed_during_render_never_publishes(self):
        real_render = pypdfium2.PdfPage.render

        def change_source(page, *args, **kwargs):
            self.source.write_bytes(self.original + b"\nchanged")
            return real_render(page, *args, **kwargs)

        with (
            patch.object(pypdfium2.PdfPage, "render", new=change_source),
            self.assertRaisesRegex(ValueError, "changed"),
        ):
            self.prepare()
        self.assertFalse(self.output.exists())
        self.assertFalse(
            any(path.name.startswith(".review-") for path in self.root.iterdir())
        )


class AssembleTests(ReviewFiles):
    def test_approved_archive_has_only_page_markdown_and_original_pngs(self):
        self.ready()
        before = snapshot(self.root)
        self.assertEqual(self.assemble(), self.archive)
        with ZipFile(self.archive) as archive:
            self.assertEqual(
                set(archive.namelist()),
                {
                    "reviewed_test/document.md",
                    "reviewed_test/pages/page_0001.md",
                    "reviewed_test/pages/page_0002.md",
                    "reviewed_test/assets/page_0001.png",
                    "reviewed_test/assets/page_0002.png",
                },
            )
            combined = archive.read("reviewed_test/document.md").decode()
            self.assertEqual(review.MARKER.findall(combined), ["1", "2"])
            self.assertNotIn("../assets/", combined)
            for number in (1, 2):
                page = archive.read(
                    f"reviewed_test/pages/page_{number:04d}.md"
                ).decode()
                self.assertEqual(review.MARKER.findall(page), [])
                self.assertIn(f"](../assets/page_{number:04d}.png)", page)
                self.assertIn(f"](assets/page_{number:04d}.png)", combined)
                self.assertIn(f"[Source link 1](<{URI}>)", page)
                self.assertIn("### Reviewed visual notes", page)
                self.assertIn("### Uncertainties", page)
                self.assertNotIn("RAW_CORRECTION_NOT_FOR_PUBLICATION", page)
                self.assertNotIn(str(self.source), page)
                self.assertEqual(
                    archive.read(f"reviewed_test/assets/page_{number:04d}.png"),
                    (self.output / f"crops/page{number:04d}.png").read_bytes(),
                )
            self.assertNotIn('"regions"', combined)
            expected_blocks = []
            for number in (1, 2):
                body = archive.read(
                    f"reviewed_test/pages/page_{number:04d}.md"
                ).decode()
                body = body.replace(
                    f"![Original source page {number}](../assets/page_{number:04d}.png)",
                    f"![Original source page {number}](assets/page_{number:04d}.png)",
                    1,
                )
                expected_blocks.append(
                    f"<!-- Source page {number} -->\n\n{body.strip()}"
                )
            self.assertEqual(combined, "\n\n".join(expected_blocks) + "\n")
        after = snapshot(self.root)
        del after[self.archive.name]
        self.assertEqual(after, before)

    def test_five_page_job_requires_every_page_approval(self):
        self.write_pdf(count=5)
        self.original = self.source.read_bytes()
        self.source_hash = review.sha256(self.original)
        for number in (3, 4, 5):
            self.base_page(number).write_text(
                f"Baseline source page {number}", encoding="utf-8"
            )
        self.prepare(pages="1-5")
        payload = self.write_response()
        for number in (3, 4, 5):
            entry = copy.deepcopy(payload["regions"][0])
            entry.update(id=f"page{number:04d}", transcription=f"Source page {number}")
            payload["regions"].append(entry)
        self.write_response(payload)
        approval = self.write_approvals()
        for number in (3, 4):
            approval["pages"].append({"id": f"page{number:04d}", "approved": True})
        self.write_approvals(approval)
        with self.assertRaises(ValueError):
            self.assemble()
        self.assertFalse(self.archive.exists())
        approval["pages"].append({"id": "page0005", "approved": True})
        self.write_approvals(approval)
        self.assemble()
        with ZipFile(self.archive) as archive:
            self.assertEqual(len(archive.namelist()), 11)
            self.assertEqual(
                review.MARKER.findall(
                    archive.read("reviewed_test/document.md").decode()
                ),
                ["1", "2", "3", "4", "5"],
            )

    def test_literal_escaping_preserves_grammar_repetition_and_backslashes(self):
        self.prepare()
        payload = self.write_response()
        text = (
            "higher or Tower\n\n1. Realistic Objectives\n1. Realistic Objectives\n"
            "source grammar stay wrong\nC:\\literal\\new\\text\n"
            "```\n<script>alert('not active')</script>\n"
            "![not an asset](../../secret)\n[not active](javascript:alert(1))"
        )
        payload["regions"][0]["transcription"] = text
        self.write_response(payload)
        self.write_approvals()
        self.assemble()
        with ZipFile(self.archive) as archive:
            page = archive.read("reviewed_test/pages/page_0001.md").decode()
        literal = page.split("### Reviewed transcription\n\n", 1)[1].split(
            "\n\n### Reviewed visual notes", 1
        )[0]
        self.assertEqual(literal, review._literal(text))
        # Decode CommonMark backslash escapes/entities and generated hard breaks:
        # all source punctuation, backslashes, wording and repeated lines survive.
        decoded = html.unescape(
            re.sub(
                r"\\([!\"#$%&'()*+,\-./:;<=>?@\[\]\\^_`{|}~])",
                r"\1",
                literal.replace("  \n", "\n"),
            )
        )
        self.assertEqual(decoded, text)
        self.assertNotIn("<script", literal)
        self.assertNotRegex(literal, r"(?<!\\)!\[")
        self.assertNotRegex(literal, r"(?<!\\)\[not active\]")
        # Escaped source text must also satisfy the collector's single generated
        # PNG contract; image-looking transcription is not a second asset.
        collected = collect_extraction(self.archive, self.output_root, self.project)
        self.assertTrue(collected.is_file())
        self.assertEqual(self.source.read_bytes(), self.original)

    def test_reviewer_override_is_explicit_and_keeps_raw_reply_unchanged(self):
        self.ready()
        reply = self.response.read_bytes()
        approval = json.loads(self.approvals.read_bytes())
        approval["pages"][0]["transcription"] = (
            "Confirmed original wording, not a summary."
        )
        self.write_approvals(approval)
        self.assemble()
        self.assertEqual(self.response.read_bytes(), reply)
        with ZipFile(self.archive) as archive:
            page = archive.read("reviewed_test/pages/page_0001.md").decode()
            self.assertIn(
                review._literal("Confirmed original wording, not a summary."), page
            )
            self.assertNotIn("Literal source page 1", page)

    def test_missing_false_duplicate_unknown_or_mistyped_approvals_never_create_zip(
        self,
    ):
        self.ready()
        original = json.loads(self.approvals.read_bytes())
        mutations = [
            lambda a: a.update(pages=[]),
            lambda a: a["pages"].pop(),
            lambda a: a["pages"][0].update(approved=False),
            lambda a: a["pages"][0].update(approved=1),
            lambda a: a["pages"][0].update(approved="true"),
            lambda a: a["pages"][0].update(id="unknown"),
            lambda a: a["pages"][1].update(id="page0001"),
            lambda a: a["pages"][0].update(archive="elsewhere.zip"),
            lambda a: a["pages"][0].update(transcription=3),
            lambda a: a.update(extra_critical_key=True),
        ]
        for mutate in mutations:
            payload = copy.deepcopy(original)
            mutate(payload)
            self.write_approvals(payload)
            before = snapshot(self.root)
            with self.assertRaises(ValueError):
                self.assemble()
            self.assertEqual(snapshot(self.root), before)
            self.assertFalse(self.archive.exists())

    def test_stale_inputs_response_source_and_baselines_are_rejected(self):
        self.ready()
        for path in (
            self.manifest,
            self.response,
            self.source,
            self.output / "base_pages/page_0001.md",
            self.output / "drafts/page0001.txt",
            self.output / "crops/page0001.png",
        ):
            with self.subTest(path=path):
                original = path.read_bytes()
                path.write_bytes(original + b"\n")
                before = snapshot(self.root)
                with self.assertRaises(ValueError):
                    self.assemble()
                self.assertEqual(snapshot(self.root), before)
                path.write_bytes(original)
        approval = json.loads(self.approvals.read_bytes())
        for key in ("source_sha256", "inputs_sha256", "response_sha256"):
            wrong = copy.deepcopy(approval)
            wrong[key] = "0" * 64
            self.write_approvals(wrong)
            with self.assertRaises(ValueError):
                self.assemble()

    def test_cached_baselines_are_self_contained_after_originals_move(self):
        self.ready()
        self.base_page(1).unlink()
        self.base_page(2).write_text("A later unrelated extraction", encoding="utf-8")
        self.assemble()
        with ZipFile(self.archive) as archive:
            page = archive.read("reviewed_test/pages/page_0001.md").decode()
            self.assertIn(f"[Source link 1](<{URI}>)", page)
        self.assertEqual(self.source.read_bytes(), self.original)

    def test_invalid_response_shapes_ids_and_extra_keys_are_rejected_even_when_bound(
        self,
    ):
        self.ready()
        original = json.loads(self.response.read_bytes())
        mutations = [
            lambda r: r.update(regions=[]),
            lambda r: r["regions"][0].update(id="../../page0001"),
            lambda r: r["regions"][1].update(id="page0001"),
            lambda r: r["regions"][0].update(transcription=None),
            lambda r: r["regions"][0].update(transcription=""),
            lambda r: r["regions"][0].update(corrections="not a list"),
            lambda r: r["regions"][0].update(relationships=[3]),
            lambda r: r["regions"][0].update(uncertain=[{}]),
            lambda r: r["regions"][0].update(approved=True),
            lambda r: r.update(output="elsewhere"),
        ]
        for mutate in mutations:
            payload = copy.deepcopy(original)
            mutate(payload)
            self.write_response(payload)
            self.write_approvals()
            before = snapshot(self.root)
            with self.assertRaises((ValueError, TypeError)):
                self.assemble()
            self.assertEqual(snapshot(self.root), before)

    def test_unknown_uris_are_rejected_in_all_proposal_fields_and_override(self):
        self.ready()
        original = json.loads(self.response.read_bytes())
        for field in (
            "transcription",
            "corrections",
            "relationships",
            "uncertain",
            "override",
        ):
            payload = copy.deepcopy(original)
            unknown = "Do not invent https://not-in-source.example/fake"
            if field != "override":
                payload["regions"][0][field] = (
                    unknown if field == "transcription" else [unknown]
                )
            self.write_response(payload)
            approval = self.write_approvals()
            if field == "override":
                approval["pages"][0]["transcription"] = unknown
                self.write_approvals(approval)
            with self.assertRaisesRegex(ValueError, "URI"):
                self.assemble()
            self.assertFalse(self.archive.exists())
        payload = copy.deepcopy(original)
        payload["regions"][0]["transcription"] = f"The actual native link: {URI}"
        self.write_response(payload)
        self.write_approvals()
        self.assemble()

    def test_symlink_cache_or_response_is_rejected_and_existing_archive_preserved(self):
        self.ready()
        draft = self.output / "drafts/page0001.txt"
        data = draft.read_bytes()
        other = self.root / "same.txt"
        other.write_bytes(data)
        draft.unlink()
        draft.symlink_to(other)
        before = snapshot(self.root)
        with self.assertRaises(ValueError):
            self.assemble()
        self.assertEqual(snapshot(self.root), before)
        draft.unlink()
        draft.write_bytes(data)
        linked = self.root / "linked-response.json"
        linked.symlink_to(self.response)
        with self.assertRaises(ValueError):
            review.assemble(
                self.manifest, linked, self.approvals, self.archive, self.project
            )
        self.archive.write_bytes(b"existing archive must survive")
        before = snapshot(self.root)
        with self.assertRaises(FileExistsError):
            self.assemble()
        self.assertEqual(snapshot(self.root), before)

    def test_rebound_unsafe_paths_uri_list_and_non_png_bytes_are_rejected(self):
        self.ready()
        original = json.loads(self.manifest.read_bytes())
        for mutate in (
            lambda m: m["regions"][0].update(image="../outside.png"),
            lambda m: m["base_pages"][0].update(path="../outside.md"),
            lambda m: m["base_pages"][0].update(
                native_uris=["https://invented.example"]
            ),
            lambda m: m["regions"][0].update(page=True),
            lambda m: m["regions"][0].update(size=[True, 120]),
            lambda m: m["regions"][0].update(size=[10, 10]),
            lambda m: m.update(model="not a manifest choice"),
        ):
            payload = copy.deepcopy(original)
            mutate(payload)
            self.manifest.write_text(json.dumps(payload), encoding="utf-8")
            self.write_approvals()
            with self.assertRaises(ValueError):
                self.assemble()
        self.manifest.write_text(json.dumps(original), encoding="utf-8")
        image = self.output / "crops/page0001.png"
        image.write_bytes(b"not a PNG")
        original["regions"][0]["image_sha256"] = review.sha256(image.read_bytes())
        self.manifest.write_text(json.dumps(original), encoding="utf-8")
        self.write_approvals()
        with self.assertRaises((ValueError, OSError)):
            self.assemble()
        self.assertFalse(self.archive.exists())

    def test_duplicate_json_keys_and_zip_publish_failure_do_not_publish(self):
        self.ready()
        self.approvals.write_text('{"pages": [], "pages": []}', encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Duplicate JSON"):
            self.assemble()
        self.write_approvals()
        before = snapshot(self.root)
        with (
            patch.object(
                review.os, "link", side_effect=OSError("exclusive publish failed")
            ),
            self.assertRaises(OSError),
        ):
            self.assemble()
        self.assertEqual(snapshot(self.root), before)

    def test_approval_changed_while_building_zip_is_detected_before_publication(self):
        self.ready()
        original_write = ZipFile.writestr

        def change_approval(archive, *args, **kwargs):
            result = original_write(archive, *args, **kwargs)
            self.approvals.write_bytes(self.approvals.read_bytes() + b" ")
            return result

        with (
            patch.object(ZipFile, "writestr", new=change_approval),
            self.assertRaisesRegex(ValueError, "changed"),
        ):
            self.assemble()
        self.assertFalse(self.archive.exists())
        self.assertFalse(
            any(path.name.startswith(".review-") for path in self.root.iterdir())
        )

    def test_missing_approval_file_fails_before_zip_staging(self):
        self.prepare()
        self.write_response()
        before = snapshot(self.root)
        with patch.object(review.tempfile, "NamedTemporaryFile") as temporary:
            with self.assertRaises(ValueError):
                self.assemble()
            temporary.assert_not_called()
        self.assertEqual(snapshot(self.root), before)


class AutomaticAssembleTests(ReviewFiles):
    def result(self, ids=None, *, directory="worker"):
        ids = ["page0001"] if ids is None else ids
        inputs = json.loads(self.manifest.read_bytes())
        subset = {
            **inputs,
            "regions": [region for region in inputs["regions"] if region["id"] in ids],
        }
        worker_manifest = self.output / f"{directory}-inputs.json"
        worker_manifest.write_text(json.dumps(subset), encoding="utf-8")
        folder = self.root / directory
        folder.mkdir()
        metadata = {
            "inputsPath": str(worker_manifest),
            "inputs_sha256": review.sha256(worker_manifest.read_bytes()),
            "sdkPath": "/fixture/sdk.mjs",
            "nodeVersion": "v22.0.0",
            "model": "openai-codex/gpt-6.1-sol",
            "format": "json",
            "regions": [
                {
                    key: region[key]
                    for key in ("id", "image_sha256", "draft_sha256", "size")
                }
                for region in subset["regions"]
            ],
        }
        (folder / "request-metadata.json").write_text(
            json.dumps(metadata), encoding="utf-8"
        )
        proposal = {
            "regions": [
                {
                    "id": name,
                    "transcription": f"Automatic source text {name}",
                    "corrections": ["MODEL_CORRECTION_NOT_PUBLISHED"],
                    "relationships": ["A visible arrow joins labels."],
                    "uncertain": ["Tiny source ticks cannot be read."],
                }
                for name in ids
            ]
        }
        self.raw_reply(folder, json.dumps(proposal))
        return folder

    def raw_reply(self, folder, text):
        raw = {
            "role": "assistant",
            "stopReason": "stop",
            "provider": "openai-codex",
            "model": "gpt-6.1-sol",
            "content": [
                {"type": "thinking", "thinking": "Not published."},
                {"type": "text", "text": text},
            ],
        }
        (folder / "response.txt").write_text(text, encoding="utf-8")
        (folder / "raw-response.json").write_text(json.dumps(raw), encoding="utf-8")
        self.receipt(folder)

    def receipt(self, folder):
        metadata_path = folder / "request-metadata.json"
        metadata = json.loads(metadata_path.read_bytes())
        metadata["inputs_sha256"] = review.sha256(
            Path(metadata["inputsPath"]).read_bytes()
        )
        metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
        receipt = {
            "status": "complete",
            "format": metadata["format"],
            "modelRequests": 1,
            "elapsed_ms": 12.5,
            "inputs_sha256": metadata["inputs_sha256"],
            "response_sha256": review.sha256((folder / "response.txt").read_bytes()),
            "raw_response_sha256": review.sha256(
                (folder / "raw-response.json").read_bytes()
            ),
            "metadata_sha256": review.sha256(metadata_path.read_bytes()),
        }
        (folder / "status.json").write_text(json.dumps(receipt), encoding="utf-8")

    def markdown_result(self, text, ids=None):
        folder = self.result(ids)
        path = folder / "request-metadata.json"
        metadata = json.loads(path.read_bytes())
        metadata["format"] = "markdown"
        path.write_text(json.dumps(metadata), encoding="utf-8")
        self.raw_reply(folder, text)
        return folder

    def failed_status(self, folder):
        (folder / "status.json").write_text(
            json.dumps(
                {
                    "status": "failed",
                    "reason": "worker_error",
                    "stage": "validate_response",
                    "requestCount": 1,
                    "error_name": "SyntaxError",
                    "code": None,
                    "location": "pi_vision_worker.mjs:54:22",
                    "detail": None,
                }
            ),
            encoding="utf-8",
        )

    def checkpoint_hashes(self, folder):
        # Synthetic stand-in for the parent's VERIFIED JobStore checkpoint map.
        # Production callers must not manufacture trust from current worker bytes.
        metadata = json.loads((folder / "request-metadata.json").read_bytes())
        inputs = json.loads(self.manifest.read_bytes())
        paths = [
            folder / "status.json",
            folder / "request-metadata.json",
            folder / "raw-response.json",
            folder / "response.txt",
            Path(metadata["inputsPath"]),
            self.manifest,
            self.source,
            *[
                self.output / region[key]
                for region in inputs["regions"]
                for key in ("image", "draft")
            ],
            *[self.output / base["path"] for base in inputs["base_pages"]],
        ]
        return {str(path): review.sha256(path.read_bytes()) for path in paths}

    def automatic(self, results=None, expected=None, preserve=None, *, recovery=None):
        return review.assemble_automatic(
            self.manifest,
            [] if results is None else results,
            self.archive,
            self.project,
            expected_review_ids=[] if expected is None else expected,
            preserve_baseline_ids=preserve,
            recovery_hashes=recovery,
        )

    def published_page(self, number):
        with ZipFile(self.archive) as archive:
            return archive.read(f"{self.project}/pages/page_{number:04d}.md").decode()

    def test_all_unselected_finalizes_baselines_and_pixels_without_approvals(self):
        self.prepare()
        before = snapshot(self.root)
        with patch.object(
            review,
            "_result_proposals",
            side_effect=AssertionError("no worker expected"),
        ):
            result = self.automatic()
        self.assertEqual(result, {"archive": str(self.archive), "warnings": []})
        for number in (1, 2):
            page = self.published_page(number)
            self.assertIn(
                review._draft(self.base_page(number).read_bytes(), number), page
            )
            self.assertIn(
                f"![Original source page {number}](../assets/page_{number:04d}.png)",
                page,
            )
            self.assertNotIn("Reviewed", page)
            self.assertNotIn("approved", page.lower())
        after = snapshot(self.root)
        del after[self.archive.name]
        self.assertEqual(after, before)
        self.assertFalse(self.approvals.exists())
        self.assertTrue(
            collect_extraction(self.archive, self.output_root, self.project).is_file()
        )

    def test_subset_raw_receipt_success_ignores_normalized_json_and_labels_automated(
        self,
    ):
        self.prepare()
        folder = self.result()
        (folder / "validated-response.json").write_text(
            '{"fabricated": "ignored"}', encoding="utf-8"
        )
        result = self.automatic([folder], ["page0001"])
        self.assertEqual(result["warnings"][0]["code"], "source_uncertainty")
        self.assertEqual(result["warnings"][0]["page"], 1)
        page = self.published_page(1)
        self.assertIn("Automated transcription (model-generated)", page)
        self.assertIn("completion does not guarantee fidelity", page)
        self.assertNotIn("Reviewed", page)
        self.assertNotIn("approved", page.lower())
        self.assertNotIn("MODEL_CORRECTION_NOT_PUBLISHED", page)
        self.assertIn(f"[Source link 1](<{URI}>)", page)
        self.assertIn(
            review._draft(self.base_page(2).read_bytes(), 2), self.published_page(2)
        )
        self.assertFalse(self.approvals.exists())
        self.assertTrue(
            collect_extraction(self.archive, self.output_root, self.project).is_file()
        )

    def test_missing_optional_result_warns_and_finishes_with_baseline(self):
        self.prepare()
        result = self.automatic(expected=["page0002"])
        self.assertEqual(
            result["warnings"],
            [
                {
                    "page": 2,
                    "code": "sol_unavailable",
                    "message": "Optional Sol output unavailable; baseline Markdown and original source pixels retained.",
                }
            ],
        )
        self.assertIn(
            review._draft(self.base_page(2).read_bytes(), 2), self.published_page(2)
        )

    def test_preserve_baseline_route_keeps_table_and_adds_only_automated_notes(self):
        table = f"## Original heading\n\n| A | B |\n| --- | --- |\n| one | two |\n\n[Native]({URI})\n"
        self.base_page(1).write_text(table, encoding="utf-8")
        self.prepare()
        folder = self.result()
        self.automatic([folder], ["page0001"], ["page0001"])
        page = self.published_page(1)
        self.assertIn(table, page)
        self.assertIn("Automated visual notes (model-generated)", page)
        self.assertNotIn("Automated transcription", page)
        self.assertNotIn("Automatic source text", page)
        self.assertTrue(
            collect_extraction(self.archive, self.output_root, self.project).is_file()
        )

    def test_receipt_tamper_and_legacy_complete_status_are_hard_failures(self):
        self.prepare()
        folder = self.result()
        for name in ("response.txt", "raw-response.json", "request-metadata.json"):
            path = folder / name
            original = path.read_bytes()
            path.write_bytes(original + b" ")
            before = snapshot(self.root)
            with self.assertRaises(ValueError):
                self.automatic([folder], ["page0001"])
            self.assertEqual(snapshot(self.root), before)
            path.write_bytes(original)
        (folder / "status.json").write_text('{"status": "complete"}', encoding="utf-8")
        with self.assertRaises(ValueError):
            self.automatic([folder], ["page0001"])
        self.assertFalse(self.archive.exists())

    def test_bound_mismatched_metadata_and_source_are_rejected(self):
        self.prepare()
        folder = self.result()
        path = folder / "request-metadata.json"
        metadata = json.loads(path.read_bytes())
        metadata["regions"][0]["draft_sha256"] = "0" * 64
        path.write_text(json.dumps(metadata), encoding="utf-8")
        self.receipt(folder)
        with self.assertRaises(ValueError):
            self.automatic([folder], ["page0001"])
        metadata["regions"][0]["draft_sha256"] = json.loads(self.manifest.read_bytes())[
            "regions"
        ][0]["draft_sha256"]
        path.write_text(json.dumps(metadata), encoding="utf-8")
        worker_manifest = Path(metadata["inputsPath"])
        subset = json.loads(worker_manifest.read_bytes())
        subset["source"]["sha256"] = "0" * 64
        worker_manifest.write_text(json.dumps(subset), encoding="utf-8")
        self.receipt(folder)
        with self.assertRaisesRegex(ValueError, "source"):
            self.automatic([folder], ["page0001"])

    def test_bound_invalid_proposals_warn_and_publish_only_baseline_and_pixels(self):
        self.prepare()
        folder = self.result()
        original = json.loads((folder / "response.txt").read_bytes())
        invalid = [
            '{"regions": [], "regions": []}',
            "not JSON",
            "[]",
            "invalid\x00response",
        ]
        for change in (
            lambda p: p["regions"][0].update(id="page0002"),
            lambda p: p["regions"].append(copy.deepcopy(p["regions"][0])),
            lambda p: p["regions"][0].update(transcription=4),
            lambda p: p["regions"][0].update(uncertain="not a list"),
            lambda p: p["regions"][0].update(
                transcription="https://invented.example/path"
            ),
            lambda p: p["regions"][0].update(
                uncertain=["https://invented.example/notes"]
            ),
            lambda p: p["regions"][0].update(transcription="https://[not-a-host"),
            lambda p: p["regions"][0].update(transcription=""),
            lambda p: p["regions"][0].update(approved=True),
        ):
            payload = copy.deepcopy(original)
            change(payload)
            invalid.append(json.dumps(payload))
        for index, text in enumerate(invalid):
            with self.subTest(text=text):
                self.archive = self.root / f"rejected_{index}.zip"
                self.raw_reply(folder, text)
                before = snapshot(self.root)
                result = self.automatic([folder], ["page0001"])
                self.assertEqual(
                    result["warnings"],
                    [
                        {
                            "page": 1,
                            "code": "sol_proposal_rejected",
                            "message": "Optional Sol proposal rejected; baseline Markdown and original source pixels retained.",
                        }
                    ],
                )
                page = self.published_page(1)
                self.assertIn(review._draft(self.base_page(1).read_bytes(), 1), page)
                self.assertNotIn("Automated transcription", page)
                self.assertNotIn("Automated visual notes", page)
                self.assertNotIn("https://invented.example", page)
                after = snapshot(self.root)
                del after[self.archive.name]
                self.assertEqual(after, before)
        self.archive = self.root / "accepted.zip"
        payload = copy.deepcopy(original)
        payload["regions"][0]["transcription"] = f"Actual native URI {URI}"
        self.raw_reply(folder, json.dumps(payload))
        result = self.automatic([folder], ["page0001"])
        self.assertEqual(
            [warning["code"] for warning in result["warnings"]], ["source_uncertainty"]
        )

    def test_raw_text_concatenation_model_and_tool_calls_are_checked(self):
        self.prepare()
        folder = self.result()
        path = folder / "raw-response.json"
        original = json.loads(path.read_bytes())
        for mutate in (
            lambda r: r.update(stopReason="length"),
            lambda r: r.update(model="other-model"),
            lambda r: r.update(provider="other-provider"),
            lambda r: r["content"].append({"type": "toolCall", "name": "forbidden"}),
            lambda r: r["content"][-1].update(text="different authoritative raw text"),
        ):
            payload = copy.deepcopy(original)
            mutate(payload)
            path.write_text(json.dumps(payload), encoding="utf-8")
            self.receipt(folder)
            with self.assertRaises(ValueError):
                self.automatic([folder], ["page0001"])
        self.assertFalse(self.archive.exists())

    def test_selected_ids_duplicate_results_and_symlinks_reject(self):
        self.prepare()
        folder = self.result()
        for expected in (["page0001", "page0001"], ["unknown"], [], [True]):
            with self.assertRaises(ValueError):
                self.automatic([folder], expected)
        with self.assertRaises(ValueError):
            self.automatic([folder, folder], ["page0001"])
        with self.assertRaises(ValueError):
            self.automatic(preserve=["unknown"])
        link = self.root / "linked-worker"
        link.symlink_to(folder, target_is_directory=True)
        with self.assertRaises(ValueError):
            self.automatic([link], ["page0001"])
        self.assertFalse(self.archive.exists())

    def test_bound_schema_rejection_warns_for_all_worker_covered_pages(self):
        self.prepare()
        folder = self.result(["page0001", "page0002"])
        self.raw_reply(folder, '{"regions": [], "regions": []}')
        result = self.automatic([folder], ["page0001", "page0002"])
        self.assertEqual(
            [(warning["page"], warning["code"]) for warning in result["warnings"]],
            [(1, "sol_proposal_rejected"), (2, "sol_proposal_rejected")],
        )
        for number in (1, 2):
            self.assertIn(
                review._draft(self.base_page(number).read_bytes(), number),
                self.published_page(number),
            )
        self.assertTrue(
            collect_extraction(self.archive, self.output_root, self.project).is_file()
        )

    def test_uri_rejection_falls_back_only_affected_page_in_successful_subset(self):
        self.prepare()
        folder = self.result(["page0001", "page0002"])
        payload = json.loads((folder / "response.txt").read_bytes())
        payload["regions"][0]["transcription"] = "https://invented.example/secret"
        self.raw_reply(folder, json.dumps(payload))
        result = self.automatic([folder], ["page0001", "page0002"])
        self.assertEqual(
            [(warning["page"], warning["code"]) for warning in result["warnings"]],
            [(1, "sol_proposal_rejected"), (2, "source_uncertainty")],
        )
        self.assertNotIn("Automated transcription", self.published_page(1))
        self.assertNotIn("invented.example", self.published_page(1))
        self.assertIn("Automated transcription", self.published_page(2))
        self.assertTrue(
            collect_extraction(self.archive, self.output_root, self.project).is_file()
        )

    def test_invalid_proposal_does_not_hide_unexpected_metadata_ownership(self):
        self.prepare()
        folder = self.result()
        self.raw_reply(folder, "not JSON")
        path = folder / "request-metadata.json"
        metadata = json.loads(path.read_bytes())
        metadata["regions"][0]["id"] = "unknown"
        path.write_text(json.dumps(metadata), encoding="utf-8")
        self.receipt(folder)
        with self.assertRaisesRegex(ValueError, "unexpected"):
            self.automatic([folder], ["page0001"])
        self.assertFalse(self.archive.exists())

    def test_rejected_result_does_not_release_ownership_for_duplicate_results(self):
        self.prepare()
        folder = self.result()
        self.raw_reply(folder, "not JSON")
        with self.assertRaisesRegex(ValueError, "Multiple worker results"):
            self.automatic([folder, folder], ["page0001"])
        self.assertFalse(self.archive.exists())

    def test_empty_baseline_unselected_page_still_publishes_original_pixels(self):
        self.base_page(1).write_bytes(b"")
        self.prepare()
        result = self.automatic()
        self.assertEqual(result["warnings"], [])
        self.assertEqual(
            self.published_page(1),
            "![Original source page 1](../assets/page_0001.png)\n\n\n",
        )
        self.assertTrue(
            collect_extraction(self.archive, self.output_root, self.project).is_file()
        )
        self.assertEqual(self.base_page(1).read_bytes(), b"")

    def test_markdown_natural_prose_is_opaque_and_needs_no_template_or_id(self):
        self.prepare()
        text = (
            "The left panel shows **rising values**, followed by a smaller reversal.\n\n"
            "- An arrow connects the panels.\n"
            "- Fine print is uncertain in this image.\n\n"
            "## Uncertainties\n\nThis heading is just part of the generated page."
        )
        folder = self.markdown_result(text)
        snapshots = {}
        replies = review._result_proposals(
            folder,
            json.loads(self.manifest.read_bytes()),
            {"page0001"},
            snapshots,
        )
        self.assertEqual(replies, {"page0001": {"markdown": text}})
        before = snapshot(self.root)
        result = self.automatic([folder], ["page0001"])
        self.assertEqual(result["warnings"], [])
        page = self.published_page(1)
        self.assertIn("### Automated content (model-generated)\n\n" + text, page)
        self.assertNotIn("Uncorrected Tower page 1", page)
        self.assertNotIn("Automated transcription", page)
        self.assertNotIn("Reviewed", page)
        self.assertIn(f"[Source link 1](<{URI}>)", page)
        self.assertIn("![Original source page 1](../assets/page_0001.png)", page)
        with ZipFile(self.archive) as archive:
            combined = archive.read(f"{self.project}/document.md").decode()
            self.assertIn(text, combined)
            self.assertEqual(review.MARKER.findall(combined), ["1", "2"])
            self.assertIn("![Original source page 1](assets/page_0001.png)", combined)
            self.assertEqual(
                archive.read(f"{self.project}/assets/page_0001.png"),
                (self.output / "crops/page0001.png").read_bytes(),
            )
        after = snapshot(self.root)
        del after[self.archive.name]
        self.assertEqual(after, before)
        self.assertTrue(
            collect_extraction(self.archive, self.output_root, self.project).is_file()
        )

    def test_markdown_preserve_mode_retains_table_and_appends_whole_body(self):
        table = "| A | B |\n| --- | --- |\n| one | two |\n"
        self.base_page(1).write_text(table, encoding="utf-8")
        self.prepare()
        text = "The table has two columns.\n\n**An arrow** joins its headings."
        folder = self.markdown_result(text)
        result = self.automatic([folder], ["page0001"], ["page0001"])
        self.assertEqual(result["warnings"], [])
        page = self.published_page(1)
        self.assertIn(table, page)
        self.assertIn("### Automated content (model-generated)\n\n" + text, page)
        self.assertLess(page.index(table), page.index(text))

    def test_markdown_multiple_covered_pages_rejects_without_guessing_ownership(self):
        self.prepare()
        folder = self.markdown_result(
            "A single unlabelled body.", ["page0001", "page0002"]
        )
        result = self.automatic([folder], ["page0001", "page0002"])
        self.assertEqual(
            [(warning["page"], warning["code"]) for warning in result["warnings"]],
            [(1, "sol_proposal_rejected"), (2, "sol_proposal_rejected")],
        )
        for number in (1, 2):
            self.assertNotIn("A single unlabelled body", self.published_page(number))
        self.archive = self.root / "duplicate.zip"
        with self.assertRaisesRegex(ValueError, "Multiple worker results"):
            self.automatic([folder, folder], ["page0001", "page0002"])

    def test_markdown_images_and_introduced_uris_are_optional_content_rejections(self):
        self.prepare()
        folder = self.markdown_result("A safe body.")
        for index, text in enumerate(
            (
                "![invented](local.png)",
                "![invented][ref]\n\n[ref]: local.png",
                '<IMG src="local.png">',
                '<svg><image href="local.png" /></svg>',
                r"\\\\![invented](local.png)",
                "A link: https://invented.example/path",
                "A link: HTTPS://invented.example/path",
                "A malformed link: https://[not-a-host",
                "[link](https&#58;//invented.example/path)",
                r"[link](https\://invented.example/path)",
                "<!-- Source page 9 -->\nWrong host marker.",
                "Invalid control\x00text",
                "   ",
            )
        ):
            with self.subTest(text=text):
                self.archive = self.root / f"markdown_rejected_{index}.zip"
                self.raw_reply(folder, text)
                before = snapshot(self.root)
                result = self.automatic([folder], ["page0001"])
                self.assertEqual(
                    result["warnings"],
                    [
                        {
                            "page": 1,
                            "code": "sol_proposal_rejected",
                            "message": review.PROPOSAL_REJECTED_MESSAGE,
                        }
                    ],
                )
                page = self.published_page(1)
                self.assertIn(review._draft(self.base_page(1).read_bytes(), 1), page)
                self.assertNotIn("Automated content", page)
                after = snapshot(self.root)
                del after[self.archive.name]
                self.assertEqual(after, before)
        self.archive = self.root / "markdown_native.zip"
        self.raw_reply(folder, f"The source link is {URI}")
        self.assertEqual(self.automatic([folder], ["page0001"])["warnings"], [])

    def test_markdown_receipts_and_raw_bindings_are_not_optional(self):
        self.prepare()
        folder = self.markdown_result("Natural prose.")
        for filename in (
            "response.txt",
            "raw-response.json",
            "request-metadata.json",
            "status.json",
        ):
            path = folder / filename
            original = path.read_bytes()
            path.write_bytes(
                b'{"status":"complete","format":"markdown"}'
                if filename == "status.json"
                else original + b" "
            )
            with self.subTest(filename=filename), self.assertRaises(ValueError):
                self.automatic([folder], ["page0001"])
            path.write_bytes(original)
        path = folder / "raw-response.json"
        raw = json.loads(path.read_bytes())
        raw["content"][-1]["text"] = "Different prose."
        path.write_text(json.dumps(raw), encoding="utf-8")
        self.receipt(folder)
        with self.assertRaisesRegex(ValueError, "does not match response.txt"):
            self.automatic([folder], ["page0001"])
        self.assertFalse(self.archive.exists())

    def test_checkpoint_bound_failed_json_recovers_only_outer_wrapper_in_memory(self):
        self.prepare()
        folder = self.result()
        proposal = json.loads((folder / "response.txt").read_bytes())
        proposal["regions"][0]["uncertain"] = []
        text = json.dumps(proposal)
        self.assertTrue(text.endswith("]}"))
        self.raw_reply(folder, text[:-2])
        self.failed_status(folder)
        checkpoints = self.checkpoint_hashes(folder)
        before = snapshot(self.root)
        result = self.automatic([folder], ["page0001"], recovery=checkpoints)
        self.assertEqual(result["warnings"], [])
        self.assertIn("Automatic source text", self.published_page(1))
        self.assertNotIn("Uncorrected Tower page 1", self.published_page(1))
        after = snapshot(self.root)
        del after[self.archive.name]
        self.assertEqual(after, before)
        self.assertEqual((folder / "response.txt").read_text(), text[:-2])
        self.assertEqual(
            json.loads((folder / "status.json").read_bytes())["status"], "failed"
        )
        self.assertFalse((folder / "validated-response.json").exists())
        self.assertTrue(
            collect_extraction(self.archive, self.output_root, self.project).is_file()
        )

    def test_wrapper_recovery_retains_genuine_uncertainty_warnings(self):
        self.prepare()
        folder = self.result()
        text = (folder / "response.txt").read_text()
        self.raw_reply(folder, text[:-2] + "\n")
        self.failed_status(folder)
        result = self.automatic(
            [folder], ["page0001"], recovery=self.checkpoint_hashes(folder)
        )
        self.assertEqual(
            result["warnings"],
            [
                {
                    "page": 1,
                    "code": "source_uncertainty",
                    "message": "Tiny source ticks cannot be read.",
                }
            ],
        )

    def test_failed_worker_needs_all_four_external_checkpoint_hashes(self):
        self.prepare()
        folder = self.result()
        self.raw_reply(folder, (folder / "response.txt").read_text()[:-2])
        self.failed_status(folder)
        checkpoints = self.checkpoint_hashes(folder)
        with self.assertRaisesRegex(ValueError, "verified checkpoint"):
            self.automatic([folder], ["page0001"])
        for filename in (
            "status.json",
            "request-metadata.json",
            "raw-response.json",
            "response.txt",
        ):
            key = str(folder / filename)
            for wrong in (None, "0" * 64):
                bound = dict(checkpoints)
                if wrong is None:
                    del bound[key]
                else:
                    bound[key] = wrong
                with (
                    self.subTest(filename=filename, wrong=wrong),
                    self.assertRaises(ValueError),
                ):
                    self.automatic([folder], ["page0001"], recovery=bound)
        for path in (self.source, self.manifest, self.output / "worker-inputs.json"):
            bound = {**checkpoints, str(path): "0" * 64}
            with (
                self.subTest(path=path),
                self.assertRaisesRegex(ValueError, "checkpoint"),
            ):
                self.automatic([folder], ["page0001"], recovery=bound)
        self.assertFalse(self.archive.exists())

    def test_failed_worker_stage_count_error_and_markdown_cannot_use_recovery(self):
        self.prepare()
        folder = self.result()
        self.raw_reply(folder, (folder / "response.txt").read_text()[:-2])
        self.failed_status(folder)
        path = folder / "status.json"
        original = json.loads(path.read_bytes())
        for change in (
            {"stage": "model_request"},
            {"requestCount": 2},
            {"requestCount": True},
            {"error_name": "Error"},
            {"reason": "timeout"},
        ):
            path.write_text(json.dumps({**original, **change}), encoding="utf-8")
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.automatic(
                    [folder], ["page0001"], recovery=self.checkpoint_hashes(folder)
                )
        self.failed_status(folder)
        metadata_path = folder / "request-metadata.json"
        metadata = json.loads(metadata_path.read_bytes())
        metadata["format"] = "markdown"
        metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
        with self.assertRaises(ValueError):
            self.automatic(
                [folder], ["page0001"], recovery=self.checkpoint_hashes(folder)
            )
        self.assertFalse(self.archive.exists())

    def test_recovery_does_not_relax_raw_source_subset_or_metadata_integrity(self):
        self.prepare()
        folder = self.result()
        self.raw_reply(folder, (folder / "response.txt").read_text()[:-2])
        self.failed_status(folder)
        raw_path = folder / "raw-response.json"
        raw_original = json.loads(raw_path.read_bytes())
        for change in (
            {"stopReason": "length"},
            {"provider": "other-provider"},
            {"model": "other-model"},
            {"content": [{"type": "toolCall", "name": "forbidden"}]},
            {"content": [{"type": "text", "text": "different raw text"}]},
        ):
            raw_path.write_text(
                json.dumps({**raw_original, **change}), encoding="utf-8"
            )
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.automatic(
                    [folder], ["page0001"], recovery=self.checkpoint_hashes(folder)
                )
        raw_path.write_text(json.dumps(raw_original), encoding="utf-8")
        metadata_path = folder / "request-metadata.json"
        metadata = json.loads(metadata_path.read_bytes())
        worker_path = Path(metadata["inputsPath"])
        worker_original = worker_path.read_bytes()
        worker = json.loads(worker_original)
        worker["source"]["sha256"] = "0" * 64
        worker_path.write_text(json.dumps(worker), encoding="utf-8")
        # Rebind the manifest hash but it still must match the full prepared source.
        self.receipt(folder)
        self.failed_status(folder)
        with self.assertRaisesRegex(ValueError, "source"):
            self.automatic(
                [folder], ["page0001"], recovery=self.checkpoint_hashes(folder)
            )
        worker_path.write_bytes(worker_original)
        self.receipt(folder)
        self.failed_status(folder)
        metadata = json.loads(metadata_path.read_bytes())
        metadata["regions"][0]["draft_sha256"] = "0" * 64
        metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "metadata region"):
            self.automatic(
                [folder], ["page0001"], recovery=self.checkpoint_hashes(folder)
            )
        metadata["regions"][0]["draft_sha256"] = json.loads(self.manifest.read_bytes())[
            "regions"
        ][0]["draft_sha256"]
        metadata["inputs_sha256"] = "0" * 64
        metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "input manifest receipt"):
            self.automatic(
                [folder], ["page0001"], recovery=self.checkpoint_hashes(folder)
            )
        self.assertFalse(self.archive.exists())

    def test_recovery_rejects_other_repairs_duplicate_keys_and_invalid_inner_records(
        self,
    ):
        self.prepare()
        folder = self.result()
        proposal = json.loads((folder / "response.txt").read_bytes())
        proposal["regions"][0]["uncertain"] = []
        valid = json.dumps(proposal)
        invalid = [
            valid[:-3],  # Inner record is not closed: adding ]} cannot fix it.
            valid[:-1],  # Missing only } is not the permitted suffix.
            valid[:-2] + ",",  # Incomplete next array element.
            valid[:-2].replace('"regions": [', '"regions": [], "regions": ['),
            valid[:-2].replace(
                '"transcription":', '"id": "page0001", "transcription":'
            ),
            valid[:-2].replace('"page0001"', '"page0002"'),
            valid[:-2].replace('"uncertain": []', '"uncertain": null'),
            valid[:-2].replace('"uncertain": []', '"uncertain": "not a list"'),
            valid[:-2].replace('"uncertain": []', '"uncertain": [], "extra": true'),
            valid[:-2].replace('"Automatic source text page0001"', '""'),
            valid[:-2].replace(
                '"Automatic source text page0001"', '"https://invented.example"'
            ),
        ]
        for index, text in enumerate(invalid):
            with self.subTest(index=index):
                self.archive = self.root / f"failed_rejected_{index}.zip"
                self.raw_reply(folder, text)
                self.failed_status(folder)
                checkpoints = self.checkpoint_hashes(folder)
                before = snapshot(self.root)
                result = self.automatic([folder], ["page0001"], recovery=checkpoints)
                self.assertEqual(
                    result["warnings"],
                    [
                        {
                            "page": 1,
                            "code": "sol_proposal_rejected",
                            "message": review.PROPOSAL_REJECTED_MESSAGE,
                        }
                    ],
                )
                self.assertNotIn("Automated transcription", self.published_page(1))
                after = snapshot(self.root)
                del after[self.archive.name]
                self.assertEqual(after, before)

    def test_recovery_never_closes_a_multiple_page_wrapper(self):
        self.prepare()
        folder = self.result(["page0001", "page0002"])
        self.raw_reply(folder, (folder / "response.txt").read_text()[:-2])
        self.failed_status(folder)
        result = self.automatic(
            [folder], ["page0001", "page0002"], recovery=self.checkpoint_hashes(folder)
        )
        self.assertEqual(
            [(warning["page"], warning["code"]) for warning in result["warnings"]],
            [(1, "sol_proposal_rejected"), (2, "sol_proposal_rejected")],
        )

    def test_complete_json_still_needs_receipt_and_does_not_get_syntax_repair(self):
        self.prepare()
        folder = self.result()
        complete = self.automatic(
            [folder], ["page0001"], recovery=self.checkpoint_hashes(folder)
        )
        self.assertEqual(complete["warnings"][0]["code"], "source_uncertainty")
        self.assertIn("Automatic source text", self.published_page(1))
        self.archive = self.root / "complete_no_repair.zip"
        # Supplying external hashes never repairs a complete-status JSON run.
        self.raw_reply(folder, (folder / "response.txt").read_text()[:-2])
        result = self.automatic(
            [folder], ["page0001"], recovery=self.checkpoint_hashes(folder)
        )
        self.assertEqual(result["warnings"][0]["code"], "sol_proposal_rejected")
        self.archive = self.root / "bad_complete_receipt.zip"
        path = folder / "status.json"
        status = json.loads(path.read_bytes())
        status["response_sha256"] = "0" * 64
        path.write_text(json.dumps(status), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "receipt artifact hash"):
            self.automatic(
                [folder], ["page0001"], recovery=self.checkpoint_hashes(folder)
            )
        self.assertFalse(self.archive.exists())

    def test_automatic_collision_and_atomic_failure_leave_inputs_intact(self):
        self.prepare()
        before = snapshot(self.root)
        with (
            patch.object(review.os, "link", side_effect=OSError("publication failed")),
            self.assertRaises(OSError),
        ):
            self.automatic()
        self.assertEqual(snapshot(self.root), before)
        self.archive.write_bytes(b"existing archive")
        before = snapshot(self.root)
        with self.assertRaises(FileExistsError):
            self.automatic()
        self.assertEqual(snapshot(self.root), before)


class URIAndLiteralTests(unittest.TestCase):
    def test_native_uri_markdown_url_labels_do_not_consume_destinations(self):
        text = "[https://example.test/display](https://example.test/target)"
        self.assertEqual(
            review.native_uris(text),
            ["https://example.test/display", "https://example.test/target"],
        )
        self.assertEqual(
            review.native_uris(
                "[https://example.test/same](https://example.test/same)"
            ),
            ["https://example.test/same"],
        )

    def test_native_uri_markdown_escapes_are_decoded_without_changing_input(self):
        text = (
            r"[https://youtu.be/\_video?si=a\_b](https://youtu.be/_video?si=a_b)"
            + "\n"
            + r"https://youtu.be/bare?si=a\_b\_"
        )
        original = text
        self.assertEqual(
            review.native_uris(text),
            ["https://youtu.be/_video?si=a_b", "https://youtu.be/bare?si=a_b_"],
        )
        self.assertEqual(text, original)
        with self.assertRaises(ValueError):
            review.native_uris(r"https://example.test/unsafe\path")

    def test_native_uri_balanced_brackets_and_escaped_parens_are_literal(self):
        self.assertEqual(
            review.native_uris("[IPv6](https://[::1]/a_(b)?x[]=1)"),
            ["https://[::1]/a_(b)?x[]=1"],
        )
        self.assertEqual(
            review.native_uris(r"[Link](https://example.test/a\))"),
            ["https://example.test/a)"],
        )

    def test_native_uri_targets_and_balanced_parentheses_remain_exact(self):
        text = f"[Actual]({URI})\n<https://example.test/a_(b)>\n{URI}"
        self.assertEqual(review.native_uris(text), [URI, "https://example.test/a_(b)"])
        self.assertEqual(
            review._literal("a\\b\n\n1. repeated\n1. repeated"),
            "a\\\\b  \n  \n1\\. repeated  \n1\\. repeated",
        )


if __name__ == "__main__":
    unittest.main()
