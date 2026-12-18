"""CPU-only reviewed crop preparation and uncorrected baseline-draft checks."""

import contextlib
import copy
import hashlib
import io
import json
import math
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from docling_core.types.doc import (
    BoundingBox,
    CoordOrigin,
    DocItemLabel,
    DoclingDocument,
    ProvenanceItem,
    Size,
)
from PIL import Image

from scripts import prepare_vision_trials as preparation
from tests.test_extract_document import LocalFiles


def add_text(document, text, box, *, page=1, origin=CoordOrigin.TOPLEFT):
    left, top, right, bottom = box
    if origin == CoordOrigin.BOTTOMLEFT:
        height = document.pages[page].size.height
        top, bottom = height - top, height - bottom
    return document.add_text(
        label=DocItemLabel.PARAGRAPH,
        text=text,
        prov=ProvenanceItem(
            page_no=page,
            bbox=BoundingBox(l=left, t=top, r=right, b=bottom, coord_origin=origin),
            charspan=(0, len(text)),
        ),
    )


def document(page=1):
    result = DoclingDocument(name=f"baseline_page_{page}")
    result.add_page(page_no=page, size=Size(width=100, height=100))
    return result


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


class RegionDraftTests(unittest.TestCase):
    def test_coordinate_origins_preserve_wrong_ocr_and_existing_reading_order(self):
        for origin in (CoordOrigin.TOPLEFT, CoordOrigin.BOTTOMLEFT):
            with self.subTest(origin=origin):
                doc = document()
                add_text(doc, "misspelled lable", (5, 30, 40, 40), origin=origin)
                add_text(doc, "Sectlon heading", (5, 5, 40, 15), origin=origin)
                add_text(doc, "Repeated caption", (5, 20, 40, 25), origin=origin)
                add_text(doc, "Repeated caption", (5, 40, 40, 45), origin=origin)
                self.assertEqual(
                    preparation.region_draft(doc, 1, [0, 0, 100, 100], 2),
                    "misspelled lable\n\nSectlon heading\n\n"
                    "Repeated caption\n\nRepeated caption",
                )

    def test_overlap_uses_scaled_item_area_threshold_and_emits_each_item_once(self):
        doc = document()
        doc.add_page(page_no=2, size=Size(width=100, height=100))
        included = add_text(doc, "exact half", (10, 10, 30, 30))
        included.prov.append(included.prov[0].model_copy())
        add_text(doc, "less than half", (0, 10, 29, 30))
        add_text(doc, "touch only", (0, 10, 20, 30))
        add_text(doc, "zero area", (30, 10, 30, 30))
        add_text(doc, "other source page", (20, 10, 30, 30), page=2)
        self.assertEqual(
            preparation.region_draft(doc, 1, [40, 0, 80, 100], 2),
            "exact half",
        )


class PrepareTests(LocalFiles):
    def setUp(self):
        super().setUp()
        self.write_pdf()
        self.original = self.source.read_bytes()
        self.archive = self.root / "baseline-diagnostics.zip"
        with ZipFile(self.archive, "w") as archive:
            for number in (1, 2):
                doc = document(number)
                add_text(
                    doc,
                    f"uncorrected Tower page {number}",
                    (5, 5, 40, 15),
                    page=number,
                )
                archive.writestr(f"pages/page_{number:04d}.json", doc.model_dump_json())
        self.spec = {
            "source": self.source.name,
            "source_sha256": hashlib.sha256(self.original).hexdigest(),
            "render_scale": 2.0,
            "regions": [
                {
                    "id": label,
                    "page": number,
                    "crop_px": [0, 0, 100, 100],
                    "egret_archive": self.archive.name,
                    "expected_labels": ["LOCAL_GOLDEN_ONLY"],
                    "relationships": ["LOCAL_RELATIONSHIP_ONLY"],
                    "forbidden_claims": ["LOCAL_FORBIDDEN_ONLY"],
                    "correction_targets": ["LOCAL_CORRECTION_ONLY"],
                }
                for label, number in (("first", 1), ("second", 2))
            ],
        }
        self.spec_path = self.root / "reviewed.json"
        self.output = self.root / "prepared"

    def write_pdf(self, rotation=0):
        import pypdfium2

        pdf = pypdfium2.PdfDocument.new()
        try:
            for number in (1, 2):
                page = pdf.new_page(100, 100)
                if number == 2:
                    page.set_rotation(rotation)
                page.close()
            pdf.save(str(self.source))
        finally:
            pdf.close()

    def write_spec(self, spec=None):
        self.spec_path.write_text(json.dumps(self.spec if spec is None else spec))

    def test_real_pdf_crops_drafts_hashes_and_transport_exclude_local_goldens(self):
        self.write_spec()
        reviewed = self.spec_path.read_bytes()
        transfer = preparation.prepare(self.spec_path, self.output, root=self.root)
        self.assertEqual(transfer, self.output / "inputs.zip")
        manifest = json.loads((self.output / "inputs.json").read_text())
        self.assertEqual(set(manifest), {"source_sha256", "render_scale", "regions"})
        self.assertEqual(manifest["source_sha256"], self.spec["source_sha256"])
        self.assertEqual(manifest["render_scale"], 2.0)
        for number, region in enumerate(manifest["regions"], 1):
            self.assertEqual(region["source_page"], number)
            self.assertEqual(region["crop_px"], [0, 0, 100, 100])
            self.assertEqual(region["size"], [100, 100])
            with Image.open(self.output / region["image"]) as image:
                self.assertEqual(image.format, "PNG")
                self.assertEqual(image.size, (100, 100))
            draft = self.output / region["draft"]
            self.assertEqual(draft.read_text(), f"uncorrected Tower page {number}")
            for key in ("image", "draft"):
                self.assertEqual(
                    region[f"{key}_sha256"],
                    hashlib.sha256(
                        (self.output / region[key]).read_bytes()
                    ).hexdigest(),
                )
        with ZipFile(transfer) as archive:
            self.assertEqual(
                set(archive.namelist()),
                {
                    "inputs.json",
                    "crops/first.png",
                    "crops/second.png",
                    "drafts/first.txt",
                    "drafts/second.txt",
                },
            )
            for name in archive.namelist():
                self.assertEqual(archive.read(name), (self.output / name).read_bytes())
            self.assertNotIn(b"LOCAL_", archive.read("inputs.json"))
            self.assertNotIn(b"egret_archive", archive.read("inputs.json"))
        self.assertEqual(self.source.read_bytes(), self.original)
        self.assertEqual(self.spec_path.read_bytes(), reviewed)

    def test_cli_requires_explicit_spec_and_output_before_preparation(self):
        for arguments in ([], ["--spec", "local.json"], ["--output", "local-cache"]):
            with (
                self.subTest(arguments=arguments),
                patch("sys.argv", ["prepare_vision_trials", *arguments]),
                patch.object(preparation, "prepare") as prepare,
                contextlib.redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit) as error,
            ):
                preparation.main()
            self.assertEqual(error.exception.code, 2)
            prepare.assert_not_called()

    def test_cli_forwards_explicit_spec_and_output(self):
        with (
            patch(
                "sys.argv",
                [
                    "prepare_vision_trials",
                    "--spec",
                    str(self.spec_path),
                    "--output",
                    str(self.output),
                ],
            ),
            patch.object(preparation, "prepare") as prepare,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            preparation.main()
        prepare.assert_called_once_with(self.spec_path, self.output)

    def test_invalid_later_region_or_source_policy_never_creates_output(self):
        changes = [
            ("source_hash", lambda spec: spec.update(source_sha256="0" * 64)),
            ("empty", lambda spec: spec.update(regions=[])),
            ("zero_scale", lambda spec: spec.update(render_scale=0)),
            ("infinite_scale", lambda spec: spec.update(render_scale=math.inf)),
            ("nan_scale", lambda spec: spec.update(render_scale=math.nan)),
            ("duplicate", lambda spec: spec["regions"][1].update(id="first")),
            ("unsafe_id", lambda spec: spec["regions"][1].update(id="../second")),
            ("page_zero", lambda spec: spec["regions"][1].update(page=0)),
            ("page_bool", lambda spec: spec["regions"][1].update(page=True)),
            ("page_outside", lambda spec: spec["regions"][1].update(page=3)),
        ]
        for name, box in (
            ("negative", [-1, 0, 100, 100]),
            ("outside", [0, 0, 201, 100]),
            ("reversed", [100, 0, 0, 100]),
            ("empty_box", [0, 0, 0, 100]),
            ("float", [0, 0, 100.0, 100]),
            ("boolean", [False, 0, 100, 100]),
            ("short", [0, 0, 100]),
            ("no_draft", [150, 150, 200, 200]),
        ):
            changes.append(
                (name, lambda spec, box=box: spec["regions"][1].update(crop_px=box))
            )
        for name, change in changes:
            with self.subTest(name=name):
                spec = copy.deepcopy(self.spec)
                change(spec)
                self.write_spec(spec)
                before = snapshot(self.root)
                with self.assertRaises(ValueError):
                    preparation.prepare(self.spec_path, self.output, root=self.root)
                self.assertEqual(snapshot(self.root), before)
                self.assertFalse(self.output.exists())

    def test_rotated_later_page_is_rejected_before_output(self):
        self.write_pdf(rotation=90)
        self.spec["source_sha256"] = hashlib.sha256(
            self.source.read_bytes()
        ).hexdigest()
        self.write_spec()
        before = snapshot(self.root)
        with self.assertRaises(ValueError):
            preparation.prepare(self.spec_path, self.output, root=self.root)
        self.assertEqual(snapshot(self.root), before)

    def test_diagnostic_document_must_match_the_exact_source_page(self):
        for pages in ((1,), (1, 2)):
            with self.subTest(pages=pages):
                wrong = document(pages[0])
                if len(pages) > 1:
                    wrong.add_page(page_no=2, size=Size(width=100, height=100))
                with ZipFile(self.archive, "w") as archive:
                    good = document()
                    add_text(good, "first draft", (5, 5, 40, 15))
                    archive.writestr("pages/page_0001.json", good.model_dump_json())
                    archive.writestr("pages/page_0002.json", wrong.model_dump_json())
                self.write_spec()
                before = snapshot(self.root)
                with self.assertRaises(ValueError):
                    preparation.prepare(self.spec_path, self.output, root=self.root)
                self.assertEqual(snapshot(self.root), before)

    def test_existing_prepared_targets_and_dangling_symlinks_are_preserved(self):
        self.write_spec()
        for index, name in enumerate(("crops", "drafts", "inputs.json", "inputs.zip")):
            with self.subTest(name=name):
                output = self.root / f"occupied_{index}"
                output.mkdir()
                target = output / name
                if name == "crops":
                    target.mkdir()
                elif name == "drafts":
                    target.symlink_to(self.root / "absent")
                else:
                    target.write_bytes(b"existing reviewed artifact")
                before = snapshot(self.root)
                with self.assertRaises(FileExistsError):
                    preparation.prepare(self.spec_path, output, root=self.root)
                self.assertEqual(snapshot(self.root), before)


if __name__ == "__main__":
    unittest.main()
