"""Offline regressions against real docling-core, without conversion or models."""

import json
import unittest
from pathlib import Path

from docling_core.transforms.serializer.markdown import (
    MarkdownDocSerializer,
    MarkdownParams,
)
from docling_core.types.doc import DocItemLabel, DoclingDocument, TableCell, TableData

from scripts import extract_document as job

FIXTURE = Path(__file__).parent / "fixtures/headerless_table.json"


def make_document(rows, *, column_headers=(), row_headers=()):
    document = DoclingDocument(name="serializer_test")
    cells = [
        TableCell(
            text=text,
            start_row_offset_idx=row,
            end_row_offset_idx=row + 1,
            start_col_offset_idx=col,
            end_col_offset_idx=col + 1,
            column_header=(row, col) in column_headers,
            row_header=(row, col) in row_headers,
        )
        for row, values in enumerate(rows)
        for col, text in enumerate(values)
    ]
    document.add_table(
        data=TableData(
            num_rows=len(rows),
            num_cols=max(map(len, rows), default=0),
            table_cells=cells,
        )
    )
    return document


def table_rows(markdown):
    """Read generated pipe-table rows; literal cell pipes are upstream entities."""
    return [
        [cell.strip() for cell in line.strip().split("|")[1:-1]]
        for line in markdown.splitlines()
        if line.strip().startswith("|") and line.strip().endswith("|")
    ]


class MarkdownExportTests(unittest.TestCase):
    def assert_headerless_rows(self, markdown, expected):
        rows = table_rows(markdown)
        self.assertEqual(len(rows), len(expected) + 2)
        self.assertEqual(rows[0], [""] * len(expected[0]))
        for separator in rows[1]:
            self.assertRegex(separator, r"^:?-+:?$")
        self.assertEqual(rows[2:], expected)

    def test_headerless_fixture_retains_all_data_rows_without_mutation(self):
        # Synthetic 3x4 table with row-header flags but no column headers.
        data = TableData.model_validate(json.loads(FIXTURE.read_text()))
        self.assertEqual((data.num_rows, data.num_cols), (3, 4))
        self.assertEqual(len(data.table_cells), 12)
        self.assertFalse(any(cell.column_header for cell in data.table_cells))
        self.assertEqual(
            [cell.text for cell in data.table_cells if cell.row_header],
            ["Group Alpha", "Group Beta", "Group Gamma"],
        )
        self.assertTrue(
            all(cell.row_span == cell.col_span == 1 for cell in data.table_cells)
        )
        document = DoclingDocument(name="headerless_table")
        document.add_table(data=data)
        original = document.model_dump()
        expected = [[cell.text for cell in row] for row in data.grid]

        # Establish that this fixture actually reproduces upstream's promotion.
        stock = MarkdownDocSerializer(doc=document).serialize().text
        self.assertEqual(stock, document.export_to_markdown())
        self.assertEqual(table_rows(stock)[0], expected[0])
        self.assertEqual(table_rows(stock)[2:], expected[1:])

        actual = job.export_markdown(document)
        self.assert_headerless_rows(actual, expected)
        self.assertEqual(document.model_dump(), original)
        self.assertEqual(job.export_markdown(document), actual)
        self.assertEqual(document.model_dump(), original)

    def test_any_recognized_column_header_bypasses_policy(self):
        rows = [["Group", "Amount"], ["Detail", "Units"], ["Data", "0007"]]
        cases = {
            "ordinary": {(0, 0), (0, 1)},
            "partial": {(0, 1)},
            "stacked": {(0, 0), (0, 1), (1, 0), (1, 1)},
            "later_row_only": {(1, 1)},
        }
        for name, headers in cases.items():
            with self.subTest(name=name):
                document = make_document(rows, column_headers=headers)
                original = document.model_dump()
                self.assertEqual(
                    job.export_markdown(document), document.export_to_markdown()
                )
                self.assertEqual(document.model_dump(), original)

    def test_row_headers_are_not_column_headers(self):
        rows = [["Only row", "0001"]]
        document = make_document(rows, row_headers={(0, 0)})
        original = document.model_dump()
        self.assert_headerless_rows(job.export_markdown(document), rows)
        self.assertEqual(document.model_dump(), original)

    def test_cell_escaping_and_numeric_strings_use_upstream_rendering(self):
        rows = [
            ["left|right\nnext", "000123", "12345678901234567890.00100"],
            ["second", "-0004.500", "0.00000000000000000100"],
        ]
        document = make_document(rows)
        expected = [
            [text.replace("\n", " ").replace("|", "&#124;") for text in row]
            for row in rows
        ]
        self.assert_headerless_rows(job.export_markdown(document), expected)

    def test_caption_footnote_and_neighboring_text_survive(self):
        document = DoclingDocument(name="caption_test")
        document.add_text(label=DocItemLabel.PARAGRAPH, text="Before table")
        caption = document.add_text(
            label=DocItemLabel.CAPTION, text="Table caption | with a literal pipe"
        )
        table = document.add_table(
            data=make_document([["actual data", "42"]]).tables[0].data,
            caption=caption,
        )
        footnote = document.add_text(
            label=DocItemLabel.FOOTNOTE, text="A table footnote"
        )
        table.footnotes.append(footnote.get_ref())
        document.add_text(label=DocItemLabel.PARAGRAPH, text="After table")
        original = document.model_dump()

        actual = job.export_markdown(document)
        self.assert_headerless_rows(actual, [["actual data", "42"]])
        parts = [
            "Before table",
            "Table caption | with a literal pipe",
            "actual data",
            "A table footnote",
            "After table",
        ]
        positions = [actual.index(part) for part in parts]
        self.assertEqual(positions, sorted(positions))
        for part in parts:
            self.assertEqual(actual.count(part), 1)
        self.assertEqual(document.model_dump(), original)

    def test_empty_dimensions_do_not_fabricate_a_table(self):
        for num_rows, num_cols in ((0, 0), (0, 3), (2, 0)):
            with self.subTest(num_rows=num_rows, num_cols=num_cols):
                document = DoclingDocument(name="empty_table")
                caption = document.add_text(
                    label=DocItemLabel.CAPTION, text="An empty table caption"
                )
                document.add_table(
                    data=TableData(num_rows=num_rows, num_cols=num_cols),
                    caption=caption,
                )
                original = document.model_dump()
                actual = job.export_markdown(document)
                self.assertEqual(actual, document.export_to_markdown())
                self.assertIn("An empty table caption", actual)
                self.assertEqual(table_rows(actual), [])
                self.assertEqual(document.model_dump(), original)

    def test_spans_match_upstream_grid_rendering_with_neutral_header(self):
        document = make_document(
            [
                ["merged|text", "", "one"],
                ["", "", "two"],
                ["last", "row", "three"],
            ]
        )
        table = document.tables[0]
        table.data.table_cells = [
            table.data.table_cells[0].model_copy(
                update={
                    "row_span": 2,
                    "col_span": 2,
                    "end_row_offset_idx": 2,
                    "end_col_offset_idx": 2,
                }
            ),
            *[
                cell
                for cell in table.data.table_cells
                if cell.start_col_offset_idx == 2 or cell.start_row_offset_idx == 2
            ],
        ]
        original = document.model_dump()
        # This is upstream's existing span flattening, not a new span policy.
        grid_text = [[cell.text for cell in row] for row in table.data.grid]
        neutral = make_document(
            [[""] * 3, *grid_text],
            column_headers={(0, col) for col in range(3)},
        )
        self.assertEqual(job.export_markdown(document), neutral.export_to_markdown())
        self.assertEqual(document.model_dump(), original)

    def test_picture_child_traversal_exposes_labels_once_without_mutation(self):
        document = DoclingDocument(name="picture_text_test")
        document.add_text(label=DocItemLabel.PARAGRAPH, text="Before diagram")
        caption = document.add_text(
            label=DocItemLabel.CAPTION, text="A real diagram caption"
        )
        picture = document.add_picture(caption=caption)
        labels = ["Upper branch label", "Lower branch label"]
        for text in labels:
            document.add_text(label=DocItemLabel.TEXT, text=text, parent=picture)
        document.add_text(label=DocItemLabel.PARAGRAPH, text="After diagram")
        original = document.model_dump()

        # The existing VLM default must not gain newly traversed picture text.
        default = job.export_markdown(document)
        self.assertEqual(default, document.export_to_markdown())
        self.assertEqual(
            job.export_markdown(document, traverse_pictures=False), default
        )
        for text in labels:
            self.assertNotIn(text, default)

        actual = job.export_markdown(document, traverse_pictures=True)
        self.assertEqual(
            actual,
            MarkdownDocSerializer(
                doc=document, params=MarkdownParams(traverse_pictures=True)
            )
            .serialize()
            .text,
        )
        for text in [
            "Before diagram",
            "A real diagram caption",
            *labels,
            "After diagram",
        ]:
            self.assertEqual(actual.count(text), 1)
        self.assertLess(actual.index("Before diagram"), actual.index(labels[0]))
        self.assertLess(actual.index(labels[-1]), actual.index("After diagram"))
        self.assertEqual(document.model_dump(), original)
        self.assertEqual(job.export_markdown(document, traverse_pictures=True), actual)
        self.assertEqual(document.model_dump(), original)

    def test_table_like_code_and_other_document_content_are_unchanged(self):
        document = DoclingDocument(name="not_a_recognized_table")
        document.add_text(label=DocItemLabel.PARAGRAPH, text="Ordinary text")
        document.add_text(
            label=DocItemLabel.CODE,
            text="| A | B |\n| --- | --- |\n| C | D |",
        )
        document.add_picture()
        self.assertEqual(job.export_markdown(document), document.export_to_markdown())


if __name__ == "__main__":
    unittest.main()
