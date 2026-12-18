import contextlib
import io
import os
import stat
import struct
import tempfile
import unittest
import warnings
import zlib
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile, ZipInfo

from PIL import Image

from scripts.collect_extraction import collect_extraction, main

ROOT = Path(__file__).resolve().parents[1]


class CollectionTests(unittest.TestCase):
    def setUp(self):
        cache = ROOT / ".cache/tests"
        cache.mkdir(parents=True, exist_ok=True)
        temporary = tempfile.TemporaryDirectory(dir=cache)
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.archive = self.root / "transfer.zip"
        self.output = self.root / "pdf"
        self.project = self.output / "weekly_profile"
        self.content = {
            "weekly_profile/document.md": "<!-- Source page 2 -->\n\nCafé → 日本語\n\n<!-- Source page 4 -->\n\nEnd\n".encode(),
            "weekly_profile/pages/page_0002.md": "Café → 日本語\n".encode(),
            "weekly_profile/pages/page_0004.md": b"End\n",
        }

    def make_zip(self, extras=()):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            with ZipFile(self.archive, "w") as archive:
                for name, content in self.content.items():
                    archive.writestr(name, content)
                for name, content in extras:
                    archive.writestr(name, content)

    def png(self, color="red"):
        buffer = io.BytesIO()
        with Image.new("RGB", (2, 2), color) as image:
            image.save(buffer, format="PNG")
        return buffer.getvalue()

    def png_payload(self, width=2, height=2, *, compressed=None):
        """Small PNG chunks with adjustable headers/IDAT and valid chunk CRCs."""

        def chunk(kind, data):
            return (
                struct.pack(">I", len(data))
                + kind
                + data
                + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)
            )

        if compressed is None:
            compressed = zlib.compress((b"\x00" + b"\xff\x00\x00" * 2) * 2)
        header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
        return (
            b"\x89PNG\r\n\x1a\n"
            + chunk(b"IHDR", header)
            + chunk(b"IDAT", compressed)
            + chunk(b"IEND", b"")
        )

    def illustrate(self):
        native = b"[Native source](https://example.test/source?q=1#section)\n"
        self.content = {
            "weekly_profile/document.md": (
                b"<!-- Source page 2 -->\n\n"
                b"![Original source page 2](assets/page_0002.png)\n\n"
                + native
                + "\nCafé → 日本語\n\n".encode()
                + b"<!-- Source page 4 -->\n\n"
                b"![Original source page 4](assets/page_0004.png)\n\nEnd\n"
            ),
            "weekly_profile/pages/page_0002.md": (
                b"![Original source page 2](../assets/page_0002.png)\n\n"
                + native
                + "\nCafé → 日本語\n".encode()
            ),
            "weekly_profile/pages/page_0004.md": (
                b"![Original source page 4](../assets/page_0004.png)\n\nEnd\n"
            ),
        }
        self.assets = {
            "weekly_profile/assets/page_0002.png": self.png(),
            "weekly_profile/assets/page_0004.png": self.png("blue"),
        }

    def make_illustrated_zip(self, extras=()):
        self.make_zip([*self.assets.items(), *extras])

    def snapshot(self):
        return {
            str(path.relative_to(self.root)): (
                ("symlink", str(path.readlink()))
                if path.is_symlink()
                else None
                if path.is_dir()
                else path.read_bytes()
            )
            for path in self.root.rglob("*")
        }

    def collect(self):
        return collect_extraction(self.archive, self.output, "weekly_profile")

    def test_flat_publication_preserves_bytes_and_keeps_only_content(self):
        self.make_zip()
        original = self.archive.read_bytes()
        destination = self.collect()
        self.assertEqual(destination, self.project / "document.md")
        self.assertEqual(
            destination.read_bytes(), self.content["weekly_profile/document.md"]
        )
        self.assertEqual(
            {
                str(path.relative_to(self.project))
                for path in self.project.rglob("*")
                if path.is_file()
            },
            {"document.md", "pages/page_0002.md", "pages/page_0004.md"},
        )
        self.assertEqual(self.archive.read_bytes(), original)
        self.assertEqual(list(self.output.iterdir()), [self.project])

    def test_recovery_adds_missing_pages_without_rewriting_combined_content_or_logs(
        self,
    ):
        self.make_zip()
        self.project.mkdir(parents=True)
        existing = self.project / "document.md"
        existing.write_bytes(self.content["weekly_profile/document.md"])
        before = existing.stat().st_mtime_ns
        failure = self.project / "failure.log"
        failure.write_text("preserve until a fresh successful job")
        self.collect()
        self.collect()  # Idempotent byte-identical collection.
        self.assertEqual(existing.stat().st_mtime_ns, before)
        self.assertEqual(failure.read_text(), "preserve until a fresh successful job")
        self.assertTrue((self.project / "pages/page_0004.md").is_file())

    def test_differing_content_and_symlinks_are_never_overwritten(self):
        self.make_zip()
        self.project.mkdir(parents=True)
        destination = self.project / "document.md"
        destination.write_text("prior content")
        with self.assertRaises(FileExistsError):
            self.collect()
        self.assertEqual(destination.read_text(), "prior content")
        destination.unlink()
        destination.symlink_to(self.root / "missing")
        with self.assertRaises(FileExistsError):
            self.collect()
        self.assertTrue(destination.is_symlink())

    def test_unsafe_duplicate_unexpected_or_cross_project_members(self):
        self.make_zip()
        for name in (
            "../escape.md",
            "/absolute.md",
            "weekly_profile/../escape.md",
            "weekly_profile/document.json",
            "weekly_profile/pages/",
            "weekly_profile/document.md",
            "other/document.md",
        ):
            with self.subTest(name=name):
                self.make_zip([(name, b"bad")])
                with self.assertRaises(ValueError):
                    self.collect()
                self.assertFalse(self.project.exists())
        link = ZipInfo("weekly_profile/pages/page_0002.md")
        link.create_system = 3
        link.external_attr = (stat.S_IFLNK | 0o777) << 16
        self.content[link] = self.content.pop(link.filename)
        self.make_zip()
        with self.assertRaises(ValueError):
            self.collect()

    def test_missing_pages_and_wrong_page_markers_are_rejected(self):
        del self.content["weekly_profile/pages/page_0004.md"]
        self.make_zip()
        with self.assertRaisesRegex(ValueError, "markers"):
            self.collect()
        del self.content["weekly_profile/pages/page_0002.md"]
        self.make_zip()
        with self.assertRaisesRegex(ValueError, "per-page"):
            self.collect()

    def test_blank_page_content_is_valid_but_combined_content_is_not_empty(self):
        self.content["weekly_profile/pages/page_0002.md"] = b""
        self.make_zip()
        self.collect()
        self.assertEqual((self.project / "pages/page_0002.md").read_bytes(), b"")

    def test_invalid_markdown_or_notebook_wrapper_is_rejected_before_publication(self):
        key = "weekly_profile/document.md"
        for value in (b"", b" \n", b"\xff", b'{"nbformat":4,"cells":[]}'):
            with self.subTest(value=value):
                self.content[key] = value
                self.make_zip()
                with self.assertRaises(ValueError):
                    self.collect()
                self.assertFalse(self.project.exists())

    def test_publish_failure_rolls_back_only_new_files(self):
        self.make_zip()
        self.project.mkdir(parents=True)
        keep = self.project / "failure.log"
        keep.write_text("analysis evidence")
        link = os.link
        calls = 0

        def fail_second(source, destination):
            nonlocal calls
            calls += 1
            if calls == 2:
                raise OSError("disk failure")
            return link(source, destination)

        with (
            patch("scripts.collect_extraction.os.link", side_effect=fail_second),
            self.assertRaisesRegex(OSError, "disk failure"),
        ):
            self.collect()
        self.assertEqual(list(self.project.iterdir()), [keep])
        self.assertEqual(keep.read_text(), "analysis evidence")
        self.assertEqual(list(self.output.iterdir()), [self.project])

    def test_optional_original_page_assets_publish_and_reuse(self):
        self.illustrate()
        self.make_illustrated_zip()
        archive_before = self.archive.read_bytes()
        self.assertEqual(self.collect(), self.project / "document.md")
        times = {
            name: (self.output / name).stat().st_mtime_ns
            for name in {**self.content, **self.assets}
        }
        failure = self.project / "failure.log"
        failure.write_bytes(b"preserve existing extraction assessment")
        self.collect()
        for name, data in {**self.content, **self.assets}.items():
            target = self.output / name
            self.assertEqual(target.read_bytes(), data)
            self.assertEqual(target.stat().st_mtime_ns, times[name])
        self.assertEqual(
            failure.read_bytes(), b"preserve existing extraction assessment"
        )
        self.assertEqual(self.archive.read_bytes(), archive_before)
        self.assertEqual(
            {
                str(path.relative_to(self.project))
                for path in self.project.rglob("*")
                if path.is_file()
            },
            {
                "document.md",
                "pages/page_0002.md",
                "pages/page_0004.md",
                "assets/page_0002.png",
                "assets/page_0004.png",
                "failure.log",
            },
        )

    def test_invalid_png_assets_are_rejected_before_publication(self):
        jpeg = io.BytesIO()
        with Image.new("RGB", (2, 2)) as image:
            image.save(jpeg, format="JPEG")
        bad_crc = bytearray(self.png())
        bad_crc[bad_crc.index(b"IDAT") + 4] ^= 1
        cases = {
            "not_an_image": b"not a PNG",
            "disguised_jpeg": jpeg.getvalue(),
            "truncated_png": self.png()[:-12],
            "bad_chunk_crc": bytes(bad_crc),
            "undecodable_idat_with_valid_crc": self.png_payload(
                compressed=b"not a zlib stream"
            ),
            "zero_width": self.png_payload(width=0),
            "zero_height": self.png_payload(height=0),
            "over_100_megapixels": self.png_payload(width=10_001, height=10_000),
        }
        for name, data in cases.items():
            with self.subTest(name=name), warnings.catch_warnings():
                warnings.simplefilter("ignore", Image.DecompressionBombWarning)
                self.output = self.root / f"invalid_{name}"
                self.project = self.output / "weekly_profile"
                self.illustrate()
                self.assets["weekly_profile/assets/page_0004.png"] = data
                self.make_illustrated_zip()
                before = self.snapshot()
                with self.assertRaises(ValueError):
                    self.collect()
                self.assertEqual(self.snapshot(), before)
                self.assertFalse(self.project.exists())

    def test_missing_orphan_and_wrong_page_assets_are_rejected(self):
        for index, replacement in enumerate((None, "page_0006.png", "page_0000.png")):
            with self.subTest(replacement=replacement):
                self.output = self.root / f"missing_{index}"
                self.project = self.output / "weekly_profile"
                self.illustrate()
                data = self.assets.pop("weekly_profile/assets/page_0004.png")
                if replacement is not None:
                    self.assets[f"weekly_profile/assets/{replacement}"] = data
                self.make_illustrated_zip()
                with self.assertRaises(ValueError):
                    self.collect()
                self.assertFalse(self.project.exists())
        self.output = self.root / "orphan_asset"
        self.project = self.output / "weekly_profile"
        self.illustrate()
        self.assets["weekly_profile/assets/page_0006.png"] = self.png("green")
        self.make_illustrated_zip()
        with self.assertRaises(ValueError):
            self.collect()
        self.assertFalse(self.project.exists())

    def test_illustrated_markdown_requires_safe_context_specific_png_targets(self):
        for context_index, context in enumerate(("document.md", "pages/page_0002.md")):
            expected = (
                "assets/page_0002.png"
                if context == "document.md"
                else "../assets/page_0002.png"
            )
            bad_targets = [
                "https://example.test/external.png",
                "http://example.test/a.png",
                "file:///outside.png",
                "//example.test/a.png",
                "data:image/png;base64,aW52YWxpZA==",
                "/assets/page_0002.png",
                "\\assets\\page_0002.png",
                "../../assets/page_0002.png",
                "assets/../assets/page_0002.png",
                "assets/%70age_0002.png",
                "../assets/page_0002.png?download=1",
                "../assets/page_0002.png#fragment",
                "assets/page_0002.jpg",
                "assets/page_0006.png",
                "../assets/page_0002.png"
                if context == "document.md"
                else "assets/page_0002.png",
            ]
            if context != "document.md":
                bad_targets.append("../assets/page_0004.png")
            for index, target in enumerate(bad_targets):
                with self.subTest(context=context, target=target):
                    self.output = self.root / f"bad_target_{context_index}_{index}"
                    self.project = self.output / "weekly_profile"
                    self.illustrate()
                    key = f"weekly_profile/{context}"
                    self.content[key] = self.content[key].replace(
                        expected.encode(), target.encode(), 1
                    )
                    self.make_illustrated_zip()
                    with self.assertRaises(ValueError):
                        self.collect()
                    self.assertFalse(self.project.exists())

    def test_reference_style_external_image_is_not_a_native_hyperlink(self):
        self.illustrate()
        self.content["weekly_profile/pages/page_0002.md"] = (
            b"![External source image][remote]\n\n"
            b"[remote]: https://example.test/external.png\n"
        )
        self.make_illustrated_zip()
        with self.assertRaises(ValueError):
            self.collect()
        self.assertFalse(self.project.exists())

    def test_document_header_cannot_hide_images_outside_page_blocks(self):
        for prefix in (
            b"![outside](https://example.test/image.png)\n",
            b'<img src="https://example.test/image.png">\n',
            b"![outside](assets/page_0002.png)\n",
        ):
            with self.subTest(prefix=prefix):
                self.illustrate()
                name = "weekly_profile/document.md"
                self.content[name] = prefix + self.content[name]
                self.make_illustrated_zip()
                before = self.snapshot()
                with self.assertRaises(ValueError):
                    self.collect()
                self.assertEqual(self.snapshot(), before)

    def test_duplicate_archive_assets_are_rejected(self):
        self.illustrate()
        self.make_illustrated_zip(
            [("weekly_profile/assets/page_0004.png", self.png("green"))]
        )
        with self.assertRaises(ValueError):
            self.collect()
        self.assertFalse(self.project.exists())

    def test_symlink_archive_assets_are_rejected(self):
        self.illustrate()
        link = ZipInfo("weekly_profile/assets/page_0004.png")
        link.create_system = 3
        link.external_attr = (stat.S_IFLNK | 0o777) << 16
        self.assets[link] = self.assets.pop(link.filename)
        self.make_illustrated_zip()
        with self.assertRaises(ValueError):
            self.collect()
        self.assertFalse(self.project.exists())

    def test_existing_assets_paths_and_symlink_directories_are_preserved(self):
        self.illustrate()
        self.make_illustrated_zip()
        for index, kind in enumerate(
            (
                "file",
                "symlink",
                "dangling",
                "foreign",
                "asset_symlink",
                "asset_directory",
            )
        ):
            with self.subTest(kind=kind):
                self.output = self.root / f"occupied_{index}"
                self.project = self.output / "weekly_profile"
                self.project.mkdir(parents=True)
                assets = self.project / "assets"
                if kind == "file":
                    assets.write_bytes(b"not a directory")
                elif kind == "symlink":
                    elsewhere = self.root / "elsewhere"
                    elsewhere.mkdir()
                    assets.symlink_to(elsewhere, target_is_directory=True)
                elif kind == "dangling":
                    assets.symlink_to(self.root / "missing-assets")
                else:
                    assets.mkdir()
                    if kind == "asset_symlink":
                        original = self.root / "outside-original.png"
                        original.write_bytes(
                            self.assets["weekly_profile/assets/page_0004.png"]
                        )
                        (assets / "page_0004.png").symlink_to(original)
                    elif kind == "asset_directory":
                        (assets / "page_0004.png").mkdir()
                    else:
                        (assets / "unrelated.png").write_bytes(self.png())
                before = self.snapshot()
                with self.assertRaises(FileExistsError):
                    self.collect()
                self.assertEqual(self.snapshot(), before)

    def test_differing_later_asset_is_preflighted_before_any_publication(self):
        self.illustrate()
        self.make_illustrated_zip()
        assets = self.project / "assets"
        assets.mkdir(parents=True)
        (assets / "page_0004.png").write_bytes(self.png("green"))
        (self.project / "failure.log").write_bytes(b"existing failure evidence")
        before = self.snapshot()
        with (
            patch("scripts.collect_extraction.os.link", wraps=os.link) as publish,
            self.assertRaises(FileExistsError),
        ):
            self.collect()
        publish.assert_not_called()
        self.assertEqual(self.snapshot(), before)

    def test_asset_publication_rolls_back_late_failure_but_keeps_existing_content(self):
        self.illustrate()
        self.make_illustrated_zip()
        link = os.link
        for existing_asset in (False, True):
            with self.subTest(existing_asset=existing_asset):
                self.output = self.root / f"rollback_{existing_asset}"
                self.project = self.output / "weekly_profile"
                self.project.mkdir(parents=True)
                (self.project / "failure.log").write_bytes(
                    b"keep investigation evidence"
                )
                if existing_asset:
                    (self.project / "assets").mkdir()
                    (self.project / "assets/page_0002.png").write_bytes(
                        self.assets["weekly_profile/assets/page_0002.png"]
                    )
                before = self.snapshot()
                destinations = []

                def fail_at_combined(source, destination, destinations=destinations):
                    destinations.append(destination)
                    if destination == self.project / "document.md":
                        raise OSError("late publication failure")
                    return link(source, destination)

                with (
                    patch(
                        "scripts.collect_extraction.os.link",
                        side_effect=fail_at_combined,
                    ),
                    self.assertRaises(OSError),
                ):
                    self.collect()
                self.assertIn(self.project / "assets/page_0004.png", destinations)
                self.assertIn(self.project / "pages/page_0004.md", destinations)
                self.assertEqual(self.snapshot(), before)

    def test_markdown_only_baseline_keeps_legacy_images_and_native_hyperlinks(self):
        page = (
            b"![Legacy remote image](https://example.test/legacy.png)\n\n"
            b"[Native source](https://example.test/source?q=1#section)\n"
        )
        self.content["weekly_profile/pages/page_0002.md"] = page
        self.content["weekly_profile/document.md"] = (
            b"<!-- Source page 2 -->\n\n" + page + b"\n<!-- Source page 4 -->\n\nEnd\n"
        )
        self.make_zip()
        self.collect()
        for name, data in self.content.items():
            self.assertEqual((self.output / name).read_bytes(), data)
        self.assertFalse((self.project / "assets").exists())

    def test_cli_needs_only_project_and_archive(self):
        self.make_zip()
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            main(
                [
                    "--archive",
                    str(self.archive),
                    "--output-root",
                    str(self.output),
                    "--project",
                    "weekly_profile",
                ]
            )
        self.assertEqual(stdout.getvalue().strip(), str(self.project / "document.md"))


if __name__ == "__main__":
    unittest.main()
