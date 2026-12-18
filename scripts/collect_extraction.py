"""Publish validated Markdown and optional original-page PNGs without overwrites."""

import argparse
import io
import json
import os
import re
import stat
import tempfile
from pathlib import Path
from zipfile import BadZipFile, ZipFile

from PIL import Image

from scripts.extract_document import project_directory


def markdown_text(data: bytes, name: str, *, allow_blank: bool = False) -> str:
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as error:
        raise ValueError(f"{name}: expected UTF-8 Markdown") from error
    if not allow_blank and not text.lstrip("\ufeff").strip():
        raise ValueError(f"{name}: content is empty")
    try:
        value = json.loads(text.lstrip("\ufeff"))
    except json.JSONDecodeError:
        value = None
    if isinstance(value, dict) and ("nbformat" in value or "cells" in value):
        raise ValueError(f"{name}: notebook JSON is not Markdown")
    return text


def _validate_image_links(files, page_names, assets):
    """Validate the controlled page-image contract, not arbitrary Markdown assets."""
    image_pattern = re.compile(r"(?<!\\)!\[[^\]\r\n]*\]\(([^)\r\n]+)\)")
    marker_pattern = re.compile(r"<!-- Source page ([0-9]+) -->")
    combined = files["document.md"].decode("utf-8")
    markers = list(marker_pattern.finditer(combined))
    header = combined[: markers[0].start()]
    if re.search(r"(?<!\\)!\[|(?<!\\)<img\b", header, re.IGNORECASE):
        raise ValueError("Source images must occur inside their source-page block")
    referenced = set()

    def checked(text, page, *, combined_context):
        matches = list(image_pattern.finditer(text))
        if (
            len(matches) != 1
            or len(re.findall(r"(?<!\\)!\[", text)) != 1
            or re.search(r"(?<!\\)<img\b", text, re.IGNORECASE)
        ):
            raise ValueError("Illustrated pages require one controlled source image")
        asset = f"assets/page_{page:04d}.png"
        expected = asset if combined_context else f"../{asset}"
        if matches[0].group(1) != expected or asset not in assets:
            raise ValueError(
                "Image target must resolve to its matching original page PNG"
            )
        referenced.add(asset)
        # Normalize only this validated image's target, never source hyperlinks/text.
        match = matches[0]
        return (text[: match.start(1)] + asset + text[match.end(1) :]).strip()

    for index, name in enumerate(page_names):
        page = int(Path(name).stem.removeprefix("page_"))
        page_text = files[name].decode("utf-8")
        end = markers[index + 1].start() if index + 1 < len(markers) else len(combined)
        combined_text = combined[markers[index].end() : end]
        if checked(page_text, page, combined_context=False) != checked(
            combined_text, page, combined_context=True
        ):
            raise ValueError("Combined and per-page illustrated content differ")
    if referenced != set(assets):
        raise ValueError("Unreferenced original page asset")


def collect_extraction(archive_path: Path, output_root: Path, project: str) -> Path:
    """Add missing content; accept identical files but never overwrite differences.

    Existing failure logs are left alone: the job owner clears them only after a
    fresh successful extraction, not when merely recovering an older archive.
    """
    output = project_directory(output_root, project)
    prefix = f"{project}/"
    files = {}
    assets = {}
    with ZipFile(archive_path) as archive:
        for member in archive.infolist():
            name = member.filename
            if not name.startswith(prefix):
                raise ValueError("Transfer belongs to a different project")
            relative = name[len(prefix) :]
            is_asset = re.fullmatch(r"assets/page_([0-9]{4})\.png", relative)
            is_page = re.fullmatch(r"pages/page_[0-9]{4,}\.md", relative)
            if relative != "document.md" and not is_page and not is_asset:
                raise ValueError(f"Unexpected transfer member: {name}")
            mode = stat.S_IFMT(member.external_attr >> 16)
            if (
                member.orig_filename != name
                or member.is_dir()
                or mode not in (0, stat.S_IFREG)
                or member.flag_bits & 1
            ):
                raise ValueError(
                    f"Transfer member is not a regular unencrypted file: {name}"
                )
            if relative in files or relative in assets:
                raise ValueError(f"Duplicate transfer member: {name}")
            if is_asset and member.file_size > 100_000_000:
                raise ValueError(f"PNG transfer member exceeds the byte limit: {name}")
            data = archive.read(member)
            if is_asset:
                assets[relative] = data
            else:
                files[relative] = data
    if "document.md" not in files or len(files) < 2:
        raise ValueError("Transfer must contain combined and per-page Markdown")
    page_names = sorted(
        (name for name in files if name != "document.md"),
        key=lambda name: int(Path(name).stem.removeprefix("page_")),
    )
    pages = [int(Path(name).stem.removeprefix("page_")) for name in page_names]
    if (
        any(page < 1 for page in pages)
        or len(pages) != len(set(pages))
        or pages != sorted(pages)
    ):
        raise ValueError("Transfer page numbers must be unique and in source order")
    combined = markdown_text(files["document.md"], "document.md")
    markers = [
        int(page) for page in re.findall(r"<!-- Source page ([0-9]+) -->", combined)
    ]
    if markers != pages:
        raise ValueError("Combined Markdown page markers do not match per-page content")
    for name in page_names:
        markdown_text(files[name], name, allow_blank=True)

    if assets:
        asset_pages = {
            int(re.search(r"page_([0-9]+)", name).group(1)) for name in assets
        }
        if asset_pages != set(pages):
            raise ValueError("Original page images must exist for every collected page")
        for name, data in assets.items():
            try:
                with Image.open(io.BytesIO(data)) as image:
                    if (
                        image.format != "PNG"
                        or image.width < 1
                        or image.height < 1
                        or image.width * image.height > 100_000_000
                    ):
                        raise ValueError(f"Invalid PNG dimensions or format: {name}")
                    image.verify()
                with Image.open(io.BytesIO(data)) as image:
                    image.load()
            except (
                OSError,
                ValueError,
                SyntaxError,
                Image.DecompressionBombError,
            ) as error:
                raise ValueError(f"Invalid PNG asset: {name}") from error
        _validate_image_links(files, page_names, assets)
    elif any(
        re.search(rb"!\[[^\]]*\]\([^)]*assets/page_", data) for data in files.values()
    ):
        raise ValueError("Missing referenced original page assets")

    content = {**files, **assets}
    pages_dir = output / "pages"
    assets_dir = output / "assets"
    if pages_dir.is_symlink() or (pages_dir.exists() and not pages_dir.is_dir()):
        raise FileExistsError(f"Pages path is not a regular directory: {pages_dir}")
    if pages_dir.exists() and any(
        f"pages/{entry.name}" not in files for entry in pages_dir.iterdir()
    ):
        raise FileExistsError("Existing pages belong to a different extraction")
    if assets_dir.is_symlink() or (assets_dir.exists() and not assets_dir.is_dir()):
        raise FileExistsError(f"Assets path is not a regular directory: {assets_dir}")
    if assets_dir.exists() and any(
        f"assets/{entry.name}" not in assets for entry in assets_dir.iterdir()
    ):
        raise FileExistsError("Existing assets belong to a different extraction")
    for name, data in content.items():
        target = output / name
        if target.is_symlink() or (
            target.exists() and (not target.is_file() or target.read_bytes() != data)
        ):
            raise FileExistsError(f"Existing content differs: {target}")

    output_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix=f".{project}-", dir=output_root
    ) as temporary:
        staging = Path(temporary)
        (staging / "pages").mkdir()
        if assets:
            (staging / "assets").mkdir()
        for name, data in content.items():
            (staging / name).write_bytes(data)
        created_dirs, published = [], []
        try:
            for directory in (output, pages_dir, *([assets_dir] if assets else [])):
                if not directory.exists():
                    directory.mkdir()
                    created_dirs.append(directory)
            for name in [*assets, *page_names, "document.md"]:
                target = output / name
                if target.is_symlink():
                    raise FileExistsError(f"Content path became a symlink: {target}")
                if target.exists():
                    if not target.is_file() or target.read_bytes() != content[name]:
                        raise FileExistsError(f"Existing content differs: {target}")
                    continue
                os.link(staging / name, target)
                published.append(target)
        except BaseException:
            for path in reversed(published):
                path.unlink()
            for directory in reversed(created_dirs):
                directory.rmdir()
            raise
    return output / "document.md"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, default=Path("pdf"))
    parser.add_argument("--project", required=True)
    args = parser.parse_args(argv)
    try:
        destination = collect_extraction(args.archive, args.output_root, args.project)
    except (OSError, ValueError, BadZipFile) as error:
        parser.exit(2, f"error: {error}\n")
    print(destination)


if __name__ == "__main__":
    main()
