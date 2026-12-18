"""Prepare fixed source crops and uncorrected Egret drafts locally, without inference."""

import argparse
import hashlib
import json
import math
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from docling_core.types.doc import DoclingDocument

from scripts.extract_document import publish_text, validate_slug


def region_draft(
    document: DoclingDocument, page_number: int, box: list[int], scale: float
) -> str:
    """Select intersecting recognized text, preserving the existing (possibly wrong) order."""
    page = document.pages[page_number]
    left, top, right, bottom = box
    lines = []
    for item, _ in document.iterate_items(traverse_pictures=True):
        text = getattr(item, "text", None)
        if text is None:
            continue
        for prov in item.prov:
            if prov.page_no != page_number:
                continue
            bbox = prov.bbox.to_top_left_origin(page_height=page.size.height)
            l, t, r, b = (value * scale for value in (bbox.l, bbox.t, bbox.r, bbox.b))
            area = max(0, r - l) * max(0, b - t)
            overlap = max(0, min(r, right) - max(l, left)) * max(
                0, min(b, bottom) - max(t, top)
            )
            if area and overlap / area >= 0.5:
                lines.append(text)
                break
    return "\n\n".join(lines)


def prepare(spec_path: Path, output: Path, *, root: Path = Path(".")) -> Path:
    import pypdfium2

    spec = json.loads(spec_path.read_text())
    source = root / spec["source"]
    source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    if source_hash != spec["source_sha256"]:
        raise ValueError("Source hash does not match the reviewed trial fixture")
    scale = spec["render_scale"]
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("Render scale must be finite and positive")
    regions = spec["regions"]
    if not regions:
        raise ValueError("At least one trial region is required")
    targets = [
        output / name for name in ("crops", "drafts", "inputs.json", "inputs.zip")
    ]
    if any(path.exists() or path.is_symlink() for path in targets):
        raise FileExistsError(
            "Prepared trial inputs already exist; never overwrite them"
        )
    planned = []
    names = set()
    pdf = pypdfium2.PdfDocument(str(source))
    try:
        for region in regions:
            name = validate_slug(region["id"], "region id")
            if name in names:
                raise ValueError("Duplicate trial region id")
            names.add(name)
            number = region["page"]
            if (
                isinstance(number, bool)
                or not isinstance(number, int)
                or not 1 <= number <= len(pdf)
            ):
                raise ValueError("Trial page is outside the source")
            box = region["crop_px"]
            if len(box) != 4 or any(
                isinstance(x, bool) or not isinstance(x, int) for x in box
            ):
                raise ValueError("Crop must contain four integer pixel coordinates")
            page = pdf[number - 1]
            try:
                width, height = page.get_size()
                if page.get_rotation() != 0:
                    raise ValueError(
                        "This fixed trial fixture supports unrotated pages only"
                    )
                if not (
                    0 <= box[0] < box[2] <= math.ceil(width * scale)
                    and 0 <= box[1] < box[3] <= math.ceil(height * scale)
                ):
                    raise ValueError("Crop lies outside the rendered source page")
            finally:
                page.close()
            with ZipFile(root / region["egret_archive"]) as archive:
                document = DoclingDocument.model_validate_json(
                    archive.read(f"pages/page_{number:04d}.json")
                )
            if set(document.pages) != {number}:
                raise ValueError(
                    "Diagnostic document must contain the exact source page"
                )
            draft = region_draft(document, number, box, scale)
            if not draft.strip():
                raise ValueError("Region has no baseline draft text")
            planned.append((name, number, box, draft))
        output.mkdir(parents=True, exist_ok=True)
        (output / "crops").mkdir()
        (output / "drafts").mkdir()
        inputs = []
        for name, number, box, draft in planned:
            page = pdf[number - 1]
            try:
                bitmap = page.render(scale=scale)
                try:
                    image = bitmap.to_pil()
                    crop = image.crop(box)
                    try:
                        image_path = output / "crops" / f"{name}.png"
                        with image_path.open("xb") as stream:
                            crop.save(stream, format="PNG")
                        pixels = list(crop.size)
                    finally:
                        crop.close()
                        image.close()
                finally:
                    bitmap.close()
            finally:
                page.close()
            draft_path = output / "drafts" / f"{name}.txt"
            publish_text(draft_path, draft)
            inputs.append(
                {
                    "id": name,
                    "source_page": number,
                    "crop_px": box,
                    "image": f"crops/{name}.png",
                    "size": pixels,
                    "draft": f"drafts/{name}.txt",
                    "image_sha256": hashlib.sha256(image_path.read_bytes()).hexdigest(),
                    "draft_sha256": hashlib.sha256(draft_path.read_bytes()).hexdigest(),
                }
            )
        # Do not send evaluation answers/labels/relations to the candidate models.
        manifest = {
            "source_sha256": source_hash,
            "render_scale": scale,
            "regions": inputs,
        }
        publish_text(output / "inputs.json", json.dumps(manifest, indent=2) + "\n")
        with ZipFile(output / "inputs.zip", "x", compression=ZIP_DEFLATED) as archive:
            for path in [
                output / "inputs.json",
                *sorted((output / "crops").iterdir()),
                *sorted((output / "drafts").iterdir()),
            ]:
                archive.write(path, path.relative_to(output))
    finally:
        pdf.close()
    if hashlib.sha256(source.read_bytes()).hexdigest() != source_hash:
        raise RuntimeError("Source changed during crop preparation")
    return output / "inputs.zip"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(prepare(args.spec, args.output))


if __name__ == "__main__":
    main()
