import re
import statistics
from dataclasses import replace
from pathlib import Path
from typing import Any

import pymupdf

from app.adapters.ocr.base import PageOcr
from app.domain.parsing import Block, ParsedDocument

BBox = tuple[float, float, float, float]
Anchor = tuple[float, float]

_NUMBERED_HEADING_RE = re.compile(r"^\d+(\.\d+)*\s")
_PARAGRAPH_HEADING_RE = re.compile(r"^§\s*\d+[a-z]?")
_BOLD_FLAG = 1 << 4  # PyMuPDF span flags: bit 4 marks a bold span

_HEADER_FOOTER_MIN_PAGES = 2
_HEADER_FOOTER_RATIO = 0.6
_BBOX_GROUPING_TOLERANCE = 5.0  # points; groups a header/footer's anchor position across pages
_BBOX_CONTAINMENT_TOLERANCE = 2.0  # points; slack when checking a text block sits inside a table
_OCR_MIN_CHARS = 50  # a page with less text than this is treated as a scan


def parse_pdf(
    path: str | Path, *, ocr: PageOcr | None = None, ocr_min_chars: int = _OCR_MIN_CHARS
) -> ParsedDocument:
    """Parse a PDF into blocks. With `ocr`, a page whose text layer holds
    fewer than `ocr_min_chars` characters -- a scan -- is read by OCR
    instead, and listed in `ParsedDocument.ocr_pages`."""
    doc = pymupdf.open(path)  # type: ignore[no-untyped-call]
    ocr_pages: set[int] = set()
    reference: list[tuple[BBox, str]] = []
    try:
        page_count = doc.page_count
        blocks: list[Block] = []
        for page_index in range(page_count):
            page = doc[page_index]
            page_num = page_index + 1
            table_bboxes, table_blocks = _extract_tables(page, page_num)
            layer: dict[str, Any] = page.get_text("dict")  # type: ignore[no-untyped-call]
            text_blocks = _extract_text_blocks(layer, page_num, table_bboxes)
            page_blocks = text_blocks + table_blocks
            if ocr is not None and sum(len(b.text) for b in page_blocks) < ocr_min_chars:
                recognised = _extract_text_blocks(ocr.read(page), page_num, [])
                if sum(len(b.text) for b in recognised) > sum(len(b.text) for b in page_blocks):
                    page_blocks = recognised
                    ocr_pages.add(page_num)
            if page_num not in ocr_pages:
                reference.extend(_reference_lines(layer))
            page_blocks.sort(key=lambda b: b.bbox[1])
            blocks.extend(page_blocks)
    finally:
        doc.close()  # type: ignore[no-untyped-call]

    repeated = _repeated_anchors(blocks, page_count)
    blocks = [b for b in blocks if _anchor(b.bbox) not in repeated]
    blocks = _detect_titles(blocks)
    blocks = _assign_section_paths(blocks)
    reference_text = "\n".join(text for bbox, text in reference if _anchor(bbox) not in repeated)
    return ParsedDocument(
        blocks=blocks, ocr_pages=frozenset(ocr_pages), reference_text=reference_text
    )


def _reference_lines(page_dict: dict[str, Any]) -> list[tuple[BBox, str]]:
    """Every text block of a page with one line of the text layer per line,
    tables included: the text the extracted blocks should hold."""
    result: list[tuple[BBox, str]] = []
    for raw_block in page_dict["blocks"]:
        if raw_block.get("type") != 0:
            continue
        lines = ["".join(s["text"] for s in line["spans"]) for line in raw_block.get("lines", [])]
        text = "\n".join(line for line in lines if line.strip())
        if text:
            result.append((tuple(raw_block["bbox"]), text))
    return result


def _extract_text_blocks(
    page_dict: dict[str, Any], page_num: int, exclude_bboxes: list[BBox]
) -> list[Block]:
    """Text blocks from a page in `page.get_text("dict")` form -- the text
    layer or, for a scan, the OCR result."""
    result: list[Block] = []
    for raw_block in page_dict["blocks"]:
        if raw_block.get("type") != 0:
            continue
        spans = [s for line in raw_block.get("lines", []) for s in line["spans"]]
        if not spans:
            continue
        text = "".join(s["text"] for s in spans).strip()
        if not text:
            continue
        bbox: BBox = tuple(raw_block["bbox"])
        if any(_bbox_inside(table_bbox, bbox) for table_bbox in exclude_bboxes):
            continue
        bold = any(s["flags"] & _BOLD_FLAG for s in spans)
        result.append(
            Block(text=text, page=page_num, bbox=bbox, font_size=spans[0]["size"], bold=bold)
        )
    return result


def _extract_tables(page: Any, page_num: int) -> tuple[list[BBox], list[Block]]:
    bboxes: list[BBox] = []
    blocks: list[Block] = []
    for table in page.find_tables().tables:
        bbox: BBox = tuple(table.bbox)
        bboxes.append(bbox)
        markdown = _table_to_markdown(table.extract())
        if not markdown:
            continue
        blocks.append(
            Block(text=markdown, page=page_num, bbox=bbox, font_size=0.0, bold=False, kind="table")
        )
    return bboxes, blocks


def _table_to_markdown(rows: list[list[str | None]]) -> str:
    if not rows:
        return ""

    def clean(cell: str | None) -> str:
        if cell is None:
            return ""
        return " / ".join(part.strip() for part in cell.split("\n") if part.strip())

    header, *body = [[clean(cell) for cell in row] for row in rows]
    col_count = len(header)
    lines = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join(["---"] * col_count) + " |",
    ]
    for row in body:
        padded = row + [""] * (col_count - len(row))
        lines.append("| " + " | ".join(padded[:col_count]) + " |")
    return "\n".join(lines)


def _bbox_inside(outer: BBox, inner: BBox, tol: float = _BBOX_CONTAINMENT_TOLERANCE) -> bool:
    ox0, oy0, ox1, oy1 = outer
    ix0, iy0, ix1, iy1 = inner
    return ix0 >= ox0 - tol and iy0 >= oy0 - tol and ix1 <= ox1 + tol and iy1 <= oy1 + tol


def _anchor(bbox: BBox) -> Anchor:
    return (
        round(bbox[0] / _BBOX_GROUPING_TOLERANCE),
        round(bbox[1] / _BBOX_GROUPING_TOLERANCE),
    )


def _repeated_anchors(blocks: list[Block], page_count: int) -> set[Anchor]:
    """Positions where a block recurs on most pages: running headers and
    footers, page numbers included, which are dropped as boilerplate."""
    if page_count < _HEADER_FOOTER_MIN_PAGES:
        return set()
    pages_by_anchor: dict[Anchor, set[int]] = {}
    for b in blocks:
        pages_by_anchor.setdefault(_anchor(b.bbox), set()).add(b.page)
    return {
        key
        for key, pages in pages_by_anchor.items()
        if len(pages) >= _HEADER_FOOTER_MIN_PAGES and len(pages) / page_count > _HEADER_FOOTER_RATIO
    }


def _detect_titles(blocks: list[Block]) -> list[Block]:
    body_sizes = [b.font_size for b in blocks if b.kind == "text" and b.font_size > 0]
    median_size = statistics.median(body_sizes) if body_sizes else 0.0

    result: list[Block] = []
    for b in blocks:
        if b.kind != "text":
            result.append(b)
            continue
        is_title = (
            b.font_size > median_size
            or bool(_NUMBERED_HEADING_RE.match(b.text))
            or bool(_PARAGRAPH_HEADING_RE.match(b.text))
        )
        result.append(replace(b, is_title=is_title))
    return result


def _extract_section_code(text: str) -> str | None:
    match = _PARAGRAPH_HEADING_RE.match(text)
    if match:
        return re.sub(r"\s+", "", match.group(0))
    match = _NUMBERED_HEADING_RE.match(text)
    if match:
        return text[: match.end()].strip()
    return None


def _assign_section_paths(blocks: list[Block]) -> list[Block]:
    current_path: str | None = None
    result: list[Block] = []
    for b in blocks:
        if b.is_title:
            code = _extract_section_code(b.text)
            if code is not None:
                current_path = code
        result.append(replace(b, section_path=current_path))
    return result
