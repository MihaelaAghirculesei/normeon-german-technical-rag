"""Check what the extraction of PDF files loses or makes up, without a
database: parse, chunk with every strategy and compare the numbers of the
chunks with the PDF text layer -- the same check ingestion stores on each
document. No embedding, no LLM call.

    cd backend
    .venv/Scripts/python scripts/check_extraction.py ../corpus/StVZO.pdf ../corpus/FZV.pdf

Exits with 1 when a file is flagged as incomplete (more differing numbers
than `extraction_warning_share` allows), so it can gate an upload.
"""

import argparse
import sys
from pathlib import Path

from app.adapters.ocr.tesseract import default_ocr
from app.adapters.parsing.pdf import parse_pdf
from app.core.config import settings
from app.domain.chunking import ALL_STRATEGIES
from app.services.ingestion import extraction_check, extraction_incomplete


def _check_file(path: Path) -> bool:
    """Prints the check of one PDF; True when it is flagged as incomplete."""
    parsed = parse_pdf(path, ocr=default_ocr(), ocr_min_chars=settings.ocr_min_chars)
    check = extraction_check(parsed, {s.name: s.chunk(parsed) for s in ALL_STRATEGIES})
    assert check is not None  # a PDF always has a reference text

    reference = check["reference_numbers"]
    print(f"{path.name}: {reference} numbers in the text layer")
    if check["unchecked_pages"]:
        print(f"  pages read by OCR, not checked: {check['unchecked_pages']}")
    for name, result in sorted(check["strategies"].items()):
        print(f"  {name}: {result['missing_count']} missing, {result['added_count']} added")
        if result["missing"]:
            print(f"    missing: {', '.join(result['missing'])}")
        if result["added"]:
            print(f"    added:   {', '.join(result['added'])}")
    flagged = extraction_incomplete(check, settings.extraction_warning_share)
    print("  INCOMPLETE" if flagged else "  complete")
    return flagged


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("pdfs", nargs="+", type=Path)
    args = parser.parse_args()
    flagged = [path for path in args.pdfs if _check_file(path)]
    return 1 if flagged else 0


if __name__ == "__main__":
    sys.exit(main())
