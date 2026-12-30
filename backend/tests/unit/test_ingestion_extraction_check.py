from app.domain.chunking import Chunk
from app.domain.parsing import ParsedDocument
from app.services.ingestion import extraction_check, extraction_incomplete


def _chunk(content: str) -> Chunk:
    return Chunk(
        content=content,
        page_from=1,
        page_to=1,
        section_path=None,
        heading=None,
        ordinal=0,
        token_count=len(content.split()),
    )


def test_each_strategy_is_checked_against_the_same_reference() -> None:
    parsed = ParsedDocument(blocks=[], ocr_pages=frozenset({4, 2}), reference_text="0,73\n0,66")

    check = extraction_check(
        parsed, {"fixed_500": [_chunk("0,73 0,66")], "structural": [_chunk("0,730,66")]}
    )

    assert check is not None
    assert check["reference_numbers"] == 2
    assert check["unchecked_pages"] == [2, 4]
    assert check["strategies"]["fixed_500"]["missing_count"] == 0
    assert check["strategies"]["structural"]["missing"] == ["0,66", "0,73"]
    assert check["strategies"]["structural"]["added"] == ["0,730,66"]


def test_a_document_without_a_text_layer_is_not_checked() -> None:
    parsed = ParsedDocument(blocks=[])  # DOCX: no reference text

    assert extraction_check(parsed, {"structural": [_chunk("§ 36")]}) is None


def test_incomplete_means_more_differing_numbers_than_the_share_allows() -> None:
    parsed = ParsedDocument(blocks=[], reference_text="\n".join(str(n) for n in range(1000)))
    check = extraction_check(parsed, {"structural": [_chunk(" ".join(map(str, range(998))))]})
    assert check is not None  # 2 of 1000 numbers missing

    assert extraction_incomplete(check, 0.0) is True
    assert extraction_incomplete(check, 0.001) is True
    assert extraction_incomplete(check, 0.002) is False
