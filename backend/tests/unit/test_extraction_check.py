from app.domain.extraction_check import SAMPLE_SIZE, check_numbers, numbers


def test_reads_numbers_as_written_in_german_technical_text() -> None:
    text = "Lenkkraft hoechstens 250 N bei 0,73 g nach Abschnitt 3.2.1 und 1.000 km."

    assert numbers(text) == {"250", "0,73", "3.2.1", "1.000"}


def test_a_full_stop_after_a_number_is_not_part_of_it() -> None:
    assert numbers("gilt seit 2026.") == {"2026"}


def test_a_complete_extraction_has_nothing_missing_or_added() -> None:
    check = check_numbers("0,73\n0,66\n0,64", ["Werte: 0,73 0,66", "und 0,64"])

    assert check.reference_count == 3
    assert check.missing == ()
    assert check.added == ()
    assert check.differing_share == 0.0


def test_values_joined_into_one_are_missing_and_added() -> None:
    check = check_numbers("0,73\n0,66\n0,64", ["0,730,660,64"])

    assert check.missing == ("0,64", "0,66", "0,73")
    assert check.added == ("0,730,660,64",)
    assert check.differing_share == 4 / 3


def test_a_number_repeated_by_overlapping_chunks_is_not_added() -> None:
    check = check_numbers("§ 36 gilt ab 2026", ["§ 36 gilt", "§ 36 gilt ab 2026"])

    assert check.missing == ()
    assert check.added == ()


def test_a_document_without_numbers_differs_by_nothing() -> None:
    check = check_numbers("Allgemeine Vorschriften", ["Allgemeine Vorschriften"])

    assert check.reference_count == 0
    assert check.differing_share == 0.0


def test_the_json_keeps_counts_and_a_bounded_sample() -> None:
    reference = "\n".join(str(n) for n in range(100, 100 + SAMPLE_SIZE + 5))

    stored = check_numbers(reference, []).to_json()

    assert stored["missing_count"] == SAMPLE_SIZE + 5
    assert stored["added_count"] == 0
    assert stored["missing"] == [str(n) for n in range(100, 100 + SAMPLE_SIZE)]
    assert stored["added"] == []
