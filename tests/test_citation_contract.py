from misinfo_agent.assess import _guard_sentences, _guard_claim_text, _trim, _correction


def test_uncited_and_cross_claim_sentences_are_dropped():
    notes = []
    result = _guard_sentences("Invented uncited fact. Supported fact [E1]. Wrong claim [E2].", {"E1"}, notes, "A1")
    assert result == "Supported fact [E1]."
    assert len(notes) == 2


def test_one_bad_id_invalidates_the_whole_sentence():
    assert _guard_sentences("Claim [E1] [E999].", {"E1"}, [], "A1") == ""


def test_trimming_preserves_attribution_at_word_limit():
    text = " ".join(["word"] * 80) + " [E1]."
    out = _trim(text, 50, [], "summary")
    assert "[E1]" in out
    assert len(out.split()) <= 50


def test_trimming_does_not_include_half_a_second_sentence():
    out = _trim("First statement [E1]. " + " ".join(["more"] * 80) + " [E2].", 50, [], "summary")
    assert out == "First statement [E1]."


def test_uncited_true_version_cannot_become_correction():
    assert _guard_claim_text("A completely unsupported replacement story.", [{"id": "E1"}], [], "true_version", 50) == ""


def test_correction_removes_citations_without_dangling_spaces():
    assert _correction("The record says 2023 [E1].", []) == "The record says 2023."


def test_grouped_citation_sentence_with_valid_ids_is_kept():
    result = _guard_sentences(
        "India has 28 states and 8 union territories [E1, E2, E3]. Tight [E1,E3]. Archive [C1, E2].",
        {"E1", "E2", "E3"},
        [],
        "A1",
    )
    assert result == (
        "India has 28 states and 8 union territories [E1][E2][E3]. "
        "Tight [E1][E3]. Archive [C1][E2]."
    )


def test_grouped_citation_with_one_out_of_scope_id_is_dropped():
    assert _guard_sentences("Claim [E1, E9].", {"E1"}, [], "A1") == ""


def test_correction_strips_grouped_ids_cleanly():
    spaced = _correction("The record says 1935 [E1, E2].", [])
    tight = _correction("Established [E1,E3] under the Act.", [])
    archive = _correction("Seen before [C1, E2].", [])
    assert spaced == "The record says 1935."
    assert tight == "Established under the Act."
    assert archive == "Seen before [C1]."
    assert "[" not in spaced and "[" not in tight
    assert "," not in spaced and "," not in tight and "," not in archive
