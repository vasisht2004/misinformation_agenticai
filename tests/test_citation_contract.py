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
