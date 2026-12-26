import logging

import pytest

from app.agents.citation_validator import (
    citation_validator_node,
    render_source_line,
    strip_uncited_marks,
    validate_citations,
)
from app.models.evidence import Evidence


def _web_evidence(n: int) -> list[Evidence]:
    return [
        Evidence(
            content=f"fact {i}", retriever="web", source_url=f"https://e{i}.example"
        )
        for i in range(n)
    ]


def test_clean_report_gets_contiguous_numbering_and_sources():
    # Writer emitted [ev:0] and [ev:1]; both resolve.
    report = "Paris is the capital of France [ev:0]. It sits on the Seine [ev:1]."
    result = validate_citations(report, _web_evidence(2))

    assert result.citations_valid is True
    assert result.unresolved == []
    assert (
        "[ev:" not in result.cleaned_report
    )  # internal ids rewritten to display numbers
    assert "[1]" in result.cleaned_report and "[2]" in result.cleaned_report
    assert (
        "## Sources\n[1] https://e0.example\n[2] https://e1.example"
        in result.cleaned_report
    )


def test_sparse_references_renumber_contiguously():
    # Writer referenced ev:0 then ev:2 (skipping ev:1) -> display [1], [2]; sources from 0 and 2.
    report = "Claim A [ev:0]. Claim B [ev:2]."
    result = validate_citations(report, _web_evidence(3))

    assert result.citations_valid is True
    assert "Claim A [1]" in result.cleaned_report
    assert "Claim B [2]" in result.cleaned_report
    assert "[1] https://e0.example" in result.cleaned_report
    assert "[2] https://e2.example" in result.cleaned_report


def test_first_appearance_order_drives_display_numbers():
    report = "First mentioned [ev:2]. Then [ev:0]."
    result = validate_citations(report, _web_evidence(3))
    assert "First mentioned [1]" in result.cleaned_report
    assert "Then [2]" in result.cleaned_report
    assert (
        "[1] https://e2.example" in result.cleaned_report
    )  # ev:2 appeared first -> display 1


def test_unresolved_reference_drops_its_sentence_and_report_is_self_consistent():
    report = (
        "Grounded claim [ev:0]. Fabricated claim [ev:9]. Another grounded one [ev:1]."
    )
    result = validate_citations(report, _web_evidence(2))

    assert result.citations_valid is False
    assert result.unresolved == [9]
    assert "Fabricated claim" not in result.cleaned_report
    assert "[ev:" not in result.cleaned_report
    # the cleaned report re-resolves cleanly (no unresolved refs remain)
    assert validate_citations(result.cleaned_report, _web_evidence(2)).unresolved == []


def test_sentence_with_both_valid_and_orphan_ref_is_dropped_then_renumbered():
    # First sentence has valid [ev:0] AND orphan [ev:9] -> dropped wholesale; surviving [ev:1]
    # renumbers to [1], its source rebuilt from the original 2nd evidence item.
    report = "Mixed claim [ev:0] and [ev:9]. Standalone claim [ev:1]."
    result = validate_citations(report, _web_evidence(2))

    assert result.citations_valid is False
    assert "Standalone claim [1]." in result.cleaned_report
    assert "[1] https://e1.example" in result.cleaned_report


def test_high_orphan_fraction_sets_low_confidence(caplog):
    report = "A [ev:0]. B [ev:5]. C [ev:6]."  # 2 of 3 cited sentences orphaned (>50%)
    with caplog.at_level(logging.WARNING):
        result = validate_citations(report, _web_evidence(1))
    assert result.citations_valid is False
    assert result.stripped_fraction > 0.5
    assert result.low_confidence is True
    assert any("stripped" in r.message for r in caplog.records)


def test_abbreviation_period_does_not_split_sentence_mid_abbreviation():
    # Without abbreviation protection, "The U.S. has growth [ev:9]." would split into
    # ["The U.S.", "has growth [ev:9]."] — only the orphan-carrying half would be dropped,
    # leaving the fragment "The U.S." in the report. The protected splitter keeps the
    # whole real sentence together, so the strip drops it wholesale (fail-safe).
    report = "The U.S. has rapid AI growth [ev:9]. Real claim [ev:0]."
    result = validate_citations(report, _web_evidence(1))

    assert result.citations_valid is False
    assert "U.S." not in result.cleaned_report  # the fragment is gone, not retained
    assert "rapid AI growth" not in result.cleaned_report
    assert "Real claim [1]." in result.cleaned_report
    assert "[1] https://e0.example" in result.cleaned_report


def test_abbreviation_protection_handles_multiple_forms_in_one_line():
    # e.g. (Latin) + Dr. (title) + Inc. (business) all on one line; the unresolved ref is
    # the only thing that causes a drop, and the abbreviations don't fragment the sentence.
    report = (
        "Dr. Smith of Acme Inc. studied LLMs, e.g. the 7B class [ev:0]. Bad [ev:9]."
    )
    result = validate_citations(report, _web_evidence(1))

    assert result.citations_valid is False
    assert (
        "Dr. Smith of Acme Inc. studied LLMs, e.g. the 7B class [1]."
        in result.cleaned_report
    )
    assert "Bad" not in result.cleaned_report


def test_colonless_tokens_from_a_real_run_are_repaired_not_passed_through():
    # Verbatim shape of a real Writer output (session 4): `[ev0]` instead of `[ev:0]`.
    # Before the fix these matched nothing: raw tokens reached the UI, no `## Sources` was
    # built, and the report was still marked citations_valid=True.
    report = (
        "Chunking in RAG is a preprocessing and indexing choice that directly shapes "
        "retrieval quality [ev0][ev2].\n"
        "The strongest default for general text is recursive character splitting "
        "[ev5][ev1]."
    )
    result = validate_citations(report, _web_evidence(6))

    assert "[ev" not in result.cleaned_report
    assert "retrieval quality [1][2]." in result.cleaned_report
    assert "character splitting [3][4]." in result.cleaned_report
    assert (
        "## Sources\n[1] https://e0.example\n[2] https://e2.example\n"
        "[3] https://e5.example\n[4] https://e1.example" in result.cleaned_report
    )
    assert result.stripped_fraction == 0.0  # repaired, nothing dropped
    assert result.low_confidence is False
    assert result.citations_valid is False  # the Writer didn't follow the format


def test_other_near_miss_variants_are_normalized():
    report = "A [ev 0]. B [EV:1]. C [ev-2]. D [ev: 3 ]. E [ev:4]."
    result = validate_citations(report, _web_evidence(5))

    assert "[ev" not in result.cleaned_report.lower()
    for n, letter in enumerate("ABCDE", start=1):
        assert f"{letter} [{n}]." in result.cleaned_report


def test_exact_format_counts_as_valid_and_is_not_a_repair():
    result = validate_citations("A [ev:0]. B [ev:1].", _web_evidence(2))
    assert result.citations_valid is True
    assert result.low_confidence is False


def test_unreadable_citation_token_drops_its_sentence():
    # A multi-index bracket can't be read as one `[ev:i]`; fail safe like an orphan.
    report = "Readable claim [ev:0]. Unreadable claim [ev:0, ev:1]."
    result = validate_citations(report, _web_evidence(2))

    assert "Unreadable claim" not in result.cleaned_report
    assert "Readable claim [1]." in result.cleaned_report
    assert result.stripped_fraction == 0.5
    assert result.citations_valid is False
    assert "[ev" not in result.cleaned_report


def test_report_with_no_citations_is_flagged(caplog):
    report = "## Executive Summary\nA claim with no citation at all."
    with caplog.at_level(logging.WARNING):
        result = validate_citations(report, _web_evidence(2))

    assert result.citations_valid is False
    assert result.low_confidence is True
    assert "## Sources" not in result.cleaned_report
    assert any("no citations" in r.message for r in caplog.records)


def test_bare_display_marker_from_writer_drops_its_sentence():
    # The Writer must cite with [ev:i]; a bare [n] resolves to nothing, and the UI would
    # render it as a clickable citation. Fail safe: the sentence goes, like an orphan.
    report = "Grounded claim [ev:0]. Pseudo-cited claim [1]. Mixed claim [ev:1][2]."
    result = validate_citations(report, _web_evidence(2))

    assert "Pseudo-cited claim" not in result.cleaned_report
    assert "Mixed claim" not in result.cleaned_report  # dropped even with a valid ref
    assert "Grounded claim [1]." in result.cleaned_report
    assert "## Sources\n[1] https://e0.example" in result.cleaned_report
    assert result.stripped_fraction == 2 / 3
    assert result.low_confidence is True
    assert result.citations_valid is False


def test_report_cited_only_with_bare_markers_ends_uncited():
    report = "First claim [1]. Second claim [2]."
    result = validate_citations(report, _web_evidence(2))

    assert "claim" not in result.cleaned_report
    assert result.stripped_fraction == 1.0
    assert result.low_confidence is True
    assert result.citations_valid is False


def test_indexing_brackets_are_not_mistaken_for_citations():
    report = "The first chunk is `chunks[0]` and arr[12] is the last [ev:0]."
    result = validate_citations(report, _web_evidence(1))

    assert "`chunks[0]` and arr[12] is the last [1]." in result.cleaned_report
    assert result.citations_valid is True
    assert result.stripped_fraction == 0.0


def test_bracketed_words_starting_with_ev_are_left_alone():
    report = "See the [evidence] and [events] notes [ev:0]."
    result = validate_citations(report, _web_evidence(1))

    assert "See the [evidence] and [events] notes [1]." in result.cleaned_report
    assert result.citations_valid is True


def test_citation_after_the_full_stop_belongs_to_the_sentence_before_it():
    # Was: the fake [ev:9] was read as part of the *next* sentence, so the fabricated claim
    # stayed (and picked up a real source) while the true one was deleted.
    report = "Fabricated claim. [ev:9] Real claim. [ev:0] End claim. [ev:0]"
    result = validate_citations(report, _web_evidence(1))

    assert "Fabricated claim" not in result.cleaned_report
    assert "Real claim. [1] End claim. [1]" in result.cleaned_report


def test_uncited_sentences_are_marked_without_changing_validity():
    report = (
        "RAG grounds answers in documents [ev:0]. The moon is made of green cheese. "
        "It also cuts training cost. [ev:1]"
    )
    result = validate_citations(report, _web_evidence(2))

    assert (
        "documents [1]. The moon is made of green cheese. [uncited] "
        "It also cuts training cost. [2]" in result.cleaned_report
    )
    assert result.cleaned_report.count("[uncited]") == 1
    assert result.citations_valid is True  # every citation present still resolves
    assert result.low_confidence is False


def test_non_claims_are_not_marked_uncited():
    report = (
        "## A heading with several plain words\n"
        "The main options to consider are:\n"
        "1. Miranda v. Arizona set the rule for police [ev:0].\n"
        "2. The plague is caused by *Y. pestis* bacteria [ev:0].\n"
        "| a table row | with several plain words |\n"
        "```\nsome code with several plain words\n```\n"
        "That matters."
    )
    result = validate_citations(report, _web_evidence(1))
    assert "[uncited]" not in result.cleaned_report


def test_strip_uncited_marks_restores_the_text():
    report = "Cited claim here [ev:0]. This one has no source."
    cleaned = validate_citations(report, _web_evidence(1)).cleaned_report
    assert "This one has no source. [uncited]" in cleaned
    assert "[uncited]" not in strip_uncited_marks(cleaned)
    assert "This one has no source.\n" in strip_uncited_marks(cleaned)


def test_render_source_line_for_web_and_rag():
    web = Evidence(content="x", retriever="web", source_url="https://a.example")
    rag = Evidence(content="y", retriever="rag", source_chunk_id=42)
    assert render_source_line(1, web) == "[1] https://a.example"
    assert render_source_line(3, rag) == "[3] chunk #42"
    named = rag.model_copy(update={"source_title": "notes.pdf (passage 3)"})
    assert render_source_line(3, named) == "[3] notes.pdf (passage 3)"


def test_node_writes_all_state_signals():
    state = {"report_md": "Good [ev:0]. Bad [ev:7].", "evidence": _web_evidence(1)}
    update = citation_validator_node(state)  # type: ignore[arg-type]
    assert set(update) == {
        "report_md",
        "citations_valid",
        "low_confidence",
        "stripped_fraction",
    }
    assert update["citations_valid"] is False
    assert "Bad" not in update["report_md"]
    assert "[1]" in update["report_md"]


@pytest.mark.parametrize(
    "sentence",
    [
        "A 2019 study by Smith et al. found that sleep improves memory [ev:0].",
        "The shop on Main Street opens at 9 a.m. on most working days [ev:0].",
        "The winning entry that year was No. 5 on the list [ev:0].",
        "The whole trip takes approx. 20 minutes by train [ev:0].",
        "The theory was first set out by J. Smith in 1990 [ev:0].",
    ],
)
def test_abbreviations_do_not_split_a_cited_sentence(sentence):
    cleaned = validate_citations(sentence, _web_evidence(1)).cleaned_report
    assert "[uncited]" not in cleaned


def test_sentence_ending_in_a_capital_letter_is_its_own_sentence():
    report = (
        "Oranges are rich in vitamin C. [ev:0] They also cure colds quickly [ev:9]."
    )
    cleaned = validate_citations(report, _web_evidence(3)).cleaned_report
    assert cleaned.startswith("Oranges are rich in vitamin C. [1]\n")

    report = "Oranges are very rich in vitamin C. Lemons are sour [ev:0]."
    cleaned = validate_citations(report, _web_evidence(1)).cleaned_report
    assert "vitamin C. [uncited] Lemons" in cleaned


@pytest.mark.parametrize(
    "claim",
    [
        "**This bold claim has no source.**",
        "They said \u201cthis claim has no source.\u201d",
        "(This bracketed claim has no source.)",
    ],
)
def test_uncited_sentence_with_closing_marks_is_marked(claim):
    report = f"{claim} The next one does [ev:0]."
    cleaned = validate_citations(report, _web_evidence(1)).cleaned_report
    assert f"{claim} [uncited] The next one does [1]." in cleaned


def test_sentence_wrapped_over_two_lines_is_not_marked_uncited():
    report = (
        "Heat pumps cut running costs in mild\n"
        "climates by about a third [ev:0]. They need power."
    )
    cleaned = validate_citations(report, _web_evidence(1)).cleaned_report
    assert cleaned.startswith(
        "Heat pumps cut running costs in mild climates by about a third [1]. "
        "They need power.\n"
    )
    assert "[uncited]" not in cleaned


def test_wrapped_orphan_sentence_is_dropped_whole():
    report = "Good claim here [ev:0]. A bad claim that runs\nover two lines [ev:7]."
    cleaned = validate_citations(report, _web_evidence(1)).cleaned_report
    assert "over two lines" not in cleaned
    assert "runs" not in cleaned


def test_hard_break_keeps_its_line_break():
    report = "First cited line of text [ev:0].  \nSecond cited line of text [ev:0]."
    cleaned = validate_citations(report, _web_evidence(1)).cleaned_report
    assert cleaned.startswith(
        "First cited line of text [1].  \nSecond cited line of text [1].\n"
    )


def test_wrapped_list_item_is_joined_but_items_stay_separate():
    report = (
        "- The first item is wrapped\n"
        "  onto a second line [ev:0].\n"
        "- The second item stands alone [ev:0].\n"
        "1) A numbered item that is cited [ev:0]."
    )
    cleaned = validate_citations(report, _web_evidence(1)).cleaned_report
    assert cleaned.startswith(
        "- The first item is wrapped onto a second line [1].\n"
        "- The second item stands alone [1].\n"
        "1) A numbered item that is cited [1].\n"
    )
    assert "[uncited]" not in cleaned


@pytest.mark.parametrize(
    "label",
    ["**Running costs in cold climates**", "__Running costs in cold climates__"],
)
def test_bold_label_above_prose_stays_separate_and_unmarked(label):
    report = f"{label}\nHeat pumps cost less to run each year [ev:0]."
    cleaned = validate_citations(report, _web_evidence(1)).cleaned_report
    assert cleaned.startswith(f"{label}\nHeat pumps cost less to run each year [1].")
    assert "[uncited]" not in cleaned


def test_bold_label_with_a_full_stop_inside_is_still_a_label():
    report = "**Cost vs. efficiency of the options**\nHeat pumps win [ev:0]."
    cleaned = validate_citations(report, _web_evidence(1)).cleaned_report
    assert "[uncited]" not in cleaned


@pytest.mark.parametrize(
    "line",
    [
        "**This whole bolded sentence has no source.**",
        "**Heat pumps** and **gas boilers** both have no source here",
    ],
)
def test_bold_sentences_and_several_bold_spans_are_still_checked(line):
    report = f"{line}\n\nA cited claim in the next paragraph [ev:0]."
    cleaned = validate_citations(report, _web_evidence(1)).cleaned_report
    assert f"{line} [uncited]\n" in cleaned


def test_joining_stops_at_block_lines():
    report = (
        "A cited paragraph line here [ev:0].\n"
        "> A quoted line that is cited [ev:0].\n"
        "---\n"
        "| a | b |\n"
        "```\ncode line one\ncode line two\n```\n"
        "    x = 1\n"
        "    y = 2\n"
        "## Heading\n"
        "Last cited line [ev:0]."
    )
    cleaned = validate_citations(report, _web_evidence(1)).cleaned_report
    assert cleaned.startswith(
        "A cited paragraph line here [1].\n"
        "> A quoted line that is cited [1].\n"
        "---\n"
        "| a | b |\n"
        "```\ncode line one\ncode line two\n```\n"
        "    x = 1\n"
        "    y = 2\n"
        "## Heading\n"
        "Last cited line [1].\n"
    )


def test_sentence_wrapped_inside_a_blockquote_is_joined():
    report = (
        "> Heat pumps cut running costs in mild\n"
        "> climates by about a third [ev:0].\n"
        ">> A nested quote line that is cited [ev:0].\n"
        "> ```\n"
        "> x = 1\n"
        "> y = 2\n"
        "> ```\n"
        "Plain text after the quote is cited [ev:0]."
    )
    cleaned = validate_citations(report, _web_evidence(1)).cleaned_report
    assert cleaned.startswith(
        "> Heat pumps cut running costs in mild climates by about a third [1].\n"
        ">> A nested quote line that is cited [1].\n"
        "> ```\n"
        "> x = 1\n"
        "> y = 2\n"
        "> ```\n"
        "Plain text after the quote is cited [1].\n"
    )
