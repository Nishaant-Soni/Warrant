"""Citation validator node — pure code, no LLM (PRD §6, FR-8).

The Writer (2.5) cites evidence by a stable internal id, `[ev:i]` → `evidence[i]`. This node
is the single numbering authority: in **every** path it collects the referenced evidence items,
assigns them contiguous display numbers `[1..k]` (first-appearance order), rewrites the inline
markers, and renders a matching `## Sources` block via `render_source_line`. Validity is
positional, so web (`source_url`) and rag (`source_chunk_id`) evidence are handled uniformly
(PRD §8).

Failure path (plan 2.6 — deterministic sentence-scoped strip): if an `[ev:i]` reference does
not resolve to a real evidence item, the **whole sentence carrying it** is dropped — not just
the token. Leaving the token would keep an unsupported claim presented as fact with no source,
the exact hallucination this product exists to prevent; sentence-scoping fails safe. A sentence
is dropped if it contains *any* unresolved reference, even alongside a valid one.

Self-consistent by construction: we strip orphan sentences first, *then* number + render over
what remains — so the cleaned report always has contiguous `[1..k]` markers, a matching sources
list, and re-resolves cleanly, with no second LLM pass (the graph stays linear, 2.7).

Format drift: the Writer occasionally emits near-miss tokens (`[ev0]`, `[ev 0]`, `[EV:0]`).
These are first normalized to `[ev:i]`. Any `[ev…]`-like token that still can't be read
(e.g. `[ev:0, ev:3]`) is treated like an orphan and its sentence dropped — an unreadable
citation must never pass through as if the sentence were clean. The same goes for bare
display-style markers (`[1]`) in the Writer's output: display numbers are assigned only here,
so a `[n]` from the Writer resolves to nothing (and the UI would render it as a citation).

Citation placement: the Writer cites both before the full stop (`Claim [ev:0].`) and after it
(`Claim. [ev:0] Next claim.`). Citations after a full stop belong to the sentence they follow.

Uncited sentences are kept but marked `[uncited]`, so a reader can see which statements have no
source of their own (they may be covered by a citation later in the paragraph, or by none).

`citations_valid` records whether the Writer's *original* report followed the format with every
reference resolving and at least one citation present. A report that ends up with no citations
at all is also flagged `low_confidence`.
"""

import logging
import re
from dataclasses import dataclass, field

from app.graph.state import ResearchState
from app.models.evidence import Evidence

logger = logging.getLogger(__name__)

_REF_RE = re.compile(r"\[ev:(\d+)\]")
# Near-miss single-index variants the Writer has been seen to emit (`[ev0]`), plus the
# obvious siblings (`[ev 0]`, `[EV:0]`, `[ev-0]`, `[ev: 0 ]`). Normalized to `[ev:i]`.
_LOOSE_REF_RE = re.compile(r"\[\s*ev\s*[:#_-]?\s*(\d+)\s*\]", re.IGNORECASE)
# Anything that looks like an evidence citation: `[ev` not followed by a letter, so ordinary
# bracketed words like "[evidence]" are not caught. Used to find unreadable leftovers.
_EV_TOKEN_RE = re.compile(r"\[\s*ev(?![a-z])[^\]\n]*\]", re.IGNORECASE)
# A display-style marker the Writer must never emit. Not preceded by a word character, so
# indexing like `chunks[0]` in prose or inline code is not caught.
_BARE_NUM_RE = re.compile(r"(?<!\w)\[\d+\]")
# Sentence boundary: a `.`/`!`/`?`, plus any closing quotes, brackets or emphasis marks and any
# citations directly after it, followed by whitespace. Not a boundary if the next word starts in
# lower case ("5 p.m. on Monday"). Never splits *before* a citation: `Claim. [ev:0] Next.` is
# `Claim. [ev:0]` + `Next.`, so a citation always stays with the sentence it follows.
# Naked, this splits on internal periods in common abbreviations (e.g. "U.S.") and would
# leave dangling fragments after stripping. We pre-protect a small list of abbreviations
# below — failing safe (any drop covers the whole real sentence, never half of it).
_CITE_TOKEN = r"(?i:\[(?:\s*ev(?![a-z])[^\]\n]*|\d+)\])"
_CLOSERS = r"[\"'”’)\]*_]*"
_SENTENCE_END_RE = re.compile(
    rf"[.!?]{_CLOSERS}(?:\s*{_CITE_TOKEN})*{_CLOSERS}"
    rf"(?P<gap>\s+)(?!\s|$|{_CITE_TOKEN}|[\"'“‘(*_]*[a-z])"
)
_SOURCES_HEADER_RE = re.compile(
    r"^\s{0,3}#{1,6}\s*sources\b.*$", re.IGNORECASE | re.MULTILINE
)
# Common abbreviations whose internal `.` would otherwise trip the sentence splitter.
# Longer alternatives must come first (Python `re` picks the first matching alternative
# at a position), so "U.S.A." matches before "U.S.". Case-sensitive on purpose — these
# are the canonical forms; broadening to IGNORECASE would invite false positives.
_ABBREVIATIONS = (
    "U.S.A.",
    "U.S.",
    "U.K.",
    "U.N.",
    "E.U.",
    "D.C.",
    "Dr.",
    "Mr.",
    "Mrs.",
    "Ms.",
    "Prof.",
    "Sr.",
    "Jr.",
    "St.",
    "e.g.",
    "i.e.",
    "etc.",
    "vs.",
    "cf.",
    "Inc.",
    "Ltd.",
    "Co.",
    "Corp.",
    "et al.",
    "approx.",
    "Fig.",
    "Vol.",
    "a.m.",
    "p.m.",
)
# A capital letter plus "." is an initial ("J. Smith") unless it ends a sentence: after one of
# these nouns ("vitamin C.") or before a word that usually starts one ("grade B. The ...").
_LETTER_NOUNS = (
    "vitamin hepatitis influenza type group plan grade class category option".split()
)
_SENTENCE_STARTERS = (
    "The|This|These|That|Those|They|It|Its|In|On|At|A|As|And|But|For|From|If|When|While|"
    "However|There|Some|Many|Most|Other|Another|Both|Each|To|With"
)
_INITIAL = (
    r"(?<!\w)"
    + "".join(rf"(?<!(?i:{noun})\s)" for noun in _LETTER_NOUNS)
    + rf"[A-Z]\.(?!\s+(?:{_SENTENCE_STARTERS})\b)"
)
# Plus initials, the "v." of case names and "No. 5". A citation right after the full stop means
# the sentence ended there, whatever the word.
_ABBREV_RE = re.compile(
    "(?:"
    + "|".join(re.escape(a) for a in _ABBREVIATIONS)
    + rf"|{_INITIAL}|(?<!\w)v\.|\bNo\.(?=\s*\d))(?!\s*{_CITE_TOKEN})"
)
_DOT_PLACEHOLDER = "\x00"  # NUL: can't legally appear in the Writer's Markdown output
# If more than this fraction of cited claims must be stripped, the report is too thin to trust.
_LOW_CONFIDENCE_THRESHOLD = 0.5
_SOURCES_HEADING = "## Sources"
UNCITED_MARK = "[uncited]"
_MIN_CLAIM_WORDS = 4  # shorter pieces ("That distinction matters.") aren't worth a flag


@dataclass
class CitationReport:
    citations_valid: bool  # original: exact format, all resolve, ≥1 citation?
    cleaned_report: (
        str  # self-consistent report: contiguous `[1..k]` markers + `## Sources`
    )
    unresolved: list[int] = field(
        default_factory=list
    )  # ev indices that pointed past evidence
    stripped_fraction: float = 0.0  # dropped cited sentences / total cited sentences
    low_confidence: bool = False  # too much had to be stripped — surface, don't hide


def render_source_line(n: int, ev: Evidence) -> str:
    """Render one sources-list line for display number `n`."""
    return f"[{n}] {ev.source_ref}"


def validate_citations(report_md: str, evidence: list[Evidence]) -> CitationReport:
    n = len(evidence)
    report_md, repaired = _normalize_refs(report_md)
    if repaired:
        logger.warning(
            "Citation validator normalized %d malformed citation token(s).", repaired
        )
    refs = [int(m) for m in _REF_RE.findall(report_md)]
    unresolved = sorted({i for i in refs if not (0 <= i < n)})

    body, _ = _split_at_sources(
        report_md
    )  # we own the sources block; drop any the model added
    unreadable = _unreadable_tokens(body)

    stripped_fraction = 0.0
    if unresolved or unreadable:
        body, stripped_fraction = _strip_orphan_sentences(body, valid_max=n)

    uncited = _REF_RE.search(body) is None
    if not uncited:  # a report with no citations at all is flagged as a whole below
        body = _mark_uncited_sentences(body)
    cleaned = _renumber_and_attach_sources(body, evidence)

    if stripped_fraction > _LOW_CONFIDENCE_THRESHOLD:
        logger.warning(
            "Citation validator stripped %.0f%% of cited claims; cleaned report may be thin.",
            stripped_fraction * 100,
        )
    if uncited:
        logger.warning("Citation validator found no citations in the report.")

    return CitationReport(
        citations_valid=bool(refs) and not (unresolved or unreadable or repaired),
        cleaned_report=cleaned,
        unresolved=unresolved,
        stripped_fraction=stripped_fraction,
        low_confidence=stripped_fraction > _LOW_CONFIDENCE_THRESHOLD or uncited,
    )


def _normalize_refs(report_md: str) -> tuple[str, int]:
    """Rewrite near-miss citation tokens to the exact `[ev:i]` form. Returns the text and
    how many tokens actually changed (already-exact tokens don't count as repairs)."""
    repaired = 0

    def _fix(m: re.Match[str]) -> str:
        nonlocal repaired
        exact = f"[ev:{int(m.group(1))}]"
        if m.group(0) != exact:
            repaired += 1
        return exact

    return _LOOSE_REF_RE.sub(_fix, report_md), repaired


def _unreadable_tokens(text: str) -> list[str]:
    """`[ev…]`-like tokens that are not an exact `[ev:i]`, plus bare `[n]` markers (run on
    the Writer's text after normalization, before renumbering)."""
    malformed = [t for t in _EV_TOKEN_RE.findall(text) if not _REF_RE.fullmatch(t)]
    return malformed + _BARE_NUM_RE.findall(text)


def _split_at_sources(report_md: str) -> tuple[str, str]:
    """Split off any pre-existing ``## Sources`` block (we rebuild it). Also keeps the naive
    sentence splitter away from URL dots in the sources list."""
    match = _SOURCES_HEADER_RE.search(report_md)
    if not match:
        return report_md, ""
    return report_md[: match.start()], report_md[match.start() :]


def _split_sentences(line: str) -> list[str]:
    """Split `line` into sentences, protecting common abbreviations from the naive splitter.

    Abbreviation periods are swapped for a NUL placeholder before the regex runs, then
    restored on each returned piece. If an abbreviation is mis-classified (e.g. an `Inc.`
    that actually ends a real sentence), we under-split rather than over-split — the
    strip path then drops the whole joined unit, which is the safe direction (a claim
    that can't be cited simply doesn't appear). Over-splitting would leave fragments.
    """
    protected = _ABBREV_RE.sub(
        lambda m: m.group(0).replace(".", _DOT_PLACEHOLDER), line
    )
    pieces: list[str] = []
    start = 0
    for m in _SENTENCE_END_RE.finditer(protected):
        pieces.append(protected[start : m.start("gap")])
        start = m.end()
    pieces.append(protected[start:])
    return [p.replace(_DOT_PLACEHOLDER, ".") for p in pieces]


def _strip_orphan_sentences(body: str, valid_max: int) -> tuple[str, float]:
    """Drop every sentence carrying an unresolved `[ev:i]` reference, an unreadable `[ev…]`
    token, or a bare `[n]` marker. Operate per line so Markdown structure (headers, list items, blank lines)
    is preserved; within a line the *sentence* is the unit. Returns the cleaned body and the
    fraction of cited sentences dropped.
    """
    total_cited = 0
    dropped_cited = 0
    out_lines: list[str] = []

    for line in body.split("\n"):
        if not (_EV_TOKEN_RE.search(line) or _BARE_NUM_RE.search(line)):
            # no reference possible — keep verbatim
            out_lines.append(line)
            continue

        kept: list[str] = []
        for sentence in _split_sentences(line):
            refs = [int(m) for m in _REF_RE.findall(sentence)]
            unreadable = _unreadable_tokens(sentence)
            if refs or unreadable:
                total_cited += 1
                if unreadable or any(not (0 <= i < valid_max) for i in refs):
                    dropped_cited += (
                        1  # fail safe: drop even if it also carries a valid ref
                    )
                    continue
            kept.append(sentence)

        new_line = " ".join(kept).rstrip()
        if new_line:
            out_lines.append(new_line)
        # else: the line's content was fully stripped — drop the now-empty line

    fraction = dropped_cited / total_cited if total_cited else 0.0
    return "\n".join(out_lines), fraction


def _mark_uncited_sentences(body: str) -> str:
    """Append `[uncited]` to each sentence that carries no citation. Headings, table rows,
    code blocks, lead-ins ending in a colon and very short pieces are not claims, so they are
    skipped."""
    out_lines: list[str] = []
    in_code = False
    for line in body.split("\n"):
        text = line.lstrip()
        is_fence = text.startswith("```")
        if is_fence:
            in_code = not in_code
        if is_fence or in_code or text.startswith(("#", "|")):
            out_lines.append(line)
            continue
        out_lines.append(
            " ".join(
                f"{s} {UNCITED_MARK}" if _is_uncited_claim(s) else s
                for s in _split_sentences(line)
            )
        )
    return "\n".join(out_lines)


def strip_uncited_marks(report_md: str) -> str:
    """The report without its `[uncited]` marks, for scoring: the judge should see only what
    the Writer wrote."""
    return report_md.replace(f" {UNCITED_MARK}", "")


def _is_uncited_claim(sentence: str) -> bool:
    return (
        not _REF_RE.search(sentence)
        and not sentence.rstrip(" *_").endswith(":")
        and len(re.findall(r"[^\W\d_]{2,}", sentence)) >= _MIN_CLAIM_WORDS
    )


def _renumber_and_attach_sources(body: str, evidence: list[Evidence]) -> str:
    """Map referenced `[ev:i]` (all valid here) to contiguous `[1..k]` in first-appearance
    order, rewrite the markers, and append a matching ``## Sources`` block."""
    order: list[int] = []
    for match in _REF_RE.finditer(body):
        ev_index = int(match.group(1))
        if ev_index not in order:
            order.append(ev_index)
    if not order:
        return body.rstrip()

    display = {ev_index: n for n, ev_index in enumerate(order, start=1)}
    renumbered = _REF_RE.sub(lambda m: f"[{display[int(m.group(1))]}]", body)

    source_lines = [_SOURCES_HEADING]
    for n, ev_index in enumerate(order, start=1):
        source_lines.append(render_source_line(n, evidence[ev_index]))
    return renumbered.rstrip() + "\n\n" + "\n".join(source_lines)


def citation_validator_node(state: ResearchState) -> dict:
    """Graph node: validate/clean `report_md` and surface the validator's signals on state."""
    result = validate_citations(state["report_md"], state["evidence"])
    return {
        "report_md": result.cleaned_report,
        "citations_valid": result.citations_valid,
        "low_confidence": result.low_confidence,
        "stripped_fraction": result.stripped_fraction,
    }
