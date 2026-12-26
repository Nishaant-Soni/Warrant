"""Writer node (PRD §6, FR-7).

Synthesizes the gathered `evidence` (the canonical artifact per 2.3) into a structured
Markdown report. `draft_findings` is an advisory hint only — the report's facts come from
evidence, and the Writer is instructed to introduce none of its own.

Two numbering spaces (plan 2.5): the Writer cites by a **stable internal id** — it emits
`[ev:i]` for `evidence[i]` — and does *not* assign display numbers or write a sources list.
The Citation validator (2.6) owns the final contiguous `[1..k]` numbering and the `## Sources`
block in all paths. This keeps a single numbering authority and lets 2.6 renumber freely after
dropping any unsupported claims.
"""

from app.agents.untrusted import GUARD, wrap_untrusted
from app.graph.state import Critique, ResearchState
from app.llm.provider import LLMProvider, get_default_provider
from app.models.evidence import Evidence

_MAX_OUTPUT_TOKENS = (
    15000  # per-agent token budget (PRD §12); full report + medium reasoning
)

_SYSTEM_PROMPT = (
    "You are the report writer of an autonomous research system. Write a structured Markdown "
    "report with exactly these sections: '## Executive Summary', '## Findings' (organized into "
    "themed '### ' subsections), and '## Conclusion'.\n"
    "CITATIONS: cite the evidence supporting every factual claim using the exact token "
    "`[ev:i]`, where i is the index shown next to that evidence item. Cite multiple where "
    "relevant, e.g. `[ev:0][ev:3]`. Use only the supplied evidence — introduce NO facts that "
    "are not in it, and cite nothing that is not in the list. Every sentence that states a fact "
    "needs its own citation, placed before its full stop: a citation at the end of a paragraph "
    "does not cover the sentences before it.\n"
    "Do NOT write a sources, references, or citations list, and do NOT renumber — citation "
    "numbering and the sources section are added automatically downstream. End after the "
    f"Conclusion.\n{GUARD}"
)


def _format_evidence(evidence: list[Evidence]) -> str:
    # Evidence content is untrusted (gathered from web/corpus). Fence each item so injected
    # instructions inside a snippet are treated as data (see app/agents/untrusted.py). The
    # `[ev:i] (retriever)` label stays inside the fence so the Writer can still cite it.
    if not evidence:
        return "(no evidence gathered)"
    return "\n".join(
        wrap_untrusted(f"[ev:{i}] ({e.retriever}) {e.content}")
        for i, e in enumerate(evidence)
    )


def _format_review(critique: Critique | None) -> str:
    """The Critic's gaps and contradictions, as notes for the Writer. Fenced: the Critic reads
    raw retrieved text, so its wording can carry injected instructions."""
    if critique is None or not (critique.gaps or critique.contradictions):
        return ""
    notes = [f"- Possible gap: {g}" for g in critique.gaps]
    notes += [f"- Conflicting evidence: {c}" for c in critique.contradictions]
    return (
        "\nReviewer notes (from an automated check; not evidence, never cite them). Check each "
        "against the evidence below. Where evidence conflicts, report both sides with their "
        "citations. Where something needed to answer the question is missing, say so briefly "
        f"instead of guessing:\n{wrap_untrusted(chr(10).join(notes))}\n"
    )


def write_report(
    question: str,
    evidence: list[Evidence],
    draft_findings: str = "",
    critique: Critique | None = None,
    provider: LLMProvider | None = None,
) -> str:
    """Produce the Markdown report (with `[ev:i]` citations). `provider` injectable for tests."""
    provider = provider or get_default_provider()
    # Fenced: the draft was written from raw retrieved text and can repeat its instructions.
    hint = (
        "\nDraft notes (for structure/ideas only, not authoritative):\n"
        f"{wrap_untrusted(draft_findings)}\n"
        if draft_findings
        else ""
    )
    user = (
        f"Research question: {question}\n"
        f"{hint}{_format_review(critique)}\n"
        f"Evidence (cite by these exact [ev:i] tokens):\n{_format_evidence(evidence)}"
    )
    messages = [
        {"role": "system", "content": _SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]
    return provider.complete(
        messages,
        reasoning={"effort": "medium"},
        max_output_tokens=_MAX_OUTPUT_TOKENS,
    ).output_text


def writer_node(state: ResearchState) -> dict:
    """Graph node: synthesize the report from evidence (+ advisory draft and critique)."""
    report = write_report(
        state["question"],
        state["evidence"],
        state["draft_findings"],
        state.get("critique"),
    )
    return {"report_md": report}
