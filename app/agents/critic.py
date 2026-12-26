"""Critic / fact-checker node (PRD §6, FR-6).

LLM-as-judge used *internally* (not just for offline eval): given the question, plan,
gathered evidence, and the draft, it checks that claims are supported, flags unsupported
claims and contradictions, and decides whether another research pass is warranted.

`needs_more_research` leans on **plan coverage** (per plan 2.4): since the loop-back gathers
*more* evidence, the most actionable signal is "does the accumulated evidence cover every
sub-question in the plan?". A sub-question with thin/no support is a gap and the clearest
trigger to loop back. The named `gaps` feed straight into the Researcher's next pass.
"""

import json
import logging

from app.agents.untrusted import GUARD, wrap_untrusted
from app.graph.state import Critique, ResearchState
from app.llm.provider import LLMProvider, get_default_provider
from app.models.evidence import Evidence

logger = logging.getLogger(__name__)

_MAX_OUTPUT_TOKENS = (
    4000  # per-agent token budget (PRD §12); JSON critique + medium reasoning
)

_ATTEMPTS = 2  # one retry when the reply is empty or unusable

_RESPONSE_FORMAT = {
    "type": "json_schema",
    "name": "critique",
    "strict": True,
    "schema": {
        "type": "object",
        "properties": {
            "groundedness": {"type": "number"},
            "needs_more_research": {"type": "boolean"},
            "gaps": {"type": "array", "items": {"type": "string"}},
            "contradictions": {"type": "array", "items": {"type": "string"}},
        },
        "required": ["groundedness", "needs_more_research", "gaps", "contradictions"],
        "additionalProperties": False,
    },
}

_SYSTEM_PROMPT = (
    "You are the critic / fact-checker of an autonomous research system. You receive a "
    "research question, its planned sub-questions, the evidence gathered, and a draft of "
    "findings. Judge the draft strictly:\n"
    "- Verify each claim in the draft is supported by the listed evidence; flag unsupported "
    "claims and any contradictions between evidence items.\n"
    "- Assess COVERAGE: does the gathered evidence address every sub-question? A sub-question "
    "with thin or no supporting evidence is a gap.\n"
    "- Set needs_more_research=true when coverage gaps or unsupported key claims remain that "
    "another research pass could plausibly fix; otherwise false.\n"
    'Respond with a JSON object of exactly this shape and nothing else: {"groundedness": '
    '<number 0..1>, "needs_more_research": <boolean>, "gaps": ["..."], "contradictions": '
    '["..."]}. Make `gaps` name the specific sub-questions or angles still needing evidence '
    "(they directly focus the next research pass).\n"
    f"{GUARD}"
)


def _build_user(
    question: str, plan: list[str], draft_findings: str, evidence: list[Evidence]
) -> str:
    subqs = "\n".join(f"- {q}" for q in plan) or "(none)"
    # Evidence is raw web/document text, and the draft was written from it. Fence both: this
    # verdict decides whether to loop back, so a page must not be able to dictate it.
    # Same `[ev:i]` labels as the Writer sees, because it reads this verdict.
    ev_lines = (
        "\n".join(
            wrap_untrusted(f"[ev:{i}] ({ev.retriever}) {ev.content}")
            for i, ev in enumerate(evidence)
        )
        or "(no evidence gathered)"
    )
    return (
        f"Research question: {question}\n\n"
        f"Planned sub-questions:\n{subqs}\n\n"
        f"Evidence gathered:\n{ev_lines}\n\n"
        f"Draft findings:\n{wrap_untrusted(draft_findings or '(empty)')}"
    )


def _parse_critique(text: str) -> Critique:
    """Parse the model's JSON reply. Raises (ValueError / KeyError / TypeError) if unusable."""
    cleaned = text.strip()
    if cleaned.startswith("```"):  # tolerate a ```json fence if the model adds one
        cleaned = cleaned.strip("`")
        cleaned = cleaned[4:] if cleaned.lower().startswith("json") else cleaned

    data = json.loads(cleaned)
    return Critique(
        groundedness=max(0.0, min(1.0, float(data["groundedness"]))),
        needs_more_research=bool(data["needs_more_research"]),
        gaps=[str(g) for g in data["gaps"]],
        contradictions=[str(c) for c in data["contradictions"]],
    )


def critique_findings(
    question: str,
    plan: list[str],
    draft_findings: str,
    evidence: list[Evidence],
    provider: LLMProvider | None = None,
) -> Critique | None:
    """Judge the draft against the evidence/plan. `provider` is injectable for tests.

    An unusable reply is retried once, then returned as `None` — "not judged", never a made-up
    score. Routing sends `None` to the Writer, so a flaky critic can't fail or loop the run."""
    provider = provider or get_default_provider()
    messages = [
        {"role": "system", "content": _SYSTEM_PROMPT},
        {
            "role": "user",
            "content": _build_user(question, plan, draft_findings, evidence),
        },
    ]
    for _ in range(_ATTEMPTS):
        response = provider.complete(
            messages,
            text={"format": _RESPONSE_FORMAT},
            max_output_tokens=_MAX_OUTPUT_TOKENS,
        )
        try:
            return _parse_critique(response.output_text)
        except (ValueError, KeyError, TypeError):
            logger.warning(
                "critic returned an unusable reply. text=%r", response.output_text[:200]
            )
    return None


def critic_node(state: ResearchState) -> dict:
    """Graph node: produce a `Critique` (or `None` if the critic failed) for the
    current draft + evidence."""
    critique = critique_findings(
        state["question"], state["plan"], state["draft_findings"], state["evidence"]
    )
    return {"critique": critique}
