import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { ResearchDetail } from "../lib/api";

// The panel's network layer is mocked; only its polling behaviour is under test.
const api = vi.hoisted(() => ({
  getResearch: vi.fn(),
  getEvidence: vi.fn(),
  openResearchStream: vi.fn(),
}));
vi.mock("../lib/api", () => api);
vi.mock("../lib/authFetch", () => ({ refreshTokens: vi.fn() }));

import { ResearchPanel } from "./ResearchPanel";

(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

interface FakeStream {
  onmessage: ((e: { data: string }) => void) | null;
  onerror: (() => void) | null;
  close: () => void;
}

function detail(overrides: Partial<ResearchDetail> = {}): ResearchDetail {
  return {
    session_id: 1,
    status: "done",
    report_md: "# Report",
    citations_valid: true,
    low_confidence: false,
    faithfulness: null,
    answer_relevancy: null,
    hallucination_rate: null,
    metrics_pending: true,
    error: null,
    ...overrides,
  };
}

const SCORED = { faithfulness: 0.95, answer_relevancy: 0.9, hallucination_rate: 0.05 };

let container: HTMLDivElement;
let root: Root;
let stream: FakeStream;

async function renderDoneRun() {
  await act(async () => {
    root.render(<ResearchPanel sessionId={1} question="What is it?" />);
  });
  await act(async () => {
    stream.onmessage?.({ data: JSON.stringify({ status: "done" }) });
  });
}

async function advancePoll() {
  await act(async () => {
    await vi.advanceTimersByTimeAsync(3000);
  });
}

beforeEach(() => {
  vi.useFakeTimers();
  stream = { onmessage: null, onerror: null, close: vi.fn() };
  api.openResearchStream.mockReturnValue(stream);
  api.getEvidence.mockResolvedValue([]);
  container = document.createElement("div");
  document.body.appendChild(container);
  root = createRoot(container);
});

afterEach(() => {
  act(() => root.unmount());
  container.remove();
  vi.clearAllMocks();
  vi.useRealTimers();
});

describe("ResearchPanel live metrics", () => {
  it("polls while pending, shows the scores, then stops", async () => {
    api.getResearch
      .mockResolvedValueOnce(detail()) // report load: not scored yet
      .mockResolvedValueOnce(detail()) // poll 1: still pending
      .mockResolvedValueOnce(detail({ ...SCORED, metrics_pending: false })); // poll 2
    await renderDoneRun();
    expect(container.textContent).toContain("Scoring report quality");

    await advancePoll();
    await advancePoll();
    expect(container.textContent).toContain("Faithfulness");
    expect(container.textContent).toContain("95.0%");
    expect(container.textContent).toContain("5.0%");
    expect(container.textContent).not.toContain("Scoring report quality");

    await advancePoll();
    expect(api.getResearch).toHaveBeenCalledTimes(3); // no polling once scored
  });

  it("shows unavailable and stops once the server ends the wait", async () => {
    api.getResearch
      .mockResolvedValueOnce(detail())
      .mockResolvedValueOnce(detail({ metrics_pending: false }));
    await renderDoneRun();

    await advancePoll();
    expect(container.textContent).toContain("Quality scores unavailable");

    await advancePoll();
    expect(api.getResearch).toHaveBeenCalledTimes(2);
  });

  it("does not poll when scores are already present", async () => {
    api.getResearch.mockResolvedValueOnce(detail({ ...SCORED, metrics_pending: false }));
    await renderDoneRun();
    expect(container.textContent).toContain("90.0%");

    await advancePoll();
    expect(api.getResearch).toHaveBeenCalledTimes(1);
  });

  it("stops on a failed poll instead of retrying forever", async () => {
    api.getResearch
      .mockResolvedValueOnce(detail())
      .mockRejectedValueOnce(new Error("network"));
    await renderDoneRun();

    await advancePoll();
    expect(container.textContent).toContain("Quality scores unavailable");

    await advancePoll();
    expect(api.getResearch).toHaveBeenCalledTimes(2);
  });

  it("stops polling when the panel unmounts", async () => {
    api.getResearch.mockResolvedValue(detail());
    await renderDoneRun();

    act(() => root.unmount());
    root = createRoot(container); // keep afterEach's unmount valid
    await advancePoll();
    expect(api.getResearch).toHaveBeenCalledTimes(1);
  });
});

describe("ResearchPanel header", () => {
  it("shows the question as the page title", async () => {
    api.getResearch.mockResolvedValue(detail({ ...SCORED, metrics_pending: false }));
    await renderDoneRun();
    expect(container.querySelector("h1")?.textContent).toBe("What is it?");
  });

  it("warns when the citation check failed", async () => {
    api.getResearch.mockResolvedValue(
      detail({ ...SCORED, metrics_pending: false, citations_valid: false }),
    );
    await renderDoneRun();
    expect(container.textContent).toContain("Citation problems found");
    expect(container.textContent).not.toContain("Citations valid");
  });
});

describe("ResearchPanel uncited count", () => {
  const pills = () =>
    Array.from(container.querySelectorAll(".status-pill")).map((p) => p.textContent);

  it("counts uncited sentences in a pill", async () => {
    api.getResearch.mockResolvedValue(
      detail({ ...SCORED, metrics_pending: false, report_md: "One. [uncited] Two. [uncited]" }),
    );
    await renderDoneRun();
    expect(pills()).toContain("2 uncited");
  });

  it("shows no pill when every sentence is cited", async () => {
    api.getResearch.mockResolvedValue(detail({ ...SCORED, metrics_pending: false }));
    await renderDoneRun();
    expect(pills().some((p) => p?.includes("uncited"))).toBe(false);
  });
});

describe("ResearchPanel document sources", () => {
  const rag = (content: string, title: string | null, chunkId: number | null) => ({
    claim: null,
    content,
    source_url: null,
    source_chunk_id: chunkId,
    source_title: title,
    retriever: "rag",
  });
  const rail = () =>
    Array.from(container.querySelectorAll("aside .divide-y > div")).map((d) => d.textContent);

  it("matches sources by document name, even after the document was deleted", async () => {
    api.getEvidence.mockResolvedValue([
      rag("uncited text", "other.txt (passage 1)", 1),
      rag("cited text", "notes.pdf (passage 3)", null),
    ]);
    api.getResearch.mockResolvedValue(
      detail({ ...SCORED, metrics_pending: false, report_md: "A [1].\n\n## Sources\n[1] notes.pdf (passage 3)" }),
    );
    await renderDoneRun();
    expect(rail()).toHaveLength(1);
    expect(rail()[0]).toContain("notes.pdf (passage 3)");
    expect(rail()[0]).toContain("cited text");
  });

  it("keeps later citation numbers aligned when an old source can't be found", async () => {
    api.getEvidence.mockResolvedValue([rag("orphan", null, null), rag("second", null, 8)]);
    api.getResearch.mockResolvedValue(
      detail({
        ...SCORED,
        metrics_pending: false,
        report_md: "A [1]. B [2].\n\n## Sources\n[1] chunk #7\n[2] chunk #8",
      }),
    );
    await renderDoneRun();
    expect(rail()[0]).toContain("no longer available");
    expect(rail()[1]).toContain("second");
  });

  it("says so when a finished run has no report", async () => {
    api.getResearch.mockResolvedValue(detail({ report_md: "", low_confidence: true }));
    await renderDoneRun();
    expect(container.textContent).toContain("produced no report");
  });
});

describe("ResearchPanel citation highlighter", () => {
  const web = (content: string, url: string) => ({
    claim: null,
    content,
    source_url: url,
    source_chunk_id: null,
    source_title: null,
    retriever: "web",
  });
  // The citations in the report text (the sources list renders its numbers as buttons too).
  const cites = () =>
    Array.from(container.querySelectorAll<HTMLButtonElement>("[data-cite]")).slice(0, 2);
  const marked = () =>
    Array.from(container.querySelectorAll("aside [aria-current='true']")).map((d) => d.textContent);

  beforeEach(() => {
    Element.prototype.scrollIntoView = vi.fn(); // not implemented in jsdom
    api.getEvidence.mockResolvedValue([web("first source", "https://a.example"), web("second source", "https://b.example")]);
    api.getResearch.mockResolvedValue(
      detail({
        ...SCORED,
        metrics_pending: false,
        report_md:
          "One claim [1]. Another claim [2].\n\n## Sources\n[1] https://a.example\n[2] https://b.example",
      }),
    );
  });

  it("marks the claim and its source until the same citation is picked again", async () => {
    await renderDoneRun();
    act(() => cites()[1].click());
    expect(cites()[1].getAttribute("aria-pressed")).toBe("true");
    expect(container.querySelector("[data-claim]")?.textContent).toContain("Another claim");
    expect(marked()).toHaveLength(1);
    expect(marked()[0]).toContain("second source");

    act(() => cites()[1].click());
    expect(cites()[1].getAttribute("aria-pressed")).toBe("false");
    expect(container.querySelector("[data-claim]")).toBeNull();
    expect(marked()).toHaveLength(0);
  });

  it("moves to another citation, and Escape clears it", async () => {
    await renderDoneRun();
    act(() => cites()[0].click());
    act(() => cites()[1].click());
    expect(cites().map((c) => c.getAttribute("aria-pressed"))).toEqual(["false", "true"]);
    expect(marked()[0]).toContain("second source");

    act(() => {
      document.dispatchEvent(new KeyboardEvent("keydown", { key: "Escape" }));
    });
    expect(cites().map((c) => c.getAttribute("aria-pressed"))).toEqual(["false", "false"]);
    expect(marked()).toHaveLength(0);
  });

  it("a click anywhere clears the sentence's mark but keeps the source marked", async () => {
    const claim = () => container.querySelector("[data-claim]");
    await renderDoneRun();

    act(() => cites()[0].click());
    act(() => (container.querySelector("section[aria-label='Report'] p") as HTMLElement).click());
    expect(claim()).toBeNull();
    expect(cites()[0].getAttribute("aria-pressed")).toBe("true");
    expect(marked()[0]).toContain("first source");

    // A click in the sources counts as anywhere too.
    act(() => cites()[1].click());
    expect(claim()).not.toBeNull();
    act(() => (container.querySelector("aside .divide-y > div") as HTMLElement).click());
    expect(claim()).toBeNull();
    expect(marked()[0]).toContain("second source");

    // Picking the same citation again brings the sentence's mark back.
    act(() => cites()[1].click());
    expect(claim()?.textContent).toContain("Another claim");
    expect(marked()[0]).toContain("second source");
  });

  it("does not clear the mark on its own after a while", async () => {
    await renderDoneRun();
    act(() => cites()[0].click());
    await act(async () => {
      await vi.advanceTimersByTimeAsync(5000);
    });
    expect(cites()[0].getAttribute("aria-pressed")).toBe("true");
  });
});
