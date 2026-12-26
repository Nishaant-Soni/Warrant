import React, { useCallback, useEffect, useRef, useState } from "react";
import {
  getEvidence,
  getResearch,
  openResearchStream,
  type EvidenceItem,
  type ResearchDetail,
} from "../lib/api";
import { refreshTokens } from "../lib/authFetch";
import { CheckIcon, Spinner, WarningIcon } from "./Icons";
import { showClaim } from "../lib/claimHighlight";
import { ReportMarkdown, type CiteToggle } from "./ReportMarkdown";

const STAGES = [
  { key: "planning", label: "Planning", body: "Breaking the question into sub-questions" },
  { key: "researching", label: "Researching", body: "Searching your documents and the web" },
  { key: "critiquing", label: "Critiquing", body: "Checking the evidence for gaps" },
  { key: "writing", label: "Writing", body: "Writing the report from the evidence" },
  { key: "validating", label: "Validating", body: "Checking that citations point to real sources" },
];

const TERMINAL = new Set(["done", "failed"]);

// Ragas scores land on the report a few seconds after the run finishes. Re-poll while the
// API says they're still pending; the API ends the wait (metrics_pending=false) after a
// fixed window, so polling is always capped.
const METRICS_POLL_MS = 3000;

type MetricsState =
  | { kind: "pending" }
  | { kind: "ready"; detail: ResearchDetail }
  | { kind: "unavailable" };

function metricsStateOf(res: ResearchDetail): MetricsState {
  if (res.faithfulness != null || res.answer_relevancy != null) {
    return { kind: "ready", detail: res };
  }
  return res.metrics_pending ? { kind: "pending" } : { kind: "unavailable" };
}

function formatPct(v: number | null): string {
  return v == null ? "—" : `${(v * 100).toFixed(1)}%`;
}

function MetricsRow({ state }: { state: MetricsState }) {
  if (state.kind === "pending") {
    return (
      <p className="flex items-center gap-2 text-sm text-muted">
        <Spinner />
        Scoring report quality…
      </p>
    );
  }
  if (state.kind === "unavailable") {
    return <p className="text-sm text-muted">Quality scores unavailable for this run.</p>;
  }
  const scores = [
    { label: "Faithfulness", value: state.detail.faithfulness },
    { label: "Answer relevancy", value: state.detail.answer_relevancy },
    { label: "Hallucination rate", value: state.detail.hallucination_rate },
  ];
  return (
    <div>
      <dl className="flex flex-wrap gap-x-8 gap-y-2">
        {scores.map((s) => (
          <div key={s.label}>
            <dt className="text-sm text-muted">{s.label}</dt>
            <dd className="text-lg font-semibold tabular-nums">{formatPct(s.value)}</dd>
          </div>
        ))}
      </dl>
      <p className="mt-1 text-xs text-muted">Scored by an AI judge (Ragas) after the run.</p>
    </div>
  );
}

function missingSource(ref: string): EvidenceItem {
  return {
    claim: null,
    content: "This source is no longer available.",
    source_url: null,
    source_chunk_id: null,
    source_title: ref,
    retriever: "rag",
  };
}

function hostOf(url: string): string {
  try {
    return new URL(url).hostname.replace(/^www\./, "");
  } catch {
    return url;
  }
}

function buildCitedEvidence(reportMd: string, all: EvidenceItem[]): EvidenceItem[] {
  const sourcesMatch = reportMd.match(/^##\s*Sources\s*\n([\s\S]*)$/im);
  if (!sourcesMatch) return all;

  const cited: EvidenceItem[] = [];
  for (const line of sourcesMatch[1].split("\n")) {
    const match = line.match(/^\[(\d+)\]\s+(.+)$/);
    if (!match) continue;
    const ref = match[2].trim();
    // Skip items already used: in older reports, documents with the same name share a title.
    const found = all.find(
      (item) =>
        !cited.includes(item) &&
        (item.source_url === ref ||
          item.source_title === ref ||
          // Reports written before sources carried document names.
          `chunk #${item.source_chunk_id}` === ref),
    );
    // Position in this list is the citation number, so an unmatched source keeps its place.
    cited.push(found ?? missingSource(ref));
  }
  return cited.length > 0 ? cited : all;
}

function ProgressSteps({ status }: { status: string }) {
  const currentIdx = STAGES.findIndex((stage) => stage.key === status);

  return (
    <div className="border-t pt-4">
      <ol className="flex flex-wrap gap-x-6 gap-y-2 text-sm">
        {STAGES.map((stage, i) => {
          const done = i < currentIdx;
          const active = i === currentIdx;
          return (
            <li
              key={stage.key}
              aria-current={active ? "step" : undefined}
              className={`flex items-center gap-1.5 ${
                active ? "font-semibold text-ink" : done ? "text-ink" : "text-muted"
              }`}
            >
              {done ? (
                <span className="text-success">
                  <CheckIcon />
                </span>
              ) : active ? (
                <Spinner />
              ) : (
                <span className="w-4 text-center tabular-nums">{i + 1}</span>
              )}
              {stage.label}
              {done && <span className="sr-only">(done)</span>}
            </li>
          );
        })}
      </ol>
      <p aria-live="polite" className="mt-2 text-sm text-muted">
        {STAGES[currentIdx]?.body}
      </p>
    </div>
  );
}

interface EvidencePanelProps {
  evidence: EvidenceItem[];
  highlightN: number | null;
  itemRefs: React.MutableRefObject<(HTMLDivElement | null)[]>;
}

function EvidencePanel({ evidence, highlightN, itemRefs }: EvidencePanelProps) {
  return (
    <aside className="flex flex-col xl:sticky xl:top-20 xl:max-h-[calc(100vh-6.5rem)]">
      <div className="pb-3">
        <h2 className="font-serif text-[1.3125rem] font-semibold">Sources</h2>
        <p className="text-sm text-muted">
          Select a citation to mark its claim and its source together.
        </p>
      </div>

      <div className="max-h-[60vh] divide-y overflow-y-auto border-y xl:max-h-none">
        {evidence.length === 0 && (
          <p className="py-6 text-sm text-muted">This run has no evidence to show.</p>
        )}

        {evidence.map((item, i) => (
          <div
            key={i}
            ref={(el) => {
              itemRefs.current[i] = el;
            }}
            aria-current={highlightN === i + 1 ? "true" : undefined}
            // Grey text is too faint on the highlighter, so the marked source is all ink.
            className={`px-2 py-3 text-sm ${highlightN === i + 1 ? "bg-highlight [&_*]:text-ink" : ""}`}
          >
            <p className="break-words font-semibold">
              <span>[{i + 1}]</span>{" "}
              {item.source_url ? (
                <a
                  href={item.source_url}
                  target="_blank"
                  rel="noreferrer"
                  title={item.source_url}
                  className="hover:underline"
                >
                  {hostOf(item.source_url)}
                </a>
              ) : (
                (item.source_title ??
                (item.source_chunk_id != null ? `chunk #${item.source_chunk_id}` : null))
              )}
            </p>
            <p className="text-muted">{item.retriever === "web" ? "Web" : "Your document"}</p>
            {item.claim && <p className="mt-1.5 line-clamp-2">{item.claim}</p>}
            <p className="mt-1.5 line-clamp-3 text-muted">{item.content}</p>
          </div>
        ))}
      </div>
    </aside>
  );
}

interface Props {
  sessionId: number;
  question: string;
}

export function ResearchPanel({ sessionId, question }: Props) {
  const [status, setStatus] = useState<string | null>(null);
  const [streamError, setStreamError] = useState<string | null>(null);
  const [reportMd, setReportMd] = useState<string | null>(null);
  const [citationsValid, setCitationsValid] = useState<boolean | null>(null);
  const [lowConfidence, setLowConfidence] = useState<boolean | null>(null);
  const [evidence, setEvidence] = useState<EvidenceItem[]>([]);
  const [reportLoading, setReportLoading] = useState(false);
  // The citation the reader picked. Its source stays marked until cleared; `claim` says
  // whether its sentence in the report is marked too (a click elsewhere clears just that).
  const [activeCite, setActiveCite] = useState<{
    id: string;
    n: number;
    el: HTMLElement;
    claim: boolean;
  } | null>(null);
  const [metrics, setMetrics] = useState<MetricsState | null>(null);
  const itemRefs = useRef<(HTMLDivElement | null)[]>([]);
  const esRef = useRef<EventSource | null>(null);

  useEffect(() => {
    let terminalReceived = false;
    let cancelled = false;
    let reconnectAttempted = false;
    let metricsTimer: ReturnType<typeof setTimeout> | undefined;

    function pollMetrics() {
      metricsTimer = setTimeout(() => {
        getResearch(sessionId)
          .then((res) => {
            if (cancelled) return;
            const next = metricsStateOf(res);
            setMetrics(next);
            if (next.kind === "pending") pollMetrics();
          })
          .catch(() => {
            // Stop rather than retry forever: an unreadable response can't tell us
            // whether scoring is still pending, and the poll must stay bounded.
            if (!cancelled) setMetrics({ kind: "unavailable" });
          });
      }, METRICS_POLL_MS);
    }

    function connect() {
      const es = openResearchStream(sessionId);
      esRef.current = es;

      es.onmessage = (e: MessageEvent) => {
        if (cancelled) return;
        const data = JSON.parse(e.data as string) as {
          status: string;
          error?: string;
        };
        setStatus(data.status);

        if (TERMINAL.has(data.status)) {
          terminalReceived = true;
          es.close();

          if (data.status === "failed") {
            setStreamError(data.error ?? "Run failed");
            return;
          }

          setReportLoading(true);
          Promise.all([getResearch(sessionId), getEvidence(sessionId)])
            .then(([res, evs]) => {
              if (cancelled) return;
              const md = res.report_md ?? null;
              setReportMd(md);
              setCitationsValid(res.citations_valid ?? null);
              setLowConfidence(res.low_confidence ?? null);
              setEvidence(md ? buildCitedEvidence(md, evs) : evs);
              const initial = metricsStateOf(res);
              setMetrics(initial);
              if (initial.kind === "pending") pollMetrics();
            })
            .catch(() => {
              if (!cancelled) setStreamError("Failed to load report");
            })
            .finally(() => {
              if (!cancelled) setReportLoading(false);
            });
        }
      };

      es.onerror = () => {
        if (cancelled) return;
        es.close();
        if (!terminalReceived && !reconnectAttempted) {
          reconnectAttempted = true;
          refreshTokens().then((ok) => {
            if (ok && !cancelled) connect();
            else if (!cancelled) setStreamError("Stream connection lost");
          });
        } else if (!terminalReceived) {
          setStreamError("Stream connection lost");
        }
      };
    }

    connect();

    return () => {
      cancelled = true;
      clearTimeout(metricsTimer);
      esRef.current?.close();
      esRef.current = null;
    };
  }, [sessionId]);

  // Picking another citation moves both marks. Picking the same one again clears them, or
  // brings its sentence's mark back if a click elsewhere had cleared it.
  const toggleCite = useCallback<CiteToggle>((el, id, n) => {
    setActiveCite((current) =>
      current?.id !== id
        ? { id, n, el, claim: true }
        : current.claim
          ? null
          : { ...current, claim: true },
    );
  }, []);

  const activeId = activeCite?.id ?? null;
  const activeEl = activeCite?.el ?? null;
  const activeN = activeCite?.n ?? null;
  const claimShown = activeCite?.claim ?? false;

  // The source: bring it into view when a citation is picked; Escape clears both marks.
  useEffect(() => {
    if (activeId === null || activeN === null) return;
    const reduceMotion = window.matchMedia?.("(prefers-reduced-motion: reduce)").matches;
    itemRefs.current[activeN - 1]?.scrollIntoView({
      behavior: reduceMotion ? "auto" : "smooth",
      block: "nearest",
    });
    function onKeyDown(e: KeyboardEvent) {
      if (e.key === "Escape") setActiveCite(null);
    }
    document.addEventListener("keydown", onKeyDown);
    return () => document.removeEventListener("keydown", onKeyDown);
  }, [activeId, activeN]);

  // The sentence: marked until a click anywhere but on a citation, which handles its own.
  useEffect(() => {
    if (!activeEl || !claimShown) return;
    const clear = showClaim(activeEl);
    function onClick(e: MouseEvent) {
      if (!(e.target instanceof Element) || !e.target.closest("[data-cite]")) {
        setActiveCite((current) => (current ? { ...current, claim: false } : current));
      }
    }
    document.addEventListener("click", onClick);
    return () => {
      clear();
      document.removeEventListener("click", onClick);
    };
  }, [activeEl, claimShown]);

  const highlightN = activeCite?.n ?? null;

  const isDone = status === "done";
  const isFailed = status === "failed";
  const uncitedCount = reportMd?.match(/\[uncited\]/g)?.length ?? 0;

  return (
    <div className="space-y-6">
      <section className="space-y-4">
        <div className="space-y-4">
          <h1 className="whitespace-pre-line break-words font-serif text-[1.75rem] leading-tight sm:text-[2.25rem] sm:leading-tight">
            {question}
          </h1>

          {isDone && !reportLoading && reportMd && (
            <>
              <div className="flex flex-wrap gap-x-5 gap-y-1">
                {citationsValid === true && (
                  <span className="status-pill text-success">
                    <CheckIcon />
                    Citations valid
                  </span>
                )}
                {citationsValid === false && (
                  <span className="status-pill text-warning">
                    <WarningIcon />
                    Citation problems found
                  </span>
                )}
                {uncitedCount > 0 && (
                  <span
                    title="Sentences in the report with no citation of their own"
                    className="status-pill text-warning"
                  >
                    <WarningIcon />
                    {uncitedCount} uncited
                  </span>
                )}
                {lowConfidence && (
                  <span className="status-pill text-warning">
                    <WarningIcon />
                    Low confidence
                  </span>
                )}
              </div>
              {citationsValid === false && (
                <p className="text-sm text-muted">
                  The draft had missing or incorrect citations. Small formatting slips were
                  repaired, and sentences whose citation could not be used were removed.
                </p>
              )}
              {metrics && <MetricsRow state={metrics} />}
            </>
          )}

          {isDone && !reportLoading && !reportMd && !streamError && (
            <p className="text-sm text-muted">
              This run finished but produced no report. Try running the question again.
            </p>
          )}

          {(status === null || reportLoading) && !streamError && (
            <p className="flex items-center gap-2 text-sm text-muted">
              <Spinner />
              Loading report…
            </p>
          )}

          {(isFailed || streamError) && (
            <div role="alert" className="alert-error">
              {isFailed && <p className="font-semibold">Run failed</p>}
              <p>{streamError ?? "The research run ended unexpectedly."}</p>
            </div>
          )}
        </div>

        {status !== null && !isDone && !isFailed && <ProgressSteps status={status} />}
      </section>

      {isDone && !reportLoading && reportMd && (
        <div className="grid items-start gap-6 xl:grid-cols-[minmax(0,1fr)_20rem]">
          <section aria-label="Report" className="sheet min-w-0 px-5 py-6 sm:px-10 sm:py-10">
            <div className="mx-auto max-w-[62ch] space-y-4 break-words font-serif text-[1.0625rem] leading-relaxed">
              <ReportMarkdown
                reportMd={reportMd}
                activeCiteId={activeCite?.id ?? null}
                onCiteToggle={toggleCite}
              />
            </div>
          </section>

          <EvidencePanel evidence={evidence} highlightN={highlightN} itemRefs={itemRefs} />
        </div>
      )}
    </div>
  );
}
