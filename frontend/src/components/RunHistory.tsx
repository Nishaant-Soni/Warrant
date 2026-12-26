import { useEffect, useState } from "react";
import {
  getResearch,
  listResearch,
  type ResearchDetail,
  type ResearchSummary,
} from "../lib/api";
import { relativeTime } from "../lib/time";
import { Spinner } from "./Icons";

const POLL_MS = 3000;

interface Props {
  selectedSessionId: number | null;
  onSelect: (id: number, question: string) => void;
  onNewResearch: () => void;
  refreshKey: number;
}

type Phase = "loading" | "ready" | "error";

const IN_PROGRESS = new Set([
  "planning",
  "researching",
  "critiquing",
  "writing",
  "validating",
]);

function RunStatus({ status }: { status: string }) {
  const running = IN_PROGRESS.has(status);
  const color = running ? "text-accent" : status === "failed" ? "text-danger" : "";
  return (
    <span className={`inline-flex items-center gap-1.5 capitalize ${color}`}>
      {running && (
        <span className="h-1.5 w-1.5 rounded-full bg-current motion-safe:animate-pulse" />
      )}
      {status}
    </span>
  );
}

export function RunHistory({
  selectedSessionId,
  onSelect,
  onNewResearch,
  refreshKey,
}: Props) {
  const [phase, setPhase] = useState<Phase>("loading");
  const [runs, setRuns] = useState<ResearchSummary[]>([]);
  const [error, setError] = useState<string | null>(null);
  const [selectedDetail, setSelectedDetail] = useState<ResearchDetail | null>(null);

  useEffect(() => {
    let active = true;
    const handle = { current: 0 as ReturnType<typeof setInterval> };

    async function load() {
      try {
        const data = await listResearch(20);
        if (!active) return;
        setRuns(data);
        setPhase("ready");
        setError(null);
        if (data.length > 0 && data.every((r) => !IN_PROGRESS.has(r.status))) {
          clearInterval(handle.current);
        }
      } catch (err) {
        if (!active) return;
        setPhase("error");
        setError(err instanceof Error ? err.message : "Unknown error");
      }
    }

    load();
    handle.current = setInterval(load, POLL_MS);
    return () => {
      active = false;
      clearInterval(handle.current);
    };
  }, [refreshKey]);

  useEffect(() => {
    let active = true;

    const fetcher =
      selectedSessionId !== null
        ? getResearch(selectedSessionId).catch(() => null)
        : Promise.resolve(null);

    fetcher.then((data) => {
      if (active) setSelectedDetail(data);
    });

    return () => {
      active = false;
    };
  }, [selectedSessionId, refreshKey]);

  return (
    <aside className="border-b bg-surface lg:sticky lg:top-14 lg:flex lg:h-[calc(100vh-3.5rem)] lg:w-72 lg:flex-none lg:flex-col lg:border-b-0 lg:border-r">
      <div className="space-y-4 px-4 pb-2 pt-4">
        <button
          type="button"
          onClick={onNewResearch}
          className={`${selectedSessionId === null ? "button-secondary" : "button-primary"} w-full`}
        >
          New research
        </button>
        <h2 className="text-sm font-semibold text-muted">Recent runs</h2>
      </div>

      <div className="max-h-40 overflow-y-auto px-2 pb-3 lg:max-h-none lg:flex-1">
        {phase === "loading" && (
          <p className="flex items-center gap-2 px-2 py-2 text-sm text-muted">
            <Spinner />
            Loading runs…
          </p>
        )}

        {phase === "error" && (
          <div role="alert" className="alert-error mx-2">
            {error}
          </div>
        )}

        {phase === "ready" && runs.length === 0 && (
          <p className="px-2 py-2 text-sm text-muted">
            No runs yet. Your research questions will be listed here.
          </p>
        )}

        {phase === "ready" && runs.length > 0 && (
          <ul className="space-y-0.5">
            {runs.map((run) => {
              const selected = run.session_id === selectedSessionId;
              return (
                <li key={run.session_id}>
                  <button
                    type="button"
                    onClick={() => onSelect(run.session_id, run.question)}
                    aria-current={selected ? "true" : undefined}
                    className={`w-full rounded-md px-2 py-2 text-left text-sm -outline-offset-2 ${
                      selected ? "bg-accent-soft" : "hover:bg-hover"
                    }`}
                  >
                    <span className={`line-clamp-2 break-words ${selected ? "font-semibold" : ""}`}>
                      {run.question}
                    </span>
                    <span className="mt-0.5 flex flex-wrap gap-x-2 text-xs text-muted">
                      <RunStatus status={run.status} />
                      <span>{relativeTime(run.created_at)}</span>
                      {selected &&
                        selectedDetail?.status === "done" &&
                        selectedDetail.citations_valid === true && (
                          <span className="text-success">Citations valid</span>
                        )}
                      {run.low_confidence && <span className="text-warning">Low confidence</span>}
                    </span>
                  </button>
                </li>
              );
            })}
          </ul>
        )}
      </div>
    </aside>
  );
}
