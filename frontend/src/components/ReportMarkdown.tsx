import React, { createContext, memo, useContext, useId, useMemo } from "react";
import ReactMarkdown, { type Components } from "react-markdown";
import remarkGfm from "remark-gfm";

/**
 * Renders the validated report markdown.
 *
 * Security: report text incorporates content gathered from the web and user-uploaded
 * documents, so it is partially attacker-influenced. This component is the single render
 * path for it, and it is intentionally safe:
 *  - no `rehype-raw` plugin, so embedded raw HTML (e.g. `<script>`) is escaped, not executed;
 *  - no `dangerouslySetInnerHTML` anywhere;
 *  - react-markdown's default `urlTransform` strips dangerous link schemes (`javascript:` …);
 *  - links open with `rel="noreferrer"`.
 * `ReportMarkdown.test.tsx` locks this contract so a future change (e.g. adding rehype-raw)
 * can't silently reintroduce XSS.
 */

function formatSourcesBlock(reportMd: string): string {
  const marker = "\n## Sources\n";
  const start = reportMd.indexOf(marker);
  if (start === -1) return reportMd;

  const body = reportMd.slice(0, start + marker.length);
  const sources = reportMd.slice(start + marker.length).trim();
  if (!sources) return reportMd;

  const rewritten = sources
    .replace(/\s+(?=\[\d+\]\s)/g, "\n")
    .split("\n")
    .map((line) => line.trim())
    .filter((line) => line.length > 0)
    .join("\n\n");

  return `${body}${rewritten}`;
}

export type CiteToggle = (button: HTMLButtonElement, id: string, n: number) => void;

// Which citation is picked, and how to pick one. A context, not props, so that picking a
// citation re-renders only the citation buttons: the report's DOM must stay in place, since
// the claim highlight points at its text nodes.
const CiteContext = createContext<{ activeId: string | null; toggle: CiteToggle }>({
  activeId: null,
  toggle: () => {},
});

function Cite({ n }: { n: number }) {
  const { activeId, toggle } = useContext(CiteContext);
  const id = useId();
  return (
    <button
      type="button"
      data-cite=""
      aria-pressed={activeId === id}
      title={`Show source ${n}`}
      onClick={(e) => toggle(e.currentTarget, id, n)}
      className="rounded-sm px-px font-sans text-[0.8em] font-semibold hover:bg-hover aria-pressed:bg-highlight"
    >
      [{n}]
    </button>
  );
}

function transformCitations(children: React.ReactNode): React.ReactNode {
  return React.Children.map(children, (child) => {
    if (typeof child !== "string") return child;
    const parts = child.split(/(\[\d+\]|\[uncited\])/g);
    if (parts.length === 1) return child;
    return parts.map((part, i) => {
      if (part === "[uncited]") {
        return (
          <span
            key={i}
            data-uncited=""
            title="This sentence has no citation of its own"
            className="mx-0.5 border-b border-dashed border-warning font-sans text-[0.8em] text-warning"
          >
            uncited
          </span>
        );
      }
      const match = part.match(/^\[(\d+)\]$/);
      if (!match) return part;
      return <Cite key={i} n={parseInt(match[1], 10)} />;
    });
  });
}

// Defined once, outside any render: new component functions on each render would make React
// rebuild the whole report, and a highlight on the old text would vanish.
const COMPONENTS: Components = {
  h1: ({ children }) => <h1 className="text-[1.75rem] font-semibold leading-tight">{children}</h1>,
  h2: ({ children }) => (
    <h2 className="pt-4 text-[1.3125rem] font-semibold leading-snug first:pt-0">{children}</h2>
  ),
  h3: ({ children }) => <h3 className="pt-2 text-[1.125rem] font-semibold leading-snug">{children}</h3>,
  p: ({ children }) => <p>{transformCitations(children)}</p>,
  li: ({ children }) => <li>{transformCitations(children)}</li>,
  strong: ({ children }) => <strong className="font-semibold">{transformCitations(children)}</strong>,
  em: ({ children }) => <em>{transformCitations(children)}</em>,
  ul: ({ children }) => <ul className="list-disc space-y-2 pl-6">{children}</ul>,
  ol: ({ start, children }) => (
    <ol start={start} className="list-decimal space-y-2 pl-6">
      {children}
    </ol>
  ),
  a: ({ href, children }) => (
    <a href={href} target="_blank" rel="noreferrer" className="underline underline-offset-2 hover:no-underline">
      {children}
    </a>
  ),
  blockquote: ({ children }) => (
    <blockquote className="border-l-2 border-control pl-4 text-muted">{children}</blockquote>
  ),
  code: ({ children }) => (
    <code className="rounded bg-hover px-1 py-0.5 font-mono text-[0.85em]">{children}</code>
  ),
  pre: ({ children }) => <pre className="overflow-x-auto rounded bg-hover p-3">{children}</pre>,
  table: ({ children }) => (
    <div className="overflow-x-auto border-y font-sans text-sm [&_tbody_tr:last-child_td]:border-b-0">
      <table className="w-full border-collapse">{children}</table>
    </div>
  ),
  th: ({ children }) => (
    <th className="border-b px-3 py-2 text-left font-semibold">{transformCitations(children)}</th>
  ),
  td: ({ children }) => (
    <td className="border-b px-3 py-2 align-top">{transformCitations(children)}</td>
  ),
  hr: () => <hr />,
};

// Memoized on the text: picking a citation must not re-render (or re-parse) the report.
const MarkdownBody = memo(function MarkdownBody({ reportMd }: { reportMd: string }) {
  return (
    <ReactMarkdown remarkPlugins={[remarkGfm]} components={COMPONENTS}>
      {formatSourcesBlock(reportMd)}
    </ReactMarkdown>
  );
});

interface Props {
  reportMd: string;
  activeCiteId?: string | null;
  onCiteToggle: CiteToggle;
}

export function ReportMarkdown({ reportMd, activeCiteId = null, onCiteToggle }: Props) {
  const value = useMemo(
    () => ({ activeId: activeCiteId, toggle: onCiteToggle }),
    [activeCiteId, onCiteToggle],
  );
  return (
    <CiteContext.Provider value={value}>
      <MarkdownBody reportMd={reportMd} />
    </CiteContext.Provider>
  );
}
