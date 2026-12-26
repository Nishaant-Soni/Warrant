import React from "react";
import ReactMarkdown from "react-markdown";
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

function transformCitations(
  children: React.ReactNode,
  onClick: (n: number) => void,
): React.ReactNode {
  return React.Children.map(children, (child) => {
    if (typeof child !== "string") return child;
    const parts = child.split(/(\[\d+\]|\[uncited\])/g);
    if (parts.length === 1) return child;
    return parts.map((part, i) => {
      if (part === "[uncited]") {
        return (
          <span
            key={i}
            title="This sentence has no citation of its own"
            className="mx-0.5 border-b border-dashed border-warning font-sans text-[0.8em] text-warning"
          >
            uncited
          </span>
        );
      }
      const match = part.match(/^\[(\d+)\]$/);
      if (!match) return part;
      const n = parseInt(match[1], 10);
      return (
        <button
          key={i}
          type="button"
          title={`Show source ${n}`}
          onClick={() => onClick(n)}
          className="rounded-sm font-sans text-[0.8em] font-semibold text-accent hover:bg-accent-soft hover:underline"
        >
          {part}
        </button>
      );
    });
  });
}

interface Props {
  reportMd: string;
  onCiteClick: (n: number) => void;
}

export function ReportMarkdown({ reportMd, onCiteClick }: Props) {
  const cite = (children: React.ReactNode) => transformCitations(children, onCiteClick);
  return (
    <ReactMarkdown
      remarkPlugins={[remarkGfm]}
      components={{
        h1: ({ children }) => (
          <h1 className="font-sans text-2xl font-semibold leading-tight">{children}</h1>
        ),
        h2: ({ children }) => (
          <h2 className="pt-4 font-sans text-[1.375rem] font-semibold leading-snug first:pt-0">
            {children}
          </h2>
        ),
        h3: ({ children }) => (
          <h3 className="pt-2 font-sans text-[1.1875rem] font-semibold leading-snug">{children}</h3>
        ),
        p: ({ children }) => <p>{cite(children)}</p>,
        li: ({ children }) => <li>{cite(children)}</li>,
        strong: ({ children }) => <strong className="font-semibold">{cite(children)}</strong>,
        em: ({ children }) => <em>{cite(children)}</em>,
        ul: ({ children }) => <ul className="list-disc space-y-2 pl-6">{children}</ul>,
        ol: ({ start, children }) => (
          <ol start={start} className="list-decimal space-y-2 pl-6">
            {children}
          </ol>
        ),
        a: ({ href, children }) => (
          <a
            href={href}
            target="_blank"
            rel="noreferrer"
            className="text-accent underline underline-offset-2 hover:no-underline"
          >
            {children}
          </a>
        ),
        blockquote: ({ children }) => (
          <blockquote className="border-l-2 border-control pl-4 text-muted">{children}</blockquote>
        ),
        code: ({ children }) => (
          <code className="rounded bg-hover px-1 py-0.5 font-mono text-[0.85em]">{children}</code>
        ),
        pre: ({ children }) => (
          <pre className="overflow-x-auto rounded-md bg-hover p-3">{children}</pre>
        ),
        table: ({ children }) => (
          <div className="overflow-x-auto rounded-md border font-sans text-sm [&_tbody_tr:last-child_td]:border-b-0">
            <table className="w-full border-collapse">{children}</table>
          </div>
        ),
        th: ({ children }) => (
          <th className="border-b bg-hover px-3 py-2 text-left font-semibold">{cite(children)}</th>
        ),
        td: ({ children }) => <td className="border-b px-3 py-2 align-top">{cite(children)}</td>,
        hr: () => <hr />,
      }}
    >
      {formatSourcesBlock(reportMd)}
    </ReactMarkdown>
  );
}
