import { useState } from "react";
import { postResearch } from "../lib/api";
import { Spinner } from "./Icons";

interface Props {
  onSubmitted: (sessionId: number, question: string) => void;
}

export function QuestionForm({ onSubmitted }: Props) {
  const [question, setQuestion] = useState("");
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const trimmed = question.trim();
  const canSubmit = trimmed.length > 0 && !submitting;

  async function handleSubmit(e: React.FormEvent) {
    e.preventDefault();
    if (!canSubmit) return;
    setSubmitting(true);
    setError(null);
    try {
      const { session_id } = await postResearch(trimmed);
      onSubmitted(session_id, trimmed);
      setQuestion("");
    } catch (err) {
      setError(err instanceof Error ? err.message : "Unknown error");
    } finally {
      setSubmitting(false);
    }
  }

  return (
    <form onSubmit={handleSubmit} className="space-y-4">
      <div>
        <h1 className="font-serif text-[2rem] leading-tight">New research</h1>
        <p id="question-hint" className="text-sm text-muted">
          Ask one focused question. You&apos;ll get a report with a source for each cited claim.
        </p>
      </div>

      <div>
        <label htmlFor="question" className="field-label">
          Research question
        </label>
        <textarea
          id="question"
          aria-describedby="question-hint"
          value={question}
          onChange={(e) => setQuestion(e.target.value)}
          rows={4}
          className="field resize-y"
          placeholder="Example: How do heat pumps compare with gas boilers on running costs in cold climates?"
          disabled={submitting}
        />
      </div>

      {error && (
        <div role="alert" className="alert-error">
          {error}
        </div>
      )}

      <div className="flex justify-end">
        <button type="submit" disabled={!canSubmit} className="button-primary">
          {submitting && <Spinner />}
          {submitting ? "Starting…" : "Start research"}
        </button>
      </div>
    </form>
  );
}
