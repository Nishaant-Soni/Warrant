import { useRef, useState } from "react";
import { postDocumentFile } from "../lib/api";
import { Spinner } from "./Icons";

const ACCEPTED = ".txt,.md,.pdf";

function formatBytes(n: number): string {
  if (n < 1024) return `${n} B`;
  if (n < 1024 * 1024) return `${(n / 1024).toFixed(1)} KB`;
  return `${(n / 1024 / 1024).toFixed(2)} MB`;
}

interface Props {
  onUploaded: () => void;
}

export function DocumentUploadForm({ onUploaded }: Props) {
  const inputRef = useRef<HTMLInputElement>(null);
  const [file, setFile] = useState<File | null>(null);
  const [submitting, setSubmitting] = useState(false);
  const [result, setResult] = useState<{
    document_id: number;
    chunks: number;
    name: string;
  } | null>(null);
  const [error, setError] = useState<string | null>(null);

  const canSubmit = file !== null && !submitting;

  async function handleSubmit(e: React.FormEvent) {
    e.preventDefault();
    if (!file || submitting) return;
    setSubmitting(true);
    setError(null);
    setResult(null);
    try {
      const out = await postDocumentFile(file);
      setResult({ ...out, name: file.name });
      setFile(null);
      if (inputRef.current) inputRef.current.value = "";
      onUploaded();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Unknown error");
    } finally {
      setSubmitting(false);
    }
  }

  return (
    <form onSubmit={handleSubmit} className="space-y-3">
      <div>
        <label htmlFor="document-file" className="field-label">
          Add a document
        </label>
        <div className="flex flex-col gap-2 sm:flex-row">
          <input
            id="document-file"
            aria-describedby="document-hint"
            ref={inputRef}
            type="file"
            accept={ACCEPTED}
            onChange={(e) => setFile(e.target.files?.[0] ?? null)}
            className="field min-w-0 flex-1 text-sm file:mr-3 file:rounded file:border-0 file:bg-hover file:px-3 file:py-1 file:text-sm file:font-semibold file:text-ink"
            disabled={submitting}
          />
          <button type="submit" disabled={!canSubmit} className="button-secondary">
            {submitting && <Spinner />}
            {submitting ? "Uploading…" : "Upload"}
          </button>
        </div>
        <p id="document-hint" className="mt-1.5 text-sm text-muted">
          {file ? `${file.name}, ${formatBytes(file.size)}` : "TXT, Markdown or PDF, up to 5 MB"}
        </p>
      </div>

      {error && (
        <div role="alert" className="alert-error">
          {error}
        </div>
      )}

      {result && (
        <p role="status" className="rounded-md bg-success-soft px-3 py-2 text-sm text-success">
          Uploaded {result.name} ({result.chunks} {result.chunks === 1 ? "passage" : "passages"}).
        </p>
      )}
    </form>
  );
}
