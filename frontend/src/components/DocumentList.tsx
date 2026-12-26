import { useEffect, useState } from "react";
import { deleteDocument, listDocuments, type DocumentSummary } from "../lib/api";
import { relativeTime } from "../lib/time";

interface Props {
  refreshKey: number; // bumped after an upload
}

function errorText(err: unknown): string {
  return err instanceof Error ? err.message : "Unknown error";
}

export function DocumentList({ refreshKey }: Props) {
  const [documents, setDocuments] = useState<DocumentSummary[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [confirmingId, setConfirmingId] = useState<number | null>(null);
  const [deletingId, setDeletingId] = useState<number | null>(null);

  useEffect(() => {
    let active = true;
    listDocuments()
      .then((docs) => {
        if (!active) return;
        setDocuments(docs);
        setError(null);
      })
      .catch((err) => {
        if (active) setError(errorText(err));
      });
    return () => {
      active = false;
    };
  }, [refreshKey]);

  async function handleDelete(id: number) {
    setDeletingId(id);
    setError(null);
    try {
      await deleteDocument(id);
      setDocuments((docs) => docs?.filter((d) => d.document_id !== id) ?? null);
      setConfirmingId(null);
    } catch (err) {
      setError(errorText(err));
    } finally {
      setDeletingId(null);
    }
  }

  return (
    <section aria-label="Your documents">
      <h4 className="text-xs font-medium uppercase tracking-[0.16em] text-slate-500">
        Your documents
      </h4>

      {error && (
        <div
          role="alert"
          className="mt-3 rounded-2xl border border-rose-400/20 bg-rose-500/10 px-4 py-3 text-xs leading-6 text-rose-200"
        >
          {error}
        </div>
      )}

      {documents?.length === 0 && (
        <p className="mt-3 text-xs leading-6 text-slate-400">
          No documents yet. Anything you upload will be listed here.
        </p>
      )}

      {documents && documents.length > 0 && (
        <ul className="mt-3 max-h-80 space-y-2 overflow-y-auto scrollbar-thin">
          {documents.map((doc) => {
            const name = doc.title || `Document ${doc.document_id}`;
            const deleting = deletingId === doc.document_id;
            return (
              <li
                key={doc.document_id}
                className="rounded-2xl border border-white/10 bg-slate-950/40 px-4 py-3 text-xs"
              >
                <div className="flex items-center justify-between gap-3">
                  <div className="min-w-0">
                    <p className="truncate font-medium text-white" title={name}>
                      {name}
                    </p>
                    <p className="mt-1 text-slate-400">
                      {doc.chunks} {doc.chunks === 1 ? "passage" : "passages"} · added{" "}
                      {relativeTime(doc.created_at)}
                    </p>
                  </div>
                  {confirmingId !== doc.document_id && (
                    <button
                      type="button"
                      aria-label={`Delete ${name}`}
                      onClick={() => setConfirmingId(doc.document_id)}
                      className="button-secondary shrink-0"
                    >
                      Delete
                    </button>
                  )}
                </div>

                {confirmingId === doc.document_id && (
                  <div className="mt-3 flex flex-wrap items-center justify-between gap-3 border-t border-white/10 pt-3">
                    <p className="text-slate-300">
                      Delete this document? This can&apos;t be undone. Past reports keep the
                      passages they used.
                    </p>
                    <div className="flex gap-2">
                      <button
                        type="button"
                        onClick={() => setConfirmingId(null)}
                        disabled={deleting}
                        className="button-secondary"
                      >
                        Cancel
                      </button>
                      <button
                        type="button"
                        onClick={() => void handleDelete(doc.document_id)}
                        disabled={deleting}
                        className="button-secondary text-rose-200"
                      >
                        {deleting ? "Deleting..." : "Yes, delete"}
                      </button>
                    </div>
                  </div>
                )}
              </li>
            );
          })}
        </ul>
      )}
    </section>
  );
}
