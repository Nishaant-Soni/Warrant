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
    <div>
      {error && (
        <div role="alert" className="alert-error mb-3">
          {error}
        </div>
      )}

      {documents?.length === 0 && (
        <p className="border-t pt-4 text-sm text-muted">
          No documents yet. Anything you upload will be listed here.
        </p>
      )}

      {documents && documents.length > 0 && (
        <ul aria-label="Your documents" className="max-h-80 divide-y overflow-y-auto border-t text-sm">
          {documents.map((doc) => {
            const name = doc.title || `Document ${doc.document_id}`;
            const deleting = deletingId === doc.document_id;
            return (
              <li key={doc.document_id} className="py-3">
                <div className="flex items-center justify-between gap-3">
                  <div className="min-w-0">
                    <p className="truncate font-semibold" title={name}>
                      {name}
                    </p>
                    <p className="text-muted">
                      {doc.chunks} {doc.chunks === 1 ? "passage" : "passages"} · added{" "}
                      {relativeTime(doc.created_at)}
                    </p>
                  </div>
                  {confirmingId !== doc.document_id && (
                    <button
                      type="button"
                      aria-label={`Delete ${name}`}
                      onClick={() => setConfirmingId(doc.document_id)}
                      className="shrink-0 rounded px-2 py-1 font-semibold text-muted -outline-offset-2 hover:bg-hover hover:text-danger"
                    >
                      Delete
                    </button>
                  )}
                </div>

                {confirmingId === doc.document_id && (
                  <div className="mt-2 flex flex-wrap items-center justify-between gap-3 pb-1 pr-1">
                    <p>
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
                        className="button-secondary border-danger text-danger"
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
    </div>
  );
}
