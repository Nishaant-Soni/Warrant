import { useState } from "react";
import { DocumentList } from "./components/DocumentList";
import { DocumentUploadForm } from "./components/DocumentUploadForm";
import { HealthBadge } from "./components/HealthBadge";
import { QuestionForm } from "./components/QuestionForm";
import { ResearchPanel } from "./components/ResearchPanel";
import { RunHistory } from "./components/RunHistory";
import { AuthProvider, useAuth } from "./context/AuthContext";
import { LoginPage } from "./pages/LoginPage";

interface SelectedRun {
  id: number;
  question: string;
}

function AppInner() {
  const { user, loading } = useAuth();
  if (loading) return null;
  if (!user) return <LoginPage />;
  return <Workspace key={user.id} email={user.email} />;
}

// Signed-in screens. Unmounted on sign-out, so no state carries over to the next user.
function Workspace({ email }: { email: string }) {
  const { logout } = useAuth();
  const [selectedRun, setSelectedRun] = useState<SelectedRun | null>(null);
  const [historyRefreshKey, setHistoryRefreshKey] = useState(0);
  const [documentsRefreshKey, setDocumentsRefreshKey] = useState(0);

  function handleSubmitted(id: number, question: string) {
    setSelectedRun({ id, question });
    setHistoryRefreshKey((k) => k + 1);
  }

  return (
    <div className="min-h-screen">
      <header className="sticky top-0 z-20 border-b bg-surface">
        <div className="flex h-14 items-center justify-between gap-4 px-4 sm:px-6">
          <p className="text-lg font-semibold">Warrant</p>
          <div className="flex min-w-0 items-center gap-4 text-sm">
            <HealthBadge />
            <span className="hidden truncate text-muted sm:block">{email}</span>
            <button
              type="button"
              onClick={() => void logout()}
              className="shrink-0 rounded font-semibold hover:underline"
            >
              Sign out
            </button>
          </div>
        </div>
      </header>

      <div className="lg:flex">
        <RunHistory
          selectedSessionId={selectedRun?.id ?? null}
          onSelect={(id, question) => setSelectedRun({ id, question })}
          onNewResearch={() => setSelectedRun(null)}
          refreshKey={historyRefreshKey}
        />

        <main className="min-w-0 flex-1 px-4 py-6 sm:px-6">
          {selectedRun === null ? (
            <div className="mx-auto max-w-3xl space-y-6">
              <section className="panel px-5 py-5 sm:px-6">
                <QuestionForm onSubmitted={handleSubmitted} />
              </section>

              <section className="panel space-y-5 px-5 py-5 sm:px-6">
                <div>
                  <h2 className="text-lg font-semibold">Your documents</h2>
                  <p className="text-sm text-muted">
                    Research runs search these files as well as the web.
                  </p>
                </div>
                <DocumentUploadForm onUploaded={() => setDocumentsRefreshKey((k) => k + 1)} />
                <DocumentList refreshKey={documentsRefreshKey} />
              </section>
            </div>
          ) : (
            <div className="mx-auto max-w-6xl">
              <ResearchPanel
                key={selectedRun.id}
                sessionId={selectedRun.id}
                question={selectedRun.question}
              />
            </div>
          )}
        </main>
      </div>
    </div>
  );
}

export default function App() {
  return (
    <AuthProvider>
      <AppInner />
    </AuthProvider>
  );
}
