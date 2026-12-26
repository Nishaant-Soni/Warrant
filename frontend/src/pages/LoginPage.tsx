import { useState } from "react";
import { Spinner } from "../components/Icons";
import { useAuth } from "../context/AuthContext";
import { errorMessageFromBody } from "../lib/api";

const API_URL = import.meta.env.VITE_API_URL ?? "http://localhost:8000";

export function LoginPage() {
  const { login } = useAuth();
  const [mode, setMode] = useState<"signin" | "signup">("signin");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [confirm, setConfirm] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [submitting, setSubmitting] = useState(false);

  function switchMode(next: "signin" | "signup") {
    setMode(next);
    setError(null);
    setConfirm("");
  }

  async function handleSubmit(e: React.FormEvent) {
    e.preventDefault();
    setError(null);

    if (mode === "signup" && password !== confirm) {
      setError("Passwords do not match");
      return;
    }

    setSubmitting(true);
    try {
      if (mode === "signup") {
        const res = await fetch(`${API_URL}/auth/register`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ email, password }),
        });
        if (!res.ok) {
          const body = await res.json().catch(() => ({}));
          throw new Error(errorMessageFromBody(body, "Registration failed"));
        }
        await login(email, password);
      } else {
        await login(email, password);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Something went wrong");
    } finally {
      setSubmitting(false);
    }
  }

  return (
    <main className="flex min-h-screen items-center justify-center px-4 py-12">
      <div className="w-full max-w-sm">
        <div className="mb-6 text-center">
          <p className="font-serif text-[2rem] font-semibold">Warrant</p>
          <p className="mt-2 text-muted">Research reports with sources you can check.</p>
        </div>

        <section className="sheet p-6">
          <h1 className="mb-5 text-xl font-semibold">
            {mode === "signin" ? "Sign in" : "Create your account"}
          </h1>

          <form onSubmit={handleSubmit} className="space-y-4">
            <div>
              <label htmlFor="email" className="field-label">
                Email
              </label>
              <input
                id="email"
                name="email"
                type="email"
                autoComplete="username"
                spellCheck={false}
                value={email}
                onChange={(e) => setEmail(e.target.value)}
                required
                autoFocus
                className="field"
                placeholder="you@example.com"
              />
            </div>

            <div>
              <label htmlFor="password" className="field-label">
                Password
              </label>
              <input
                id="password"
                name="password"
                type="password"
                autoComplete={mode === "signin" ? "current-password" : "new-password"}
                aria-describedby={mode === "signup" ? "password-hint" : undefined}
                value={password}
                onChange={(e) => setPassword(e.target.value)}
                required
                className="field"
              />
              {mode === "signup" && (
                <p id="password-hint" className="mt-1.5 text-sm text-muted">
                  At least 8 characters
                </p>
              )}
            </div>

            {mode === "signup" && (
              <div>
                <label htmlFor="confirm-password" className="field-label">
                  Confirm password
                </label>
                <input
                  id="confirm-password"
                  name="confirm-password"
                  type="password"
                  autoComplete="new-password"
                  value={confirm}
                  onChange={(e) => setConfirm(e.target.value)}
                  required
                  className="field"
                />
              </div>
            )}

            {error && (
              <div role="alert" className="alert-error">
                {error}
              </div>
            )}

            <button type="submit" disabled={submitting} className="button-primary w-full">
              {submitting && <Spinner />}
              {mode === "signin"
                ? submitting
                  ? "Signing in…"
                  : "Sign in"
                : submitting
                  ? "Creating account…"
                  : "Create account"}
            </button>
          </form>
        </section>

        <p className="mt-4 text-center text-sm text-muted">
          {mode === "signin" ? "New to Warrant?" : "Already have an account?"}{" "}
          <button
            type="button"
            onClick={() => switchMode(mode === "signin" ? "signup" : "signin")}
            className="rounded font-semibold underline underline-offset-2 hover:no-underline"
          >
            {mode === "signin" ? "Create an account" : "Sign in instead"}
          </button>
        </p>
      </div>
    </main>
  );
}
