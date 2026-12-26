import { act } from "react";
import { createRoot } from "react-dom/client";
import { expect, it, vi } from "vitest";

const auth = vi.hoisted(() => ({ user: null as { id: number; email: string } | null }));
vi.mock("./context/AuthContext", () => ({
  AuthProvider: ({ children }: { children: React.ReactNode }) => children,
  useAuth: () => ({ user: auth.user, loading: false, logout: vi.fn() }),
}));
vi.mock("./pages/LoginPage", () => ({ LoginPage: () => "login" }));
vi.mock("./components/HealthBadge", () => ({ HealthBadge: () => null }));
vi.mock("./components/DocumentList", () => ({ DocumentList: () => null }));
vi.mock("./components/ResearchPanel", () => ({
  ResearchPanel: ({ question }: { question: string }) => question,
}));
vi.mock("./components/RunHistory", () => ({
  RunHistory: ({ onSelect }: { onSelect: (id: number, question: string) => void }) => (
    <button id="open-run" onClick={() => onSelect(1, "private question")} />
  ),
}));

import App from "./App";

(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

it("forgets the open run when the user signs out", () => {
  const container = document.createElement("div");
  const root = createRoot(container);
  const show = (user: typeof auth.user) => {
    auth.user = user;
    act(() => root.render(<App />));
  };

  show({ id: 1, email: "a@example.com" });
  act(() => container.querySelector<HTMLButtonElement>("#open-run")?.click());
  expect(container.textContent).toContain("private question");

  show(null);
  expect(container.textContent).toBe("login");

  show({ id: 2, email: "b@example.com" });
  expect(container.textContent).not.toContain("private question");
  act(() => root.unmount());
});
