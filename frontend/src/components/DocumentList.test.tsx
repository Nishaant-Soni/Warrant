import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

const api = vi.hoisted(() => ({ listDocuments: vi.fn(), deleteDocument: vi.fn() }));
vi.mock("../lib/api", () => api);

import { DocumentList } from "./DocumentList";

(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

const DOC = {
  document_id: 5,
  title: "notes.pdf",
  chunks: 3,
  created_at: new Date().toISOString(),
};

let container: HTMLDivElement;
let root: Root;

async function render(refreshKey = 0) {
  await act(async () => {
    root.render(<DocumentList refreshKey={refreshKey} />);
  });
}

async function click(text: string) {
  const button = Array.from(container.querySelectorAll("button")).find(
    (b) => b.textContent === text,
  );
  await act(async () => button!.click());
}

beforeEach(() => {
  container = document.createElement("div");
  document.body.appendChild(container);
  root = createRoot(container);
});

afterEach(() => {
  act(() => root.unmount());
  container.remove();
  vi.resetAllMocks();
});

describe("DocumentList", () => {
  it("lists documents and reloads after an upload", async () => {
    api.listDocuments.mockResolvedValueOnce([]).mockResolvedValueOnce([DOC]);
    await render(0);
    expect(container.textContent).toContain("No documents yet");
    await render(1);
    expect(container.textContent).toContain("notes.pdf");
    expect(container.textContent).toContain("3 passages");
  });

  it("deletes only after confirmation", async () => {
    api.listDocuments.mockResolvedValue([DOC]);
    api.deleteDocument.mockResolvedValue(undefined);
    await render();
    await click("Delete");
    expect(api.deleteDocument).not.toHaveBeenCalled();
    await click("Cancel");
    await click("Delete");
    await click("Yes, delete");
    expect(api.deleteDocument).toHaveBeenCalledExactlyOnceWith(5);
    expect(container.textContent).not.toContain("notes.pdf");
  });

  it("keeps the document and shows the error when a delete fails", async () => {
    api.listDocuments.mockResolvedValue([DOC]);
    api.deleteDocument.mockRejectedValue(new Error("server down"));
    await render();
    await click("Delete");
    await click("Yes, delete");
    expect(container.textContent).toContain("server down");
    expect(container.textContent).toContain("notes.pdf");
  });
});
