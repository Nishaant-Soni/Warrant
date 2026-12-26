import { act } from "react";
import { afterEach, describe, expect, it } from "vitest";
import { createRoot, type Root } from "react-dom/client";
import { ReportMarkdown } from "./ReportMarkdown";

// The report incorporates web/document content, so it is partially attacker-influenced.
// These tests lock the safe-render contract: a future change (e.g. adding rehype-raw) that
// reintroduced XSS would fail here.

let container: HTMLDivElement;
let root: Root;

function render(md: string) {
  container = document.createElement("div");
  document.body.appendChild(container);
  root = createRoot(container);
  act(() => {
    root.render(<ReportMarkdown reportMd={md} onCiteToggle={() => {}} />);
  });
}

afterEach(() => {
  act(() => root.unmount());
  container.remove();
});

describe("ReportMarkdown safe rendering", () => {
  it("does not render raw HTML (e.g. <script>) embedded in the report", () => {
    render("# Title\n\nfindings\n\n<script>window.__pwned = true</script>\n");
    // No raw-HTML plugin => the script is escaped to text, never a real <script> element.
    expect(container.querySelector("script")).toBeNull();
  });

  it("neutralizes javascript: links", () => {
    render("A [bad link](javascript:alert(1)) here.");
    for (const a of Array.from(container.querySelectorAll("a"))) {
      expect(a.getAttribute("href") ?? "").not.toMatch(/^javascript:/i);
    }
  });

  it("renders safe external links with rel=noreferrer and target=_blank", () => {
    render("See [example](https://example.com) for details.");
    const a = container.querySelector("a");
    expect(a).not.toBeNull();
    expect(a!.getAttribute("href")).toMatch(/^https:\/\/example\.com/);
    expect(a!.getAttribute("rel")).toContain("noreferrer");
    expect(a!.getAttribute("target")).toBe("_blank");
  });
});

describe("ReportMarkdown uncited marks", () => {
  it("shows [uncited] as a tag and keeps citations clickable", () => {
    render("Cited claim [1]. A claim with no source. [uncited] Another [2].");
    const tag = container.querySelector("span[title]");
    expect(tag?.textContent).toBe("uncited");
    expect(container.textContent).not.toContain("[uncited]");
    const buttons = Array.from(container.querySelectorAll("button"));
    expect(buttons.map((b) => b.textContent)).toEqual(["[1]", "[2]"]);
  });
});

describe("ReportMarkdown formatting", () => {
  it("makes citations clickable in tables and bold text", () => {
    render("**Bold [1]**\n\n| a | b |\n|---|---|\n| x [2] | y [uncited] |\n");
    const buttons = Array.from(container.querySelectorAll("button"));
    expect(buttons.map((b) => b.textContent)).toEqual(["[1]", "[2]"]);
    expect(container.textContent).not.toContain("[uncited]");
  });

  it("numbers ordered lists, keeping the starting number", () => {
    render("3. third\n4. fourth");
    expect(container.querySelector("ol")?.getAttribute("start")).toBe("3");
    expect(container.querySelector("ol")?.className).toContain("list-decimal");
    expect(container.querySelector("li")?.className ?? "").not.toContain("list-disc");
  });
});
