import { act } from "react";
import { afterEach, describe, expect, it } from "vitest";
import { createRoot, type Root } from "react-dom/client";
import { ReportMarkdown } from "../components/ReportMarkdown";
import { claimRange, showClaim } from "./claimHighlight";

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

function cite(label: string, nth = 0): Element {
  const buttons = Array.from(container.querySelectorAll("[data-cite]"));
  return buttons.filter((b) => b.textContent === label)[nth];
}

function claimOf(label: string, nth = 0): string | undefined {
  return claimRange(cite(label, nth))?.toString();
}

afterEach(() => {
  act(() => root.unmount());
  container.remove();
});

describe("claimRange", () => {
  it("takes the text since the previous citation, without its punctuation", () => {
    render("Heat pumps cost less [1]. Gas boilers are cheaper to fit [2].");
    expect(claimOf("[1]")).toBe("Heat pumps cost less");
    expect(claimOf("[2]")).toBe("Gas boilers are cheaper to fit");
  });

  it("treats citations next to each other as one group", () => {
    render("First claim [1]. Second claim is backed twice [2][3].");
    expect(claimOf("[2]")).toBe("Second claim is backed twice");
    expect(claimOf("[3]")).toBe("Second claim is backed twice");
  });

  it("includes the sentence when the citation follows its full stop", () => {
    render("First claim [1]. The claim ends here. [2] Next one [3].");
    expect(claimOf("[2]")).toBe("The claim ends here.");
  });

  it("stops at an uncited mark", () => {
    render("A cited claim [1]. An unsupported claim here. [uncited] The backed one [2].");
    expect(claimOf("[2]")).toBe("The backed one");
  });

  it("spans bold and italic text inside the claim", () => {
    render("Heat pumps are **far more** efficient in *mild* climates [1].");
    expect(claimOf("[1]")).toBe("Heat pumps are far more efficient in mild climates");
  });

  it("stays inside a list item or table cell", () => {
    render("- First item claim [1]\n- Second item claim [2]\n\n| a | b |\n|---|---|\n| cell one [3] | cell two [4] |\n");
    expect(claimOf("[2]")).toBe("Second item claim");
    expect(claimOf("[4]")).toBe("cell two");
  });

  it("returns null when there is no text before the citation", () => {
    render("[1] starts the paragraph.");
    expect(claimRange(cite("[1]"))).toBeNull();
  });
});

describe("showClaim fallback", () => {
  it("tints the block when the highlight API is missing, and clears it", () => {
    render("A cited claim [1].");
    const clear = showClaim(cite("[1]"));
    const block = container.querySelector("p")!;
    expect(block.hasAttribute("data-claim")).toBe(true);
    clear();
    expect(block.hasAttribute("data-claim")).toBe(false);
  });
});
