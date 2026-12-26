// Marks the claim behind a citation the reader picked.
//
// The claim is the text between the citation and the previous marker (another citation or an
// `[uncited]` mark) in the same paragraph, list item, table cell or quote. The backend marks
// every uncited sentence, so in practice this is the claim's own sentence, without a second
// sentence splitter here that could disagree with the backend's. Citations directly next to
// each other (`[1][2]`) count as one group and share the claim before them.

const BLOCKS = "p, li, td, th, blockquote";
const MARKERS = "[data-cite], [data-uncited]";
// Punctuation left over from the previous sentence: `Claim [1]. Next claim [2].`
const LEADING = /^[\s.,;:!?)\]]+/;

function onlySpaceBetween(a: Element, b: Element): boolean {
  const between = document.createRange();
  between.setStartAfter(a);
  between.setEndBefore(b);
  return between.toString().trim() === "";
}

/** Point `range`'s start or end at character `index` of the joined text of `nodes`. */
function setBoundary(range: Range, nodes: Text[], index: number, edge: "start" | "end") {
  let before = 0;
  for (const node of nodes) {
    const after = before + node.length;
    // A start never sits at the very end of a node; an end may.
    if (edge === "start" ? index < after : index <= after) {
      if (edge === "start") range.setStart(node, index - before);
      else range.setEnd(node, index - before);
      return;
    }
    before = after;
  }
}

/** The claim `cite` backs, as a range over text nodes, or null if there is no text. */
export function claimRange(cite: Element): Range | null {
  const block = cite.closest(BLOCKS);
  if (!block) return null;
  const markers = Array.from(block.querySelectorAll(MARKERS));
  let i = markers.indexOf(cite);
  if (i < 0) return null;
  while (i > 0 && markers[i - 1].matches("[data-cite]") && onlySpaceBetween(markers[i - 1], markers[i])) {
    i--;
  }

  const bounds = document.createRange();
  if (i > 0) bounds.setStartAfter(markers[i - 1]);
  else bounds.setStart(block, 0);
  bounds.setEndBefore(markers[i]);

  // Highlight ranges must start and end in text nodes, and leave the markers' own text out.
  const nodes: Text[] = [];
  const walker = document.createTreeWalker(block, NodeFilter.SHOW_TEXT);
  for (let node = walker.nextNode(); node; node = walker.nextNode()) {
    if (node.parentElement?.closest(MARKERS)) continue;
    if (bounds.intersectsNode(node)) nodes.push(node as Text);
  }
  const text = nodes.map((n) => n.data).join("");
  const start = text.match(LEADING)?.[0].length ?? 0;
  const end = text.trimEnd().length;
  if (end <= start) return null;

  const range = document.createRange();
  setBoundary(range, nodes, start, "start");
  setBoundary(range, nodes, end, "end");
  return range;
}

function supportsHighlights(): boolean {
  return typeof CSS !== "undefined" && "highlights" in CSS;
}

/** Highlight the claim behind `cite`. Returns a function that removes the highlight. Where
 * the Custom Highlight API is missing, the whole block is tinted instead. */
export function showClaim(cite: Element): () => void {
  const range = claimRange(cite);
  if (!range) return () => {};
  if (supportsHighlights()) {
    CSS.highlights.set("claim", new Highlight(range));
    return () => CSS.highlights.delete("claim");
  }
  const block = cite.closest(BLOCKS);
  block?.setAttribute("data-claim", "");
  return () => block?.removeAttribute("data-claim");
}
