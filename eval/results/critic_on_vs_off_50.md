# A/B comparison — Critic loop ON vs Critic loop OFF

- **Critic loop ON:** `20261225T224704Z` (50 items)
- **Critic loop OFF:** `20261225T224713Z` (50 items)

## Headline

**Critic loop ON vs Critic loop OFF on hallucination rate: 1.8% vs 2.4% (Δ 0.6pp — within noise at this n).**

## Headline metrics

| Metric | Critic loop ON | Critic loop OFF | Δ (Critic loop OFF − Critic loop ON) |
|---|---|---|---|
| Faithfulness | 98.2% | 97.6% | -0.6pp ↓ |
| Answer relevancy | 89.3% | 89.9% | +0.5pp ↑ |
| Context recall | 98.0% | 98.0% | 0.0pp — |
| Citation accuracy | 100.0% | 100.0% | 0.0pp — |
| Hallucination rate | 1.8% | 2.4% | +0.6pp ↑ |
| Latency / item | 20.1s | 19.7s | -0.4s |
| Cost / item | $0.0273 | $0.0270 | $-0.0002 |

## Per-item hallucination rate

| Item | Critic loop ON | Critic loop OFF | Δ |
|---|---|---|---|
| `acquitted-but-liable` | 0.0% | 0.0% | 0.0pp — |
| `alcohol-heart-evidence` | 3.8% | 3.9% | +0.1pp ↑ |
| `ann-index` | 3.6% | 0.0% | -3.6pp ↓ |
| `antibiotic-resistance` | 8.3% | 2.1% | -6.2pp ↓ |
| `black-death-labour` | 6.1% | 0.0% | -6.1pp ↓ |
| `black-death-spread` | 1.6% | 0.0% | -1.6pp ↓ |
| `bystander-effect` | 0.0% | 5.7% | +5.7pp ↑ |
| `cause-of-seasons` | 0.0% | 2.1% | +2.1pp ↑ |
| `chain-of-thought` | 2.7% | 0.0% | -2.7pp ↓ |
| `chunking-tradeoffs` | 0.0% | 3.6% | +3.6pp ↑ |
| `comparative-advantage` | 0.0% | 0.0% | 0.0pp — |
| `copyright-patent-trademark` | 0.0% | 14.0% | +14.0pp ↑ |
| `coral-bleaching` | 0.0% | 0.0% | 0.0pp — |
| `dense-vs-sparse-retrieval` | 0.0% | 0.0% | 0.0pp — |
| `effective-study` | 6.2% | 0.0% | -6.2pp ↓ |
| `embeddings-semantic-search` | 0.0% | 0.0% | 0.0pp — |
| `equal-temperament` | 0.0% | 5.8% | +5.8pp ↑ |
| `fall-of-western-rome` | 2.6% | 0.0% | -2.6pp ↓ |
| `financial-crisis-2008` | 1.8% | 7.0% | +5.2pp ↑ |
| `great-wall-from-moon` | 0.0% | 3.6% | +3.6pp ↑ |
| `haber-bosch` | 2.4% | 0.0% | -2.4pp ↓ |
| `hallucination-grounding` | 3.7% | 1.4% | -2.3pp ↓ |
| `hitting-the-wall` | 5.8% | 2.6% | -3.1pp ↓ |
| `impressionism-origins` | 0.0% | 7.5% | +7.5pp ↑ |
| `inference-cost-techniques` | 0.0% | 0.0% | 0.0pp — |
| `interest-rates-inflation` | 0.0% | 14.9% | +14.9pp ↑ |
| `miranda-warnings` | 0.0% | 0.0% | 0.0pp — |
| `mrna-vs-live-vaccines` | 0.0% | 0.0% | 0.0pp — |
| `ocean-acidification-reefs` | 3.0% | 0.0% | -3.0pp ↓ |
| `ozone-vs-warming` | 0.0% | 5.3% | +5.3pp ↑ |
| `planner-critic-pattern` | 0.0% | 0.0% | 0.0pp — |
| `plate-boundary-types` | 0.0% | 0.0% | 0.0pp — |
| `price-ceilings-floors` | 4.9% | 0.0% | -4.9pp ↓ |
| `prompt-injection` | 5.8% | 0.0% | -5.8pp ↓ |
| `quantization-inference` | 2.6% | 0.0% | -2.6pp ↓ |
| `quillhaven-loan-period` | 0.0% | 9.1% | +9.1pp ↑ |
| `quillhaven-overdue` | 0.0% | 0.0% | 0.0pp — |
| `rag-components` | 2.3% | 1.9% | -0.4pp ↓ |
| `rag-eval-metrics` | 0.0% | 4.3% | +4.3pp ↑ |
| `rag-vs-finetuning` | 0.0% | 7.0% | +7.0pp ↑ |
| `react-pattern` | 4.0% | 0.0% | -4.0pp ↓ |
| `reranker-role` | 2.0% | 0.0% | -2.0pp ↓ |
| `sleep-two-processes` | 0.0% | 0.0% | 0.0pp — |
| `sourdough-vs-yeast` | 0.0% | 2.3% | +2.3pp ↑ |
| `standards-of-proof` | 0.0% | 0.0% | 0.0pp — |
| `tacoma-narrows` | 2.0% | 1.4% | -0.7pp ↓ |
| `tarnfield-complaints` | 0.0% | 0.0% | 0.0pp — |
| `tarnfield-spending` | 0.0% | 0.0% | 0.0pp — |
| `tarnfield-subletting` | 6.2% | 10.0% | +3.7pp ↑ |
| `untrusted-web-content` | 8.9% | 6.8% | -2.1pp ↓ |
