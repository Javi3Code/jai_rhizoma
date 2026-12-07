# Research notes: current best practice for a retrieval system like this one

External practice only. Nothing here is our own measurement: what this project measured itself — the ablation,
the latency percentiles, the embedding-endpoint A/B and the run-to-run variance — lives in
[Benchmarks](../README.md#benchmarks) and is not repeated in this document.

Every claim carries a label and a source, and the labels are deliberately unequal:

| Label | Means |
| :--- | :--- |
| `[documented <url>]` | The source states it. We have not re-verified it. |
| `[documented but weak: <url>]`, `[documented-weak <url>]` | Published, but a single practitioner report, a self-published vendor card, or an unrefereed post. Kept weak on purpose. |
| `[inferred]` | Our reasoning over documented claims. No source states it directly. |
| `[contested: <what>]` | Sources disagree, and the disagreement is not resolved here. |
| `[thin evidence]` | A weak single source, or no source found at all. Treat as an open question. |

A note without a source is a hypothesis, and is labelled as one. Dates are given where the source carried one.
Vendor names are omitted from the prose so the claims stand on their sources, which are named by URL.

## 1. Hybrid fusion

- Rank fusion with a constant `k=60` is still what ships as the default: one commercial search platform
  documents it as the standard hybrid-fusion method and lists no tuning parameters
  [documented https://www.elastic.co/docs/reference/elasticsearch/rest-apis/reciprocal-rank-fusion]; a hosted
  vector-search vendor calls the same configuration a strong default that needs no score normalisation
  [documented https://docs.pinecone.io/guides/search/reciprocal-rank-fusion].
- The constant was never derived: Cormack et al. 2009 fixed `k=60` in a pilot and did not re-derive it, so the
  value is convention rather than theory
  [documented via https://research.elamur.ai/free/en/papers/cormack-2009-reciprocal-rank-fusion-outperforms/].
- Practice moves to *weighted* rank fusion when the fused retrievers have unequal value: one platform shipped it
  on 2025-09-15 because "treating all retrievers equally can limit your search quality"
  [documented https://www.elastic.co/search-labs/blog/weighted-reciprocal-rank-fusion-rrf].
- Rank fusion is sensitive to its parameters, and a convex combination of scores is sample-efficient and beats
  tuned rank fusion once relevance labels exist (SIGIR 2023)
  [documented https://doi.org/10.1145/3596512].
- [contested: whether rank fusion is a tuning-free panacea, or tunable score fusion wins as soon as labels exist.
  The resolution depends on how many relevance labels are available; a single-store personal corpus has few,
  which favours the rank-based route.]
- Hybrid gains are "disproportionately constrained by the effectiveness of its weakest component"
  [documented https://arxiv.org/pdf/2508.01405].
- No evidence was found that learned or gated fusion pays off at the scale of a personal store
  [thin evidence].

## 2. Reranking

- Rerank gains saturate with depth and can invert: rerankers improve while they score more candidates, then
  decline and can degrade quality [documented https://arxiv.org/abs/2411.11767].
- Against a top-50 baseline, moving to top-100 or top-200 shifts nDCG@10 mostly within +/-1-2 points across 16
  systems (Dejean & Clinchant 2024, Table 3) [documented https://arxiv.org/abs/2403.10407].
- No primary source gives a clean top-20 versus top-100 delta [thin evidence].
- A cross-encoder "did not beat our hybrid retrieval beyond the noise" on BEIR subsets
  [documented but weak: https://rootcause-log.com/blog/cross-encoder-reranker-in-rag-did-not-beat-our-hybrid-retrieval-beyond/].
- [inferred] For tens to hundreds of candidates, a depth around 20-50 is the plausible sweet spot: cost is linear
  in candidates, while precision is flat-to-negative past it.
- [inferred] A free rerank endpoint changes the cost calculus but not the saturation evidence above.

## 3. Embedding models and quantization

- The 2025 instruction-aware embedding families ship at 0.6B / 4B / 8B params with a 32K context, 100+ languages,
  matryoshka-truncatable dimensions and instruction awareness; the 0.6B member emits 1024 dimensions
  [documented https://arxiv.org/html/2506.05176 and https://qwenlm.github.io/blog/qwen3-embedding/, 2025-06-05].
- Serving is load-bearing: last-token pooling and query-side instruction prefixes are required, or retrieval
  degrades [documented https://huggingface.co/smarttasks/Qwen3-Embedding-0.6B-GGUF]. Quantized GGUF builds of that
  family are not tuned differently from their safetensors counterparts
  [documented https://github.com/QwenLM/Qwen3-Embedding/issues/102, 2025-07-12].
- Quantization loss is real and task-dependent: 8-bit integer quantization is close to lossless on retrieval
  benchmarks, binary quantization costs a few points
  [documented https://huggingface.co/blog/embedding-quantization, 2024-03-22]. Quantization-aware training exists
  precisely because binary quantization needed recovery
  [documented https://jina.ai/news/quantization-aware-training-of-jina-embeddings-v4/].
- Retrieval is the task class most damaged by post-training quantization, and quantized models change 14-46% of
  top-1 results even where aggregate metrics look stable
  [documented https://arxiv.org/abs/2609.16391 and https://arxiv.org/html/2609.24322].
- 4-bit specifically: vendor GGUF cards report small deltas but are self-published
  [thin evidence https://huggingface.co/batiai/Qwen3-Embedding-0.6B-GGUF]; one practitioner local benchmark measured
  GGUF variants on SciFact [documented-weak https://abn.is/void/too-long-didnt-embed/, 2026-07-30]. No primary
  source gives a clean 4-bit nDCG delta for this family [thin evidence].
- [inferred] A 4-bit trade is defensible at small scale only if retrieval is re-measured on your own queries:
  aggregate stability is not top-1 stability.

## 4. Evaluation practice

- nDCG@10 became the shared standard because precision and recall are rank-unaware and not comparable across
  tasks [documented https://arxiv.org/html/2104.08663v1].
- Significance testing is standard practice: bootstrap and permutation tests control error rates better than a
  t-test at small topic counts
  [documented https://arxiv.org/html/1905.11096v2 and https://doi.org/10.1145/3341981.3358959].
- Publishing reproducible reference models together with a statistical analysis is the template for not
  publishing a single number [documented https://dl.acm.org/doi/pdf/10.1145/3626772.3657862].
- Type I / II / III error rates depend on the size of the topic set, so a small query set under-powers the
  conclusion [documented https://dl.acm.org/doi/abs/10.1145/3331184.3331259].
- The single-run failure mode is concrete, not theoretical: deltas of +/-1-2 nDCG points sit inside run-to-run
  and topic-set noise unless they are tested [documented https://arxiv.org/abs/2403.10407].
- Pooling the documents judged by several systems before judging them is standard TREC practice when building a
  relevance set [inferred].
- No crisp modern "N queries is enough" number was found [thin evidence].

## 5. Local and edge serving

- Batching at 32 is a reasonable default; short queries are bound by Python overhead, where larger batches help,
  while long sequences need smaller ones
  [documented https://github.com/huggingface/sentence-transformers/issues/2551, 2024-03-26]; the official efficiency
  guidance confirms batching with length sorting
  [documented https://github.com/huggingface/sentence-transformers/blob/main/docs/sentence_transformer/usage/efficiency.rst].
- A local model answers a short sentence in a few milliseconds, against tens of milliseconds for a hosted round
  trip [documented-weak: https://dev.to/gabrielanhaia/embeddings-on-the-edge-sentence-transformers-vs-hosted-apis-86p].
- Matryoshka training allows post-hoc dimension truncation; the model report carries quality-versus-dimension
  curves, though exact truncation-loss numbers were not extracted here
  [documented source exists https://arxiv.org/html/2506.05176, thin on specifics].
- A cache key should combine a text hash with the model identity and revision: a new model invalidates the cache,
  and same-dimension vectors from a different model silently destroy ranking quality
  [pattern sound, sources weak: https://nalar.dev/version-embeddings-for-safe-semantic-search/ and
  https://dennisdarko.org/articles/serving-embeddings-in-production/].
- Warm versus cold serving cost: no usable source was located [thin evidence].

## What would change what we do

Each item is a change to our own setup, paired with the measurement that would decide it.

1. **Fusion.** Run a 2-3 point weight sweep for weighted rank fusion against the unweighted default on ~50 queries;
   keep weights only if a paired bootstrap gives p<0.05. Deciding metric: nDCG@10 delta.
2. **Rerank depth.** Measure nDCG@10 at depth 10 / 20 / 50; drop rerank if the depth-20 delta lies inside the
   noise band. Deciding metric: paired bootstrap confidence interval.
3. **4-bit quantization.** Re-embed a fixed query set at 4-bit and at fp16 and compare top-1 agreement, not only
   aggregate nDCG; act if top-1 flips exceed ~5%. Deciding metric: top-1 flip rate.
4. **Dimension truncation.** Measure matryoshka dimensions 256 / 512 / 1024 on our corpus. Deciding metric:
   recall@20 loss against index size and latency.
5. **Cache.** Measure the hit rate of the content-addressed cache on re-ingestion; delete it if it eliminates ~0%
   of calls. Deciding metric: cache hit rate.

## How this applies here

Our own numbers live in [Benchmarks](../README.md#benchmarks). On identical queries, candidate pool and reranker,
moving embeddings from the shared remote endpoint to a local one was a quality wash — top of the ranking slightly
better, depth slightly worse, both inside this harness's documented variance — with latency roughly halved at p50
and about a quarter at p95. Most worth measuring next: rerank depth at 10/20/50 under a paired bootstrap, the one
open knob whose cost is linear and whose saturation is documented but never localised at this corpus size; and
4-bit top-1 agreement on a re-embed, since ranking depth is where the local arm moved and aggregate nDCG hides it.
