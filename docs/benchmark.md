# Benchmarking: what a run may do, and what makes it evidence

This page is the policy behind `bench/`. How to run the harness, which arms exist and which knobs
move them lives in [bench/README.md](../bench/README.md); this page is about the two rules that
decide whether the numbers coming out of it may be published.

## 1. A benchmark must not be a denial of service

The harness talks to a remote endpoint that enforces a rate limit **per API key**, and that limit is
shared with everything else the account is doing. A single full run fires several hundred HTTP
requests — a 75-query, four-arm run is roughly 300 remote calls. Repeating whole A/B runs to get a
spread therefore throttled the owner's own work: the endpoint started answering `429 Too Many
Requests`, and the runs kept going, quietly producing degraded rows that look exactly like
measurements.

Two consequences, both acted on:

- **Pacing is on by default.** Remote calls go through a token bucket at a rate deliberately set
  well below the documented cap, because the machine shares the account with a human. The flag, the
  environment variable and the default value are listed in
  [bench/README.md](../bench/README.md#request-budget-the-bench-must-not-throttle-its-own-owner).
  The default was **lowered from 20 rpm to 10** after a real run paced at 20 still collected 23 × 429:
  the rest of the account was spending the same key. The rate is not a guess about the cap, it is a
  consequence of having measured what the account actually had left.
- **Loopback is exempt, by URL host only.** A local endpoint has no shared budget, and pacing it
  would add artificial delay to the latency the harness is measuring. Detection is `localhost`,
  `*.localhost` and loopback addresses — never a product name, never DNS.
- **The plan comes before the spend.** Every run prints a cost estimate before its first call: how
  many embed and rerank requests the selected arms and query count imply, and how long pacing will
  make it. `--dry-run` prints the same plan plus each arm's endpoint host and exits without sending
  anything, which is how someone decides *when* to run. An estimate longer than the budget window
  needs `--allow-long-run`: a run that would take an hour is a decision, not a default.

The rerank half is the driver of that cost: it is still served remotely and it is one call per query,
so the rerank count — not the embeddings count — is what determines whether a repetition fits.

## 2. A throttled run is not a measurement

A `429` does not mean "this query was slow". It means the row was computed while the remote side was
refusing work, so its quality and latency describe the throttle, not the method. The harness
therefore treats a throttle as a **stop**, not a nuisance:

- the first `429` ends the run: every later request is refused before it is built, so a violation is
  counted once instead of being recommitted for the rest of the pass. The run writes scratch
  artifacts plus an `aborted` block (reason, queries completed and attempted), prints an explanation
  and exits with code **3** — never `0`. Counting violations while continuing to violate is exactly
  the behaviour this rule removes;
- each `429` is counted per arm and per capability (`embed` / `rerank`), and the bench does **not**
  retry it — a retry spends more of the budget that is just refused and hides the event;
- continuing is opt-in (`--continue-on-throttle`) for the rare deliberate case. A continued run is
  still not evidence: status `3`, scratch artifacts only, `throttling.continued: true`;
- the count is printed, written into the JSON artifacts under `throttling`, and shown as a
  `429 responses` row in the A/B table, so an unthrottled column of zeros is a statement too;
- the observed cost is written next to it, per arm and per capability, under `requests`, so the next
  run's plan can be checked against what the last one actually spent;
- a throttled run writes `results/scratch.*` and never overwrites the committed `latest.*` or `ab.*`
  evidence;
- `bench/aggregate_runs.py` refuses to fold a throttled run into a distribution. `--force` folds it in
  anyway and the warning stays in the output, so a forced average can never be mistaken for evidence.

## 3. What makes a run publishable

A number reaches a decision only when all of these hold:

1. **The full, unflagged recipe** — every arm, the default rerank depth, one corpus and one query set.
   Subsets, depth experiments and A/B runs write `ab.*` or `scratch.*` and leave the committed
   evidence alone.
2. **No `429` in the run, and exit code `0`.** Check `throttling.total` in the JSON, not the absence of
   visible failures; a run that exits `3` is throttled and never publishable.
3. **Repeated, not repeated until it looks good.** One run is a point estimate; the harness is not
   bit-for-bit reproducible because the ranking depends on a remote rerank call. Three runs become a
   median with a min–max spread, and the spread is reported with the median.
4. **The artifact is committed.** A claim nobody can re-read is a claim nobody can check.

## 4. First measurement (one run)

The first measurement of the embedding-endpoint A/B, recorded here as the sanitised record of the run.
The generated artifacts of that run are local output and are not published: they embed the configured
endpoints, ports and model ids, so they describe a machine rather than a result (see
[bench/.gitignore](../bench/.gitignore)). The arms are named by the role they played, not by what
served them.

| metric | local embeddings | remote embeddings |
| :--- | ---: | ---: |
| recall@1 | 0.640 | 0.613 |
| recall@5 | 0.787 | 0.820 |
| recall@10 | 0.867 | 0.887 |
| mrr@10 | 0.831 | 0.817 |
| ndcg@5 | 0.766 | 0.766 |
| ndcg@10 | 0.798 | 0.792 |
| latency p50 | 468.7 ms | 918.9 ms |
| latency p95 | 4172.9 ms | 11067.2 ms |

**Conditions.** 75 queries over a 70-document corpus, the same candidate pool and the same keyword
scores for both arms, one shared reranker held constant, and **one run**: both arms ran in the same
session, so the only intended difference between the columns is where the vectors came from.

**How to read it.**

- **Quality is a wash.** The arms trade wins: the local arm leads the top of the ranking (recall@1,
  mrr@10, ndcg@10) and the remote arm leads depth (recall@5, recall@10); ndcg@5 is identical. This
  harness has documented run-to-run variance on recall@1 of 0.627–0.653 across identical runs, which
  is wider than the recall@1 difference here, so a top-of-ranking win is **not established**. The
  deeper-recall gap (~0.02–0.03) is larger than that documented range, but it was not re-measured
  across repeats, so it stays an open question rather than a finding.
- **Latency is the unambiguous result.** Roughly half the p50 and a quarter of the p95 for the local
  arm — a gap far wider than any plausible run-to-run noise, and the property an interactive tool
  actually notices.
- **The remote column is "remote under a shared budget".** These same runs were spending the shared
  per-key request budget described in section 1, so contention and pacing sit inside the remote
  arm's latency. The magnitude is a property of that budget, not the endpoint's intrinsic latency,
  and it must be read that way.
- **One run is a point estimate.** The rules in section 3 apply: this is the first measurement, not a
  distribution. A three-run repetition is what would turn any of it into a spread.
- **What it supports.** Serving embeddings locally while the reranker stays remote is the direction
  these numbers favour. It does not move the module's defaults: a local endpoint is a machine's
  configuration, not a library's.

## 5. Second measurement: embedding throughput

A throughput measurement of the local embedding path, taken while establishing whether client-side
batching was worth changing here. It answered the question by removing it — batching is already handled
upstream — so the honest result is "no change warranted", and the numbers that showed it belong in a
record rather than in a note.

**Method.** Repeatable as stated, and no more precise than that: the same fixed set of documents each
time; the same local embedding endpoint; every call issued through the module's own provider rather than
a hand-rolled HTTP client; wall-clock taken around the whole call, not per document; words counted by
splitting the document text on whitespace; all figures rounded. Because each figure is rounded
independently, recomputing a words-per-second quotient from the tables gives small differences — the
quotient is a derived number, not a second observation.

**Steady state**, three shapes of the same endpoint:

| shape | documents | words | wall clock | words/s |
| :--- | ---: | ---: | ---: | ---: |
| many short documents | 38 | 17 509 | 16.3 s | ~1 075 |
| fewer documents | 19 | 7 951 | 7.1 s | ~1 117 |
| one long document | 1 | 1 635 | 1.5 s | ~1 084 |

Throughput is flat across document counts spanning 1 to 38 and document lengths spanning a short entry to
a 1 635-word document, which is what linearity in tokens looks like and is the reason those three shapes
were chosen.

**Grouping**, the same 38 documents and 17 509 words, three request shapes:

| shape | wall clock |
| :--- | ---: |
| one document per request | 19.0 s |
| one batch of all 38 | 17.0 s |
| sorted into batches of 8 | 16.1 s |

The 38-document row of the steady-state table and the single-batch row here are separate runs of the
same document set, which is why their wall clocks differ by under a second rather than agreeing.

**Withdrawn figure.** An earlier experiment over ten documents suggested a 2.25x penalty for not sorting
by length. It is withdrawn, not explained away: server-side caching carried between the two calls meant
the second call was answering from a warm cache, so the comparison measured the cache instead of the
ordering. The contaminated figure stays in this record on purpose — a record that deletes its own failed
measurement invites the next person to re-run it.

**What these numbers support, and nothing more.** On this stack, embedding cost is linear in tokens and
independent of how the inputs are grouped into requests. That is consistent with a serving stack that
already groups a batch by input length and restores caller order, so the padding penalty is already
handled upstream and no client-side batching change is warranted. It is a decision not to change code,
and it carries four limits:

- Each shape ran once. None of the gaps carries a spread, so the 0.9 s between the sorted shape and the
  single batch is not established, and the 2.9 s cost of one document per request is a direction rather
  than a measured penalty.
- The two batched shapes differ in batch size as well as in ordering, so the 0.9 s between them cannot
  be attributed to sorting alone.
- It says nothing about a stack that does **not** sort, where the batching rules are different ones.
- It measures this endpoint on this machine, with the documents this corpus happens to contain.

The external practice behind the mechanism — padding waste, and what a server that does not sort should
budget instead — is recorded in [research-notes.md section
6](research-notes.md#6-a-measured-surprise-batching-padding-and-what-was-already-fixed), which cites these
figures back to this section.

## 6. Reading the result

- Report the spread, not the best run. A difference inside the observed run-to-run range is noise,
  and saying so is part of the result.
- Keep the distinction between what was measured here and what a vendor documents: external practice
  lives in [research-notes.md](research-notes.md) and is labelled as documented, inferred or
  contested; measured numbers live in this page (section 4 for the embedding A/B, section 5 for
  embedding throughput) and in
  `bench/results/` and the repository README for the ablation.
- When a run cannot be made clean (the endpoint is busy, the checkpoint is missing), record the
  obstacle and the affected artifact instead of publishing a point estimate and a caveat in
  different files.
