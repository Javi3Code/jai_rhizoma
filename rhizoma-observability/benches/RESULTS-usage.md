# usage bench — observed numbers (own scenario, synthetic seed)

**Scope honesty:** every number below comes from a **synthetic seed ledger built for
this record**, never from real production usage. The seed is a deterministic
JSON Lines fixture (three epochs, fixed instants, fixed latencies) written by
the script quoted under *Reproduction*. It is an own scenario: a demonstration
that the harness reads the file the ledger wrote and reports exact,
reproducible percentiles — not a claim about any real workload.

## Reproduction

- Host: `Darwin MacStudio-de-javitxy.local 27.2.0 Darwin Kernel Version 27.2.0:
  Wed Oct 14 23:47:58 PDT 2026; root:xnu-13432.41.4~25/RELEASE_ARM64_T6050 arm64`
- Toolchain: `rustc 1.100.1 (20ddd0171 2026-11-25) (Homebrew)`
- Repository: `jai_rizhoma`, branch `feat/usage-telemetry`, base HEAD `1b77df3`
  with the uncommitted T4 changes of this task.
- Seed artifact: `/tmp/rhiz-usage-bench-seed.jsonl` (13 lines: 3 epoch lines +
  10 record lines; scratch, removed after the run — the fixture is identical
  to `rhizoma-cli/tests/usage_bench.rs::fixture_ledger` and
  `rhizoma-observability/tests/bench.rs::seeded_snapshot`).
- Seed contents (fixed data, no clock, no randomness):
  - epoch 0 `run-a` / `2.0.0` @ 1700000000000: 1 ingest + 4 ok queries with
    `fetch` latencies 10, 20, 30, 40, 50 ms and 1 abstaining query with no payload;
  - epoch 1 `run-b` / `2.1.0` @ 1700000100000: 1 ok query with `recall` 5 +
    `rerank` 15, 1 degraded query with `recall` 25, 1 error query whose payload
    is the malformed string `not json`, 1 payload-less system record;
  - epoch 2 `run-c` / `2.2.0` @ 1700000200000: opened, never recorded into.
- Commands run (isolated empty `HOME`, offline build):

  ```sh
  cargo build --offline -p rhizoma-cli --bin rhiz
  HOME=<empty-temp-dir> target/debug/rhiz usage bench \
    --ledger /tmp/rhiz-usage-bench-seed.jsonl --enabled
  HOME=<empty-temp-dir> target/debug/rhiz usage bench \
    --ledger /tmp/rhiz-usage-bench-seed.jsonl --enabled --compare 2.0.0 2.1.0
  HOME=<empty-temp-dir> target/debug/rhiz usage bench \
    --ledger /tmp/rhiz-usage-bench-seed.jsonl --enabled --compare 0 1
  ```

## Observed numbers

Percentiles are nearest-rank over the sorted samples (`p50` = sample at rank
`ceil(0.5·n)`, `p95` = rank `ceil(0.95·n)`, `max` = last sample).

### `usage bench` (no compare), exit 0

| epoch | version | records | payload_records | unparsed | kinds | outcomes | stage | samples | p50 | p95 | max |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 2.0.0 | 6 | 5 | 0 | ingest 1, query 5 | ok 5, abstain 1 | fetch | 5 | 30.0 | 50.0 | 50.0 |
| 1 | 2.1.0 | 4 | 3 | 1 | query 3, system 1 | ok 2, degraded 1, error 1 | recall | 2 | 5.0 | 25.0 | 25.0 |
| 1 | 2.1.0 | 4 | 3 | 1 | — | — | rerank | 1 | 15.0 | 15.0 | 15.0 |
| 2 | 2.2.0 | 0 | 0 | 0 | — | — | — | 0 | — | — | — |

Per-version rollups matched the per-epoch rows one-for-one (one epoch per
version): 2.0.0 → 6 records / fetch p50 30.0 p95 50.0 max 50.0; 2.1.0 →
4 records / recall p50 5.0 p95 25.0 max 25.0, rerank 15.0/15.0/15.0;
2.2.0 → 0 records, empty latency maps.

### `usage bench --compare 2.0.0 2.1.0`, exit 0

Delta is `after − before`:

- records: −2 (6 → 4); payload_records: −2 (5 → 3)
- counts_by_kind: ingest −1 (1 → 0), query −2 (5 → 3), system +1 (0 → 1)
- counts_by_outcome: ok −3 (5 → 2), abstain −1 (1 → 0), degraded +1 (0 → 1),
  error +1 (0 → 1)
- stage_latency_ms: `fetch` present only before (p50 30.0, p95 50.0, max 50.0),
  `recall`/`rerank` only after — every percentile delta is `null` because no
  side is invented across an absent stage.

### `usage bench --compare 0 1`, exit 0

Epoch-index sides resolved to the same groups; identical deltas to the version
comparison above (records −2, ok −3, …), with the before side carrying
`epoch: 0, run_id: run-a` and the after side `epoch: 1, run_id: run-b`.

## Determinism check

Running the same command twice over the same seed produced byte-identical
stdout (the harness reads no clock and uses no randomness); the library test
`ordering_is_deterministic_and_repeatable` pins this in `cargo test`.