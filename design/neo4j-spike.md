# Neo4j Docker spike — structural parity of multi-hop traversal against the stdlib adapters

Date: 2026-12-15
Repository: `jai-context-retrieval` (now `rhizoma`; directory rename pending)
Scope: the structural half of falsifier 1 in
`/Users/javitxy/workspaces/ai_suite/research/graph-memory-wiki-layers/conclusions.md`,
run with a real local Neo4j under Docker after explicit human authorization
(Docker + licence decision). Evidence note; the local copy lives in gitignored
`docs/`, this tracked copy is `design/neo4j-spike.md`.
No repo change, no dependency added, no commit.

## Objective

Answer the question "does Neo4j give us a capability the stdlib adapters lack"
with a REAL local run, and test the structural parity claim: a Cypher
variable-length traversal against a real Neo4j server must return the same
`traverse(start, depth, budget, min_weight)` results as `InMemoryGraphAdapter`
and `SqliteCTEAdapter` (our repo code, imported read-only).

This spike closes only the STRUCTURAL part of falsifier 1 in `conclusions.md`.
It does NOT measure the quality delta (recall/nDCG) on the 79-query corpus;
that half of falsifier 1 stays UNVERIFIED. No retrieval-quality number is
produced anywhere in this note.

## Environment

All facts below `[verified]` (parent-observed during the run):

- Host macOS → Lima VM `docker-host`, which was Stopped; started with
  `limactl start docker-host --tty=false`. Guest: Ubuntu 26.04.1 LTS, aarch64,
  4 CPU / 4 GiB. Docker Engine 29.10.1.
- Image `neo4j:5.25` was ALREADY present locally (no pull).
- Container `jai-neo4j-spike` run with:

  ```bash
  docker run -d --name jai-neo4j-spike \
    -p 127.0.0.1:17687:7687 -p 127.0.0.1:17474:7474 \
    -e NEO4J_AUTH=none \
    -e NEO4J_server_memory_heap_max__size=512m \
    -e NEO4J_server_memory_pagecache_size=512m \
    neo4j:5.25
  ```

- Kernel `5.25.1` **community** edition. Ready in ~10 s (verified with a
  `cypher-shell RETURN 1 AS ok` loop).
- Python driver `neo4j 5.28.8` installed in a THROWAWAY venv in TMPDIR — not a
  project dependency; `dependencies = []` in `pyproject.toml` untouched. The
  SPIKE script ran from TMPDIR, importing the repo adapters from `src/`
  read-only.
- Ports bound to `127.0.0.1` only, inside a disposable VM.

## Method

Build the same edges in three backends and compare `traverse(start, depth,
budget, min_weight)` across all three:

1. `InMemoryGraphAdapter` (repo code, `src/graph_ports.py`, imported read-only).
2. `SqliteCTEAdapter` (repo code, same import).
3. A Cypher traversal on the real Neo4j server.

Two graphs:

- **small_6_edges**: a 6-edge graph.
- **synthetic_1500_nodes_4000_edges**: seeded synthetic graph (seed 20261215,
  1500 nodes, 4000 edges, 7 closed relation kinds, weights from
  {0.2, 0.4, 0.5, 0.6, 0.8, 0.9, 1.0}).

Cypher query used (depth interpolated because Cypher requires a literal bound):

```cypher
MATCH p = (s:Node {id: $start})-[rels*1..DEPTH]-(n:Node)
WHERE n <> s AND all(r IN rels WHERE coalesce(r.weight, 0.0) >= $min_weight)
WITH n, min(length(p)) AS hop
RETURN n.id AS id, hop
ORDER BY hop, n.id
LIMIT $budget
```

## Checks

Observed results `[verified]` (parent-observed):

### small_6_edges

- edges 6, load_seconds 0.1299
- cells 300 (5 starts × depths 1,2,3 × budgets 1,3,5,10 × min_weights 0.0,0.4,0.5,0.7,0.9)
- mismatches 0, budget_violations 0
- neo4j_traverse_seconds_total 0.936, sqlite_traverse_seconds_total 0.032
- exit 0

### synthetic_1500_nodes_4000_edges

- edges 4000, load_seconds 0.1632
- cells 180 (10 starts × depths 1,2 × budgets 1,5,10 × min_weights 0.0,0.5,0.8)
- mismatches 0, budget_violations 0
- neo4j_traverse_seconds_total 0.414, sqlite_traverse_seconds_total 0.657
- exit 0

### Aggregate

- TOTAL_MISMATCHES 0, script exit 0.
- APOC check: `RETURN apoc.version()` → `Unknown function 'apoc.version'`;
  `/plugins` does not exist in the vanilla image. The NAMS-documented export
  (`apoc.export.cypher.all`) could NOT be tested here — an honest limit of the
  vanilla image, not a failure of the product.
- Graph after run: 1495 nodes / 4000 rels (synthetic graph).
  Nodes 1495 of 1500 sampled ids: 5 ids never appeared in an accepted edge;
  `MERGE (a:Node {id: row.s})` creates only endpoints `[verified]` — re-running
  the same seed (20261215) offline reproduces 4000 edges whose unique endpoints
  are exactly 1495.

## Verdict

**Structural parity: PASS.** 0 mismatches over 480 cells (300 + 180) across
three backends (`InMemoryGraphAdapter`, `SqliteCTEAdapter`, Neo4j Cypher),
budget respected in every cell, script exit 0.

The structural timings are the spike's own measurements on this host and are
NOT a retrieval-quality number: sqlite was faster on the small graph
(0.032 s vs 0.936 s total traverse), Neo4j faster on the dense synthetic one at
depth 1–2 (0.414 s vs 0.657 s). Neither ordering is a quality claim.

## Porting notes

Real findings from the run `[verified]`:

1. **`shortestPath` breaks parity.** A `shortestPath`-based Cypher
   implementation produced 144/180 mismatches because `shortestPath` ignores
   the weight predicate when choosing the path (it picks the fewest-hop path
   and only then filters), whereas our adapters filter edges DURING
   traversal. A weight-filtered variable-length `MATCH p = ...` with
   `min(length(p))` reproduces parity.
2. **`toString(id)` breaks the encoded-id ordering.** Cypher
   `ORDER BY hop, toString(id)` broke the repo's numeric encoded-id ordering
   (e.g. `"1242" < "345"` lexicographically); `ORDER BY hop, n.id` (numeric)
   matches `_encode_id` for ints.
3. **Schema constraints need their own transaction.** A schema constraint
   cannot be created in the same transaction after a write
   (`Neo.ClientError.Transaction.ForbiddenDueToTransactionType`); it runs in
   its own autocommit statement.

## Limits

- **Synthetic data only.** No LLM, no semantic arm, no rerank, and NO quality
  delta measured. Falsifier 1's quality half stays UNVERIFIED.
- **APOC/export untested.** The vanilla `neo4j:5.25` image has no APOC
  (`apoc.version` unknown; no `/plugins`), so the NAMS-documented export path
  was not exercised.
- **Single-node local container with auth disabled on loopback.**
  `NEO4J_AUTH=none` is acceptable only because the ports stayed bound to
  `127.0.0.1` inside a disposable VM.
- **No concurrency.** No concurrent-writer, contention or durability behaviour
  was exercised.
- **Adoption still blocked.** The `dependencies = []` gate (the `neo4j` driver
  + server) is unchanged, and the verdict `hybrid` stands.

Licence note: Neo4j Community Edition is GPLv3 `[documented,
https://neo4j.com/legal-terms/]`. The spike ran locally for internal
non-production evaluation, matching the documented developer-offering terms.
Also corrects an earlier overstatement: the AGENTS.md single-server invariant
is about omlx MODEL servers, not data servers — a Neo4j container does not
violate it literally `[inferred, reading of AGENTS.md]`; adoption is still
blocked by the dependency gate and by the zero-dependency charter.

## Cleanup

- Container stopped and removed: `docker rm -f jai-neo4j-spike`.
- Temp venv and script directory deleted.
- No repo change; `dependencies = []` untouched; nothing committed.
- Lima VM `docker-host` was left RUNNING (it was stopped before the spike;
  start/stop command: `limactl start|stop docker-host`).