# Local Neo4j support — opt-in `GraphPort` adapter

Repository: `rhizoma` (directory `jai_org_tools/rhizoma/`; renamed from `jai-context-retrieval` — directory rename pending)
Status: opt-in adapter shipped; default behaviour unchanged.
Evidence base: `design/neo4j-spike.md` (structural parity spike, 2026-12-15).

## What this is

`src/neo4j_port.py` exports `Neo4jGraphAdapter`, a `GraphPort` with
`name == "neo4j"`, plus `register_neo4j_adapter(uri=None, *, auth=None,
database=None, driver=None) -> Neo4jGraphAdapter` and
`NEO4J_URI_ENV = "RHIZOMA_NEO4J_URI"` (default `bolt://127.0.0.1:7687`; legacy `JAI_CTX_NEO4J_URI` still read).

It is **not** a dependency and **not** a default. `src/graph_ports.py` never
imports it; the default registry stays stdlib-only (`InMemoryGraphAdapter`,
`SqliteCTEAdapter`). The `neo4j` Python driver is imported lazily, on the first
query only. If the driver is missing, the first query raises
`GraphAdapterUnavailableError` with a `pip install 'neo4j>=5,<6'` hint.
Registration itself never connects to a server.

`dependencies = []` in `pyproject.toml` is unchanged: there is no declared
optional extra and no project-metadata change of any kind.

## Install

Install the driver yourself, manually — the project declares nothing:

```bash
pip install 'neo4j>=5,<6'
```

Run a local Neo4j server yourself. Example with a local Docker container,
loopback-only ports and an `NEO4J_AUTH` of your choice:

```bash
docker run -d --name jai-neo4j \
  -p 127.0.0.1:7687:7687 -p 127.0.0.1:7474:7474 \
  -e NEO4J_AUTH=neo4j/CHANGE_ME \
  neo4j:5
```

Keep the ports bound to `127.0.0.1`. Do not publish the password; the spike
ran with `NEO4J_AUTH=none` only because its ports stayed loopback-only inside a
disposable VM.

## Use

Set the env knob, register the adapter once at startup, then let the existing
resolution path find it:

```python
import os

from graph_ports import configured_graph_adapter
from neo4j_port import register_neo4j_adapter

os.environ["RHIZOMA_GRAPH_ADAPTER"] = "neo4j"          # or set it in the environment
register_neo4j_adapter(
    uri="bolt://127.0.0.1:7687",                        # or RHIZOMA_NEO4J_URI
    auth=("neo4j", "..."),                              # passed by the caller
)

adapter = configured_graph_adapter()                    # resolves "neo4j"
```

Notes:

- `register_neo4j_adapter()` does not connect; the driver is touched on the
  first query.
- Register once. The graph registry rejects a duplicate name with
  `ValueError` rather than shadowing an entry.
- `auth` is passed by the caller. The adapter never reads credentials from
  files and never prints them.
- `uri` falls back to `NEO4J_URI_ENV` (`RHIZOMA_NEO4J_URI`, legacy `JAI_CTX_NEO4J_URI`), default
  `bolt://127.0.0.1:7687`.

## Licence responsibility

This repository is MIT (`pyproject.toml:11`) and vendors no Neo4j code. The
licence position of the pieces you bring in is yours to evaluate:

| Piece | Licence | Source | Label |
| --- | --- | --- | --- |
| Python driver (`neo4j` on PyPI) | `Apache-2.0 AND Python-2.0`; licence files `LICENSE.APACHE2.txt`, `LICENSE.PYTHON.txt`, `NOTICE.txt` | PyPI JSON, `https://pypi.org/pypi/neo4j/json` (observed version 6.4.1) | `[documented]` |
| Neo4j server | GNU GPL v3 to all third parties, superseded by the terms of a commercial End User Software License if one has been executed | `https://raw.githubusercontent.com/neo4j/neo4j/dev/LICENSE.txt` (verbatim: "The software … is licensed under the GNU GENERAL PUBLIC LICENSE Version 3 to all third parties … However, if you have executed an End User Software License … the terms of the license in such Commercial Agreement will supersede the GNU GENERAL PUBLIC LICENSE Version 3.") | `[documented]` |

The "Community edition" label for that server licence is `[inferred]` from the
repository identity; the licence text itself does not say "Community edition".

**Choosing, installing, running and licensing the server is the user's
responsibility, not ours.** We ship an opt-in adapter and nothing else; no
server, no driver and no licence decision is part of this project.

## Behaviour and parity

The adapter answers the same `GraphPort` contract as the stdlib adapters
(`src/graph_ports.py`):

- **Closed relation vocabulary.** Only the seven `RELATION_KINDS` of
  `src/graph_ports.py:96-104` are valid: `mentions`, `about_person`,
  `in_project`, `precedes`, `supersedes`, `contradicts`,
  `consolidated_into`. Weights live in `[0.0, 1.0]`.
- **Undirected traversal.** `traverse` treats edges in both directions, as the
  stdlib adapters do.
- **Weight filter during traversal.** Edges below `min_weight` are filtered
  while walking, not after.
- **Bounded and cycle-safe.** `depth <= 0` or `budget <= 0` means "nothing";
  the result never exceeds `budget` nodes and never repeats a node.
- **Deterministic order.** Results are ordered by `(hop distance, encoded id)`,
  a fact of the data, never of insertion order.
- **No `shortestPath`.** The parity spike showed a `shortestPath`-based Cypher
  implementation produced 144/180 mismatches because it ignores the weight
  predicate when choosing the path; the parity-matching shape is a
  weight-filtered variable-length walk taking `min(length(p))` per node
  (`design/neo4j-spike.md`, "Porting notes"), and the adapter does not use
  `shortestPath`.

Structural parity was measured against a real local Neo4j (`neo4j:5.25`,
Docker): **0 mismatches over 480 cells** (300 + 180) across
`InMemoryGraphAdapter`, `SqliteCTEAdapter` and Neo4j Cypher, budget respected
in every cell (`design/neo4j-spike.md`).

## Limits

- **Synthetic data only.** The parity evidence is a synthetic Docker spike:
  480 cells, 0 mismatches. **No retrieval-quality delta was measured** — no
  recall/nDCG number exists for this adapter, and none is claimed here.
- **APOC absent.** The vanilla `neo4j:5.25` image has no APOC (`apoc.version`
  unknown, no `/plugins`), so any APOC-based path is untested.
- **No concurrency benchmark.** Concurrent-writer, contention and durability
  behaviour were not exercised.
- **Single-node local container.** The spike ran one container with auth
  disabled on loopback inside a disposable VM; nothing here documents
  clustered or production deployments.
- **The driver range is a constraint, not a declaration.** `pip install
  'neo4j>=5,<6'` is the tested range; the project declares no extra and will
  not install the driver for you.