# Memory architecture: pluggable layered memory + wiki form

Detailed design for a layered, pluggable memory stack with a Karpathy × Obsidian
wiki form, digest/capture consolidation, and research cards as first-class
memory records. Audience: the implementation writers of `odd/tasks/graph-mem-wiki-layers.md`
(T4–T6) and future adapters. Every name below is either verified in source
(`path:line`) or was **new** in this design; the three modules it introduces all
shipped (see *Shipped since this design*).

**Rhizoma rebrand note:** the product was renamed from JAI Context Retrieval after this design was
written; module paths below are the current ones (`src/rhizoma_core.py`, `src/rhizoma.py`,
`src/rhizoma_cli.py`; the legacy imports `smart_retrieval`, `jai_context_retrieval`, `jai_cli` stay
as re-export shims), env names are the `RHIZOMA_*` head with the legacy chain `JAI_CTX_*` > `NAN_*`,
and the derived state dir `~/.engram/smart-retrieval/` is unchanged on purpose.

## Decision

**Do not adopt Neo4j — as a dependency or as a service.** It fails the
zero-dependency / no-service gate: `pyproject.toml:20` keeps `dependencies = []`,
and `src/memory_graph.py` + `src/contradiction.py` already provide bitemporal
graph parity with stdlib `sqlite3` (relations with validity windows, one
budgeted expansion hop, contradiction verdicts that close old windows). The
`GraphPort` slot is open and now carries an opt-in adapter: `src/neo4j_port.py`
ships a Neo4j `GraphPort` adapter that is never imported or registered by
default; see *Graph port and the Neo4j gate* for the exact reopen condition.

Build the named ideas behind pluggable ports instead:

| Idea | Source of the idea | Where it lands |
| --- | --- | --- |
| Layered memory (L1/L2/RAM/GPU/disk) | hardware cache hierarchy; brain symbolism | `src/memory_stack.py` |
| Wiki form (raw / wiki / schema, `ingest`/`query`/`lint`, `index.md`, `log.md`) | Karpathy `llm-wiki` gist × Obsidian links/backlinks | `src/wiki_form.py` |
| Digest / capture (sleep-like consolidation, append-only deltas) | Letta sleeptime, MemGPT paging, LCM, ACE grow-and-refine | `src/wiki_form.py` (`capture`/`digest`) |
| Graph traversal port | `src/memory_graph.py` parity; SQLite recursive CTEs | `src/graph_ports.py` |
| Research cards in memory | this workspace's evidence rule | `src/wiki_form.py` record schema |

Composition over inheritance, zero coupling, pluggable: ports are
`typing.Protocol`s, adapters are plain objects registered by name via
`register_*`/`resolve_*` registries following `src/candidate_store.py:136,467,474`.
The shipped default modules and the default graph registry stay stdlib-only:
no default-path code imports, references, or assumes gentle-engram, Neo4j,
Letta, or any other memory system. An opt-in adapter may reference such a
system (`src/neo4j_port.py` references Neo4j) but imports its driver lazily,
is never registered by default, and `dependencies = []` stays. Only the
env-reading entry points take an injectable
`env: Mapping` (`configured_adapters`/`stack_from_env`
`src/memory_stack.py:993,1164`, `configured_graph_adapter`
`src/graph_ports.py:822`, `resolve_candidate_name`/`resolve_candidate_source`
`src/candidate_store.py:521,546`, `resolve_provider_name`/
`resolve_provider_config` `src/provider_config.py:407,307`,
`resolve_memory_graph_path(env, ...)` `src/memory_graph.py:261`); the
name-typed resolvers take **no** env (see *Composition rules* item 3).
New feature is inert by default. `dependencies = []` unchanged.
Keyword fallback still works with no API key.

**Parent finding (L7, `odd/tasks/graph-mem-wiki-layers.md`): the decoupling
mechanism already exists.** `candidate_store.py:136,467,474` (structural
`CandidateStore` Protocol + registry), `rhizoma_core.py:181-199` (injection
slots), `rhizoma.py:681-690` (facade injection with `env`), and
`pyproject.toml:20` already decouple the system. The `candidate_store.py:136-141`
docstring says an external adapter satisfies the port "by having these members,
not by importing a base class". Therefore the new ports below add **canonical
vocabulary and new capabilities** (layer stack, digest/capture, wiki form,
multi-hop traversal) — not decoupling. Writers must not present them as a
decoupling mechanism, and must not add a port-selection key to the shared
settings bridge (`tools/settings/settings_bridge.py:46-77`).

## Constraints and non-goals

Constraints (inherited, non-negotiable):

1. `dependencies = []` in `pyproject.toml:20` stays empty. Stdlib only.
2. Keyword fallback works with no API key and no network.
3. No result key is added, renamed or dropped in the existing pipeline
   (`src/memory_graph.py` header, §5.8 rule; `ContextRetrieval` delegates and
   changes nothing, `src/rhizoma.py:1-60`).
4. A layer never raises into a query (§5.9 rule, `src/memory_graph.py` header).
5. A search never writes state; writes belong to the explicit curation step
   (`MemoryGraph.add` docstring, `src/memory_graph.py:427`).
6. New features are inert by default: unset env changes nothing
   (`SmartRetrieval(relationships=None)` pattern, `src/rhizoma_core.py:192`).
7. No quality claim without a measured number; no third-party benchmark is ever
   our measurement.

Non-goals:

- No graph database, no `networkx`, no embeddings, no model in the new modules.
- No inference of relations: relations are recorded, never inferred here
  (`src/memory_graph.py` "deliberate limits").
- No change to the existing retrieval pipeline, its result contract, or
  `engram.db` (never opened for writing by this design).
- No settings-bridge keys (see *Configuration* for the recorded risk).
- No adoption of, or code coupling to, any external memory system.

## Ports and adapters

All three modules (`src/memory_stack.py`, `src/wiki_form.py`,
`src/graph_ports.py`) ship and are listed in `pyproject.toml` `py-modules`. The
Protocol style is the shipped one: `@runtime_checkable`, structural, data
members checked per instance (`src/candidate_store.py:136`).

### `src/memory_stack.py`

```python
# Shipped contract — every line below is src/memory_stack.py as shipped.

@dataclass(frozen=True)
class Observation:                                    # src/memory_stack.py:100
    id: str
    title: str
    content: str
    source: str = ""
    tags: Tuple[str, ...] = ()                        # normalized to a tuple in __post_init__
    valid_from: Optional[str] = None
    salience: float = 0.0                             # validated in [0.0, 1.0], loud ValueError
    valence: float = 0.0                              # validated in [-1.0, 1.0], loud ValueError

@runtime_checkable
class MemoryPort(Protocol):                           # src/memory_stack.py:259
    """Structural on purpose: an adapter satisfies it by having these
    members, never by inheriting from anything in this module."""
    @property
    def name(self) -> str: ...                        # advisory for diagnostics
    def read(self, key: str) -> Tuple[Observation, ...]: ...
    def write(self, items: Iterable[Observation]) -> int: ...

LAYER_ORDER: Tuple[str, ...] = ("l1", "l2", "ram", "gpu", "disk")   # src/memory_stack.py:182

FUNCTIONAL_LEVELS: Tuple[str, ...] = (                # src/memory_stack.py:188
    "working", "short_term", "long_term", "knowledge", "episodic", "relational",
)
# The L0-L5 functional adapters (src/memory_stack.py:280-930): they name the
# shipped adapters, are never a MemoryStack composition, and stay disjoint
# from LAYER_ORDER; MemoryStack composes LAYER_ORDER names only.

@dataclass(frozen=True)
class LayerSpec:                                      # src/memory_stack.py:172
    name: str                 # one of LAYER_ORDER
    residence: str            # where the data lives
    volatility: str           # "volatile: ..." | "durable: ..." (descriptive)
    brain_analogy: str        # always prefixed "METAPHOR ONLY:" — a labelled
                              # metaphor for orientation, never a biological claim
    cost_hint: str            # descriptive cost hint per layer

LAYERS: Mapping[str, LayerSpec]                       # src/memory_stack.py:197
# exactly one spec per LAYER_ORDER name (read-only MappingProxyType)

ADAPTERS: Dict[str, MemoryPort] = {}                  # src/memory_stack.py:933 — empty by default

def register_adapter(name: str, adapter: MemoryPort) -> None: ...   # src/memory_stack.py:966
def resolve_adapter(name: str) -> MemoryPort: ...                    # src/memory_stack.py:982
def configured_adapters(env: Optional[Mapping[str, str]] = None) -> Tuple[str, ...]: ...
                                                              # src/memory_stack.py:993

class MemoryStack:                                    # src/memory_stack.py:1032
    def __init__(self, adapters: Optional[Mapping[str, MemoryPort]] = None): ...
    def read(self, layer: str, key: str) -> Tuple[Observation, ...]: ...
    def write(self, layer: str, items: Iterable[Observation]) -> int: ...
    def promote(self, src: str, dst: str,
                items: Iterable[Union[Observation, str]]) -> int: ...
    def evict(self, layer: str, keys: Iterable[str]) -> int: ...
    def consolidate(self, dst: str, key: str,
                    sources: Optional[Iterable[str]] = None) -> int: ...

def stack_from_env(env: Optional[Mapping[str, str]] = None) -> MemoryStack: ...
# src/memory_stack.py:1164 — module-level function, not a MemoryStack method
```

Registry semantics (`src/memory_stack.py:933-990`): every name normalizes to
lowercase (trim + lower, `_normalize_name` `src/memory_stack.py:936`; a
non-string or blank name raises a loud `ValueError`). `register_adapter` takes
a built adapter **instance**, not a factory, and has no `replace` parameter: it
structurally validates the adapter (callable `read`/`write`, non-empty `name` —
`_validate_adapter` `src/memory_stack.py:948`), then refuses a duplicate name
outright ("refusing to shadow it", `src/memory_stack.py:975-978`). Every
refusal happens before any mutation, so a rejected registration leaves
`ADAPTERS` and every adapter exactly as they were. This is a deliberate
divergence from the candidate-store registry (`register_candidate_source`,
`src/candidate_store.py:474`: factories under `Dict[str, Callable]`,
`replace=True` the explicit override): memory adapters are registered as
finished objects and shadowing is never possible. `resolve_adapter(name)`
requires the explicit name — no `environ`, no `**kwargs` — and raises a loud
`ValueError` listing the registered adapters on a miss
(`src/memory_stack.py:982-990`): a typo must not look like a working
configuration. `configured_adapters(env)` (`src/memory_stack.py:993-1029`) reads
`RHIZOMA_MEMORY_LAYERS` (`src/memory_stack.py:95`), then the legacy
`JAI_CTX_MEMORY_LAYERS` (`src/memory_stack.py:96`); blank, `off`, `-` or
whitespace-only yields an empty tuple — the stack is inert; otherwise the value
splits on commas, each token is stripped and lowercased, empty tokens are
skipped, duplicates keep their first occurrence, and a token outside
`LAYER_ORDER` raises a loud `ValueError`. It returns layer **names**, not
adapters.

Composition (`src/memory_stack.py:1032-1055`): `MemoryStack` composes only
`LAYER_ORDER` names. The constructor normalizes each key, refuses a key outside
`LAYER_ORDER` and a layer composed twice, and structurally validates each
adapter, all before the stack holds anything; an empty stack refuses every
operation before touching anything (`_require`, `src/memory_stack.py:1070-1078`).
`promote(src, dst, items)` moves items (Observations as-is, other items read as
keys from `src`) into `dst` in input order and returns its write count;
`evict(layer, keys)` requires a callable `evict(keys)` on the adapter or raises
`MemoryStackError` (`src/memory_stack.py:254`); `consolidate(dst, key,
sources=None)` reads `key` from the source layers (composition order, or the
explicit order given), merges deduplicating by `id` with the first occurrence
winning, and returns `dst`'s write count. `stack_from_env(env)`
(`src/memory_stack.py:1164-1181`) is module-level: with no configured layers it
resolves no adapter and returns an empty stack; a configured layer with no
registered adapter raises a loud `ValueError` naming the missing layer, leaving
every registered adapter untouched. Importing the module registers nothing —
`ADAPTERS` starts empty — so the stack is inert until a host explicitly calls
`register_adapter`.

### `src/wiki_form.py`

```python
@dataclass(frozen=True)
class WikiNote:
    slug: str
    title: str
    content: str
    sources: Tuple[str, ...] = ()

@dataclass(frozen=True)
class ContextDelta:
    slug: str
    items: Tuple[str, ...]
    reason: str

@dataclass(frozen=True)
class LintReport:
    contradictions: Tuple[...]  # pairs flagged by contradiction.decide
    stale: Tuple[...]           # claims under an in-force invalidation
    orphans: Tuple[...]         # pages with no inbound and no outbound link
    # counts are data, never exceptions

def extract_wikilinks(text: str) -> Tuple[str, ...]: ...
def emit_wikilink(slug: str) -> str: ...
def derive_backlinks(notes: Iterable[WikiNote]) -> Dict[str, Tuple[str, ...]]: ...
def lint(notes: Iterable[WikiNote]) -> LintReport: ...
def capture(note: WikiNote, existing: Sequence[WikiNote]) -> Optional[ContextDelta]: ...
def apply_deltas(deltas: Sequence[ContextDelta], wiki_dir: Path) -> int: ...
def digest(notes: Sequence[WikiNote]) -> Sequence[ContextDelta]: ...
def index_md(notes: Iterable[WikiNote]) -> str: ...
def log_md(entries: Iterable[str]) -> str: ...
```

`extract_wikilinks` reuses the shipped link regex shape
(`_LINK_RE = re.compile(r"\[\[([^\[\]]{1,200})\]\]")`,
`src/rhizoma.py:217`) and the deterministic tokeniser rules of
`derive_links` (`src/rhizoma.py:529`); it does not re-derive them
differently.

### `src/graph_ports.py`

```python
# Shipped contract — every line below is src/graph_ports.py as shipped.

DEFAULT_WEIGHT = 0.5                               # src/graph_ports.py:108
DEFAULT_MIN_WEIGHT = 0.5                           # src/graph_ports.py:109

@dataclass(frozen=True)
class GraphEdge:                                   # src/graph_ports.py:131
    src_id: Any
    dst_id: Any
    kind: str
    weight: float = DEFAULT_WEIGHT

@runtime_checkable
class GraphPort(Protocol):                          # src/graph_ports.py:145
    """Structural on purpose: an adapter satisfies it by having these
    members, never by importing a base class."""
    @property
    def name(self) -> str: ...
    def neighbours(self, node: Any, *,
                   min_weight: float = DEFAULT_MIN_WEIGHT) -> Tuple[GraphEdge, ...]: ...
    def traverse(self, start: Any, *, depth: int, budget: int,
                 min_weight: float = DEFAULT_MIN_WEIGHT) -> Tuple[Any, ...]: ...
    # cycle-safe bounded breadth-first walk; never returns the start node

GRAPH_ADAPTERS: Dict[str, GraphPort] = {            # src/graph_ports.py:776
    "memory": InMemoryGraphAdapter(),               # empty in-memory graph
    "sqlite": SqliteCTEAdapter(),                   # empty in-memory adjacency
}
# ready instances, not factories; both shipped adapters start empty and inert

def register_graph_adapter(name: str, adapter: Any) -> None: ...
# src/graph_ports.py:782 — an instance, never a factory and never a class;
# structural checks (non-empty name, callable neighbours/traverse), then a
# duplicate name raises outright (:787-791): no replace, no shadowing

def resolve_graph_adapter(name: str) -> GraphPort: ...
# src/graph_ports.py:809 — explicit name only, no env, no **kwargs; a miss
# raises a loud ValueError listing the known adapters (:814-818)

def configured_graph_adapter(env: Optional[Mapping[str, str]] = None) -> Optional[GraphPort]: ...
# src/graph_ports.py:822 — reads RHIZOMA_GRAPH_ADAPTER (:111), then the legacy
# JAI_CTX_GRAPH_ADAPTER; unset/blank/off/- → None; unknown name raises

def adapt_relations(relations_source: Any) -> RelationsGraphAdapter: ...
# src/graph_ports.py:756 — wraps a duck-typed relations(fact_id, ...) source
# into RelationsGraphAdapter (:672), a GraphPort
```

Shipped adapters:

- `InMemoryGraphAdapter` — dict-backed, for tests and caller pools; mirrors
  `InMemoryCandidateStore`'s role (`src/candidate_store.py`).
- `SqliteCTEAdapter` — stdlib `sqlite3` with a recursive CTE
  (`https://sqlite.org/lang_with.html`) for cycle-safe multi-hop traversal,
  budgeted by explicit `depth`/`budget` parameters and a `min_weight`
  threshold (`DEFAULT_MIN_WEIGHT = 0.5`, `src/graph_ports.py:109`). Its
  adjacency table is its own `graph_edges(src_id, dst_id, kind, weight)`
  (`src/graph_ports.py:361`): in-memory by default, and `read_only=True` never
  creates the file; `src/memory_graph.py`'s `relations` table is neither read
  nor written by this module.
- `adapt_relations(relations_source)` (`src/graph_ports.py:756`) — wraps any
  duck-typed source exposing a callable `relations(fact_id, ...)` (or the
  callable itself) into a `RelationsGraphAdapter` (`src/graph_ports.py:672`),
  a `GraphPort`: rows are oriented outward, filtered by `min_weight`,
  deduplicated and ordered; traversal reuses the shared bounded breadth-first
  walk. No class is imported or assumed.

`graph_ports.py` imports stdlib only (`inspect`, `os`, `sqlite3`,
`dataclasses`, `pathlib`, `typing` — `src/graph_ports.py:62-69`); no
`Relation` type is imported from `memory_graph`, and edges are the local
`GraphEdge` (`src/graph_ports.py:131`). An
opt-in Neo4j adapter ships in `src/neo4j_port.py`: it imports the `neo4j`
driver lazily (only inside its connect helper, never at module import), is
never imported or registered by default, and registers itself only through the
explicit `register_neo4j_adapter()` call. The default registry stays stdlib-only
and `dependencies = []` unchanged — the same isolation pattern as
`OPTIONAL_VECTOR_MODULES` in `src/candidate_store.py` (FAISS/HNSWlib/pgvector/
Qdrant/Chroma adapters live in their own factories, never in this repo's import
graph).

## Layer map

Mirror of the L1 cache / L2 cache / RAM / GPU / disk hierarchy. The brain
column is an explicit `[inferred]` metaphor for orientation, not a biological
claim. The shipped `LayerSpec.brain_analogy` strings carry that labelling as a
**prefix**, not a suffix: every one starts with `"METAPHOR ONLY:"` and ends
with "not a biological claim" (`src/memory_stack.py:197-251`, e.g. `:204`,
`:214`, `:224`, `:235`, `:245`). The shipped specs' own descriptors and
analogies differ from this table in places (`l2` = working memory, `ram` =
hippocampal consolidation, `gpu` = fast parallel activation): this table stays
the design mapping, the shipped `LAYERS` specs are the operational contract.

| Layer | Residence | Volatility | Cost | Allowed knowledge | Brain analogy `[inferred]` |
| --- | --- | --- | --- | --- | --- |
| `l1` working set | in-process, per query | per query, discarded at end | free | query text, direct candidates, expansion budget; nothing about paths, providers or disk | sensory / working memory |
| `l2` candidate cache | JSON snapshot + JSONL journal (`src/stores.py:115`, journal/compaction `:238-371`; `src/candidate_store.py`) | durable, content-addressed | one atomic write per miss | provider-fingerprint keys and answers only; no query semantics | short-term buffer awaiting consolidation |
| `ram` fusion / gating | in-process (`src/fusion.py:14`, `src/gating.py:475`) | per query | free | scores, plans, router features only | attention / decision |
| `gpu` optional provider | external provider process (`src/providers.py:138`, `src/provider_config.py:176,377`) | per call | metered | text and vectors only | optional dedicated compute |
| `disk` durable | `src/memory_graph.py` sqlite sidecar, `src/stores.py:411,603` caches, Markdown wiki under `RHIZOMA_WIKI_DIR` | durable | file writes | durable records, relations, provenance, deltas | neocortical long-term store |

Existing modules already occupy these layers; the stack names them, it does not
replace them. `EmbeddingStore`/`RerankStore` (`src/stores.py:411,603`) are the
shipped `l2`/`disk` adapters; `WeightedFusion`/`RRFFusion` (`src/fusion.py`)
and `AdaptiveRouter` (`src/gating.py:475`) are the `ram` layer; `Provider`
(`src/providers.py:138`) is the `gpu` slot.

### promote / evict / consolidate

Shipped (`verified`, `src/memory_stack.py`): `MemoryStack.promote(src, dst,
items) -> int` (`:1090`) moves items from *src* into *dst* preserving input
order — an `Observation` item is written as-is, any other item is read from
*src* as a key — both layers validated before the first read, and the
destination's own write count is returned (the source is never emptied by the
call). `evict(layer, keys) -> int` (`:1114`) asks the adapter at *layer* to
drop *keys* and returns its count; an adapter without a callable `evict(keys)`
raises `MemoryStackError` (`:254`). `consolidate(dst, key, sources=None) ->
int` (`:1125`) reads *key* from the source layers (every composed layer except
*dst* in composition order, or the explicit *sources* validated in full before
the first read), merges deduplicating by `id` with the first occurrence
winning, and returns *dst*'s write count; with no source layers it returns `0`
without touching an adapter.

Intended design beyond the shipped methods (kept as design, not shipped in
`MemoryStack`): `promote`'s crash-safety ordering — the target write confirmed
first, the `_compact` argument (`src/stores.py:353-369`): snapshot replaced
atomically while the journal is still whole; a crash between the two leaves a
replayable state, never a loss. `l1` being always evicted at query end, and
`l2` eviction folding journal lines via the shipped `maybe_compact` threshold
(`src/stores.py:328-347`), are host-side policies the shipped `evict`
delegates to the adapter; no shipped stack method enforces them.
`consolidate` emitting `ContextDelta`s (append-only, see *Digest / capture*)
is the digest design; the shipped method merges `Observation`s, never
`ContextDelta`s. Consolidation never rewrites an existing record and never
runs inside a query.

### What each layer is allowed to know

A layer may know the **name** of a port, never its implementation. Knowledge
flows upward through ports only: `l1` never imports `disk` modules; the `ram`
layer never reads a cache file; the `gpu` layer never sees relation rows. The
enforcement is structural (no imports between layer modules) plus the test in
*Test strategy*.

## Digest / capture

Sleep-like consolidation, inspired by Letta `enable_sleeptime`/`sleeptime_agent`
`[verified]` (parent web evidence, L5), MemGPT paging (`arxiv.org/abs/2310.08560`
`[documented]`), LCM hierarchical summaries (registry `lcm-lossless-context:56`,
LINK not duplicate) and ACE grow-and-refine (registry `deterministic-context-deltas:160`,
LINK not duplicate). The port surface is the pure-function set in
`src/wiki_form.py`: `capture` → `digest` → `apply_deltas`.

Observable invariants (each one testable):

1. **Append-only.** `apply_deltas` only appends new lines/rows; it never edits
   or deletes an existing record. Same discipline as the cache journal
   (`src/stores.py:300-325`: serialize before open, one truncated line at worst,
   dropped on load) and `contradiction.save_invalidations` (append, never
   delete; `src/contradiction.py:599`).
2. **Deterministic.** Same input notes and same order → byte-identical output.
   Ordering follows the shipped total-order rule (`(-weight, kind, src_id,
   dst_id)`, `src/memory_graph.py:_order_key`); deltas are sorted by
   `(slug, reason)`.
3. **Idempotent.** Re-running `digest` + `apply_deltas` on unchanged input
   writes **zero bytes**, exactly like `ingest_note`'s `(title, content_hash)`
   idempotence (`src/rhizoma.py:917` docstring) and the
   content-hash links sidecar (`src/rhizoma.py:1-60`).
4. **Linted.** `lint` reports three classes, as data in `LintReport`:
   - *contradictions*: pairs whose `contradiction.decide` verdict is
     `contradiction` or `temporal_change` (`src/contradiction.py:412`);
   - *stale claims*: notes under an in-force invalidation
     (`contradiction._in_force`, `src/contradiction.py:621`);
   - *orphan pages*: pages with no inbound and no outbound `[[wikilink]]`
     (the `karpathy-llm-wiki` lint op `[documented]`).
5. **Never in a query path.** Digest is an explicit curation step, mirroring
   the rule that `MemoryGraph.add` is the curation step's verb and a search
   only reads (`src/memory_graph.py:427`).

## Wiki form and interchange

Three layers, per the Karpathy gist `[verified]` (L5):

| Layer | Content | Mutability |
| --- | --- | --- |
| raw sources | ingested material, verbatim | immutable |
| LLM-owned wiki | Markdown pages, one per slug | append-only via deltas |
| schema doc | the rules the wiki obeys (this file's invariants) | versioned |

Ops: `ingest` (raw → wiki note), `query` (answers are filed back into the wiki
as new notes, never as edits), `lint` (the `LintReport` above). Catalog is
`index.md` (regenerated from notes, deterministic order); `log.md` is
append-only, one line per delta.

`[[wikilinks]]` + backlinks are the **neutral interchange format**: any other
memory system can coexist by emitting or consuming Markdown with wikilinks,
with no import of, or coupling to, this module. Backlink derivation is the
deterministic scan already shipped in `derive_links`
(`src/rhizoma.py:529`); the wiki sidecars (provenance ledger,
links, invalidations) live at `src/rhizoma.py:289-311` and
are **not changed** — `src/wiki_form.py` reads the same note rows and writes
beside them under the resolved wiki directory.

The wiki directory is `resolve_wiki_dir(env)` (`src/wiki_form.py:510`):
`WIKI_DIR_ENV = "RHIZOMA_WIKI_DIR"` (`src/wiki_form.py:125`), and unset or blank
falls back to `~/.jai-context/wiki` (`DEFAULT_WIKI_DIR`, `src/wiki_form.py:127`)
`[verified]`. Writes happen only through the explicit helpers
`write_index(wiki_dir: Path, notes)` (`src/wiki_form.py:529`) and
`append_log(wiki_dir: Path, entry)` (`src/wiki_form.py:539`); read-only and lint
calls never write `[verified]`.

File layout under the resolved wiki directory:

```text
<RHIZOMA_WIKI_DIR>/
  index.md          # catalog, regenerated deterministically
  log.md            # append-only delta log
  <slug>.md         # one page per WikiNote
```

Interop with the shipped facade: a `WikiNote` maps to a wiki row by slug ↔
`(title, content_hash)`; conversion is a pure function in `wiki_form.py`, and
the existing `ContextRetrieval` pipeline (`src/rhizoma.py:642`)
is untouched.

## Research in memory

Research cards are first-class memory records — a `WikiNote` whose `sources`
carry the evidence and whose front-matter carries the evidence-rule fields:

| Field | Values | Rule |
| --- | --- | --- |
| `label` | `documented` \| `verified` \| `inferred` | every fact carries one |
| `required_*` | judged-scenario fields | a card must satisfy its scenario to be cited |
| `forbidden_*` | judged-scenario fields | a card is rejected if it violates these |

The `required_*`/`forbidden_*` judged-scenario schema comes from registry
`judged-scenario-schema:158` (LINK not duplicate; origin `memorygraph-xbrxr03`
and `memoryagentbench`). Hard rules, inherited from the workspace evidence
rule:

- No third-party benchmark is ever our measurement. A benchmark we did not run
  is a claim, labelled `documented`, never `verified`.
- No quality claim without a measured number. A card asserting a quality gain
  without a local measurement is a lint failure (*stale/unsupported*), not a
  note.
- Contradicting evidence opens an open question (a `ContextDelta` with reason
  `contradiction`), it is never averaged away.

Cards relate to other memories through the closed `ENTITY_KINDS` vocabulary
(`concept`, `fact`, `decision`; `src/memory_graph.py:ENTITY_KINDS`) — no new
edge names are introduced for research.

## Graph port and the Neo4j gate

**Verdict (parent-owned, L6): Neo4j is not adopted** — not as a dependency, not
as a service. Grounds:

- Zero-dependency / no-service gate: a graph DB means server + driver + Cypher
  + APOC; Community edition is GPLv3 (`https://neo4j.com/legal-terms/`
  `[documented]`).
- Parity: `src/memory_graph.py` (bitemporal `relations` with `valid_from`/
  `invalid_at`, `:218,335,556`) + `src/contradiction.py` (bi-temporal
  invalidation, verdicts close old windows, `src/contradiction.py:1-70`) already
  cover what the research case needed a graph DB for. The research case
  `context-retrieval-frontier-dorks` eliminated Graphiti/Zep on Neo4j on the
  same gate (`conclusions.md:45`, L4).
- The MCP reference memory server
  (`https://github.com/modelcontextprotocol/servers/tree/main/src/memory`
  `[documented]`) is a flat-file reference, not an adoption target.

`GraphPort` (`src/graph_ports.py`) is the open slot. **Reopen condition** —
all three must hold, and the condition is recorded here so it is not
re-litigated from memory:

| Element | Content |
| --- | --- |
| Check | paired benchmark on this repo's bench corpus (`pyproject.toml:88` `testpaths` includes `bench`): `SqliteCTEAdapter.traverse` vs a graph-DB adapter, recall and latency, pre-registered thresholds written before the run |
| Owner | parent coordinator, under a research case charter in `ai_suite/research/<case>/` (Spanish record, English code) |
| Condition | (a) measured advantage over the pre-registered threshold, (b) explicit human waiver of the zero-dependency / no-service gate, (c) license review of `https://neo4j.com/legal-terms/` completed |

Until then, multi-hop traversal is the recursive-CTE adapter:
`SqliteCTEAdapter.traverse` (`src/graph_ports.py:570`) budgets by its explicit
`depth`/`budget` parameters and a `min_weight` threshold
(`DEFAULT_MIN_WEIGHT = 0.5`, `src/graph_ports.py:109`) — the
`select_expansion` constants of the one-hop `MemoryGraph.expand` path
(`src/memory_graph.py:285`) are not involved. Recursive CTEs are the stdlib's
answer to the one query a graph DB would add
(`https://sqlite.org/lang_with.html` `[documented]`).

## Composition rules and invariants

1. Ports are `typing.Protocol`s, `@runtime_checkable`, structural. No base
   class is ever imported by an adapter (`src/candidate_store.py:136-141`).
2. Adapters are plain objects registered by name through `register_*`/
   `resolve_*` registries; the four shipped registries differ in what they
   hold, and every refusal happens before any mutation. The candidate-source
   registry is a factory registry: `CANDIDATE_SOURCES: Dict[str, Callable[..., CandidateStore]]`
   (`src/candidate_store.py:467`) with `register_candidate_source(name,
   factory, *, replace=False)` (`:474`) — `replace=True` the explicit
   override, never the default (`:493-496`). The provider registry is
   factory-based too: `PROVIDER_REGISTRY: Dict[str, Callable[..., Any]]`
   (`src/provider_config.py:176`) with `register_provider(name, factory,
   replace=False)` (`:377`, positional `replace`, a duplicate refused without
   it, `:394-397`). The memory and graph adapter registries hold **ready
   instances**, not factories: `ADAPTERS: Dict[str, MemoryPort]`
   (`src/memory_stack.py:933`) and `GRAPH_ADAPTERS: Dict[str, GraphPort]`
   (`src/graph_ports.py:776`); `register_adapter` (`src/memory_stack.py:966`)
   and `register_graph_adapter` (`src/graph_ports.py:782`) take a built
   instance, have no factory argument and no `replace` parameter, and refuse a
   duplicate name outright — shadowing is never possible. Unknown names raise
   a loud `ValueError` in every registry.
3. Env resolution is explicit and injectable where it exists: the env-reading
   entry points take an injectable mapping — `configured_adapters(env)` and
   `stack_from_env(env)` (`src/memory_stack.py:993,1164`),
   `configured_graph_adapter(env)` (`src/graph_ports.py:822`),
   `resolve_candidate_name`/`resolve_candidate_source` with `environ`
   (`src/candidate_store.py:521,546`), `resolve_provider_name` and
   `resolve_provider_config` with `environ` (`src/provider_config.py:407,307`),
   and the `resolve_memory_graph_path(env, ...)` pattern
   (`src/memory_graph.py:261`). The name-typed resolvers take **no** env:
   `resolve_adapter(name)` (`src/memory_stack.py:982`) and
   `resolve_graph_adapter(name)` (`src/graph_ports.py:809`) resolve an
   explicit name against the registry and raise a loud `ValueError` listing
   the known adapters on a miss — a typo must not look like a working
   configuration.
4. New feature inert by default: unset env → no adapter, no file, no write
   (`NAN_MEMORY_GRAPH_PATH` unset changes nothing; `relationships=None`).
5. `dependencies = []` (`pyproject.toml:20`) unchanged; the three new modules
   import stdlib and sibling modules only.
6. Keyword fallback works with no API key: `SmartRetrieval` falls back to
   `KeywordProvider` automatically (`src/rhizoma_core.py:174-179` docstring);
   no new module may become a prerequisite of a search.
7. No layer raises into a query; a damaged adapter costs a feature, never a
   search (`src/memory_graph.py:_rows_for` sqlite-error path).
8. No layer imports a lower layer's module; knowledge flows through ports.
9. The shipped default modules and the default graph registry in `src/` import
   and name no external memory system (gentle-engram, Neo4j, Letta, MemGPT,
   LCM, ACE); those names appear in docs, evidence, and opt-in adapters only.
   An opt-in adapter may name its system but imports its driver lazily, is
   never registered by default, and no driver is imported on the default path.
   `dependencies = []` stays.
10. Writes are append-only and idempotent; a crash leaves a replayable state
    (the `_compact` ordering argument, `src/stores.py:353-369`).

## Configuration

Existing knobs (verified, unchanged):

| Env | Module | Default |
| --- | --- | --- |
| `NAN_MEMORY_GRAPH_PATH` | `src/memory_graph.py:261` | beside embedding cache; `-`/`off` = none |
| `NAN_CANDIDATE_SOURCE` | `src/candidate_store.py` | `engram` |
| `RHIZOMA_MODE` | `src/rhizoma.py:149` | `read` |
| `RHIZOMA_WIKI_PATH` / `RHIZOMA_SIDECAR_PATH` | `src/rhizoma.py:159,161` | `~/.engram/smart-retrieval/jai-context/` |
| `NAN_INVALIDATIONS_PATH` | `src/contradiction.py:143` | beside provenance ledger |

New knobs (shipped, all env-only; the first two are inert when unset):

| Env | Module | Values | Default |
| --- | --- | --- | --- |
| `RHIZOMA_MEMORY_LAYERS` | `src/memory_stack.py` | comma-separated adapter names | unset = empty stack |
| `RHIZOMA_GRAPH_ADAPTER` | `src/graph_ports.py` | registered graph adapter name | unset = no graph port |
| `RHIZOMA_WIKI_DIR` | `src/wiki_form.py:125,510` | directory path | unset/blank → `~/.jai-context/wiki` `[verified]`; writes only via `write_index`/`append_log`, read-only/lint never write |

**Settings-bridge risk (recorded, L7):** `tools/settings/settings_bridge.py:46-77`
is a shared surface (consumed by the plugin settings, `install.sh`, and
`tools/settings/test_plugin_settings.py`). Adding a port-selection key there
couples host configuration to an adapter name and breaks the "desconociéndolas"
goal. Preference: **env-only opt-in first**; a settings key, if ever added, is
a separate decision with its own tests, appended last like the existing
families.

## Failure modes and observability

| Failure | Behaviour | Precedent |
| --- | --- | --- |
| corrupt / unreadable cache or wiki file | empty state, never an error in the retrieval path, never stdout (MCP protocol) | `src/stores.py:_load_cache` |
| damaged graph sidecar | expansion lost, search unaffected; `_available = False` | `src/memory_graph.py:_rows_for` |
| read-only graph, missing file | "unavailable", file never created | `MemoryGraph.__init__` read-only path |
| failed delta write | previous state valid, journal replayable; no partial write | `src/stores.py:_compact` ordering |
| unknown adapter name | loud `ValueError` naming the registry | `resolve_candidate_name` |
| write to a read-only port | explicit refusal error, never a silent drop | `ReadOnlyCandidateStoreError` |

Observability, all as data:

- `MemoryGraph.reads` counter and `Expansion(facts, candidates, added)` — the
  budget consumed is logged, not inferred (`src/memory_graph.py:235`).
- Cache `hits`/`misses` counters (`src/stores.py:_JsonFileCache.__init__`).
- `last_error` on stores: a failed read says why; an empty result leaves it
  `None` (`src/candidate_store.py:136` protocol).
- New: `LintReport` counts, `ContextDelta` counts, and `apply_deltas` return
  value (rows landed) — the same "how much work did this do, as data" shape.

## Test strategy and acceptance criteria

Style follows `tests/test_memory_graph.py:150-583`: closed vocabularies asserted
by name, budgets asserted as data, determinism asserted across insertion
orders, read-only asserted by "never creates a file".

Acceptance criteria (each a test):

- [ ] Default run is byte-identical: with no new env set, every existing test
      in `tests/` passes unchanged and no file is created.
- [ ] `dependencies = []` still holds (`pyproject.toml:20`), asserted by a test
      that parses it.
- [ ] Protocol conformance: `isinstance` checks pass for every shipped adapter
      against `MemoryPort` and `GraphPort` (runtime-checkable, per instance).
- [ ] No forbidden imports: a grep test over `src/` fails on `neo4j`, `letta`,
      `memgpt`, `networkx`, or any name outside stdlib + siblings.
- [ ] Layer isolation: no `src/memory_stack.py` import of a disk-layer module;
      `l1` observations carry no path/provider fields.
- [ ] Digest determinism: two runs on the same notes produce byte-identical
      output; idempotence: a second run writes zero bytes.
- [ ] Append-only: `apply_deltas` never modifies a pre-existing line (hash
      prefix check).
- [ ] Lint finds seeded cases: one contradiction pair (via
      `contradiction.decide`), one stale claim (in-force invalidation), one
      orphan page.
- [ ] Wiki round-trip: `WikiNote` → Markdown → `WikiNote` preserves slug,
      title, content and wikilinks; `index.md` order is deterministic.
- [ ] Graph budget: `SqliteCTEAdapter.traverse` (`src/graph_ports.py:570`)
      returns reached ids within `depth` hops, capped at `budget`, cycle-safe
      and deterministic, and matches the in-memory adapter across the
      `depth`/`budget` matrix (`tests/test_graph_ports.py:291,315,340`);
      `depth <= 0` or `budget <= 0` returns empty.
- [ ] Keyword fallback: a search with no API key and no network returns results
      from the keyword path.
- [ ] Settings bridge untouched: `tools/settings/settings_bridge.py` diff is
      empty in the feature's commits.

## Rollout and exit cost

Rollout follows the ODD tasks (`odd/tasks/graph-mem-wiki-layers.md`):

1. T4 — `src/memory_stack.py` + tests (ports, registry, layer stack).
2. T5 — `src/wiki_form.py` + tests (digest/capture, wiki form, lint).
3. T6 — `src/graph_ports.py` + tests (graph port, CTE adapter, registry).
4. `py-modules` registration in `pyproject.toml` (shipped with the modules).

Each step lands with its tests; each is inert without its env key.

**Exit cost: low, by construction.** Removing the feature means deleting three
modules, their registry entries and three env names. No data migration: the
wiki is Markdown + the existing JSON/sqlite sidecars, all readable by other
tools; `log.md` and the cache journal are append-only text. No existing module
changes, so nothing depends on the new ones.

## Shipped since this design (audit wave, 2026-12-16)

The 2026-12-16 audit wave (`odd/tasks/audit-improvements.md`) shipped on top of this design, all
stdlib-only, inert by default, `dependencies = []` unchanged (commits from the tasks table):

- **Functional adapters L0–L5** (`src/memory_stack.py`, `4b10816`): `FUNCTIONAL_LEVELS` —
  `working` (bounded in-process LRU), `short_term`, `long_term` (path-backed), `knowledge`
  (read-only documentation view; writes are refused loudly), `episodic` and `relational` — all
  satisfying the same structural `MemoryPort`. They are **disjoint from `LAYER_ORDER`**
  (`l1`/`l2`/`ram`/`gpu`/`disk` stays the hardware-cache map; the functional levels name the
  memory types of S1) and `MemoryStack` never composes them.
- **Memory manager** (`src/memory_manager.py`, `5387d67`): `MemoryManager` owns the lifecycle over
  the L0–L5 adapters — `save`/`update`/`delete`/`read` on an ownership ledger with a decision log,
  and `consolidate(episode_keys)` (S8) merging episodes into durable records deterministically,
  with provenance and idempotence. It composes adapters by mapping or registry name and never
  changes their semantics (a read-only level still refuses, through the manager).
- **Observational reflection / dreaming pass** (`src/memory_reflection.py`, `6192453`):
  `reflect(episodes, current_records, extractor=None, now=None)` — S12–S16. Candidate durable
  records are derived from an episode's explicit structured fields only, classified through the
  shipped `contradiction.decide` vocabulary plus temporal information, and resolved:
  promote, skip (duplicate / already-reflected / stale), merge (complementary), supersede
  (contradiction / temporal change — the old record's validity window closes, nothing is
  physically deleted, original traces are never modified) or flag (`unknown`, for human review).
  The extractor is injectable (the library never depends on a model); the pass is pure and
  deterministic, the host owns the writes and any scheduling — no daemon, consistent with
  Open question 1 below.
- **Context builder** (`src/context_builder.py`, `5bcefef`, exposed via `247b888`):
  `build_context(results, max_tokens)` — token-budgeted, priority-ordered assembly (S6), exposed
  through `ContextRetrieval.context(query, max_tokens, scope, top_k)`, the MCP/Pi `build_context`
  tool and the settings bridge.
- **Scope filters and local-only guard** (`c956d67`, `8a14a9f`, `ce3d723`): per-agent/project/user
  scope filtering (S3) on the retrieval surfaces, and `RHIZOMA_LOCAL_ONLY` rejecting non-loopback
  embed/rerank endpoints at every construction boundary (S9), with auto-selection degrading to
  keyword under a rejected configuration (`b162b83`).
- **Measured reflection evidence** (`bench/reflection_eval.py`, `cd2a13e`): the dreaming pass
  measured offline and deterministically — resolution accuracy 1.0 (7/7 families), idempotent
  second pass, provenance and history retention 1.0, nothing deleted (§13 of the local-only
  `docs/benchmark.md`, mapped in `design/audit-integration.md`).
- **Reflection glue** (`MemoryManager.apply_reflection` + `reflect`, `5df138d`): the pure dreaming
  pass persists through the lifecycle owner — promoted entries go through `save`'s validation and
  no-silent-overwrite rule, merged entries replace the anchor via `update`, superseded entries
  retain the closed old record in the per-key history ledger and write the new current record,
  skipped/flagged entries are never written; every entry is resolved against the ledger before the
  first write and applying the same report twice is idempotent (`already-applied`).
- **Measured ranking fix** (`83435c4`): the §12 keyword-path failure (superseded fact beating its
  current replacement on score ties) is repaired — keyword ties break toward the more recent record
  read from the row's temporal view, the invalidation stage applies on the keyword branch, and the
  facade wires recorded invalidations into its default retriever; measured before/after in §14 of
  the local record (`current_fact_hit@1` 0.0 → 1.0, `obsolete_recovered@1` 1.0 → 0.0; superseded
  records scored, never deleted), pinned by `tests/test_obsolete_ranking.py`.
- **Abstention on zero-overlap queries** (`626deaa`): the keyword branch returns an empty ranking
  when no candidate shares a query token with the question (scored-candidates-only rule; unscored
  pools unchanged) — measured on the own scenario's abstention slice (`abstention_rate` 1.0 over 6
  queries, `strict_empty_ranking_rate` 0.0 → 1.0). The self-improvement wave also added offline
  evaluation instruments — metamorphic relations (`bench/metamorphic_eval.py`), seeded AST mutation
  checks (`bench/mutation_check.py`), paired statistical comparison (`bench/stats_compare.py`) and
  a defect-seeded regression bank (`bench/defect_bank.py`) — mapped with their caveats and
  references in `design/audit-integration.md` §5.6.

None of these adds a settings-bridge key beyond `localOnly`, none is wired by default, and none
claims a quality number without a measured one (the measured numbers live in the local-only
`docs/benchmark.md` §11–§19 and the tracked `design/audit-integration.md`). The full suite is green
at the review date: 1628 passed, 186 subtests (HEAD `626deaa`), with packaging coverage pinned by
`tests/test_packaging.py` (`639e1ef`).

## Brain-memory wave: concept map and recorded boundaries

The brain-memory wave (`odd/tasks/brain-memory.md`, T31–T40, 2026-12-16, specs S1–S12) maps
living-being memory and experience concepts onto the shipped modules. Every biological reference
below is a **metaphor** for orientation (`[inferred]`), never a biological claim; module facts are
**verified** (read in this repository); the wave's measured record lands in the local-only
`docs/benchmark.md` §20+ (T41) and the tracked task/commit map in `design/audit-integration.md`
§5.7. No comparative percentage claim anywhere (S18). Every wave module is stdlib-only, inert by
default and listed in `pyproject.toml` `py-modules` (S2); the frozen result contract is untouched
(S3).

| Concept | Status | Shipped surface (commit) |
| --- | --- | --- |
| Sensory buffer | out-of-scope | `l1` stays a documented metaphor (`LAYER_ORDER`); no runtime `l1` adapter (Open question 2) |
| Working memory + executive control | shipped | L0 `WorkingMemoryAdapter` with `update`/`inhibit`/`release`/`active_ids` and capacity/LRU measurement (T39 `5c8c4c2`) |
| Short-term memory | shipped | `FUNCTIONAL_LEVELS` `short_term` adapter (`4b10816`) |
| Episodic memory | shipped | `episodic` functional adapter + `MemoryManager` lifecycle over episodes (`4b10816`, `5387d67`) |
| Semantic memory | shipped | `knowledge` documentation level + wiki-form records; consolidation derives durable records (`6192453`) |
| Relational / associative memory | shipped | `relational` functional adapter + `src/memory_graph.py` relations (curated, never inferred) |
| Autobiographical memory | partial | episodic records with scopes/tags and validity windows; no autonoetic-specific module (`[inferred]` mapping) |
| Prospective memory | shipped | `src/memory_prospective.py` — intentions with time/event triggers, `due()`, injectable clock, explicit curation only (T33 `ee0c5ae`) |
| Procedural memory | shipped | `src/memory_procedural.py` — ordered steps + success feedback, deterministic (T34 `eb31465`) |
| Priming / activation | shipped | `src/memory_activation.py` — spreading activation with per-hop and time decay over `MemoryGraph`, opt-in (T36 `91404d7`) |
| Emotional salience / valence-arousal | shipped | `Observation.salience`/`valence` fields carried through the lifecycle; consolidation aggregates salience by max and valence by mean (T31 `dfb597d`) — recorded signals, never experience |
| Consolidation / dreaming / replay | shipped | `src/memory_reflection.py` + `MemoryManager.consolidate` (audit wave; `5387d67`, `6192453`, `cd2a13e`, `5df138d`) |
| Reconsolidation | shipped | bitemporal `contradiction` invalidation + reflection supersede: old validity windows close, nothing is deleted (`6192453`, `83435c4`) |
| Adaptive forgetting / retention | shipped | `src/memory_retention.py` — append-only archival/validity policy over recency/access/salience/invalidation, never physical deletion (T35 `89dafe7`) |
| Metamemory / confidence | shipped | `src/metamemory.py` — confidence from ranking results, ECE + reliability bins measured in the `calibration` slice (T32 `7daff62`+`13b6146`); abstention on zero-overlap queries (`626deaa`) |
| Source monitoring | shipped | `MemoryManager.sources_for` / `origin_chain` read-only provenance queries (T39 `5c8c4c2`) |
| Transactive (who-knows-what) memory | shipped | `src/memory_transactive.py` — read-only who-knows-what index over existing scopes (T38 `d881f74`) |
| Schema / generalization | shipped | `src/memory_schema.py` — deterministic episode→schema gist extraction, measured compression vs coverage (T37 `5ef4484`) |
| Encoding specificity / context reinstatement | partial | scope/tag filters and temporal views approximate context; no reinstatement mechanism (`[inferred]`) |
| Non-associative learning (habituation) | gap | no habituation mechanism ships; dedup exists but is not habituation |
| Constructive memory / confabulation | out-of-scope | retrieval extracts, never fabricates; reflection is deterministic and injectable |
| Spatial / cognitive map | out-of-scope | topology only: `MemoryGraph` relations, no geometry (boundary below) |
| Future simulation | gap | no simulation module; prospective memory covers intention triggers, not simulated futures |
| Collective / cultural memory | out-of-scope | the wiki is an external interchange substrate; scopes isolate per agent/project/user — no cultural aggregate layer |
| Immune / epigenetic memory | out-of-scope | analogy only: invalidation/supersede is the closest shipped mechanism |
| Reward / prediction-error learning | out-of-scope | no weight updates from reward inside a retrieval library |
| Consciousness / qualia / agency | out-of-scope | permanent for this library: no consciousness; valence is only a recorded signal |
| Development / degeneration | n/a | records version through validity windows; there is no lifespan-stage concept |

Commits owned by the wave: T40 `83ff587` (this record), plus the GPUI memory-view crate
`gpui-memory-view/` (T42 `6e38da4` scaffold + T43 `400194c` interactions; design docs `cc844ea` in
`design/memory-view/`) and the Python exporter (T44 `091422c`, `src/memory_view_export.py`); the
per-concept commits are in the table above.

### Out-of-scope boundaries and reopen conditions

Each out-of-scope item carries its boundary and the condition that would reopen it; biological
references stay metaphor, never claims:

| Item | Boundary | Reopen condition |
| --- | --- | --- |
| Spatial / cognitive map | no geometry or coordinates; relational topology only (`src/memory_graph.py`) | a measured advantage of geometric embedding over graph topology on this repo's bench corpus, paired and pre-registered (same gate shape as the Neo4j record above) |
| Consciousness / qualia / agency | this library has no consciousness; salience/valence/confidence are recorded signals, never experience | none — permanent for this library by construction |
| Immune / epigenetic memory | analogy only; invalidation/supersede and reflection are the closest shipped mechanisms | a concrete memory mechanism is requested and measured on its own scenario |
| Reward / prediction-error RL | no learning-from-reward inside the retrieval library | a separate learning module outside this library, with its own measured evidence |
| Collective / cultural memory | the wiki is an external interchange substrate; scopes isolate per agent/project/user | a measured need for cross-scope cultural aggregation with its own visibility/privacy model |
| Constructive memory / confabulation | retrieval extracts, never fabricates; reflection is deterministic and injectable | none planned — a generative surface would belong to the host, not this library |
| Sensory buffer (`l1`) | documentation-only metaphor; no runtime adapter | a caller asks for a runtime `l1` adapter (Open question 2) |

## Memory-OS wave

The memory-OS wave (`odd/tasks/memory-os.md`, T46–T51, 2026-12-17, specs S1–S8) grows durable
memory from the storage/memory audit evidence, not opinion (S1): stdlib-only, opt-in/inert by
default, loud on bad input, zero dependencies and no network preserved (S8), every number an
own-scenario measurement (S18). The task/commit/evidence map is `design/audit-integration.md`
§5.8; the measured record is the local-only `docs/benchmark.md` §24–§26.

- **Durable manager ledger** (T46 `76e3a9d`, S2): `MemoryManager` takes an explicit opt-in `path=`
  — versioned deterministic JSON, atomic replace after every mutation, create-on-write, loud on
  corrupt / unknown-version / wrong-shape files, inert when no path is given. Restart fidelity
  34/34 exact values; consolidation idempotent across restart (38 tests).
- **Episodic persistence/handoff** (T47 `60f1764`, S3): `EpisodicMemoryAdapter(path=...)` writes a
  versioned JSON append-only log, atomic and loud; consolidation survives restarts without re-seed
  (2/2 episodes, 1/1 consolidated record exact, provenance 2/2, duplicates 0; 27 tests).
- **Opt-in scope guard** (T48 `bb7c9b0`, S4): `src/memory_scope_guard.py` — `enforce_scope`,
  `GuardedCandidateSource`, `GuardStats`, `ScopeViolationError`; deny-unscoped default. Seeded
  scenario: raw 12/12 candidates vs guarded 3/12, denied 9, 0 leaks (20 tests). ACL enforcement is
  opt-in with documented limits — never a silent leak.
- **A2A portable envelope** (T49 `2c33f6f`, S5): `src/memory_envelope.py` — `envelope_version` 1,
  `agent` + `created_at` required, scope travels, closed vocabularies, atomic write, append-only
  merge with `MergeReport` (scenario: added 2 / already_present 1 / conflicting 1, relations 1/1/1,
  self-merge adds 0; 76 tests). Transport is not auth: no network, no signing, no encryption.
- **Backup/restore + sidecar migration** (T50 `8d2c86c`, S6): `src/memory_backup.py` — deterministic
  byte-identical zip bundles (`manifest.json`, `bundle_version` 1, per-file sha256/kind/recorded
  version), inspect, two-phase restore (validate-then-write), overwrite refusal naming the file,
  atomic with no debris; `migrate_sidecar` refuses unknown sidecar versions loudly
  (`UnsupportedSidecarVersionError`; no legacy migrations exist). Measured: 4/4 sidecars
  checksum-exact, repeat restore refused, overwrite 4/4 byte-equal (47 tests).
- **Vector backend deferred** (S8): the reopen condition is measured, never a preference.
  The original wording (≳50,000 docs **or** p95 > 200–500 ms **or** a semantic ANN
  bottleneck) is superseded by the product-scale wave's measurement (P3,
  `design/audit-integration.md` §5.10.1): p95 crosses 200 ms between 16 000 and
  32 000 docs and 500 ms between 32 000 and 64 000 (64 000 measured p95 636.46 ms,
  `bench/scaling_bench.py` seed 42) — the clause is **triggered**, so a specialized
  index is justified. The first answer is the stdlib exact keyword index
  (`src/keyword_index.py`, `6a18247`): opt-in, derived RNA, exact by contract,
  wired behind the explicit opt-in flag (`de8b26a`, local record §29) — its
  measured figures live in the DNA/RNA map below. Qdrant-class vector backends stay
  deferred unless a semantic ANN bottleneck is measured (untested, separate clause).
  The 16 000-doc p95 dense-posting anomaly the first index run recorded
  (`design/audit-integration.md` §5.10.2, local record §27.4) is **eliminated**
  by the top-k partial-selection optimization (`5009b81`, local record §28.1):
  index p95 at 16 000 is now 2.025 ms vs the exhaustive 115.60 ms (speedup
  57.1x p95). The residual 64 000 p95 is an intermittent GC/allocation pause in
  the bench process, not algorithmic.
- **What remains host-owned** (S7 + audit): consolidation/reflection scheduling (explicit callable
  steps only — no daemon), auth identity and transport. The library ships no scheduler, no ACL
  enforcement by default and no network path.

Suite state at the wave's HEAD `8d2c86c`: 2351 passed, 186 subtests, zero failures.

## Identity and ontology layers (identity-ontology wave, 2026-12-18)

The identity-ontology wave (`odd/tasks/identity-ontology.md`, T2–T4, spec S2) ships two
stdlib-only layers on the same port seam as the audit-wave modules: canonical entity identity
(`src/memory_identity.py`, T2 `a0adea9`) and a typed ontology (`src/memory_ontology.py`, T3
`473bbfc`). Both are in-memory, inert by default, and `dependencies = []` is unchanged. Every
fact below is **verified** (read in this repository); every behavior is pinned by the focused
contract tests `tests/test_memory_identity.py` (19 tests at T2; 44 at `8a92bf5`, including the
10 graph-boundary decorator tests below) and `tests/test_memory_ontology.py` (30 tests). No
comparative percentage claim (S18).

### Identity layer — `src/memory_identity.py`

- **Canonical keys.** `canonical_key(text)` applies the documented deterministic rule, in order:
  Unicode NFKC normalization, `str.casefold` (so `"SS"` and `"ß"` fold to one key), then
  whitespace trimming and collapse (every internal whitespace run becomes a single space; NFKC
  already maps NBSP to a plain space). The result is idempotent and deterministic across runs —
  no clock, locale or network involved. Blank or non-string input is a loud `ValueError` with the
  exact documented messages.
- **Aliases.** `EntityIdentity` is a frozen value: its canonical key is normalized, its aliases
  are canonicalized the same way, sorted, deduplicated, and an alias that canonicalizes to the
  canonical key itself is dropped — an entity is never its own alias.
- **Deterministic resolution and merge.** `IdentityRegistry.register(canonical, aliases)` binds
  additively for a known canonical; `resolve(name)` returns the canonical key a surface form
  belongs to, or the documented `None` for any unknown name (blank/non-str input is a loud
  `ValueError`, never a silent `None`); `aliases_of(canonical)` returns the sorted aliases;
  `merge(winner, loser)` folds the loser's canonical key and aliases into the winner
  deterministically (`merge(w, w)` is a documented no-op). Any binding that would silently rebind
  an alias or a canonical onto a different key raises `IdentityConflictError` — raised before any
  mutation, so a rejected `register` or `merge` leaves the registry exactly as it was.
- **Port adapter.** `IdentityLayerAdapter` satisfies the `MemoryPort` protocol structurally — a
  `name` property (`"identity"` by default), `read(key) -> tuple of observations` and
  `write(items) -> int` — by having those members: no import of `memory_stack`, nothing inherited.
  In-memory only (no file, no env var, no network); records travel as `Observation` instances and
  `write` validates the whole batch before storing any. It owns a fresh `IdentityRegistry` unless
  one is injected, exposed via `registry`.
- **Vocabulary untouched.** `FUNCTIONAL_LEVELS` (L0–L5: `working`, `short_term`, `long_term`,
  `knowledge`, `episodic`, `relational`) stays the closed functional vocabulary of
  `src/memory_stack.py`, pinned by its tests; the identity layer does not extend it. The layer
  joins the stack only through an explicit `memory_stack.register_adapter("identity", adapter)`
  call: importing the module registers nothing and leaves the default registry empty (pinned by a
  subprocess test), and `MemoryStack` still composes `LAYER_ORDER` names only, so identity records
  travel through the registry and the port protocol, never through stack composition.

### Ontology layer — `src/memory_ontology.py`

- **Concept types with multiple inheritance.** `OntologySchema.register_type(name, parents)`
  normalizes every name (trimmed + casefolded — the same deterministic rule the stack uses for
  layer names, with `casefold` for stronger Unicode folding, consistent with `canonical_key`),
  accepts any number of parents, and refuses unknown parents, self-parents and cycles loudly with
  `OntologyValidationError`, before any mutation. An identical redefinition is a documented
  no-op; a redefinition with different parents updates them only after full validation.
- **Reflexive/transitive `is_subtype`.** `is_subtype(child, parent)` is `True` for a type against
  itself and walks the full parent closure (transitive); anything outside the closure is `False`,
  never silently `True`. Unknown types on either side raise `OntologyValidationError`.
- **Deterministic `types_in_order`.** Parents always before children, and at every step the
  lexicographically smallest ready type — the same order in every run, on every platform
  (pinned across two interpreter runs).
- **Predicates.** `register_predicate(name, *, domain, range, symmetric, inverse, transitive)`:
  domain/range are sorted, deduplicated subject/object type keys (empty places no constraint) and
  every referenced type must already be known; `symmetric` and `transitive` are declared schema
  metadata (must be booleans, never inferred); `inverse` must name a known, different predicate
  and is declarative — never enforced bidirectionally. Identical redefinitions are no-ops;
  conflicting ones are refused before any mutation.
- **`validate_relation`.** Returns `True` when the triple satisfies the schema and raises
  `OntologyValidationError` for every violation — unknown predicate, unknown subject/object type,
  domain or range mismatch — with a message naming the offending parts. There is no `False`
  return: an invalid relation is never a quiet "no". Domain/range compatibility is
  subtype-aware, and the checks run in a fixed order: predicate, subject type, object type,
  domain, range.
- **JSON-safe deterministic snapshot.** `to_dict()` exports the schema as a deterministic
  payload (types in `types_in_order()` order, predicates sorted by key, byte-identical under
  `json.dumps(..., sort_keys=True)`); `from_dict(payload)` rebuilds an equal schema, order-free
  (forward references and mutual inverse pairs round-trip), loud on every malformed payload, and
  validates the fresh schema in full before returning it — a rejected payload leaves every
  existing schema untouched.
- **Port adapter.** `OntologyLayerAdapter` — the same structural `MemoryPort` shape (`"ontology"`
  by default, `read`, `write`), in-memory only, owning/exposing an `OntologySchema` via `schema`
  and exporting it deterministically via `snapshot()`; same validate-before-mutate batch rules as
  the identity adapter.

### Composition rules

Both layers obey the shipped composition rules (*Composition rules and invariants* above): every
operation validates fully before mutating anything, so a rejected call leaves the registry or
schema exactly as it was; there is no import coupling — the adapters satisfy `MemoryPort`
structurally, no base class is imported and `memory_stack` is referenced only under
`TYPE_CHECKING` for annotations; the modules are stdlib-only (`unicodedata`, `dataclasses`,
`typing` / `collections.abc`, `dataclasses`, `typing`), `dependencies = []` is unchanged, and the
default registry is empty on import (a subprocess test asserts `memory_stack.ADAPTERS == {}`
after importing each module). Neither module adds an env knob, a settings-bridge key, a tool name
or a persistence path.

### Wiring — opt-in composition through `memory_stack` (identity-ontology-wiring, W4)

The two layers are opt-in and composed caller-side; the wiring wave ships no new
production code, only this composition recipe (every fact below **verified**, read in this
repository at `aa13fcc` plus the W4 working tree, with line citations
refreshed at `2ede01e`):

- **Explicit registration.** Both adapters join the stack only through
  `memory_stack.register_adapter(name, adapter)` (`src/memory_stack.py:966`, duplicate-name
  refusal before any mutation) and come back through `resolve_adapter(name)`
  (`src/memory_stack.py:982`). `MemoryStack` (`src/memory_stack.py:1032`) still composes
  `LAYER_ORDER` names only, so these layers travel through the registry and the port
  protocol, never through stack composition.
- **Relation records travel two ways.** Either as `Observation`-shaped relation links —
  the exact shape `RelationalMemoryAdapter._relation_observation` writes
  (`src/memory_stack.py:909`: `id` `"subject|predicate|object"`, `title` the predicate,
  `content` `"subject predicate object"`, `source` the subject) — or as typed
  `RelationRecord`s (`src/memory_ontology.py:209`) built with `build_relation_record`
  (`src/memory_ontology.py:401`) and extracted with `read_relation_record`. The typed
  record carries the `Observation` contract by value; the ontology module never imports
  `memory_stack`, not even lazily.
- **Identity canonicalization is resolve-only.** `canonicalize_relation_record`
  (`src/memory_identity.py:387`) returns a *new* record with canonical entity keys for
  the relation-link shape, leaving the input untouched; `canonicalize_key`
  (`src/memory_identity.py:367`) resolves a registered surface form to its registered
  canonical key and passes an unknown one through canonicalized, never registering it.
  `IdentityLayerAdapter(registry=...)` (`src/memory_identity.py:445`) canonicalizes on
  `write` only when a registry is injected explicitly. Canonicalization never mutates
  the registry — it only resolves, so it can never silently rebind; the registry's
  `IdentityConflictError` on explicit `register`/`merge` remains the only conflict
  enforcement.
- **Ontology validation is validate-before-mutate and batch-atomic.**
  `OntologyLayerAdapter.write` (`src/memory_ontology.py:1183`) validates every
  `RelationRecord` through `OntologySchema.validate_relation`
  (`src/memory_ontology.py:812`) over the whole batch before the first store: an
  invalid triple raises `OntologyValidationError` with the exact schema message and the
  refused batch stores nothing; any other record passes through untouched after the
  non-blank `id` check. Invalid records are never stored.
- **Caller-owned glue.** The composition is caller-side code over the shipped public
  interfaces; there is no coupling between `memory_identity` and `memory_ontology`
  (neither imports the other, nor `memory_stack` at runtime), and a host that does not
  opt in sees zero behavior change: the default registry stays empty on import.

Evidence: `tests/test_identity_ontology_wiring.py` — 7 integration tests, observed
passing (suite at `2617 passed, 197 subtests passed` on the W4 working tree): explicit
registration and resolution, the alias-link → canonical key → validated typed relation
→ read round trip, the range-violation refusal with state unchanged, the silent-rebind
refusal, the rejected-canonicalization-stores-nothing path, determinism/idempotence, and
import inertness.

The wave adds no new open question: the existing ones below (scheduling, the `l1` runtime
adapter, wiki sync direction, the research-card store, the source gap) are unchanged — none is
resolved or reopened by these layers.

### Identity at the graph boundary — `IdentityGraphPort` (identity-graph-port, T1, `8a92bf5`)

The identity layer's second opt-in wiring point is at the graph boundary
(`odd/tasks/identity-graph-port.md` T1, spec S2): `IdentityGraphPort`
(`src/memory_identity.py:560`) is a structural decorator that wraps any structural
`GraphPort` — an object with `name`, `neighbours` and `traverse`, per the protocol at
`src/graph_ports.py:144-145` — plus an `IdentityRegistry`, and answers the same protocol
with canonical entity ids at the boundary. Every fact below is **verified** (read in this
repository at `8a92bf5`); the behavior is pinned by the 10 graph-boundary tests in
`tests/test_memory_identity.py` (the file carries 44 tests at `8a92bf5`). Composition over
inheritance: T1 touches only `src/memory_identity.py` and its tests — `src/graph_ports.py`
and `src/memory_stack.py` are untouched.

- **Query inputs canonicalize before the wrapped port sees them.** The `neighbours` node and
  the `traverse` start go through `canonicalize_key` (`src/memory_identity.py:367`) against
  the injected registry (`:639`, `:667`): a registered surface form (canonical or alias)
  resolves to its registered canonical key; an unknown surface form is normalized by the
  `canonical_key` rule (`:97`) and is never registered, merged or refused — the shipped
  unknown-key rule; blank or non-string input keeps `canonical_key`'s exact loud refusals.
  The wrapped port receives only the canonicalized arguments (pinned by the call-recording
  fake in the tests).
- **Returned ids canonicalize the same way.** Every `GraphEdge` endpoint (`src_id`/`dst_id`)
  and every reached `traverse` node id goes through the same rule — string ids resolve or
  normalize, and non-string ids pass through unchanged (`_canonical_endpoint`,
  `src/memory_identity.py:614-620`): `GraphEdge` endpoints are `Any`
  (`src/graph_ports.py:131`) and `canonical_key` requires a string, so coercion or refusal
  would lose data or break integer-id graphs.
- **Edge shape travels exactly.** `kind` and `weight` are untouched; replacement edges are new
  objects built with `dataclasses.replace` from the wrapped port's own edge objects
  (`src/memory_identity.py:641-647`), which are never mutated. The registry is resolve-only —
  never registered, merged or changed — and no write verb is ever called on the wrapped port;
  a refused query calls nothing and mutates nothing.
- **Structural conformance, no runtime import of `graph_ports`.** The decorator satisfies
  `GraphPort` (`src/graph_ports.py:144-145`, `@runtime_checkable`) by having `name`,
  `neighbours` and `traverse` — no base class, and the module never imports `graph_ports` at
  runtime (`src/memory_identity.py:61-67`, `:592-597`). The protocol's `DEFAULT_MIN_WEIGHT`
  (0.5, `src/graph_ports.py:109`) is duplicated locally on purpose
  (`src/memory_identity.py:553-557`) — the same standalone discipline `graph_ports` applies to
  its local `RELATION_KINDS` — so stdlib-only and `dependencies = []` stay.
- **Inert by default.** Constructing the decorator is the opt-in: importing the module
  registers nothing in either registry (`memory_stack.ADAPTERS` and
  `graph_ports.GRAPH_ADAPTERS`), performs no I/O and never calls a write verb
  (`src/memory_identity.py:65-67`, `:599-602`); the decorator joins a caller's graph path only
  when the caller injects it explicitly, and nothing registers it by default.

Evidence: `tests/test_memory_identity.py` — 10 `IdentityGraphPort` tests observed passing at
`8a92bf5` (full suite `2627 passed, 197 subtests passed`): name delegation and canonical query
arguments, endpoint canonicalization with `kind`/`weight` preserved and the wrapped port's edge
object untouched, `traverse` id canonicalization, the unknown-key rule (normalized, never
registered), loud blank/non-string refusals that call nothing, non-string passthrough,
resolve-only registry and no write verb, idempotence, structural `GraphPort` conformance, and
import inertness in both registries. No open question below is resolved or reopened by this
decorator.

## DNA/RNA layered memory model (source of truth vs derived expression)

The model names the division of labour the shipped storage/memory modules already
obey, and makes the backup and invalidation rules explicit. **DNA (source of
truth)**: durable, versioned/append-only records that can be audited and backed
up; losing derived data never loses DNA. **RNA (derived expression)**:
content-addressed, regenerable data computed from DNA plus a fingerprint
(model/endpoint/params); rebuildable on miss, invalidated by key change, never
authoritative. **Translation (protein)**: the per-query output (ranking, fusion,
context builder bundle) handed to the LLM; never persisted as truth. The
division is `[inferred]` metaphor for orientation; module facts and measured
numbers are **verified** (read/measured in this repository).

| Role | Module | Path (commit) | Mechanism | Measured evidence |
| --- | --- | --- | --- | --- |
| DNA | MemoryManager durable ledger | `src/memory_manager.py` (`76e3a9d`) | opt-in `path=`, versioned deterministic JSON, atomic replace after every mutation | restart fidelity 34/34 exact values |
| DNA | episodic log | `src/memory_stack.py` (`60f1764`) | versioned JSON append-only log, atomic, loud | 2/2 episodes exact, provenance 2/2, 0 duplicates across restart |
| DNA | long-term adapter JSON; facade wiki/provenance/links/invalidations sidecars | `src/memory_stack.py`, `src/rhizoma.py` | durable records and append-only sidecars | checksum-exact across backup restore (4/4, `8d2c86c`) |
| DNA | MemoryGraph sqlite sidecar | `src/memory_graph.py` | bitemporal relations with validity windows; no delete/invalidate verb | read-only, one-hop budget (storage audit, §5.8) |
| DNA | retention archival | `src/memory_retention.py` (`89dafe7`) | append-only `archived_at` stamp; nothing deleted or edited | `no_item_deleted` true (retention slice) |
| DNA | A2A envelope | `src/memory_envelope.py` (`2c33f6f`) | portable DNA transcript, `envelope_version` 1, append-only merge | merge conflict-preserving: added 2 / already_present 1 / conflicting 1 |
| DNA | backup bundles | `src/memory_backup.py` (`8d2c86c`) | deterministic zip, per-file sha256, kind registry, two-phase restore | 4/4 checksum-exact, byte-identical zip |
| DNA | prospective / procedural records | `src/memory_prospective.py` (`ee0c5ae`), `src/memory_procedural.py` (`eb31465`) | durable when the host persists them | deterministic scenario metrics |
| DNA | schema records | `src/memory_schema.py` (`5ef4484`) | DNA-derived gists, traceable via `source_ids` | coverage 0.889 (16/18), compression 0.333 |
| DNA | salience/valence metadata | `Observation` fields through the lifecycle (T31 `dfb597d`) | recorded affective signals, aggregated max/mean | aggregation accuracy under seeded metadata |
| RNA | embedding cache | `src/stores.py` `EmbeddingStore` | key sha256(fingerprint + prepared text); snapshot + JSONL journal + compaction | restart hits proven; endpoint/model change → miss; corrupt → empty + recompute |
| RNA | rerank cache | `src/stores.py` `RerankStore` | versioned envelope, version 2 | version mismatch reads as empty |
| RNA | working memory L0 + short-term adapter | `src/memory_stack.py` | in-memory by design (bounded LRU) | capacity/LRU metrics (executive slice, T39) |
| RNA | activation / priming map | `src/memory_activation.py` (`91404d7`) | spreading activation computed per query over `MemoryGraph` | activation slice (chain + hub) |
| RNA | metamemory confidence | `src/metamemory.py` (`7daff62`, `13b6146`) | confidence from ranking results | ECE 4/7 (≈0.571) on the calibration slice |
| RNA | transactive index | `src/memory_transactive.py` (`d881f74`) | read-only who-knows-what index over DNA/scopes | transactive slice |
| RNA | identity registry / ontology schema | `src/memory_identity.py` (`a0adea9`), `src/memory_ontology.py` (`473bbfc`) | in-process state behind structural `MemoryPort` adapters; rebuildable by the caller; no persistence claimed (in-memory only) | 74 focused contract tests (44 identity + 30 ontology) |
| RNA | exact keyword index | `src/keyword_index.py` (`6a18247`, top-k optimization `5009b81`, opt-in wiring `de8b26a`) | token→posting inverted index; scores exactly the shipped `keyword_score`; partial-selection top-k search; opt-in, no persistence — rebuildable from the corpus; wired into the keyword branch behind `keyword_index=True` (`SmartRetrieval` / facade), default off, recomputed per search (no stale cache) | exact top-k equality at 500–64 000 docs; after the top-k optimization p50 speedup 60.5x–81.6x across 500–32 000 docs and 65.8x at 64 000; the 16 000 p95 anomaly eliminated (local record §28.1); opt-in integration (local record §29): byte-identical parity proven by 15 differential tests, ranking speedup 2.0–2.6x (p50/p95, 2 000–16 000 docs), end-to-end ~1.1x diluted by the shared candidate build, per-search index build 27–224 ms (`warmup_ms`) |
| Translation | SmartRetrieval ranking/fusion, gating/tiering | `src/rhizoma_core.py`, `src/fusion.py`, `src/gating.py` | per-query output handed to the caller; never stored | measured ranking evidence (§5.5) |
| Translation | context builder bundle | `src/context_builder.py` | token-budgeted assembly; not stored | tokens/packing metrics |
| Translation | scope guard (fidelity mechanism) | `src/memory_scope_guard.py` (`bb7c9b0`) | opt-in deny-unscoped enforcement at the storage boundary | guarded 3/12 vs raw 12/12, denied 9, 0 leaks |

Common-sense invariants:

1. DNA is the only source of truth: a corrupt RNA disappears and recomputes
   (the cache corrupt→empty path, `src/stores.py`); a DNA record is never lost.
2. Backup prioritisation: DNA must be backed up — the `src/memory_backup.py`
   kind registry covers every durable sidecar; RNA is optional and
   reconstructible, so losing a cache costs latency, never truth.
3. Every RNA artifact carries the DNA/model fingerprint that produced it: the
   cache key includes the provider fingerprint (`src/stores.py:199,609`), so an
   endpoint/model change invalidates rather than mislabels.
4. The past is never edited: supersession/archival close validity windows and
   append history (`contradiction`, `memory_retention`, reflection supersede);
   nothing is physically deleted.
5. Traceability ADN→ARN→respuesta (DNA→RNA→answer) runs through provenance
   (`MemoryManager.sources_for`/`origin_chain`), schema `source_ids` and the
   wiki provenance sidecar; conflicts are reported, never averaged
   (`MergeReport`, `contradiction.decide`).
6. Every layer claim carries a measured number; S18 respected — own
   deterministic scenarios labelled, no cross-benchmark percentage comparisons.
7. Bounded the same way as the rest of the library: stdlib-only, inert unless
   opted in, result contract frozen.

**Embedding persistence consequence.** Embeddings are RNA: persistence is for
speed, not truth. The best plan is consistent persistence of the cache across
presets/transports (snapshot + JSONL journal + compaction, already shipped) plus
safe opt-in pruning of stale fingerprints. The scale verdict was then updated by
the product-scale wave's measurement (P3, `design/audit-integration.md` §5.10.1):
the reopen clause is triggered, and the exact keyword index
(`src/keyword_index.py`) shipped as **derived RNA** — opt-in, no persistence,
rebuildable from the corpus, exact by contract, wired behind the explicit opt-in
flag (`de8b26a`, local record §29). Qdrant-class vector backends stay deferred
unless a semantic ANN bottleneck is measured.

**Reopen conditions.** None new beyond the triggered vector-index clause
(`design/audit-integration.md` §5.10.1), resolved by the opt-in exact keyword
index (derived RNA above), with Qdrant-class backends gated on a measured
semantic ANN bottleneck; the out-of-scope boundaries and their reopen conditions
stay in *Out-of-scope boundaries and reopen conditions* above.

## Open questions

1. Who schedules `digest`? The design keeps it a manual/explicit curation step
   (matching `MemoryGraph.add`'s rule); a scheduler is a host decision, not a
   library one. **Still open — and reinforced by the audit wave:**
   `memory_reflection.reflect` ships as an explicit, callable, injectable pass
   (decision D1: no always-on scheduler or async worker), so scheduling remains
   a host decision.
2. Does `l1` need a runtime adapter now, or is it documentation-only until a
   caller asks? Current design: `LAYER_ORDER` names it; no shipped `l1` adapter.
   **Partially addressed, still open:** the audit wave shipped a functional
   `working` (L0) adapter in `FUNCTIONAL_LEVELS`, but that is the memory-type
   vocabulary, disjoint from the hardware-cache `LAYER_ORDER`; the `l1` layer of
   this map remains documentation-only.
3. Sync direction between `wiki.json` rows and Markdown pages: one-way
   (rows → Markdown) is specified; two-way sync is not, and would need its own
   idempotence proof.
4. Do research cards need their own store, or do they ride wiki rows with
   front-matter? Current design: wiki rows; a dedicated store is premature.
5. Source gap (L7): no primary source was found applying hexagonal
   architecture specifically to pluggable memory backends; the Cockburn essay
   is the general reference only. Not filled, recorded as a gap.
6. **Resolved.** `ExpandPortAdapter` in `src/graph_ports.py` is the opt-in
   bridge from `GraphPort.traverse` (multi-hop) to the existing
   `SmartRetrieval(relationships=None)` slot that calls `.expand(facts)`
   (`src/rhizoma_core.py:1179-1184`): a plain object returning the local
   `PortExpansion` twin (`facts`, `candidates`, `added`), never wired by
   default, with `depth=1` reproducing the one-hop semantics and `depth>1` an
   explicit caller choice. The §5.5 one-hop contract of `src/memory_graph.py`
   stays intact.

## Evidence

Primary sources:

| Source | Label | Used for |
| --- | --- | --- |
| `https://gist.github.com/karpathy/442a6bf555914893e9891c11519de94f` | `[verified]` (L5) | wiki form: three layers, `ingest`/`query`/`lint`, `index.md` + append-only `log.md` |
| `https://help.obsidian.md/links`, `https://help.obsidian.md/backlinks` | `[verified]` (L5) | `[[wikilinks]]` + backlinks as interchange |
| `https://alistair.cockburn.us/hexagonal-architecture/` | `[documented]` | ports & adapters vocabulary (general; see Open question 5) |
| `https://sqlite.org/lang_with.html` | `[documented]` | recursive CTEs for `SqliteCTEAdapter` |
| `https://arxiv.org/abs/2310.08560` | `[documented]` | MemGPT paging → digest motivation |
| `https://neo4j.com/legal-terms/` | `[documented]` | license gate evidence (Community GPLv3) |
| `https://github.com/modelcontextprotocol/servers/tree/main/src/memory` | `[documented]` | flat-file reference memory server; not an adoption target |
| Letta `enable_sleeptime` / `sleeptime_agent` | `[verified]` (L5, vendor docs) | sleep-like consolidation naming only; no code coupling |

Local evidence (`path:line`, all read for this document):

- `src/memory_graph.py`: `Relation:218`, `Expansion:235`,
  `resolve_memory_graph_path:261`, `select_expansion:285`, `MemoryGraph:335`,
  `add:427`, `expand:556`; closed vocabularies, one-hop budget, read-only
  never writes, damaged sidecar never fails a search.
- `src/contradiction.py`: bi-temporal verdicts `:1-70`, `decide:412`,
  `save_invalidations:599`, `_in_force:621`.
- `src/candidate_store.py`: `CandidateStore` Protocol `:136`,
  `CANDIDATE_SOURCES:467`, `register_candidate_source:474`,
  `resolve_candidate_name:521`, `resolve_candidate_source:546`.
- `src/stores.py`: `_JsonFileCache:115`, journal/compaction `:238-371`,
  `EmbeddingStore:411`, `RerankStore:603`.
- `src/rhizoma.py`: `_LINK_RE:217`, `derive_links:529`,
  facade `ContextRetrieval:642`, injection slots `:681-690`,
  `ingest_note:917` (idempotence).
- `src/rhizoma_core.py:181-199` injection slots; `src/fusion.py:10-12` weights;
  `src/gating.py:475` `AdaptiveRouter` Protocol; `src/providers.py:138`
  `Provider` ABC; `src/provider_config.py:176,377` registry + `register_provider`.
- `tools/mcp/rhizoma_mcp.py:468` `get_memory_graph` (read-only,
  never created); `tools/settings/settings_bridge.py:46-77` shared settings→env
  map (risk recorded).
- `pyproject.toml:20` `dependencies = []`; `:88` `testpaths`.
- `.gitignore`: `docs/` and `odd/` ignored — this design lives at the tracked
  path `design/`.
- `src/memory_identity.py`, `src/memory_ontology.py` (identity-ontology wave): canonical-key
  rule, registry/merge conflict refusals, structural port adapters, subtype closure, predicate
  schema, relation validation and snapshot round-trip; pinned by
  `tests/test_memory_identity.py` (44 tests) and `tests/test_memory_ontology.py` (30 tests).
- `tests/test_memory_graph.py:150-583`: the test style this design mirrors.
- `tests/test_tools_layout.py`: tracked-layout contract (tools/ contexts).

Registry overlaps — LINK, do not duplicate
(`ai_suite/research/registry/INDEX.md`):

| Registry row | Line | Linked concept |
| --- | --- | --- |
| `agent-memory-retrieval` | `:126` | memory + retrieval layer |
| `engram-memory-layer` | `:127` | persistent memory across sessions |
| `agent-platform-layering` | `:128` | layered agent architecture |
| `lcm-lossless-context` | `:56` | hierarchical summaries → digest |
| `arche` | `:55` | KB/vaults reference architecture |
| `deterministic-context-deltas` | `:160` | append-only deltas, no monolithic rewrite |
| `sqlite-vec-optional-adapter` | `:162` | optional adapter after `register_candidate_source` |
| `judged-scenario-schema` | `:158` | `required_*`/`forbidden_*` card fields |