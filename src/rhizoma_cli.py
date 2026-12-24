"""``rhiz`` — the unified product CLI over the shipped modules.

Spec: ``odd/tasks/rhizoma-rebrand.md``, T1 (S1, S4). One stdlib-only entry
point -- the ``rhiz`` console script (legacy alias ``jai-ctx``, same main) and
``python -m rhizoma_cli`` -- over the
surfaces the repository already ships, so adoption needs no new code:

* ``search`` / ``context`` rank a candidate pool through the
  ``ContextRetrieval`` facade. Standalone (audit-v020 S4): when
  ``localStorePath`` is configured -- environment ``RHIZOMA_LOCAL_STORE_PATH``
  or the settings chain's key, environment first -- the pool is the
  ``local_store.LocalStore`` rows, the same pool the MCP standalone route
  reads and the same term policy, and an unavailable store is a loud remedy,
  never a silent empty. Otherwise the candidates are the wiki rows at
  ``RHIZOMA_WIKI_PATH`` (the shipped default otherwise), scored with the same
  ``candidate_store.keyword_score`` the SQL adapters reproduce; the facade
  ranks them semantically when the environment configures a provider, and the
  keyword fallback ranks them with no API key and no network (the honest
  degradation, reported as ``provider: "keyword"``). A zero-overlap
  query abstains (``[]``), exactly as ``smart_search`` does. ``search`` also
  takes ``--expand`` (product-evolution E3b, S13/S15): it enables the opt-in
  semantic candidate expansion for that invocation only -- the
  ``candidate_expansion`` capability still governs the default (off, and the
  output is then byte-identical to HEAD) -- reading a bounded corpus slice
  from the Engram store (``NAN_ENGRAM_DB`` or the shipped default) and handing
  it, with the expansion limit, to the retriever when a semantic provider is
  configured; without a semantic provider or without an available store the
  output is byte-identical, and no stored rule is ever edited.
* ``remember`` is the validated agent-facing write (p0-cli-integration T1,
  S2-S4): the memory body from a positional argument, ``--content`` or
  piped stdin; ``--type`` one of the shipped functional memory levels;
  ``--provenance`` and ``--scope`` (the same JSON scope shape ``search``
  filters with) with environment-derived defaults; a stdlib secret filter
  that refuses the write before anything is written -- naming the pattern
  categories, never a matched fragment; and an append-only undo journal
  (``<store>.undo.jsonl``) carrying the full inverse payload of every
  write. ``remember --undo`` (T6) replays the inverse of the most recent
  journaled entry -- a write of the journaled prior row for an update, a
  per-key ``LocalStore.delete`` for a new key -- and journals the undo
  itself, so the undo is reversible too. The undo is conditional
  (consolidation T4a, S4): before applying the inverse it compares the key's
  current stored state against the state the journaled write produced and
  refuses on drift -- a key updated, deleted or otherwise changed behind the
  journal's back leaves the store and the journal unchanged (exit 1).
* ``migrate`` (memory-migration T2, S1) imports external memory exports --
  a JSON array of records, JSONL, or Markdown ``## `` sections -- through the
  deterministic adapter (``memory_migration.adapt_batch``) and writes every
  kept record via the remember validation/journal path (secret filter, undo
  journal, the version-1 store's own upsert), so migrated memories are
  indistinguishable from natively remembered ones and undoable. A blank
  record is counted and skipped; a secret-matching record refuses the whole
  migration before anything is written. The run records an import manifest
  as the versioned ``import_manifest`` sidecar kind (``memory_backup``).
  The migration is recoverable (consolidation T4b, S5): a staging marker
  (``<store>.migrate-staging.json``) written before any mutation records the
  run's plan, and ``--resume`` -- or a re-run of the same export -- completes
  an interrupted run whose batched write committed or rolls it back (the undo
  journal returns to its pre-migration line count, verified against the
  plan), so a crash mid-migration leaves the store fully migrated or cleanly
  at the pre-migration state. A journal tail that cannot be decoded as UTF-8
  (a crash landing mid-character) is the same manual-review refusal as a tail
  that does not match the plan -- never a guess.
* ``export-view`` maps records/relations into the ``rhizoma-view/1``
  document through ``memory_view_export.write_graph`` (validated, atomic),
  emits the tiny documented demo graph with ``--demo``, or reads the local
  store's rows read-only through the studio's export seam with ``--store
  PATH`` (or the configured ``localStorePath``) -- the headless bridge the
  GPUI demo's ``--fixture`` consumes (``--store`` and ``--from-file`` /
  ``--demo`` are mutually exclusive). With ``--html PATH`` the same records
  also render as one self-contained static HTML view written atomically to
  PATH (product-evolution E4, S11); without the flag the command is
  unchanged -- the stdout report is byte-identical, and nothing extra is
  written (a read-only view: nothing is written unless ``--html`` names a
  path).
* ``backup`` / ``restore`` are ``memory_backup.create_backup`` /
  ``restore_backup``: deterministic bundles, checksum-verified restores,
  refusal before any byte is written. Standalone (audit-v020 S4): ``--store``
  names a ``LocalStore`` and the operation travels the store's own atomic
  ``backup`` / version-gated ``restore``; with no files named (backup) or no
  ``--target`` (restore) and a configured ``localStorePath``, the configured
  store is what the operation works on -- the config decides, the way it
  decides for the MCP candidate route.
* ``cache stats|verify|compact|reset`` are the four ``cache_maintenance``
  operations over an EmbeddingStore snapshot path.
* ``envelope merge`` parses both envelopes, runs ``merge_envelopes`` and
  reports the counts as data; ``--out`` writes the merged envelope through
  ``write_envelope``, inheriting the *local* envelope's metadata (the merge
  never invents a sender or an instant).
* ``doctor`` is the read-only local-first readiness report (product-evolution
  E2, S9): the resolved provider configuration, the local-only switch, and per
  endpoint whether the base URL is loopback and reachable -- never a
  credential, and the shipped ``local_only_rejection`` text verbatim on stderr
  when the guard rejects a non-loopback endpoint. The effective guard comes
  from the environment chain only; a settings-chain ``localOnly`` is reported
  informatively (``settings_local_only``), never enforced against the
  environment's endpoints. Standalone (audit-v020 S4):
  a ``local_store`` section reports whether ``localStorePath`` is configured,
  from where (``env`` / ``settings``) and whether the store is readable -- the
  same availability check the MCP standalone route makes, reported instead of
  raised; a configured-but-unavailable store is a loud readiness failure, the
  report still emitted.
* ``init`` writes the local-first settings file (E2, S10): embed and rerank on
  loopback, atomically, refusing to overwrite without ``--force`` and refusing
  a remote endpoint while ``RHIZOMA_LOCAL_ONLY`` is on. ``--local-only`` (audit
  backlog B1) turns the guard on for that invocation even when the environment
  does not carry it and writes the settings chain's own ``localOnly`` key, so
  the guarantee is durable for the written file -- no new env family.
* ``capabilities`` is the machine envelope readout (product-evolution E7,
  S23(c)): the resolved capability catalogue for one workspace -- what this
  process would publish, which layer decided each capability, the per-session
  narrowing, the contract fingerprint and the documented limits -- as stable
  JSON on stdout. Informational only: it decides what is offered and never
  grants anything, it is read-only, and it never edits a stored rule.
* ``gaia`` is the opt-in memory caretaker (``odd/tasks/gaia.md`` G2, S1/S2):
  ``provision`` writes the caretaker's settings keys non-destructively (never
  a credential), the operations ``run``/``review``/``cure``/``reorder``/
  ``purge``/``restore``/``expire``/``status``/``trace`` map flags to
  ``gaia.GaiaConfig`` and the engine over a ``local_store.LocalStore``, and
  ``cron --print`` prints a crontab/kron-compatible invocation line without
  touching the user's crontab. The caretaker is opt-in: every operation that
  writes requires the ``gaiaEnabled`` approval (``rhiz gaia provision``, or
  ``RHIZOMA_GAIA_ENABLED``), the optional agent hook is refused under
  ``localOnly`` when its endpoint is not loopback, and the deterministic path
  needs no API key and no network.
* ``studio`` serves the local web UI (audit backlog B4/S7, control center
  audit-v020 S3): a stdlib-only ``http.server`` app bound to loopback (a
  non-loopback host is refused before a socket exists), serving one
  self-contained HTML page and GET-only JSON views over the stored data --
  memory graph, episode explorer, timeline, contradictions, provenance,
  context inspector, backups, retrieval stats, read-only Gaia visibility
  (status/review findings/quarantine/trace/decisions/before-after comparison)
  and retrieval explanations. It is read-only by default: every write method
  is refused with 405. The opt-in admin mode (``--admin``, never default)
  prints a per-session random token to the local console -- never in the JSON
  document, never stored, never re-served -- and gates the only two mutations,
  Gaia plan apply and quarantine restore, through the caretaker's own guards;
  every other write stays refused (405/403).

Contract, in one paragraph: every command prints one stable JSON document on
stdout and nothing else (``search --batch`` prints one JSONL line per request
instead); errors print ``rhiz: <message>`` on stderr with an
empty stdout; exit codes are 0 (success), 1 (runtime or validation error) and
2 (usage). The CLI never prints a credential and starts no network of its own:
the semantic provider exists only when the caller's environment configures
one, and every write validates before it writes and never partial-writes.

Limits, stated so they are not mistaken for coverage
----------------------------------------------------

* ``search``/``context`` candidates come from the wiki notes (or the
  configured standalone LocalStore) only; a caller with its own candidate rows
  keeps using the library API, which accepts them directly.
* The CLI reads the settings file chain for the standalone keys
  (``localStorePath``, ``localOnly``), the capability switches the resolver
  governs (``candidateExpansion``, which ``search``'s expansion default honors)
  and -- T15, consolidation-guarantees wave 3 -- the non-secret provider
  settings keys (``provider``, ``embedBaseUrl``, ``embedModel``,
  ``rerankBaseUrl``, ``rerankModel``, ``timeoutSeconds``, ``maxRetries`` and
  the ``jai*`` family), which feed the provider resolution only where the
  environment is silent for their chain (env beats settings); credentials
  stay environment-only and a credential-shaped settings key is never read.
  The bundled settings example is never read.
* ``backup`` restores only what ``memory_backup`` registers; an unknown sidecar
  version is a loud refusal, never a silent empty.
* ``remember``'s undo journal records the full inverse payload of every
  write; ``remember --undo`` replays the inverse of the most recent entry
  (a write of the journaled prior row for an update, a per-key
  ``LocalStore.delete`` for a new key) and journals the undo itself, so the
  undo is reversible. The undo is conditional (consolidation T4a, S4): it
  compares the key's current stored state against the state the journaled
  write produced and refuses on drift -- a key updated, deleted or otherwise
  changed behind the journal's back leaves the store and the journal
  unchanged (exit 1). The one documented exception: a create-inverse whose
  key is still absent (the journaled write's store write never landed) is
  the reported no-op (``removed: 0``) it has always been.
* ``migrate`` is recoverable (consolidation T4b, S5): a staging marker
  (``<store>.migrate-staging.json``) written before any mutation records the
  run's plan, and ``--resume`` -- or a re-run of the same export -- completes
  an interrupted run whose batched write committed or rolls it back (the undo
  journal returns to its pre-migration line count, verified against the
  plan), so a crash mid-migration leaves the store fully migrated or cleanly
  at the pre-migration state. A journal tail that cannot be decoded as UTF-8
  (a crash landing mid-character) is the same manual-review refusal as a tail
  that does not match the plan -- never a guess.
* This module is a seam, not a second implementation: it adds no ranking, no
  validation and no storage of its own beyond the argument plumbing.
"""

import argparse
import json
import os
import re
import sys
import tempfile
import urllib.error
import urllib.request
from urllib.parse import urlparse
import uuid
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

from candidate_store import keyword_score
from cache_maintenance import (
    CacheMaintenanceError,
    cache_stats,
    compact_cache,
    reset_cache,
    verify_cache,
)
from context_builder import build_context
from memory_stack import FUNCTIONAL_LEVELS
import capabilities
from provider_config import (
    DEFAULT_BASE_URL,
    DEFAULT_EMBED_MODEL,
    DEFAULT_RERANK_MODEL,
    EMBED_API_KEY_CHAIN,
    EMBED_BASE_URL_CHAIN,
    EMBED_MODEL_CHAIN,
    LOCAL_ONLY_CHAIN,
    LOCAL_ONLY_ENV,
    MAX_RETRIES_CHAIN,
    MAX_RETRY_WAIT_CHAIN,
    PROVIDER_CHAIN,
    RERANK_API_KEY_CHAIN,
    RERANK_BASE_URL_CHAIN,
    RERANK_MODEL_CHAIN,
    TIMEOUT_CHAIN,
    is_local_endpoint,
    local_only_rejection,
    resolve_local_only,
    resolve_provider_config,
    resolve_provider_name,
)
from rhizoma import ContextRetrieval, load_wiki, note_terms
from memory_backup import BackupError, create_backup, known_kinds, restore_backup
from memory_envelope import (
    export_envelope,
    merge_envelopes,
    parse_envelope,
    write_envelope,
)
from memory_view_export import (
    SCHEMA_ID,
    export_graph,
    export_store_rows,
    write_graph,
)

# The documented exit codes (S2): 0 success, 1 runtime/validation error,
# 2 usage. The CLI adds no code of its own.
EXIT_OK = 0
EXIT_ERROR = 1
EXIT_USAGE = 2

# The tiny seeded demo graph ``export-view --demo`` emits: two validated
# nodes with explicit instants (the exporter refuses to invent one) and one
# edge between them.
DEMO_NODES = (
    {
        "id": "demo-deployment",
        "kind": "semantic",
        "layer": "L2",
        "title": "Deployment",
        "content": "The product ships as a zero-dependency wheel.",
        "valid_from": "2026-01-01T00:00:00+00:00",
    },
    {
        "id": "demo-scaling",
        "kind": "episodic",
        "layer": "L1",
        "title": "Scaling",
        "content": "The scaling bench measures retrieval latency at size.",
        "valid_from": "2026-01-01T00:00:00+00:00",
    },
)
DEMO_RELATIONS = (
    {
        "id": "rel:demo-deployment->demo-scaling:mentions",
        "from": "demo-deployment",
        "to": "demo-scaling",
        "rel": "mentions",
        "valid_from": "2026-01-01T00:00:00+00:00",
    },
)

# The loopback server and embeddings model the shipped example preset points
# at (``pi/rhizoma/settings.example.json``): ``rhiz init``'s defaults, so the
# bootstrap writes exactly the preset the repository ships. No rerank model
# name ships anywhere in the repository, so ``init`` never invents one: the
# rerank model is the value ``--rerank-model`` passes, or null.
INIT_DEFAULT_BASE_URL = "http://127.0.0.1:8082/v1"
INIT_DEFAULT_EMBED_MODEL = "Qwen3-Embedding-8B-4bit-DWQ"

# The documented standalone LocalStore path (audit-2026-12 S4): the same default
# the studio reads and ``pi/rhizoma/README.md`` documents, where a standalone
# deployment keeps its store. ``rhiz init --local-only`` writes it as
# ``localStorePath`` so the standalone-capable config names a known place to
# point at; the store is created on its first write, so pointing at the default
# before then is coherent.
INIT_DEFAULT_LOCAL_STORE_PATH = "~/.local/share/rhizoma/store.sqlite3"

# The bounded probe timeout for ``doctor``: two seconds, the ceiling the task
# sets, so a dead endpoint costs a moment and never hangs the report.
PROBE_TIMEOUT_SECONDS = 2.0

# Gaia (``odd/tasks/gaia.md`` G2): the opt-in caretaker's configuration family.
# The head is ``RHIZOMA_GAIA_*`` and there is no legacy spelling -- the family
# is new (S1). The settings keys the bridge maps (``gaiaEnabled``,
# ``gaiaStorePath``, ``gaiaStateDir``, ``gaiaBatchSize``, ``gaiaMaxStateBytes``,
# ``gaiaAgentModel``, ``gaiaAgentBaseUrl``) are the settings layer of the same
# chain; the CLI reads flag > env > settings > the engine's documented default.
GAIA_ENABLED_ENV = "RHIZOMA_GAIA_ENABLED"
GAIA_STORE_PATH_ENV = "RHIZOMA_GAIA_STORE_PATH"
GAIA_STATE_DIR_ENV = "RHIZOMA_GAIA_STATE_DIR"
GAIA_BATCH_SIZE_ENV = "RHIZOMA_GAIA_BATCH_SIZE"
GAIA_MAX_STATE_BYTES_ENV = "RHIZOMA_GAIA_MAX_STATE_BYTES"
GAIA_AGENT_MODEL_ENV = "RHIZOMA_GAIA_AGENT_MODEL"
GAIA_AGENT_BASE_URL_ENV = "RHIZOMA_GAIA_AGENT_BASE_URL"
# The agent's credential, never in a settings file: the dedicated variable
# first, then the shared key the extension exports. Resolved, never printed.
GAIA_AGENT_API_KEY_CHAIN: Tuple[str, ...] = (
    "RHIZOMA_GAIA_AGENT_API_KEY",
    "NAN_API_KEY",
)
# The standalone store keys the ``--store`` chain falls back to before the
# engine's documented default (the same file both names).
GAIA_LOCAL_STORE_ENV = "RHIZOMA_LOCAL_STORE_PATH"
GAIA_LOCAL_STORE_KEY = "localStorePath"
# The spellings that turn the gaia opt-in on -- the same asymmetry the
# local-only guard uses: a mistyped value is off, never a crash.
GAIA_TRUTHY = frozenset({"1", "true", "yes", "on"})
# The half-hour schedule ``rhiz gaia cron --print`` suggests by default.
GAIA_DEFAULT_SCHEDULE = "*/30 * * * *"
# The operations that write Gaia state and therefore require the opt-in
# approval. ``status``, ``trace`` and ``cron`` are read-only or print, and
# never gate; ``provision`` is the act of approving itself.
GAIA_GATE_OPS = (
    "review", "cure", "reorder", "purge", "restore", "expire", "run",
)

# Per capability: the base-url, model and credential chains plus the default
# model, the same triples ``provider_config`` resolves from.
_DOCTOR_CHAINS = {
    "embed": (
        EMBED_BASE_URL_CHAIN,
        EMBED_MODEL_CHAIN,
        EMBED_API_KEY_CHAIN,
        DEFAULT_EMBED_MODEL,
    ),
    "rerank": (
        RERANK_BASE_URL_CHAIN,
        RERANK_MODEL_CHAIN,
        RERANK_API_KEY_CHAIN,
        DEFAULT_RERANK_MODEL,
    ),
}

# T15 (consolidation-guarantees wave 3): the non-secret provider settings keys
# the CLI reads from the settings chain, mapped to the environment variable
# each feeds -- the same mapping ``tools/settings/settings_bridge.py`` holds as
# the single source of truth for the bridge. The CLI mirrors the entries here,
# the way it mirrors the gaia family above, because the bridge is not part of
# the installed package. The hard rule: credentials live only in the
# environment. This whitelist is deliberately non-secret -- no API-key-shaped
# key is in it, so a credential-shaped settings key is never read and the
# credential chains stay environment-only.
PROVIDER_SETTINGS_ENV: Dict[str, str] = {
    "provider": "NAN_PROVIDER",
    "embedBaseUrl": "NAN_EMBED_BASE_URL",
    "embedModel": "NAN_EMBED_MODEL",
    "rerankBaseUrl": "NAN_RERANK_BASE_URL",
    "rerankModel": "NAN_RERANK_MODEL",
    "timeoutSeconds": "NAN_TIMEOUT",
    "maxRetries": "NAN_MAX_RETRIES",
    # The generic, vendor-neutral family (the Rhizoma rebrand): the same keys
    # the bridge maps onto the ``RHIZOMA_*`` head of the chains, so a settings
    # file written in either spelling feeds the CLI resolution the same way it
    # feeds the environment, and the generic spelling still wins where both
    # are set (``RHIZOMA_*`` precedes ``NAN_*`` in every chain).
    "jaiProvider": "RHIZOMA_PROVIDER",
    "jaiEmbedBaseUrl": "RHIZOMA_EMBED_BASE_URL",
    "jaiEmbedModel": "RHIZOMA_EMBED_MODEL",
    "jaiRerankBaseUrl": "RHIZOMA_RERANK_BASE_URL",
    "jaiRerankModel": "RHIZOMA_RERANK_MODEL",
    "jaiTimeoutSeconds": "RHIZOMA_TIMEOUT",
    "jaiMaxRetries": "RHIZOMA_MAX_RETRIES",
    "jaiMaxRetryWaitSeconds": "RHIZOMA_MAX_RETRY_WAIT",
}

# The keys whose settings shape is an integer (the bridge's SCHEMA says the
# same, and the shipped example ships integers): a boolean is refused -- the
# bridge refuses it for the same reason -- and anything else is a loud refusal
# naming the key.
_PROVIDER_INTEGER_SETTINGS = frozenset(
    {"timeoutSeconds", "maxRetries", "jaiTimeoutSeconds", "jaiMaxRetries",
     "jaiMaxRetryWaitSeconds"}
)

# Every chain the provider resolution reads, for the per-variable chain lookup
# below and for the ``settings_source`` attribution.
_PROVIDER_CHAINS: Tuple[Tuple[str, ...], ...] = (
    PROVIDER_CHAIN,
    EMBED_BASE_URL_CHAIN,
    EMBED_MODEL_CHAIN,
    RERANK_BASE_URL_CHAIN,
    RERANK_MODEL_CHAIN,
    TIMEOUT_CHAIN,
    MAX_RETRIES_CHAIN,
    MAX_RETRY_WAIT_CHAIN,
)


def _chain_for(env_var: str) -> Tuple[str, ...]:
    """The resolution chain *env_var* belongs to.

    The variable itself alone when no chain names it, so the lookup never
    fails closed: a mapped variable outside the shipped chains still gets the
    environment-silence check, on itself.
    """
    for chain in _PROVIDER_CHAINS:
        if env_var in chain:
            return chain
    return (env_var,)


def _provider_settings_env(
    document: dict,
) -> Tuple[Dict[str, str], Dict[str, str]]:
    """``(merged_env, injected)``: the resolution environment with the
    settings chain's non-secret provider keys folded in, environment first.

    T15 (consolidation-guarantees wave 3): the resolution order is preserved --
    constructor argument > env > settings > default. A settings key feeds the
    same resolution the environment chain feeds (the mapped variable), but only
    where the environment is silent for that variable's chain: any non-blank
    entry of the chain already set in the environment means the environment
    spoke, and the settings key stays out (env beats settings, chain by
    chain). ``null`` and an absent key emit nothing, so a settings file that
    never mentions them resolves byte-identically to the shipped default.

    The hard rule: credentials live only in the environment. The mapping is a
    whitelist of non-secret keys, so a credential-shaped settings key is never
    read; a URL value carrying a userinfo section is a credential in the
    settings file and is refused loudly, exactly as the bridge's
    ``validate_url`` refuses it. A wrong-shaped value is a loud refusal naming
    the key -- the same shape rule the CLI applies to ``localStorePath`` --
    never a silent fall back.

    ``injected`` maps each injected variable back to the settings key that fed
    it, so the doctor report can attribute a settings-carried value honestly.
    """
    merged = dict(os.environ)
    injected: Dict[str, str] = {}
    for key, env_var in PROVIDER_SETTINGS_ENV.items():
        value = document.get(key)
        if value is None:
            continue
        if key in _PROVIDER_INTEGER_SETTINGS:
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValueError(
                    f"settings key '{key}' must be an integer, got "
                    f"{type(value).__name__}"
                )
            value = str(value)
        else:
            if not isinstance(value, str):
                raise ValueError(
                    f"settings key '{key}' must be a string, got "
                    f"{type(value).__name__}"
                )
        value = value.strip()
        if not value:
            # Blank is absent, the shipped convention: the next, more general
            # source decides.
            continue
        if key.endswith("BaseUrl"):
            parsed = urlparse(value)
            if parsed.username is not None or parsed.password is not None:
                raise ValueError(
                    f"settings key '{key}' must not carry a credential. Put "
                    "the key in the environment (the RHIZOMA_*/NAN_* API-key "
                    "chains) instead; expected an http(s) URL without user "
                    "info."
                )
        chain = _chain_for(env_var)
        if any(str(os.environ.get(name) or "").strip() for name in chain):
            # The environment spoke for this chain: env beats settings.
            continue
        merged[env_var] = value
        injected[env_var] = key
    return merged, injected

_EPILOG = """\
Exit codes:
  0  success -- one JSON document on stdout
  1  runtime or validation error -- "rhiz: ..." on stderr, empty stdout
  2  usage error (argparse, or a rejected option combination)

The CLI never prints a credential and starts no network of its own: search
and context rank a candidate pool through the ContextRetrieval facade -- the
LocalStore when localStorePath is configured (standalone, audit-v020 S4), the
wiki notes (RHIZOMA_WIKI_PATH, the shipped default otherwise) -- semantic when
the environment configures a provider, keyword fallback with no API key and
no network. Every write validates before it writes and never partial-writes.

search --batch is the batch read (p0-cli-integration T2/S5): one JSON request
per line on stdin, one JSONL result line per request on stdout -- the same
result shape as a single query -- with per-line error isolation (a bad line is
an error object for that line, never an abort) and the facade and candidate
source resolved once for the whole batch. It is mutually exclusive with
--query and exits 0 when the batch ran, 2 on a usage error.

The gaia caretaker is opt-in: its operations that write require the
gaiaEnabled approval ('rhiz gaia provision' or RHIZOMA_GAIA_ENABLED=1), its
agent hook is refused under localOnly when the endpoint is not loopback, and
its deterministic path needs no API key and no network.

The studio is read-only by default; its admin mode ('rhiz studio --admin') is
opt-in per session: the CLI prints a random token to the local console --
never stored, never logged, never re-served by any endpoint -- and only the
allowlisted Gaia mutations (plan apply, quarantine restore) run with it,
through the caretaker's own guards.

remember is the validated write: its content passes a stdlib secret filter
before anything is written (a credential refuses the write, and the refusal
never echoes it), and every write lands in an append-only undo journal
beside the store with its full inverse payload. ``remember --undo`` replays
the inverse of the most recent journaled entry and journals the undo itself,
so the undo is reversible too -- and it is conditional: it refuses (exit 1)
when the key was updated, deleted or otherwise changed behind the journal's
back, leaving the store and the journal unchanged.

migrate is the recoverable import: a staging marker written before any
mutation records the run's plan, and ``--resume`` (or a re-run of the same
export) completes an interrupted migration whose batch committed or rolls it
back, so a crash leaves the store fully migrated or cleanly at the
pre-migration state.
"""


class _Usage(Exception):
    """A rejected option combination: exit 2, like every argparse refusal."""


# --- input helpers ----------------------------------------------------------------


def _read_json(path: Any) -> Any:
    """One JSON document from *path*; a missing/broken file raises."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _parse_scope(value: Optional[str]) -> Optional[Any]:
    """The ``--scope`` JSON as a mapping, or a loud refusal."""
    if value is None:
        return None
    scope = json.loads(value)
    if not isinstance(scope, dict):
        raise ValueError("--scope must be a JSON object")
    return scope


def _positive_int(value: Optional[int], name: str) -> Optional[int]:
    if value is None:
        return None
    if value < 1:
        raise _Usage(f"--{name} must be a positive integer, got {value}")
    return value


def _keyword_candidates(query: str):
    """``(facade, rows)``: the wiki's notes scored as keyword candidates.

    The rows carry the four keys ``smart_search``'s keyword branch reads --
    ``id``, ``title``, ``content``, ``keyword_score`` -- scored with the same
    ``candidate_store.keyword_score`` the SQL adapters reproduce, so the CLI's
    offline ranking is the shipped ranking, not a second one.
    """
    facade = ContextRetrieval()
    return facade, _keyword_rows(facade, query)


def _keyword_rows(facade: Any, query: str) -> List[Any]:
    """The wiki's notes scored as keyword candidates for *query*.

    The rows carry the four keys ``smart_search``'s keyword branch reads --
    ``id``, ``title``, ``content``, ``keyword_score`` -- scored with the same
    ``candidate_store.keyword_score`` the SQL adapters reproduce, so the CLI's
    offline ranking is the shipped ranking, not a second one.
    """
    notes = load_wiki(facade.wiki_path)
    terms = note_terms(query)
    rows: List[Any] = []
    for note in notes:
        title = str(note.get("title") or "")
        content = str(note.get("content") or "")
        rows.append(
            {
                "id": note.get("id"),
                "title": title,
                "content": content,
                "keyword_score": keyword_score(terms, title, content),
            }
        )
    return rows


def _candidate_rows(query: str):
    """``(facade, rows)``: the candidate rows ``search``/``context`` rank.

    Standalone uniformity (audit-v020 S4): a configured LocalStore (environment
    or settings chain) is the candidate source -- the pool the MCP standalone
    route reads; otherwise the wiki notes, exactly as before.
    """
    store_path, _source = _resolve_local_store_path()
    if store_path is not None:
        return ContextRetrieval(), _local_store_candidate_rows(query, store_path)
    return _keyword_candidates(query)


def _emit(payload: Any) -> None:
    """The one stable JSON document on stdout."""
    sys.stdout.write(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")


def _first_env_value(
    chain: Tuple[str, ...],
    default: Optional[str] = None,
    source: Optional[Mapping[str, str]] = None,
) -> Tuple[Optional[str], Optional[str]]:
    """``(variable, value)`` of the first non-blank entry of *chain*.

    Mirrors ``provider_config._first_set`` -- blank is absent, the chain order
    is the contract -- so the doctor report quotes the same value the resolver
    would read when the resolver itself refused to return one (the local-only
    guard raising inside ``resolve_provider_config``). *source* is the mapping
    to read (the process environment by default); the doctor passes the merged
    resolution environment so the report mirrors what the resolver saw.
    """
    mapping = os.environ if source is None else source
    for name in chain:
        raw = mapping.get(name)
        if raw is None:
            continue
        value = str(raw).strip()
        if value:
            return name, value
    return None, default


def _probe_endpoint(base_url: str, api_key: Optional[str]) -> Tuple[bool, str]:
    """One bounded GET to ``{base_url}/models``: ``(reachable, detail)``.

    The credential rides only in the request header and is never rendered: the
    detail quotes the HTTP status or the error type and message, never the key.
    A probe failure is data -- ``reachable: false`` with the reason -- never a
    crash and never an exit code of its own (S9: the exit rule is the
    local-only one).
    """
    url = base_url.rstrip("/") + "/models"
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    request = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(
            request, timeout=PROBE_TIMEOUT_SECONDS
        ) as response:
            return True, f"probe: HTTP {response.status}"
    except urllib.error.HTTPError as exc:
        return False, f"probe: HTTP {exc.code}"
    except Exception as exc:  # URLError, timeout, DNS, anything: a report line
        detail = f"probe: {type(exc).__name__}"
        text = str(exc).strip()
        if text:
            detail = f"{detail}: {text}"
        return False, detail[:160]


def _default_settings_path() -> Path:
    """The settings path the shipped product reads first.

    The extension's ``settingsPath()`` honours the ``RHIZOMA_SETTINGS``
    override (legacy ``SMART_RETRIEVAL_SETTINGS``) before
    ``~/.pi/agent/rhizoma.json``, so ``rhiz init`` without ``--path`` writes
    exactly the file the product would read first -- never the bundled example.
    """
    for name in ("RHIZOMA_SETTINGS", "SMART_RETRIEVAL_SETTINGS"):
        raw = os.environ.get(name)
        if raw is not None and str(raw).strip():
            return Path(str(raw).strip()).expanduser()
    return Path.home() / ".pi" / "agent" / "rhizoma.json"


# --- standalone resolution (audit-v020 S4): one config, three surfaces --------


def _standalone_settings_document() -> Tuple[dict, Optional[str]]:
    """``(document, path)`` of the global settings file the standalone keys
    resolve from, or ``({}, None)`` when the chain finds nothing.

    The chain is the resolver's own (``src/capabilities.py``): the
    ``RHIZOMA_SETTINGS`` override (legacy ``SMART_RETRIEVAL_SETTINGS``)
    replaces the whole chain, otherwise the shipped three-file chain under
    ``~/.pi/agent/``, first existing file wins -- the same order the Pi
    extension's ``settingsPath()`` reads, minus the bundled example (a
    template, never user config). Reusing the resolver's own path list and
    reader keeps one chain with one malformed-file rule (loud, naming the
    path) instead of a second one that could drift.
    """
    for path in capabilities._global_paths(os.environ):
        data = capabilities._load_settings(path)
        if data is not None:
            return data, path
    return {}, None


def _resolve_local_store_path() -> Tuple[Optional[str], Optional[str]]:
    """``(path, source)`` of the configured standalone LocalStore, or ``(None, None)``.

    Standalone uniformity (audit-v020 S4): the environment head first
    (``RHIZOMA_LOCAL_STORE_PATH``, expanded, blank is absent --
    ``sources.resolve_local_store_path``, the same resolution the MCP
    standalone route uses), then the settings chain's ``localStorePath`` --
    the key ``tools/settings/settings_bridge.py`` maps to that variable, so
    Pi and CLI resolve one config. A non-string value in a settings file is a
    loud refusal naming the key, never a silent fall back.
    """
    from sources import resolve_local_store_path

    env_path = resolve_local_store_path(os.environ)
    if env_path:
        return env_path, "env"
    document, _settings_path = _standalone_settings_document()
    value = document.get("localStorePath")
    if value is None:
        return None, None
    if not isinstance(value, str):
        raise ValueError(
            f"settings key 'localStorePath' must be a string, got "
            f"{type(value).__name__}"
        )
    value = value.strip()
    if not value:
        return None, None
    return os.path.expanduser(value), "settings"


def _settings_local_only(document: dict) -> bool:
    """The settings chain's ``localOnly`` guard, validated.

    ``null``/absent is off (the shipped default); a boolean is the decision;
    any other shape is a loud refusal naming the key. The bridge maps this key
    to ``RHIZOMA_LOCAL_ONLY``, so the doctor report reads one guard from both
    surfaces.
    """
    value = document.get("localOnly")
    if value is None:
        return False
    if not isinstance(value, bool):
        raise ValueError(
            f"settings key 'localOnly' must be a boolean, got "
            f"{type(value).__name__}"
        )
    return value


def _standalone_remedy(path: str, reason: str) -> str:
    """The loud remedy for an unavailable standalone LocalStore.

    Names the configured path and the ways out -- the same contract the MCP
    standalone route has (``standalone_unavailable_message`` in
    ``tools/mcp/rhizoma_mcp.py``): an unavailable configured store is never a
    silent empty.
    """
    return (
        f"standalone local store is unavailable: {reason}. Seed the local "
        f"store at {path}, or point localStorePath / "
        f"RHIZOMA_LOCAL_STORE_PATH at a readable version-1 or version-2 "
        f"store, or unset it "
        "to fall back to the wiki notes (CLI) / Engram (MCP)."
    )


def _local_store_report(store_path: Optional[str], store_source: Optional[str]) -> Dict[str, Any]:
    """The standalone LocalStore section of the doctor report, as data.

    Standalone uniformity (audit-v020 S4): the same availability check the MCP
    standalone route makes (``LocalStoreCandidateStore.is_available``),
    reported instead of raised -- configured, the resolved path and where it
    came from, whether the store is readable, its row count and schema version,
    and the reason when it is not. Read-only: ``stats()`` never mutates the
    store.
    """
    if store_path is None:
        return {
            "configured": False,
            "path": None,
            "source": None,
            "available": None,
            "observations": None,
            "schema_version": None,
            "detail": (
                "not configured: no localStorePath / RHIZOMA_LOCAL_STORE_PATH; "
                "the CLI ranks the wiki notes and the MCP candidate path reads "
                "Engram"
            ),
        }
    import local_store

    def _unavailable(detail: str) -> Dict[str, Any]:
        return {
            "configured": True,
            "path": store_path,
            "source": store_source,
            "available": False,
            "observations": None,
            "schema_version": None,
            "detail": detail,
        }

    try:
        stats = local_store.LocalStore(store_path).stats()
    except ValueError as exc:
        return _unavailable(str(exc))
    except Exception as exc:  # a damaged file is data, never a crash
        return _unavailable(f"{type(exc).__name__}: {exc}")
    if not stats.present:
        return _unavailable(f"no store file at {store_path}")
    if stats.schema_version not in local_store.SUPPORTED_SCHEMA_VERSIONS:
        return _unavailable(
            f"unsupported version {stats.schema_version!r}; this build reads "
            f"versions "
            f"{', '.join(str(v) for v in local_store.SUPPORTED_SCHEMA_VERSIONS)}"
        )
    return {
        "configured": True,
        "path": store_path,
        "source": store_source,
        "available": True,
        "observations": stats.rows,
        "schema_version": stats.schema_version,
        "detail": "read-only check passed",
    }


def _canonical_observation_tags(obs) -> Tuple[str, ...]:
    """The canonical tag slugs of one stored observation, in store order.

    perf-040 S3 follow-up: the standalone candidate path maps
    ``Observation.tags`` through the shared slug normalization
    (``candidate_store.normalize_tag_slug``, imported, never restated), so
    both transports -- this CLI path and the MCP standalone route -- carry
    canonical slugs on the ``Candidate``, the same canonicalization the
    store's facet index applies. Empty slugs (punctuation-only tags) are not
    tags and are skipped, duplicates collapse in order, and an observation
    without tags maps to the empty tuple, so its rows keep the exact
    historical shape.
    """
    import candidate_store

    slugs: List[str] = []
    seen: set = set()
    for tag in obs.tags or ():
        slug = candidate_store.normalize_tag_slug(tag)
        if slug and slug not in seen:
            seen.add(slug)
            slugs.append(slug)
    return tuple(slugs)


def _local_store_candidate_rows(query: str, store_path: str) -> List[Dict[str, Any]]:
    """The standalone candidate rows for *query*, with the MCP route's policy.

    Standalone uniformity (audit-v020 S4): the same rows the MCP standalone
    route scores -- ``local_store.LocalStore`` observations scored with
    ``candidate_store.query_terms``/``keyword_score``, the one term policy the
    SQL adapters reproduce -- ranked best-first, stable on ties. Unlike the
    MCP route the rows are not trimmed here: the facade trims to ``top_k``
    after the ranking stages, and a wider pool is exactly what the MCP route's
    pool-width over-fetch exists for. An unavailable store is the loud remedy,
    never an empty list.

    Deterministic TAG facets (perf-040 S3): ``#tag`` tokens are parsed out of
    the query with the core parser before any scoring runs -- the tokens never
    reach ``query_terms`` -- and the scan is restricted to the tagged subset
    through the store's derived facet index, so a tagged query scores the
    subset, never the whole store. The rows carry the observations' canonical
    tag slugs (perf-040 S3 follow-up), mapped through the shared
    ``candidate_store.normalize_tag_slug`` like the MCP standalone route, so
    the core's pre-ranking filter sees the same subset the scan did. A
    tag-free query keeps the historical whole-store read, byte for byte.
    """
    import local_store
    from candidate_store import Candidate, candidate_row, query_terms
    from rhizoma_core import parse_query_tags

    store = local_store.LocalStore(store_path)
    try:
        stats = store.stats()
    except ValueError as exc:
        raise ValueError(_standalone_remedy(store_path, str(exc))) from None
    except Exception as exc:  # a damaged file is the loud remedy, never a crash
        raise ValueError(
            _standalone_remedy(store_path, f"{type(exc).__name__}: {exc}")
        ) from None
    if not stats.present:
        raise ValueError(
            _standalone_remedy(store_path, f"no store file at {store_path}")
        )
    if stats.schema_version not in local_store.SUPPORTED_SCHEMA_VERSIONS:
        raise ValueError(
            _standalone_remedy(
                store_path,
                f"unsupported version {stats.schema_version!r}; this build "
                f"reads versions "
                f"{', '.join(str(v) for v in local_store.SUPPORTED_SCHEMA_VERSIONS)}",
            )
        )
    semantic_query, query_tags = parse_query_tags(query)
    terms = query_terms(semantic_query)
    try:
        if query_tags:
            # The deterministic facet filter (perf-040 S3): the scan is
            # restricted to the tagged subset before any scoring runs.
            keys = store.keys_for_tags(query_tags)
            stored = store.observations(keys=sorted(keys))
        else:
            stored = store.observations()
    except Exception as exc:
        raise ValueError(
            _standalone_remedy(store_path, f"{type(exc).__name__}: {exc}")
        ) from None
    scored: List[Tuple[Dict[str, Any], int]] = []
    for position, obs in enumerate(stored):
        score = keyword_score(terms, obs.title or "", obs.content or "")
        if score <= 0.0:
            continue
        scored.append(
            (
                candidate_row(
                    Candidate(
                        id=obs.id,
                        title=obs.title,
                        content=obs.content,
                        score=score,
                        tags=_canonical_observation_tags(obs),
                    )
                ),
                position,
            )
        )
    scored.sort(key=lambda pair: (-pair[0]["keyword_score"], pair[1]))
    return [row for row, _ in scored]


# --- the commands --------------------------------------------------------------------


def _resolve_expansion(expand_flag: bool) -> Tuple[Optional[Any], Optional[int]]:
    """The opt-in expansion corpus for one invocation, or ``(None, None)``.

    Product-evolution E3b, S13/S15: the capability switch governs the default
    (off: the corpus is never read and the ranking is exactly the plain one);
    ``--expand`` enables the same expansion for this invocation only and never
    edits any stored rule. The corpus is the shipped read-only Engram store's
    bounded slice; a store that is not available costs the expansion, never
    the query.
    """
    expand = bool(expand_flag) or capabilities.is_candidate_expansion_enabled(
        env=os.environ
    )
    if not expand:
        return None, None
    from sources import (
        EngramSource,
        resolve_expansion_limit,
        resolve_expansion_pool,
    )

    source = EngramSource(db_path=os.environ.get("NAN_ENGRAM_DB") or None)
    if not source.is_available():
        return None, None
    return (
        source.corpus(resolve_expansion_pool(os.environ)),
        resolve_expansion_limit(os.environ),
    )


def _execute_search(
    facade: Any,
    rows: List[Any],
    query: str,
    top_k: Optional[int],
    scope: Optional[Any],
    expansion: Tuple[Optional[Any], Optional[int]],
) -> Any:
    """The ranked results for one query: the one shape ``search`` emits.

    The expansion arguments travel to the shipped retriever directly: the
    facade's ``search`` seam does not carry them, and it delegates
    ``smart_search`` verbatim anyway.
    """
    expansion_corpus, expansion_limit = expansion
    if expansion_corpus is None:
        return facade.search(
            query, keyword_results=rows, top_k=top_k, scope=scope
        )
    return facade.retrieval.smart_search(
        query,
        keyword_results=rows,
        top_k=top_k,
        scope=scope,
        expansion_corpus=expansion_corpus,
        expansion_limit=expansion_limit,
    )


def _cmd_search(args: argparse.Namespace) -> int:
    if args.batch:
        return _cmd_search_batch(args)
    if not args.query:
        raise _Usage(
            "search requires --query (or --batch to read JSONL queries from "
            "stdin)"
        )
    scope = _parse_scope(args.scope)
    top_k = _positive_int(args.top_k, "top-k")
    facade, rows = _candidate_rows(args.query)
    results = _execute_search(
        facade, rows, args.query, top_k, scope, _resolve_expansion(args.expand)
    )
    _emit(results)
    return EXIT_OK


def _redact_env_secrets(text: str) -> str:
    """*text* with every credential value the environment carries masked.

    Batch error isolation must never echo a secret: an exception message can
    quote the environment, so every non-blank value of a credential-shaped
    variable (``*API_KEY*``, ``*TOKEN*``, ``*SECRET*``, ``*PASSWORD*``, at
    least six characters -- shorter values are not credentials to mask) is
    replaced with ``[redacted]`` before it reaches stdout.
    """
    for name, value in os.environ.items():
        if len(value) < 6:
            continue
        if not any(
            hint in name.upper()
            for hint in ("API_KEY", "TOKEN", "SECRET", "PASSWORD")
        ):
            continue
        text = text.replace(value, "[redacted]")
    return text


def _batch_search_line(
    lineno: int,
    line: str,
    facade: Any,
    store_path: Optional[str],
    expansion: Tuple[Optional[Any], Optional[int]],
    default_top_k: Optional[int],
    default_scope: Optional[Any],
) -> Dict[str, Any]:
    """One stdin line as one JSONL result: ``{"query", "results"}`` or an error.

    The result list is the exact shape the single-query ``search`` emits, so a
    batch line and a single-query response are interchangeable. A malformed
    line, a request without a usable query, or a failing query is an error
    object for that line -- ``{"line": n, "error": "..."}`` with the message
    credential-redacted -- and the batch continues; the line number is the
    input line, so a caller can map every output line back to its request.
    """
    try:
        request = json.loads(line)
    except ValueError as exc:
        return {
            "line": lineno,
            "error": _redact_env_secrets(f"invalid JSON: {exc}"),
        }
    if not isinstance(request, dict):
        return {"line": lineno, "error": "each line must be a JSON object"}
    query = request.get("query")
    if not isinstance(query, str) or not query.strip():
        return {
            "line": lineno,
            "error": "each request needs a non-empty string 'query'",
        }
    raw_top_k = request.get("top_k")
    try:
        top_k = (
            default_top_k if raw_top_k is None else _positive_int(raw_top_k, "top_k")
        )
    except _Usage as exc:
        return {"line": lineno, "error": str(exc)}
    scope = request.get("scope")
    if scope is None:
        scope = default_scope
    if scope is not None and not isinstance(scope, dict):
        return {"line": lineno, "error": "'scope' must be a JSON object"}
    try:
        rows = (
            _local_store_candidate_rows(query, store_path)
            if store_path is not None
            else _keyword_rows(facade, query)
        )
        results = _execute_search(facade, rows, query, top_k, scope, expansion)
    except Exception as exc:  # per-line isolation: a failing query is data
        return {
            "line": lineno,
            "error": _redact_env_secrets(f"{type(exc).__name__}: {exc}"),
        }
    return {"query": query, "results": results}


def _cmd_search_batch(args: argparse.Namespace) -> int:
    """``search --batch``: JSONL requests on stdin, JSONL results on stdout.

    The batch read mode (p0-cli-integration T2, S5): one process for many
    queries, so an unattended agent never pays a process startup per query.
    The candidate source and the facade resolve once, the expansion corpus
    (when enabled) resolves once, and every non-blank stdin line is one
    request -- ``{"query": "...", optional "top_k" and "scope"}``, with the
    command's ``--top-k``/``--scope`` as the defaults for lines that omit
    them. Per-line failures are error objects for that line and the batch
    continues; the batch exits 0 when it ran, whatever the lines reported,
    and 2 on a usage error (``--batch`` with ``--query``, or no stdin).
    """
    if args.query:
        raise _Usage(
            "--batch reads queries from stdin and cannot be combined with "
            "--query"
        )
    isatty = getattr(sys.stdin, "isatty", None)
    if callable(isatty) and isatty():
        raise _Usage(
            "--batch reads JSONL queries from stdin; no stdin was provided"
        )
    raw = sys.stdin.read()
    default_top_k = _positive_int(args.top_k, "top-k")
    default_scope = _parse_scope(args.scope)
    store_path, _source = _resolve_local_store_path()
    facade = ContextRetrieval()
    expansion = _resolve_expansion(args.expand)
    for lineno, line in enumerate(raw.splitlines(), start=1):
        if not line.strip():
            continue
        payload = _batch_search_line(
            lineno,
            line,
            facade,
            store_path,
            expansion,
            default_top_k,
            default_scope,
        )
        sys.stdout.write(json.dumps(payload, ensure_ascii=False) + "\n")
    return EXIT_OK


def _cmd_context(args: argparse.Namespace) -> int:
    scope = _parse_scope(args.scope)
    top_k = _positive_int(args.top_k, "top-k")
    facade, rows = _candidate_rows(args.query)
    results = facade.search(args.query, keyword_results=rows, top_k=top_k, scope=scope)
    # The same bundle path the MCP tool and the settings bridge travel:
    # search results packed through context_builder.build_context.
    bundle = build_context(results, max_tokens=args.max_tokens)
    _emit(
        {
            "text": bundle.text,
            "items": bundle.items,
            "dropped": bundle.dropped,
            "tokens_used": bundle.tokens_used,
            "max_tokens": bundle.max_tokens,
        }
    )
    return EXIT_OK


def _cmd_export_view(args: argparse.Namespace) -> int:
    if args.store is not None and (args.from_file or args.demo):
        raise _Usage(
            "export-view --store is mutually exclusive with --from-file and "
            "--demo: name the store or the records, not both"
        )
    store_path: Optional[str] = None
    if args.demo:
        nodes, relations = DEMO_NODES, DEMO_RELATIONS
    elif args.from_file:
        nodes = _read_json(args.from_file)
        if not isinstance(nodes, list):
            raise ValueError("--from-file must contain a JSON array of records")
        relations: Any = []
        if args.relations_file:
            relations = _read_json(args.relations_file)
            if not isinstance(relations, list):
                raise ValueError(
                    "--relations-file must contain a JSON array of relations"
                )
    else:
        # The headless store bridge (the GPUI demo's --fixture source): the
        # store's rows travel the same additive seam Studio's export route
        # uses -- SqliteStoreView reads mode=ro and never writes, and
        # export_store_rows feeds export_graph's own validation. With no
        # --store, the configured localStorePath decides (the standalone
        # uniformity the backup/restore verbs use).
        if args.store is not None:
            store_path = os.path.expanduser(str(args.store))
        else:
            store_path, _source = _resolve_local_store_path()
        if store_path is None:
            raise _Usage(
                "export-view needs a source: --from-file (a records JSON "
                "array), --demo (the tiny seeded graph), --store PATH, or a "
                "configured localStorePath (RHIZOMA_LOCAL_STORE_PATH or the "
                "settings chain)"
            )
        # A mistyped --store path must not be indistinguishable from an
        # empty store at the CLI surface (the empty-document convention
        # itself stays): warn loudly, and the receipt carries the additive
        # `store_existed` key.
        store_existed = os.path.exists(store_path)
        if not store_existed:
            sys.stderr.write(
                f"warning: store {store_path} does not exist; "
                "exporting an empty document\n"
            )
        from studio import SqliteStoreView

        rows = SqliteStoreView(store_path).rows()
        graph = export_store_rows(rows, now=datetime.now(timezone.utc))
        nodes, relations = graph["nodes"], graph["edges"]
    # Validate first (export_graph raises before any file exists), then write
    # atomically through the module's own writer.
    graph = export_graph(nodes, relations)
    target = write_graph(args.out, nodes, relations)
    if args.html:
        # The static view is opt-in (product-evolution E4, S11): the lazy
        # import keeps the module off the default path, and the report below
        # stays byte-identical with or without the flag.
        from memory_view_html import write_html

        write_html(args.html, nodes, relations)
    receipt: Dict[str, Any] = {
        "out": str(target),
        "schema": graph["schema"],
        "nodes": len(graph["nodes"]),
        "edges": len(graph["edges"]),
    }
    if store_path is not None:
        receipt["store"] = store_path
        receipt["store_existed"] = store_existed
    _emit(receipt)
    return EXIT_OK


def _cmd_backup(args: argparse.Namespace) -> int:
    store_path = args.store
    if store_path is not None and args.files:
        raise _Usage(
            "--store and source files are mutually exclusive: name the store "
            "or the files to pack, not both"
        )
    if store_path is None and not args.files:
        # Standalone uniformity (audit-v020 S4): with localStorePath configured
        # (environment or settings chain) and no files named, the configured
        # store is what backup packs -- the config decides, the way it decides
        # for the MCP candidate route.
        store_path, _source = _resolve_local_store_path()
    if store_path is None and not args.files:
        raise _Usage(
            "backup needs the source files, --store PATH, or a configured "
            "localStorePath (RHIZOMA_LOCAL_STORE_PATH or the settings chain)"
        )
    if store_path is not None:
        # The store's own atomic backup through the sqlite3 backup API: the
        # source is never mutated and the copy carries the same schema version.
        from local_store import SCHEMA_VERSION, LocalStore

        resolved = os.path.expanduser(store_path)
        dest = LocalStore(resolved).backup(args.out)
        _emit(
            {
                "mode": "local_store",
                "store": resolved,
                "out": str(dest),
                "schema_version": SCHEMA_VERSION,
            }
        )
        return EXIT_OK
    created_at = args.created_at
    if not created_at:
        created_at = datetime.now(timezone.utc).isoformat()
    manifest = create_backup(args.files, args.out, created_at=created_at)
    _emit(asdict(manifest))
    return EXIT_OK


def _cmd_restore(args: argparse.Namespace) -> int:
    store_path = args.store
    if store_path is not None and args.target:
        raise _Usage(
            "--store and --target are mutually exclusive: restore into the "
            "store or unpack the bundle into a directory, not both"
        )
    if store_path is not None and args.overwrite:
        raise _Usage(
            "--overwrite applies to file-mode restore only: the store restore "
            "replaces the contents atomically by design"
        )
    if store_path is None and args.target is None:
        # Standalone uniformity (audit-v020 S4): with localStorePath configured
        # the configured store is the restore target, without a flag.
        store_path, _source = _resolve_local_store_path()
    if store_path is None and args.target is None:
        raise _Usage(
            "restore needs --target (file mode), --store PATH, or a configured "
            "localStorePath (RHIZOMA_LOCAL_STORE_PATH or the settings chain)"
        )
    if store_path is not None:
        # The store's own restore: validated before a single byte is written,
        # version-gated, and atomic; a refused restore leaves the store as it
        # was.
        from local_store import LocalStore

        report = LocalStore(os.path.expanduser(store_path)).restore(args.bundle)
        _emit({"mode": "local_store", **asdict(report)})
        return EXIT_OK
    report = restore_backup(args.bundle, args.target, overwrite=args.overwrite)
    _emit(asdict(report))
    return EXIT_OK


def _cmd_cache(args: argparse.Namespace) -> int:
    if args.operation == "stats":
        report = cache_stats(args.path)
    elif args.operation == "verify":
        report = verify_cache(args.path)
    elif args.operation == "compact":
        report = compact_cache(args.path)
    else:
        report = reset_cache(args.path, backup_path=args.backup)
    _emit(asdict(report))
    return EXIT_OK


def _cmd_envelope(args: argparse.Namespace) -> int:
    local = parse_envelope(_read_json(args.local))
    incoming = parse_envelope(_read_json(args.incoming))
    report = merge_envelopes(local, incoming)
    payload = asdict(report)
    if args.out:
        # The merged envelope's metadata is the local envelope's: the merge
        # never invents a sender or an instant, and the local side is the base
        # the merge keeps (conflicts keep local, incoming preserved).
        merged = export_envelope(
            report.records,
            report.relations,
            agent=local.agent,
            created_at=local.created_at,
            scope=local.scope,
        )
        target = write_envelope(args.out, merged)
        payload["out"] = str(target)
    _emit(payload)
    return EXIT_OK


def _cmd_doctor(args: argparse.Namespace) -> int:
    """``rhiz doctor`` -- the read-only local-first readiness report (S9).

    Resolves the provider configuration with the shipped
    ``resolve_provider_config`` and the local-only guard with
    ``resolve_local_only``. T15 (consolidation-guarantees wave 3): the
    provider resolution reads the environment chain and the settings chain's
    non-secret provider keys (``PROVIDER_SETTINGS_ENV``), environment first --
    constructor > env > settings > default, a settings key feeding the
    resolution only where the environment is silent for its chain -- and the
    report says where the configuration came from (``settings_source``).
    Credentials stay environment-only: a credential-shaped settings key is
    never read. The environment chain decides the effective guard (B1: an
    explicit ``false`` wins, blank is absent), and a settings-chain
    ``localOnly`` is reported informatively (``settings_local_only``), never
    enforced against the endpoints: the guard reads the environment only
    (documented design), so a settings-carried guard must not fail doctor on
    endpoints it never sees -- a fresh install with the shipped preset stays
    green. The settings request is noted as an issue when the environment is
    silent, telling the operator how to make it take effect. Reports per
    endpoint whether the base URL is loopback and -- unless ``--no-probe`` --
    reachable, and reports the standalone LocalStore section: whether
    ``localStorePath`` (environment or settings chain) is configured, from
    where, and whether the store is readable -- the same availability check
    the MCP standalone route makes, reported instead of raised.

    Exit codes: 0 when ``ok``; 1 when ``RHIZOMA_LOCAL_ONLY`` is on and any
    endpoint base URL is not loopback -- stderr then carries the exact
    ``local_only_rejection`` text verbatim (the shipped guard's message when
    the guard fired, the report rule's own when it did not) -- or when a
    configured standalone store is unavailable, stderr then carrying the loud
    remedy; 2 on usage. Unlike every other command's error path, the report
    JSON is emitted even when the guard rejects, and the rejection rides on
    stderr without the ``rhiz: `` wrapper because S9 pins the exact shipped
    sentence.
    """
    settings_document, _settings_path = _standalone_settings_document()
    # T15 (consolidation-guarantees wave 3): the settings chain's non-secret
    # provider keys fold into the resolution environment, environment first --
    # constructor > env > settings > default, env beats settings chain by
    # chain. The local-only guard below stays environment-only (the settings
    # chain never enforces the guard; it is reported informatively).
    provider_env, provider_injected = _provider_settings_env(settings_document)
    # audit-v020 S4 + B1: the environment chain decides the effective guard
    # whenever it carries an explicit value -- an explicit ``false`` wins, blank
    # is absent (``resolve_local_only`` answers False for both an unset chain
    # and an explicit ``false``, so a bare OR would let the settings chain
    # silently override an explicit RHIZOMA_LOCAL_ONLY=false).
    # install.sh closure: the settings chain NEVER enforces the guard. The
    # guard reads the environment only (documented design), so a
    # settings-carried ``localOnly`` is reported informatively
    # (``settings_local_only`` + the issue note below), never against the
    # endpoints -- a fresh install with the shipped preset
    # (localOnly:true + loopback endpoints in the settings file, env silent)
    # stays green.
    _guard_name, _guard_value = _first_env_value(LOCAL_ONLY_CHAIN, None)
    local_only = (
        resolve_local_only(os.environ) if _guard_name is not None else False
    )
    settings_local_only = _settings_local_only(settings_document)
    provider = resolve_provider_name(provider_env)

    rejection: Optional[str] = None
    config = None
    try:
        config = resolve_provider_config(provider_env)
    except ValueError as exc:
        # The shipped local-only guard fired: a configured endpoint is not
        # loopback. Its message is the exact ``local_only_rejection`` text S9
        # requires on stderr; any other ValueError is a real validation error
        # and travels the usual ``rhiz: ...`` path.
        if not (local_only and str(exc).startswith("local-only mode")):
            raise
        rejection = str(exc)

    endpoints: dict = {}
    violations: List[str] = []
    for capability, (url_chain, model_chain, key_chain, default_model) in (
        _DOCTOR_CHAINS.items()
    ):
        if config is not None:
            url = getattr(config, f"{capability}_base_url")
            model = getattr(config, f"{capability}_model")
            api_key = getattr(config, f"{capability}_api_key")
        else:
            # The guard refused resolution, so the report mirrors the chains
            # the resolver reads (same normalization: first non-blank, trailing
            # slash stripped, shipped defaults last). The credential chain
            # reads the process environment: the hard rule keeps credentials
            # out of the settings fold, so the merged environment carries no
            # credential variable to read.
            _name, url = _first_env_value(url_chain, DEFAULT_BASE_URL, provider_env)
            url = url.rstrip("/")
            _model_name, model = _first_env_value(model_chain, default_model, provider_env)
            _key_name, api_key = _first_env_value(key_chain, None)
        loopback = is_local_endpoint(url)
        if args.no_probe:
            reachable: Optional[bool] = None
            detail = "probe skipped (--no-probe)"
        else:
            reachable, detail = _probe_endpoint(url, api_key)
        endpoints[capability] = {
            "base_url": url,
            "model": model,
            "loopback": loopback,
            "reachable": reachable,
            "detail": detail,
        }
        if local_only and not loopback and rejection is None:
            # The resolver's guard fires only when it sees the guard on (the
            # environment); the report rule is wider: any non-loopback endpoint
            # while the guard is on -- including a settings-carried guard over
            # an environment-set URL, which the resolver never saw. Attribute
            # the URL's origin honestly (B1): a URL some chain entry set is
            # "set by <variable>", a URL the settings chain fed is "set by the
            # settings chain's <key>", and neither is "the unconfigured default".
            _origin_name, _origin_value = _first_env_value(url_chain, None, provider_env)
            if _origin_name is not None and _origin_name in provider_injected:
                _origin = f"set by the settings chain's {provider_injected[_origin_name]}"
            elif _origin_name is not None:
                _origin = f"set by {_origin_name}"
            else:
                _origin = "the unconfigured default"
            violations.append(
                local_only_rejection(
                    capability,
                    f"{capability}_base_url",
                    url,
                    _origin,
                    url_chain[0],
                )
            )
    if violations:
        rejection = " ".join(violations)

    # audit-v020 S4: the standalone LocalStore section -- the same availability
    # check the MCP standalone route makes, reported instead of raised. A
    # configured-but-unavailable store is a loud readiness failure.
    store_path, store_source = _resolve_local_store_path()
    local_store_report = _local_store_report(store_path, store_source)
    store_issue: Optional[str] = None
    if local_store_report["configured"] and not local_store_report["available"]:
        store_issue = _standalone_remedy(store_path, local_store_report["detail"])

    # T15: where the provider configuration came from. ``env`` when no
    # settings key fed the resolution (today's value, byte-identical),
    # ``settings`` when settings fed it and the environment was silent for
    # every provider chain, ``env+settings`` when both contributed.
    if not provider_injected:
        settings_source = "env"
    elif any(
        str(os.environ.get(name) or "").strip()
        for chain in _PROVIDER_CHAINS
        for name in chain
    ):
        settings_source = "env+settings"
    else:
        settings_source = "settings"

    issues = [
        "the rhiz CLI resolves provider configuration from the environment "
        "(RHIZOMA_* > JAI_CTX_* > NAN_* > defaults) and the settings file "
        "chain's non-secret provider keys (provider, embedBaseUrl, embedModel, "
        "rerankBaseUrl, rerankModel, timeoutSeconds, maxRetries and the jai* "
        "family), environment first: a settings key feeds the resolution only "
        "where the environment is silent for its chain. Credentials stay "
        "environment-only (the RHIZOMA_*/NAN_* API-key chains): a "
        "credential-shaped settings key is never read. The settings file chain "
        "(~/.pi/agent/rhizoma.json, RHIZOMA_SETTINGS, the legacy files) also "
        "carries the standalone keys localStorePath and localOnly and the "
        "capability switches the resolver governs (candidateExpansion); every "
        "other settings key reaches retrieval through the Pi extension and "
        "tools/settings/settings_bridge.py"
    ]
    if rejection is not None:
        issues.append(rejection)
    if store_issue is not None:
        issues.append(store_issue)
    if settings_local_only and _guard_name is None:
        # Informational, never a failure: the settings preset requests the
        # guard and the environment has not spoken -- say how to make it take
        # effect on the CLI instead of silently ignoring the request.
        issues.append(
            "the settings file chain requests localOnly: true (the Local-First "
            "guard); the CLI honours the guard from the environment only "
            "(RHIZOMA_LOCAL_ONLY / JAI_CTX_LOCAL_ONLY) -- the guard never "
            "enforces from the settings file -- so export the "
            "variable, or let the Pi extension / tools/settings/"
            "settings_bridge.py translate the file into the environment of "
            "the process it serves"
        )

    _emit(
        {
            "provider": provider,
            "local_only": local_only,
            "settings_local_only": settings_local_only,
            "settings_source": settings_source,
            "embed": endpoints["embed"],
            "rerank": endpoints["rerank"],
            "local_store": local_store_report,
            "ok": rejection is None and store_issue is None,
            "issues": issues,
        }
    )
    if rejection is not None:
        sys.stderr.write(rejection + "\n")
        return EXIT_ERROR
    if store_issue is not None:
        sys.stderr.write(f"rhiz: {store_issue}\n")
        return EXIT_ERROR
    return EXIT_OK


def _cmd_init(args: argparse.Namespace) -> int:
    """``rhiz init`` -- write the local-first settings file (S10).

    Embed and rerank both start on loopback (``http://127.0.0.1:8082/v1``, the
    shipped example preset's server, overridable by flag), the embeddings model
    defaults to the preset's ``Qwen3-Embedding-8B-4bit-DWQ``, and the rerank
    model is the value ``--rerank-model`` passes or null: no rerank model name
    ships in the repository, and init never invents one. The written file holds
    only the four keys this command owns (``embedBaseUrl``, ``embedModel``,
    ``rerankBaseUrl``, ``rerankModel``), so an overwrite never copies anything
    -- a credential or otherwise -- from an existing file; nothing is read from
    the target at all.

    An existing file is refused without ``--force`` (exit 1, stderr starts with
    ``settings file already exists:`` and names the path -- the one message
    this task pins verbatim, so it rides on stderr without the ``rhiz: ``
    wrapper). With the local-only guard on -- ``RHIZOMA_LOCAL_ONLY`` in the
    environment or the ``--local-only`` flag -- a non-loopback endpoint is
    refused with the shipped ``local_only_rejection`` text before any byte is
    written, through the resolution's own enforcement (``resolve_provider_config``
    runs ``_enforce_local_only`` over the stated endpoints), never a second
    guard. The flag also writes the
    settings chain's ``localOnly`` key (mapped to ``RHIZOMA_LOCAL_ONLY`` by
    ``tools/settings/settings_bridge.py``), so the guarantee is durable for
    the written file. The write is atomic: a temp file beside the target, then
    replace.
    """
    local_only = bool(args.local_only) or resolve_local_only(os.environ)
    path = Path(args.path) if args.path else _default_settings_path()
    if path.exists() and not args.force:
        sys.stderr.write(f"settings file already exists: {path}\n")
        return EXIT_ERROR

    embed_url = (args.embed_url or INIT_DEFAULT_BASE_URL).rstrip("/")
    rerank_url = (args.rerank_url or INIT_DEFAULT_BASE_URL).rstrip("/")
    embed_model = args.embed_model or INIT_DEFAULT_EMBED_MODEL
    rerank_model = args.rerank_model  # null unless stated: never invented

    if local_only:
        # The shipped guard, not a second one: the endpoints init is about to
        # write are stated explicitly, so they travel the resolution's own
        # local-only enforcement (``resolve_provider_config`` runs
        # ``_enforce_local_only`` over them, and a stated endpoint is never
        # skipped) with the guard on for this check -- the flag turns the
        # guard on for this invocation even when the environment does not
        # carry it.
        guard_environ = dict(os.environ)
        guard_environ[LOCAL_ONLY_ENV] = "1"
        resolve_provider_config(
            guard_environ,
            explicit={
                "embed_base_url": embed_url,
                "rerank_base_url": rerank_url,
            },
        )

    document = {
        "embedBaseUrl": embed_url,
        "embedModel": embed_model,
        "rerankBaseUrl": rerank_url,
        "rerankModel": rerank_model,
    }
    if args.local_only:
        # The durable half of the flag: the settings chain already maps
        # ``localOnly`` to ``RHIZOMA_LOCAL_ONLY`` (tools/settings/
        # settings_bridge.py, and the capabilities resolver reads the same
        # key), so the written file re-activates the guard for every process
        # that reads it -- no new env family, no second key.
        document["localOnly"] = True
        # The standalone-capable half of the flag (audit-2026-12 S4): the
        # settings chain maps ``localStorePath`` to ``RHIZOMA_LOCAL_STORE_PATH``,
        # so the written file names where a standalone deployment keeps its
        # LocalStore. The store is created on its first write; pointing at the
        # documented default is coherent before then.
        document["localStorePath"] = INIT_DEFAULT_LOCAL_STORE_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temp = tempfile.mkstemp(
        dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp"
    )
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as fh:
            json.dump(document, fh, indent=2, ensure_ascii=False)
            fh.write("\n")
        os.replace(temp, path)
    except BaseException:
        # The half-written temp is this command's own scratch: remove it,
        # never leave it beside the settings file.
        try:
            os.unlink(temp)
        except OSError:
            pass
        raise
    _emit(
        {
            "path": str(path),
            "embed": {"base_url": embed_url, "model": embed_model},
            "rerank": {"base_url": rerank_url, "model": rerank_model},
            "local_only": local_only,
        }
    )
    return EXIT_OK


# The documented limits of the capability resolution, stated in the envelope so
# a host cannot mistake the readout for coverage (S23(c)).
_CAPABILITIES_LIMITS = (
    "resolution is per process: RHIZOMA_TOOL_DENY narrows this process only "
    "and never edits any stored rule",
    "the readout decides what is offered and never grants anything",
    "workspace settings are inherited by subdirectories: the nearest "
    ".rhizoma.json above the workspace decides",
    "a missing settings file is not an error; a malformed one is refused "
    "loudly, naming the path",
    "settings files are re-read on every resolution: they are small and "
    "read-only, and nothing is cached across processes",
    "candidate_expansion is a capability switch, not a published tool: its "
    "documented default is off -- the catalogue's first off-by-default "
    "capability switch whose enabling changes retrieval -- so a host that "
    "never configures it keeps today's retrieval byte for byte",
)


def _cmd_capabilities(args: argparse.Namespace) -> int:
    """``rhiz capabilities`` -- the machine envelope readout (E7, S23(c)).

    Resolves the capability catalogue for one workspace through the single
    resolver (``src/capabilities.py``) and prints the envelope: what this
    process would publish, which layer decided each capability, the
    per-session narrowing, the contract fingerprint and the documented limits.

    The readout is informational only: it decides what is offered and never
    grants anything. It is read-only -- it writes no file and never edits a
    stored rule.

    Exit codes: 0 ok; 1 a malformed workspace or global settings file (the
    resolver's documented error, naming the path); 2 usage.
    """
    report = capabilities.resolve_report(workspace=args.workspace, env=os.environ)
    _emit(
        {
            "kind": capabilities.CONTRACT_KIND,
            "contract_fingerprint": capabilities.contract_fingerprint(),
            "scope": {
                "workspace_root": report["workspace_root"],
                "files_considered": report["files_considered"],
            },
            "capabilities": report["capabilities"],
            "denied": report["denied"],
            "tools_published": report["tools_published"],
            "exit_codes": {"ok": EXIT_OK, "error": EXIT_ERROR, "usage": EXIT_USAGE},
            "limits": list(_CAPABILITIES_LIMITS),
            "offline": report["offline"],
        }
    )
    return EXIT_OK


def _cmd_studio(args: argparse.Namespace) -> int:
    """``rhiz studio`` -- serve the local web UI (audit B4/S7, control S3).

    Binds loopback only (``--host`` defaults to ``127.0.0.1``; a non-loopback
    host is a usage refusal, exit 2, before a socket exists), over the store
    ``--db`` names (default: the documented ``LocalStore`` path). The command
    emits its startup document -- the bound URL -- and then serves until
    interrupted.

    The server is read-only by default: every write method is refused. The
    opt-in admin mode (``--admin``, never default) prints a per-session random
    token to the local console -- never in the JSON document, never stored,
    never re-served -- and gates the allowlisted Gaia mutations (plan apply,
    quarantine restore) behind it. ``--gaia-state-dir`` names the caretaker
    state (the documented default under HOME otherwise); the caretaker tends
    the same store ``--db`` names, through gaia's own guards. The read-only
    gaia views are enabled by ``--admin`` or ``--gaia-state-dir`` and report
    an honest unavailable when the caretaker has never run.
    """
    from studio import (
        DEFAULT_HOST,
        DEFAULT_PORT,
        DEFAULT_STORE_PATH,
        StudioData,
        StudioError,
        build_gaia,
        make_server,
    )

    port = args.port
    if port < 0 or port > 65535:
        raise _Usage(f"--port must be an integer in 0..65535, got {port}")
    host = args.host if args.host else DEFAULT_HOST
    store_path = args.db or DEFAULT_STORE_PATH
    admin = bool(getattr(args, "admin", False))
    gaia_state_dir = getattr(args, "gaia_state_dir", None)
    if gaia_state_dir is not None and not str(gaia_state_dir).strip():
        raise _Usage("--gaia-state-dir must be a non-empty path")
    # The caretaker is opt-in: it exists for the admin mode, or for the
    # read-only gaia views when the state dir is stated. Building it writes
    # nothing (the store file and the state dir appear on the first gaia
    # operation), so the default path stays byte-identical.
    gaia = None
    if admin or (gaia_state_dir is not None and str(gaia_state_dir).strip()):
        try:
            gaia = build_gaia(store_path, state_dir=gaia_state_dir)
        except ValueError as exc:
            # A rejected caretaker configuration is a usage error, like every
            # other rejected option.
            raise _Usage(str(exc))
    # The studio is inert about the backup module (the hygiene rule exempts
    # only this CLI wrapper), so the product surface injects the registry it
    # already imports: the backups view reports the shipped kinds, and the
    # single source of truth stays in the backup module.
    data = StudioData(
        store_path=store_path, backup_kinds=known_kinds(), gaia=gaia
    )
    try:
        httpd = make_server(data, host=host, port=port, admin=admin)
    except StudioError as exc:
        # The loopback rule: refused before a socket exists, as a usage error.
        raise _Usage(str(exc))
    bound_port = httpd.server_address[1]
    _emit(
        {
            "command": "studio",
            "host": host,
            "port": bound_port,
            "url": f"http://{host}:{bound_port}/",
            "pid": os.getpid(),
        }
    )
    if admin:
        # The per-session token goes to the local console only: never in the
        # JSON document above (which a consumer could capture and re-serve),
        # never stored, never logged, and never served by any endpoint.
        print(f"admin mode: ON -- session token: {httpd.admin.token}")
    sys.stdout.flush()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
    return EXIT_OK


# --- gaia: the opt-in memory caretaker (gaia.md G2, S1/S2) -----------------------


def _gaia_settings_document() -> Tuple[dict, Path]:
    """``(document, path)`` of the settings file the product reads first.

    The same resolution ``rhiz init`` writes to (``RHIZOMA_SETTINGS``, legacy
    ``SMART_RETRIEVAL_SETTINGS``, else ``~/.pi/agent/rhizoma.json``). A missing
    file is not an error -- it reads as ``{}``; a malformed one is a loud
    refusal naming the path, the same rule the capabilities resolver applies.
    """
    path = _default_settings_path()
    if not path.is_file():
        return {}, path
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(
            f"settings file {str(path)!r} is corrupt: {exc}"
        ) from exc
    if not isinstance(document, dict):
        raise ValueError(
            f"settings file {str(path)!r} is corrupt: the document is not an "
            "object"
        )
    return document, path


def _validate_gaia_settings(settings: dict) -> None:
    """The gaia keys of a settings document, with their documented shapes.

    The file is read directly here (not through the bridge), so a hand-edited
    value is validated before it reaches the engine: the switch is a boolean,
    the paths and the agent endpoint are strings, the budgets are positive
    integers. A wrong shape is a loud refusal naming the key, never a silent
    fall back to the default.
    """
    for key, kind in (
        ("gaiaEnabled", bool),
        ("gaiaStorePath", str),
        ("gaiaStateDir", str),
        ("gaiaAgentModel", str),
        ("gaiaAgentBaseUrl", str),
    ):
        value = settings.get(key)
        if value is not None and not isinstance(value, kind):
            raise ValueError(
                f"settings key {key!r} must be {kind.__name__}, got "
                f"{type(value).__name__}"
            )
    for key in ("gaiaBatchSize", "gaiaMaxStateBytes"):
        value = settings.get(key)
        if value is not None and (
            isinstance(value, bool) or not isinstance(value, int) or value < 1
        ):
            raise ValueError(
                f"settings key {key!r} must be a positive integer, got "
                f"{value!r}"
            )


def _gaia_env_text(name: str) -> Optional[str]:
    """The first non-blank value of *name*, else ``None``: blank is absent."""
    raw = os.environ.get(name)
    if raw is None:
        return None
    value = str(raw).strip()
    return value or None


def _gaia_enabled(settings: dict) -> bool:
    """Whether the caretaker opt-in is approved for this invocation.

    The environment decides first (``RHIZOMA_GAIA_ENABLED``, the same truthy
    spellings the local-only guard accepts); the settings key decides when the
    environment does not carry the variable. Absent or ``false`` is off: the
    caretaker is opt-in (S1), and the refusal names the remedy.
    """
    raw = _gaia_env_text(GAIA_ENABLED_ENV)
    if raw is not None:
        return raw.lower() in GAIA_TRUTHY
    return settings.get("gaiaEnabled") is True


def _gaia_number(
    flag_value: Optional[int], env_name: str, settings_key: str, settings: dict
) -> Optional[int]:
    """One positive integer through flag > env > settings > ``None``.

    ``None`` means "not stated here": the caller omits the key and the
    engine's own documented default decides. Every link names the variable or
    key that has to be fixed when the value is not a positive integer.
    """
    if flag_value is not None:
        return flag_value
    raw = _gaia_env_text(env_name)
    if raw is not None:
        try:
            value = int(raw)
        except ValueError:
            raise ValueError(
                f"{env_name} must be an integer, got {raw!r}"
            ) from None
        if value < 1:
            raise ValueError(f"{env_name} must be a positive integer, got {value}")
        return value
    value = settings.get(settings_key)
    if value is not None:
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(
                f"settings key {settings_key!r} must be a positive integer, "
                f"got {value!r}"
            )
        return value
    return None


def _gaia_abs(path: str) -> str:
    """The path as an absolute, user-expanded path (no symlink resolution).

    The cron line is an absolute invocation a scheduler can run from any
    cwd; resolving symlinks would rename a perfectly good ``tmp`` path, so
    the expansion stops at absolute.
    """
    candidate = Path(path).expanduser()
    if not candidate.is_absolute():
        candidate = Path.cwd() / candidate
    return str(candidate)


def _resolve_rhiz_command() -> str:
    """The absolute ``rhiz`` (or legacy ``jai-ctx``) launcher, or the module.

    A scheduler line needs a command that runs without the user's shell PATH:
    the installed launcher when one is on it, otherwise the interpreter that
    is running this CLI with ``-m rhizoma_cli``.
    """
    import shutil

    for name in ("rhiz", "jai-ctx"):
        found = shutil.which(name)
        if found:
            return found
    return f"{sys.executable} -m rhizoma_cli"


def _gaia_cron_line(store_path: str, state_dir: str, schedule: str) -> str:
    """One crontab/kron-compatible non-interactive invocation line.

    Absolute paths, the ``--json`` contract spelled out, and the caretaker's
    bounded incremental ``run`` as the operation: successive invocations
    resume from the durable cursor, and the single-flight lock refuses an
    overlapping launch without corrupting state. The line is printed, never
    installed: the user's crontab is theirs.
    """
    import shlex

    store = shlex.quote(_gaia_abs(store_path))
    state = shlex.quote(_gaia_abs(state_dir))
    parts = [
        _resolve_rhiz_command(),
        "gaia", "run",
        "--store", store,
        "--state-dir", state,
        "--json",
    ]
    return f"{schedule} " + " ".join(parts)


def _gaia_store_and_state(args: argparse.Namespace, settings: dict) -> Tuple[str, str]:
    """The resolved ``(store_path, state_dir)`` through flag > env > settings.

    The store chain additionally falls back to the standalone keys
    (``RHIZOMA_LOCAL_STORE_PATH`` / ``localStorePath``) before the engine's
    documented default -- the same ``LocalStore`` file both names, so a
    standalone deployment's caretaker maintains its own store. The state dir
    falls back to the engine's documented default.
    """
    from gaia import DEFAULT_STATE_DIR, DEFAULT_STORE_PATH

    store = (
        getattr(args, "store", None)
        or _gaia_env_text(GAIA_STORE_PATH_ENV)
        or settings.get("gaiaStorePath")
        or _gaia_env_text(GAIA_LOCAL_STORE_ENV)
        or settings.get(GAIA_LOCAL_STORE_KEY)
        or DEFAULT_STORE_PATH
    )
    state_dir = (
        getattr(args, "state_dir", None)
        or _gaia_env_text(GAIA_STATE_DIR_ENV)
        or settings.get("gaiaStateDir")
        or DEFAULT_STATE_DIR
    )
    return str(Path(store).expanduser()), str(Path(state_dir).expanduser())


def _gaia_agent(
    args: argparse.Namespace, settings: dict
) -> Tuple[Optional[Any], Optional[dict]]:
    """The optional agent hook and its honest summary, or ``(None, None)``.

    The agent resolves through flag > env > settings (``gaiaAgentModel`` /
    ``gaiaAgentBaseUrl``, the ``RHIZOMA_GAIA_AGENT_*`` heads). With neither
    half stated there is no agent: the deterministic path, no hook, no network
    (S1). The credential resolves through
    ``RHIZOMA_GAIA_AGENT_API_KEY`` > ``NAN_API_KEY`` and is never rendered.

    ``localOnly`` is enforced with the shipped guard's vocabulary: a stated
    agent endpoint that is not loopback while the guard is on is refused --
    the model path is not constructed, the deterministic planner runs, and the
    refusal text rides in the summary (``used: false``) instead of sending
    anything off-machine.
    """
    from provider_config import (
        is_local_endpoint,
        local_only_rejection,
        resolve_local_only,
    )

    model = (
        getattr(args, "agent_model", None)
        or _gaia_env_text(GAIA_AGENT_MODEL_ENV)
        or settings.get("gaiaAgentModel")
    )
    base_url = (
        getattr(args, "agent_base_url", None)
        or _gaia_env_text(GAIA_AGENT_BASE_URL_ENV)
        or settings.get("gaiaAgentBaseUrl")
    )
    if not model or not base_url:
        return None, None
    base_url = str(base_url).rstrip("/")
    summary: Dict[str, Any] = {
        "configured": True,
        "used": False,
        "refusal": None,
        "model": str(model),
        "base_url": base_url,
    }
    if resolve_local_only(os.environ) and not is_local_endpoint(base_url):
        if getattr(args, "agent_base_url", None):
            origin = "stated explicitly as --agent-base-url"
        elif _gaia_env_text(GAIA_AGENT_BASE_URL_ENV) is not None:
            origin = f"set by {GAIA_AGENT_BASE_URL_ENV}"
        else:
            origin = "set by gaiaAgentBaseUrl"
        refusal = local_only_rejection(
            "gaia-agent",
            "gaiaAgentBaseUrl",
            base_url,
            origin,
            GAIA_AGENT_BASE_URL_ENV,
        )
        summary["refusal"] = refusal
        return None, summary
    from memory_placement_model import openai_compatible_complete

    _key_name, api_key = _first_env_value(GAIA_AGENT_API_KEY_CHAIN)
    hook = openai_compatible_complete(base_url, str(model), api_key=api_key)
    summary["used"] = True
    return hook, summary


def _load_settings_bridge():
    """The settings bridge, imported from the repository layout.

    ``rhiz gaia provision`` writes through the bridge's own validation -- the
    single mapping and schema -- so the written file is exactly what the bridge
    and the extension accept, and a credential-shaped name or a credential-
    shaped value is refused by the same rule everywhere else. The bridge is a
    repository tool, not a package module: an install without the repository
    layout refuses loudly instead of writing a file nothing validates.
    """
    import importlib.util

    root = Path(__file__).resolve().parent.parent
    bridge_path = root / "tools" / "settings" / "settings_bridge.py"
    if not bridge_path.is_file():
        raise ValueError(
            "rhiz gaia provision needs the repository's settings bridge at "
            f"{str(bridge_path)!r}; run it from the repository checkout"
        )
    spec = importlib.util.spec_from_file_location(
        "_rhizoma_settings_bridge", bridge_path
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _gaia_provision(args: argparse.Namespace) -> int:
    """``rhiz gaia provision`` -- approve the opt-in and configure the agent.

    Writes/merges the caretaker's settings keys into the settings file
    non-destructively: the existing document is kept key for key, only the
    stated gaia keys are added or replaced, and ``gaiaEnabled: true`` records
    the approval (S1: "la opcion a aprobacionar y configurar con el agente de
    turno que sea"). The merged document passes the bridge's own validation
    before a byte is written, so a credential-shaped name or value is refused
    and nothing is written; there is no flag that carries a credential at all.
    The write is atomic (temp sibling beside the target, then replace), and
    ``--dry-run`` prints the intended changes without writing.
    """
    bridge = _load_settings_bridge()
    path = Path(args.path) if args.path else _default_settings_path()

    updates: Dict[str, Any] = {"gaiaEnabled": True}
    if args.store_path:
        updates["gaiaStorePath"] = str(Path(args.store_path).expanduser())
    if args.state_dir:
        updates["gaiaStateDir"] = str(Path(args.state_dir).expanduser())
    if args.agent_model:
        updates["gaiaAgentModel"] = args.agent_model
    if args.agent_base_url:
        updates["gaiaAgentBaseUrl"] = args.agent_base_url.rstrip("/")
    if args.batch_size is not None:
        updates["gaiaBatchSize"] = _positive_int(args.batch_size, "batch-size")
    if args.max_state_bytes is not None:
        updates["gaiaMaxStateBytes"] = _positive_int(
            args.max_state_bytes, "max-state-bytes"
        )

    if path.is_file():
        try:
            existing = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise ValueError(
                f"settings file {str(path)!r} is corrupt: {exc}"
            ) from exc
        if not isinstance(existing, dict):
            raise ValueError(
                f"settings file {str(path)!r} is corrupt: the document is not "
                "an object"
            )
    else:
        existing = {}
    merged = dict(existing)
    merged.update(updates)

    # The whole merged document must pass the bridge: provision writes keys
    # the bridge accepts, and refuses loudly a file it cannot (an existing
    # credential-shaped or unknown key is a refusal, never a silent carry).
    for key, value in merged.items():
        bridge.validate_setting(key, value)

    report: Dict[str, Any] = {
        "command": "gaia provision",
        "path": str(path),
        "dry_run": bool(args.dry_run),
        "written": dict(updates),
        "kept": sorted(set(existing) - set(updates)),
    }
    if args.schedule:
        store = (
            updates.get("gaiaStorePath")
            or existing.get("gaiaStorePath")
            or existing.get(GAIA_LOCAL_STORE_KEY)
        )
        state_dir = (
            updates.get("gaiaStateDir")
            or existing.get("gaiaStateDir")
        )
        from gaia import DEFAULT_STATE_DIR, DEFAULT_STORE_PATH

        report["schedule"] = args.schedule
        report["cron_line"] = _gaia_cron_line(
            store or DEFAULT_STORE_PATH, state_dir or DEFAULT_STATE_DIR,
            args.schedule,
        )
    if args.dry_run:
        _emit(report)
        return EXIT_OK

    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temp = tempfile.mkstemp(
        dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp"
    )
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as fh:
            json.dump(merged, fh, indent=2, ensure_ascii=False)
            fh.write("\n")
        os.replace(temp, path)
    except BaseException:
        # The half-written temp is this command's own scratch: remove it.
        try:
            os.unlink(temp)
        except OSError:
            pass
        raise
    _emit(report)
    return EXIT_OK


def _gaia_cron(args: argparse.Namespace) -> int:
    """``rhiz gaia cron --print`` -- the scheduler-friendly line (S2).

    Prints one crontab/kron-compatible invocation of the bounded incremental
    ``run`` with absolute paths and the ``--json`` contract, using the same
    store/state resolution the operations use. The user's crontab is never
    touched and nothing is written: the line is data for the user's scheduler.
    """
    settings, _ = _gaia_settings_document()
    _validate_gaia_settings(settings)
    store, state_dir = _gaia_store_and_state(args, settings)
    schedule = args.schedule or GAIA_DEFAULT_SCHEDULE
    _emit(
        {
            "command": "gaia cron",
            "schedule": schedule,
            "cron_line": _gaia_cron_line(store, state_dir, schedule),
            "store": _gaia_abs(store),
            "state_dir": _gaia_abs(state_dir),
            "written": False,
        }
    )
    return EXIT_OK


def _cmd_gaia(args: argparse.Namespace) -> int:
    """``rhiz gaia ...`` -- the opt-in memory caretaker (gaia.md G2).

    ``provision`` approves the opt-in and writes the settings keys; the
    operations construct ``gaia.Gaia`` over a ``local_store.LocalStore`` with a
    ``GaiaConfig`` resolved flag > env > settings > default, and emit the
    engine's report as the CLI's one JSON document (with the observed
    footprint and the next cursor for ``run``, and the ``agent`` summary for
    the operations that can carry the optional hook). The single-flight lock
    refusal and the disk-budget refusal are the documented non-zero errors:
    a clear ``rhiz: ...`` on stderr, empty stdout, no corruption. Every
    operation that writes requires the opt-in (``gaiaEnabled`` or
    ``RHIZOMA_GAIA_ENABLED``); ``status``, ``trace`` and ``cron`` do not.
    """
    if args.operation == "provision":
        return _gaia_provision(args)
    if args.operation == "cron":
        return _gaia_cron(args)

    # The lazy import keeps the caretaker off every default CLI path (S1):
    # a host that never calls ``gaia`` never imports it.
    from gaia import (
        Gaia,
        GaiaConfig,
        GaiaError,
    )
    from local_store import LocalStore

    settings, _ = _gaia_settings_document()
    _validate_gaia_settings(settings)
    if args.operation in GAIA_GATE_OPS and not _gaia_enabled(settings):
        raise ValueError(
            "gaia is not enabled: run 'rhiz gaia provision' to approve the "
            "opt-in (or set RHIZOMA_GAIA_ENABLED=1 for this invocation)"
        )
    store_path, state_dir = _gaia_store_and_state(args, settings)

    batch_size = _gaia_number(args.batch_size, GAIA_BATCH_SIZE_ENV,
                              "gaiaBatchSize", settings)
    # The action cap is a flag-only knob: no settings key ships for it, so it
    # never travels the settings chain and the bridge schema stays closed.
    max_actions = _positive_int(args.max_actions_per_run, "max-actions-per-run")
    max_state_bytes = _gaia_number(args.max_state_bytes,
                                   GAIA_MAX_STATE_BYTES_ENV,
                                   "gaiaMaxStateBytes", settings)
    config_fields: Dict[str, Any] = {
        "state_dir": state_dir,
        "store_path": store_path,
    }
    if batch_size is not None:
        config_fields["batch_size"] = batch_size
    if max_actions is not None:
        config_fields["max_actions_per_run"] = max_actions
    if max_state_bytes is not None:
        config_fields["max_state_bytes"] = max_state_bytes
    config = GaiaConfig(**config_fields)

    store = LocalStore(store_path)
    hook, agent_summary = _gaia_agent(args, settings)
    # The hook rides only the operations that consult a model (run carries
    # reorder); every other operation is deterministic by construction.
    complete = hook if args.operation in ("run", "reorder") else None
    try:
        engine = Gaia(store, config=config, complete=complete)
        operation = args.operation
        if operation == "run":
            report = engine.run()
        elif operation == "review":
            report = engine.review()
        elif operation == "cure":
            report = engine.cure()
        elif operation == "reorder":
            report = engine.reorder()
        elif operation == "purge":
            report = engine.purge()
        elif operation == "restore":
            report = engine.restore(args.key or None, backup_path=args.backup_path)
        elif operation == "expire":
            report = engine.expire()
        elif operation == "status":
            report = engine.status()
        elif operation == "trace":
            report = engine.trace(limit=_positive_int(args.limit, "limit") or 20)
        else:
            raise _Usage(f"unknown gaia operation {operation!r}")
    except GaiaError as exc:
        # The single-flight lock and the disk budget: the documented non-zero
        # errors. A clear message, empty stdout, and the state untouched.
        sys.stderr.write(f"rhiz: {exc}\n")
        return EXIT_ERROR
    if agent_summary is not None and args.operation in ("run", "reorder"):
        report["agent"] = agent_summary
    _emit(report)
    return EXIT_OK


# --- remember: the validated agent-facing write (p0-cli-integration T1) -----

# The memory types ``rhiz remember`` accepts: the shipped functional memory
# levels (L0-L5) -- the one closed vocabulary the repository already uses
# for memory types (``memory_manager`` saves records to them, and the CLI's
# own demo graph labels its nodes with the same episodic/semantic family).
# Never a second vocabulary.
MEMORY_TYPES: Tuple[str, ...] = FUNCTIONAL_LEVELS

# The secret filter (S3): the credential shapes the write path refuses before
# anything is written. Stdlib regex only -- the zero-dependency contract.
# The filter fails closed: any match refuses the whole write, and the refusal
# names the pattern categories only, never a matched fragment (the CLI never
# prints a credential). Known limits, stated so they are not mistaken for
# coverage: a high-entropy string that is not a known credential shape (a
# commit sha, a content hash) passes -- hashes are legitimate memory content
# -- and a code-like assignment (``API_KEY = os.environ[...]``) is refused as
# a credential assignment: the guard errs towards refusing.
_SECRET_PATTERNS: Tuple[Tuple[str, "re.Pattern[str]"], ...] = (
    ("private-key-block", re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----")),
    ("openai-style-key", re.compile(r"\bsk-(?:proj-|ant-)?[A-Za-z0-9_-]{16,}")),
    ("github-token", re.compile(
        r"\b(?:gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,})\b"
    )),
    ("slack-token", re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{10,}")),
    ("aws-access-key-id", re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")),
    ("google-api-key", re.compile(r"\bAIza[0-9A-Za-z_-]{35}")),
    ("google-oauth-token", re.compile(r"\bya29\.[A-Za-z0-9_-]{10,}")),
    ("gitlab-token", re.compile(r"\bglpat-[A-Za-z0-9_-]{20,}")),
    ("huggingface-token", re.compile(r"\bhf_[A-Za-z0-9]{20,}")),
    ("npm-token", re.compile(r"\bnpm_[A-Za-z0-9]{20,}")),
    ("pypi-token", re.compile(r"\bpypi-[A-Za-z0-9_-]{20,}")),
    ("stripe-live-key", re.compile(r"\b(?:rk|sk)_(?:live|test)_[A-Za-z0-9]{10,}")),
    ("sendgrid-key", re.compile(r"\bSG\.[A-Za-z0-9_-]{16,}\.[A-Za-z0-9_-]{16,}")),
    ("jwt", re.compile(
        r"\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}"
    )),
    ("credential-assignment", re.compile(
        r"(?i)\b(?:api[_-]?key|apikey|secret(?:[_-]?key)?|access[_-]?token"
        r"|auth[_-]?token|token|password|passwd|pwd|private[_-]?key"
        r"|client[_-]?secret|session[_-]?key)\b\s*[:=]\s*[\"']?[A-Za-z0-9_\-./+=]{6,}"
    )),
    ("credential-url", re.compile(r"[a-z][a-z0-9+.\-]*://[^/\s:@\"']+:[^/\s:@\"']+@")),
)


def _secret_categories(text: str) -> List[str]:
    """The secret-pattern categories *text* matches -- labels only.

    The filter fails closed and never returns a matched fragment: the CLI
    never prints a credential, so the refusal names the categories and the
    caller removes the credential by hand.
    """
    return [label for label, pattern in _SECRET_PATTERNS if pattern.search(text)]


def _remember_project() -> Optional[str]:
    """The project identity the environment names, or ``None``.

    ``RHIZOMA_WORKSPACE`` first (the workspace variable the repository
    already reads), else the working directory's name -- the project an
    agent session runs in. No new environment variable is invented: both
    sources are the repository's own.
    """
    raw = os.environ.get("RHIZOMA_WORKSPACE")
    if raw is not None and str(raw).strip():
        name = Path(str(raw).strip()).expanduser().name
        if name:
            return name
    return Path.cwd().name or None


def _remember_prior_row(store: Any, key: str) -> Optional[Dict[str, Any]]:
    """The full stored row for *key* as a write item, or ``None``.

    The journal's inverse payload: every shipped field plus the stored
    metadata and vector, in the exact mapping shape ``local_store.write``
    accepts, so writing it back restores the prior row exactly.
    """
    rows = store.read(key)
    if not rows:
        return None
    row = rows[0]
    prior: Dict[str, Any] = {
        "id": row.id,
        "title": row.title,
        "content": row.content,
        "source": row.source,
        "tags": list(row.tags),
        "valid_from": row.valid_from,
        "salience": row.salience,
        "valence": row.valence,
    }
    metadata = store.metadata(key)
    if metadata:
        prior.update(metadata)
    vector = store.vector(key)
    if vector is not None:
        prior["vector"] = list(vector)
    return prior


def _remember_journal_append(journal_path: Path, entry: Dict[str, Any]) -> int:
    """Append one journal entry; return its ``seq``.

    Append-only JSONL beside the store (``<store>.undo.jsonl``), one entry
    per line, the same line shape the Gaia undo journal uses (``seq``,
    ``ts``, ``kind``, ``key``, ``before``, ``after``) -- the shipped format,
    not a second one. The sequence number counts the existing lines, so the
    journal stays a deterministic log of every write.
    """
    existing: List[str] = []
    if journal_path.is_file():
        existing = [
            line
            for line in journal_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    seq = len(existing) + 1
    record = dict(entry)
    record["seq"] = seq
    journal_path.parent.mkdir(parents=True, exist_ok=True)
    with open(journal_path, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, sort_keys=True, ensure_ascii=False) + "\n")
    return seq


def _remember_journal_entries(journal_path: Path) -> List[Dict[str, Any]]:
    """The parsed journal entries, oldest first; ``[]`` when absent or empty.

    The reader for the append-only journal ``_remember_journal_append``
    writes: one JSON object per non-blank line, the same line shape. A line
    that is not a JSON object is a corrupt journal -- a loud refusal that
    never echoes the line (the journal carries the full inverse payload of
    every write, so its content is never printed).
    """
    if not journal_path.is_file():
        return []
    entries: List[Dict[str, Any]] = []
    for number, line in enumerate(
        journal_path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        if not line.strip():
            continue
        try:
            entry = json.loads(line)
        except json.JSONDecodeError:
            raise ValueError(
                f"undo journal line {number} is not valid JSON; the journal "
                "is corrupt"
            ) from None
        if not isinstance(entry, dict):
            raise ValueError(
                f"undo journal line {number} is not a JSON object; the "
                "journal is corrupt"
            )
        entries.append(entry)
    return entries


def _stored_row_matches_payload(
    row: Any, store: Any, key: str, expected: Dict[str, Any]
) -> bool:
    """Whether the stored row for *key* still holds exactly the *expected* payload.

    The conditional-undo comparison (consolidation T4a, S4): the journaled
    write's ``after`` payload against the store's current state for the key
    -- every shipped field (with the store's own write defaults applied),
    the metadata column and the vector. The affective fields compare with a
    float tolerance the store's own round-trip never needs; the vector
    comparison is tolerant because the journal carries the decoded float32
    values.
    """
    from local_store import RECORD_FIELDS

    if row.content != expected.get("content"):
        return False
    expected_title = expected.get("title")
    if row.title != (key if expected_title is None else expected_title):
        return False
    if row.source != str(expected.get("source") or ""):
        return False
    if list(row.tags) != list(expected.get("tags") or []):
        return False
    if row.valid_from != expected.get("valid_from"):
        return False
    for field in ("salience", "valence"):
        stored = float(getattr(row, field))
        journaled = expected.get(field)
        try:
            value = 0.0 if journaled is None else float(journaled)
        except (TypeError, ValueError):
            return False
        if abs(stored - value) > 1e-9:
            return False
    expected_metadata = {
        name: value
        for name, value in expected.items()
        if name not in RECORD_FIELDS and name != "vector"
    }
    if (store.metadata(key) or {}) != expected_metadata:
        return False
    expected_vector = expected.get("vector")
    actual_vector = store.vector(key)
    if expected_vector is None:
        return actual_vector is None
    if actual_vector is None or len(actual_vector) != len(expected_vector):
        return False
    return all(
        abs(float(a) - float(b)) <= 1e-6
        for a, b in zip(actual_vector, expected_vector)
    )


def _undo_state_drift(store: Any, key: str, entry: Dict[str, Any]) -> Optional[str]:
    """Why the current stored state drifted from the entry's expected post-state.

    The conditional-undo guard (consolidation T4a, S4): the most recent
    journal entry's write produced a known post-state -- its ``after`` --
    and the undo may only apply while the key still holds exactly that
    state. Returns ``None`` when the state matches, and a human-readable
    drift reason (naming the key and the drift kind, never any content)
    when the key was updated, deleted or otherwise changed behind the
    journal's back. The one documented exception: a create-inverse
    (``before`` = ``null``) whose key is still absent -- the journaled
    write's store write never landed, and the inverse is the reported
    no-op (``removed: 0``) it has always been.
    """
    before = entry.get("before")
    after = entry.get("after")
    rows = store.read(key)
    if before is None and not rows:
        # create-inverse against a still-absent key: apply as today.
        return None
    if after is None:
        # The entry's write produced an absent key (an undo of a create):
        # the key must still be absent.
        if rows:
            return (
                f"the key {key!r} was recreated behind the journal's back "
                "(the journal expects it absent)"
            )
        return None
    if not isinstance(after, dict):
        return (
            f"the journal entry for key {key!r} carries a malformed expected "
            "state; the journal is corrupt"
        )
    if not rows:
        return (
            f"the key {key!r} was deleted behind the journal's back "
            "(the journal expects it present as journaled)"
        )
    try:
        matches = _stored_row_matches_payload(rows[0], store, key, after)
    except (TypeError, ValueError, AttributeError):
        matches = False
    if not matches:
        return (
            f"the key {key!r} was changed behind the journal's back "
            "(the store no longer matches the journaled write)"
        )
    return None


def _cmd_remember(args: argparse.Namespace) -> int:
    """``rhiz remember`` -- the validated agent-facing memory write (T1).

    The write path the external assessment identified as the main P0 gap
    (S2, S3, S4): a validated memory write that refuses before it writes.

    * Content: the positional argument, ``--content`` or piped stdin -- at
      least one source, never two (a usage refusal).
    * ``--type``: one of the shipped functional memory levels
      (``memory_stack.FUNCTIONAL_LEVELS``); an unknown type is a loud
      refusal naming the allowed values, and nothing is written.
    * ``--provenance`` / ``--scope``: environment-derived defaults (S4) --
      the project from ``RHIZOMA_WORKSPACE`` or the working directory --
      so an agent need not pass them by hand; a default that cannot be
      derived makes the field required. The scope is the same JSON shape
      ``search --scope`` filters with, validated by the shipped
      ``candidate_store.normalize_scope`` (an unknown kind or visibility is
      a loud refusal).
    * Secret filter (S3): the content, the provenance and the scope
      document pass a stdlib credential-pattern scan before anything is
      written; any match refuses the write with a loud error naming the
      pattern categories only -- never a matched fragment.
    * Journal (S2): every write lands in an append-only undo journal beside
      the store (``<store>.undo.jsonl``, the Gaia undo line shape) carrying
      the full inverse payload -- the prior row (or ``null`` for a new key)
      and the written record -- so the write is reversible through the
      store's own write. The journal is appended before the store write:
      a failed write leaves an entry whose inverse is a no-op, while a
      journaled write is always reversible.

    The write travels the store's own validated, all-or-nothing upsert
    (``local_store.write``) at the path the CLI already resolves (``--store``,
    else ``RHIZOMA_LOCAL_STORE_PATH`` / the settings chain's
    ``localStorePath``); the record's type and scope ride the store's
    metadata column. Offline by construction: no provider, no key, no
    network.

    Exit codes: 0 ok; 1 validation (unknown type, secret found, bad scope,
    store failure); 2 usage (missing content/type/store, conflicting
    content sources).

    ``--undo`` (T6) is the inverse surface: it undoes the most recent
    journaled write and is mutually exclusive with every write argument (a
    usage refusal, never a silent ignore). See ``_cmd_remember_undo``.
    """
    # --undo (T6): the inverse surface, mutually exclusive with the write.
    if args.undo:
        return _cmd_remember_undo(args)

    # Content: the positional argument, --content, or piped stdin -- at
    # least one source, never two.
    content = args.content
    if args.body is not None and content is not None:
        raise _Usage(
            "remember takes the content once: a positional argument or "
            "--content, not both"
        )
    if args.body is not None:
        content = args.body
    if content is None:
        stdin = sys.stdin
        if stdin is not None:
            try:
                if not stdin.isatty():
                    content = stdin.read()
            except (OSError, ValueError):
                # A captured or closed stdin reads as no content, never a
                # crash: the usage refusal below names the three sources.
                content = None
    if content is None or not content.strip():
        raise _Usage(
            "remember needs content: a positional argument, --content, or "
            "piped stdin"
        )

    # The store: the flag, else the configured localStorePath -- the same
    # resolution search/backup/restore use. A write has no wiki fallback:
    # with no store configured the command refuses with the remedy.
    store_path = args.store
    if store_path:
        store_path = os.path.expanduser(store_path)
    else:
        store_path, _source = _resolve_local_store_path()
    if not store_path:
        raise _Usage(
            "remember needs --store PATH or a configured localStorePath "
            "(RHIZOMA_LOCAL_STORE_PATH or the settings chain)"
        )

    # The type: the shipped functional memory levels, nothing else.
    if args.type is None:
        raise _Usage(
            "remember needs --type, one of: " + ", ".join(MEMORY_TYPES)
        )
    memory_type = str(args.type).strip().lower()
    if memory_type not in MEMORY_TYPES:
        raise ValueError(
            f"unknown memory type {args.type!r}; expected one of "
            + ", ".join(repr(name) for name in MEMORY_TYPES)
        )

    # Provenance and scope: the flags, else the environment-derived
    # defaults (S4). A default that cannot be derived makes the field
    # required -- the refusal names what to pass.
    project = _remember_project()
    provenance = args.provenance
    provenance_source = "flag"
    if provenance is None:
        provenance = "rhiz-cli" + (f":{project}" if project else "")
        provenance_source = "env"
    provenance = str(provenance).strip()
    if not provenance:
        raise _Usage("--provenance must be a non-empty string")

    scope = _parse_scope(args.scope)
    scope_source = "flag"
    if scope is None:
        if project is None:
            raise _Usage(
                "--scope is required: no project could be derived from the "
                "environment (RHIZOMA_WORKSPACE or the working directory)"
            )
        scope = {"project": project}
        scope_source = "env"
    else:
        # The shipped scope validation: an unknown kind or visibility is a
        # loud refusal naming the allowed values (candidate_store).
        from candidate_store import normalize_scope

        normalize_scope(scope)

    # The secret filter (S3): fail closed, before anything is written. The
    # scan covers every free-text field the write carries -- the content,
    # the provenance and the scope document -- and the refusal names the
    # pattern categories only, never a matched fragment.
    scope_text = json.dumps(scope, sort_keys=True, ensure_ascii=False)
    categories = sorted(
        set(
            _secret_categories(content)
            + _secret_categories(provenance)
            + _secret_categories(scope_text)
        )
    )
    if categories:
        raise ValueError(
            "remember refused: the memory matches secret patterns ("
            + ", ".join(categories)
            + "); nothing was written -- remove the credential and retry"
        )

    record_id = args.id
    if record_id is not None:
        record_id = str(record_id).strip()
        if not record_id:
            raise _Usage("--id must be a non-empty string")
    else:
        record_id = f"mem-{uuid.uuid4().hex}"

    record: Dict[str, Any] = {
        "id": record_id,
        "content": content,
        "source": provenance,
        "tags": [],
        # The record's own type and scope ride the store's metadata column
        # (the shipped mapping-item path): every key beyond the record
        # fields is stored as canonical-JSON metadata.
        "type": memory_type,
        "scope": scope,
    }

    from local_store import LocalStore

    store = LocalStore(store_path)
    journal_path = Path(str(store_path) + ".undo.jsonl")
    prior = _remember_prior_row(store, record_id)
    # Journal first, then the write: a failed write leaves a journal entry
    # whose inverse is a no-op, while a journaled write is always reversible.
    seq = _remember_journal_append(
        journal_path,
        {
            "ts": datetime.now(timezone.utc).isoformat(),
            "kind": "remember",
            "key": record_id,
            "before": prior,
            "after": record,
        },
    )
    written = store.write([record])
    _emit(
        {
            "command": "remember",
            "id": record_id,
            "store": str(store_path),
            "type": memory_type,
            "provenance": provenance,
            "scope": scope,
            "provenance_source": provenance_source,
            "scope_source": scope_source,
            "created": prior is None,
            "written": written,
            "journal": str(journal_path),
            "journal_seq": seq,
        }
    )
    return EXIT_OK


def _cmd_remember_undo(args: argparse.Namespace) -> int:
    """``rhiz remember --undo`` -- undo the most recent journaled write (T6).

    The inverse surface the remember journal was built for (S3): read the
    append-only undo journal beside the store (``<store>.undo.jsonl``, the
    Gaia undo line shape), take the most recent entry, and apply its inverse
    through the store's own primitives --

    * update-inverse (``before`` = the prior row, ``after`` = the overwrite):
      write the journaled prior row back through ``local_store.write``, the
      same upsert path the write itself travels.
    * create-inverse (``before`` = ``null``, ``after`` = the new record):
      delete the key through ``LocalStore.delete`` (T5), the per-key delete
      that makes the create-inverse executable.

    The undo is itself reversible (S3): the undo lands in the same journal
    with the same line shape, its ``before``/``after`` swapped against the
    entry it undoes. The undo entry's ``before`` is the state the undo
    replaced -- the original entry's ``after``, the written record, never
    absent -- so inverting the undo entry with the same rule (write
    ``before`` back) returns the store to the pre-undo state: undoing an
    undo restores exactly what the first undo changed.

    The empty journal is an honest no-op: exit 0 with an explicit
    ``undone: false`` / ``reason: "nothing to undo"`` report, and nothing is
    created (no store, no journal). A key already absent when the
    create-inverse runs (journal/store drift) is a reported no-op
    (``removed: 0``), never a crash. The report never echoes memory content
    or credentials: it names the key, the inverse kind and the outcome only.

    The undo is conditional (consolidation T4a, S4): before applying the
    inverse, the CURRENT stored state of the key is compared against the
    state the most recent entry's write produced (its ``after`` -- the
    expected post-state). A key updated, deleted or otherwise changed behind
    the journal's back refuses the undo -- exit 1, a clear error naming the
    key and the drift kind, and the store and the journal left unchanged (no
    undo entry is appended). The one documented exception: a create-inverse
    whose key is still absent (the journaled write's store write never
    landed) applies as today -- the reported no-op (``removed: 0``).

    ``--undo`` is mutually exclusive with every write argument (the
    positional content, ``--content``, ``--type``, ``--provenance``,
    ``--scope``, ``--id``): combining it with any of them is a usage refusal
    (exit 2), never a silent ignore.

    Exit codes: 0 ok (including the empty-journal no-op); 1 runtime or
    validation error (corrupt journal, store failure); 2 usage (write
    argument conflict, missing store).
    """
    # Mutual exclusion: every write argument is refused, never ignored.
    conflicts: List[str] = []
    if args.body is not None:
        conflicts.append("the positional content argument")
    if args.content is not None:
        conflicts.append("--content")
    if args.type is not None:
        conflicts.append("--type")
    if args.provenance is not None:
        conflicts.append("--provenance")
    if args.scope is not None:
        conflicts.append("--scope")
    if args.id is not None:
        conflicts.append("--id")
    if conflicts:
        raise _Usage(
            "remember --undo takes no write arguments; refused: "
            + ", ".join(conflicts)
        )

    # The store: the flag, else the configured localStorePath -- the same
    # resolution the write path uses.
    store_path = args.store
    if store_path:
        store_path = os.path.expanduser(store_path)
    else:
        store_path, _source = _resolve_local_store_path()
    if not store_path:
        raise _Usage(
            "remember --undo needs --store PATH or a configured "
            "localStorePath (RHIZOMA_LOCAL_STORE_PATH or the settings chain)"
        )

    journal_path = Path(str(store_path) + ".undo.jsonl")
    entries = _remember_journal_entries(journal_path)
    if not entries:
        # The empty-journal contract (pinned by the tests): an honest no-op,
        # exit 0, and the report says there was nothing to undo.
        _emit(
            {
                "command": "remember",
                "action": "undo",
                "undone": False,
                "reason": "nothing to undo",
                "store": str(store_path),
                "journal": str(journal_path),
            }
        )
        return EXIT_OK

    entry = entries[-1]
    key = entry.get("key")
    if not isinstance(key, str) or not key:
        raise ValueError(
            "the most recent undo journal entry carries no key; the journal "
            "is corrupt"
        )
    before = entry.get("before")
    after = entry.get("after")

    from local_store import LocalStore

    store = LocalStore(store_path)
    # The conditional-undo guard (consolidation T4a, S4): compare the current
    # stored state of the key against the state the most recent entry's write
    # produced (its ``after`` -- the expected post-state). Drift -- the key
    # updated, deleted or otherwise changed behind the journal's back --
    # refuses the undo before anything moves: the store and the journal stay
    # byte-identical.
    drift = _undo_state_drift(store, key, entry)
    if drift is not None:
        raise ValueError(
            "remember --undo refused: " + drift
            + "; the store and the journal are unchanged"
        )
    if before is None:
        # create-inverse: the journaled write created the key, so the undo
        # deletes it through the store's own per-key delete (T5). A missing
        # key is a reported no-op, never a crash.
        delete_report = store.delete(key)
        inverse = "delete"
        removed: Optional[int] = delete_report.removed
        written = None
    else:
        # update-inverse: the journaled write overwrote the key, so the undo
        # writes the full prior row back through the store's own upsert.
        written = store.write([before])
        inverse = "write-back"
        removed = None
    present_after = bool(store.read(key))

    # The undo is itself reversible (S3): journal the inverse operation with
    # the same line shape. The undo entry's ``before`` is the state the undo
    # replaced (the original entry's ``after`` -- the written record, never
    # absent), so inverting the undo entry with the same rule (write
    # ``before`` back) returns the store to the pre-undo state.
    undo_seq = _remember_journal_append(
        journal_path,
        {
            "ts": datetime.now(timezone.utc).isoformat(),
            "kind": "remember-undo",
            "key": key,
            "before": after,
            "after": before,
        },
    )
    _emit(
        {
            "command": "remember",
            "action": "undo",
            "undone": True,
            "key": key,
            "inverse": inverse,
            "removed": removed,
            "written": written,
            "present_after": present_after,
            "store": str(store_path),
            "journal": str(journal_path),
            "journal_seq": undo_seq,
        }
    )
    return EXIT_OK


# --- migrate: import external memory exports (memory-migration T2, S1) --------

# The export formats ``rhiz migrate`` reads, tried in this order: a JSON array
# (or a single JSON object) of records; JSONL, one JSON object per non-blank
# line; Markdown, where each ``## ``-headed block is one record whose body is
# its content (blocks before the first heading are ignored -- there is no
# title to name them). The order is the contract: a file that parses as JSON
# is never re-read as Markdown.


def _migrate_markdown_records(text: str) -> List[Dict[str, Any]]:
    """Each ``## ``-headed block as one record: title = heading, body = content.

    The minimal Markdown reading the migration contract names: a block's body
    is every line up to the next heading, stripped; text before the first
    heading names no record and is ignored. A heading with an empty body still
    yields a record -- the blank-content refusal downstream counts it, never
    this parser.
    """
    records: List[Dict[str, Any]] = []
    title: Optional[str] = None
    body: List[str] = []
    for line in text.splitlines():
        if line.startswith("## "):
            if title is not None:
                records.append({"title": title, "content": "\n".join(body).strip()})
            title = line[3:].strip()
            body = []
        elif title is not None:
            body.append(line)
    if title is not None:
        records.append({"title": title, "content": "\n".join(body).strip()})
    return records


def _migrate_parse_export(text: str) -> List[Dict[str, Any]]:
    """The export file's text as raw records, or a loud refusal.

    JSON array/object first, then strict JSONL, then Markdown (see the format
    note above). A non-object element, a non-object JSONL line or a file that
    is none of the three is a refusal naming the shape -- never a silent skip.
    """
    if not text.strip():
        raise _Usage("migrate: the export file carries no records")
    try:
        loaded = json.loads(text)
    except ValueError:
        loaded = None
    if loaded is not None:
        if isinstance(loaded, dict):
            return [loaded]
        if isinstance(loaded, list):
            records: List[Dict[str, Any]] = []
            for index, item in enumerate(loaded):
                if not isinstance(item, dict):
                    raise ValueError(
                        f"migrate: export record {index} must be a JSON object, "
                        f"got {type(item).__name__}"
                    )
                records.append(item)
            return records
        raise ValueError(
            "migrate: the export file must be a JSON array of records, a JSON "
            "object, JSONL, or Markdown with ## sections"
        )
    # JSONL: every non-blank line must be a JSON object; one bad line is a
    # refusal naming the line, never a partial read.
    jsonl_records: List[Dict[str, Any]] = []
    for number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            item = json.loads(line)
        except ValueError:
            jsonl_records = []
            break
        if not isinstance(item, dict):
            raise ValueError(
                f"migrate: JSONL line {number} must be a JSON object, got "
                f"{type(item).__name__}"
            )
        jsonl_records.append(item)
    if jsonl_records:
        return jsonl_records
    # Markdown: the last reading. A file that is none of the three refuses.
    records = _migrate_markdown_records(text)
    if not records:
        raise ValueError(
            "migrate: the export file is not a JSON array, JSONL, or Markdown "
            "with ## sections"
        )
    return records


# --- the recoverable migration path (consolidation T4b, S5) -------------------
#
# A crash mid-migration must leave the store either fully migrated or cleanly
# at the pre-migration state, with a deterministic recovery path. The design:
#
# * STAGING: before any mutation -- journal append or store write -- the run
#   writes a staging marker (``<store>.migrate-staging.json``) carrying the
#   full plan: source, store, counts, the journaled entries (with their
#   sequence numbers) and the journal line count before the run.
# * APPLY: the journal entries are appended, then ONE atomic batched store
#   write (``LocalStore.write_batch``), then the import manifest.
# * COMPLETE: the marker is removed -- its lifecycle ends with the run.
# * RECOVER: ``rhiz migrate --resume`` (or a re-run of the same export)
#   reads the pending marker and either COMPLETES the run -- the store
#   already holds every planned record exactly as journaled (the batched
#   write committed before the crash): the manifest is rewritten from the
#   plan and the marker removed -- or ROLLS IT BACK -- the batch never
#   committed: the journal is rolled back to the run's starting line count
#   (verified against the plan, atomic rewrite) and the marker removed.
#   Either way the store ends fully migrated or cleanly at the pre-migration
#   state, and a journal tail that does not match the plan (another writer)
#   or cannot be decoded as UTF-8 (a crash landing mid-character) is a loud
#   manual-review refusal, never a guess.

# The staging marker's version: the on-disk recovery point ``rhiz migrate``
# writes before any mutation and ``--resume`` (or a re-run of the same
# export) completes or rolls back.
_MIGRATE_STAGING_VERSION = 1


def _migrate_staging_path(store_path: str) -> Path:
    """The staging marker beside the store: ``<store>.migrate-staging.json``."""
    return Path(str(store_path) + ".migrate-staging.json")


def _write_text_atomic(path: Path, text: str) -> None:
    """Write *text* to *path* atomically: a temp file in the same directory,
    then ``os.replace``.

    A crash mid-write leaves the previous file intact, never a half-written
    one -- the staging marker and the journal rollback both depend on it.
    """
    handle_fd, temp_name = tempfile.mkstemp(
        dir=str(path.parent), prefix=path.name + ".", suffix=".tmp"
    )
    try:
        with os.fdopen(handle_fd, "w", encoding="utf-8") as handle:
            handle.write(text)
        os.replace(temp_name, str(path))
    except BaseException:
        try:
            os.unlink(temp_name)
        except OSError:
            pass
        raise


def _migrate_journal_entry_count(journal_path: Path) -> int:
    """The journal's non-blank line count -- the marker's rollback anchor."""
    if not journal_path.is_file():
        return 0
    return sum(
        1
        for line in journal_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    )


def _migrate_read_staging(staging_path: Path, store_path: str) -> Dict[str, Any]:
    """The pending marker's plan, validated -- or a loud refusal.

    The marker is the interrupted run's own record: a file that is not
    readable JSON, is not a JSON object, carries an unknown version or
    another store's path, or a plan whose entries are malformed, is corrupt
    -- a refusal that names the marker and asks for manual review, never a
    guess.
    """
    try:
        plan = json.loads(staging_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raise ValueError(
            f"migrate --resume refused: the migration marker {staging_path} "
            "is not readable JSON; the interrupted migration cannot be "
            "recovered automatically -- manual review is required"
        ) from None
    if not isinstance(plan, dict):
        raise ValueError(
            f"migrate --resume refused: the migration marker {staging_path} "
            "is not a JSON object; manual review is required"
        )
    if plan.get("version") != _MIGRATE_STAGING_VERSION:
        raise ValueError(
            f"migrate --resume refused: the migration marker {staging_path} "
            f"carries unknown version {plan.get('version')!r}; manual review "
            "is required"
        )
    if plan.get("status") != "in_progress":
        raise ValueError(
            f"migrate --resume refused: the migration marker {staging_path} "
            "is not an in-progress migration; manual review is required"
        )
    if plan.get("store") != str(store_path):
        raise ValueError(
            f"migrate --resume refused: the migration marker {staging_path} "
            "names a different store than the one resolved; manual review "
            "is required"
        )
    entries = plan.get("entries")
    if not isinstance(entries, list) or not all(
        isinstance(entry, dict) and isinstance(entry.get("key"), str)
        for entry in entries
    ):
        raise ValueError(
            f"migrate --resume refused: the migration marker {staging_path} "
            "carries a malformed plan; manual review is required"
        )
    return plan


def _migrate_entry_landed(store: Any, entry: Dict[str, Any]) -> bool:
    """Whether the interrupted run's write for *entry* is in the store.

    The completion check: the key is present and still holds exactly the
    entry's ``after`` payload -- the same comparison the conditional undo
    uses.
    """
    after = entry.get("after")
    if not isinstance(after, dict):
        return False
    key = str(entry["key"])
    rows = store.read(key)
    if not rows:
        return False
    try:
        return _stored_row_matches_payload(rows[0], store, key, after)
    except (TypeError, ValueError, AttributeError):
        return False


def _migrate_rollback_journal(journal_path: Path, plan: Dict[str, Any]) -> int:
    """Roll the undo journal back to the interrupted run's starting count.

    The rollback half of the recovery (consolidation T4b, S5): the journal
    lines beyond ``journal_lines_before`` are exactly the interrupted run's
    entries (or a partial remnant of its last append -- a byte-prefix of the
    entry's exact journal line, the crash landing mid-write). They are
    verified against the plan and the journal rewritten with only the kept
    lines, atomically. A tail that does not match is a loud refusal: the
    journal changed outside the interrupted migration, and rolling it back
    would destroy someone else's entries. A tail that cannot be decoded as
    UTF-8 (the crash landing mid-character) is the same documented manual-
    review refusal -- the journal is left untouched, never rewritten from a
    lossy decode. Returns the kept line count.
    """
    entries = plan.get("entries") or []
    keep = int(plan.get("journal_lines_before") or 0)
    if not journal_path.is_file():
        if keep > 0:
            raise ValueError(
                "migrate --resume refused: the undo journal is missing, but "
                "the interrupted migration recorded prior entries; the "
                "journal changed outside the migration -- manual review is "
                "required"
            )
        return 0
    try:
        journal_text = journal_path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        raise ValueError(
            f"migrate --resume refused: the undo journal {journal_path} "
            "cannot be decoded as UTF-8 -- the interrupted migration's last "
            "append landed mid-character; the journal cannot be rolled back "
            "automatically -- manual review is required"
        ) from None
    lines = [
        line
        for line in journal_text.splitlines()
        if line.strip()
    ]
    if len(lines) < keep:
        raise ValueError(
            "migrate --resume refused: the undo journal shrank below the "
            "interrupted migration's starting count; the journal changed "
            "outside the migration -- manual review is required"
        )
    for index, line in enumerate(lines[keep:]):
        if index >= len(entries):
            raise ValueError(
                "migrate --resume refused: the undo journal carries entries "
                "beyond the interrupted migration's plan; the journal "
                "changed outside the migration -- manual review is required"
            )
        expected_line = json.dumps(entries[index], sort_keys=True, ensure_ascii=False)
        if line == expected_line:
            continue
        if expected_line.startswith(line):
            # A partial remnant of the interrupted append: the crash landed
            # mid-write, so the line is a byte-prefix of the entry's exact
            # journal line.
            continue
        raise ValueError(
            "migrate --resume refused: the undo journal's tail does not "
            "match the interrupted migration's plan; the journal changed "
            "outside the migration -- manual review is required"
        )
    _write_text_atomic(journal_path, "".join(line + "\n" for line in lines[:keep]))
    return keep


def _migrate_resume_report(
    plan: Dict[str, Any], store_path: str, outcome: str
) -> Dict[str, Any]:
    """The ``--resume`` report: the outcome (``completed``/``rolled_back``) and the paths."""
    return {
        "command": "migrate",
        "action": "resume",
        "resumed": outcome,
        "source": plan.get("source"),
        "store": str(store_path),
        "kept": plan.get("kept"),
        "manifest": str(Path(str(store_path) + ".import-manifest.json")),
        "journal": str(Path(str(store_path) + ".undo.jsonl")),
    }


def _migrate_recover(store: Any, staging_path: Path, plan: Dict[str, Any]) -> str:
    """Complete or roll back an interrupted migration; return the outcome.

    ``"completed"`` -- the store already holds every planned record exactly
    as journaled (the batched write committed before the interruption): the
    import manifest is rewritten from the plan and the marker removed.
    ``"rolled_back"`` -- the store does not hold the plan (the atomic batch
    never committed): the journal is rolled back to the run's starting line
    count (verified against the plan) and the marker removed, leaving the
    store and the journal cleanly at the pre-migration state.
    """
    from memory_backup import IMPORT_MANIFEST_VERSION

    entries = plan.get("entries") or []
    store_path = str(plan["store"])
    if entries and all(_migrate_entry_landed(store, entry) for entry in entries):
        # The batched write committed: complete the interrupted run.
        manifest = {
            "version": IMPORT_MANIFEST_VERSION,
            "source": str(plan.get("source")),
            "store": store_path,
            "kept": int(plan.get("kept") or len(entries)),
            "invalidated": int(plan.get("invalidated") or 0),
            "skipped_blank": int(plan.get("skipped_blank") or 0),
            "records": [str(entry["key"]) for entry in entries],
            "migrated_at": datetime.now(timezone.utc).isoformat(),
        }
        manifest_path = Path(store_path + ".import-manifest.json")
        manifest_path.write_text(
            json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        staging_path.unlink()
        return "completed"
    # The batch never committed: roll the journal back and clear the marker.
    _migrate_rollback_journal(Path(store_path + ".undo.jsonl"), plan)
    staging_path.unlink()
    return "rolled_back"


def _cmd_migrate(args: argparse.Namespace) -> int:
    """``rhiz migrate`` -- import external memory exports (memory-migration T2).

    The deterministic migration layer's CLI surface (S1): read an external
    export file (``--from``: a JSON array of records, JSONL, or Markdown with
    ``## `` sections), run every record through the T1 adapter
    (``memory_migration.adapt_batch``), and write every kept record through
    the existing remember validation/journal path -- the secret filter and
    the append-only undo journal beside the store -- with the store writes
    batched into ONE transaction (``local_store.write_batch``, memory-
    migration T5) instead of N per-record writes, so «migrar con
    performance» holds for large exports. Migrated memories are
    indistinguishable from natively remembered ones and are undoable with
    ``remember --undo``.

    Fail-closed semantics, stated so they are not mistaken for leniency:

    * A record with no content is refused by the adapter
      (``MissingContentError``); the run counts it (``skipped_blank``) and
      migrates the rest -- the batch never crashes on one blank record.
    * A record that matches a secret pattern refuses the whole migration
      before anything is written: the scan covers every kept record's content,
      title and source plus the command-level provenance and scope, and the
      refusal names the pattern categories only, never a matched fragment.
    * The store is the same resolution remember uses (``--store``, else the
      configured ``localStorePath``); the write travels the version-1 store's
      own upsert -- no second store format is ever created.

    The run records an import manifest (source, store, counts, kept ids,
    timestamp) as the versioned ``import_manifest`` sidecar kind
    (``memory_backup.IMPORT_MANIFEST_VERSION``) at ``<store>.import-
    manifest.json``, so backup/restore validates it like every other kind.

    The migration is recoverable after an interruption (consolidation T4b,
    S5): before any mutation -- journal append or store write -- the run
    writes a staging marker (``<store>.migrate-staging.json``) carrying the
    full plan (source, store, counts, the journaled entries with their
    sequence numbers, and the journal line count before the run); the marker
    is removed when the run completes. A crash anywhere after staging leaves
    the marker behind, and ``rhiz migrate --resume`` -- or a re-run of the
    same export -- recovers it deterministically: COMPLETES the run when the
    store already holds every planned record exactly as journaled (the
    batched write committed: the manifest is rewritten from the plan, the
    marker removed), or ROLLS IT BACK when the batch never committed (the
    undo journal is rolled back to the run's starting line count, verified
    against the plan, and the marker removed). Either way the store ends
    fully migrated or cleanly at the pre-migration state; a journal tail
    that does not match the plan (another writer) or cannot be decoded as
    UTF-8 (a crash landing mid-character) is a loud refusal asking
    for manual review, never a guess. A pending marker also guards a fresh
    run: migrating a DIFFERENT export while one is pending is a refusal
    naming the remedy.

    Exit codes: 0 ok; 1 validation (secret refusal, bad export shape, store
    failure, a corrupt or conflicting pending marker); 2 usage (missing
    --from without --resume, missing --store, unknown type).
    """
    from local_store import LocalStore
    from memory_backup import IMPORT_MANIFEST_VERSION
    from memory_migration import MissingContentError, adapt_batch, adapt_record

    # The store: the flag, else the configured localStorePath -- the same
    # resolution remember uses.
    store_path = args.store
    if store_path:
        store_path = os.path.expanduser(store_path)
    else:
        store_path, _source = _resolve_local_store_path()
    if not store_path:
        raise _Usage(
            "migrate needs --store PATH or a configured localStorePath "
            "(RHIZOMA_LOCAL_STORE_PATH or the settings chain)"
        )

    # The recoverable path (consolidation T4b, S5): a pending staging marker
    # is the interrupted run's recovery point. --resume completes or rolls it
    # back; a plain run of the same export recovers it first (completing it,
    # or rolling it back and migrating fresh); a different export is a loud
    # refusal while one is pending.
    resume = bool(getattr(args, "resume", False))
    staging_path = _migrate_staging_path(store_path)
    if resume:
        source_path = os.path.expanduser(args.source) if args.source else None
        if not staging_path.is_file():
            raise ValueError(
                "migrate --resume refused: no interrupted migration to "
                f"recover -- no migration marker at {staging_path}"
            )
        plan = _migrate_read_staging(staging_path, store_path)
        if source_path is not None and plan.get("source") != source_path:
            raise ValueError(
                "migrate --resume refused: the interrupted migration is of a "
                f"different export ({plan.get('source')!r}); recover it "
                "without --from, or migrate the pending export first"
            )
        store = LocalStore(store_path)
        outcome = _migrate_recover(store, staging_path, plan)
        _emit(_migrate_resume_report(plan, store_path, outcome))
        return EXIT_OK
    if args.source is None:
        raise _Usage(
            "migrate needs --from PATH (the export file), or --resume to "
            "complete or roll back an interrupted migration"
        )
    source_path = os.path.expanduser(args.source)
    if staging_path.is_file():
        plan = _migrate_read_staging(staging_path, store_path)
        if plan.get("source") != source_path:
            raise ValueError(
                "migrate refused: an interrupted migration of a different "
                f"export is pending (marker: {staging_path}); complete or "
                "roll it back with rhiz migrate --resume --store PATH before "
                "migrating this export"
            )
        store = LocalStore(store_path)
        outcome = _migrate_recover(store, staging_path, plan)
        if outcome == "completed":
            # The interrupted run's write committed: the re-run completes it
            # instead of writing a second time.
            _emit(_migrate_resume_report(plan, store_path, outcome))
            return EXIT_OK
        # rolled_back: the store and the journal are cleanly at the
        # pre-migration state; fall through to a fresh run of the same export.

    # The export file.
    try:
        export_text = Path(source_path).read_text(encoding="utf-8")
    except OSError as exc:
        raise ValueError(f"migrate: cannot read the export file {source_path}: {exc}")
    records = _migrate_parse_export(export_text)

    # The blank-content prefilter: the adapter is the only content validator
    # (no duplicated alias logic); a record it refuses for missing content is
    # counted and skipped, the rest of the batch migrates.
    eligible: List[Dict[str, Any]] = []
    skipped_blank = 0
    for raw in records:
        try:
            adapt_record(raw)
        except MissingContentError:
            skipped_blank += 1
            continue
        eligible.append(raw)
    kept, invalidated = adapt_batch(eligible)

    # The type: the shipped functional memory levels, nothing else (the same
    # vocabulary remember accepts).
    memory_type = str(args.type).strip().lower()
    if memory_type not in MEMORY_TYPES:
        raise ValueError(
            f"unknown memory type {args.type!r}; expected one of "
            + ", ".join(repr(name) for name in MEMORY_TYPES)
        )

    # Provenance and scope: the same environment-derived defaults remember
    # uses; the provenance is the source of a record that carries none.
    project = _remember_project()
    provenance = args.provenance
    if provenance is None:
        provenance = "rhiz-cli" + (f":{project}" if project else "")
    provenance = str(provenance).strip()
    if not provenance:
        raise _Usage("--provenance must be a non-empty string")

    scope = _parse_scope(args.scope)
    if scope is None:
        if project is None:
            raise _Usage(
                "--scope is required: no project could be derived from the "
                "environment (RHIZOMA_WORKSPACE or the working directory)"
            )
        scope = {"project": project}
    else:
        from candidate_store import normalize_scope

        normalize_scope(scope)

    # The secret filter (S3), fail closed BEFORE anything is written: every
    # kept record's free text plus the command-level provenance and scope.
    # The refusal names the pattern categories only, never a fragment.
    scope_text = json.dumps(scope, sort_keys=True, ensure_ascii=False)
    categories = set(_secret_categories(provenance) + _secret_categories(scope_text))
    matched_records = 0
    for record in kept:
        record_categories = _secret_categories(
            str(record.get("content", ""))
            + "\n"
            + str(record.get("title", ""))
            + "\n"
            + str(record.get("source", ""))
        )
        if record_categories:
            matched_records += 1
            categories.update(record_categories)
    if categories:
        raise ValueError(
            "migrate refused: "
            + (
                f"{matched_records} record(s) and/or the command provenance/scope "
                "match secret patterns ("
            )
            + ", ".join(sorted(categories))
            + "); nothing was written -- remove the credential(s) and retry"
        )

    # The writes: the remember validation/journal path, journal first, then
    # ONE batched store write (memory-migration T5). Every kept record's undo
    # entry is appended before any store write -- the same order remember
    # uses, so every migrated write is reversible through ``remember --undo``
    # -- and the store writes travel as a single transaction
    # (``LocalStore.write_batch``), so a large migration is one commit
    # instead of N per-record writes.
    store = LocalStore(store_path)
    journal_path = Path(str(store_path) + ".undo.jsonl")
    payloads: List[Dict[str, Any]] = []
    entries: List[Dict[str, Any]] = []
    for record in kept:
        record_id = str(record["id"])
        payload: Dict[str, Any] = {
            "id": record_id,
            "title": record["title"],
            "content": record["content"],
            # The record's own source when it carries one, else the command
            # provenance.
            "source": record["source"] or provenance,
            "tags": list(record["tags"]),
            "valid_from": record["valid_from"],
            "salience": record["salience"],
            "valence": record["valence"],
        }
        # The external record's unknown keys ride the metadata column; the
        # command's type and scope win over same-named external keys.
        payload.update(record["metadata"])
        payload["type"] = memory_type
        payload["scope"] = scope
        prior = _remember_prior_row(store, record_id)
        entries.append(
            {
                "ts": datetime.now(timezone.utc).isoformat(),
                "kind": "remember",
                "key": record_id,
                "before": prior,
                "after": payload,
            }
        )
        payloads.append(payload)
    if payloads:
        # The staging marker (consolidation T4b, S5): the on-disk recovery
        # point, written BEFORE any mutation -- journal append or store
        # write. A crash anywhere after this point leaves the marker behind;
        # ``rhiz migrate --resume`` (or a re-run of the same export) then
        # completes the run (the batched write committed: the manifest is
        # rewritten, the marker removed) or rolls it back (the batch never
        # committed: the journal returns to its pre-run line count, the
        # marker removed) -- the store ends fully migrated or cleanly at the
        # pre-migration state, deterministically.
        journal_lines_before = _migrate_journal_entry_count(journal_path)
        staged_entries = [
            dict(entry, seq=journal_lines_before + index + 1)
            for index, entry in enumerate(entries)
        ]
        staging = {
            "version": _MIGRATE_STAGING_VERSION,
            "status": "in_progress",
            "source": str(source_path),
            "store": str(store_path),
            "type": memory_type,
            "provenance": provenance,
            "scope": scope,
            "kept": len(kept),
            "invalidated": len(invalidated),
            "skipped_blank": skipped_blank,
            "journal_lines_before": journal_lines_before,
            "entries": staged_entries,
            "started_at": datetime.now(timezone.utc).isoformat(),
        }
        _write_text_atomic(
            staging_path,
            json.dumps(staging, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        )
        for entry in entries:
            _remember_journal_append(journal_path, entry)
        store.write_batch(payloads)

    # The import manifest: a versioned sidecar kind, so backup/restore
    # validates it like every other kind.
    manifest = {
        "version": IMPORT_MANIFEST_VERSION,
        "source": str(source_path),
        "store": str(store_path),
        "kept": len(kept),
        "invalidated": len(invalidated),
        "skipped_blank": skipped_blank,
        "records": [str(record["id"]) for record in kept],
        "migrated_at": datetime.now(timezone.utc).isoformat(),
    }
    manifest_path = Path(str(store_path) + ".import-manifest.json")
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    # Completion (consolidation T4b, S5): the staging marker's lifecycle ends
    # with the run -- the store is fully migrated and the manifest is on
    # disk, so the recovery point is no longer needed.
    if payloads:
        staging_path.unlink()

    _emit(
        {
            "command": "migrate",
            "source": str(source_path),
            "store": str(store_path),
            "kept": len(kept),
            "invalidated": len(invalidated),
            "skipped_blank": skipped_blank,
            "manifest": str(manifest_path),
            "journal": str(journal_path),
        }
    )
    return EXIT_OK


_COMMANDS = {
    "search": _cmd_search,
    "context": _cmd_context,
    "remember": _cmd_remember,
    "migrate": _cmd_migrate,
    "export-view": _cmd_export_view,
    "backup": _cmd_backup,
    "restore": _cmd_restore,
    "cache": _cmd_cache,
    "envelope": _cmd_envelope,
    "doctor": _cmd_doctor,
    "init": _cmd_init,
    "capabilities": _cmd_capabilities,
    "gaia": _cmd_gaia,
    "studio": _cmd_studio,
}


# --- the parser -------------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rhiz",
        description=(
            "Rhizoma: the unified product CLI -- search, "
            "context, remember, migrate, view export, backup/restore, cache "
            "maintenance, "
            "envelope merge, doctor, init, the capabilities readout, the "
            "opt-in gaia caretaker and the read-only local web UI (studio) "
            "over the shipped modules."
        ),
        epilog=_EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")

    search = sub.add_parser(
        "search",
        help="rank the wiki's notes for a query (semantic when configured, keyword offline)",
    )
    search.add_argument(
        "--query",
        default=None,
        help="the query text (required unless --batch)",
    )
    search.add_argument(
        "--top-k",
        type=int,
        default=None,
        help=(
            "maximum results (default: the facade's; in --batch mode, the "
            "default for lines that omit top_k)"
        ),
    )
    search.add_argument(
        "--scope",
        default=None,
        help=(
            "a JSON scope filter object (in --batch mode, the default for "
            "lines that omit scope)"
        ),
    )
    search.add_argument(
        "--expand",
        action="store_true",
        help=(
            "enable the opt-in semantic candidate expansion for this invocation "
            "only (the candidate_expansion capability still governs the "
            "default): a bounded corpus slice from the Engram store merges "
            "through the retriever when a semantic provider is configured; "
            "byte-identical output otherwise"
        ),
    )
    search.add_argument(
        "--batch",
        action="store_true",
        help=(
            "batch mode: read one JSON request per line from stdin "
            '({"query": "...", optional "top_k" and "scope"}) and write one '
            "JSONL line per request to stdout -- the same result shape as a "
            "single query, with per-line error isolation; the facade and the "
            "candidate source resolve once for the whole batch; mutually "
            "exclusive with --query"
        ),
    )

    context = sub.add_parser(
        "context",
        help="a token-budgeted context bundle for a query",
    )
    context.add_argument("--query", required=True, help="the query text")
    context.add_argument("--max-tokens", type=int, required=True, help="the strict token budget")
    context.add_argument("--top-k", type=int, default=None, help="maximum candidates (default: the facade's)")
    context.add_argument("--scope", default=None, help="a JSON scope filter object")

    remember = sub.add_parser(
        "remember",
        help=(
            "write a validated memory to the local store (secret-filtered "
            "before the write, journaled for reversibility); --undo undoes "
            "the most recent journaled write, refusing on drift"
        ),
    )
    remember.add_argument(
        "body",
        nargs="?",
        default=None,
        help=(
            "the memory body (positional; or --content, or piped stdin -- "
            "at least one source is required)"
        ),
    )
    remember.add_argument(
        "--content",
        default=None,
        help="the memory body (mutually exclusive with the positional argument)",
    )
    remember.add_argument(
        "--type",
        default=None,
        help=(
            "the memory type, one of: " + ", ".join(MEMORY_TYPES)
            + " (required for a write; unused with --undo)"
        ),
    )
    remember.add_argument(
        "--provenance",
        default=None,
        help=(
            "where the memory came from (default: derived from the "
            "environment -- rhiz-cli:<project>, the project from "
            "RHIZOMA_WORKSPACE or the working directory)"
        ),
    )
    remember.add_argument(
        "--scope",
        default=None,
        help=(
            'a JSON scope filter object, the same shape as search --scope '
            '(default: derived from the environment -- {"project": <project>})'
        ),
    )
    remember.add_argument(
        "--store",
        default=None,
        help=(
            "the LocalStore to write (default: the configured localStorePath "
            "-- RHIZOMA_LOCAL_STORE_PATH or the settings chain)"
        ),
    )
    remember.add_argument(
        "--id",
        default=None,
        help="the record id (default: a generated mem-<uuid4> id)",
    )
    remember.add_argument(
        "--undo",
        action="store_true",
        help=(
            "undo the most recent journaled remember (mutually exclusive "
            "with every write argument; takes no content). The undo is "
            "conditional: it refuses on drift -- when the key was updated, "
            "deleted or otherwise changed behind the journal's back it "
            "exits 1 and leaves the store and the journal unchanged, "
            "comparing the key's current state against the state the "
            "journaled write produced"
        ),
    )

    migrate = sub.add_parser(
        "migrate",
        help=(
            "import external memory exports (JSON array, JSONL or Markdown "
            "## sections) through the deterministic adapter into the local "
            "store, via the remember validation/journal path; records an "
            "import manifest sidecar; recoverable after an interruption "
            "(--resume completes or rolls back the interrupted run)"
        ),
    )
    migrate.add_argument(
        "--from",
        dest="source",
        required=False,
        default=None,
        help=(
            "the external export file: a JSON array of records, JSONL, or "
            "Markdown whose ## sections are records (required unless "
            "--resume)"
        ),
    )
    migrate.add_argument(
        "--resume",
        action="store_true",
        help=(
            "recover an interrupted migration from the staging marker "
            "(<store>.migrate-staging.json): complete it when the store is "
            "already fully migrated (the manifest is rewritten, the marker "
            "removed), or roll it back when the batched write never "
            "committed (the undo journal returns to its pre-migration line "
            "count, the marker removed) -- a crash mid-migration therefore "
            "leaves the store fully migrated or cleanly at the "
            "pre-migration state. A journal tail that cannot be decoded as "
            "UTF-8 (a crash landing mid-character) is a manual-review "
            "refusal, never a guess. --from is optional and must name the "
            "pending export when given"
        ),
    )
    migrate.add_argument(
        "--store",
        default=None,
        help=(
            "the LocalStore to write (default: the configured localStorePath "
            "-- RHIZOMA_LOCAL_STORE_PATH or the settings chain)"
        ),
    )
    migrate.add_argument(
        "--type",
        default="long_term",
        help=(
            "the memory type for migrated records, one of: "
            + ", ".join(MEMORY_TYPES)
            + " (default: long_term)"
        ),
    )
    migrate.add_argument(
        "--provenance",
        default=None,
        help=(
            "the provenance for records that carry none (default: derived "
            "from the environment -- rhiz-cli:<project>)"
        ),
    )
    migrate.add_argument(
        "--scope",
        default=None,
        help=(
            'a JSON scope filter object, the same shape as search --scope '
            '(default: derived from the environment -- {"project": <project>})'
        ),
    )

    export_view = sub.add_parser(
        "export-view",
        help=(
            "write a rhizoma-view/1 graph JSON for the GPUI host from "
            "records, the demo graph, or the local store, optionally a "
            "self-contained static HTML view with --html"
        ),
    )
    export_view.add_argument("--out", required=True, help="the target graph JSON path")
    export_view.add_argument(
        "--store",
        default=None,
        help=(
            "export the LocalStore at PATH through the read-only store-row "
            "seam (mutually exclusive with --from-file/--demo; with no "
            "source flag and no --store, the configured localStorePath is "
            "what export-view reads)"
        ),
    )
    export_view.add_argument(
        "--html",
        default=None,
        help=(
            "also write a self-contained static HTML view of the exported "
            "graph to PATH (read-only: the JSON report on stdout is "
            "unchanged)"
        ),
    )
    export_view.add_argument(
        "--from-file", default=None, help="a JSON array of node records"
    )
    export_view.add_argument(
        "--relations-file", default=None, help="a JSON array of relation records"
    )
    export_view.add_argument(
        "--demo", action="store_true", help="emit the tiny seeded demo graph"
    )

    backup = sub.add_parser(
        "backup",
        help="pack sidecar files into a deterministic, checksummed bundle",
    )
    backup.add_argument("--out", required=True, help="the bundle zip path")
    backup.add_argument(
        "--store",
        default=None,
        help=(
            "back up the LocalStore at PATH through the store's own atomic "
            "backup (mutually exclusive with the source files; with no files "
            "named and no --store, the configured localStorePath is what "
            "backup packs)"
        ),
    )
    backup.add_argument("files", nargs="*", help="the source files to pack")
    backup.add_argument(
        "--created-at",
        default=None,
        help="the bundle timestamp (ISO-8601; default: now, UTC)",
    )

    restore = sub.add_parser(
        "restore",
        help="restore a bundle into a directory, checksum-verified",
    )
    restore.add_argument(
        "bundle",
        help=(
            "the backup to restore: a bundle zip in file mode, a store backup "
            "file with --store"
        ),
    )
    restore.add_argument(
        "--target",
        default=None,
        help=(
            "the target directory (file mode; mutually exclusive with --store; "
            "with no --target and no --store, the configured localStorePath is "
            "the target)"
        ),
    )
    restore.add_argument(
        "--store",
        default=None,
        help=(
            "restore the backup file into the LocalStore at PATH through the "
            "store's own version-gated atomic restore (mutually exclusive "
            "with --target)"
        ),
    )
    restore.add_argument(
        "--overwrite",
        action="store_true",
        help="replace existing target files (file mode only)",
    )

    cache = sub.add_parser(
        "cache",
        help="maintenance for the derived RNA embedding cache",
    )
    cache_sub = cache.add_subparsers(dest="operation", required=True)
    for name, help_text in (
        ("stats", "report the on-disk shape as JSON (read-only, never raises)"),
        ("verify", "replay snapshot + journal and report consistency (read-only)"),
        ("compact", "fold the journal into a deterministic snapshot, atomically"),
    ):
        operation = cache_sub.add_parser(name, help=help_text)
        operation.add_argument(
            "path", help="the cache snapshot path (its journal is the .journal sibling)"
        )
    reset = cache_sub.add_parser(
        "reset", help="purge the derived RNA, optionally after a verified backup"
    )
    reset.add_argument(
        "path", help="the cache snapshot path (its journal is the .journal sibling)"
    )
    reset.add_argument(
        "--backup",
        default=None,
        help="backup location: the cache files are moved there (snapshot to "
        "PATH, journal to PATH.journal) and verified before anything is removed",
    )

    envelope = sub.add_parser(
        "envelope",
        help="A2A portable memory envelopes",
    )
    envelope_sub = envelope.add_subparsers(dest="operation", required=True)
    merge = envelope_sub.add_parser(
        "merge",
        help="append-only merge of a local and an incoming envelope",
    )
    merge.add_argument("local", help="the local envelope JSON")
    merge.add_argument("incoming", help="the incoming envelope JSON")
    merge.add_argument(
        "--out",
        default=None,
        help="write the merged envelope here (inherits the local envelope's metadata)",
    )

    doctor = sub.add_parser(
        "doctor",
        help=(
            "read-only local-first readiness report over the resolved "
            "provider configuration"
        ),
    )
    doctor.add_argument(
        "--no-probe",
        action="store_true",
        help="skip the network probe (every endpoint reports reachable: null)",
    )

    init = sub.add_parser(
        "init",
        help="write a local-first settings file with embed and rerank on loopback",
    )
    init.add_argument(
        "--path",
        default=None,
        help=(
            "the settings file to write (default: the path the product reads "
            "first -- RHIZOMA_SETTINGS, legacy SMART_RETRIEVAL_SETTINGS, else "
            "~/.pi/agent/rhizoma.json)"
        ),
    )
    init.add_argument(
        "--embed-url",
        default=None,
        help=f"the embeddings endpoint (default: {INIT_DEFAULT_BASE_URL})",
    )
    init.add_argument(
        "--rerank-url",
        default=None,
        help=f"the rerank endpoint (default: {INIT_DEFAULT_BASE_URL})",
    )
    init.add_argument(
        "--embed-model",
        default=None,
        help=f"the embeddings model (default: {INIT_DEFAULT_EMBED_MODEL})",
    )
    init.add_argument(
        "--rerank-model",
        default=None,
        help=(
            "the rerank model (default: null -- the repository ships no rerank "
            "model name, and init never invents one)"
        ),
    )
    init.add_argument(
        "--local-only",
        action="store_true",
        help=(
            "activate the local-only guarantee for the written configuration: "
            "refuse non-loopback embed/rerank endpoints (the shipped guard, "
            "as under RHIZOMA_LOCAL_ONLY) and write the settings chain's "
            "localOnly key so the guarantee is durable for the file"
        ),
    )
    init.add_argument(
        "--force",
        action="store_true",
        help="overwrite an existing settings file",
    )

    studio = sub.add_parser(
        "studio",
        help=(
            "serve the local web UI over stored data (loopback only, stdlib "
            "only, offline; opt-in admin mode for Gaia review and approval)"
        ),
    )
    studio.add_argument(
        "--port",
        type=int,
        default=8765,
        help="the port to bind (default: 8765; 0 lets the OS pick one)",
    )
    studio.add_argument(
        "--host",
        default="127.0.0.1",
        help=(
            "the host to bind (default: 127.0.0.1; only loopback hosts are "
            "accepted -- 127.0.0.1, localhost, ::1 -- and a non-loopback "
            "host is refused before a socket exists)"
        ),
    )
    studio.add_argument(
        "--db",
        default=None,
        help=(
            "the local store path to read (default: "
            "~/.local/share/rhizoma/store.sqlite3)"
        ),
    )
    studio.add_argument(
        "--admin",
        action="store_true",
        help=(
            "opt-in admin mode (never default): print a per-session random "
            "token to this console -- never stored, never re-served -- and "
            "accept the allowlisted Gaia mutations (plan apply, quarantine "
            "restore) only when the client sends the token in the "
            "X-Rhizoma-Admin-Token header; every other write stays refused"
        ),
    )
    studio.add_argument(
        "--gaia-state-dir",
        default=None,
        help=(
            "the gaia caretaker state directory (default: the documented "
            "~/.local/share/rhizoma/gaia); --admin or this flag enables the "
            "read-only gaia views, which report an honest unavailable when "
            "the caretaker has never run"
        ),
    )

    cap_parser = sub.add_parser(
        "capabilities",
        help=(
            "read-only machine envelope: the resolved capability catalogue "
            "for one workspace (what this process would publish)"
        ),
    )
    cap_parser.add_argument(
        "--workspace",
        default=None,
        help=(
            "the workspace directory to resolve (default: the process cwd, "
            "or RHIZOMA_WORKSPACE when set)"
        ),
    )

    gaia = sub.add_parser(
        "gaia",
        help=(
            "the opt-in memory caretaker: provision the approval, run bounded "
            "incremental cycles, review/cure/reorder/purge/restore/expire, "
            "status/trace readouts and the cron/kron scheduler line"
        ),
    )
    gaia_sub = gaia.add_subparsers(dest="operation", required=True,
                                  metavar="OPERATION")

    def _add_gaia_op_flags(parser):
        """The shared operation flags: every link of the resolution chain."""
        parser.add_argument(
            "--store",
            default=None,
            help=(
                "the LocalStore path (flag > RHIZOMA_GAIA_STORE_PATH > "
                "gaiaStorePath > RHIZOMA_LOCAL_STORE_PATH > localStorePath > "
                "the documented default)"
            ),
        )
        parser.add_argument(
            "--state-dir",
            default=None,
            help=(
                "the caretaker state directory (flag > RHIZOMA_GAIA_STATE_DIR "
                "> gaiaStateDir > the documented default)"
            ),
        )
        parser.add_argument(
            "--batch-size", type=int, default=None,
            help=(
                "the bounded window size (flag > RHIZOMA_GAIA_BATCH_SIZE > "
                "gaiaBatchSize > the engine's 50)"
            ),
        )
        parser.add_argument(
            "--max-actions-per-run", type=int, default=None,
            help="the mutating-action cap per cycle (flag only; the engine's 200)",
        )
        parser.add_argument(
            "--max-state-bytes", type=int, default=None,
            help=(
                "the total state budget (flag > RHIZOMA_GAIA_MAX_STATE_BYTES "
                "> gaiaMaxStateBytes > the engine's 64 MiB)"
            ),
        )
        parser.add_argument(
            "--agent-model", default=None,
            help=(
                "the optional agent model (flag > RHIZOMA_GAIA_AGENT_MODEL > "
                "gaiaAgentModel; unset = the deterministic planner)"
            ),
        )
        parser.add_argument(
            "--agent-base-url", default=None,
            help=(
                "the optional agent endpoint (flag > RHIZOMA_GAIA_AGENT_BASE_URL "
                "> gaiaAgentBaseUrl); refused under localOnly when not loopback, "
                "falling back to the deterministic planner"
            ),
        )
        parser.add_argument(
            "--json", action="store_true",
            help=(
                "emit the JSON document (the CLI's contract; accepted so "
                "scheduler lines stay explicit)"
            ),
        )

    gaia_run = gaia_sub.add_parser(
        "run",
        help=(
            "one bounded incremental cycle (review -> cure -> reorder -> "
            "purge), resuming from the durable cursor"
        ),
    )
    _add_gaia_op_flags(gaia_run)
    gaia_run.add_argument(
        "--once", action="store_true",
        help=(
            "one bounded cycle -- the default: successive invocations resume "
            "from the cursor, so --once never changes the behaviour"
        ),
    )

    for gaia_name, gaia_help in (
        ("review", "the read-only findings pass over the bounded window (never mutates the store)"),
        ("cure", "the safe deterministic cleanups: dedup supersede + invalidation sidecar"),
        ("reorder", "the placement plan, applied reversibly through the ledger"),
        ("purge", "candidates to the quarantine, never irreversible by default"),
        ("expire", "permanently delete ONLY expired quarantine entries (explicit)"),
    ):
        _add_gaia_op_flags(gaia_sub.add_parser(gaia_name, help=gaia_help))

    gaia_restore = gaia_sub.add_parser(
        "restore",
        help="quarantined entries (and an optional backup file) back into the store",
    )
    _add_gaia_op_flags(gaia_restore)
    gaia_restore.add_argument(
        "--key", action="append", default=None,
        help="a quarantined key to restore (repeatable; default: all)",
    )
    gaia_restore.add_argument(
        "--backup-path", default=None,
        help="a backup file to restore through the store's restore surface",
    )

    gaia_status = gaia_sub.add_parser(
        "status",
        help=(
            "the caretaker state, the lock, the caps and the observed "
            "footprint (read-only, needs no opt-in)"
        ),
    )
    _add_gaia_op_flags(gaia_status)

    gaia_trace = gaia_sub.add_parser(
        "trace",
        help="the bounded recent trace entries and their bytes (read-only)",
    )
    _add_gaia_op_flags(gaia_trace)
    gaia_trace.add_argument(
        "--limit", type=int, default=20,
        help="the number of recent entries to report (default: 20)",
    )

    gaia_cron = gaia_sub.add_parser(
        "cron",
        help=(
            "print a crontab/kron-compatible non-interactive invocation line "
            "(never installs it: the user's crontab is theirs)"
        ),
    )
    gaia_cron.add_argument(
        "--store", default=None,
        help="the store the printed line names (same chain as the operations)",
    )
    gaia_cron.add_argument(
        "--state-dir", default=None,
        help="the state dir the printed line names (same chain as the operations)",
    )
    gaia_cron.add_argument(
        "--schedule", default=None,
        help=f"the crontab schedule (default: {GAIA_DEFAULT_SCHEDULE})",
    )
    gaia_cron.add_argument(
        "--print", action="store_true",
        help="print the line (the JSON document always carries it)",
    )

    gaia_provision = gaia_sub.add_parser(
        "provision",
        help=(
            "approve the opt-in and write the caretaker settings keys "
            "non-destructively (never a credential)"
        ),
    )
    gaia_provision.add_argument(
        "--path", default=None,
        help=(
            "the settings file to write (default: the path the product reads "
            "first -- RHIZOMA_SETTINGS, legacy SMART_RETRIEVAL_SETTINGS, else "
            "~/.pi/agent/rhizoma.json)"
        ),
    )
    gaia_provision.add_argument(
        "--store-path", default=None,
        help="the gaiaStorePath value to write (the caretaker's LocalStore)",
    )
    gaia_provision.add_argument(
        "--state-dir", default=None,
        help="the gaiaStateDir value to write (the caretaker's state dir)",
    )
    gaia_provision.add_argument(
        "--agent-model", default=None,
        help="the gaiaAgentModel value to write (the agent of the turn)",
    )
    gaia_provision.add_argument(
        "--agent-base-url", default=None,
        help=(
            "the gaiaAgentBaseUrl value to write (http(s), no credential; "
            "refused under localOnly when not loopback)"
        ),
    )
    gaia_provision.add_argument(
        "--batch-size", type=int, default=None,
        help="the gaiaBatchSize value to write",
    )
    gaia_provision.add_argument(
        "--max-state-bytes", type=int, default=None,
        help="the gaiaMaxStateBytes value to write",
    )
    gaia_provision.add_argument(
        "--schedule", default=None,
        help="include a suggested cron line with this schedule in the report",
    )
    gaia_provision.add_argument(
        "--dry-run", action="store_true",
        help="print the intended changes without writing",
    )
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    """``rhiz [COMMAND] ...`` -- the product entry point.

    Returns the documented exit code: 0 success (JSON on stdout), 1 runtime or
    validation error (message on stderr, empty stdout), 2 usage. Never prints a
    credential; never writes outside the paths the command names.
    """
    try:
        args = _build_parser().parse_args(argv)
    except SystemExit as exc:
        # argparse's own refusals (usage errors, --help) exit with their code;
        # the CLI reports them as its documented codes instead of raising.
        return int(exc.code) if isinstance(exc.code, int) else EXIT_USAGE
    try:
        return _COMMANDS[args.command](args)
    except _Usage as exc:
        sys.stderr.write(f"rhiz: {exc}\n")
        return EXIT_USAGE
    except (BackupError, CacheMaintenanceError, ValueError, OSError) as exc:
        sys.stderr.write(f"rhiz: {exc}\n")
        return EXIT_ERROR


if __name__ == "__main__":
    sys.exit(main())