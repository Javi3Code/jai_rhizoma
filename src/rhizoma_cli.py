"""``rhiz`` — the unified product CLI over the shipped modules.

Spec: ``odd/tasks/rhizoma-rebrand.md``, T1 (S1, S4). One stdlib-only entry
point -- the ``rhiz`` console script (legacy alias ``jai-ctx``, same main) and
``python -m rhizoma_cli`` -- over the
surfaces the repository already ships, so adoption needs no new code:

* ``search`` / ``context`` rank the wiki's notes through the
  ``ContextRetrieval`` facade. The candidates are the wiki rows at
  ``RHIZOMA_WIKI_PATH`` (the shipped default otherwise), scored with the same
  ``candidate_store.keyword_score`` the SQL adapters reproduce; the facade
  ranks them semantically when the environment configures a provider, and the
  keyword fallback ranks them with no API key and no network. A zero-overlap
  query abstains (``[]``), exactly as ``smart_search`` does. ``search`` also
  takes ``--expand`` (product-evolution E3b, S13/S15): it enables the opt-in
  semantic candidate expansion for that invocation only -- the
  ``candidate_expansion`` capability still governs the default (off, and the
  output is then byte-identical to HEAD) -- reading a bounded corpus slice
  from the Engram store (``NAN_ENGRAM_DB`` or the shipped default) and handing
  it, with the expansion limit, to the retriever when a semantic provider is
  configured; without a semantic provider or without an available store the
  output is byte-identical, and no stored rule is ever edited.
* ``export-view`` maps records/relations into the ``rhizoma-view/1``
  document through ``memory_view_export.write_graph`` (validated, atomic), or
  emits the tiny documented demo graph with ``--demo``. With ``--html PATH``
  the same records also render as one self-contained static HTML view written
  atomically to PATH (product-evolution E4, S11); without the flag the
  command is unchanged -- the stdout report is byte-identical, and nothing
  extra is written (a read-only view: nothing is written unless ``--html``
  names a path).
* ``backup`` / ``restore`` are ``memory_backup.create_backup`` /
  ``restore_backup``: deterministic bundles, checksum-verified restores,
  refusal before any byte is written.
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
  when the guard rejects a non-loopback endpoint.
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
* ``studio`` serves the read-only local web UI (audit backlog B4, S7): a
  stdlib-only ``http.server`` app bound to loopback (a non-loopback host is
  refused before a socket exists), serving one self-contained HTML page and
  GET-only JSON views over the stored data -- memory graph, episode explorer,
  timeline, contradictions, provenance, context inspector, backups and
  retrieval stats. It writes nothing: every write method is refused with 405.

Contract, in one paragraph: every command prints one stable JSON document on
stdout and nothing else; errors print ``rhiz: <message>`` on stderr with an
empty stdout; exit codes are 0 (success), 1 (runtime or validation error) and
2 (usage). The CLI never prints a credential and starts no network of its own:
the semantic provider exists only when the caller's environment configures
one, and every write validates before it writes and never partial-writes.

Limits, stated so they are not mistaken for coverage
----------------------------------------------------

* ``search``/``context`` candidates come from the wiki notes only; a caller
  with its own candidate rows keeps using the library API, which accepts them
  directly.
* ``backup`` restores only what ``memory_backup`` registers; an unknown sidecar
  version is a loud refusal, never a silent empty.
* This module is a seam, not a second implementation: it adds no ranking, no
  validation and no storage of its own beyond the argument plumbing.
"""

import argparse
import json
import os
import sys
import tempfile
import urllib.error
import urllib.request
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, List, Optional, Tuple

from candidate_store import keyword_score
from cache_maintenance import (
    CacheMaintenanceError,
    cache_stats,
    compact_cache,
    reset_cache,
    verify_cache,
)
from context_builder import build_context
import capabilities
from provider_config import (
    DEFAULT_BASE_URL,
    DEFAULT_EMBED_MODEL,
    DEFAULT_RERANK_MODEL,
    EMBED_API_KEY_CHAIN,
    EMBED_BASE_URL_CHAIN,
    EMBED_MODEL_CHAIN,
    LOCAL_ONLY_ENV,
    RERANK_API_KEY_CHAIN,
    RERANK_BASE_URL_CHAIN,
    RERANK_MODEL_CHAIN,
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
from memory_view_export import SCHEMA_ID, export_graph, write_graph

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

_EPILOG = """\
Exit codes:
  0  success -- one JSON document on stdout
  1  runtime or validation error -- "rhiz: ..." on stderr, empty stdout
  2  usage error (argparse, or a rejected option combination)

The CLI never prints a credential and starts no network of its own: search
and context rank the wiki notes (RHIZOMA_WIKI_PATH, the shipped default
otherwise) through the ContextRetrieval facade -- semantic when the
environment configures a provider, keyword fallback with no API key and no
network. Every write validates before it writes and never partial-writes.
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
    return facade, rows


def _emit(payload: Any) -> None:
    """The one stable JSON document on stdout."""
    sys.stdout.write(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")


def _first_env_value(
    chain: Tuple[str, ...], default: Optional[str] = None
) -> Tuple[Optional[str], Optional[str]]:
    """``(variable, value)`` of the first non-blank entry of *chain*.

    Mirrors ``provider_config._first_set`` -- blank is absent, the chain order
    is the contract -- so the doctor report quotes the same value the resolver
    would read when the resolver itself refused to return one (the local-only
    guard raising inside ``resolve_provider_config``).
    """
    for name in chain:
        raw = os.environ.get(name)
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


# --- the commands --------------------------------------------------------------------


def _cmd_search(args: argparse.Namespace) -> int:
    scope = _parse_scope(args.scope)
    top_k = _positive_int(args.top_k, "top-k")
    facade, rows = _keyword_candidates(args.query)
    # Opt-in semantic candidate expansion (product-evolution E3b, S13/S15):
    # the capability switch governs the default (off: the call below is exactly
    # what it was, byte-identical); ``--expand`` enables the same expansion for
    # this invocation only and never edits any stored rule. The corpus is the
    # shipped read-only Engram store's bounded slice; a store that is not
    # available costs the expansion, never the query.
    expand = bool(args.expand) or capabilities.is_candidate_expansion_enabled(
        env=os.environ
    )
    expansion_corpus = None
    expansion_limit = None
    if expand:
        from sources import (
            EngramSource,
            resolve_expansion_limit,
            resolve_expansion_pool,
        )

        source = EngramSource(db_path=os.environ.get("NAN_ENGRAM_DB") or None)
        if source.is_available():
            expansion_corpus = source.corpus(resolve_expansion_pool(os.environ))
            expansion_limit = resolve_expansion_limit(os.environ)
    if expansion_corpus is None:
        results = facade.search(
            args.query, keyword_results=rows, top_k=top_k, scope=scope
        )
    else:
        # The expansion arguments travel to the shipped retriever directly:
        # the facade's ``search`` seam does not carry them, and it delegates
        # ``smart_search`` verbatim anyway.
        results = facade.retrieval.smart_search(
            args.query,
            keyword_results=rows,
            top_k=top_k,
            scope=scope,
            expansion_corpus=expansion_corpus,
            expansion_limit=expansion_limit,
        )
    _emit(results)
    return EXIT_OK


def _cmd_context(args: argparse.Namespace) -> int:
    scope = _parse_scope(args.scope)
    top_k = _positive_int(args.top_k, "top-k")
    facade, rows = _keyword_candidates(args.query)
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
    if args.demo:
        nodes, relations = DEMO_NODES, DEMO_RELATIONS
    else:
        if not args.from_file:
            raise _Usage(
                "export-view requires --from-file (a records JSON array) "
                "or --demo (the tiny seeded graph)"
            )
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
    _emit(
        {
            "out": str(target),
            "schema": graph["schema"],
            "nodes": len(graph["nodes"]),
            "edges": len(graph["edges"]),
        }
    )
    return EXIT_OK


def _cmd_backup(args: argparse.Namespace) -> int:
    created_at = args.created_at
    if not created_at:
        created_at = datetime.now(timezone.utc).isoformat()
    manifest = create_backup(args.files, args.out, created_at=created_at)
    _emit(asdict(manifest))
    return EXIT_OK


def _cmd_restore(args: argparse.Namespace) -> int:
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
    ``resolve_provider_config`` and the local-only switch with
    ``resolve_local_only``, and reports per endpoint whether the base URL is
    loopback and -- unless ``--no-probe`` -- reachable. The CLI reads the
    provider configuration from the environment only and never reads the
    settings file chain, so the report says so honestly
    (``settings_source: "env"`` plus a warning) instead of inventing one.

    Exit codes: 0 when ``ok``; 1 when ``RHIZOMA_LOCAL_ONLY`` is on and any
    endpoint base URL is not loopback -- stderr then carries the exact
    ``local_only_rejection`` text verbatim (the shipped guard's message when
    the guard fired, the report rule's own when it did not); 2 on usage.
    Unlike every other command's error path, the report JSON is emitted even
    when the guard rejects, and the rejection rides on stderr without the
    ``rhiz: `` wrapper because S9 pins the exact shipped sentence.
    """
    local_only = resolve_local_only(os.environ)
    provider = resolve_provider_name(os.environ)

    rejection: Optional[str] = None
    config = None
    try:
        config = resolve_provider_config(os.environ)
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
            # slash stripped, shipped defaults last).
            _name, url = _first_env_value(url_chain, DEFAULT_BASE_URL)
            url = url.rstrip("/")
            _model_name, model = _first_env_value(model_chain, default_model)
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
            # The guard above only fires for configured URLs (or a credential
            # on the default); the report rule is wider: any non-loopback
            # endpoint while the guard is on, including the unconfigured
            # default. On this path a non-loopback URL can only be the default
            # -- a configured one would have tripped the guard.
            violations.append(
                local_only_rejection(
                    capability,
                    f"{capability}_base_url",
                    url,
                    "the unconfigured default",
                    url_chain[0],
                )
            )
    if violations:
        rejection = " ".join(violations)

    issues = [
        "the rhiz CLI resolves configuration from the environment only "
        "(RHIZOMA_* > JAI_CTX_* > NAN_* > defaults); it never reads the "
        "settings file chain (~/.pi/agent/rhizoma.json, RHIZOMA_SETTINGS, the "
        "legacy files), which the Pi extension and "
        "tools/settings/settings_bridge.py read"
    ]
    if rejection is not None:
        issues.append(rejection)

    _emit(
        {
            "provider": provider,
            "local_only": local_only,
            "settings_source": "env",
            "embed": endpoints["embed"],
            "rerank": endpoints["rerank"],
            "ok": rejection is None,
            "issues": issues,
        }
    )
    if rejection is not None:
        sys.stderr.write(rejection + "\n")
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
    """``rhiz studio`` -- serve the read-only local web UI (audit B4, S7).

    Binds loopback only (``--host`` defaults to ``127.0.0.1``; a non-loopback
    host is a usage refusal, exit 2, before a socket exists), over the store
    ``--db`` names (default: the documented ``LocalStore`` path). The command
    emits its startup document -- the bound URL -- and then serves until
    interrupted; the studio module itself is read-only and writes nothing.
    """
    from studio import (
        DEFAULT_HOST,
        DEFAULT_PORT,
        DEFAULT_STORE_PATH,
        StudioData,
        StudioError,
        make_server,
    )

    port = args.port
    if port < 0 or port > 65535:
        raise _Usage(f"--port must be an integer in 0..65535, got {port}")
    host = args.host if args.host else DEFAULT_HOST
    # The studio is inert about the backup module (the hygiene rule exempts
    # only this CLI wrapper), so the product surface injects the registry it
    # already imports: the backups view reports the shipped kinds, and the
    # single source of truth stays in the backup module.
    data = StudioData(
        store_path=args.db or DEFAULT_STORE_PATH, backup_kinds=known_kinds()
    )
    try:
        httpd = make_server(data, host=host, port=port)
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
    sys.stdout.flush()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
    return EXIT_OK


_COMMANDS = {
    "search": _cmd_search,
    "context": _cmd_context,
    "export-view": _cmd_export_view,
    "backup": _cmd_backup,
    "restore": _cmd_restore,
    "cache": _cmd_cache,
    "envelope": _cmd_envelope,
    "doctor": _cmd_doctor,
    "init": _cmd_init,
    "capabilities": _cmd_capabilities,
    "studio": _cmd_studio,
}


# --- the parser -------------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rhiz",
        description=(
            "Rhizoma: the unified product CLI -- search, "
            "context, view export, backup/restore, cache maintenance, "
            "envelope merge, doctor, init, the capabilities readout and the "
            "read-only local web UI (studio) over the shipped modules."
        ),
        epilog=_EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")

    search = sub.add_parser(
        "search",
        help="rank the wiki's notes for a query (semantic when configured, keyword offline)",
    )
    search.add_argument("--query", required=True, help="the query text")
    search.add_argument("--top-k", type=int, default=None, help="maximum results (default: the facade's)")
    search.add_argument("--scope", default=None, help="a JSON scope filter object")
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

    context = sub.add_parser(
        "context",
        help="a token-budgeted context bundle for a query",
    )
    context.add_argument("--query", required=True, help="the query text")
    context.add_argument("--max-tokens", type=int, required=True, help="the strict token budget")
    context.add_argument("--top-k", type=int, default=None, help="maximum candidates (default: the facade's)")
    context.add_argument("--scope", default=None, help="a JSON scope filter object")

    export_view = sub.add_parser(
        "export-view",
        help=(
            "write a rhizoma-view/1 graph JSON for the GPUI host, optionally "
            "a self-contained static HTML view with --html"
        ),
    )
    export_view.add_argument("--out", required=True, help="the target graph JSON path")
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
    backup.add_argument("files", nargs="+", help="the source files to pack")
    backup.add_argument(
        "--created-at",
        default=None,
        help="the bundle timestamp (ISO-8601; default: now, UTC)",
    )

    restore = sub.add_parser(
        "restore",
        help="restore a bundle into a directory, checksum-verified",
    )
    restore.add_argument("bundle", help="the bundle zip path")
    restore.add_argument("--target", required=True, help="the target directory")
    restore.add_argument(
        "--overwrite", action="store_true", help="replace existing target files"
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
            "serve the read-only local web UI over stored data "
            "(loopback only, stdlib only, offline)"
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