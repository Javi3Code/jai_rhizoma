"""``jai-ctx`` — the unified product CLI over the shipped modules.

Spec: ``odd/tasks/product-scale.md`` P1 (S1, S2, S6). One stdlib-only entry
point -- the ``jai-ctx`` console script and ``python -m jai_cli`` -- over the
surfaces the repository already ships, so adoption needs no new code:

* ``search`` / ``context`` rank the wiki's notes through the
  ``ContextRetrieval`` facade. The candidates are the wiki rows at
  ``JAI_CTX_WIKI_PATH`` (the shipped default otherwise), scored with the same
  ``candidate_store.keyword_score`` the SQL adapters reproduce; the facade
  ranks them semantically when the environment configures a provider, and the
  keyword fallback ranks them with no API key and no network. A zero-overlap
  query abstains (``[]``), exactly as ``smart_search`` does.
* ``export-view`` maps records/relations into the ``jai-memory-view/1``
  document through ``memory_view_export.write_graph`` (validated, atomic), or
  emits the tiny documented demo graph with ``--demo``.
* ``backup`` / ``restore`` are ``memory_backup.create_backup`` /
  ``restore_backup``: deterministic bundles, checksum-verified restores,
  refusal before any byte is written.
* ``cache stats|verify|compact|reset`` are the four ``cache_maintenance``
  operations over an EmbeddingStore snapshot path.
* ``envelope merge`` parses both envelopes, runs ``merge_envelopes`` and
  reports the counts as data; ``--out`` writes the merged envelope through
  ``write_envelope``, inheriting the *local* envelope's metadata (the merge
  never invents a sender or an instant).

Contract, in one paragraph: every command prints one stable JSON document on
stdout and nothing else; errors print ``jai-ctx: <message>`` on stderr with an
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
import sys
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, List, Optional

from candidate_store import keyword_score
from cache_maintenance import (
    CacheMaintenanceError,
    cache_stats,
    compact_cache,
    reset_cache,
    verify_cache,
)
from context_builder import build_context
from jai_context_retrieval import ContextRetrieval, load_wiki, note_terms
from memory_backup import BackupError, create_backup, restore_backup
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

_EPILOG = """\
Exit codes:
  0  success -- one JSON document on stdout
  1  runtime or validation error -- "jai-ctx: ..." on stderr, empty stdout
  2  usage error (argparse, or a rejected option combination)

The CLI never prints a credential and starts no network of its own: search
and context rank the wiki notes (JAI_CTX_WIKI_PATH, the shipped default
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


# --- the commands --------------------------------------------------------------------


def _cmd_search(args: argparse.Namespace) -> int:
    scope = _parse_scope(args.scope)
    top_k = _positive_int(args.top_k, "top-k")
    facade, rows = _keyword_candidates(args.query)
    results = facade.search(
        args.query, keyword_results=rows, top_k=top_k, scope=scope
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


_COMMANDS = {
    "search": _cmd_search,
    "context": _cmd_context,
    "export-view": _cmd_export_view,
    "backup": _cmd_backup,
    "restore": _cmd_restore,
    "cache": _cmd_cache,
    "envelope": _cmd_envelope,
}


# --- the parser -------------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="jai-ctx",
        description=(
            "JAI Context Retrieval: the unified product CLI -- search, "
            "context, view export, backup/restore, cache maintenance and "
            "envelope merge over the shipped modules."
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
        help="write a jai-memory-view/1 graph JSON for the GPUI host",
    )
    export_view.add_argument("--out", required=True, help="the target graph JSON path")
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
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    """``jai-ctx [COMMAND] ...`` -- the product entry point.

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
        sys.stderr.write(f"jai-ctx: {exc}\n")
        return EXIT_USAGE
    except (BackupError, CacheMaintenanceError, ValueError, OSError) as exc:
        sys.stderr.write(f"jai-ctx: {exc}\n")
        return EXIT_ERROR


if __name__ == "__main__":
    sys.exit(main())