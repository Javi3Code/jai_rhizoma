"""Rhizoma package: the public facade, re-exported.

Package architecture (odd/tasks/comment-quality-and-package-architecture.md,
T2/S2): the flat ``rhizoma.py`` facade moved to ``rhizoma/facade.py`` and this
``__init__`` re-exports its whole public surface, so ``import rhizoma`` /
``from rhizoma import ContextRetrieval`` keep working exactly as the flat
module did.

Slice 2 made the re-export LAZY (circular-import guard). Importing
``rhizoma`` must not eagerly import ``rhizoma.facade``: the facade pulls in
``contradiction`` and ``memory_graph``, which import the core modules, whose
flat shims re-enter this package -- a cycle that fires on a fresh interpreter
whenever ``contradiction`` (or a core shim) is the first thing imported. So
the facade loads on first attribute access via ``__getattr__`` instead, and
``__all__`` stays a static list so ``from rhizoma import *`` and
``from rhizoma import __all__`` keep working without triggering it. The
static list below mirrors ``rhizoma.facade.__all__``; the suite's star-import
and ``len(rhizoma.__all__)`` pins catch any drift.
"""

# The facade's public surface, mirrored statically so ``from rhizoma import *``
# resolves without importing the facade. Keep in step with
# ``rhizoma.facade.__all__``.
__all__ = [
    "ContextRetrieval",
    "Rhizoma",
    "resolve_mode",
    "resolve_wiki_path",
    "resolve_sidecar_path",
    "resolve_links_path",
    "load_wiki",
    "save_wiki",
    "load_provenance",
    "save_provenance",
    "load_links",
    "save_links",
    "derive_links",
    "note_terms",
    "extract_links",
    "supersedes_targets",
    "content_hash",
    "LINK_STOPWORDS",
    "MIN_TERM_LENGTH",
    "MODE_ENV",
    "MODE_LEGACY_ENV",
    "MODES",
    "MODE_READ",
    "MODE_FULL",
    "DEFAULT_MODE",
    "WIKI_PATH_ENV",
    "WIKI_PATH_LEGACY_ENV",
    "SIDECAR_PATH_ENV",
    "SIDECAR_PATH_LEGACY_ENV",
    "DEFAULT_SIDECAR_DIR",
    "WIKI_FILENAME",
    "SIDECAR_FILENAME",
    "LINKS_FILENAME",
    "WIKI_VERSION",
    "PROVENANCE_VERSION",
    "LINKS_VERSION",
    "SUPERSEDES_MARKER",
    "NOTE_SOURCE",
]


def __getattr__(name):
    """Lazy facade re-export (T2/S2, slice 2 circular-import guard).

    The first attribute access imports ``rhizoma.facade`` (via ``importlib`` so
    this does not re-enter ``__getattr__`` for the submodule) and resolves the
    name from it; ``rhizoma.facade`` itself resolves to the submodule, matching
    the eager re-export's namespace.
    """
    import importlib

    facade = importlib.import_module("rhizoma.facade")
    if name == "facade":
        return facade
    try:
        return getattr(facade, name)
    except AttributeError:
        raise AttributeError(
            f"module {__name__!r} has no attribute {name!r}"
        ) from None