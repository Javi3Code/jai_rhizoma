import hashlib
import inspect
import json
import os
import struct
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# Two values, case-insensitive and whitespace-tolerant, mean "in-memory only,
# write no file at all". `tools/mcp/smart_retrieval_mcp.py` uses the same pair for the
# embedding cache; the rerank cache honours them too, so one vocabulary disables
# both and there is no second place to learn.
CACHE_DISABLE_VALUES = ("-", "off")

# The rerank cache has no filename of its own to guess: it is the embedding
# cache's sibling, so it lands in whatever directory that one was put in.
RERANK_CACHE_FILENAME = "rerank.json"

# The ANN build-cost sidecar (T5) is the embedding cache's sibling too: the
# persisted IVF build state lands in whatever directory the embedding cache
# was put in, next to the vectors it was built from.
ANN_SIDECAR_FILENAME = "ann_index.json"

# The rerank cache stores per-document scores inside a per-query index, so its
# file needs a shape marker of its own: an older file keyed whole batches and
# carries no per-document identity to migrate, and reading it as an empty cache
# is the only honest option. Bumping this version is how a future change to the
# stored shape invalidates a file instead of misreading it.
RERANK_CACHE_VERSION = 2

# The role that means "call the provider exactly as it was called before roles
# existed". A document is the default role, so naming it explicitly must not
# change the call shape: the keyword is passed only when a caller states a
# non-default role, and every existing caller and test double then sees exactly
# the call it saw before.
DEFAULT_EMBED_ROLE = "document"

# New vectors are appended to a JSONL journal beside the cache file instead of
# being folded into a full re-serialisation of everything the cache knows. The
# journal is the snapshot's sibling, not a second cache: on load its lines are
# replayed in order over the snapshot, and the last entry for a key wins.
EMBED_CACHE_JOURNAL_SUFFIX = ".journal"

# Below this many stored entries the whole file is one cheap write, and a second
# file would cost more than it saves, so a small cache keeps the flat single-file
# shape it always had -- the shape anything else reading this cache expects.
EMBED_CACHE_JOURNAL_FROM_ENTRIES = 64

# How many journal lines may shadow the snapshot before it is folded back: four
# times the snapshot's own entry count, so one O(n) rewrite is amortised over
# four times n appends and the bytes one vector costs stay flat as the cache
# grows. The floor keeps a small snapshot from being rewritten every few vectors.
EMBED_CACHE_COMPACT_ENTRIES = 256
EMBED_CACHE_COMPACT_RATIO = 4

# Opt-in binary snapshot format for the embedding cache (perf-040 S2). Off by
# default: with no flag and no environment the snapshot stays the historical
# JSON document, byte for byte. ``RHIZOMA_EMBEDDING_BINARY=1`` (or the
# ``binary=True`` argument, which wins over the environment) makes new
# snapshots a packed float32 container; the reader sniffs the magic, so a
# legacy JSON cache keeps reading with the flag on and a binary snapshot keeps
# reading with the flag off -- no forced migration in either direction. The
# journal stays JSONL: it is a transient append log, and compaction folds it
# into the snapshot in whatever format the flag asks for.
EMBEDDING_BINARY_ENV = "RHIZOMA_EMBEDDING_BINARY"
EMBEDDING_BINARY_MAGIC = b"RHZM"
EMBEDDING_BINARY_VERSION = 1

# The embedding sidecar version (T16). Every JSON snapshot write and every
# freshly created journal stamps an additive ``sidecar_version`` key -- the
# journal stamps it as a header first line; a file with no stamp is a legacy
# store and reads as version 1, so existing caches keep working byte-for-byte.
# The binary snapshot container is deliberately NOT stamped in this unit: it is
# an opt-in experimental format that already carries its own version byte
# (``EMBEDDING_BINARY_VERSION``), and stamping it is a separate decision.
EMBED_SIDECAR_VERSION_KEY = "sidecar_version"
EMBED_SIDECAR_VERSION = 1

# The environment values that mean "on" for an opt-in flag. Anything else --
# unset, blank, ``0``, ``off`` -- means off, matching the cache's rule that a
# typo must not fail a search.
ENV_FLAG_ON_VALUES = ("1", "true", "yes", "on")


def _env_flag(value: Optional[str]) -> bool:
    """Whether an environment value turns an opt-in flag on."""
    return (value or "").strip().lower() in ENV_FLAG_ON_VALUES


def _serialize_binary_cache(cache: Dict[str, Any]) -> bytes:
    """The cache as one packed container: magic, version, count, entries.

    Each entry is its key length, its UTF-8 key, its dimension and its
    little-endian float32 values -- the same float32 precision the JSON
    round-trip already had, at a quarter of the bytes per number. A value the
    container cannot hold raises, which is what turns an unserialisable cache
    into a failed write instead of a damaged file.
    """
    entries = list(cache.items())
    out = bytearray()
    out += EMBEDDING_BINARY_MAGIC
    out += struct.pack("<II", EMBEDDING_BINARY_VERSION, len(entries))
    for key, value in entries:
        if not isinstance(key, str) or not key:
            raise ValueError("binary cache keys must be non-empty strings")
        if (
            not isinstance(value, list)
            or not value
            or not all(
                isinstance(item, (int, float)) and not isinstance(item, bool)
                for item in value
            )
        ):
            raise ValueError("binary cache values must be non-empty number lists")
        key_bytes = key.encode("utf-8")
        out += struct.pack("<I", len(key_bytes))
        out += key_bytes
        out += struct.pack("<I", len(value))
        out += struct.pack(f"<{len(value)}f", *[float(item) for item in value])
    return bytes(out)


def _parse_binary_cache(raw: bytes) -> Optional[Dict[str, Any]]:
    """A binary container as ``{key: [floats]}``, or ``None`` when unusable.

    Every length is checked against the file before it is read, so a truncated
    or forged container is an unusable snapshot -- an empty cache -- and never
    a crash in the retrieval path. A trailing byte nobody accounted for makes
    the whole file unusable: the container is exact, not prefix-tolerant.
    """
    if len(raw) < 12 or raw[: len(EMBEDDING_BINARY_MAGIC)] != EMBEDDING_BINARY_MAGIC:
        return None
    version, count = struct.unpack("<II", raw[4:12])
    if version != EMBEDDING_BINARY_VERSION:
        return None
    position = 12
    cache: Dict[str, Any] = {}
    for _ in range(count):
        if position + 4 > len(raw):
            return None
        (key_len,) = struct.unpack("<I", raw[position:position + 4])
        position += 4
        if position + key_len > len(raw):
            return None
        try:
            key = raw[position:position + key_len].decode("utf-8")
        except UnicodeDecodeError:
            return None
        position += key_len
        if position + 8 > len(raw):
            return None
        (dim,) = struct.unpack("<I", raw[position:position + 4])
        position += 4
        if dim == 0 or position + 4 * dim > len(raw):
            return None
        values = struct.unpack(f"<{dim}f", raw[position:position + 4 * dim])
        position += 4 * dim
        if not key:
            return None
        cache[key] = [float(value) for value in values]
    if position != len(raw):
        return None
    return cache


def _int_or_default(value: Any, default: int) -> int:
    """An integer from a setting or an environment value, or *default*.

    Anything unusable -- unset, blank, a word -- falls back instead of raising:
    the cache is a pure optimisation and must not fail a search over a typo.
    """
    try:
        return int(str(value).strip())
    except (TypeError, ValueError):
        return default


def _accepts_keyword_argument(func: Any, name: str) -> bool:
    """Whether *func* declares the keyword *name* by name.

    The role is a later addition to the provider interface, so a third-party
    provider written against the historical signature -- ``embed(texts)`` /
    ``embed_input(text)`` -- must keep working rather than raising ``TypeError``
    in the middle of a search. When the provider did not declare the keyword, the
    call is made exactly as it was before roles existed.

    A ``**kwargs`` catch-all is deliberately *not* a declaration. That shape is
    how a wrapper forwards arguments it does not know about to a vendor SDK, and a
    role handed to an embeddings client that never asked for one is an error, not
    an instruction. Only an explicit ``role`` parameter counts -- which also
    leaves a ``MagicMock(spec=Provider)``, whose signature is ``(*args,
    **kwargs)``, calling exactly the doubles it always called.

    A callable whose signature cannot be read is treated the same way: calling the
    historical shape is the safe side of that guess.
    """
    try:
        parameters = inspect.signature(func).parameters
    except (TypeError, ValueError):
        return False
    return name in parameters


def _expand_user(value: str) -> str:
    """Expand a leading ``~``/``~user`` in a cache path to the user's home.

    The shipped default (``~/.engram/smart-retrieval/embeddings.json``, also
    what ``pi/rhizoma/settings.example.json`` carries as ``cachePath``) holds a
    literal tilde: handed to ``Path(...)``/``open`` unexpanded it is a directory
    *name*, so a run from any cwd creates a ``./~/`` tree there instead of
    writing under ``$HOME``. The rule is one and applied wherever a cache path
    becomes a filesystem path: expand a leading ``~`` at resolution, and change
    nothing else -- blank/unset, ``-``/``off``, precedence and relative paths
    keep their documented meanings, because ``expanduser`` only rewrites a
    leading ``~``.
    """
    return os.path.expanduser(value)


def resolve_rerank_cache_path(
    env_value: Optional[str], embedding_cache_path: Optional[Any] = None
) -> Optional[str]:
    """Turn the ``NAN_RERANK_CACHE_PATH`` value into the store's cache_path.

    explicit path  -> that path, with a leading ``~`` expanded (see ``_expand_user``)
    "-" or "off"   -> None: in-memory only, no file is created or read
    unset / blank  -> next to the embedding cache, in the same directory
                      (``~/.engram/smart-retrieval/rerank.json`` by default)

    The inherited case is what keeps one configuration in charge of both
    caches: a warm embedding cache on disk gets a warm rerank cache beside it,
    and the library default -- an in-memory embedding store, because a library
    must not drop a surprise file in the caller's directory -- keeps the rerank
    cache in memory too. The sibling derivation expands as well, so a ``~``
    embedding path still yields an expanded rerank sibling.
    """
    value = (env_value or "").strip()
    if value.lower() in CACHE_DISABLE_VALUES:
        return None
    if value:
        return _expand_user(value)
    if not embedding_cache_path:
        return None
    return str(
        Path(_expand_user(str(embedding_cache_path))).with_name(RERANK_CACHE_FILENAME)
    )


def resolve_ann_sidecar_path(
    env_value: Optional[str], embedding_cache_path: Optional[Any] = None
) -> Optional[str]:
    """Turn the ``RHIZOMA_ANN_SIDECAR_PATH`` value into the sidecar's path.

    explicit path  -> that path, with a leading ``~`` expanded (see ``_expand_user``)
    "-" or "off"   -> None: no sidecar, the ANN index is never persisted
    unset / blank  -> next to the embedding cache, in the same directory
                      (``~/.engram/smart-retrieval/ann_index.json`` by default)

    The inherited case is what keeps one configuration in charge of the
    persisted ANN build: a warm embedding cache on disk gets a warm ANN
    sidecar beside it, and the library default -- an in-memory embedding store,
    because a library must not drop a surprise file in the caller's directory
    -- keeps the ANN index unpersisted too. The sibling derivation expands as
    well, so a ``~`` embedding path still yields an expanded sidecar sibling.
    The sidecar is derived data: ``ann_index`` revalidates it by the pool
    fingerprint on every load, so a changed pool rebuilds and never reads a
    stale index.
    """
    value = (env_value or "").strip()
    if value.lower() in CACHE_DISABLE_VALUES:
        return None
    if value:
        return _expand_user(value)
    if not embedding_cache_path:
        return None
    return str(
        Path(_expand_user(str(embedding_cache_path))).with_name(ANN_SIDECAR_FILENAME)
    )


class _JsonFileCache:
    """Mechanics shared by the two content-addressed caches.

    One JSON file, one key per answer, atomic save, and nothing in this class
    can fail the retrieval path: a corrupt, unreadable, or wrong-shaped file is
    an empty cache, and a failed write costs only a future recomputation.
    Subclasses own the key derivation, the provider identity and the shape a
    stored answer must have.
    """

    # Whether new entries are appended to a journal beside the snapshot. Off
    # here; a subclass that wants incremental writes opts in explicitly (both
    # content-addressed caches do: the embedding store and the rerank store).
    journal_enabled = False

    # Journal settings, read only when ``journal_enabled`` is on. ``0`` for
    # ``compact_entries`` means "not pinned": the threshold then scales with the
    # snapshot (``EMBED_CACHE_COMPACT_RATIO``) under the module floor.
    compact_entries = 0
    journal_from_entries = 0

    def __init__(self, cache_path: Optional[str] = None):
        # A leading ``~`` expands here too, so a ``~`` path handed to either
        # store programmatically never becomes a literal ``~`` directory under
        # the cwd (see ``_expand_user``). Nothing else changes: None stays the
        # in-memory cache.
        self.cache_path = (
            Path(_expand_user(cache_path)) if cache_path else None
        )

        self.hits = 0
        self.misses = 0
        self._cache: Dict[str, Any] = {}
        # Entries the snapshot file itself holds, and lines the journal holds:
        # the two numbers compaction is decided on, and the reason the snapshot
        # count is not ``len(self._cache)`` -- a journal-only cache has a size
        # and no snapshot at all.
        self._snapshot_entries = 0
        self._journal_lines = 0
        self._load_cache()
        self._load_journal()

    @staticmethod
    def _entry_is_usable(value: Any) -> bool:
        """Whether a loaded value may be served as a cached answer."""
        return True

    def _serialize(self) -> Any:
        """The value written to disk."""
        return self._cache

    def _deserialize(self, loaded: Any) -> Optional[Dict[str, Any]]:
        """The cache to keep from a loaded file, or ``None`` when unusable.

        Hooks around the two storage decisions a subclass may narrow: the
        embedding cache stores one answer per key at the top level, while the
        rerank cache wraps its entries in a versioned envelope. Neither hook may
        raise: a file this subclass does not understand is an empty cache.
        """
        if isinstance(loaded, dict) and all(
            self._entry_is_usable(value) for value in loaded.values()
        ):
            return loaded
        return None

    def _decode(self, raw: bytes) -> Any:
        """The file bytes as the loaded document.

        The default is the historical JSON text; a subclass with another
        container overrides this and lets a raise mean "unusable file".
        """
        return json.loads(raw.decode("utf-8"))

    def _encode(self) -> bytes:
        """The cache as the file bytes to write.

        The default is the historical JSON document -- 2-space indent, no
        trailing newline, exactly what ``json.dump(..., indent=2)`` wrote --
        so an unflagged cache stays byte-identical.
        """
        return json.dumps(self._serialize(), indent=2).encode("utf-8")

    def _load_cache(self) -> None:
        """Load the cache, or start empty when it cannot be read.

        The cache is a pure optimisation: an unreadable, corrupt, or wrongly
        shaped file is an empty cache, never an error in the retrieval path,
        and never a message on stdout (which carries the MCP protocol).
        """
        self._snapshot_entries = 0
        if not self.cache_path:
            return
        try:
            with open(self.cache_path, "rb") as f:
                raw = f.read()
            loaded = self._decode(raw)
        except (OSError, ValueError):
            # OSError covers missing file, permission denied, a directory in the
            # way; ValueError covers JSONDecodeError, undecodable bytes and a
            # damaged non-JSON container.
            self._cache = {}
            return
        restored = self._deserialize(loaded)
        self._cache = restored if restored is not None else {}
        self._snapshot_entries = len(self._cache)

    def _save_cache(self) -> bool:
        """Persist the cache atomically, tolerating any write failure.

        Keys are content-addressed by the provider's identity fingerprint, so
        an entry can never go stale for the same input and the same function,
        and no TTL or size cap is needed.

        Two guarantees, both load-bearing for the retrieval path:

        * the write goes to a temporary file in the same directory and is moved
          into place with ``os.replace``, so a concurrent reader sees either
          the previous cache or the new one, never a half-written file;
        * nothing raises. A failed write costs only a future recomputation, and
          an unserialisable value is a failed write like any other.

        Returns whether the file was replaced, which is what lets a journal
        compaction touch the journal only after its entries are durable.
        """
        if not self.cache_path:
            return False
        # Same directory (a rename across filesystems is not atomic) and a name
        # no reader will mistake for the cache itself.
        temp_path = self.cache_path.with_name(f".{self.cache_path.name}.{os.getpid()}.tmp")
        try:
            payload = self._encode()
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            with open(temp_path, "wb") as f:
                f.write(payload)
            os.replace(temp_path, self.cache_path)
        except (OSError, TypeError, ValueError):
            # Read-only volume, path blocked by a file, disk full, or a value
            # json cannot encode: keep serving from memory instead of failing
            # the search, and leave no debris behind.
            try:
                os.unlink(temp_path)
            except OSError:
                pass
            return False
        return True

    # --- The journal: incremental writes beside the snapshot ----------------

    @property
    def journal_path(self) -> Optional[Path]:
        """Where appended entries live, or ``None`` when this cache has none.

        Only a cache that opts in (``journal_enabled``) *and* was given a path
        has a journal: an in-memory cache writes no file at all.
        """
        if not self.cache_path or not self.journal_enabled:
            return None
        return self.cache_path.with_name(
            self.cache_path.name + EMBED_CACHE_JOURNAL_SUFFIX
        )

    @staticmethod
    def _parse_journal_line(line: str) -> Optional[Tuple[str, Any]]:
        """One journal record as ``(key, value)``, or ``None`` when unusable."""
        try:
            record = json.loads(line)
        except ValueError:
            return None
        if not isinstance(record, dict):
            return None
        key = record.get("k")
        if not isinstance(key, str) or not key or "v" not in record:
            return None
        return key, record["v"]

    @staticmethod
    def _is_journal_header(line: str) -> bool:
        """Whether a journal line is the version-stamp header, not an entry.

        The header carries the sidecar version and no ``"k"`` key, so it is
        never mistaken for an entry line (every entry has a ``"k"``). It is
        metadata: skipped on load, never counted as a journal line.
        """
        try:
            record = json.loads(line)
        except ValueError:
            return False
        return (
            isinstance(record, dict)
            and EMBED_SIDECAR_VERSION_KEY in record
            and "k" not in record
        )

    def _load_journal(self) -> None:
        """Replay the journal over the snapshot: in order, the last entry wins.

        Each line was written on its own, so a line a killed process left
        half-written is simply not JSON: it is skipped, and the rest of the file
        still applies. Undecodable bytes are torn the same way: decoded with
        ``errors="replace"``, the replacement characters make that one line not
        valid JSON, so it is dropped as a torn line while the rest replays --
        construction never sees a ``UnicodeDecodeError``. A journal that cannot
        be read at all is no journal, which leaves exactly the snapshot -- a
        cache that is merely colder.

        A line nobody can apply is still counted, because it is still a line
        compaction has to fold away; otherwise a damaged journal would grow
        forever without ever being rewritten.
        """
        path = self.journal_path
        if not path:
            return
        try:
            with open(path, "r", encoding="utf-8", errors="replace") as f:
                lines = f.read().splitlines()
        except OSError:
            return
        for line in lines:
            if not line.strip():
                continue
            if self._is_journal_header(line):
                # The version stamp is a header line, not an entry: it is
                # metadata, never replayed and never counted as a journal line.
                continue
            self._journal_lines += 1
            record = self._parse_journal_line(line)
            if record is None:
                continue
            key, value = record
            if not self._entry_is_usable(value):
                continue
            self._cache[key] = value

    def _append(self, entries: List[Tuple[str, Any]]) -> bool:
        """Append one JSONL line per entry; ``True`` when the journal took them.

        The whole batch is serialised *before* the file is opened, so a value
        JSON cannot encode writes nothing at all: it must not leave half a line
        behind, and it must not disturb the snapshot -- exactly what a failed
        whole-file write did before the journal existed. A process killed
        mid-write leaves one truncated line, which ``_load_journal`` drops.
        """
        path = self.journal_path
        if not path:
            return False
        payload: List[str] = []
        for key, value in entries:
            try:
                payload.append(
                    json.dumps({"k": key, "v": value}, separators=(",", ":"))
                )
            except (TypeError, ValueError):
                return False
        if not payload:
            return False
        # A journal (re)created from scratch -- the first one, or the one a
        # compaction discarded -- carries the version stamp as its header first
        # line. A journal that already exists without a header is legacy: it is
        # appended to as-is (readers tolerate it as v1) and only gains the stamp
        # when compaction re-creates it; rewriting it here would touch existing
        # data, which the additive versioning never does.
        try:
            has_content = path.exists() and path.stat().st_size > 0
        except OSError:
            has_content = False
        if not has_content:
            payload.insert(
                0,
                json.dumps(
                    {EMBED_SIDECAR_VERSION_KEY: EMBED_SIDECAR_VERSION},
                    separators=(",", ":"),
                ),
            )
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            with open(path, "a", encoding="utf-8") as f:
                f.write("\n".join(payload) + "\n")
        except OSError:
            return False
        return True

    def _compaction_threshold(self) -> int:
        """How many journal lines may shadow the snapshot before folding back.

        Pinned when a caller or ``NAN_CACHE_COMPACT_ENTRIES`` names a count;
        otherwise it scales with the snapshot, which is what keeps the amortised
        cost of storing one vector flat instead of creeping up with the cache.
        """
        if self.compact_entries:
            return self.compact_entries
        return max(
            EMBED_CACHE_COMPACT_ENTRIES,
            EMBED_CACHE_COMPACT_RATIO * self._snapshot_entries,
        )

    def maybe_compact(self) -> None:
        """Fold the journal back into the snapshot once it has outgrown it."""
        if not self.journal_path or self._journal_lines <= 0:
            return
        if self._journal_lines < self._compaction_threshold():
            return
        self._compact()

    def _compact(self) -> None:
        """Write the merged cache as the snapshot, then discard the journal.

        The order is the entire safety argument, and it is why an interrupted
        compaction can never lose a vector:

        * the snapshot is replaced atomically while the journal is still whole,
          so a crash before the rename leaves the previous snapshot valid and
          every appended entry still in the journal;
        * a crash between the rename and the discard leaves a snapshot that
          already holds the journal's entries plus a journal that replays them
          again to the same values -- idempotent, because the last entry for a
          key wins;
        * the reverse order would drop the journal's entries into a snapshot
          that never received them, the one unrecoverable case.
        """
        if not self._save_cache():
            return
        self._discard_journal()

    def _discard_journal(self) -> None:
        """Empty the journal now that its entries are durable in the snapshot."""
        path = self.journal_path
        self._journal_lines = 0
        self._snapshot_entries = len(self._cache)
        if not path:
            return
        try:
            os.unlink(path)
        except OSError:
            # The volume refused the unlink: replaying the file is idempotent, so
            # the cache is merely a little larger on disk than it needs to be.
            return

    @staticmethod
    def _provider_identity(provider: Any, fingerprint_method: str) -> str:
        """The provider's own statement of which function produced the answer.

        The fingerprint is opt-in: third-party providers that only implement
        ``name()`` keep working with the historical key, and a provider whose
        fingerprint is not a usable string falls back the same way rather than
        poisoning the cache with an unstable key.
        """
        fingerprint = getattr(provider, fingerprint_method, None)
        if callable(fingerprint):
            value = fingerprint()
            if isinstance(value, str) and value:
                return value
        return provider.name()

    def _persist_new(self, entries: List[Tuple[str, Any]]) -> None:
        """Persist the entries this call paid for, incrementally once it pays.

        Two regimes, chosen by how much the cache already holds. A small cache
        keeps the flat single file and is rewritten whole, exactly as before: a
        journal line for a two-entry cache would cost more file than it saves,
        and the flat shape is what anything else reading this cache expects.
        Past the threshold, each new entry is one appended line, so the bytes an
        entry costs stop depending on the number already stored, and the journal
        is folded back into the snapshot once it outgrows it.
        """
        if not self.cache_path or not entries:
            return
        if self._snapshot_entries < self.journal_from_entries and not self._journal_lines:
            if self._save_cache():
                self._snapshot_entries = len(self._cache)
            return
        if not self._append(entries):
            # A value JSON cannot encode, or a journal that cannot be written:
            # the entries stay in the cache in memory and are served from there,
            # exactly what a failed whole-file write used to do.
            return
        self._journal_lines += len(entries)
        self.maybe_compact()

    def stats(self) -> Dict[str, int]:
        return {
            "hits": self.hits,
            "misses": self.misses,
            "size": len(self._cache)
        }


class EmbeddingStore(_JsonFileCache):
    """
    Caches embeddings using content hashes to avoid redundant API calls.
    """

    # New vectors are appended to a journal beside the cache file rather than
    # re-serialised with everything stored, which is what makes the bytes one
    # vector costs stop depending on how many vectors are already there.
    journal_enabled = True

    def __init__(
        self,
        cache_path: Optional[str] = None,
        *,
        compact_entries: Optional[int] = None,
        journal_from_entries: Optional[int] = None,
        binary: Optional[bool] = None,
    ):
        """
        Args:
            cache_path: Optional path to a JSON cache file for persistence across
                processes. When omitted the cache is in-memory only: a library must
                not drop a surprise file in whatever directory the caller happens to
                run from. In-memory still gives the win that matters -- the corpus is
                embedded once and reused for every query in the process.
            compact_entries: How many journal lines may shadow the snapshot before
                it is folded back. Omitted (or unusable) means the default: four
                times the snapshot's entry count, with a floor. ``NAN_CACHE_COMPACT_ENTRIES``
                is read when the argument is omitted, so the threshold is tunable
                without a code change; an explicit argument wins over it.
            journal_from_entries: How many stored entries a cache needs before its
                new vectors go to the journal instead of a whole-file rewrite.
                Omitted means the module default; ``0`` journals from the first
                vector.
            binary: Opt-in binary snapshot format (perf-040 S2). Omitted means the
                ``RHIZOMA_EMBEDDING_BINARY`` environment decides; an explicit
                ``True``/``False`` wins over it. With it off -- the default -- the
                snapshot stays the historical JSON document, byte for byte. With it
                on, new snapshots are packed float32 containers and the reader
                still falls back to JSON for legacy files, so neither direction
                forces a migration.
        """
        configured = compact_entries
        if configured is None:
            configured = os.environ.get("NAN_CACHE_COMPACT_ENTRIES")
        pinned = _int_or_default(configured, 0)
        self.compact_entries = pinned if pinned > 0 else 0

        threshold = _int_or_default(journal_from_entries, EMBED_CACHE_JOURNAL_FROM_ENTRIES)
        self.journal_from_entries = (
            threshold if threshold >= 0 else EMBED_CACHE_JOURNAL_FROM_ENTRIES
        )
        if binary is None:
            binary = _env_flag(os.environ.get(EMBEDDING_BINARY_ENV))
        self.binary_enabled = bool(binary)
        super().__init__(cache_path)

    def _decode(self, raw: bytes) -> Any:
        """The snapshot as a loaded document: binary container or legacy JSON.

        The magic decides, not the flag: a file this build wrote in binary
        reads with the flag off, and a legacy JSON file reads with it on.
        A container whose bytes do not add up is a raise, which the loader
        turns into an empty cache -- the cache's standing rule for damage.
        """
        if raw.startswith(EMBEDDING_BINARY_MAGIC):
            parsed = _parse_binary_cache(raw)
            if parsed is None:
                raise ValueError("binary embedding cache snapshot is damaged")
            return parsed
        return super()._decode(raw)

    def _encode(self) -> bytes:
        """The snapshot bytes: the binary container when opted in, JSON otherwise."""
        if self.binary_enabled:
            return _serialize_binary_cache(self._cache)
        return super()._encode()

    def _serialize(self) -> Dict[str, Any]:
        """The flat {hash: vector} snapshot, stamped with the sidecar version.

        The stamp is an additive top-level key beside the vectors: a legacy file
        carries no stamp and reads unchanged, and the stamp is what lets a later
        format change invalidate a file instead of misreading it. The binary
        container (``_encode`` with the flag on) is not stamped -- see the
        ``EMBED_SIDECAR_VERSION`` note at the top of this module.
        """
        return {EMBED_SIDECAR_VERSION_KEY: EMBED_SIDECAR_VERSION, **self._cache}

    def _deserialize(self, loaded: Any) -> Optional[Dict[str, Any]]:
        """The snapshot's vectors, with the version stamp filtered out.

        A legacy file carries no stamp and reads exactly as it always did -- the
        additive stamp changes no existing store's bytes. A file stamped with a
        version this build does not know is unreadable here: the cache's standing
        rule for damage is an empty cache, never an error on the retrieval path.
        The loud refusal lives at the backup/restore gate.
        """
        if not isinstance(loaded, dict):
            return None
        if EMBED_SIDECAR_VERSION_KEY in loaded:
            version = loaded[EMBED_SIDECAR_VERSION_KEY]
            if (
                not isinstance(version, int)
                or isinstance(version, bool)
                or version != EMBED_SIDECAR_VERSION
            ):
                return None
            loaded = {
                key: value
                for key, value in loaded.items()
                if key != EMBED_SIDECAR_VERSION_KEY
            }
        return super()._deserialize(loaded)

    def _compute_hash(self, model: str, text: str) -> str:
        return hashlib.sha256(f"{model}:{text}".encode("utf-8")).hexdigest()

    @staticmethod
    def _embed_input(provider: Any, text: str, role: str) -> str:
        """The text the provider will actually send, used as the key's text.

        Both knobs -- the cap and the query-side instruction -- are read here,
        before the hash, because a cached vector belongs to the text the endpoint
        saw: keying on the caller's original text would serve, for a truncated or
        instruction-prefixed request, a vector computed from some other text -- a
        wrong answer rather than a slow one. Turning either knob off therefore
        re-embeds instead of reusing, and changing either one is a miss.

        *role* travels with the text because the instruction applies to queries
        only: the cache must key on what that role made the text become.

        This is the provider's own statement of what it sends, so it must agree
        with ``embed()`` -- the request is built there, with the same call, and
        the text handed to it is the caller's own so preparation happens once.

        A provider with no ``embed_input`` -- or one that predates roles (a third
        party implementing only the abstract methods) -- sends its text
        unchanged, exactly as before, so every existing cache key stays
        byte-identical.
        """
        prepare = getattr(provider, "embed_input", None)
        if callable(prepare):
            if role != DEFAULT_EMBED_ROLE and _accepts_keyword_argument(prepare, "role"):
                sent = prepare(text, role=role)
            else:
                sent = prepare(text)
            if isinstance(sent, str):
                return sent
        return text

    @staticmethod
    def _embed(provider: Any, texts: List[str], role: str) -> List[List[float]]:
        """Call the provider's ``embed()``, in its own shape.

        *texts* are the caller's texts, unprepared: ``embed()`` prepares what it
        sends, and preparing here as well would prefix an instruction twice while
        the key stayed computed from one -- a request the cache would never match
        again. The provider rebuilds exactly the text ``_embed_input()`` hashed.

        The role keyword is passed only when the caller states a non-default one,
        so a provider written against the historical signature -- or a test double
        that records its arguments -- sees the call it always saw. A provider that
        cannot take the keyword is called positionally for a query too: it applies
        no instruction, and the key was computed from the text it really receives.
        """
        embed = provider.embed
        if role != DEFAULT_EMBED_ROLE and _accepts_keyword_argument(embed, "role"):
            return embed(texts, role=role)
        return embed(texts)

    @staticmethod
    def _identity(provider: Any) -> str:
        """The part of the key that identifies the embedding function itself."""
        return _JsonFileCache._provider_identity(provider, "fingerprint")

    def vectors(
        self, provider: Any, texts: List[str], *, role: str = DEFAULT_EMBED_ROLE
    ) -> List[List[float]]:
        """
        Returns vectors for given texts, using cache if available.

        *role* says what the texts are for -- ``"query"`` for a text the caller
        searches with, ``"document"`` for content it searches over -- and is
        passed through to the provider, which applies the query-side instruction
        to queries only. The default is ``"document"``, so a caller that does
        not state a role sends exactly what it always sent.

        *texts* is never mutated. With both knobs off (and no role stated),
        every key and request is byte-identical to the historical behaviour.
        """
        model_name = self._identity(provider)
        # Both knobs bite here, before the hash: the key's text must be the text
        # the endpoint receives, never the text the caller passed in.
        sent_texts = [self._embed_input(provider, text, role) for text in texts]

        results: List[List[float]] = []
        missing_indices: List[int] = []
        missing_texts: List[str] = []
        hashes: List[str] = []

        for i, text in enumerate(sent_texts):
            h = self._compute_hash(model_name, text)
            hashes.append(h)
            if h in self._cache:
                results.append(self._cache[h])
                self.hits += 1
            else:
                results.append([]) # Placeholder
                missing_indices.append(i)
                # The caller's own text, not the prepared one: the provider
                # prepares what it sends (cap, then a query instruction) and
                # preparing it twice would prefix the instruction twice. It
                # reproduces exactly the text hashed above, which is what keeps
                # the request and the key in agreement.
                missing_texts.append(texts[i])
                self.misses += 1

        if missing_indices:
            # Call provider for missing ones. The role travels with the batch:
            # a query batch is instructed, a document batch is not.
            new_vectors = self._embed(provider, missing_texts, role)

            paid_for: List[Tuple[str, Any]] = []
            for idx, vec in zip(missing_indices, new_vectors):
                # The hash computed above is this exact text's key; recomputing
                # it here was the only place the key could drift.
                self._cache[hashes[idx]] = vec
                results[idx] = vec
                paid_for.append((hashes[idx], vec))

            self._persist_new(paid_for)

        return results

    def prewarm(
        self, provider: Any, texts: List[str], *, role: str = DEFAULT_EMBED_ROLE
    ) -> int:
        """Evaluate the cache for *texts* ahead of any query, paying the cold cost early.

        A cold embedding cache makes the first query of a new process pay for
        every vector at once -- measured find_related latencies of 6.6-18.9 s
        for a 20-document corpus (tools/mcp/rhizoma_mcp.py:19-23). Prewarming
        moves that payment to a moment of the caller's choosing -- process
        start, a deploy hook, a maintenance window -- so the queries that
        follow are served from cache.

        This is ``vectors()`` and nothing else: the same content-hash keys,
        the same single batched provider call, the same persist path, the same
        hit/miss counters. The cache is a pure function of content, so
        evaluating it earlier adds no state and can never serve a different
        answer -- a prewarmed vector is the vector the lazy path would have
        computed. Nothing in the retrieval path calls this; it runs only when
        a caller asks for it, and the default behaviour is byte-identical.

        A failed provider call poisons nothing: ``vectors()`` fills the cache
        only after the batch returns, so a raise leaves the cache exactly as
        it was and the next lazy call pays the embed itself.

        Returns how many vectors this call newly paid for (the miss delta),
        so a caller can see what the prewarm bought. An empty *texts* is a
        no-op that never touches the provider.
        """
        misses_before = self.misses
        self.vectors(provider, texts, role=role)
        return self.misses - misses_before


class RerankStore(_JsonFileCache):
    """Caches rerank scores per document, so an edit costs one score, not a batch.

    The rerank is one request per query and used to be paid on every call:
    telemetry showed one observation queried eight times, re-reranked each time,
    at a median of 7 s. The key covers everything that can change a score -- the
    provider's rerank fingerprint (endpoint and model), the query text, and each
    document's own content -- but it is composed at document granularity: one
    query's index holds one score per document hash, so adding, editing or
    dropping a document re-scores only the documents this query has never seen.
    Keying the whole batch instead threw every score away on a single edit, and
    a wider candidate pool pays that block invalidation on every edit.

    The cache stays quality-neutral by construction: a hit can only remove the
    latency, never move a number, because a cached score belongs to exactly the
    text that produced it. Each entry carries its document's *position in the
    caller's list*, recomputed on the way out -- never a position from whatever
    subset happened to be sent -- because the caller maps the answer back onto
    its own candidate list by index.
    """

    # New entries are appended to a journal beside the cache file rather than
    # re-serialised with everything stored, the same pattern the embedding cache
    # uses: one JSONL line per new entry, replayed in order on load, folded back
    # into the snapshot past a threshold. The snapshot keeps its versioned
    # envelope shape, so a journaled cache reads back exactly like a
    # non-journaled one and an existing cache file keeps loading unchanged.
    journal_enabled = True

    # The same threshold the embedding cache journals past: below it the whole
    # file is one cheap write and the flat single-file shape is kept.
    journal_from_entries = EMBED_CACHE_JOURNAL_FROM_ENTRIES

    def __init__(self, cache_path: Optional[str] = None):
        """
        Args:
            cache_path: Optional path to a JSON cache file, persisted across
                processes. Omitted means in-memory only, matching
                ``EmbeddingStore``: a library does not create files unasked.
        """
        super().__init__(cache_path)

    def _serialize(self) -> Dict[str, Any]:
        """The versioned envelope: ``{"version": n, "entries": {...}}``.

        The marker is what lets a later change to the stored shape invalidate a
        file instead of misreading it, and what makes an older whole-batch file
        recognisably not this one.
        """
        return {"version": RERANK_CACHE_VERSION, "entries": self._cache}

    def _deserialize(self, loaded: Any) -> Optional[Dict[str, Any]]:
        """Keep the per-query index of a file written by this version, or nothing.

        A file from another version is an empty cache, and this read is
        read-only: it is never rewritten just to change its shape, only on the
        next miss that has something new to store.
        """
        if not isinstance(loaded, dict):
            return None
        version = loaded.get("version")
        if not isinstance(version, int) or isinstance(version, bool):
            return None
        if version != RERANK_CACHE_VERSION:
            return None
        entries = loaded.get("entries")
        if not isinstance(entries, dict):
            return None
        if not all(self._entry_is_usable(value) for value in entries.values()):
            return None
        return entries

    @staticmethod
    def _entry_is_usable(value: Any) -> bool:
        """A stored query entry is per-document scores plus the order they came in.

        ``{"scores": {doc_hash: number}, "order": [doc_hash, ...]}``: the
        numbers are served as they were produced, so anything that is not a
        real number -- a bool, a string, a nested structure -- makes the whole
        file unusable rather than half-trusted.
        """
        if not isinstance(value, dict):
            return False
        scores = value.get("scores")
        if not isinstance(scores, dict) or not scores:
            return False
        for key, score in scores.items():
            if not isinstance(key, str) or not key:
                return False
            if not isinstance(score, (int, float)) or isinstance(score, bool):
                return False
        order = value.get("order", [])
        if not isinstance(order, list) or not all(isinstance(key, str) for key in order):
            return False
        return True

    @staticmethod
    def _answer_is_usable(results: Any) -> bool:
        """Whether the provider answered with one scored item per document.

        The endpoint's shape, validated before anything is stored: a list of
        ``{"index": int, "score": number}`` with no repeated index. Attribution
        additionally requires the indices to address exactly the documents that
        were sent, which is checked where the answer is mapped onto them.
        """
        if not isinstance(results, list):
            return False
        seen = set()
        for item in results:
            if not isinstance(item, dict):
                return False
            index = item.get("index")
            score = item.get("score")
            if not isinstance(index, int) or isinstance(index, bool):
                return False
            if not isinstance(score, (int, float)) or isinstance(score, bool):
                return False
            if index in seen:
                return False
            seen.add(index)
        return True

    @staticmethod
    def _identity(provider: Any) -> str:
        """The rerank function itself: provider, rerank model, rerank endpoint.

        Deliberately a separate fingerprint from ``fingerprint()``: the two
        capabilities resolve their endpoints independently, and widening the
        embedding identity with a rerank knob would invalidate every existing
        embedding cache for a change that cannot move a vector.
        """
        return _JsonFileCache._provider_identity(provider, "rerank_fingerprint")

    @staticmethod
    def _entry_key(identity: str, query: str) -> str:
        """The per-query index: which rerank function, asked which question.

        JSON, not string concatenation: the boundary between the identity and
        the query must not be forgeable (``["ab", "c"]`` vs ``["a", "bc"]``).
        """
        payload = json.dumps(
            [identity, query], ensure_ascii=False, separators=(",", ":")
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    @staticmethod
    def _doc_key(document: str) -> str:
        """One document's identity inside a query entry: its content hash.

        Content, not position or id: a score belongs to the text the endpoint
        read, so editing or reordering the pool leaves the other scores valid.
        """
        return hashlib.sha256(document.encode("utf-8")).hexdigest()

    @staticmethod
    def _assemble(entry: Dict[str, Any], doc_keys: List[str]) -> List[Dict[str, Any]]:
        """The cached answer for one exact document list.

        Positions are recomputed from *doc_keys*, so the same documents passed
        in a different order get their own scores at their own positions, and a
        document repeated in the list gets one entry per occurrence. The stored
        order replays what the endpoint returned for the batch those scores came
        from; that order is otherwise irrelevant, because the caller maps by
        ``index``, but reproducing it is what keeps a warm cache answering
        exactly like the cold call it replaces.
        """
        scores = entry.get("scores") or {}
        positions: Dict[str, List[int]] = {}
        for index, key in enumerate(doc_keys):
            positions.setdefault(key, []).append(index)

        answer: List[Dict[str, Any]] = []
        emitted = set()
        for key in entry.get("order") or []:
            if key in positions and key in scores and key not in emitted:
                emitted.add(key)
                answer.extend({"index": i, "score": scores[key]} for i in positions[key])
        for key, places in positions.items():
            if key not in emitted and key in scores:
                answer.extend({"index": i, "score": scores[key]} for i in places)
        return answer

    def scores(
        self, provider: Any, query: str, documents: List[str]
    ) -> List[Dict[str, Any]]:
        """The endpoint's ranking of *documents* for *query*, from cache if warm.

        Only the documents this query has no score for are sent to
        ``provider.rerank()``, in one request; a document whose content did not
        change keeps its score no matter what happened to its neighbours. The
        answer always holds one entry per document, in the caller's positions,
        so a partial hit ranks exactly like the cold call it replaces.

        Provider failures propagate, exactly as they did before the cache
        existed: the retrieval path already degrades there.
        """
        if not documents:
            return []

        entry_key = self._entry_key(self._identity(provider), query)
        doc_keys = [self._doc_key(document) for document in documents]
        entry = self._cache.get(entry_key)
        stored = dict(entry["scores"]) if entry else {}

        missing = [i for i, key in enumerate(doc_keys) if key not in stored]
        if not missing:
            self.hits += 1
            return self._assemble(entry, doc_keys)

        self.misses += 1
        # The documents the endpoint has never seen for this query, in the
        # caller's order: the batch is what a warm cache would have skipped.
        sent = [documents[i] for i in missing]
        results = provider.rerank(query, sent)
        if not self._answer_is_usable(results) or sorted(
            item["index"] for item in results
        ) != list(range(len(sent))):
            # Nothing safely attributable to a document: hand back what the
            # provider said, exactly as an uncached caller would have received
            # it, and store nothing rather than guess an attribution.
            return results

        scores = dict(stored)
        for item in results:
            scores[doc_keys[missing[item["index"]]]] = item["score"]

        # Documents already cached keep their place; the ones this call paid for
        # follow in the order the endpoint returned them. A removal therefore
        # narrows the replay without renumbering or asking anything.
        new_keys = [doc_keys[missing[item["index"]]] for item in results]
        order = list(dict.fromkeys(entry["order"])) if entry else []
        for key in new_keys:
            if key not in order:
                order.append(key)
        order = [key for key in order if key in scores]

        entry = {"scores": scores, "order": order}
        self._cache[entry_key] = entry
        self._persist_new([(entry_key, entry)])
        return self._assemble(entry, doc_keys)
