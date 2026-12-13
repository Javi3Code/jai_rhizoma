import hashlib
import inspect
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

# Two values, case-insensitive and whitespace-tolerant, mean "in-memory only,
# write no file at all". `tools/mcp/smart_retrieval_mcp.py` uses the same pair for the
# embedding cache; the rerank cache honours them too, so one vocabulary disables
# both and there is no second place to learn.
CACHE_DISABLE_VALUES = ("-", "off")

# The rerank cache has no filename of its own to guess: it is the embedding
# cache's sibling, so it lands in whatever directory that one was put in.
RERANK_CACHE_FILENAME = "rerank.json"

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


def resolve_rerank_cache_path(
    env_value: Optional[str], embedding_cache_path: Optional[Any] = None
) -> Optional[str]:
    """Turn the ``NAN_RERANK_CACHE_PATH`` value into the store's cache_path.

    explicit path  -> that path, verbatim
    "-" or "off"   -> None: in-memory only, no file is created or read
    unset / blank  -> next to the embedding cache, in the same directory
                      (``~/.engram/smart-retrieval/rerank.json`` by default)

    The inherited case is what keeps one configuration in charge of both
    caches: a warm embedding cache on disk gets a warm rerank cache beside it,
    and the library default -- an in-memory embedding store, because a library
    must not drop a surprise file in the caller's directory -- keeps the rerank
    cache in memory too.
    """
    value = (env_value or "").strip()
    if value.lower() in CACHE_DISABLE_VALUES:
        return None
    if value:
        return value
    if not embedding_cache_path:
        return None
    return str(Path(embedding_cache_path).with_name(RERANK_CACHE_FILENAME))


class _JsonFileCache:
    """Mechanics shared by the two content-addressed caches.

    One JSON file, one key per answer, atomic save, and nothing in this class
    can fail the retrieval path: a corrupt, unreadable, or wrong-shaped file is
    an empty cache, and a failed write costs only a future recomputation.
    Subclasses own the key derivation, the provider identity and the shape a
    stored answer must have.
    """

    def __init__(self, cache_path: Optional[str] = None):
        self.cache_path = Path(cache_path) if cache_path else None

        self.hits = 0
        self.misses = 0
        self._cache: Dict[str, Any] = {}
        self._load_cache()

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

    def _load_cache(self) -> None:
        """Load the cache, or start empty when it cannot be read.

        The cache is a pure optimisation: an unreadable, corrupt, or wrongly
        shaped file is an empty cache, never an error in the retrieval path,
        and never a message on stdout (which carries the MCP protocol).
        """
        if not self.cache_path:
            return
        try:
            with open(self.cache_path, "r", encoding="utf-8") as f:
                loaded = json.load(f)
        except (OSError, ValueError):
            # OSError covers missing file, permission denied, a directory in the
            # way; ValueError covers JSONDecodeError and undecodable bytes.
            self._cache = {}
            return
        restored = self._deserialize(loaded)
        self._cache = restored if restored is not None else {}

    def _save_cache(self) -> None:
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
        """
        if not self.cache_path:
            return
        # Same directory (a rename across filesystems is not atomic) and a name
        # no reader will mistake for the cache itself.
        temp_path = self.cache_path.with_name(f".{self.cache_path.name}.{os.getpid()}.tmp")
        try:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            with open(temp_path, "w", encoding="utf-8") as f:
                json.dump(self._serialize(), f, indent=2)
            os.replace(temp_path, self.cache_path)
        except (OSError, TypeError, ValueError):
            # Read-only volume, path blocked by a file, disk full, or a value
            # json cannot encode: keep serving from memory instead of failing
            # the search, and leave no debris behind.
            try:
                os.unlink(temp_path)
            except OSError:
                pass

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

    def __init__(self, cache_path: Optional[str] = None):
        """
        Args:
            cache_path: Optional path to a JSON cache file for persistence across
                processes. When omitted the cache is in-memory only: a library must
                not drop a surprise file in whatever directory the caller happens to
                run from. In-memory still gives the win that matters -- the corpus is
                embedded once and reused for every query in the process.
        """
        super().__init__(cache_path)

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
            
            for idx, vec in zip(missing_indices, new_vectors):
                # The hash computed above is this exact text's key; recomputing
                # it here was the only place the key could drift.
                self._cache[hashes[idx]] = vec
                results[idx] = vec

            self._save_cache()

        return results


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
        self._save_cache()
        return self._assemble(entry, doc_keys)
