"""Token-budgeted, priority-ordered context assembly (S6).

Builds the definitive context a model receives from a list of retrieval
results: sections are ordered by priority, deduplicated, and packed into a
strict token budget. Stdlib only — no external tokenizer is required; an
injectable ``token_counter`` lets callers plug in a real one.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional

__all__ = ["ContextBundle", "build_context", "estimate_tokens", "item_token_share"]

# Keys consulted, in order, for each priority dimension.
_SCORE_KEYS = ("score", "hybrid_score", "fusion_score")
_TRUST_KEY = "trust"
_TIMESTAMP_KEYS = ("timestamp", "created_at", "updated_at")
_METADATA_KEY = "metadata"


def estimate_tokens(text: str) -> int:
    """Deterministic stdlib token-count heuristic.

    Approximates one token per four characters (a common rough ratio for
    English/Latin text) with round-up, so every non-empty string costs at
    least one token and empty text costs zero:

        tokens = (len(text) + 3) // 4

    This is deliberately a heuristic, not a tokenizer: it needs no model
    data, is pure stdlib, and is stable across runs. Callers that need exact
    counts should inject a real ``token_counter`` into :func:`build_context`.
    """
    return (len(text) + 3) // 4


@dataclass
class ContextBundle:
    """The result of :func:`build_context`.

    Attributes:
        text: The assembled context, sections joined by a blank line.
        items: The included result dicts, in output (priority) order.
        dropped: The excluded result dicts (duplicates or over budget),
            in the same priority order they were considered.
        tokens_used: Sum of the per-section token counts.
        max_tokens: The budget the bundle was built against.
    """

    text: str
    items: List[Dict[str, Any]] = field(default_factory=list)
    dropped: List[Dict[str, Any]] = field(default_factory=list)
    tokens_used: int = 0
    max_tokens: int = 0


def _as_float(value: Any) -> Optional[float]:
    if isinstance(value, bool) or value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _relevance_score(result: Mapping[str, Any]) -> float:
    """Relevance score, defensively: first present numeric score key, else 0.0."""
    for key in _SCORE_KEYS:
        value = _as_float(result.get(key))
        if value is not None:
            return value
    return 0.0


def _trust(result: Mapping[str, Any]) -> float:
    value = _as_float(result.get(_TRUST_KEY))
    return value if value is not None else 0.0


def _timestamp(result: Mapping[str, Any]) -> float:
    """Recency instant, defensively parsed, or 0.0 (oldest) when absent/unusable.

    Consults the top-level timestamp keys first, then the same keys under
    ``metadata``. Ints/floats pass through; strings are tried as epoch seconds
    then as ISO 8601 (with a trailing ``Z`` accepted).
    """
    sources: List[Mapping[str, Any]] = [result]
    metadata = result.get(_METADATA_KEY)
    if isinstance(metadata, Mapping):
        sources.append(metadata)
    for source in sources:
        for key in _TIMESTAMP_KEYS:
            raw = source.get(key)
            if raw is None:
                continue
            if isinstance(raw, bool):
                continue
            if isinstance(raw, (int, float)):
                return float(raw)
            if isinstance(raw, str):
                value = _as_float(raw)
                if value is not None:
                    return value
                try:
                    return datetime.fromisoformat(raw.replace("Z", "+00:00")).timestamp()
                except (ValueError, TypeError):
                    continue
    return 0.0


def _normalized_content(content: str) -> str:
    """Whitespace-collapsed, casefolded form used for content dedup."""
    return " ".join(content.split()).casefold()


def _render_section(result: Mapping[str, Any], include_ids: bool) -> str:
    lines: List[str] = []
    title = result.get("title")
    if title:
        lines.append(f"Title: {title}")
    if include_ids:
        item_id = result.get("id")
        if item_id is not None:
            lines.append(f"ID: {item_id}")
    content = result.get("content") or ""
    lines.append(str(content))
    return "\n".join(lines)


def item_token_share(item: Mapping[str, Any], include_header: bool = True) -> int:
    """The token cost :func:`build_context` charges for one item's section.

    An additive public seam (studio observability advisory R2-001): the same
    rendering and counter ``build_context`` runs for an included item, so a
    caller can recompute a per-item share without reaching into the module's
    private helpers -- an internal refactor of the rendering cannot take a
    caller down via ``ImportError``. *include_header* mirrors
    :func:`build_context`'s ``include_ids``: when true the section carries
    the item's ``id`` line, exactly as the bundle's own cost did.
    """
    return estimate_tokens(_render_section(item, include_header))


def build_context(
    results: Iterable[Mapping[str, Any]],
    *,
    max_tokens: int,
    token_counter: Optional[Callable[[str], int]] = None,
    include_ids: bool = True,
) -> ContextBundle:
    """Assemble a token-budgeted, priority-ordered context bundle.

    Args:
        results: Mappings shaped like ``smart_search`` results (``id``,
            ``title``, ``content``, score/trust/timestamp keys). Missing or
            malformed optional fields are handled defensively. The mappings
            are never mutated.
        max_tokens: Strict token budget. Items are included only while they
            fit the remaining budget; a non-positive budget yields an empty
            bundle with every input item dropped.
        token_counter: Callable counting tokens for one section's rendered
            text. Defaults to :func:`estimate_tokens`.
        include_ids: When true, each section carries its item's ``id`` (when
            present) on its own line.

    Priority (highest first): relevance score desc, then trust desc, then
    recency (newer timestamp/created_at first), then original input index
    ascending so ties are deterministic.

    Duplicate ids and duplicate normalized content (whitespace-collapsed,
    casefold) are emitted once — the higher-priority occurrence wins; later
    duplicates go to ``dropped``. Items that do not fit the remaining budget
    go to ``dropped`` too, and iteration continues so smaller later items may
    still fit.
    """
    counter = token_counter or estimate_tokens
    items = list(results)

    if max_tokens <= 0:
        return ContextBundle(
            text="", items=[], dropped=list(items), tokens_used=0, max_tokens=max_tokens
        )

    ordered = sorted(
        enumerate(items),
        key=lambda pair: (
            -_relevance_score(pair[1]),
            -_trust(pair[1]),
            -_timestamp(pair[1]),
            pair[0],
        ),
    )

    included: List[Dict[str, Any]] = []
    dropped: List[Dict[str, Any]] = []
    seen_ids = set()
    seen_contents = set()
    tokens_used = 0
    sections: List[str] = []

    for _, result in ordered:
        item_id = result.get("id")
        content = result.get("content") or ""
        normalized = _normalized_content(str(content))

        # Dedup: first occurrence in priority order wins. Items without an id
        # are not id-deduped (None is not an identity); blank content is not
        # content-deduped (it carries no signal to collide on).
        if item_id is not None:
            if item_id in seen_ids:
                dropped.append(result)
                continue
        if normalized:
            if normalized in seen_contents:
                dropped.append(result)
                continue

        section = _render_section(result, include_ids)
        cost = counter(section)
        if tokens_used + cost > max_tokens:
            dropped.append(result)
            continue

        if item_id is not None:
            seen_ids.add(item_id)
        if normalized:
            seen_contents.add(normalized)
        included.append(result)
        sections.append(section)
        tokens_used += cost

    return ContextBundle(
        text="\n\n".join(sections),
        items=included,
        dropped=dropped,
        tokens_used=tokens_used,
        max_tokens=max_tokens,
    )