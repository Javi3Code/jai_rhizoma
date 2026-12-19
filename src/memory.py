"""Recency and trust adjustment for retrieval scores."""

import math
import time
from collections.abc import Mapping
from datetime import datetime
from typing import Any, Callable, Dict, Optional, Union

from sources import TEMPORAL_METADATA_PREFIX

# A clock is any zero-argument callable returning POSIX seconds. It is injectable
# so a search resolves one instant and a test can pin it.
Clock = Callable[[], float]

DEFAULT_HALF_LIFE_DAYS = 30.0

_SECONDS_PER_DAY = 24 * 3600.0


def _effective_timestamp(temporal: Any) -> Any:
    """The instant a projected temporal view carries, or ``None``.

    Accepts the ``sources.TemporalFields`` projection and a plain mapping with
    the same two names, so a caller that builds the view by hand is not forced
    through one concrete type. Anything else carries no metadata.
    """
    if isinstance(temporal, Mapping):
        updated = temporal.get("updated_at")
        return updated if updated is not None else temporal.get("created_at")
    effective = getattr(temporal, "effective", None)
    if callable(effective):
        return effective()
    return None


class MemoryFactors:
    """
    Adjusts scores based on recency and trust metadata.

    ``boost`` returns a multiplier in ``[0, 1]``: neutral (``1.0``) when the item
    carries no usable instant and decaying towards ``0`` as it ages. With a
    half-life of 30 days, an item exactly 30 days old is worth ``0.5``.

    The instant comes from the candidate's ``_temporal`` projection (``updated_at``
    first, then ``created_at``) and falls back to the pre-existing bare
    ``timestamp`` key, so an older caller keeps its numbers. Without any of them
    the factor is neutral — which was the whole bug: the projection did not exist,
    so every real candidate took that branch and the decay never ran.

    ``trust_weight`` in ``[0, 1]`` interpolates the *effective* half-life:

        effective = half_life * (1 + trust_weight * (2 * trust - 1))

    so ``trust_weight=0.0`` (the default) ignores ``trust`` entirely and
    reproduces the pre-existing numbers exactly, while ``1.0`` spans from a
    collapsed half-life at ``trust=0.0`` to twice the configured value at
    ``trust=1.0``. ``trust`` defaults to ``0.0`` when the item carries none, which
    only matters once ``trust_weight`` is non-zero.

    The clock is injectable because reading it inside ``boost`` gave every item of
    one search its own instant: the decay could not be pinned by a test, and two
    runs over the same data could legitimately order differently. ``now`` is
    resolved once per search (``SmartRetrieval.smart_search``) and passed down.
    """

    def __init__(
        self,
        half_life: float = DEFAULT_HALF_LIFE_DAYS,
        trust_weight: float = 0.0,
        clock: Optional[Clock] = None,
    ):
        """
        Args:
            half_life: Days after which an untrusted item is worth half as much.
            trust_weight: How much ``trust`` may move the half-life, in ``[0, 1]``.
                ``0.0`` is the neutral default: trust is not consulted.
            clock: Callable returning POSIX seconds. Defaults to ``time.time``.

        Raises:
            ValueError: if ``trust_weight`` is outside ``[0, 1]``, where the
                interpolation is not defined.
        """
        if not 0.0 <= trust_weight <= 1.0:
            raise ValueError(
                f"trust_weight must be in [0, 1], got {trust_weight!r}"
            )
        self.half_life = half_life
        self.trust_weight = trust_weight
        self.clock: Clock = clock or time.time

    def now(self) -> float:
        """The instant a search resolves once and shares across its items."""
        return self.clock()

    def _parse_timestamp(self, ts: Union[str, float, int]) -> float:
        if isinstance(ts, (int, float)):
            return float(ts)
        try:
            # Try ISO format
            return datetime.fromisoformat(ts.replace("Z", "+00:00")).timestamp()
        except (ValueError, TypeError):
            # Fallback to epoch if it's a numeric string
            try:
                return float(ts)
            except (ValueError, TypeError):
                return 0.0

    def _effective_half_life(self, trust: float) -> float:
        """The half-life after the trust term, in days.

        Monotonic in ``trust`` for every ``trust_weight`` in ``[0, 1]``: it grows
        from ``half_life * (1 - trust_weight)`` to ``half_life * (1 + trust_weight)``.
        """
        return self.half_life * (1.0 + self.trust_weight * (2.0 * trust - 1.0))

    def _recency_value(self, item: Dict[str, Any]) -> Any:
        """The one value that drives the decay, or ``None``.

        The projected ``_temporal`` view wins because it is what the store
        actually said (``updated_at`` before ``created_at``); a bare
        ``timestamp`` is the pre-projection key and stays supported. Both being
        absent is not an error: it is the neutral factor.
        """
        temporal = item.get(TEMPORAL_METADATA_PREFIX)
        if temporal is not None:
            value = _effective_timestamp(temporal)
            if value is not None:
                return value
        return item.get("timestamp")

    def boost(self, item: Dict[str, Any], now: Optional[float] = None) -> float:
        """
        Returns the multiplier this item's score must be scaled by, in ``[0, 1]``.

        Args:
            item: A candidate. Its ``_temporal`` view (``updated_at`` or
                ``created_at``, epoch seconds or ISO 8601) drives the decay, with
                the legacy bare ``timestamp`` as the fallback; ``trust`` in
                ``[0, 1]`` moves the effective half-life when ``trust_weight`` is
                non-zero.
            now: The instant to decay against. Omitted, the clock is read once
                here; a search passes the single value it resolved beforehand.
        """
        timestamp = self._recency_value(item)
        if timestamp is None:
            return 1.0

        ts_val = self._parse_timestamp(timestamp)
        if ts_val <= 0:
            return 1.0

        if now is None:
            now = self.now()

        days_old = (now - ts_val) / _SECONDS_PER_DAY

        trust = item.get("trust", 0.0)
        try:
            trust = float(trust)
        except (TypeError, ValueError):
            # Unparseable trust metadata is no trust metadata: neutral for the
            # term, never an exception escaping the retrieval path.
            trust = 0.0

        effective_half_life = self._effective_half_life(trust)
        if effective_half_life <= 0.0:
            # The interpolation can only reach zero at trust_weight=1.0 and
            # trust=0.0 (or out-of-range metadata): a collapsed half-life means
            # an aged item is worth nothing, and a brand-new one is still neutral.
            factor = 0.0 if days_old > 0.0 else 1.0
        else:
            factor = math.pow(0.5, max(0.0, days_old) / effective_half_life)

        # The documented invariant: 0 <= boost <= 1, whatever the metadata said.
        return max(0.0, min(1.0, factor))
