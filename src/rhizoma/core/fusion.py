import math
from typing import List, Any
from rhizoma.core.gating import should_use_semantics

# The one place the default fusion weights are stated. ``WeightedFusion`` reads
# its defaults from here, ``name()`` prints the effective values, and the
# ``SmartRetrieval`` docstring cites these names instead of repeating figures:
# three separate copies of "the weights" is how the documentation drifted to
# "0.6 cosine + 0.4 rerank" while the code was already 0.2/0.5/0.3.
DEFAULT_W_KEYWORD: float = 0.2
DEFAULT_W_SEMANTIC: float = 0.5
DEFAULT_W_RERANK: float = 0.3

class RRFFusion:
    """
    Reciprocal Rank Fusion. 
    Ranks only, avoids comparing different magnitude scales.
    """

    def __init__(self, k: int = 60):
        self.k = k

    def fuse(self, keyword_scores: List[float], semantic_scores: List[float], rerank_scores: List[float]) -> List[float]:
        """Returns RRF scores: ``1 / (k + rank)`` summed over the signals that carry one."""
        n = len(keyword_scores)
        if n == 0:
            return []

        def get_ranks(scores: List[float]) -> List[float]:
            if not scores:
                return [float('inf')] * n
            sorted_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
            ranks = [0.0] * len(scores)
            for rank, idx in enumerate(sorted_indices, start=1):
                ranks[idx] = rank
            return ranks

        k_ranks = get_ranks(keyword_scores)
        s_ranks = get_ranks(semantic_scores)
        r_ranks = get_ranks(rerank_scores)

        fused_scores = []
        for i in range(n):
            score = 0.0
            if k_ranks[i] != float('inf'):
                score += 1.0 / (self.k + k_ranks[i])
            if s_ranks[i] != float('inf'):
                score += 1.0 / (self.k + s_ranks[i])
            if r_ranks[i] != float('inf'):
                score += 1.0 / (self.k + r_ranks[i])
            fused_scores.append(score)
        
        return fused_scores

    def name(self) -> str:
        return f"RRF(k={self.k})"


class WeightedFusion:
    """
    Weighted sum of scores.

    The defaults are ``DEFAULT_W_KEYWORD`` / ``DEFAULT_W_SEMANTIC`` /
    ``DEFAULT_W_RERANK`` (0.2 / 0.5 / 0.3), so a caller that wants to know what
    "default" means reads one constant rather than a docstring.
    """

    def __init__(
        self,
        w_keyword: float = DEFAULT_W_KEYWORD,
        w_semantic: float = DEFAULT_W_SEMANTIC,
        w_rerank: float = DEFAULT_W_RERANK,
    ):
        self.w_keyword = w_keyword
        self.w_semantic = w_semantic
        self.w_rerank = w_rerank

    def fuse(self, keyword_scores: List[float], semantic_scores: List[float], rerank_scores: List[float]) -> List[float]:
        return [
            (self.w_keyword * k) + (self.w_semantic * s) + (self.w_rerank * r)
            for k, s, r in zip(keyword_scores, semantic_scores, rerank_scores)
        ]

    def name(self) -> str:
        return f"Weighted(k={self.w_keyword}, s={self.w_semantic}, r={self.w_rerank})"


# The value a normaliser returns when it cannot rank anything: one candidate, or
# a list where every score is equal. Neutral, not 0 and not 1, because either
# extreme would let a degenerate signal win or lose by itself.
NEUTRAL_SCORE: float = 0.5

# math.exp overflows past ~710, and a saturated logistic is indistinguishable
# from the bound anyway, so the argument is clamped instead of raising.
_SIGMOID_LIMIT: float = 700.0


def normalize_convex(scores: List[float]) -> List[float]:
    """Min-max normalisation: the pool's own range becomes ``[0, 1]``.

    An empty list stays empty. A collapsed range (one candidate, or every score
    equal) has no scale to divide by, so every entry gets ``NEUTRAL_SCORE``
    rather than a division by zero: the card's rule is a neutral score, never a
    ``NaN``, and never a fabricated extreme for the only candidate in the pool.
    """
    n = len(scores)
    if n == 0:
        return []
    low = min(scores)
    high = max(scores)
    if high == low:
        return [NEUTRAL_SCORE] * n
    span = high - low
    return [(score - low) / span for score in scores]


def normalize_logodds(scores: List[float], k: float = 1.0) -> List[float]:
    """Logistic normalisation of the pool-standardised score, onto ``(0, 1)``.

    Each score is expressed in units of the pool's standard deviation and pushed
    through a logistic curve, so the mapping is monotone and its output is
    bounded on both ends: no signal can dominate a weighted sum by carrying a
    larger *scale*. ``k`` sharpens the curve (``k > 0``). The value is a ranking
    helper, not a calibrated probability, and it is not comparable across pools.

    An empty list stays empty and a flat pool is neutral, for the same reasons as
    ``normalize_convex``. ``k <= 0`` would reverse or flatten the order, so it is
    rejected instead of silently inverting a ranking.
    """
    if k <= 0:
        raise ValueError(f"k must be positive, got {k!r}")
    n = len(scores)
    if n == 0:
        return []
    mean = sum(scores) / n
    variance = sum((score - mean) ** 2 for score in scores) / n
    if variance <= 0.0:
        return [NEUTRAL_SCORE] * n
    stdev = math.sqrt(variance)
    return [_sigmoid(k * ((score - mean) / stdev)) for score in scores]


def _sigmoid(x: float) -> float:
    if x >= _SIGMOID_LIMIT:
        return 1.0
    if x <= -_SIGMOID_LIMIT:
        return 0.0
    return 1.0 / (1.0 + math.exp(-x))


class _NormalizingFusion:
    """Shared shape of the two normalising twins.

    Every signal is mapped onto a common ``[0, 1]`` scale before it is weighted,
    and the weighted sum itself is delegated to ``WeightedFusion``: the combiner
    and therefore the weight semantics stay single-sourced, and a difference
    between the twins can only come from the normaliser.

    Output length always matches ``keyword_scores``. A signal list that is
    shorter than the keyword list carries no information for the missing tail,
    so it contributes ``NEUTRAL_SCORE`` there instead of truncating the result
    through ``zip``.
    """

    label = "Normalized"

    def __init__(
        self,
        w_keyword: float = DEFAULT_W_KEYWORD,
        w_semantic: float = DEFAULT_W_SEMANTIC,
        w_rerank: float = DEFAULT_W_RERANK,
    ):
        self.w_keyword = w_keyword
        self.w_semantic = w_semantic
        self.w_rerank = w_rerank
        self._combiner = WeightedFusion(w_keyword, w_semantic, w_rerank)

    def _normalize(self, scores: List[float]) -> List[float]:
        raise NotImplementedError

    def fuse(self, keyword_scores: List[float], semantic_scores: List[float], rerank_scores: List[float]) -> List[float]:
        n = len(keyword_scores)
        if n == 0:
            return []
        normalized = [
            self._padded(self._normalize(scores), n)
            for scores in (keyword_scores, semantic_scores, rerank_scores)
        ]
        return self._combiner.fuse(*normalized)

    @staticmethod
    def _padded(scores: List[float], length: int) -> List[float]:
        if len(scores) >= length:
            return scores
        return list(scores) + [NEUTRAL_SCORE] * (length - len(scores))

    def name(self) -> str:
        return f"{self.label}({self._combiner.name()})"


class ConvexFusion(_NormalizingFusion):
    """Weighted fusion over min-max normalised signals (``convex``).

    Each signal's own range is rescaled to ``[0, 1]`` per query, so a sparse
    keyword count of 16 no longer outweighs a cosine in ``[-1, 1]`` merely by
    being a bigger number. The cost is that the pool defines the scale: a single
    candidate is neutral, and one outlier compresses everyone else.
    """

    label = "Convex"

    def _normalize(self, scores: List[float]) -> List[float]:
        return normalize_convex(scores)


class LogOddsFusion(_NormalizingFusion):
    """Weighted fusion over logistic-normalised signals (``logodds``).

    Each signal is standardised against its own pool and squashed through a
    logistic curve, which keeps the ordering and bounds the result without
    letting a single outlier set the scale the way min-max does.
    """

    label = "LogOdds"

    def _normalize(self, scores: List[float]) -> List[float]:
        return normalize_logodds(scores)


class KeywordOnlyFusion:
    """
    Returns only keyword scores.
    """
    def fuse(self, keyword_scores: List[float], semantic_scores: List[float], rerank_scores: List[float]) -> List[float]:
        return keyword_scores

    def name(self) -> str:
        return "Keyword-Only"


class GatedFusion:
    """
    Uses semantic fusion only if the keyword signal is weak.
    """
    def __init__(
        self, 
        base_fusion: Any, 
        min_margin: float = 0.1, 
        min_top_score: float = 0.1
    ):
        self.base_fusion = base_fusion
        self.min_margin = min_margin
        self.min_top_score = min_top_score

    def fuse(self, keyword_scores: List[float], semantic_scores: List[float], rerank_scores: List[float]) -> List[float]:
        if should_use_semantics(keyword_scores, self.min_margin, self.min_top_score):
            return self.base_fusion.fuse(keyword_scores, semantic_scores, rerank_scores)
        else:
            return keyword_scores

    def name(self) -> str:
        return f"Gated({self.base_fusion.name()})"
