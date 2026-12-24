from typing import List
import heapq
import math

def tiers(scores: List[float], min_results: int = 1) -> List[str]:
    """
    Assigns tiers ('smart', 'soft', 'weak') based on per-query statistics.
    Uses z-score and top-k margin instead of fixed absolute thresholds.
    """
    n = len(scores)
    if n == 0:
        return []
    
    # All scores equal: no z-score or margin is meaningful, and there is no
    # absolute threshold, so every score is 'weak'.
    if all(s == scores[0] for s in scores):
        return ["weak"] * n

    mean = sum(scores) / n
    variance = sum((s - mean) ** 2 for s in scores) / n
    std = math.sqrt(variance)

    # Partial selection (T2): the margin reads only the top two scores, so a
    # two-element partial selection replaces the full O(n log n) sort. The
    # margin needs the same values in the same order the sort produced --
    # ``heapq.nlargest(2, scores)`` is the documented equivalent of
    # ``sorted(scores, reverse=True)[:2]``, ties included -- at O(n).
    top_two = heapq.nlargest(2, scores)
    top_score = top_two[0]
    
    next_score = top_two[1] if n > 1 else 0.0
    margin = top_score - next_score

    results = []
    for s in scores:
        # Relative tiers only: 'smart' for a clear outlier (z > 1.5, approx
        # top 7%) or a leading top score with a real margin; 'soft' for
        # z > 0.5 (approx top 30%); 'weak' otherwise.
        z = (s - mean) / std if std > 0 else 0

        if z > 1.5 or (s == top_score and margin > 0 and n > 1):
             label = "smart"
        elif z > 0.5:
             label = "soft"
        else:
             label = "weak"
             
        results.append(label)

    # ``min_results`` floors how many results a query returns, not the tiers.
    return results
