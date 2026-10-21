"""Count-based statistics from playbook §6.5 (pure Python, no SciPy needed).

Unit of analysis is the case. Report counts + exact tests; use "suggests" /
"consistent with", never "significant", at n = 6-12.
"""
from __future__ import annotations

from math import comb


def binom_two_sided(k: int, n: int, p: float = 0.5) -> float:
    """Exact two-sided binomial p-value (sum of outcomes no more likely than k)."""
    if n == 0:
        return 1.0
    probs = [comb(n, i) * p**i * (1 - p) ** (n - i) for i in range(n + 1)]
    pk = probs[k]
    return min(1.0, sum(q for q in probs if q <= pk * (1 + 1e-12)))


def sign_test(diffs: list[float]) -> dict:
    """Exact sign test on paired differences (E3). Zeros are dropped."""
    pos = sum(d > 0 for d in diffs)
    neg = sum(d < 0 for d in diffs)
    n = pos + neg
    return {"n": n, "positive": pos, "negative": neg, "p_two_sided": binom_two_sided(pos, n)}


def mcnemar_exact(b: int, c: int) -> dict:
    """Paired exact test on discordant counts (E2, E4).

    b = cases that changed one way (e.g. failures rescued),
    c = cases that changed the other way (e.g. successes broken).
    """
    n = b + c
    return {"b": b, "c": c, "n_discordant": n, "p_two_sided": binom_two_sided(b, n)}


def cohen_kappa(a: list, b: list) -> dict:
    """Cohen's kappa with percent agreement (always report both)."""
    assert len(a) == len(b) and len(a) > 0
    n = len(a)
    labels = sorted(set(a) | set(b), key=str)
    po = sum(x == y for x, y in zip(a, b)) / n
    pe = sum((a.count(label) / n) * (b.count(label) / n) for label in labels)
    kappa = 1.0 if pe == 1 else (po - pe) / (1 - pe)
    return {"n": n, "agreement": po, "kappa": kappa}


def flip(before: float, after: float, threshold: float = 0.5) -> int:
    """+1 success->failure, -1 failure->success, 0 unchanged (playbook §5 'flip')."""
    b, a = before >= threshold, after >= threshold
    return int(b and not a) - int(a and not b)
