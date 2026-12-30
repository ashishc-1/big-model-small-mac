"""Statistics for paired comparison of two runs over the same questions. Standard library only."""
import math
from functools import lru_cache

Z95 = 1.959963984540054


def wilson(k, n, z=Z95):
    """Wilson score interval for a proportion k/n."""
    if n == 0: return (0.0, 1.0)
    p = k / n
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, mid - half), min(1.0, mid + half))


def mcnemar_exact(b, c):
    """Two-sided exact McNemar test. b, c = the two discordant counts. Returns the p value (1.0 when b + c == 0)."""
    n = b + c
    if n == 0: return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1))
    return min(1.0, 2 * tail / 2 ** n)


def paired_diff_ci(both, a_only, b_only, neither, z=Z95):
    """Difference in accuracy B - A for paired data with its 95% interval.

    Newcombe (1998) square-and-add interval for paired proportions (his method 10: Wilson intervals of the two
    marginals combined with a continuity-corrected phi correlation). Returns (diff, low, high)."""
    n = both + a_only + b_only + neither
    if n == 0: return (0.0, -1.0, 1.0)
    # proportions of B and A
    pB, pA = (both + b_only) / n, (both + a_only) / n
    lB, uB = wilson(both + b_only, n, z)
    lA, uA = wilson(both + a_only, n, z)
    den = (both + b_only) * (a_only + neither) * (both + a_only) * (b_only + neither)
    if den == 0:
        phi = 0.0
    else:
        num = both * neither - a_only * b_only
        if num > n / 2: num -= n / 2
        elif num >= 0: num = 0.0
        phi = num / math.sqrt(den)
    d = pB - pA
    lo = d - math.sqrt(max(0.0, (pB - lB) ** 2 - 2 * phi * (pB - lB) * (uA - pA) + (uA - pA) ** 2))
    hi = d + math.sqrt(max(0.0, (uB - pB) ** 2 - 2 * phi * (uB - pB) * (pA - lA) + (pA - lA) ** 2))
    return (d, max(-1.0, lo), min(1.0, hi))


@lru_cache(maxsize=None)
def _reject_table(m, alpha):
    """For m discordant pairs: the set of b values at which the exact test rejects, as (low, high): reject if b <= low or b >= high."""
    low = -1
    for k in range(m // 2 + 1):
        if mcnemar_exact(k, m - k) <= alpha: low = k
        else: break
    return low, m - low if low >= 0 else m + 1


def _binom_pmf(n, p):
    if p <= 0: return [1.0] + [0.0] * n
    if p >= 1: return [0.0] * n + [1.0]
    out = [0.0] * (n + 1)
    lq, lp = math.log(1 - p), math.log(p)
    for k in range(n + 1):
        out[k] = math.exp(math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1) + k * lp + (n - k) * lq)
    return out


def mcnemar_power(n, discordant_rate, diff, alpha=0.05):
    """Exact power of the two-sided exact McNemar test.

    n questions; each is discordant with probability discordant_rate; the true accuracy difference is diff
    (so a discordant pair goes one way with probability (discordant_rate + diff) / (2 * discordant_rate))."""
    psi = discordant_rate
    if psi <= 0 or abs(diff) > psi: return 0.0
    pi = (psi + abs(diff)) / (2 * psi)
    pm = _binom_pmf(n, psi)
    power = 0.0
    for m in range(1, n + 1):
        if pm[m] < 1e-12: continue
        low, high = _reject_table(m, alpha)
        if low < 0: continue
        pb = _binom_pmf(m, pi)
        power += pm[m] * (sum(pb[:low + 1]) + sum(pb[high:]))
    return power


def min_detectable_diff(n, discordant_rate, power=0.8, alpha=0.05):
    """Smallest true accuracy difference (as a fraction) that the exact McNemar test finds with the given power.
    Returns None if even a fully one-sided split (diff == discordant_rate) is not enough."""
    if mcnemar_power(n, discordant_rate, discordant_rate, alpha) < power: return None
    lo, hi = 0.0, discordant_rate
    for _ in range(30):
        mid = (lo + hi) / 2
        if mcnemar_power(n, discordant_rate, mid, alpha) >= power: hi = mid
        else: lo = mid
    return hi
