"""Small statistics helpers (no numpy): the mean with a bootstrap confidence interval, and Cohen's kappa."""
import random


def mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def bootstrap_ci(values: list[float], n: int = 1000, alpha: float = 0.05, seed: int = 7) -> tuple[float, float] | None:
    """Percentile bootstrap of the mean. With a few items the interval is wide: that is the honest answer."""
    if not values:
        return None
    if len(set(values)) == 1:
        return (values[0], values[0])
    rng = random.Random(seed)
    k = len(values)
    means = sorted(sum(rng.choice(values) for _ in range(k)) / k for _ in range(n))
    return (means[int(alpha / 2 * n)], means[min(n - 1, int((1 - alpha / 2) * n))])


def percentile(values: list[float], p: float) -> float | None:
    if not values:
        return None
    s = sorted(values)
    return s[min(len(s) - 1, max(0, round(p / 100 * (len(s) - 1))))]


def cohen_kappa(a: list[int], b: list[int]) -> float | None:
    """Agreement between two raters beyond chance (1 = perfect, 0 = chance)."""
    if not a or len(a) != len(b):
        return None
    n = len(a)
    labels = sorted(set(a) | set(b))
    po = sum(x == y for x, y in zip(a, b)) / n
    pe = sum((a.count(l) / n) * (b.count(l) / n) for l in labels)
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)
