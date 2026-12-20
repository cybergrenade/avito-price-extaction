"""Rank exact strings using the four candidate scorers."""
import numpy as np
from scipy.special import expit
from .data import NONE


def build(z, sources):

    """Pool repeated answers within a chat and compare each one with its strongest rival."""
    index = {}
    group = np.array([index.setdefault((int(i), str(s)), len(index))
                      for i, s in zip(z["owners"], z["spans"], strict=True)], dtype=int)
    owner = np.array([i for i, _ in index], dtype=int)
    span = np.array([s for _, s in index])
    m = len(index)
    count = np.bincount(owner)[owner]

    def peak(values):
        x = np.full(m, -np.inf)
        np.maximum.at(x, group, values)
        return x
    
    probs = np.column_stack([peak(p) for p in sources])
    scores = [probs, np.log(np.clip(probs, 1e-4, 1) / np.clip(1 - probs, 1e-4, 1)),
              probs.std(axis=1), probs.mean(axis=1), probs.max(axis=1) - probs.min(axis=1)]
    start = np.flatnonzero(np.r_[True, np.diff(owner) != 0])
    ends = np.r_[start[1:], m]
    runner = np.zeros_like(probs)

    for a, b in zip(start, ends):
        if b - a > 1:
            x = probs[a:b]
            second, best = np.partition(x, -2, axis=0)[-2:]
            runner[a:b] = np.where(x == best, second, best)
    scores.extend([runner, probs - runner, (probs > runner).sum(axis=1),
                   np.log1p(count), np.log1p(np.bincount(group))])
    
    # These are numeric, context and format features only. No chat identifiers or targets.
    x = z["features"]
    cols = [0, 1, 2, 3, 4, 8, 9, 13, 14, 15, 19, 20, 25, 28, 29, 30, 35, 36, 37, 38, 39, 42, 43, 44, 45, 46, 47, 48, 50, 52]
    scores.extend(peak(x[:, i]) for i in cols)
    scores.extend(peak(z["global_x"][:, i]) for i in [0, 1, 2, 3, 7, 8, 9, 10, 11, 14, 15, 16, 22, 23, 25, 28, 29])
    features = np.column_stack(scores).astype(np.float32)

    if not np.isfinite(features).all():
        raise ValueError("Invalid stack features")
    
    return owner, span, features


def best_per_chat(n, owners, spans, prob):
    """Stable argmax per chat. If there are no candidates, always return NONE."""
    conf = np.full(n, -1.)
    result = np.full(n, NONE, dtype=object)
    np.maximum.at(conf, owners, prob)
    top = np.flatnonzero(prob == conf[owners])
    unique, first = np.unique(owners[top], return_index=True)
    result[unique] = spans[top[first]]

    return conf, result


def predict(z, sources, root, size, threshold):

    owners, spans, x = build(z, sources)
    prob = np.zeros(len(x))

    for fold in range(5):
        with np.load(root / f"fold{fold}.npz") as w:
            features = x.copy()
            features -= w["mean"]
            features /= w["scale"]
            prob += .2 * expit(features @ w["coef"] + w["bias"])

    confidence, best = best_per_chat(size, owners, spans, prob)
    
    return np.where(confidence >= threshold, best, NONE)
