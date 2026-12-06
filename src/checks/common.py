"""Shared helpers for the check scripts (own code path, independent of 06_statistics.py)."""
import sys
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

results = []


def check(name, ok, detail=""):
    results.append(bool(ok))
    print(f"{'PASS' if ok else 'FAIL'}  {name}{': ' + detail if detail else ''}")


def close(name, expected, saved, tol=1e-9):
    e, s = np.asarray(expected, float), np.asarray(saved, float)
    ok = e.shape == s.shape and np.allclose(e, s, atol=tol, equal_nan=True)
    diff = np.nanmax(np.abs(e - s)) if e.shape == s.shape and e.size else np.nan
    check(name, ok, f"max abs diff {diff:.2e}" if e.shape == s.shape else f"shapes {e.shape} vs {s.shape}")


def corrected_t(d, ratio):
    """Corrected repeated k-fold t-test written out from the formula: returns mean, lo, hi, t, p."""
    d = np.asarray(d, float)
    k = len(d)
    se = np.sqrt(np.var(d, ddof=1) * (1 / k + ratio))
    t = d.mean() / se
    q = stats.t.ppf(0.975, k - 1)
    return d.mean(), d.mean() - q * se, d.mean() + q * se, t, 2 * stats.t.sf(abs(t), k - 1)


def holm_loop(p):
    """Holm step-down, written as an explicit loop (not the vectorised version of 06)."""
    p = list(p)
    order = sorted(range(len(p)), key=lambda i: p[i])
    adj, running = [0.0] * len(p), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(p) - rank) * p[i]))
        adj[i] = running
    return adj


def quantile_bins(y_true, y_prob, n_bins=10):
    """Mean predicted and observed share per quantile bin, same edges as sklearn (side='left')."""
    y_true, y_prob = np.asarray(y_true), np.asarray(y_prob)
    edges = np.percentile(y_prob, np.linspace(0, 100, n_bins + 1))
    b = np.searchsorted(edges[1:-1], y_prob, side="left")
    out = []
    for k in np.unique(b):
        out.append((y_prob[b == k].mean(), y_true[b == k].mean()))
    return out


def finish():
    print(f"\n{sum(results)}/{len(results)} PASS")
    sys.exit(0 if all(results) else 1)
