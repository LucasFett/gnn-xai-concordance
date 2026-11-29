"""Concordância ENTRE MÉTRICAS: elas ordenam os explicadores do mesmo jeito?"""
from itertools import combinations

import numpy as np
from scipy.stats import kendalltau, rankdata

from .metrics import HIGHER_IS_BETTER, METRICS

FIDELITY = ("fid_plus", "fid_minus")
REFERENCE = ("auroc", "precision_k")


def kendall_w(scores):
    """scores: (m métricas, n explicadores), já orientados (maior = melhor).
    W = 12 S / (m^2 (n^3 - n) - m T), com correção de empates."""
    scores = np.asarray(scores, float)
    m, n = scores.shape
    ranks = np.array([rankdata(r) for r in scores])
    s = ((ranks.sum(0) - m * (n + 1) / 2) ** 2).sum()
    t = sum((c ** 3 - c).sum() for c in (np.unique(r, return_counts=True)[1] for r in scores))
    den = m ** 2 * (n ** 3 - n) - m * t
    return float(12 * s / den) if den > 0 else np.nan


def agreement(table):
    """table: (n explicadores, n métricas) com as médias de UM modelo."""
    sign = np.array([1 if HIGHER_IS_BETTER[m] else -1 for m in METRICS])
    t = table * sign
    out = {}
    for a, b in combinations(range(len(METRICS)), 2):
        if np.ptp(t[:, a]) == 0 or np.ptp(t[:, b]) == 0:
            tau = np.nan
        else:
            tau = float(kendalltau(t[:, a], t[:, b])[0])
        out[f"tau_{METRICS[a]}__{METRICS[b]}"] = tau
    cross = [out[f"tau_{a}__{b}"] for a in FIDELITY for b in REFERENCE]
    out["tau_fid_vs_ref"] = float(np.mean(cross))
    out["tau_within_fid"] = out["tau_fid_plus__fid_minus"]
    out["tau_within_ref"] = out["tau_auroc__precision_k"]
    out["W"] = kendall_w(t.T)
    return out


def bootstrap(cube, n_boot, seed=0):
    """cube: (sementes de modelo, instâncias, explicadores, métricas).

    Bootstrap cruzado: reamostra modelos (sementes) e instâncias.
    A estatística é a média, entre modelos, da concordância de cada modelo.
    Retorna {nome: (estimativa, ic_baixo, ic_alto)}.
    """
    rng = np.random.default_rng(seed)
    n_s, n_i = cube.shape[:2]

    def stat(tables):
        rows = [agreement(t) for t in tables]
        return {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}

    point = stat([cube[s].mean(0) for s in range(n_s)])
    boots = []
    for _ in range(n_boot):
        inst = rng.integers(n_i, size=n_i)  # os modelos compartilham as instâncias
        boots.append(stat([cube[s][inst].mean(0) for s in rng.integers(n_s, size=n_s)]))
    out = {}
    for k, v in point.items():
        vals = np.array([b[k] for b in boots])
        vals = vals[~np.isnan(vals)]
        lo, hi = np.quantile(vals, [0.025, 0.975]) if len(vals) else (np.nan, np.nan)
        out[k] = (v, float(lo), float(hi))
    return out
