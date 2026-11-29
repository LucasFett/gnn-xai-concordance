#!/usr/bin/env python
"""Análises exploratórias (docs/plano_v3.md): tabelas em <results>/extra_tables.

    python extra_analyze.py --results results_v2
Precisa de scores/ (H5, A4) e de extra/ gerado por extra_run.py (H4, A2).
"""
import argparse
import glob
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, rankdata

K = ["bias", "model_seed"]
E = ["Saliency", "IntegratedGradients", "GNNExplainer", "PGExplainer"]
BUDGETS = list(range(10, 100, 10))
MIN = 15
rng = np.random.default_rng(0)


def ci(v, n_boot=5000):
    v = np.asarray(v, float)
    v = v[~np.isnan(v)]
    if len(v) < 2:
        return dict(mean=np.nan, lo=np.nan, hi=np.nan, n=len(v))
    b = v[rng.integers(len(v), size=(n_boot, len(v)))].mean(1)
    return dict(mean=v.mean(), lo=np.quantile(b, .025), hi=np.quantile(b, .975), n=len(v))


def valid_models(d, minimum=MIN):
    n = d.drop_duplicates(K + ["graph"]).groupby(K + ["usa"]).size().unstack(fill_value=0)
    n = n.reindex(columns=["base", "motivo"], fill_value=0)
    return n[(n >= minimum).all(axis=1)].index


def restrict(d, idx):
    return d.set_index(K).loc[idx].reset_index()


def tau(a, b):
    return np.nan if np.ptp(a) == 0 or np.ptp(b) == 0 else kendalltau(a, b)[0]


def h3(d):
    rows, diffs = [], []
    for subset, s in (("all", d), ("correct", d[d.certo])):
        v = valid_models(s)
        cols = ["fid_plus", "fid_minus", "auroc", "precision_k", "auroc_region_base", "top_base"]
        per = restrict(s, v).groupby(K + ["usa", "explainer"])[cols].mean()
        res = []
        for key in v:
            for u in ("motivo", "base"):
                m = per.loc[(*key, u)].loc[E]
                fid = [m.fid_plus.values, -m.fid_minus.values]
                refs = {"motif": ("auroc", "precision_k"), "base": ("auroc_region_base", "top_base")}
                t = {r: np.nanmean([tau(f, m[c].values) for f in fid for c in cc])
                     for r, cc in refs.items()}
                t["adaptive"] = t["motif" if u == "motivo" else "base"]
                res.append(dict(bias=key[0], model_seed=key[1], usa=u, **t))
        res = pd.DataFrame(res)
        for u in ("motivo", "base"):
            for r in ("motif", "base", "adaptive"):
                rows.append(dict(subset=subset, group=u, reference=r, **ci(res[res.usa == u][r])))
        w = res.set_index(K + ["usa"]).unstack("usa")
        diffs.append(dict(subset=subset, contrast="base group: adaptive - motif",
                          **ci(w[("adaptive", "base")] - w[("motif", "base")])))
        diffs.append(dict(subset=subset, contrast="adaptive reference: base - motif group",
                          **ci(w[("adaptive", "base")] - w[("adaptive", "motivo")])))
    return pd.DataFrame(rows), pd.DataFrame(diffs)


def fidelity_extra(root, meta):
    frames = []
    x = np.array(BUDGETS) / 100
    for f in sorted(glob.glob(str(root / "extra" / "b*.csv.gz"))):
        e = pd.read_csv(f)
        for kind in ("plus", "minus"):
            e[f"fid_{kind}"] = np.trapezoid(e[[f"{kind}_{b}" for b in BUDGETS]].values, x, axis=1) / (x[-1] - x[0])
        e = e.groupby(K + ["graph", "explainer"], as_index=False).mean(numeric_only=True)
        frames.append(e)
    e = pd.concat(frames)
    e["gap"] = e.fid_plus - e.fid_minus
    e["bias"] = e.bias.round(4)
    return e.merge(meta, on=K + ["graph"], validate="many_to_one")


def h4_a2(e):
    rows, diffs, curve = [], [], []
    for subset, s in (("all", e), ("correct", e[e.certo])):
        s = restrict(s, valid_models(s))
        per = s.groupby(K + ["usa", "explainer"])[["gap", "fid_plus", "fid_minus"]].mean()
        for (u, name), g in per.groupby(level=["usa", "explainer"]):
            for c in ("gap", "fid_plus", "fid_minus"):
                rows.append(dict(subset=subset, group=u, explainer=name, metric=c, **ci(g[c])))
        gap = per.gap.unstack("explainer")
        for u in ("motivo", "base"):
            g = gap.xs(u, level="usa")
            diffs.append(dict(subset=subset, group=u, contrast="OracleBase - OracleMotif",
                              **ci(g.OracleBase - g.OracleMotif)))
            for o in ("OracleMotif", "OracleBase"):
                diffs.append(dict(subset=subset, group=u, contrast=f"{o} - Random", **ci(g[o] - g.Random)))
        cols = [f"{k}_{b}" for k in ("plus", "minus") for b in BUDGETS]
        pc = s.groupby(K + ["usa", "explainer"])[cols].mean()
        for (u, name), g in pc.groupby(level=["usa", "explainer"]):
            for c in cols:
                kind, b = c.split("_")
                curve.append(dict(subset=subset, group=u, explainer=name, kind=kind, budget=int(b), **ci(g[c], 2000)))
    return pd.DataFrame(rows), pd.DataFrame(diffs), pd.DataFrame(curve)


def a5_budget_agreement(e, d):
    """Concordância fidelidade x referência usando um orçamento de cada vez (todos reportados)."""
    ref = d.groupby(K + ["graph", "explainer"], as_index=False)[["auroc", "precision_k"]].mean()
    m = e[e.explainer.isin(E)].merge(ref, on=K + ["graph", "explainer"], validate="one_to_one")
    rows = []
    for subset, s in (("all", m), ("correct", m[m.certo])):
        v = valid_models(s)
        per = restrict(s, v).groupby(K + ["usa", "explainer"]).mean(numeric_only=True)
        for b in BUDGETS:
            vals = {}
            for u in ("motivo", "base"):
                t = []
                for key in v:
                    g = per.loc[(*key, u)].loc[E]
                    fid = [g[f"plus_{b}"].values, -g[f"minus_{b}"].values]
                    t.append(np.nanmean([tau(f, g[c].values) for f in fid for c in ("auroc", "precision_k")]))
                vals[u] = np.array(t)
                rows.append(dict(subset=subset, budget=b, group=u, **ci(t)))
            rows.append(dict(subset=subset, budget=b, group="difference", **ci(vals["base"] - vals["motivo"])))
    return pd.DataFrame(rows)


def h5_a4(root, meta):
    rows, stab = [], []
    for (b, ms), g in meta.groupby(K):
        z = np.load(root / "scores" / f"b{b:.3f}_GCN_s{ms}.npz")
        off = np.concatenate([[0], np.cumsum(z["n_edges"])])
        allr = {f"{n}_{s}": z[f"{n}_{s}"] for n in ("GNNExplainer", "PGExplainer", "Random") for s in (0, 1, 2)}
        allr.update({f"{n}_0": z[f"{n}_0"] for n in ("Saliency", "IntegratedGradients")})
        region = z["region"]
        for r in g.itertuples():
            sl = slice(off[r.graph], off[r.graph + 1])
            k = int((region[sl] == 1).sum())
            tie = np.random.default_rng([r.graph, 9]).random(off[r.graph + 1] - off[r.graph])
            top = {n: set(np.lexsort((tie, -s[sl]))[:k]) for n, s in allr.items()}
            ranks = {n: rankdata(allr[f"{n}_0"][sl]) for n in E}
            jac = lambda a, c: len(top[a] & top[c]) / len(top[a] | top[c])
            for a, c in combinations(E, 2):
                rows.append((b, ms, r.graph, f"{a}|{c}", np.corrcoef(ranks[a], ranks[c])[0, 1],
                             jac(f"{a}_0", f"{c}_0")))
            for n in ("GNNExplainer", "PGExplainer", "Random"):
                stab.append((b, ms, r.graph, n, np.mean([jac(f"{n}_{i}", f"{n}_{j}")
                                                         for i, j in combinations((0, 1, 2), 2)])))
    pairs = pd.DataFrame(rows, columns=K + ["graph", "pair", "spearman", "jaccard"]).merge(meta, on=K + ["graph"])
    stab = pd.DataFrame(stab, columns=K + ["graph", "explainer", "jaccard"]).merge(meta, on=K + ["graph"])
    out, sout = [], []
    for subset in ("all", "correct"):
        s = pairs if subset == "all" else pairs[pairs.certo]
        s = restrict(s, valid_models(s))
        per = s.groupby(K + ["usa", "pair"])[["spearman", "jaccard"]].mean()
        mean = per.groupby(level=[0, 1, 2]).mean()
        for name, tab in list(per.groupby(level="pair")) + [("mean of pairs", mean)]:
            for m in ("spearman", "jaccard"):
                w = tab[m].droplevel("pair") if "pair" in tab.index.names else tab[m]
                w = w.unstack("usa")
                out.append(dict(subset=subset, pair=name, metric=m, motif=w.motivo.mean(), base=w.base.mean(),
                                **ci(w.base - w.motivo)))
        t = stab if subset == "all" else stab[stab.certo]
        t = restrict(t, valid_models(t))
        p = t.groupby(K + ["usa", "explainer"]).jaccard.mean()
        for name, tab in p.groupby(level="explainer"):
            w = tab.droplevel("explainer").unstack("usa")
            sout.append(dict(subset=subset, explainer=name, motif=w.motivo.mean(), base=w.base.mean(),
                             **ci(w.base - w.motivo)))
    return pd.DataFrame(out), pd.DataFrame(sout)


def a1(d, minimum=5):
    edges = [-1.01, -.5, -.25, -.05, .05, .25, .5, 1.01]
    d = d.assign(delta=pd.cut(d.rel_motif - d.rel_base, edges, labels=False), gap=d.fid_plus - d.fid_minus)
    n = d.drop_duplicates(K + ["graph"]).groupby(K + ["delta"]).size()
    per = d.groupby(K + ["delta", "explainer"])[["fid_plus", "fid_minus", "auroc", "precision_k", "gap"]].mean()
    keep = n[n >= minimum].index
    rows, agree = [], []
    for b in range(len(edges) - 1):
        keys = [(x, y) for x, y, z in keep if z == b]
        if len(keys) < 2:
            continue
        label = f"[{max(edges[b], -1):.2f}, {min(edges[b + 1], 1):.2f}]"
        t = []
        for key in keys:
            m = per.loc[(*key, b)].loc[E]
            fid = [m.fid_plus.values, -m.fid_minus.values]
            t.append(np.nanmean([tau(f, m[c].values) for f in fid for c in ("auroc", "precision_k")]))
        agree.append(dict(bin=b, label=label, instances=int(sum(n.loc[(*k, b)] for k in keys)), **ci(t)))
        for name in E + ["Random"]:
            for c in ("auroc", "gap"):
                rows.append(dict(bin=b, label=label, explainer=name, metric=c,
                                 **ci([per.loc[(*k, b, name)][c] for k in keys])))
    return pd.DataFrame(agree), pd.DataFrame(rows)


def a3(d):
    d = d.assign(conflict=d.base_id != d.y)
    u = d.drop_duplicates(K + ["graph"])
    counts = u.groupby(["conflict", "certo"]).agg(instances=("graph", "size"),
                                                   base_reliant=("usa", lambda s: (s == "base").mean()))
    n = u.groupby(K + ["conflict", "certo"]).size()
    per = d.groupby(K + ["conflict", "certo", "explainer"])[["auroc"]].mean().join(n.rename("n"))
    per = per[per.n >= 5]
    auc = per.groupby(level=["conflict", "certo", "explainer"]).auroc.mean().unstack("explainer")
    return counts.join(auc).reset_index()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results_v2")
    a = ap.parse_args()
    root = Path(a.results)
    out = root / "extra_tables"
    out.mkdir(exist_ok=True)
    d = pd.read_csv(root / "tables" / "instances.csv.gz")
    d["bias"] = d.bias.round(4)
    d["usa"] = np.where(d.rel_base > d.rel_motif, "base", "motivo")
    d["certo"] = d.pred == d.y
    meta = d.drop_duplicates(K + ["graph"])[K + ["graph", "usa", "certo"]]
    save = lambda t, n: t.to_csv(out / f"{n}.csv", index=False, float_format="%.4f")
    t, c = h3(d)
    save(t, "h3_reference"), save(c, "h3_contrasts")
    t, c = a1(d)
    save(t, "a1_agreement_by_reliance"), save(c, "a1_metrics_by_reliance")
    save(a3(d), "a3_strata")
    if (root / "scores").exists():
        t, c = h5_a4(root, meta)
        save(t, "h5_explainer_agreement"), save(c, "a4_seed_stability")
    if (root / "extra").exists():
        e = fidelity_extra(root, meta)
        save(a5_budget_agreement(e, d), "a5_agreement_by_budget")
        t, c, curve = h4_a2(e)
        save(t, "h4_fidelity_by_group"), save(c, "h4_contrasts"), save(curve, "a2_budget_curves")
    print("Pronto:", out)


if __name__ == "__main__":
    main()
