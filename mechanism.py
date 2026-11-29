"""Análise confirmatória da v2: o que muda quando a predição depende da base e não do motivo.

Cada instância é classificada por intervenção (usa = "base" se trocar a base muda mais
p(classe prevista) do que trocar o motivo). A comparação é pareada dentro de cada modelo,
e o IC reamostra modelos. Entram só modelos com pelo menos MIN instâncias em cada grupo.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from gnnxai import stats
from gnnxai.explain import EXPLAINERS
from gnnxai.metrics import METRICS

MIN = 15
COLS = list(METRICS) + ["top_motif", "top_base", "top_bridge", "share_motif", "share_base",
                        "share_bridge", "auroc_region_base"]


def ci(values, n_boot, rng):
    v = np.asarray(values, float)
    v = v[~np.isnan(v)]
    if len(v) < 2:
        return np.nan, np.nan, np.nan, len(v)
    boot = v[rng.integers(len(v), size=(n_boot, len(v)))].mean(1)
    return v.mean(), *np.quantile(boot, [0.025, 0.975]), len(v)


def mechanism(df, out, n_boot):
    from analyze import md
    rng = np.random.default_rng(0)
    df = df.assign(usa=np.where(df.rel_base > df.rel_motif, "base", "motivo"))
    keys = ["bias", "model_seed"]
    counts = df.drop_duplicates(keys + ["graph"]).groupby(keys + ["usa"]).size().unstack(fill_value=0)
    counts = counts.reindex(columns=["base", "motivo"], fill_value=0)
    counts.reset_index().to_csv(out / "tables" / "mechanism_counts.csv", index=False)
    valid = counts[(counts >= MIN).all(axis=1)].index
    title = ["# Análise por mecanismo (usa a base x usa o motivo)", "",
             f"Modelos com pelo menos {MIN} instâncias em cada grupo: {len(valid)} de {len(counts)}."]
    if len(valid) < 2:
        return "\n".join(title + ["", "Modelos insuficientes para comparar os grupos."])
    sub = df.set_index(keys).loc[valid].reset_index()
    per = sub.groupby(keys + ["usa", "explainer"])[COLS].mean()

    # H2: métricas e regiões por explicador (diferença pareada base - motivo)
    diff = per.xs("base", level="usa") - per.xs("motivo", level="usa")
    rows = []
    for e in EXPLAINERS:
        for c in list(METRICS) + ["top_motif", "top_base", "top_bridge", "auroc_region_base"]:
            m, lo, hi, n = ci(diff.xs(e, level="explainer")[c], n_boot, rng)
            rows.append(dict(explainer=e, metrica=c,
                             usa_motivo=per.xs(("motivo", e), level=("usa", "explainer"))[c].mean(),
                             usa_base=per.xs(("base", e), level=("usa", "explainer"))[c].mean(),
                             diferenca=m, ic_baixo=lo, ic_alto=hi, n_modelos=n))
    by_explainer = pd.DataFrame(rows)
    by_explainer.to_csv(out / "tables" / "mechanism_by_explainer.csv", index=False)
    # H2 primária: a queda de AUROC é maior no IG do que no Saliency?
    a = diff["auroc"].unstack("explainer")
    m, lo, hi, n = ci(a["IntegratedGradients"] - a["Saliency"], n_boot, rng)
    h2 = pd.DataFrame([dict(contraste="Δauroc(IG) - Δauroc(Saliency)", valor=m,
                            ic_baixo=lo, ic_alto=hi, n_modelos=n)])
    h2.to_csv(out / "tables" / "h2_ig_vs_saliency.csv", index=False)

    # H1: concordância entre métricas em cada grupo, pareada por modelo
    rows = []
    for with_random in (False, True):
        names = [e for e in EXPLAINERS if with_random or e != "Random"]
        res = {}
        for (b, s, u), d in per.groupby(level=[0, 1, 2]):
            table = d.droplevel([0, 1, 2]).loc[names, list(METRICS)].to_numpy()
            res[(b, s, u)] = stats.agreement(table)
        res = pd.DataFrame(res).T
        for k in ("tau_fid_vs_ref", "tau_within_fid", "tau_within_ref", "W"):
            g0, g1 = res.xs("motivo", level=2)[k], res.xs("base", level=2)[k]
            m, lo, hi, n = ci(g1 - g0, n_boot, rng)
            rows.append(dict(com_aleatorio=with_random, estatistica=k, usa_motivo=g0.mean(),
                             usa_base=g1.mean(), diferenca=m, ic_baixo=lo, ic_alto=hi, n_modelos=n))
    h1 = pd.DataFrame(rows)
    h1.to_csv(out / "tables" / "h1_concordancia_por_mecanismo.csv", index=False)

    # Figura: AUROC e fração do top-k por região
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.8))
    x = np.arange(len(EXPLAINERS))
    for ax, col, label in zip(axes, ["auroc", "top_motif", "top_base"],
                              ["AUROC contra o motivo", "top-k no motivo", "top-k na base"]):
        for off, u in ((-0.2, "motivo"), (0.2, "base")):
            vals = [per.xs((u, e), level=("usa", "explainer"))[col] for e in EXPLAINERS]
            stats_ = [ci(v, n_boot, rng) for v in vals]
            mean = np.array([s[0] for s in stats_])
            err = np.abs(np.array([[s[1], s[2]] for s in stats_]).T - mean)
            ax.bar(x + off, mean, 0.4, yerr=err, capsize=3, label=f"usa {u}")
        ax.set_xticks(x, EXPLAINERS, rotation=30, ha="right")
        ax.set_title(label)
    axes[0].axhline(0.5, color="gray", lw=0.8)
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(out / "figures" / "fig6_mecanismo.png", dpi=200)
    plt.close(fig)
    return "\n".join(title + ["", "## H1: concordância entre métricas", md(h1), "",
                              "## H2: IG x Saliency", md(h2), "",
                              "## Por explicador", md(by_explainer)])
