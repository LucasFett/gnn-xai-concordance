#!/usr/bin/env python
"""Consolida results/per_model/*.csv em tabelas, figuras e RESULTS.md.

    python analyze.py [--out results_v2]
"""
import argparse
import json
import sys
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from gnnxai import stats
from gnnxai.explain import EXPLAINERS
from gnnxai.metrics import METRICS

PRIMARY = ["tau_fid_vs_ref", "tau_within_fid", "tau_within_ref", "W"]


def cube_of(df, explainers):
    """(modelos, instâncias, explicadores, métricas), já com média das sementes do explicador."""
    keys = ["bias", "arch", "model_seed", "graph", "explainer"]
    g = df[df.explainer.isin(explainers)].groupby(keys)[list(METRICS)].mean()
    models = []
    for _, d in g.groupby(level=["bias", "arch", "model_seed"]):
        d = d.droplevel(["bias", "arch", "model_seed"])
        models.append(np.stack([d.xs(e, level="explainer").sort_index().to_numpy()
                                for e in explainers], axis=1))
    return np.stack(models)


def cell(job):
    scope, bias, arch, with_random, cube, n_boot = job
    res = stats.bootstrap(cube, n_boot)
    return [dict(scope=scope, bias=bias, arch=arch, with_random=with_random, stat=k,
                 value=v, ci_low=lo, ci_high=hi, n_models=len(cube))
            for k, (v, lo, hi) in res.items()]


def md(df):
    head = "| " + " | ".join(map(str, df.columns)) + " |\n|" + "---|" * len(df.columns)
    fmt = lambda v: f"{v:.3f}" if isinstance(v, float) else str(v)
    return head + "\n" + "\n".join(
        "| " + " | ".join(fmt(v) for v in r) + " |" for r in df.itertuples(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results_v2")
    out = Path(ap.parse_args().out)
    cfg = json.loads((out / "config.json").read_text())["config"]
    expected = len(cfg["biases"]) * len(cfg["archs"]) * len(cfg["model_seeds"])
    files = sorted((out / "per_model").glob("*.csv"))
    if len(files) != expected:
        sys.exit(f"Incompleto: {len(files)} de {expected} modelos. Rode run.py até o fim.")
    df = pd.concat(map(pd.read_csv, files), ignore_index=True)
    tables, figs = out / "tables", out / "figures"
    tables.mkdir(exist_ok=True)
    figs.mkdir(exist_ok=True)
    (tables / "instances.csv.gz").unlink(missing_ok=True)
    df.to_csv(tables / "instances.csv.gz", index=False)

    models = pd.DataFrame([json.loads(p.read_text()) for p in sorted((out / "models").glob("*.json"))])
    models.to_csv(tables / "models.csv", index=False)
    shortcut = models.groupby(["bias", "arch"], as_index=False)[
        ["val_acc", "test_acc", "gap", "base_follow"]].mean()
    shortcut.to_csv(tables / "shortcut.csv", index=False)

    per_model = df.groupby(["bias", "arch", "model_seed", "explainer"], as_index=False)[
        list(METRICS)].mean()
    quality = per_model.groupby(["bias", "explainer"], as_index=False)[list(METRICS)].mean()
    quality.to_csv(tables / "explainer_metrics.csv", index=False)

    sanity = df.groupby("explainer", as_index=False)[["auroc", "constant_mask", "time_s"]].mean()
    sanity.to_csv(tables / "sanity.csv", index=False)

    # Variação: entre sementes do modelo x entre sementes do explicador
    es = df.groupby(["bias", "arch", "explainer", "model_seed", "explainer_seed"])[list(METRICS)].mean()
    between_ex = es.groupby(level=[0, 1, 2, 3]).std().groupby(level="explainer").mean()
    between_model = (es.groupby(level=[0, 1, 2, 3]).mean()
                     .groupby(level=[0, 1, 2]).std().groupby(level="explainer").mean())
    variance = pd.concat({"sd_semente_explicador": between_ex,
                          "sd_semente_modelo": between_model}, names=["fonte"]).reset_index()
    variance.to_csv(tables / "seed_variance.csv", index=False)

    jobs = []
    groups = [("global", "all", "all", df)]
    groups += [("bias", b, "all", d) for b, d in df.groupby("bias")]
    groups += [("arch", "all", a, d) for a, d in df.groupby("arch")]
    groups += [("bias_arch", b, a, d) for (b, a), d in df.groupby(["bias", "arch"])]
    for with_random in (True, False):
        ex = [e for e in EXPLAINERS if with_random or e != "Random"]
        jobs += [(s, b, a, with_random, cube_of(d, ex), cfg["n_boot"]) for s, b, a, d in groups]
    with Pool(2) as pool:
        agreement = pd.DataFrame([r for rows in pool.map(cell, jobs, 1) for r in rows])
    agreement.to_csv(tables / "agreement.csv", index=False)

    # Hipótese: concordância fidelidade x referência cai quando o modelo usa o atalho?
    rows = []
    for with_random in (True, False):
        for (b, a, s), d in per_model.groupby(["bias", "arch", "model_seed"]):
            if not with_random:
                d = d[d.explainer != "Random"]
            r = stats.agreement(d.set_index("explainer")[list(METRICS)].to_numpy())
            m = models[np.isclose(models.bias, b) & (models.arch == a) & (models.model_seed == s)].iloc[0]
            rows.append(dict(bias=b, arch=a, model_seed=s, with_random=with_random,
                             base_follow=m.base_follow, gap=m.gap, **r))
    link = pd.DataFrame(rows)
    link.to_csv(tables / "agreement_per_model.csv", index=False)
    corr = []
    for wr, d in link.groupby("with_random"):
        for x in ("base_follow", "gap"):
            for y in PRIMARY:
                v = d.dropna(subset=[y])
                rho, p = spearmanr(v[x], v[y])
                # dentro de cada b, para separar o efeito do atalho do efeito do dataset de treino
                inner = [spearmanr(g[x], g[y])[0] for _, g in v.groupby("bias") if g[x].nunique() > 1]
                corr.append(dict(with_random=wr, x=x, y=y, spearman=rho, p_nominal=p, n=len(v),
                                 spearman_medio_dentro_de_b=np.mean(inner) if inner else np.nan,
                                 n_b_com_variacao=len(inner)))
    corr = pd.DataFrame(corr)
    corr.to_csv(tables / "shortcut_vs_agreement.csv", index=False)

    # Figuras
    def save(fig, name):
        fig.tight_layout()
        fig.savefig(figs / name, dpi=200)
        plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5))
    for ax, col, label in zip(axes, ["test_acc", "base_follow"],
                              ["Acurácia no teste sem viés", "Segue a base quando base ≠ classe"]):
        for a, d in shortcut.groupby("arch"):
            ax.plot(d.bias, d[col], marker="o", label=a)
        ax.set(xlabel="viés b", ylabel=label, ylim=(-0.03, 1.03))
    axes[0].legend()
    save(fig, "fig1_atalho.png")

    for wr, suffix in [(False, "sem_aleatorio"), (True, "com_aleatorio")]:
        fig, axes = plt.subplots(1, 4, figsize=(15, 3.5), sharey=True)
        for ax, s in zip(axes, PRIMARY):
            d0 = agreement[(agreement.scope == "bias_arch") & (agreement.with_random == wr)
                           & (agreement.stat == s)]
            for i, (a, d) in enumerate(d0.groupby("arch")):
                x = d.bias.astype(float) + (i - 1) * 0.008
                ax.errorbar(x, d.value, yerr=np.abs(d[["ci_low", "ci_high"]].to_numpy().T
                            - d.value.to_numpy()), marker="o", capsize=3, label=a)
            ax.set(title=s, xlabel="viés b")
            ax.axhline(0, color="gray", lw=0.7)
        axes[0].legend()
        save(fig, f"fig2_concordancia_{suffix}.png")

        biases = sorted(df.bias.unique())
        fig, axes = plt.subplots(1, len(biases), figsize=(4 * len(biases), 4))
        for ax, b in zip(axes, biases):
            mat = np.eye(len(METRICS))
            d = agreement[(agreement.scope == "bias") & (agreement.with_random == wr)]
            d = d[d.bias.astype(str) == str(b)].set_index("stat").value
            for i, m1 in enumerate(METRICS):
                for j in range(i + 1, len(METRICS)):
                    mat[i, j] = mat[j, i] = d[f"tau_{m1}__{METRICS[j]}"]
            im = ax.imshow(mat, vmin=-1, vmax=1, cmap="coolwarm")
            for (i, j), v in np.ndenumerate(mat):
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=9)
            ax.set_xticks(range(4), METRICS, rotation=45, ha="right")
            ax.set_yticks(range(4), METRICS)
            ax.set_title(f"τ entre métricas, b = {b:.2f}")
        fig.colorbar(im, ax=axes, shrink=0.8)
        fig.savefig(figs / f"fig3_tau_metricas_{suffix}.png", dpi=200, bbox_inches="tight")
        plt.close(fig)

    fig, axes = plt.subplots(1, 4, figsize=(15, 3.5))
    for ax, m in zip(axes, METRICS):
        for e in EXPLAINERS:
            d = quality[quality.explainer == e]
            ax.plot(d.bias, d[m], marker="o", label=e, ls="--" if e == "Random" else "-")
        ax.set(title=m + (" (menor é melhor)" if m == "fid_minus" else ""), xlabel="viés b")
    axes[-1].legend(fontsize=7)
    save(fig, "fig4_metricas_por_explicador.png")

    fig, ax = plt.subplots(figsize=(5, 4))
    for a, d in link[~link.with_random].groupby("arch"):
        ax.scatter(d.base_follow, d.tau_fid_vs_ref, label=a)
    ax.set(xlabel="uso do atalho (segue a base)", ylabel="τ fidelidade x referência")
    ax.legend()
    save(fig, "fig5_atalho_vs_concordancia.png")

    a = agreement[agreement.stat.isin(PRIMARY) & agreement.scope.isin(["global", "bias", "arch"])].copy()
    a["IC95"] = [f"[{l:.2f}, {h:.2f}]" for l, h in zip(a.ci_low, a.ci_high)]
    a = a[["scope", "bias", "arch", "with_random", "stat", "value", "IC95"]]
    a["bias"] = [x if x == "all" else f"{float(x):.3f}" for x in a.bias]
    report = ["# Resultados (gerado por analyze.py)", "",
              f"{len(files)} modelos, {df.graph.nunique()} instâncias por modelo.", "",
              "## Atalho", md(shortcut), "", "## Concordância entre métricas", md(a), "",
              "## Atalho x concordância (por modelo)", md(corr), "",
              "## Métricas por explicador", md(quality), "", "## Sanidade", md(sanity), "",
              "## Desvio padrão por fonte de semente", md(variance)]
    (out / "RESULTS.md").write_text("\n".join(report), encoding="utf-8")
    from mechanism import mechanism
    report += ["", mechanism(df, out, cfg["n_boot"])]
    (out / "RESULTS.md").write_text("\n".join(report), encoding="utf-8")
    print(f"Pronto: {out / 'RESULTS.md'}")


if __name__ == "__main__":
    main()
