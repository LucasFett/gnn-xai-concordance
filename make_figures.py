#!/usr/bin/env python
"""Figuras do artigo (em inglês) em <results>/figures_paper, PNG 300 dpi e PDF.

    python make_figures.py   (depois de analyze.py e extra_analyze.py)
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from extra_analyze import ci, valid_models

R, S = Path("results_v2"), Path("results_v2_maskdeg")
OUT = R / "figures_paper"
MOTIF, BASE, GRAY, VIOLET = "#257de0", "#f47230", "#8a8a8a", "#6a4ce2"
GROUPS = (("motivo", "Motif-reliant", MOTIF, "o", -0.16), ("base", "Base-reliant", BASE, "s", 0.16))
NAME = {"Saliency": "Saliency", "IntegratedGradients": "Integrated\nGradients", "GNNExplainer": "GNN-\nExplainer",
        "PGExplainer": "PG-\nExplainer", "Random": "Random", "OracleMotif": "Oracle:\nmotif",
        "OracleBase": "Oracle:\nbase"}
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": .6,
                     "axes.axisbelow": True, "legend.frameon": False, "pdf.fonttype": 42})


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def err(d):
    return np.abs(np.array([d.lo - d["mean"], d.hi - d["mean"]]))


def points(ax, x, d, color, marker, label=None, line=False, **kw):
    ax.errorbar(x, d["mean"], yerr=err(d), color=color, marker=marker, ms=6, lw=2 if line else 0,
                elinewidth=1.2, capsize=2.5, ls=kw.pop("ls", "-") if line else "none", label=label, **kw)


def fig_shortcut():
    m = pd.DataFrame([json.loads(p.read_text()) for p in sorted((R / "models").glob("*.json"))])
    g = m.groupby("bias")[["test_acc", "base_follow"]]
    mean, sem = g.mean(), g.std() / np.sqrt(g.size().values[:, None])
    fig, ax = plt.subplots(figsize=(4.6, 3))
    x = np.arange(len(mean))
    for col, label, c, mk in (("test_acc", "Accuracy on unbiased test set", MOTIF, "o"),
                              ("base_follow", "Predicts base class on conflicting graphs", BASE, "s")):
        ax.errorbar(x, mean[col], yerr=1.96 * sem[col], color=c, marker=mk, lw=2, capsize=2.5, label=label)
    ax.set_xticks(x, ["1/3" if b < .5 else f"{b:.2f}" for b in mean.index])
    ax.set_xlabel("Training bias b")
    ax.set_ylabel("Fraction")
    ax.set_ylim(-.03, 1.05)
    ax.legend(loc="upper center", bbox_to_anchor=(.5, 1.2))
    save(fig, "fig1_shortcut")


def fig_groups():
    h4 = pd.read_csv(R / "extra_tables" / "h4_fidelity_by_group.csv")
    d = pd.read_csv(R / "tables" / "instances.csv.gz")
    d["usa"] = np.where(d.rel_base > d.rel_motif, "base", "motivo")
    keys = ["bias", "model_seed"]
    valid = valid_models(d)  # os mesmos 30 modelos das comparações pareadas
    per = d.set_index(keys).loc[valid].reset_index().groupby(keys + ["usa", "explainer"]).auroc.mean()
    fig, axes = plt.subplots(2, 1, figsize=(6.5, 5.4), gridspec_kw=dict(hspace=.6))
    names = ["Saliency", "IntegratedGradients", "GNNExplainer", "PGExplainer", "Random"]
    ax = axes[0]
    for u, label, c, mk, off in GROUPS:
        t = pd.DataFrame([ci(per.xs((u, n), level=("usa", "explainer"))) for n in names])
        points(ax, np.arange(len(names)) + off, t, c, mk, label)
        for i, v in enumerate(t["mean"]):
            ax.text(i + off + (.07 if off > 0 else -.07), v, f"{v:.2f}", va="center",
                    ha="left" if off > 0 else "right", fontsize=7.5)
    ax.axhline(.5, color=GRAY, lw=1, ls="--")
    ax.set_xticks(range(len(names)), [NAME[n] for n in names])
    ax.set_ylim(0, 1)
    ax.set_xlim(-.65, len(names) - .35)
    ax.set_ylabel("AUROC against motif edges")
    ax.set_title("(a) Reference metric", loc="left")
    ax.legend(loc="upper right", ncol=2, bbox_to_anchor=(1, 1.2))
    ax = axes[1]
    names = names[:4] + ["Random", "OracleMotif", "OracleBase"]
    for u, label, c, mk, off in GROUPS:
        d = h4[(h4.subset == "all") & (h4.group == u) & (h4.metric == "gap")].set_index("explainer").loc[names]
        points(ax, np.arange(len(names)) + off, d, c, mk)
    ax.axhline(0, color=GRAY, lw=1)
    ax.axvline(4.5, color="#bbbbbb", lw=.8)
    ax.set_xticks(range(len(names)), [NAME[n] for n in names])
    ax.set_ylabel("Fid+ minus Fid−")
    ax.set_title("(b) Fidelity, including oracle explanations", loc="left")
    save(fig, "fig4_reference_vs_fidelity")


def fig_dose():
    fig, ax = plt.subplots(figsize=(5.8, 3.2))
    for root, label, c, mk, off, ls in ((R, "Masks on messages (main)", VIOLET, "o", -.07, "-"),
                                        (S, "Masks also on degree (sensitivity)", GRAY, "D", .07, "--")):
        d = pd.read_csv(root / "extra_tables" / "a1_agreement_by_reliance.csv")
        points(ax, d.bin + off, d, c, mk, label, line=True, ls=ls)
    labels = ["−1 to\n−.50", "−.50 to\n−.25", "−.25 to\n−.05", "−.05 to\n.05", ".05 to\n.25", ".25 to\n.50", ".50 to\n1"]
    ax.set_xticks(d.bin, [labels[i] for i in d.bin])
    ax.axhline(0, color="#555555", lw=.8)
    ax.set_xlabel("Motif reliance minus base reliance (change in predicted-class probability)")
    ax.set_ylabel("Fidelity vs reference agreement (mean τ)")
    ax.legend(loc="upper left")
    save(fig, "fig2_dose_response")


def fig_curves():
    c = pd.read_csv(R / "extra_tables" / "a2_budget_curves.csv")
    c = c[(c.subset == "all") & (c.kind == "plus")]
    names = ["Saliency", "IntegratedGradients", "GNNExplainer", "PGExplainer", "OracleMotif", "OracleBase"]
    fig, axes = plt.subplots(2, 3, figsize=(7, 4.4), sharex=True, sharey=True)
    for ax, n in zip(axes.flat, names):
        for u, label, col, mk, _ in GROUPS:
            d = c[(c.group == u) & (c.explainer == n)]
            ax.plot(d.budget, d["mean"], color=col, marker=mk, ms=3.5, lw=2, label=label)
            ax.fill_between(d.budget, d.lo, d.hi, color=col, alpha=.15, lw=0)
            r = c[(c.group == u) & (c.explainer == "Random")]
            ax.plot(r.budget, r["mean"], color=col, lw=1.2, ls=":", label=f"Random ({label.lower()})")
        ax.set_title(NAME[n].replace("-\n", "").replace("\n", " "), fontsize=9)
        ax.set_xticks([10, 30, 50, 70, 90])
    fig.supxlabel("Edges removed, highest ranked first (%)", fontsize=9)
    fig.supylabel("Fid+ (drop in predicted-class probability)", fontsize=9)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=4, bbox_to_anchor=(.5, 1.04), fontsize=8)
    fig.tight_layout()
    save(fig, "fig5_fidelity_curves")


def fig_budget():
    a = pd.read_csv(R / "extra_tables" / "a5_agreement_by_budget.csv")
    fig, axes = plt.subplots(1, 2, figsize=(7, 2.9), sharey=True)
    for ax, subset, title in ((axes[0], "all", "(a) All instances (30 models)"),
                              (axes[1], "correct", "(b) Correct predictions only (14 models)")):
        for u, label, c, mk, off in GROUPS:
            d = a[(a.subset == subset) & (a.group == u)]
            points(ax, d.budget + off * 8, d, c, mk, label, line=True)
        ax.axhline(0, color="#555555", lw=.8)
        ax.set_title(title, loc="left", fontsize=9)
        ax.set_xlabel("Fidelity budget (% of edges)")
        ax.set_xticks(range(10, 100, 20))
    axes[0].set_ylabel("Fidelity vs reference agreement (τ)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=2, bbox_to_anchor=(.5, 1.07))
    fig.tight_layout()
    save(fig, "fig3_agreement_by_budget")


def fig_explainers():
    h = pd.read_csv(R / "extra_tables" / "h5_explainer_agreement.csv")
    h = h[(h.metric == "jaccard")]
    short = {"Saliency": "Saliency", "IntegratedGradients": "IG", "GNNExplainer": "GNNExpl.", "PGExplainer": "PGExpl."}
    order = ["Saliency|IntegratedGradients", "Saliency|GNNExplainer", "Saliency|PGExplainer",
             "IntegratedGradients|GNNExplainer", "IntegratedGradients|PGExplainer",
             "GNNExplainer|PGExplainer", "mean of pairs"]
    labels = [" – ".join(short[x] for x in p.split("|")) if "|" in p else "Mean of all pairs" for p in order]
    fig, axes = plt.subplots(1, 2, figsize=(7, 3.1), sharey=True, sharex=True)
    y = np.arange(len(order))[::-1]
    for ax, subset, title in ((axes[0], "all", "(a) All instances"), (axes[1], "correct", "(b) Correct only")):
        d = h[h.subset == subset].set_index("pair").loc[order]
        ax.hlines(y, d.base, d.motif, color="#bbbbbb", lw=1.5, zorder=1)
        ax.scatter(d.motif, y, color=MOTIF, s=36, label="Motif-reliant", zorder=2)
        ax.scatter(d.base, y, color=BASE, marker="s", s=36, label="Base-reliant", zorder=2)
        ax.set_title(title, loc="left", fontsize=9)
        ax.set_xlabel("Top-k edge overlap (Jaccard)")
    axes[0].set_yticks(y, labels)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=2, bbox_to_anchor=(.6, 1.07))
    fig.tight_layout()
    save(fig, "fig6_explainer_agreement")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    for f in (fig_shortcut, fig_groups, fig_dose, fig_curves, fig_budget, fig_explainers):
        f()
    print("Pronto:", OUT)
