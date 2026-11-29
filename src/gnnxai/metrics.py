"""Métricas por instância. k e os orçamentos contam arestas não direcionadas."""
import numpy as np
import torch
from scipy.stats import rankdata
from torch_geometric.data import Batch, Data

METRICS = ("fid_plus", "fid_minus", "auroc", "precision_k")
HIGHER_IS_BETTER = {"fid_plus": True, "fid_minus": False, "auroc": True, "precision_k": True}


def ranking(scores, rng):
    """Índices em ordem decrescente de score, com empates desfeitos ao acaso."""
    return np.lexsort((rng.random(len(scores)), -scores))


def auroc(scores, gt):
    pos = gt.sum()
    neg = len(gt) - pos
    r = rankdata(scores)
    return float((r[gt == 1].sum() - pos * (pos + 1) / 2) / (pos * neg))


def precision_at_k(order, gt):
    k = int(gt.sum())
    return float(gt[order[:k]].mean())


@torch.no_grad()
def fidelity(model, g, order, target, budgets):
    """AUC (média trapezoidal sobre os orçamentos) de Fid+ e Fid-.

    Fid+ = p(y|G) - p(y|G sem top-k)   maior é melhor (necessidade)
    Fid- = p(y|G) - p(y|apenas top-k)  menor é melhor (suficiência)
    Arestas são removidas de fato do edge_index; os nós permanecem.
    """
    m = len(order)
    variants = [Data(x=g.x, edge_index=g.edge_index)]
    for mode in ("drop", "keep"):
        for frac in budgets:
            sel = np.zeros(m, dtype=bool)
            sel[order[: max(1, int(round(frac * m)))]] = True
            keep = torch.from_numpy(np.repeat(~sel if mode == "drop" else sel, 2))
            variants.append(Data(x=g.x, edge_index=g.edge_index[:, keep]))
    b = Batch.from_data_list(variants)
    p = torch.softmax(model(b.x, b.edge_index, b.batch), 1)[:, target].numpy()
    n = len(budgets)
    x = np.asarray(budgets)
    plus, minus = p[0] - p[1: n + 1], p[0] - p[n + 1:]
    area = lambda c: float(np.trapezoid(c, x) / (x[-1] - x[0]))
    return area(plus), area(minus)
