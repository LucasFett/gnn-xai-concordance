#!/usr/bin/env python
"""Calibra GNNExplainer e PGExplainer SOMENTE em b = 1/3, com dados e sementes separados.

Regra (fixada antes de rodar): escolher a configuração com a melhor soma de postos em
AUROC contra o motivo e em fidelidade (Fid+ menos Fid-), para não favorecer uma família.
"""
import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

import numpy as np
import pandas as pd
import torch

from gnnxai import config, data, explain, metrics, train

GRID = {
    "GNNExplainer": [dict(gnnex_lr=lr, gnnex_epochs=ep, gnnex_edge_size=es)
                     for lr in (0.01, 0.1) for ep in (100, 300) for es in (0.005, 0.05)],
    "PGExplainer": [dict(pg_lr=lr, pg_epochs=ep, pg_edge_size=es)
                    for lr in (0.001, 0.003, 0.01) for ep in (20,) for es in (0.001, 0.01, 0.05)],
}


def main():
    torch.set_num_threads(1)
    name = sys.argv[1]
    base = replace(config.Config(), data_seed=999)
    tr, va, te = data.splits_for(base, 1 / 3)
    rows = []
    for seed in (100, 101):
        model, _ = train.train_model("GCN", tr, va, te, base, seed)
        for p in model.parameters():
            p.requires_grad_(False)
        graphs = te[:40]
        with torch.no_grad():
            preds = [int(model(g.x, g.edge_index).argmax()) for g in graphs]
        for j, params in enumerate(GRID[name]):
            run = explain.build(name, model, tr, replace(base, **params), 0)
            for i, (g, c) in enumerate(zip(graphs, preds)):
                s = run(g, c)
                order = metrics.ranking(s, np.random.default_rng([i, 5]))
                plus, minus = metrics.fidelity(model, g, order, c, base.budgets)
                rows.append(dict(config=j, **params, seed=seed, fid=plus - minus,
                                 auroc=metrics.auroc(s, g.edge_mask_gt.numpy()[::2])))
            print(name, seed, params, flush=True)
    keys = ["config"] + list(GRID[name][0])
    t = pd.DataFrame(rows).groupby(keys, as_index=False)[["auroc", "fid"]].mean()
    t["soma_postos"] = t.auroc.rank() + t.fid.rank()
    t = t.sort_values(["soma_postos", "auroc"], ascending=False)
    Path("docs").mkdir(exist_ok=True)
    t.to_csv(f"docs/calibracao_{name}.csv", index=False)
    print(t.to_string(index=False))


if __name__ == "__main__":
    main()
