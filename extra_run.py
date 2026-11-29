#!/usr/bin/env python
"""Curvas de fidelidade por orçamento, para os explicadores (scores salvos) e para oráculos.

    python extra_run.py --shard 0/2
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Batch, Data

from gnnxai import config, data, explain, metrics
from gnnxai.models import GNN


@torch.no_grad()
def curves(model, g, order, target, budgets):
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
    return p[0] - p[1: n + 1], p[0] - p[n + 1:]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results_v2")
    ap.add_argument("--shard", default="0/1")
    a = ap.parse_args()
    torch.set_num_threads(1)
    root = Path(a.results)
    saved = json.loads((root / "config.json").read_text())["config"]
    cfg = config.Config(**{k: tuple(v) if isinstance(v, list) else v for k, v in saved.items()})
    graphs = data.splits_for(cfg, 1 / 3)[2][: cfg.n_explain]  # teste igual para todo b
    out = root / "extra"
    out.mkdir(exist_ok=True)
    i, n = map(int, a.shard.split("/"))
    for path in sorted((root / "models").glob("*.pt"))[i::n]:
        target_file = out / f"{path.stem}.csv.gz"
        if target_file.exists():
            continue
        info = json.loads(path.with_suffix(".json").read_text())
        model = GNN("GCN", cfg.hidden, cfg.layers, cfg.dropout)
        model.load_state_dict(torch.load(path, weights_only=True))
        model.eval()
        z = np.load(root / "scores" / f"{path.stem}.npz")
        off = np.concatenate([[0], np.cumsum(z["n_edges"])])
        rows = []
        for gi, g in enumerate(graphs):
            sl = slice(off[gi], off[gi + 1])
            region = g.edge_region.numpy()[::2]
            assert np.array_equal(region, z["region"][sl]), "dados não reproduzidos"
            with torch.no_grad():
                c = int(model(g.x, g.edge_index).argmax())
            rankers = []
            for name in explain.EXPLAINERS:
                for es in (cfg.explainer_seeds if name in explain.STOCHASTIC else (0,)):
                    rankers.append((name, es, z[f"{name}_{es}"][sl].astype(float)))
            for name, code in (("OracleMotif", 1), ("OracleBase", 0)):
                for es in cfg.explainer_seeds:
                    rankers.append((name, es, (region == code).astype(float)))
            for name, es, s in rankers:
                order = metrics.ranking(s, np.random.default_rng([es, gi, 5]))
                plus, minus = curves(model, g, order, c, cfg.budgets)
                row = dict(bias=info["bias"], model_seed=info["model_seed"], graph=gi,
                           explainer=name, explainer_seed=es)
                for b, p, q in zip(cfg.budgets, plus, minus):
                    row[f"plus_{int(b * 100)}"] = p
                    row[f"minus_{int(b * 100)}"] = q
                rows.append(row)
        tmp = target_file.with_name(path.stem + ".tmp.gz")
        pd.DataFrame(rows).to_csv(tmp, index=False, float_format="%.5f")
        tmp.rename(target_file)
        print(path.stem, flush=True)


if __name__ == "__main__":
    main()
