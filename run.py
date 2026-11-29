#!/usr/bin/env python
"""Treina, explica e mede. Um CSV por modelo, retomável.

    python run.py                      # experimento completo
    python run.py --quick --out /tmp/q # teste rápido
    python run.py --shard 0/4          # divide os modelos entre processos ou pessoas
"""
import argparse
import itertools
import json
import os
import platform
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

import numpy as np
import pandas as pd
import torch
import torch_geometric

from gnnxai import config, data, explain, metrics, train


def run_model(cfg, bias, arch, seed, out):
    tag = f"b{bias:.3f}_{arch}_s{seed}"
    target = out / "per_model" / f"{tag}.csv"
    if target.exists():
        return
    t0 = time.time()
    tr, va, te = data.splits_for(cfg, bias)
    model, info = train.train_model(arch, tr, va, te, cfg, seed)
    t_train = time.time() - t0
    for p in model.parameters():
        p.requires_grad_(False)
    graphs = te[: cfg.n_explain]  # as mesmas instâncias para todos os modelos
    with torch.no_grad():
        preds = [int(model(g.x, g.edge_index).argmax()) for g in graphs]
    # Intervenções: os mesmos contrafactuais para todos os modelos.
    rely = []
    for i, (g, c) in enumerate(zip(graphs, preds)):
        swaps = {w: data.counterfactuals(g, w, cfg.n_swaps, [cfg.data_seed, i, j])
                 for j, w in enumerate(("base", "motif"))}
        rely.append(dict(base_id=int(g.base_id), **metrics.reliance(model, g, c, swaps)))
    rows, saved = [], {}
    for name in explain.EXPLAINERS:
        for es in (cfg.explainer_seeds if name in explain.STOCHASTIC else (0,)):
            run = explain.build(name, model, tr, cfg, es)
            for i, (g, c) in enumerate(zip(graphs, preds)):
                start = time.perf_counter()
                scores = run(g, c)
                elapsed = time.perf_counter() - start
                if not np.isfinite(scores).all():
                    raise RuntimeError(f"máscara inválida: {tag} {name}")
                rng = np.random.default_rng([es, i, 5])
                order = metrics.ranking(scores, rng)
                gt = g.edge_mask_gt.numpy()[::2]
                saved.setdefault(f"{name}_{es}", []).append(scores.astype(np.float32))
                region = g.edge_region.numpy()[::2]
                plus, minus = metrics.fidelity(model, g, order, c, cfg.budgets)
                rows.append(dict(
                    bias=bias, arch=arch, model_seed=seed, explainer=name, explainer_seed=es,
                    graph=i, y=int(g.y), pred=c, fid_plus=plus, fid_minus=minus,
                    auroc=metrics.auroc(scores, gt), precision_k=metrics.precision_at_k(order, gt),
                    constant_mask=int(np.ptp(scores) < 1e-8), time_s=elapsed,
                    **rely[i], **metrics.regions(scores, order, region)))
    target.parent.mkdir(parents=True, exist_ok=True)
    (out / "models").mkdir(exist_ok=True)
    torch.save(model.state_dict(), out / "models" / f"{tag}.pt")
    (out / "models" / f"{tag}.json").write_text(json.dumps(
        dict(bias=bias, arch=arch, model_seed=seed, **info)))
    # Scores brutos (concatenados na ordem dos grafos), para análises futuras.
    (out / "scores").mkdir(exist_ok=True)
    np.savez_compressed(out / "scores" / f"{tag}.npz",
                        n_edges=np.array([g.num_edges // 2 for g in graphs]),
                        region=np.concatenate([g.edge_region.numpy()[::2] for g in graphs]),
                        **{k: np.concatenate(v) for k, v in saved.items()})
    tmp = target.with_suffix(".tmp")
    pd.DataFrame(rows).to_csv(tmp, index=False)
    tmp.rename(target)
    print(f"{tag}: val={info['val_acc']:.3f} teste={info['test_acc']:.3f} "
          f"segue_base={info['base_follow']:.3f} treino={t_train:.0f}s "
          f"total={time.time() - t0:.0f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", default="results_v2")
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--mask-degree", action="store_true", help="análise de sensibilidade")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    cfg = config.quick() if a.quick else config.Config()
    cfg.mask_degree = a.mask_degree
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    meta = dict(config=cfg.to_dict(), python=platform.python_version(), torch=torch.__version__,
                torch_geometric=torch_geometric.__version__)
    path = out / "config.json"
    if path.exists() and json.loads(path.read_text())["config"] != json.loads(json.dumps(meta["config"])):
        sys.exit(f"{out} foi gerado com outra configuração. Use outro --out.")
    if not path.exists():  # escrita atômica: outro processo nunca lê um arquivo pela metade
        part = out / f"config.{os.getpid()}.tmp"
        part.write_text(json.dumps(meta, indent=2))
        os.replace(part, path)
    i, n = map(int, a.shard.split("/"))
    jobs = list(itertools.product(cfg.model_seeds, cfg.biases, cfg.archs))
    for seed, bias, arch in jobs[i::n]:
        run_model(cfg, bias, arch, seed, out)


if __name__ == "__main__":
    main()
