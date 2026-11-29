"""Cinco explicadores via torch_geometric.explain, todos com máscara de ARESTAS."""
import copy

import numpy as np
import torch
from torch_geometric.explain import CaptumExplainer, Explainer, GNNExplainer, PGExplainer
from torch_geometric.seed import seed_everything

EXPLAINERS = ("GNNExplainer", "PGExplainer", "IntegratedGradients", "Saliency", "Random")
STOCHASTIC = ("GNNExplainer", "PGExplainer", "Random")
MODEL_CONFIG = dict(mode="multiclass_classification", task_level="graph", return_type="raw")


def undirected(mask):
    """Um score por aresta não direcionada (média das duas direções)."""
    return mask.reshape(-1, 2).mean(1)


def _predicted(model, g):
    with torch.no_grad():
        return int(model(g.x, g.edge_index).argmax())


def build(name, model, train, cfg, seed):
    """Retorna uma função graph -> scores por aresta não direcionada (np.ndarray)."""
    if name == "Random":
        rng = np.random.default_rng([seed, 77])
        return lambda g, c: rng.random(g.num_edges // 2)
    # Cópia limpa: o PyG deixa resíduos de máscara no modelo, o que quebra o Captum.
    model = copy.deepcopy(model)
    model.degree.mask_degree = cfg.mask_degree
    seed_everything(seed)
    kwargs = dict(model=model, edge_mask_type="object", model_config=MODEL_CONFIG)
    if name == "PGExplainer":
        algo = PGExplainer(epochs=cfg.pg_epochs, lr=cfg.pg_lr, edge_size=cfg.pg_edge_size)
        ex = Explainer(algorithm=algo, explanation_type="phenomenon", **kwargs)
        sub = train[: cfg.pg_train_graphs]
        targets = [torch.tensor([_predicted(model, g)]) for g in sub]
        for epoch in range(cfg.pg_epochs):
            for g, t in zip(sub, targets):
                algo.train(epoch, model, g.x, g.edge_index, target=t)
    else:
        if name == "GNNExplainer":
            algo = GNNExplainer(epochs=cfg.gnnex_epochs, lr=cfg.gnnex_lr,
                                edge_size=cfg.gnnex_edge_size)
        elif name == "IntegratedGradients":
            algo = CaptumExplainer("IntegratedGradients", n_steps=cfg.ig_steps,
                                   internal_batch_size=1)
        else:
            algo = CaptumExplainer("Saliency")
        ex = Explainer(algorithm=algo, explanation_type="model", **kwargs)

    def run(g, predicted_class):
        if name == "PGExplainer":
            # Usa os logits: o sigmoid do PyG satura em float32 e empata todas as arestas.
            # O ranking é o mesmo (sigmoid é monotônico), sem perder resolução.
            with torch.no_grad():
                emb = algo._get_embeddings(model, g.x, g.edge_index)
                mask = algo.mlp(algo._get_inputs(emb, g.edge_index)).view(-1)
        else:
            mask = ex(g.x, g.edge_index).edge_mask.detach()
        return undirected(mask).numpy().astype(float)

    return run
