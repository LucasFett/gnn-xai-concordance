import copy

import torch
import torch.nn.functional as F
from torch_geometric.loader import DataLoader
from torch_geometric.seed import seed_everything

from .models import GNN


@torch.no_grad()
def predict(model, graphs):
    model.eval()
    return torch.cat([model(b.x, b.edge_index, b.batch) for b in DataLoader(graphs, 256)])


def accuracy_loss(model, graphs):
    logits = predict(model, graphs)
    y = torch.cat([g.y for g in graphs])
    return float((logits.argmax(1) == y).float().mean()), float(F.cross_entropy(logits, y))


def train_model(arch, train, val, test, cfg, seed):
    """Seleciona o melhor modelo pela validação (mesmo viés do treino).

    Retorna o modelo e dois indicadores de uso do atalho no teste sem viés:
    gap = acc_val - acc_teste
    base_follow = fração dos grafos com base != classe em que o modelo prevê a base
    """
    seed_everything(seed)
    model = GNN(arch, cfg.hidden, cfg.layers, cfg.dropout)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=1e-5)
    loader = DataLoader(train, cfg.batch_size, shuffle=True,
                        generator=torch.Generator().manual_seed(seed))
    best = None
    for epoch in range(cfg.epochs):
        model.train()
        for b in loader:
            opt.zero_grad()
            F.cross_entropy(model(b.x, b.edge_index, b.batch), b.y).backward()
            opt.step()
        acc, loss = accuracy_loss(model, val)
        if best is None or (acc, -loss) > best[0]:
            best = ((acc, -loss), copy.deepcopy(model.state_dict()), epoch + 1)
    model.load_state_dict(best[1])
    model.eval()
    val_acc, _ = accuracy_loss(model, val)
    test_acc, _ = accuracy_loss(model, test)
    pred = predict(model, test).argmax(1)
    y = torch.cat([g.y for g in test])
    base = torch.cat([g.base_id for g in test])
    conflict = base != y
    return model, {"val_acc": val_acc, "test_acc": test_acc, "gap": val_acc - test_acc,
                   "base_follow": float((pred[conflict] == base[conflict]).float().mean()),
                   "best_epoch": best[2]}
