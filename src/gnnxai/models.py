"""GCN, GIN e GAT com a mesma profundidade, largura e pooling.

O grau de cada nó é calculado DENTRO do modelo por uma camada de message passing,
então a remoção real de uma aresta (usada na fidelidade) afeta também o grau.

A máscara dos explicadores, por padrão, age só nas mensagens das convoluções (como no
PyG, em que a normalização da GCN não é mascarada). `mask_degree=True` faz a máscara
alterar também o grau (variante usada na v1, mantida como análise de sensibilidade).
"""
import torch
from torch import nn
from torch_geometric.nn import (GATConv, GCNConv, GINConv, MessagePassing,
                                global_max_pool, global_mean_pool)


class SoftDegree(MessagePassing):
    mask_degree = False

    @property
    def explain(self):
        return self._explain if self.mask_degree else False

    @explain.setter
    def explain(self, value):
        if self.mask_degree:
            MessagePassing.explain.fset(self, value)

    def __init__(self):
        super().__init__(aggr="sum")
        self.register_buffer("centers", torch.arange(0, 8, dtype=torch.float))

    def forward(self, x, edge_index):
        d = self.propagate(edge_index, x=x.new_ones(x.size(0), 1), size=(x.size(0), x.size(0)))
        return torch.cat([torch.exp(-2 * (d - self.centers) ** 2), torch.log1p(d)], dim=-1)

    def message(self, x_j):
        return x_j


class GNN(nn.Module):
    def __init__(self, arch, hidden=64, layers=3, dropout=0.1, n_classes=3):
        super().__init__()
        self.arch = arch
        self.degree = SoftDegree()
        self.convs, self.norms = nn.ModuleList(), nn.ModuleList()
        for i in range(layers):
            d_in = 9 if i == 0 else hidden
            if arch == "GCN":
                conv = GCNConv(d_in, hidden)
            elif arch == "GIN":
                conv = GINConv(nn.Sequential(nn.Linear(d_in, hidden), nn.ReLU(),
                                             nn.Linear(hidden, hidden)), train_eps=True)
            elif arch == "GAT":
                conv = GATConv(d_in, hidden // 4, heads=4)
            else:
                raise ValueError(arch)
            self.convs.append(conv)
            self.norms.append(nn.BatchNorm1d(hidden))
        self.head = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.ReLU(),
                                  nn.Dropout(dropout), nn.Linear(hidden, n_classes))

    def forward(self, x, edge_index, batch=None):
        if batch is None:
            batch = edge_index.new_zeros(x.size(0))
        h = self.degree(x, edge_index)
        for conv, norm in zip(self.convs, self.norms):
            h = torch.relu(norm(conv(h, edge_index)))
        size = int(batch.max()) + 1
        return self.head(torch.cat([global_mean_pool(h, batch, size),
                                    global_max_pool(h, batch, size)], dim=-1))
