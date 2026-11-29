"""Spurious-Motif (Wu et al., 2022): o motivo define a classe, a base é o atalho.

Motivos e famílias de base seguem spmotif_gen/ do repositório DIR-GNN (licença MIT).
Os nós não têm atributos informativos (x = 1): toda a informação está na estrutura.
"""
import networkx as nx
import numpy as np
import torch
from torch_geometric.data import Data

CLASS_NAMES = ("cycle", "house", "crane")
BASE_NAMES = ("tree", "ladder", "wheel")
BASE, MOTIF, BRIDGE = 0, 1, 2  # região de cada aresta

MOTIF_EDGES = (
    ((0, 1), (1, 2), (2, 3), (3, 4), (4, 0)),                  # dircycle: C5
    ((0, 1), (0, 4), (1, 2), (2, 3), (3, 4), (1, 4)),          # house: quadrado + telhado
    ((0, 1), (1, 2), (2, 3), (3, 4), (4, 0), (0, 2), (0, 3)),  # varcycle ("crane" no DIR)
)


def motif_graph(label):
    return nx.Graph(MOTIF_EDGES[label])


def base_graph(base_id, rng):
    if base_id == 0:
        return nx.balanced_tree(int(rng.integers(2, 4)), 2)
    if base_id == 1:
        return nx.ladder_graph(int(rng.integers(8, 12)))
    return nx.wheel_graph(int(rng.integers(15, 20)))


def make_graph(label, base_id, rng):
    base = nx.convert_node_labels_to_integers(base_graph(base_id, rng))
    n_base = base.number_of_nodes()
    edges = [(u, v, 0) for u, v in base.edges()]
    edges += [(u + n_base, v + n_base, 1) for u, v in MOTIF_EDGES[label]]
    edges.append((int(rng.integers(n_base)), n_base + int(rng.integers(5)), 0))  # ponte
    n = n_base + 5
    # Permuta nós e ordem das arestas: posição não pode revelar o motivo.
    perm = rng.permutation(n)
    order = rng.permutation(len(edges))
    pairs, gt, region = [], [], []
    for i in order:
        u, v, m = edges[i]
        u, v = int(perm[u]), int(perm[v])
        pairs += [(u, v), (v, u)]  # as duas direções ficam em posições 2k e 2k+1
        gt += [m, m]
        r = BRIDGE if i == len(edges) - 1 else (MOTIF if m else BASE)
        region += [r, r]
    return Data(x=torch.ones(n, 1), edge_index=torch.tensor(pairs).t().contiguous(),
                y=torch.tensor([label]), edge_mask_gt=torch.tensor(gt, dtype=torch.float),
                base_id=torch.tensor([base_id]),
                edge_region=torch.tensor(region), motif_id=torch.tensor([label]))


def make_split(n, bias, seed, motif_noise=0.0):
    """Classes balanceadas. P(base == classe) = bias, resto dividido igualmente.

    Com probabilidade motif_noise o motivo é sorteado entre os três (o rótulo y não muda).
    """
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        y = i % 3
        p = np.full(3, (1 - bias) / 2)
        p[y] = bias
        base = int(rng.choice(3, p=p))
        motif = int(rng.integers(3)) if rng.random() < motif_noise else y
        g = make_graph(motif, base, rng)
        g.y = torch.tensor([y])
        out.append(g)
    return [out[i] for i in rng.permutation(n)]


def splits_for(cfg, bias):
    k = int(round(bias * 1000))
    return (make_split(cfg.n_train, bias, [cfg.data_seed, k, 0], cfg.motif_noise),
            make_split(cfg.n_val, bias, [cfg.data_seed, k, 1], cfg.motif_noise),
            make_split(cfg.n_test, 1 / 3, [cfg.data_seed, 999, 2]))  # teste sem viés, único


def counterfactuals(g, what, n, seed):
    """n grafos que trocam só o TIPO da base ou só o do motivo (what = "base" | "motif").

    O outro componente mantém o tipo; tamanho, ponte e permutação são reamostrados.
    """
    rng = np.random.default_rng(seed)
    motif, base = int(g.motif_id), int(g.base_id)
    current = base if what == "base" else motif
    others = [t for t in range(3) if t != current]
    return [make_graph(motif if what == "base" else others[i % 2],
                       others[i % 2] if what == "base" else base, rng) for i in range(n)]
