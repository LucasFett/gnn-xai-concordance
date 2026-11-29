import itertools
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))

import networkx as nx
import numpy as np
import pytest
import torch
from torch_geometric.explain.algorithm.utils import clear_masks, set_masks

from gnnxai import data, explain, metrics, stats
from gnnxai.models import GNN

ARCHS = ("GCN", "GIN", "GAT")


def test_motifs_are_distinct():
    for a, b in itertools.combinations(range(3), 2):
        assert not nx.is_isomorphic(data.motif_graph(a), data.motif_graph(b))


def test_no_feature_leak_and_ground_truth():
    for g in data.make_split(30, 0.9, 0):
        assert torch.all(g.x == 1) and g.x.shape[1] == 1
        assert int(g.edge_mask_gt.sum()) == 2 * len(data.MOTIF_EDGES[int(g.y)])
        e = g.edge_index.t()
        assert torch.equal(e[0::2], e[1::2].flip(1))
        motif = nx.Graph(e[g.edge_mask_gt == 1].tolist())
        assert nx.is_isomorphic(motif, data.motif_graph(int(g.y)))


@pytest.mark.parametrize("bias", [1 / 3, 0.5, 0.9])
def test_bias_frequency(bias):
    s = data.make_split(3000, bias, 1)
    assert abs(np.mean([int(g.y == g.base_id) for g in s]) - bias) < 0.03


@pytest.mark.parametrize("arch", ARCHS)
def test_edges_and_masks_change_output(arch):
    torch.manual_seed(0)
    model, g = GNN(arch).eval(), data.make_split(3, 0.5, 2)[0]
    full = model(g.x, g.edge_index)
    assert not torch.allclose(full, model(g.x, g.edge_index[:, 10:]))
    model.degree.mask_degree = True
    set_masks(model, torch.zeros(g.num_edges), g.edge_index, apply_sigmoid=False)
    masked = model(g.x, g.edge_index)
    clear_masks(model)
    assert not torch.allclose(full, masked)
    # Em GCN/GAT, mascarar mensagens não renormaliza pesos (semântica do PyG);
    # em GIN, mascarar equivale a remover.
    if arch == "GIN":
        assert torch.allclose(masked, model(g.x, g.edge_index[:, :0]), atol=1e-5)


@pytest.mark.parametrize("arch", ARCHS)
def test_gradient_reaches_every_arch(arch):
    torch.manual_seed(0)
    model, g = GNN(arch).eval(), data.make_split(3, 0.5, 3)[0]
    from gnnxai.config import quick
    scores = explain.build("Saliency", model, [], quick(), 0)(g, 0)
    assert len(scores) == g.num_edges // 2 and np.ptp(scores) > 0


def test_metrics_basics():
    gt = np.array([1, 1, 0, 0.0])
    assert metrics.auroc(np.array([.9, .8, .2, .1]), gt) == 1
    assert metrics.auroc(np.ones(4), gt) == 0.5
    order = metrics.ranking(np.array([.9, .8, .2, .1]), np.random.default_rng(0))
    assert metrics.precision_at_k(order, gt) == 1


def test_kendall_w_scale():
    r = np.tile(np.arange(5.0), (4, 1))
    assert stats.kendall_w(r) == pytest.approx(1.0)
    assert stats.kendall_w(np.stack([r[0], r[0][::-1]])) == pytest.approx(0.0)


def test_orientation_fid_minus():
    best_first = np.arange(5.0)[::-1]
    table = np.stack([best_first, -best_first, best_first, best_first], 1)
    assert stats.agreement(table)["W"] == pytest.approx(1.0)


@pytest.mark.parametrize("arch", ARCHS)
def test_all_explainers_in_sequence(arch):
    from gnnxai.config import quick
    torch.manual_seed(0)
    model, train = GNN(arch).eval(), data.make_split(12, 0.5, 4)
    for p in model.parameters():
        p.requires_grad_(False)
    for name in explain.EXPLAINERS + explain.EXPLAINERS[::-1]:
        scores = explain.build(name, model, train, quick(), 0)(train[0], 0)
        assert len(scores) == train[0].num_edges // 2 and np.isfinite(scores).all()
        assert np.ptp(scores) > 0, name


def test_noise_only_in_train_and_val():
    from gnnxai.config import Config
    cfg = Config(n_train=900, n_val=30, n_test=300)
    train, _, test = data.splits_for(cfg, 0.9)
    def match(graphs):
        return np.mean([int(g.edge_mask_gt.sum()) // 2 == len(data.MOTIF_EDGES[int(g.y)])
                        for g in graphs])
    assert match(test) == 1
    assert 0.85 < match(train) < 0.95  # esperado 1 - 0,15 * 2/3 = 0,90


def test_counterfactuals_change_only_one_component():
    g = data.make_split(3, 0.9, 11)[0]
    for h in data.counterfactuals(g, "base", 6, 0):
        assert int(h.motif_id) == int(g.motif_id) and int(h.base_id) != int(g.base_id)
    for h in data.counterfactuals(g, "motif", 6, 0):
        assert int(h.base_id) == int(g.base_id) and int(h.motif_id) != int(g.motif_id)


def test_regions():
    g = data.make_split(3, 0.5, 12)[0]
    region = g.edge_region.numpy()[::2]
    assert (region == 2).sum() == 1
    assert np.array_equal((region == 1).astype(float), g.edge_mask_gt.numpy()[::2])
    scores = (region == 1).astype(float)
    r = metrics.regions(scores, metrics.ranking(scores, np.random.default_rng(0)), region)
    assert r["top_motif"] == 1 and r["top_base"] == 0
    assert sum(r[f"share_{n}"] for n in ("base", "motif", "bridge")) == pytest.approx(1)


@pytest.mark.parametrize("mask_degree", [False, True])
def test_mask_reaches_degree_only_when_asked(mask_degree):
    model, g = GNN("GCN").eval(), data.make_split(3, 0.5, 13)[0]
    model.degree.mask_degree = mask_degree
    full = model.degree(g.x, g.edge_index)
    set_masks(model, torch.zeros(g.num_edges), g.edge_index, apply_sigmoid=False)
    masked = model.degree(g.x, g.edge_index)
    clear_masks(model)
    assert torch.allclose(full, masked) != mask_degree
