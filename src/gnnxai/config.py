"""Configuração única do experimento. Tudo que vai para o artigo está aqui."""
from dataclasses import dataclass, asdict


@dataclass
class Config:
    biases: tuple = (1 / 3, 0.7, 0.75, 0.8, 0.85, 0.9)
    archs: tuple = ("GCN",)
    model_seeds: tuple = tuple(range(10, 20))  # novas em relação à v1
    explainer_seeds: tuple = (0, 1, 2)
    n_train: int = 900
    n_val: int = 300
    n_test: int = 600
    data_seed: int = 5678  # dados novos em relação à v1
    # Fração do treino/val em que o motivo exibido é sorteado (rótulo mantido).
    # Sem isso o motivo é um preditor perfeito e os modelos ignoram o atalho em qualquer b.
    motif_noise: float = 0.15
    # treino
    hidden: int = 64
    layers: int = 3
    dropout: float = 0.1
    epochs: int = 80
    batch_size: int = 64
    lr: float = 3e-3
    # explicações
    n_explain: int = 300
    n_swaps: int = 10  # contrafactuais por tipo de intervenção
    mask_degree: bool = False  # True: a máscara também altera o grau (sensibilidade)
    gnnex_epochs: int = 100
    gnnex_lr: float = 0.01
    gnnex_edge_size: float = 0.005
    pg_epochs: int = 20
    pg_lr: float = 0.001
    pg_edge_size: float = 0.05
    pg_train_graphs: int = 150
    ig_steps: int = 50
    budgets: tuple = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
    # estatística
    n_boot: int = 1000

    def to_dict(self):
        return asdict(self)


def quick():
    """Versão mínima para testar o pipeline de ponta a ponta."""
    return Config(biases=(1 / 3, 0.9), model_seeds=(10, 11), explainer_seeds=(0, 1),
                  n_train=150, n_val=60, n_test=60, epochs=4, n_explain=40, n_swaps=4,
                  gnnex_epochs=5, pg_epochs=2, pg_train_graphs=10, ig_steps=5, n_boot=20)
