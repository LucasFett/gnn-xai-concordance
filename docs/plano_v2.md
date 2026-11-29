# Plano de análise da v2 (escrito antes de gerar qualquer resultado da v2)

## Perguntas e hipóteses

Cada instância é classificada por intervenção: trocamos 10 vezes só o tipo da base e 10 vezes
só o tipo do motivo e medimos a mudança média em p(classe prevista). `usa = base` se a troca da
base muda mais que a do motivo; senão `usa = motivo`.

- **H1 (primária).** Dentro do mesmo modelo, `tau_fid_vs_ref` (concordância entre fidelidade e
  referência) difere entre instâncias `usa = base` e `usa = motivo`. Expectativa: menor em `base`.
- **H2.** Quando o modelo usa a base, o AUROC contra o motivo cai mais no Integrated Gradients
  do que no Saliency: Δ(IG) − Δ(Saliency) < 0. Origem: análise exploratória na v1 (GCN, b = 0,9,
  3 sementes, com a máscara agindo também no grau). Aqui é testada em dados e sementes novos.

Secundárias (descritivas): demais estatísticas de concordância, métricas e regiões do top-k
(base, motivo, ponte) por explicador; contraste por b.

## Regras fixadas

- Dados novos (`data_seed = 5678`) e sementes de modelo 10 a 19; b em {1/3; 0,7; 0,75; 0,8; 0,85; 0,9}.
- 300 grafos de teste, os mesmos para todos os modelos.
- Entram na comparação pareada só modelos com pelo menos 15 instâncias em cada grupo.
- IC 95% por bootstrap reamostrando modelos. H1 reportada com e sem o explicador aleatório;
  a versão principal é **sem** o aleatório.
- Resultados nulos são reportados como nulos.

## Calibração (feita antes, em dados separados)

b = 1/3, `data_seed = 999`, sementes 100 e 101, 40 grafos. Regra: melhor soma de postos em
AUROC contra o motivo e em Fid+ menos Fid−. Tabelas em `docs/calibracao_*.csv`.

| Explicador | Escolhido | AUROC | Fid+ − Fid− |
|---|---|---|---|
| GNNExplainer | lr 0,01; 100 épocas; edge_size 0,005 | 0,82 | 0,054 |
| PGExplainer | lr 0,001; 20 épocas; edge_size 0,05 | 0,70 | 0,044 |

## Mudança em relação à v1: máscara e grau

Na v1 a máscara dos explicadores também alterava o grau dos nós (a única entrada do modelo).
Em b = 1/3, isso deixava GNNExplainer (AUROC 0,40) e PGExplainer (0,30) abaixo do acaso nas
configurações testadas. Com a máscara só nas mensagens (comportamento do PyG), ficam em 0,82 e
até 0,83. A mudança foi decidida nos dados de calibração, antes de qualquer resultado da v2.
A variante antiga pode ser rodada como sensibilidade:

    python run_all.py --mask-degree --out results_v2_maskdeg
    python analyze.py --out results_v2_maskdeg

Os números de GNNExplainer e PGExplainer da v1 (`results/`) dependem dessa escolha e não
devem ir para o artigo.
