# Problemas encontrados no notebook anterior (Trabalho-Final-GNN-LOCAL)

| Célula | Problema | Efeito | Aqui |
|---|---|---|---|
| 3 | `x[:, 1] += label * 0.5` e canal 0 marcando o motivo | rótulo vaza, acurácia ~100%, sem atalho | x = 1 |
| 3 | motivos House e Crane isomorfos | duas classes são o mesmo grafo | motivos do DIR, testados |
| 4 | GIN e GAT ignoram `edge_weight` | fidelidade zero nesses modelos | remoção real de arestas |
| 6 | IG e Saliency em atributos de nó | fora do protocolo (máscara de arestas) | máscara de arestas |
| 6/15 | saídas salvas cobrem 1 de 36 modelos | W = NaN no arquivo | `analyze.py` exige todos os modelos |
| 8 | W sem o fator 12 | máximo 0,083 em vez de 1 | corrigido e testado |
| 8 | concordância entre condições, não entre métricas | não responde à pergunta | τ e W entre métricas |
