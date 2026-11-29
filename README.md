# Concordância entre métricas de explicabilidade em uma GCN

Projeto final de Aprendizado Profundo (PPGC/UFRGS).

**Pergunta:** quando e por que as métricas de avaliação de explicadores divergem?
**Hipótese:** parte da divergência vem de o modelo não usar a estrutura de referência.

- **QP:** o uso do atalho (controlado pelo viés b) altera a concordância?

Escopo: apenas GCN.

## Como rodar

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest -q                              # sanidade
python run.py --quick --out /tmp/q     # pipeline inteiro em miniatura
python run.py                          # experimento completo (retomável)
python analyze.py                      # tabelas, figuras e results/RESULTS.md
python robustness.py                   # contraste b = 0,9 e robustez (CONTRAST.md)
```

Para dividir entre processos: `python run.py --shard 0/2` e `--shard 1/2`.
Roda em CPU (o código não usa GPU). Os resultados deste repositório levam cerca de 15 min em 2 núcleos, mais alguns minutos de análise.
Para refazer do zero, apague `results/` (modelos já prontos são pulados).

## Protocolo

| Item | Escolha |
|---|---|
| Dados | Spurious-Motif: motivos ciclo, casa e "crane"; bases árvore, escada e roda |
| Viés b | P(base = classe) em {1/3, 0,5, 0,7, 0,9}; teste sempre com b = 1/3 |
| Ruído no motivo | 15% do treino/validação com motivo sorteado (rótulo mantido) |
| Splits | 900 treino, 300 validação, 600 teste |
| Atributos | nenhum (x = 1); grau calculado dentro do modelo |
| Modelo | GCN; 3 camadas, 64 canais, pooling média + máximo; 3 sementes |
| Explicadores | GNNExplainer, PGExplainer, Integrated Gradients, Saliency, Aleatório (3 sementes nos estocásticos) |
| Instâncias | 90 grafos de teste, os mesmos para todos |
| Fidelidade | AUC de Fid+ e Fid− sobre orçamentos de 10% a 90% das arestas, com remoção real |
| Referência | AUROC e precisão top-k (k = arestas do motivo) |
| Concordância | por modelo: τ-b entre os 6 pares de métricas e W das 4 métricas, com e sem o aleatório |
| Medida principal | `tau_fid_vs_ref`: média dos τ entre {Fid+, Fid−} e {AUROC, precisão@k} |
| Incerteza | bootstrap sobre modelos e instâncias (1000 reamostragens), IC 95% |

Fid− é invertida (menor é melhor) antes de ranquear.

## Resultados atuais (12 modelos GCN, 90 instâncias)

Detalhes em `results/RESULTS.md` e `results/CONTRAST.md`.

**O atalho só aparece em b = 0,9.** Segue a base quando há conflito: ~0% até b = 0,7 e 57%
em b = 0,9 (acurácia no teste cai para 0,63).

**b < 0,9 contra b = 0,9 (diferença, IC 95%):**

| Explicadores | τ fidelidade x referência | W |
|---|---|---|
| todos | 0,67 → 0,53: −0,13 [−0,46; 0,02] | 0,85 → 0,73: −0,12 [−0,37; −0,02] |
| sem aleatório | 0,65 → 0,61: −0,04 [−0,48; 0,17] | 0,84 → 0,80: −0,04 [−0,35; 0,09] |
| sem aleatório e PGExplainer | 0,59 → 0,67: +0,07 [−0,52; 0,37] | 0,79 → 0,85: +0,06 [−0,37; 0,22] |

Leitura: **não há evidência robusta** de que o atalho mude a concordância na GCN. Só o W com o
aleatório incluído exclui zero. O contraste é exploratório (definido após ver os dados).

- Dentro de um mesmo b não há associação entre uso do atalho e τ fidelidade x referência.
- Métricas de referência concordam muito entre si; Fid+ e Fid− bem menos.
- Saliency (AUROC 0,87) e IG (0,75) recuperam melhor o motivo; GNNExplainer fica abaixo do acaso (0,44).
- Fidelidade discrimina pouco: o aleatório fica perto dos melhores.
- **Alerta:** PGExplainer fica abaixo do acaso (0,32) e varia muito entre sementes de modelo.
- Com 3 modelos por b, o poder estatístico é baixo.

## Decisões que o grupo precisa aprovar

1. **Ruído no motivo (15%).** Não estava no protocolo do seminário. Sem ele, num teste preliminar,
   os modelos tiveram 100% no teste sem viés mesmo com b = 0,9: não há atalho para estudar.
   O valor foi escolhido olhando apenas o comportamento de treino (acurácia e uso da base),
   antes de calcular qualquer métrica de explicação. Reportar no artigo.
2. **Sem atributos aleatórios.** O DIR usa atributos de nó aleatórios; aqui toda a informação é
   estrutural, e o grau é derivado das arestas para que máscaras e remoções tenham efeito.
3. **Motivos.** Seguem `spmotif_gen/` do DIR (o terceiro é o `varcycle`). Tamanhos de base do teste
   iguais aos do treino, para isolar a mudança de correlação.

## Limitações

- Dados sintéticos, 3 sementes por célula, 5 explicadores (só 10 pares para o τ), uma única arquitetura.
- Fidelidade avalia grafos fora da distribuição; nós isolados continuam no pooling.
- Na GCN, a máscara de mensagens do PyG não renormaliza pesos como a remoção real.
- PGExplainer é ranqueado pelos logits (o sigmoid satura em float32); conferir `tables/sanity.csv`.
- IG usa atribuição com sinal em relação à classe prevista; Saliency usa o valor absoluto.
- O b muda o treino inteiro, não só o uso do atalho: a relação atalho x concordância é associação.
  Os 12 modelos não são amostras independentes, então o p-valor é apenas nominal.

## Estrutura

```
src/gnnxai/  config, data, models, train, explain, metrics, stats
run.py       treino + explicações + métricas (um CSV por modelo)
analyze.py   concordância, bootstrap, tabelas e figuras
robustness.py contraste b = 0,9
docs/        revisão do notebook anterior
tests/       vazamento, isomorfismo, efeito das arestas, escala do W, explicadores
results/     saídas
```

## Referências de código

Definições de motivos e bases adaptadas de [DIR-GNN](https://github.com/Wuyxin/DIR-GNN)
(Wu et al., ICLR 2022), licença MIT, Copyright (c) 2022 Ying-Xin Wu.
