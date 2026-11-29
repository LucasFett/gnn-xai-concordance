# Concordância entre métricas de explicabilidade em uma GCN

Projeto final de Aprendizado Profundo (PPGC/UFRGS).

**Pergunta:** quando e por que as métricas de avaliação de explicadores divergem?
**Hipótese:** parte da divergência vem de o modelo não usar a estrutura de referência.

- **QP:** o uso do atalho (controlado pelo viés b) altera a concordância?

Escopo: apenas GCN.

## Como rodar (v2)

Hipóteses, regras e calibração em `docs/plano_v2.md` (escritas antes dos resultados).

Windows (cmd):

```bat
py -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pytest -q
python run_all.py --workers 8
python analyze.py
```

No Linux/Mac, ative com `source .venv/bin/activate`.

- `run_all.py` roda 60 modelos em paralelo e é retomável. Use `--workers` perto do número de núcleos físicos.
- `analyze.py` gera `results_v2/RESULTS.md`, tabelas e figuras.
- Teste rápido: `python run.py --quick --out tmp_q` e `python analyze.py --out tmp_q`.
- Roda em CPU (o código não usa GPU).

A pasta `results/` é da **v1** (preliminar). Nela a máscara também alterava o grau, o que
prejudicava GNNExplainer e PGExplainer; não usar no artigo.

## Análises adicionais (v3, exploratórias)

Plano em `docs/plano_v3.md`. Depois de `run_all.py` e `analyze.py`:

```bat
python extra_run.py
python extra_analyze.py --results results_v2
python extra_analyze.py --results results_v2_maskdeg
python make_figures.py
```

`extra_run.py` recalcula as curvas de fidelidade (retomável). Tabelas em `extra_tables/`,
figuras do artigo em `results_v2/figures_paper/`.

## Protocolo

| Item | Escolha |
|---|---|
| Dados | Spurious-Motif: motivos ciclo, casa e "crane"; bases árvore, escada e roda |
| Viés b | P(base = classe) em {1/3; 0,7; 0,75; 0,8; 0,85; 0,9}; teste sempre com b = 1/3 |
| Ruído no motivo | 15% do treino/validação com motivo sorteado (rótulo mantido) |
| Splits | 900 treino, 300 validação, 600 teste |
| Atributos | nenhum (x = 1); grau calculado dentro do modelo |
| Modelo | GCN; 3 camadas, 64 canais, pooling média + máximo; 10 sementes |
| Explicadores | GNNExplainer, PGExplainer, Integrated Gradients, Saliency, Aleatório (3 sementes nos estocásticos) |
| Instâncias | 300 grafos de teste, os mesmos para todos |
| Fidelidade | AUC de Fid+ e Fid− sobre orçamentos de 10% a 90% das arestas, com remoção real |
| Referência | AUROC e precisão top-k (k = arestas do motivo) |
| Concordância | por modelo: τ-b entre os 6 pares de métricas e W das 4 métricas, com e sem o aleatório |
| Medida principal | `tau_fid_vs_ref`: média dos τ entre {Fid+, Fid−} e {AUROC, precisão@k} |
| Incerteza | bootstrap sobre modelos e instâncias (1000 reamostragens), IC 95% |

Fid− é invertida (menor é melhor) antes de ranquear.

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

- Dados sintéticos, 10 sementes por célula, 5 explicadores (só 10 pares para o τ), uma única arquitetura.
- Fidelidade avalia grafos fora da distribuição; nós isolados continuam no pooling.
- A máscara dos explicadores age só nas mensagens: não renormaliza a GCN nem altera o grau, como a remoção real faz.
- PGExplainer é ranqueado pelos logits (o sigmoid satura em float32); conferir `tables/sanity.csv`.
- IG usa atribuição com sinal em relação à classe prevista; Saliency usa o valor absoluto.
- O b muda o treino inteiro, não só o uso do atalho: a relação atalho x concordância é associação.
  Os modelos não são amostras independentes, então o p-valor é apenas nominal.

## Estrutura

```
src/gnnxai/  config, data, models, train, explain, metrics, stats
run.py       treino + explicações + métricas (um CSV por modelo)
run_all.py   execução paralela
calibrate.py calibração em b = 1/3
mechanism.py análise por mecanismo (base x motivo)
analyze.py   concordância, bootstrap, tabelas e figuras
robustness.py contraste b = 0,9 (v1)
docs/        revisão do notebook anterior
tests/       vazamento, isomorfismo, efeito das arestas, escala do W, explicadores
results/     saídas da v1
results_v2/  saídas da v2
```

## Referências de código

Definições de motivos e bases adaptadas de [DIR-GNN](https://github.com/Wuyxin/DIR-GNN)
(Wu et al., ICLR 2022), licença MIT, Copyright (c) 2022 Ying-Xin Wu.
