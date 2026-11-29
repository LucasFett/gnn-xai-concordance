# Plano das análises adicionais (v3, exploratórias)

Escrito **depois** de ver os resultados da v2 e **antes** de calcular as análises abaixo.
São exploratórias: usam os mesmos 60 modelos e os mesmos 300 grafos. H1 e H2 continuam sendo as
únicas hipóteses confirmatórias.

Convenções iguais às da v2: grupos "usa motivo" e "usa base" por intervenção; comparação pareada
nos modelos com pelo menos 15 instâncias em cada grupo; IC 95% por bootstrap sobre modelos;
sem o explicador aleatório nas concordâncias. Cada análise é repetida só com acertos.

- **H3 (referência adaptativa).** Se a divergência vem de a referência não ser o que o modelo usa,
  trocar a referência (motivo) pela região usada (base nas instâncias "usa base") deve aumentar a
  concordância fidelidade x referência nesse grupo. Métricas: AUROC e fração do top-k na região
  usada. Limitação conhecida: a base tem cerca de 70% das arestas, uma referência difusa.
- **H4 (explicações oráculo).** Ordenando as arestas por um oráculo perfeito do motivo ou da base,
  Fid+ menos Fid- deve ser maior para o oráculo do motivo no grupo "usa motivo" e para o oráculo
  da base no grupo "usa base". Testa se a fidelidade enxerga a estrutura usada.
- **H5 (concordância entre explicadores).** A concordância entre os rankings de arestas
  (Spearman e Jaccard do top-k, k = arestas do motivo) difere entre os grupos. Sem direção prevista.
- **Descritivas.** (A1) AUROC e fidelidade por faixa de dependência rel_motivo menos rel_base;
  (A2) curvas de fidelidade por orçamento; (A3) estratos acerto x conflito;
  (A4) estabilidade dos explicadores estocásticos entre sementes.
