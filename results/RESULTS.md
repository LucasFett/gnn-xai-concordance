# Resultados (gerado por analyze.py)

12 modelos, 90 instâncias por modelo.

## Atalho
| bias | arch | val_acc | test_acc | gap | base_follow |
|---|---|---|---|---|---|
| 0.333 | GCN | 0.893 | 1.000 | -0.107 | 0.000 |
| 0.500 | GCN | 0.901 | 0.998 | -0.097 | 0.003 |
| 0.700 | GCN | 0.893 | 0.998 | -0.105 | 0.003 |
| 0.900 | GCN | 0.916 | 0.628 | 0.288 | 0.568 |

## Concordância entre métricas
| scope | bias | arch | with_random | stat | value | IC95 |
|---|---|---|---|---|---|---|
| global | all | all | True | tau_fid_vs_ref | 0.633 | [0.49, 0.71] |
| global | all | all | True | tau_within_fid | 0.467 | [0.25, 0.65] |
| global | all | all | True | tau_within_ref | 0.850 | [0.68, 0.95] |
| global | all | all | True | W | 0.824 | [0.71, 0.87] |
| bias | 0.333 | all | True | tau_fid_vs_ref | 0.700 | [0.57, 0.80] |
| bias | 0.333 | all | True | tau_within_fid | 0.600 | [0.20, 0.87] |
| bias | 0.333 | all | True | tau_within_ref | 0.867 | [0.67, 1.00] |
| bias | 0.333 | all | True | W | 0.879 | [0.80, 0.93] |
| bias | 0.500 | all | True | tau_fid_vs_ref | 0.567 | [0.40, 0.77] |
| bias | 0.500 | all | True | tau_within_fid | 0.400 | [0.00, 0.80] |
| bias | 0.500 | all | True | tau_within_ref | 0.933 | [0.80, 1.00] |
| bias | 0.500 | all | True | W | 0.804 | [0.62, 0.91] |
| bias | 0.700 | all | True | tau_fid_vs_ref | 0.733 | [0.57, 0.87] |
| bias | 0.700 | all | True | tau_within_fid | 0.600 | [0.33, 0.80] |
| bias | 0.700 | all | True | tau_within_ref | 0.867 | [0.73, 1.00] |
| bias | 0.700 | all | True | W | 0.879 | [0.80, 0.95] |
| bias | 0.900 | all | True | tau_fid_vs_ref | 0.533 | [0.20, 0.67] |
| bias | 0.900 | all | True | tau_within_fid | 0.267 | [-0.07, 0.60] |
| bias | 0.900 | all | True | tau_within_ref | 0.733 | [0.27, 1.00] |
| bias | 0.900 | all | True | W | 0.733 | [0.47, 0.81] |
| arch | all | GCN | True | tau_fid_vs_ref | 0.633 | [0.49, 0.71] |
| arch | all | GCN | True | tau_within_fid | 0.467 | [0.25, 0.65] |
| arch | all | GCN | True | tau_within_ref | 0.850 | [0.68, 0.95] |
| arch | all | GCN | True | W | 0.824 | [0.71, 0.87] |
| global | all | all | False | tau_fid_vs_ref | 0.639 | [0.44, 0.74] |
| global | all | all | False | tau_within_fid | 0.500 | [0.25, 0.78] |
| global | all | all | False | tau_within_ref | 0.972 | [0.81, 1.00] |
| global | all | all | False | W | 0.827 | [0.70, 0.89] |
| bias | 0.333 | all | False | tau_fid_vs_ref | 0.778 | [0.61, 0.83] |
| bias | 0.333 | all | False | tau_within_fid | 0.556 | [0.33, 1.00] |
| bias | 0.333 | all | False | tau_within_ref | 1.000 | [0.89, 1.00] |
| bias | 0.333 | all | False | W | 0.900 | [0.85, 0.93] |
| bias | 0.500 | all | False | tau_fid_vs_ref | 0.444 | [0.17, 0.72] |
| bias | 0.500 | all | False | tau_within_fid | 0.333 | [-0.44, 1.00] |
| bias | 0.500 | all | False | tau_within_ref | 1.000 | [0.67, 1.00] |
| bias | 0.500 | all | False | W | 0.717 | [0.43, 0.90] |
| bias | 0.700 | all | False | tau_fid_vs_ref | 0.722 | [0.56, 0.94] |
| bias | 0.700 | all | False | tau_within_fid | 0.667 | [0.33, 1.00] |
| bias | 0.700 | all | False | tau_within_ref | 1.000 | [0.78, 1.00] |
| bias | 0.700 | all | False | W | 0.892 | [0.82, 0.97] |
| bias | 0.900 | all | False | tau_fid_vs_ref | 0.611 | [0.17, 0.72] |
| bias | 0.900 | all | False | tau_within_fid | 0.444 | [0.00, 0.89] |
| bias | 0.900 | all | False | tau_within_ref | 0.889 | [0.56, 1.00] |
| bias | 0.900 | all | False | W | 0.800 | [0.50, 0.88] |
| arch | all | GCN | False | tau_fid_vs_ref | 0.639 | [0.44, 0.74] |
| arch | all | GCN | False | tau_within_fid | 0.500 | [0.25, 0.78] |
| arch | all | GCN | False | tau_within_ref | 0.972 | [0.81, 1.00] |
| arch | all | GCN | False | W | 0.827 | [0.70, 0.89] |

## Atalho x concordância (por modelo)
| with_random | x | y | spearman | p_nominal | n | spearman_medio_dentro_de_b | n_b_com_variacao |
|---|---|---|---|---|---|---|---|
| False | base_follow | tau_fid_vs_ref | -0.305 | 0.335 | 12 | 0.000 | 3 |
| False | base_follow | tau_within_fid | -0.421 | 0.173 | 12 | -0.289 | 3 |
| False | base_follow | tau_within_ref | -0.537 | 0.072 | 12 | nan | 3 |
| False | base_follow | W | -0.421 | 0.173 | 12 | 0.045 | 3 |
| False | gap | tau_fid_vs_ref | -0.425 | 0.168 | 12 | 0.000 | 3 |
| False | gap | tau_within_fid | -0.230 | 0.473 | 12 | -0.289 | 3 |
| False | gap | tau_within_ref | -0.499 | 0.099 | 12 | nan | 3 |
| False | gap | W | -0.506 | 0.093 | 12 | 0.045 | 3 |
| True | base_follow | tau_fid_vs_ref | -0.403 | 0.193 | 12 | -0.000 | 3 |
| True | base_follow | tau_within_fid | -0.585 | 0.046 | 12 | -0.289 | 3 |
| True | base_follow | tau_within_ref | -0.048 | 0.883 | 12 | 0.167 | 3 |
| True | base_follow | W | -0.664 | 0.018 | 12 | 0.045 | 3 |
| True | gap | tau_fid_vs_ref | -0.539 | 0.070 | 12 | -0.000 | 3 |
| True | gap | tau_within_fid | -0.540 | 0.070 | 12 | -0.289 | 3 |
| True | gap | tau_within_ref | -0.022 | 0.945 | 12 | 0.167 | 3 |
| True | gap | W | -0.726 | 0.008 | 12 | 0.045 | 3 |

## Métricas por explicador
| bias | explainer | fid_plus | fid_minus | auroc | precision_k |
|---|---|---|---|---|---|
| 0.333 | GNNExplainer | 0.568 | 0.576 | 0.430 | 0.267 |
| 0.333 | IntegratedGradients | 0.611 | 0.498 | 0.818 | 0.666 |
| 0.333 | PGExplainer | 0.497 | 0.578 | 0.244 | 0.132 |
| 0.333 | Random | 0.573 | 0.581 | 0.499 | 0.236 |
| 0.333 | Saliency | 0.596 | 0.490 | 0.872 | 0.745 |
| 0.500 | GNNExplainer | 0.587 | 0.593 | 0.474 | 0.262 |
| 0.500 | IntegratedGradients | 0.617 | 0.562 | 0.836 | 0.700 |
| 0.500 | PGExplainer | 0.566 | 0.599 | 0.329 | 0.219 |
| 0.500 | Random | 0.592 | 0.598 | 0.499 | 0.236 |
| 0.500 | Saliency | 0.610 | 0.562 | 0.906 | 0.740 |
| 0.700 | GNNExplainer | 0.507 | 0.517 | 0.437 | 0.238 |
| 0.700 | IntegratedGradients | 0.540 | 0.422 | 0.827 | 0.686 |
| 0.700 | PGExplainer | 0.441 | 0.501 | 0.388 | 0.260 |
| 0.700 | Random | 0.510 | 0.516 | 0.499 | 0.236 |
| 0.700 | Saliency | 0.534 | 0.417 | 0.922 | 0.761 |
| 0.900 | GNNExplainer | 0.351 | 0.361 | 0.429 | 0.241 |
| 0.900 | IntegratedGradients | 0.368 | 0.348 | 0.526 | 0.416 |
| 0.900 | PGExplainer | 0.346 | 0.357 | 0.315 | 0.198 |
| 0.900 | Random | 0.349 | 0.353 | 0.499 | 0.236 |
| 0.900 | Saliency | 0.364 | 0.348 | 0.771 | 0.595 |

## Sanidade
| explainer | auroc | constant_mask | time_s |
|---|---|---|---|
| GNNExplainer | 0.443 | 0.000 | 0.241 |
| IntegratedGradients | 0.752 | 0.000 | 0.131 |
| PGExplainer | 0.319 | 0.000 | 0.001 |
| Random | 0.499 | 0.000 | 0.000 |
| Saliency | 0.868 | 0.000 | 0.004 |

## Desvio padrão por fonte de semente
| fonte | explainer | fid_plus | fid_minus | auroc | precision_k |
|---|---|---|---|---|---|
| sd_semente_explicador | GNNExplainer | 0.003 | 0.003 | 0.013 | 0.011 |
| sd_semente_explicador | IntegratedGradients | nan | nan | nan | nan |
| sd_semente_explicador | PGExplainer | 0.004 | 0.002 | 0.034 | 0.033 |
| sd_semente_explicador | Random | 0.004 | 0.003 | 0.011 | 0.009 |
| sd_semente_explicador | Saliency | nan | nan | nan | nan |
| sd_semente_modelo | GNNExplainer | 0.030 | 0.027 | 0.049 | 0.031 |
| sd_semente_modelo | IntegratedGradients | 0.025 | 0.059 | 0.039 | 0.039 |
| sd_semente_modelo | PGExplainer | 0.047 | 0.038 | 0.187 | 0.175 |
| sd_semente_modelo | Random | 0.028 | 0.027 | 0.000 | 0.000 |
| sd_semente_modelo | Saliency | 0.025 | 0.064 | 0.038 | 0.047 |