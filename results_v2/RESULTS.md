# Resultados (gerado por analyze.py)

60 modelos, 300 instâncias por modelo.

## Atalho
| bias | arch | val_acc | test_acc | gap | base_follow |
|---|---|---|---|---|---|
| 0.333 | GCN | 0.874 | 1.000 | -0.126 | 0.000 |
| 0.700 | GCN | 0.869 | 0.973 | -0.104 | 0.040 |
| 0.750 | GCN | 0.940 | 0.994 | -0.054 | 0.009 |
| 0.800 | GCN | 0.908 | 0.915 | -0.007 | 0.125 |
| 0.850 | GCN | 0.903 | 0.812 | 0.091 | 0.276 |
| 0.900 | GCN | 0.913 | 0.684 | 0.229 | 0.464 |

## Concordância entre métricas
| scope | bias | arch | with_random | stat | value | IC95 |
|---|---|---|---|---|---|---|
| global | all | all | True | tau_fid_vs_ref | 0.527 | [0.47, 0.59] |
| global | all | all | True | tau_within_fid | 0.453 | [0.37, 0.54] |
| global | all | all | True | tau_within_ref | 0.897 | [0.85, 0.93] |
| global | all | all | True | W | 0.748 | [0.70, 0.79] |
| bias | 0.333 | all | True | tau_fid_vs_ref | 0.510 | [0.41, 0.67] |
| bias | 0.333 | all | True | tau_within_fid | 0.300 | [0.08, 0.56] |
| bias | 0.333 | all | True | tau_within_ref | 0.880 | [0.76, 0.98] |
| bias | 0.333 | all | True | W | 0.726 | [0.65, 0.83] |
| bias | 0.700 | all | True | tau_fid_vs_ref | 0.540 | [0.39, 0.64] |
| bias | 0.700 | all | True | tau_within_fid | 0.420 | [0.24, 0.60] |
| bias | 0.700 | all | True | tau_within_ref | 0.960 | [0.80, 0.98] |
| bias | 0.700 | all | True | W | 0.761 | [0.66, 0.82] |
| bias | 0.750 | all | True | tau_fid_vs_ref | 0.680 | [0.55, 0.76] |
| bias | 0.750 | all | True | tau_within_fid | 0.540 | [0.34, 0.68] |
| bias | 0.750 | all | True | tau_within_ref | 0.860 | [0.76, 0.96] |
| bias | 0.750 | all | True | W | 0.834 | [0.76, 0.89] |
| bias | 0.800 | all | True | tau_fid_vs_ref | 0.670 | [0.56, 0.77] |
| bias | 0.800 | all | True | tau_within_fid | 0.420 | [0.24, 0.64] |
| bias | 0.800 | all | True | tau_within_ref | 0.880 | [0.76, 0.98] |
| bias | 0.800 | all | True | W | 0.805 | [0.71, 0.88] |
| bias | 0.850 | all | True | tau_fid_vs_ref | 0.390 | [0.23, 0.55] |
| bias | 0.850 | all | True | tau_within_fid | 0.540 | [0.30, 0.74] |
| bias | 0.850 | all | True | tau_within_ref | 0.880 | [0.82, 1.00] |
| bias | 0.850 | all | True | W | 0.682 | [0.58, 0.79] |
| bias | 0.900 | all | True | tau_fid_vs_ref | 0.370 | [0.22, 0.53] |
| bias | 0.900 | all | True | tau_within_fid | 0.500 | [0.26, 0.68] |
| bias | 0.900 | all | True | tau_within_ref | 0.920 | [0.80, 0.98] |
| bias | 0.900 | all | True | W | 0.676 | [0.57, 0.78] |
| arch | all | GCN | True | tau_fid_vs_ref | 0.527 | [0.47, 0.59] |
| arch | all | GCN | True | tau_within_fid | 0.453 | [0.37, 0.54] |
| arch | all | GCN | True | tau_within_ref | 0.897 | [0.85, 0.93] |
| arch | all | GCN | True | W | 0.748 | [0.70, 0.79] |
| global | all | all | False | tau_fid_vs_ref | 0.339 | [0.25, 0.45] |
| global | all | all | False | tau_within_fid | 0.294 | [0.18, 0.44] |
| global | all | all | False | tau_within_ref | 0.872 | [0.81, 0.93] |
| global | all | all | False | W | 0.603 | [0.54, 0.68] |
| bias | 0.333 | all | False | tau_fid_vs_ref | 0.233 | [0.10, 0.52] |
| bias | 0.333 | all | False | tau_within_fid | -0.067 | [-0.33, 0.37] |
| bias | 0.333 | all | False | tau_within_ref | 0.800 | [0.60, 0.97] |
| bias | 0.333 | all | False | W | 0.492 | [0.38, 0.70] |
| bias | 0.700 | all | False | tau_fid_vs_ref | 0.317 | [0.07, 0.53] |
| bias | 0.700 | all | False | tau_within_fid | 0.167 | [-0.03, 0.47] |
| bias | 0.700 | all | False | tau_within_ref | 1.000 | [0.77, 1.00] |
| bias | 0.700 | all | False | W | 0.590 | [0.44, 0.72] |
| bias | 0.750 | all | False | tau_fid_vs_ref | 0.550 | [0.33, 0.67] |
| bias | 0.750 | all | False | tau_within_fid | 0.267 | [-0.03, 0.57] |
| bias | 0.750 | all | False | tau_within_ref | 0.833 | [0.67, 1.00] |
| bias | 0.750 | all | False | W | 0.712 | [0.56, 0.82] |
| bias | 0.800 | all | False | tau_fid_vs_ref | 0.583 | [0.40, 0.73] |
| bias | 0.800 | all | False | tau_within_fid | 0.233 | [-0.03, 0.60] |
| bias | 0.800 | all | False | tau_within_ref | 0.867 | [0.70, 1.00] |
| bias | 0.800 | all | False | W | 0.715 | [0.58, 0.85] |
| bias | 0.850 | all | False | tau_fid_vs_ref | 0.183 | [-0.07, 0.43] |
| bias | 0.850 | all | False | tau_within_fid | 0.633 | [0.20, 0.87] |
| bias | 0.850 | all | False | tau_within_ref | 0.800 | [0.70, 1.00] |
| bias | 0.850 | all | False | W | 0.562 | [0.38, 0.73] |
| bias | 0.900 | all | False | tau_fid_vs_ref | 0.167 | [-0.05, 0.42] |
| bias | 0.900 | all | False | tau_within_fid | 0.533 | [0.27, 0.77] |
| bias | 0.900 | all | False | tau_within_ref | 0.933 | [0.77, 1.00] |
| bias | 0.900 | all | False | W | 0.545 | [0.40, 0.71] |
| arch | all | GCN | False | tau_fid_vs_ref | 0.339 | [0.25, 0.45] |
| arch | all | GCN | False | tau_within_fid | 0.294 | [0.18, 0.44] |
| arch | all | GCN | False | tau_within_ref | 0.872 | [0.81, 0.93] |
| arch | all | GCN | False | W | 0.603 | [0.54, 0.68] |

## Atalho x concordância (por modelo)
| with_random | x | y | spearman | p_nominal | n | spearman_medio_dentro_de_b | n_b_com_variacao |
|---|---|---|---|---|---|---|---|
| False | base_follow | tau_fid_vs_ref | -0.144 | 0.273 | 60 | 0.095 | 5 |
| False | base_follow | tau_within_fid | 0.433 | 0.001 | 60 | 0.208 | 5 |
| False | base_follow | tau_within_ref | 0.087 | 0.510 | 60 | nan | 5 |
| False | base_follow | W | -0.031 | 0.815 | 60 | 0.136 | 5 |
| False | gap | tau_fid_vs_ref | -0.047 | 0.724 | 60 | 0.175 | 6 |
| False | gap | tau_within_fid | 0.494 | 0.000 | 60 | 0.216 | 6 |
| False | gap | tau_within_ref | 0.000 | 0.999 | 60 | nan | 6 |
| False | gap | W | 0.060 | 0.648 | 60 | 0.193 | 6 |
| True | base_follow | tau_fid_vs_ref | -0.299 | 0.020 | 60 | 0.122 | 5 |
| True | base_follow | tau_within_fid | 0.234 | 0.072 | 60 | 0.173 | 5 |
| True | base_follow | tau_within_ref | 0.099 | 0.453 | 60 | 0.208 | 5 |
| True | base_follow | W | -0.172 | 0.188 | 60 | 0.217 | 5 |
| True | gap | tau_fid_vs_ref | -0.204 | 0.118 | 60 | 0.171 | 6 |
| True | gap | tau_within_fid | 0.312 | 0.015 | 60 | 0.134 | 6 |
| True | gap | tau_within_ref | 0.009 | 0.946 | 60 | 0.116 | 6 |
| True | gap | W | -0.074 | 0.572 | 60 | 0.220 | 6 |

## Métricas por explicador
| bias | explainer | fid_plus | fid_minus | auroc | precision_k |
|---|---|---|---|---|---|
| 0.333 | GNNExplainer | 0.534 | 0.466 | 0.724 | 0.498 |
| 0.333 | IntegratedGradients | 0.550 | 0.432 | 0.854 | 0.741 |
| 0.333 | PGExplainer | 0.484 | 0.454 | 0.720 | 0.646 |
| 0.333 | Random | 0.511 | 0.508 | 0.504 | 0.256 |
| 0.333 | Saliency | 0.542 | 0.426 | 0.898 | 0.779 |
| 0.700 | GNNExplainer | 0.475 | 0.423 | 0.716 | 0.487 |
| 0.700 | IntegratedGradients | 0.481 | 0.405 | 0.828 | 0.699 |
| 0.700 | PGExplainer | 0.435 | 0.423 | 0.719 | 0.628 |
| 0.700 | Random | 0.461 | 0.460 | 0.504 | 0.256 |
| 0.700 | Saliency | 0.470 | 0.412 | 0.860 | 0.733 |
| 0.750 | GNNExplainer | 0.495 | 0.465 | 0.727 | 0.520 |
| 0.750 | IntegratedGradients | 0.504 | 0.453 | 0.885 | 0.768 |
| 0.750 | PGExplainer | 0.484 | 0.462 | 0.705 | 0.627 |
| 0.750 | Random | 0.482 | 0.481 | 0.504 | 0.256 |
| 0.750 | Saliency | 0.496 | 0.458 | 0.858 | 0.748 |
| 0.800 | GNNExplainer | 0.411 | 0.391 | 0.630 | 0.421 |
| 0.800 | IntegratedGradients | 0.420 | 0.376 | 0.819 | 0.706 |
| 0.800 | PGExplainer | 0.378 | 0.405 | 0.419 | 0.338 |
| 0.800 | Random | 0.405 | 0.404 | 0.504 | 0.256 |
| 0.800 | Saliency | 0.410 | 0.374 | 0.857 | 0.735 |
| 0.850 | GNNExplainer | 0.377 | 0.357 | 0.612 | 0.413 |
| 0.850 | IntegratedGradients | 0.379 | 0.344 | 0.728 | 0.601 |
| 0.850 | PGExplainer | 0.365 | 0.355 | 0.780 | 0.672 |
| 0.850 | Random | 0.367 | 0.366 | 0.504 | 0.256 |
| 0.850 | Saliency | 0.374 | 0.355 | 0.823 | 0.677 |
| 0.900 | GNNExplainer | 0.373 | 0.343 | 0.550 | 0.327 |
| 0.900 | IntegratedGradients | 0.380 | 0.311 | 0.612 | 0.476 |
| 0.900 | PGExplainer | 0.333 | 0.345 | 0.569 | 0.425 |
| 0.900 | Random | 0.362 | 0.360 | 0.504 | 0.256 |
| 0.900 | Saliency | 0.377 | 0.332 | 0.760 | 0.609 |

## Sanidade
| explainer | auroc | constant_mask | time_s |
|---|---|---|---|
| GNNExplainer | 0.660 | 0.000 | 0.987 |
| IntegratedGradients | 0.788 | 0.000 | 0.500 |
| PGExplainer | 0.652 | 0.000 | 0.006 |
| Random | 0.504 | 0.000 | 0.000 |
| Saliency | 0.843 | 0.000 | 0.016 |

## Desvio padrão por fonte de semente
| fonte | explainer | fid_plus | fid_minus | auroc | precision_k |
|---|---|---|---|---|---|
| sd_semente_explicador | GNNExplainer | 0.001 | 0.002 | 0.006 | 0.006 |
| sd_semente_explicador | IntegratedGradients | nan | nan | nan | nan |
| sd_semente_explicador | PGExplainer | 0.004 | 0.004 | 0.051 | 0.052 |
| sd_semente_explicador | Random | 0.002 | 0.002 | 0.013 | 0.005 |
| sd_semente_explicador | Saliency | nan | nan | nan | nan |
| sd_semente_modelo | GNNExplainer | 0.036 | 0.032 | 0.045 | 0.051 |
| sd_semente_modelo | IntegratedGradients | 0.036 | 0.039 | 0.043 | 0.051 |
| sd_semente_modelo | PGExplainer | 0.048 | 0.041 | 0.221 | 0.223 |
| sd_semente_modelo | Random | 0.027 | 0.027 | 0.000 | 0.000 |
| sd_semente_modelo | Saliency | 0.034 | 0.037 | 0.037 | 0.050 |

# Análise por mecanismo (usa a base x usa o motivo)

Modelos com pelo menos 15 instâncias em cada grupo: 30 de 60.

## H1: concordância entre métricas
| com_aleatorio | estatistica | usa_motivo | usa_base | diferenca | ic_baixo | ic_alto | n_modelos |
|---|---|---|---|---|---|---|---|
| False | tau_fid_vs_ref | 0.561 | -0.233 | -0.794 | -0.989 | -0.606 | 30 |
| False | tau_within_fid | 0.544 | 0.278 | -0.267 | -0.522 | -0.056 | 30 |
| False | tau_within_ref | 0.844 | 0.844 | 0.000 | -0.078 | 0.078 | 30 |
| False | W | 0.758 | 0.271 | -0.487 | -0.599 | -0.369 | 30 |
| True | tau_fid_vs_ref | 0.653 | -0.200 | -0.853 | -1.013 | -0.697 | 30 |
| True | tau_within_fid | 0.560 | 0.147 | -0.413 | -0.600 | -0.233 | 30 |
| True | tau_within_ref | 0.873 | 0.840 | -0.033 | -0.093 | 0.027 | 30 |
| True | W | 0.824 | 0.271 | -0.553 | -0.642 | -0.460 | 30 |

## H2: IG x Saliency
| contraste | valor | ic_baixo | ic_alto | n_modelos |
|---|---|---|---|---|
| Δauroc(IG) - Δauroc(Saliency) | -0.466 | -0.521 | -0.409 | 30 |

## Por explicador
| explainer | metrica | usa_motivo | usa_base | diferenca | ic_baixo | ic_alto | n_modelos |
|---|---|---|---|---|---|---|---|
| GNNExplainer | fid_plus | 0.385 | 0.208 | -0.178 | -0.305 | -0.060 | 30 |
| GNNExplainer | fid_minus | 0.352 | 0.199 | -0.153 | -0.291 | -0.028 | 30 |
| GNNExplainer | auroc | 0.679 | 0.334 | -0.345 | -0.379 | -0.309 | 30 |
| GNNExplainer | precision_k | 0.465 | 0.161 | -0.304 | -0.333 | -0.272 | 30 |
| GNNExplainer | top_motif | 0.465 | 0.161 | -0.304 | -0.332 | -0.275 | 30 |
| GNNExplainer | top_base | 0.495 | 0.812 | 0.317 | 0.287 | 0.348 | 30 |
| GNNExplainer | top_bridge | 0.040 | 0.027 | -0.013 | -0.018 | -0.007 | 30 |
| GNNExplainer | auroc_region_base | 0.339 | 0.671 | 0.332 | 0.295 | 0.370 | 30 |
| PGExplainer | fid_plus | 0.347 | 0.191 | -0.155 | -0.279 | -0.037 | 30 |
| PGExplainer | fid_minus | 0.362 | 0.198 | -0.164 | -0.298 | -0.030 | 30 |
| PGExplainer | auroc | 0.565 | 0.574 | 0.009 | -0.056 | 0.067 | 30 |
| PGExplainer | precision_k | 0.466 | 0.440 | -0.026 | -0.091 | 0.039 | 30 |
| PGExplainer | top_motif | 0.466 | 0.440 | -0.026 | -0.090 | 0.036 | 30 |
| PGExplainer | top_base | 0.499 | 0.516 | 0.018 | -0.044 | 0.085 | 30 |
| PGExplainer | top_bridge | 0.035 | 0.043 | 0.008 | -0.004 | 0.021 | 30 |
| PGExplainer | auroc_region_base | 0.429 | 0.422 | -0.007 | -0.065 | 0.054 | 30 |
| IntegratedGradients | fid_plus | 0.394 | 0.208 | -0.186 | -0.309 | -0.068 | 30 |
| IntegratedGradients | fid_minus | 0.327 | 0.190 | -0.137 | -0.272 | -0.017 | 30 |
| IntegratedGradients | auroc | 0.859 | 0.294 | -0.565 | -0.606 | -0.525 | 30 |
| IntegratedGradients | precision_k | 0.737 | 0.180 | -0.557 | -0.598 | -0.512 | 30 |
| IntegratedGradients | top_motif | 0.737 | 0.180 | -0.557 | -0.597 | -0.515 | 30 |
| IntegratedGradients | top_base | 0.230 | 0.783 | 0.553 | 0.502 | 0.604 | 30 |
| IntegratedGradients | top_bridge | 0.033 | 0.036 | 0.003 | -0.008 | 0.016 | 30 |
| IntegratedGradients | auroc_region_base | 0.189 | 0.709 | 0.520 | 0.476 | 0.564 | 30 |
| Saliency | fid_plus | 0.390 | 0.194 | -0.196 | -0.335 | -0.076 | 30 |
| Saliency | fid_minus | 0.339 | 0.202 | -0.137 | -0.271 | -0.015 | 30 |
| Saliency | auroc | 0.842 | 0.743 | -0.100 | -0.146 | -0.057 | 30 |
| Saliency | precision_k | 0.715 | 0.576 | -0.139 | -0.187 | -0.093 | 30 |
| Saliency | top_motif | 0.715 | 0.576 | -0.139 | -0.183 | -0.091 | 30 |
| Saliency | top_base | 0.245 | 0.373 | 0.128 | 0.075 | 0.180 | 30 |
| Saliency | top_bridge | 0.040 | 0.051 | 0.011 | -0.001 | 0.024 | 30 |
| Saliency | auroc_region_base | 0.176 | 0.271 | 0.096 | 0.052 | 0.144 | 30 |
| Random | fid_plus | 0.374 | 0.201 | -0.174 | -0.312 | -0.045 | 30 |
| Random | fid_minus | 0.373 | 0.199 | -0.173 | -0.308 | -0.041 | 30 |
| Random | auroc | 0.504 | 0.501 | -0.002 | -0.007 | 0.002 | 30 |
| Random | precision_k | 0.257 | 0.270 | 0.013 | -0.004 | 0.031 | 30 |
| Random | top_motif | 0.257 | 0.270 | 0.013 | -0.003 | 0.031 | 30 |
| Random | top_base | 0.701 | 0.683 | -0.017 | -0.037 | 0.002 | 30 |
| Random | top_bridge | 0.042 | 0.046 | 0.004 | 0.001 | 0.007 | 30 |
| Random | auroc_region_base | 0.497 | 0.499 | 0.003 | -0.002 | 0.007 | 30 |