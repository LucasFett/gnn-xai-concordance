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
| global | all | all | True | tau_fid_vs_ref | 0.612 | [0.56, 0.67] |
| global | all | all | True | tau_within_fid | 0.603 | [0.50, 0.69] |
| global | all | all | True | tau_within_ref | 0.860 | [0.80, 0.92] |
| global | all | all | True | W | 0.826 | [0.78, 0.86] |
| bias | 0.333 | all | True | tau_fid_vs_ref | 0.630 | [0.56, 0.75] |
| bias | 0.333 | all | True | tau_within_fid | 0.660 | [0.48, 0.78] |
| bias | 0.333 | all | True | tau_within_ref | 0.840 | [0.70, 0.96] |
| bias | 0.333 | all | True | W | 0.851 | [0.80, 0.91] |
| bias | 0.700 | all | True | tau_fid_vs_ref | 0.660 | [0.54, 0.75] |
| bias | 0.700 | all | True | tau_within_fid | 0.620 | [0.40, 0.78] |
| bias | 0.700 | all | True | tau_within_ref | 0.780 | [0.60, 0.90] |
| bias | 0.700 | all | True | W | 0.845 | [0.77, 0.90] |
| bias | 0.750 | all | True | tau_fid_vs_ref | 0.560 | [0.45, 0.69] |
| bias | 0.750 | all | True | tau_within_fid | 0.520 | [0.28, 0.74] |
| bias | 0.750 | all | True | tau_within_ref | 0.880 | [0.76, 1.00] |
| bias | 0.750 | all | True | W | 0.797 | [0.72, 0.87] |
| bias | 0.800 | all | True | tau_fid_vs_ref | 0.720 | [0.60, 0.81] |
| bias | 0.800 | all | True | tau_within_fid | 0.580 | [0.38, 0.74] |
| bias | 0.800 | all | True | tau_within_ref | 0.920 | [0.76, 0.98] |
| bias | 0.800 | all | True | W | 0.872 | [0.78, 0.92] |
| bias | 0.850 | all | True | tau_fid_vs_ref | 0.560 | [0.40, 0.69] |
| bias | 0.850 | all | True | tau_within_fid | 0.680 | [0.46, 0.86] |
| bias | 0.850 | all | True | tau_within_ref | 0.920 | [0.78, 1.00] |
| bias | 0.850 | all | True | W | 0.814 | [0.71, 0.89] |
| bias | 0.900 | all | True | tau_fid_vs_ref | 0.540 | [0.35, 0.69] |
| bias | 0.900 | all | True | tau_within_fid | 0.560 | [0.32, 0.80] |
| bias | 0.900 | all | True | tau_within_ref | 0.820 | [0.72, 0.96] |
| bias | 0.900 | all | True | W | 0.779 | [0.65, 0.89] |
| arch | all | GCN | True | tau_fid_vs_ref | 0.612 | [0.56, 0.67] |
| arch | all | GCN | True | tau_within_fid | 0.603 | [0.50, 0.69] |
| arch | all | GCN | True | tau_within_ref | 0.860 | [0.80, 0.92] |
| arch | all | GCN | True | W | 0.826 | [0.78, 0.86] |
| global | all | all | False | tau_fid_vs_ref | 0.592 | [0.53, 0.66] |
| global | all | all | False | tau_within_fid | 0.650 | [0.54, 0.73] |
| global | all | all | False | tau_within_ref | 0.928 | [0.88, 0.97] |
| global | all | all | False | W | 0.824 | [0.78, 0.86] |
| bias | 0.333 | all | False | tau_fid_vs_ref | 0.600 | [0.53, 0.72] |
| bias | 0.333 | all | False | tau_within_fid | 0.700 | [0.50, 0.83] |
| bias | 0.333 | all | False | tau_within_ref | 0.933 | [0.83, 1.00] |
| bias | 0.333 | all | False | W | 0.845 | [0.80, 0.89] |
| bias | 0.700 | all | False | tau_fid_vs_ref | 0.667 | [0.53, 0.75] |
| bias | 0.700 | all | False | tau_within_fid | 0.633 | [0.47, 0.77] |
| bias | 0.700 | all | False | tau_within_ref | 0.867 | [0.70, 1.00] |
| bias | 0.700 | all | False | W | 0.860 | [0.78, 0.90] |
| bias | 0.750 | all | False | tau_fid_vs_ref | 0.567 | [0.47, 0.73] |
| bias | 0.750 | all | False | tau_within_fid | 0.533 | [0.30, 0.80] |
| bias | 0.750 | all | False | tau_within_ref | 0.933 | [0.83, 1.00] |
| bias | 0.750 | all | False | W | 0.807 | [0.73, 0.89] |
| bias | 0.800 | all | False | tau_fid_vs_ref | 0.717 | [0.58, 0.80] |
| bias | 0.800 | all | False | tau_within_fid | 0.667 | [0.40, 0.77] |
| bias | 0.800 | all | False | tau_within_ref | 0.967 | [0.83, 1.00] |
| bias | 0.800 | all | False | W | 0.878 | [0.79, 0.91] |
| bias | 0.850 | all | False | tau_fid_vs_ref | 0.483 | [0.33, 0.63] |
| bias | 0.850 | all | False | tau_within_fid | 0.733 | [0.57, 0.90] |
| bias | 0.850 | all | False | tau_within_ref | 0.933 | [0.80, 1.00] |
| bias | 0.850 | all | False | W | 0.780 | [0.69, 0.86] |
| bias | 0.900 | all | False | tau_fid_vs_ref | 0.517 | [0.28, 0.70] |
| bias | 0.900 | all | False | tau_within_fid | 0.633 | [0.37, 0.87] |
| bias | 0.900 | all | False | tau_within_ref | 0.933 | [0.83, 1.00] |
| bias | 0.900 | all | False | W | 0.773 | [0.61, 0.89] |
| arch | all | GCN | False | tau_fid_vs_ref | 0.592 | [0.53, 0.66] |
| arch | all | GCN | False | tau_within_fid | 0.650 | [0.54, 0.73] |
| arch | all | GCN | False | tau_within_ref | 0.928 | [0.88, 0.97] |
| arch | all | GCN | False | W | 0.824 | [0.78, 0.86] |

## Atalho x concordância (por modelo)
| with_random | x | y | spearman | p_nominal | n | spearman_medio_dentro_de_b | n_b_com_variacao |
|---|---|---|---|---|---|---|---|
| False | base_follow | tau_fid_vs_ref | -0.033 | 0.803 | 60 | 0.059 | 5 |
| False | base_follow | tau_within_fid | 0.115 | 0.380 | 60 | 0.114 | 5 |
| False | base_follow | tau_within_ref | 0.028 | 0.829 | 60 | -0.039 | 5 |
| False | base_follow | W | -0.021 | 0.872 | 60 | 0.066 | 5 |
| False | gap | tau_fid_vs_ref | -0.047 | 0.723 | 60 | 0.071 | 6 |
| False | gap | tau_within_fid | 0.113 | 0.389 | 60 | 0.205 | 6 |
| False | gap | tau_within_ref | 0.040 | 0.764 | 60 | -0.069 | 6 |
| False | gap | W | -0.044 | 0.741 | 60 | 0.086 | 6 |
| True | base_follow | tau_fid_vs_ref | -0.038 | 0.775 | 60 | 0.039 | 5 |
| True | base_follow | tau_within_fid | 0.050 | 0.703 | 60 | 0.088 | 5 |
| True | base_follow | tau_within_ref | 0.040 | 0.762 | 60 | 0.106 | 5 |
| True | base_follow | W | -0.013 | 0.920 | 60 | 0.027 | 5 |
| True | gap | tau_fid_vs_ref | -0.070 | 0.594 | 60 | 0.024 | 6 |
| True | gap | tau_within_fid | 0.043 | 0.745 | 60 | 0.123 | 6 |
| True | gap | tau_within_ref | 0.071 | 0.587 | 60 | 0.040 | 6 |
| True | gap | W | -0.046 | 0.725 | 60 | 0.024 | 6 |

## Métricas por explicador
| bias | explainer | fid_plus | fid_minus | auroc | precision_k |
|---|---|---|---|---|---|
| 0.333 | GNNExplainer | 0.502 | 0.507 | 0.473 | 0.278 |
| 0.333 | IntegratedGradients | 0.556 | 0.417 | 0.778 | 0.635 |
| 0.333 | PGExplainer | 0.420 | 0.512 | 0.363 | 0.267 |
| 0.333 | Random | 0.511 | 0.508 | 0.504 | 0.256 |
| 0.333 | Saliency | 0.538 | 0.426 | 0.904 | 0.764 |
| 0.700 | GNNExplainer | 0.459 | 0.455 | 0.476 | 0.267 |
| 0.700 | IntegratedGradients | 0.487 | 0.406 | 0.754 | 0.597 |
| 0.700 | PGExplainer | 0.397 | 0.456 | 0.382 | 0.281 |
| 0.700 | Random | 0.461 | 0.460 | 0.504 | 0.256 |
| 0.700 | Saliency | 0.472 | 0.409 | 0.836 | 0.655 |
| 0.750 | GNNExplainer | 0.483 | 0.483 | 0.525 | 0.311 |
| 0.750 | IntegratedGradients | 0.505 | 0.454 | 0.788 | 0.649 |
| 0.750 | PGExplainer | 0.456 | 0.485 | 0.360 | 0.260 |
| 0.750 | Random | 0.482 | 0.481 | 0.504 | 0.256 |
| 0.750 | Saliency | 0.499 | 0.453 | 0.892 | 0.753 |
| 0.800 | GNNExplainer | 0.410 | 0.403 | 0.502 | 0.296 |
| 0.800 | IntegratedGradients | 0.423 | 0.377 | 0.746 | 0.597 |
| 0.800 | PGExplainer | 0.372 | 0.406 | 0.296 | 0.209 |
| 0.800 | Random | 0.405 | 0.404 | 0.504 | 0.256 |
| 0.800 | Saliency | 0.413 | 0.374 | 0.854 | 0.693 |
| 0.850 | GNNExplainer | 0.365 | 0.366 | 0.495 | 0.270 |
| 0.850 | IntegratedGradients | 0.389 | 0.341 | 0.670 | 0.526 |
| 0.850 | PGExplainer | 0.350 | 0.368 | 0.434 | 0.328 |
| 0.850 | Random | 0.367 | 0.366 | 0.504 | 0.256 |
| 0.850 | Saliency | 0.373 | 0.351 | 0.810 | 0.653 |
| 0.900 | GNNExplainer | 0.364 | 0.350 | 0.464 | 0.260 |
| 0.900 | IntegratedGradients | 0.385 | 0.314 | 0.580 | 0.457 |
| 0.900 | PGExplainer | 0.317 | 0.357 | 0.362 | 0.257 |
| 0.900 | Random | 0.362 | 0.360 | 0.504 | 0.256 |
| 0.900 | Saliency | 0.371 | 0.315 | 0.824 | 0.664 |

## Sanidade
| explainer | auroc | constant_mask | time_s |
|---|---|---|---|
| GNNExplainer | 0.489 | 0.000 | 0.764 |
| IntegratedGradients | 0.720 | 0.000 | 0.389 |
| PGExplainer | 0.366 | 0.000 | 0.004 |
| Random | 0.504 | 0.000 | 0.000 |
| Saliency | 0.853 | 0.000 | 0.012 |

## Desvio padrão por fonte de semente
| fonte | explainer | fid_plus | fid_minus | auroc | precision_k |
|---|---|---|---|---|---|
| sd_semente_explicador | GNNExplainer | 0.002 | 0.002 | 0.009 | 0.009 |
| sd_semente_explicador | IntegratedGradients | nan | nan | nan | nan |
| sd_semente_explicador | PGExplainer | 0.004 | 0.004 | 0.054 | 0.050 |
| sd_semente_explicador | Random | 0.002 | 0.002 | 0.013 | 0.005 |
| sd_semente_explicador | Saliency | nan | nan | nan | nan |
| sd_semente_modelo | GNNExplainer | 0.031 | 0.030 | 0.053 | 0.045 |
| sd_semente_modelo | IntegratedGradients | 0.034 | 0.040 | 0.038 | 0.038 |
| sd_semente_modelo | PGExplainer | 0.044 | 0.034 | 0.175 | 0.168 |
| sd_semente_modelo | Random | 0.027 | 0.027 | 0.000 | 0.000 |
| sd_semente_modelo | Saliency | 0.032 | 0.039 | 0.048 | 0.063 |

# Análise por mecanismo (usa a base x usa o motivo)

Modelos com pelo menos 15 instâncias em cada grupo: 30 de 60.

## H1: concordância entre métricas
| com_aleatorio | estatistica | usa_motivo | usa_base | diferenca | ic_baixo | ic_alto | n_modelos |
|---|---|---|---|---|---|---|---|
| False | tau_fid_vs_ref | 0.694 | -0.139 | -0.833 | -0.972 | -0.694 | 30 |
| False | tau_within_fid | 0.722 | 0.256 | -0.467 | -0.622 | -0.311 | 30 |
| False | tau_within_ref | 0.900 | 0.844 | -0.056 | -0.133 | 0.022 | 30 |
| False | W | 0.863 | 0.302 | -0.560 | -0.640 | -0.467 | 30 |
| True | tau_fid_vs_ref | 0.717 | -0.080 | -0.797 | -0.917 | -0.667 | 30 |
| True | tau_within_fid | 0.713 | 0.127 | -0.587 | -0.733 | -0.440 | 30 |
| True | tau_within_ref | 0.887 | 0.780 | -0.107 | -0.207 | -0.000 | 30 |
| True | W | 0.878 | 0.306 | -0.572 | -0.646 | -0.487 | 30 |

## H2: IG x Saliency
| contraste | valor | ic_baixo | ic_alto | n_modelos |
|---|---|---|---|---|
| Δauroc(IG) - Δauroc(Saliency) | -0.346 | -0.399 | -0.291 | 30 |

## Por explicador
| explainer | metrica | usa_motivo | usa_base | diferenca | ic_baixo | ic_alto | n_modelos |
|---|---|---|---|---|---|---|---|
| GNNExplainer | fid_plus | 0.374 | 0.204 | -0.170 | -0.300 | -0.049 | 30 |
| GNNExplainer | fid_minus | 0.369 | 0.199 | -0.170 | -0.307 | -0.052 | 30 |
| GNNExplainer | auroc | 0.485 | 0.462 | -0.023 | -0.067 | 0.014 | 30 |
| GNNExplainer | precision_k | 0.279 | 0.255 | -0.024 | -0.059 | 0.008 | 30 |
| GNNExplainer | top_motif | 0.279 | 0.255 | -0.024 | -0.058 | 0.010 | 30 |
| GNNExplainer | top_base | 0.672 | 0.693 | 0.021 | -0.013 | 0.056 | 30 |
| GNNExplainer | top_bridge | 0.049 | 0.052 | 0.003 | -0.001 | 0.007 | 30 |
| GNNExplainer | auroc_region_base | 0.517 | 0.534 | 0.017 | -0.020 | 0.057 | 30 |
| PGExplainer | fid_plus | 0.329 | 0.192 | -0.137 | -0.270 | -0.012 | 30 |
| PGExplainer | fid_minus | 0.374 | 0.199 | -0.175 | -0.307 | -0.043 | 30 |
| PGExplainer | auroc | 0.328 | 0.441 | 0.113 | 0.056 | 0.167 | 30 |
| PGExplainer | precision_k | 0.238 | 0.322 | 0.084 | 0.022 | 0.142 | 30 |
| PGExplainer | top_motif | 0.238 | 0.322 | 0.084 | 0.020 | 0.152 | 30 |
| PGExplainer | top_base | 0.739 | 0.653 | -0.085 | -0.149 | -0.029 | 30 |
| PGExplainer | top_bridge | 0.023 | 0.025 | 0.002 | -0.007 | 0.011 | 30 |
| PGExplainer | auroc_region_base | 0.669 | 0.564 | -0.106 | -0.159 | -0.052 | 30 |
| IntegratedGradients | fid_plus | 0.398 | 0.218 | -0.180 | -0.304 | -0.061 | 30 |
| IntegratedGradients | fid_minus | 0.332 | 0.182 | -0.150 | -0.281 | -0.029 | 30 |
| IntegratedGradients | auroc | 0.775 | 0.317 | -0.458 | -0.499 | -0.416 | 30 |
| IntegratedGradients | precision_k | 0.638 | 0.218 | -0.419 | -0.460 | -0.379 | 30 |
| IntegratedGradients | top_motif | 0.638 | 0.218 | -0.419 | -0.459 | -0.379 | 30 |
| IntegratedGradients | top_base | 0.314 | 0.728 | 0.414 | 0.368 | 0.458 | 30 |
| IntegratedGradients | top_bridge | 0.048 | 0.054 | 0.006 | -0.008 | 0.018 | 30 |
| IntegratedGradients | auroc_region_base | 0.278 | 0.678 | 0.400 | 0.356 | 0.444 | 30 |
| Saliency | fid_plus | 0.389 | 0.193 | -0.196 | -0.332 | -0.075 | 30 |
| Saliency | fid_minus | 0.327 | 0.197 | -0.130 | -0.270 | -0.004 | 30 |
| Saliency | auroc | 0.856 | 0.743 | -0.113 | -0.148 | -0.076 | 30 |
| Saliency | precision_k | 0.707 | 0.583 | -0.124 | -0.165 | -0.084 | 30 |
| Saliency | top_motif | 0.707 | 0.583 | -0.124 | -0.165 | -0.080 | 30 |
| Saliency | top_base | 0.188 | 0.327 | 0.139 | 0.095 | 0.182 | 30 |
| Saliency | top_bridge | 0.105 | 0.090 | -0.015 | -0.028 | -0.002 | 30 |
| Saliency | auroc_region_base | 0.131 | 0.242 | 0.111 | 0.075 | 0.146 | 30 |
| Random | fid_plus | 0.374 | 0.201 | -0.174 | -0.312 | -0.045 | 30 |
| Random | fid_minus | 0.373 | 0.199 | -0.173 | -0.308 | -0.041 | 30 |
| Random | auroc | 0.504 | 0.501 | -0.002 | -0.007 | 0.002 | 30 |
| Random | precision_k | 0.257 | 0.270 | 0.013 | -0.004 | 0.031 | 30 |
| Random | top_motif | 0.257 | 0.270 | 0.013 | -0.003 | 0.031 | 30 |
| Random | top_base | 0.701 | 0.683 | -0.017 | -0.037 | 0.002 | 30 |
| Random | top_bridge | 0.042 | 0.046 | 0.004 | 0.001 | 0.007 | 30 |
| Random | auroc_region_base | 0.497 | 0.499 | 0.003 | -0.002 | 0.007 | 30 |