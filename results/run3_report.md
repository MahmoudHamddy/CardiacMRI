# Cardiac MRI v3: baseline vs robust_fixed vs robust_random (full run, 50 test patients)

## Robustness (mean Dice of RV, myo, LV; EF mean absolute error in points)
| condition           |   Dice_baseline |   Dice_robust_fixed |   Dice_robust_random |   EF_MAE_baseline |   EF_MAE_robust_fixed |   EF_MAE_robust_random |   change_robust_fixed |   change_robust_random |
|:--------------------|----------------:|--------------------:|---------------------:|------------------:|----------------------:|-----------------------:|----------------------:|-----------------------:|
| clean               |           0.908 |               0.906 |                0.902 |             2.492 |                 2.507 |                  2.133 |                -0.002 |                 -0.006 |
| noise_low           |           0.894 |               0.903 |                0.899 |             2.99  |                 2.564 |                  2.507 |                 0.009 |                  0.006 |
| noise_high_unseen   |           0.444 |               0.892 |                0.885 |            23.925 |                 2.917 |                  3.244 |                 0.448 |                  0.441 |
| bias_field          |           0.908 |               0.906 |                0.903 |             2.547 |                 2.438 |                  2.059 |                -0.002 |                 -0.005 |
| ghost_every4        |           0.395 |               0.804 |                0.8   |            21.717 |                 4.243 |                  7.003 |                 0.409 |                  0.405 |
| ghost_every3_unseen |           0.013 |               0.103 |                0.549 |            29.976 |                22.608 |                 15.632 |                 0.09  |                  0.536 |
| ghost_cols_unseen   |           0.586 |               0.78  |                0.756 |            10.745 |                 4.705 |                  5.073 |                 0.194 |                  0.17  |
| low_res             |           0.902 |               0.903 |                0.897 |             3.085 |                 2.451 |                  2.858 |                 0.001 |                 -0.004 |
| gamma_dark          |           0.903 |               0.901 |                0.896 |             2.495 |                 2.33  |                  2.321 |                -0.003 |                 -0.007 |
| gamma_bright        |           0.904 |               0.901 |                0.895 |             2.474 |                 3.06  |                  2.877 |                -0.003 |                 -0.009 |

## Deployment gate
robust_fixed: DEPLOY; robust_random: HOLD (clean performance dropped; )

## Ghosting detector (input check)
| condition           |   median_score |   flagged_pct |
|:--------------------|---------------:|--------------:|
| clean               |          0.02  |             0 |
| noise_low           |          0.019 |             0 |
| noise_high_unseen   |          0.018 |             0 |
| bias_field          |          0.018 |             0 |
| ghost_every4        |          0.273 |           100 |
| ghost_every3_unseen |          0.235 |           100 |
| ghost_cols_unseen   |          0.293 |           100 |
| low_res             |          0.019 |             0 |
| gamma_dark          |          0.02  |             2 |
| gamma_bright        |          0.018 |             0 |

## Catching failures (mean Dice < 0.8)
| model         | method                           |   failures |   caught_pct |   false_alarm_pct |
|:--------------|:---------------------------------|-----------:|-------------:|------------------:|
| baseline      | MC dropout uncertainty           |        393 |         21.1 |               8.9 |
| baseline      | plausibility check (output)      |        393 |         49.6 |               0   |
| baseline      | ghosting detector (input)        |        393 |         72.5 |               2.8 |
| baseline      | plausibility + ghosting detector |        393 |         84.7 |               2.8 |
| baseline      | all three                        |        393 |         91.6 |              11.2 |
| robust_fixed  | MC dropout uncertainty           |        194 |         42.8 |              15.9 |
| robust_fixed  | plausibility check (output)      |        194 |         37.6 |               0   |
| robust_fixed  | ghosting detector (input)        |        194 |         94.3 |              14.8 |
| robust_fixed  | plausibility + ghosting detector |        194 |         94.3 |              14.8 |
| robust_fixed  | all three                        |        194 |         94.3 |              23   |
| robust_random | MC dropout uncertainty           |        224 |         79   |              16.4 |
| robust_random | plausibility check (output)      |        224 |          8.5 |               0   |
| robust_random | ghosting detector (input)        |        224 |         86.2 |              14   |
| robust_random | plausibility + ghosting detector |        224 |         86.2 |              14   |
| robust_random | all three                        |        224 |         86.2 |              20.6 |

## Clean-scan Dice per structure
| model         |    RV |   myocardium |    LV |
|:--------------|------:|-------------:|------:|
| baseline      | 0.909 |        0.88  | 0.936 |
| robust_fixed  | 0.906 |        0.878 | 0.934 |
| robust_random | 0.895 |        0.876 | 0.936 |

## Dice by slice position (clean)
| position           |   baseline |   robust_fixed |   robust_random |
|:-------------------|-----------:|---------------:|----------------:|
| first third (base) |      0.902 |          0.895 |           0.887 |
| last third (apex)  |      0.768 |          0.758 |           0.751 |
| middle third       |      0.907 |          0.904 |           0.904 |