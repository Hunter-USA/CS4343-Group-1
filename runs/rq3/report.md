# RQ3 report

- features: `features/fma_small`
- split: `test`
- budget: 40,000 optimizer steps per run, evaluated every 2,000 steps
- seeds: [1, 2, 3]
- model: `models/model_regularized_time_pool.py:GenreCNN` {'spatial_dropout': 0.1, 'freq_mask': 24, 'time_mask': 20}

## Per length

| length_s | segments_per_track | n_seeds | test_track_acc_mean | test_track_acc_std | test_track_macro_f1_mean | test_track_macro_f1_std | val_track_macro_f1_mean | best_step_mean | sec_per_eval_mean |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 30 | 3 | 0.5133 | 0.0130 | 0.5050 | 0.0157 | 0.5802 | 35333.3333 | 17.8833 |
| 2 | 15 | 3 | 0.5463 | 0.0065 | 0.5363 | 0.0098 | 0.5984 | 36666.6667 | 18.6833 |
| 3 | 10 | 3 | 0.5421 | 0.0051 | 0.5320 | 0.0078 | 0.6092 | 30000.0000 | 20.0333 |
| 5 | 6 | 3 | 0.5429 | 0.0106 | 0.5347 | 0.0080 | 0.6178 | 31333.3333 | 24.3833 |
| 10 | 3 | 3 | 0.5367 | 0.0064 | 0.5297 | 0.0077 | 0.6185 | 34666.6667 | 36.1167 |
| 15 | 2 | 3 | 0.5350 | 0.0033 | 0.5256 | 0.0042 | 0.6216 | 28666.6667 | 50.5500 |
| 30 | 1 | 3 | 0.5096 | 0.0179 | 0.4933 | 0.0124 | 0.6101 | 27333.3333 | 98.4000 |

## Paired tests vs the reference length (same test tracks, matched seed)

| length_s | n | delta_acc | delta_macro_f1 | delta_macro_f1_lo | delta_macro_f1_hi | mcnemar_p_min | n_significant |
|---|---|---|---|---|---|---|---|
| 1 | 3 | -0.0288 | -0.0273 | -0.0634 | 0.0098 | 0.0017 | 1 |
| 2 | 3 | 0.0042 | 0.0041 | -0.0260 | 0.0378 | 0.7520 | 0 |
| 5 | 3 | 0.0008 | 0.0024 | -0.0361 | 0.0346 | 0.3817 | 0 |
| 10 | 3 | -0.0054 | -0.0026 | -0.0391 | 0.0333 | 0.3824 | 0 |
| 15 | 3 | -0.0071 | -0.0064 | -0.0455 | 0.0318 | 0.3553 | 0 |
| 30 | 3 | -0.0325 | -0.0391 | -0.0748 | -0.0018 | 0.0060 | 2 |

`n_significant` counts seeds where McNemar p < 0.05 against the 3s reference.

## Figures

- `length_curve.png`
- `per_genre_f1.png`
- `aggregate/aggregation.csv`, `aggregate/kcurve.csv` (inference-time ablation, from `python rq3.py aggregate`)
