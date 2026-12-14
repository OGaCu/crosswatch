# Context features on the cloud GPU (seeds 0,1,2, same as opt_transformer_motion-depth)

| run                |   seeds | val_f1        | val_auc       | test_acc      | test_f1       | test_auc      | test_auc_pab   | ens_test                      |
|:-------------------|--------:|:--------------|:--------------|:--------------|:--------------|:--------------|:---------------|:------------------------------|
| cloud_motion-depth |       3 | 0.712 ± 0.002 | 0.887 ± 0.003 | 0.882 ± 0.002 | 0.799 ± 0.005 | 0.933 ± 0.002 | 0.867 ± 0.006  | 0.884 / 0.804 / 0.934 / 0.872 |
| cloud_traffic      |       3 | 0.743 ± 0.017 | 0.923 ± 0.005 | 0.886 ± 0.005 | 0.816 ± 0.004 | 0.947 ± 0.005 | 0.890 ± 0.004  | 0.898 / 0.832 / 0.950 / 0.898 |
| cloud_traffic_traj |       3 | 0.733 ± 0.002 | 0.921 ± 0.004 | 0.882 ± 0.012 | 0.809 ± 0.014 | 0.945 ± 0.006 | 0.884 ± 0.009  | 0.896 / 0.823 / 0.949 / 0.885 |
| cloud_final        |       3 | 0.743 ± 0.010 | 0.924 ± 0.001 | 0.882 ± 0.017 | 0.815 ± 0.019 | 0.949 ± 0.003 | 0.892 ± 0.008  | 0.900 / 0.830 / 0.951 / 0.890 |
| cloud_final_ego    |       3 | 0.750 ± 0.009 | 0.927 ± 0.001 | 0.891 ± 0.001 | 0.821 ± 0.003 | 0.950 ± 0.003 | 0.890 ± 0.003  | 0.892 / 0.825 / 0.952 / 0.895 |

ens_test = seed ensemble on test: acc / F1 / AUC / auc_pab

| run | seeds | input dims | params | model ms / prediction, batch 1 | batch 256 |
|---|---|---|---|---|---|
| cloud_motion-depth | 3 | {'motion': 9, 'depth': 8} | 140,983 | 7.53 | 0.0292 |
| cloud_final | 3 | {'motion': 9, 'depth': 8, 'traffic': 16, 'pdm': 6} | 148,021 | 8.56 | 0.0339 |
| cloud_final_ego | 3 | {'motion': 9, 'depth': 8, 'traffic': 16, 'ego': 9, 'pdm': 6} | 148,743 | 8.96 | 0.0358 |

Traffic + pdm features from annotations: 0.44 ms per prediction (CPU, cuda run).
Excluded: detection/tracking and depth (shared by all models); a deployed traffic-light detector.

## Ensemble vs motion+depth (same seeds), pedestrian bootstrap, 95% CI

| run | Δacc | ΔF1 | stopped-car acc | false alarms / misses |
|---|---|---|---|---|
| motion+depth | – | – | 0.825 | 274 / 168 |
| + traffic | +0.014 [-0.001, +0.028] | +0.028 [+0.005, +0.051] | 0.876 | 281 / 109 |
| + traffic + traj-aux | +0.012 [-0.002, +0.026] | +0.019 [-0.002, +0.041] | 0.878 | 247 / 150 |
| + traffic + traj-aux + pdm (final) | +0.016 [+0.001, +0.031] | +0.026 [+0.002, +0.052] | 0.886 | 238 / 144 |
| + ego | +0.008 [-0.004, +0.021] | +0.021 [+0.002, +0.043] | 0.851 | 308 / 104 |

Inference: the final model adds 1.0 ms per prediction at batch 1 (7.5 → 8.6 ms, 3-seed ensemble on an L4), +14%;
at batch 256 0.029 → 0.034 ms. Building traffic + pdm features adds 0.44 ms on the CPU. Parameters +5% (141k → 148k).
