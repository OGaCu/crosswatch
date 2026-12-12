# Paired bootstrap vs `stack_md+noaux_stgcn`

3816 test samples from 636 pedestrians, 2000 pedestrian-level resamples. diff = run - base; p two-sided, uncorrected.

| run | acc | Δacc [95% CI] | p | f1 | Δf1 [95% CI] | p | auc | Δauc [95% CI] | p | ap | Δap [95% CI] | p |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| stack_md+noaux_stgcn (base) | 0.883 | | | 0.802 | | | 0.933 | | | 0.829 | | |
| stack_md+aux_stgcn | 0.882 | -0.001 [-0.003, +0.001] | 0.49 | 0.801 | -0.001 [-0.004, +0.002] | 0.54 | 0.933 | +0.001 [+0.000, +0.001] | 0.04 | 0.831 | +0.002 [-0.002, +0.008] | 0.40 |
| stack_md+aux1_stgcn | 0.884 | +0.001 [-0.001, +0.003] | 0.57 | 0.804 | +0.001 [-0.002, +0.006] | 0.50 | 0.934 | +0.001 [+0.000, +0.003] | 0.01 | 0.833 | +0.004 [-0.004, +0.015] | 0.32 |
