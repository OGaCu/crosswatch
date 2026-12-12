# Paired bootstrap vs `stack_sit_md`

3816 test samples from 636 pedestrians, 2000 pedestrian-level resamples. diff = run - base; p two-sided, uncorrected.

| run | acc | Δacc [95% CI] | p | f1 | Δf1 [95% CI] | p | auc | Δauc [95% CI] | p | ap | Δap [95% CI] | p |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| stack_sit_md (base) | 0.883 | | | 0.808 | | | 0.937 | | | 0.855 | | |
| stack_sit_md+stgcn | 0.885 | +0.002 [-0.001, +0.006] | 0.21 | 0.810 | +0.002 [-0.003, +0.007] | 0.42 | 0.937 | +0.001 [-0.000, +0.002] | 0.16 | 0.856 | +0.001 [-0.006, +0.007] | 0.70 |
| stack_sit_md+aux1_stgcn | 0.889 | +0.006 [+0.001, +0.010] | 0.03 | 0.812 | +0.004 [-0.003, +0.012] | 0.26 | 0.936 | -0.000 [-0.001, +0.000] | 0.71 | 0.846 | -0.009 [-0.021, +0.002] | 0.17 |
