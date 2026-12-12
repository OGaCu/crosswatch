# Paired bootstrap vs `stack_md+mdgru`

3816 test samples from 636 pedestrians, 2000 pedestrian-level resamples. diff = run - base; p two-sided, uncorrected.

| run | acc | Δacc [95% CI] | p | f1 | Δf1 [95% CI] | p | auc | Δauc [95% CI] | p | ap | Δap [95% CI] | p |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| stack_md+mdgru (base) | 0.880 | | | 0.795 | | | 0.934 | | | 0.838 | | |
| stack_md+mdgru+stgcn | 0.879 | -0.001 [-0.005, +0.003] | 0.72 | 0.796 | +0.002 [-0.005, +0.009] | 0.63 | 0.935 | +0.002 [+0.000, +0.003] | 0.04 | 0.856 | +0.018 [+0.002, +0.034] | 0.01 |
