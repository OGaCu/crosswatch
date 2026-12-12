# Paired bootstrap vs `kd_md_a05_ens`

3816 test samples from 636 pedestrians, 2000 pedestrian-level resamples. diff = run - base; p two-sided, uncorrected.

| run | acc | Δacc [95% CI] | p | f1 | Δf1 [95% CI] | p | auc | Δauc [95% CI] | p | ap | Δap [95% CI] | p |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| kd_md_a05_ens (base) | 0.881 | | | 0.804 | | | 0.932 | | | 0.833 | | |
| kd_pose_a05_ens | 0.888 | +0.008 [-0.002, +0.018] | 0.14 | 0.807 | +0.002 [-0.015, +0.019] | 0.79 | 0.934 | +0.001 [-0.000, +0.003] | 0.06 | 0.834 | +0.001 [-0.006, +0.006] | 0.84 |
