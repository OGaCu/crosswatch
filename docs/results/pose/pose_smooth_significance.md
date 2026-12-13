# Paired bootstrap vs `fair_motion-pose_s*`

3816 test samples from 636 pedestrians, 2000 pedestrian-level resamples. diff = run - base; p two-sided, uncorrected.

| run | acc | Δacc [95% CI] | p | f1 | Δf1 [95% CI] | p | auc | Δauc [95% CI] | p | ap | Δap [95% CI] | p |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fair_motion-pose_s* (base) | 0.875 | | | 0.791 | | | 0.932 | | | 0.839 | | |
| smooth_motion-pose_s* | 0.876 | +0.000 [-0.002, +0.003] | 0.87 | 0.793 | +0.002 [-0.002, +0.006] | 0.38 | 0.934 | +0.002 [+0.000, +0.003] | 0.00 | 0.842 | +0.003 [-0.000, +0.007] | 0.07 |
