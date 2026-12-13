# Paired bootstrap vs `fair_motion-depth_s*`

3816 test samples from 636 pedestrians, 2000 pedestrian-level resamples. diff = run - base; p two-sided, uncorrected.

| run | acc | Δacc [95% CI] | p | f1 | Δf1 [95% CI] | p | auc | Δauc [95% CI] | p | ap | Δap [95% CI] | p |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fair_motion-depth_s* (base) | 0.880 | | | 0.797 | | | 0.931 | | | 0.833 | | |
| smooth_motion-depth-pose_s* | 0.880 | +0.001 [-0.002, +0.003] | 0.69 | 0.796 | -0.001 [-0.007, +0.003] | 0.65 | 0.932 | +0.001 [-0.001, +0.002] | 0.32 | 0.836 | +0.003 [-0.002, +0.008] | 0.31 |
