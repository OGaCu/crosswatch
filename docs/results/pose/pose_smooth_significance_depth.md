# Paired bootstrap vs `fair_motion-depth-pose_s*`

3816 test samples from 636 pedestrians, 2000 pedestrian-level resamples. diff = run - base; p two-sided, uncorrected.

| run | acc | Δacc [95% CI] | p | f1 | Δf1 [95% CI] | p | auc | Δauc [95% CI] | p | ap | Δap [95% CI] | p |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fair_motion-depth-pose_s* (base) | 0.876 | | | 0.792 | | | 0.930 | | | 0.834 | | |
| smooth_motion-depth-pose_s* | 0.880 | +0.004 [+0.001, +0.006] | 0.00 | 0.796 | +0.004 [+0.001, +0.007] | 0.02 | 0.932 | +0.002 [+0.001, +0.003] | 0.00 | 0.836 | +0.002 [-0.001, +0.005] | 0.13 |
