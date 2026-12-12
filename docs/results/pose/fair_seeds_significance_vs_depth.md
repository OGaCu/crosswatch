# Paired bootstrap vs `fair_motion-depth_s*`

3816 test samples from 636 pedestrians, 2000 pedestrian-level resamples. diff = run - base; p two-sided, uncorrected.

| run | acc | Δacc [95% CI] | p | f1 | Δf1 [95% CI] | p | auc | Δauc [95% CI] | p | ap | Δap [95% CI] | p |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fair_motion-depth_s* (base) | 0.880 | | | 0.797 | | | 0.931 | | | 0.833 | | |
| fair_motion-pose_s* | 0.875 | -0.004 [-0.009, +0.000] | 0.05 | 0.791 | -0.006 [-0.015, +0.001] | 0.09 | 0.932 | +0.001 [-0.002, +0.004] | 0.53 | 0.839 | +0.006 [-0.005, +0.016] | 0.38 |
| fair_motion-depth-pose_s* | 0.876 | -0.003 [-0.006, -0.001] | 0.01 | 0.792 | -0.005 [-0.010, -0.001] | 0.02 | 0.930 | -0.001 [-0.003, +0.001] | 0.21 | 0.834 | +0.001 [-0.004, +0.006] | 0.79 |
