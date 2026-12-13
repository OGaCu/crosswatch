# Paired bootstrap vs `fair_motion_s*`

3816 test samples from 636 pedestrians, 2000 pedestrian-level resamples. diff = run - base; p two-sided, uncorrected.

| run | acc | Δacc [95% CI] | p | f1 | Δf1 [95% CI] | p | auc | Δauc [95% CI] | p | ap | Δap [95% CI] | p |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fair_motion_s* (base) | 0.873 | | | 0.790 | | | 0.930 | | | 0.835 | | |
| smooth_motion-pose_s* | 0.876 | +0.003 [-0.002, +0.007] | 0.23 | 0.793 | +0.002 [-0.005, +0.009] | 0.52 | 0.934 | +0.004 [+0.001, +0.007] | 0.00 | 0.842 | +0.007 [-0.004, +0.017] | 0.24 |
| smooth_motion-depth-pose_s* | 0.880 | +0.007 [+0.003, +0.012] | 0.00 | 0.796 | +0.006 [-0.001, +0.013] | 0.12 | 0.932 | +0.002 [-0.000, +0.005] | 0.08 | 0.836 | +0.001 [-0.006, +0.008] | 0.80 |
