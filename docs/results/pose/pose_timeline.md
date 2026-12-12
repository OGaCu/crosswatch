# Body language before crossing

74365 observed pedestrian-frames (1653 pedestrians, all splits), 1.0–2.5 s before the PIE event. Per-frame AUC of each cue for crossers vs non-crossers (0.5 = no information; < 0.5 = the cue is lower for crossers).

| seconds before event | frames | box speed | leg motion | stride | facing camera | head turn | lean | looking (PIE label) |
|---|---|---|---|---|---|---|---|---|
| 1.12 | 13224.0 | 0.117 | 0.547 | 0.538 | 0.513 | 0.502 | 0.451 | 0.469 |
| 1.38 | 11570.0 | 0.129 | 0.511 | 0.568 | 0.523 | 0.491 | 0.452 | 0.473 |
| 1.62 | 13224.0 | 0.150 | 0.516 | 0.559 | 0.528 | 0.485 | 0.452 | 0.467 |
| 1.88 | 11566.0 | 0.170 | 0.499 | 0.562 | 0.515 | 0.495 | 0.453 | 0.467 |
| 2.12 | 13220.0 | 0.193 | 0.494 | 0.543 | 0.523 | 0.507 | 0.452 | 0.465 |
| 2.38 | 11561.0 | 0.213 | 0.478 | 0.562 | 0.530 | 0.499 | 0.459 | 0.467 |

Cue means (1.0–2.5 s before the event):

| cue | meaning | non-crossers | crossers |
|---|---|---|---|
| box speed | box-centre speed, body heights / s (trajectory) | 1.226 | 0.411 |
| leg motion | knee + ankle speed relative to the box, box heights / s | 1.338 | 1.509 |
| stride | ankle separation / leg length | 0.516 | 0.607 |
| facing camera | shoulder width / torso length (0 = side-on) | 1.161 | 1.210 |
| head turn | |nose offset from shoulder centre| / shoulder width | 0.653 | 0.615 |
| lean | |shoulder centre - hip centre| x / torso length | 0.171 | 0.148 |
| looking (PIE label) | annotated `look` = looking at traffic | 0.222 | 0.158 |

# Does pose matter more further ahead? (test set, 10 seeds, seed mean ± sd)

| inputs | horizon | AUC | F1 |
|---|---|---|---|
| motion | 1.0-1.3 s | 0.943 ± 0.005 | 0.813 ± 0.014 |
| motion | 1.4-1.7 s | 0.934 ± 0.005 | 0.796 ± 0.016 |
| motion | 1.7-2.0 s | 0.912 ± 0.006 | 0.763 ± 0.018 |
| + pose | 1.0-1.3 s | 0.946 ± 0.003 | 0.813 ± 0.008 |
| + pose | 1.4-1.7 s | 0.936 ± 0.003 | 0.797 ± 0.011 |
| + pose | 1.7-2.0 s | 0.914 ± 0.003 | 0.764 ± 0.010 |
| + depth | 1.0-1.3 s | 0.944 ± 0.003 | 0.818 ± 0.007 |
| + depth | 1.4-1.7 s | 0.936 ± 0.003 | 0.806 ± 0.006 |
| + depth | 1.7-2.0 s | 0.913 ± 0.004 | 0.769 ± 0.006 |
| + depth + pose | 1.0-1.3 s | 0.944 ± 0.006 | 0.811 ± 0.012 |
| + depth + pose | 1.4-1.7 s | 0.935 ± 0.006 | 0.802 ± 0.015 |
| + depth + pose | 1.7-2.0 s | 0.912 ± 0.006 | 0.766 ± 0.016 |
