# Error analysis: `opt_transformer_motion-depth_ens` (test set)

3816 samples, 442 errors (274 false alarms, 168 missed crossings), error rate 11.6%.

## By pedestrian height (px)

| bin | samples | % crossing | error rate | share of all errors | false alarms | missed | AUC opt_transformer_motion-depth_ens | AUC pose_only_stgcn_ens | AUC stack_md+stgcn |
|---|---|---|---|---|---|---|---|---|---|
| [0, 50) | 42 | 83% | 66.7% | 6% | 6 | 22 | 0.335 | 0.804 | 0.322 |
| [50, 80) | 547 | 30% | 4.4% | 5% | 11 | 13 | 0.984 | 0.588 | 0.982 |
| [80, 120) | 1164 | 15% | 6.9% | 18% | 50 | 30 | 0.938 | 0.627 | 0.939 |
| [120, 200) | 1260 | 31% | 9.6% | 27% | 74 | 47 | 0.937 | 0.690 | 0.939 |
| [200, 2000) | 803 | 39% | 23.5% | 43% | 133 | 56 | 0.845 | 0.629 | 0.847 |

## By pedestrian motion (body heights/s)

| bin | samples | % crossing | error rate | share of all errors | false alarms | missed | AUC opt_transformer_motion-depth_ens | AUC pose_only_stgcn_ens | AUC stack_md+stgcn |
|---|---|---|---|---|---|---|---|---|---|
| [0.0, 0.15) | 522 | 84% | 16.5% | 19% | 56 | 30 | 0.716 | 0.391 | 0.706 |
| [0.15, 0.3) | 291 | 64% | 28.9% | 19% | 59 | 25 | 0.764 | 0.525 | 0.768 |
| [0.3, 0.5) | 424 | 46% | 17.7% | 17% | 58 | 17 | 0.895 | 0.647 | 0.898 |
| [0.5, 1.0) | 859 | 20% | 9.9% | 19% | 49 | 36 | 0.933 | 0.683 | 0.935 |
| [1.0, 100.0) | 1720 | 5% | 6.5% | 25% | 52 | 60 | 0.736 | 0.604 | 0.737 |

## By ego speed (km/h)

| bin | samples | % crossing | error rate | share of all errors | false alarms | missed | AUC opt_transformer_motion-depth_ens | AUC pose_only_stgcn_ens | AUC stack_md+stgcn |
|---|---|---|---|---|---|---|---|---|---|
| stopped (<1) | 949 | 79% | 17.5% | 38% | 133 | 33 | 0.768 | 0.474 | 0.773 |
| 1-10 | 462 | 36% | 24.2% | 25% | 82 | 30 | 0.848 | 0.584 | 0.852 |
| 10-25 | 1335 | 9% | 9.3% | 28% | 59 | 65 | 0.838 | 0.567 | 0.838 |
| >25 | 1070 | 4% | 3.7% | 9% | 0 | 40 | 0.760 | 0.655 | 0.764 |

## By occluded in window

| bin | samples | % crossing | error rate | share of all errors | false alarms | missed | AUC opt_transformer_motion-depth_ens | AUC pose_only_stgcn_ens | AUC stack_md+stgcn |
|---|---|---|---|---|---|---|---|---|---|
| no | 2722 | 26% | 11.1% | 69% | 192 | 111 | 0.938 | 0.660 | 0.939 |
| yes | 1094 | 34% | 12.7% | 31% | 82 | 57 | 0.921 | 0.644 | 0.923 |

## By time to event (frames)

| bin | samples | % crossing | error rate | share of all errors | false alarms | missed | AUC opt_transformer_motion-depth_ens | AUC pose_only_stgcn_ens | AUC stack_md+stgcn |
|---|---|---|---|---|---|---|---|---|---|
| 30-40 | 1272 | 28% | 10.5% | 30% | 77 | 56 | 0.947 | 0.680 | 0.949 |
| 41-50 | 1272 | 28% | 10.8% | 31% | 84 | 53 | 0.939 | 0.643 | 0.939 |
| 51-60 | 1272 | 28% | 13.5% | 39% | 113 | 59 | 0.916 | 0.656 | 0.918 |

