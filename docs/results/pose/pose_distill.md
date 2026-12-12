## Overall (test set)
| run                              |    n |   acc |   bacc |    f1 |   precision |   recall |   auc |   auc_pab |    ap |   recall@fpr0.1 |
|:---------------------------------|-----:|------:|-------:|------:|------------:|---------:|------:|----------:|------:|----------------:|
| opt_transformer_motion-depth_ens | 3816 | 0.884 |  0.872 | 0.804 |       0.768 |    0.844 | 0.934 |     0.872 | 0.834 |           0.845 |
| stack_md+stgcn                   | 3816 | 0.886 |  0.872 | 0.806 |       0.773 |    0.841 | 0.935 |     0.872 | 0.852 |           0.842 |
| kd_pose_a05_ens                  | 3816 | 0.888 |  0.87  | 0.807 |       0.787 |    0.827 | 0.934 |     0.87  | 0.834 |           0.847 |
| kd_pose_a10_ens                  | 3816 | 0.89  |  0.868 | 0.808 |       0.799 |    0.817 | 0.935 |     0.868 | 0.834 |           0.842 |
| kd_md_a05_ens                    | 3816 | 0.881 |  0.878 | 0.804 |       0.746 |    0.872 | 0.932 |     0.878 | 0.833 |           0.852 |
| kd_md_a10_ens                    | 3816 | 0.888 |  0.87  | 0.807 |       0.784 |    0.831 | 0.934 |     0.87  | 0.833 |           0.84  |

## AUC by time-to-event (frames before crossing; 30 fps)
| run                              |   tte_30-40 |   tte_41-50 |   tte_51-60 |
|:---------------------------------|------------:|------------:|------------:|
| opt_transformer_motion-depth_ens |       0.947 |       0.939 |       0.916 |
| stack_md+stgcn                   |       0.949 |       0.939 |       0.918 |
| kd_pose_a05_ens                  |       0.946 |       0.939 |       0.917 |
| kd_pose_a10_ens                  |       0.947 |       0.94  |       0.917 |
| kd_md_a05_ens                    |       0.946 |       0.937 |       0.914 |
| kd_md_a10_ens                    |       0.947 |       0.939 |       0.916 |

## Visible vs occluded samples
| run                              |   visible_auc |   visible_f1 |   occluded_auc |   occluded_f1 |
|:---------------------------------|--------------:|-------------:|---------------:|--------------:|
| opt_transformer_motion-depth_ens |         0.938 |        0.795 |          0.921 |         0.82  |
| stack_md+stgcn                   |         0.939 |        0.799 |          0.923 |         0.818 |
| kd_pose_a05_ens                  |         0.937 |        0.802 |          0.921 |         0.815 |
| kd_pose_a10_ens                  |         0.938 |        0.803 |          0.921 |         0.816 |
| kd_md_a05_ens                    |         0.935 |        0.794 |          0.921 |         0.825 |
| kd_md_a10_ens                    |         0.938 |        0.802 |          0.92  |         0.815 |

auc = ROC-AUC on probabilities; auc_pab = AUC on rounded predictions (PAB/PCPA paper convention).
