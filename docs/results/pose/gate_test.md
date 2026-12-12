## Overall (test set)
| run                              |    n |   acc |   bacc |    f1 |   precision |   recall |   auc |   auc_pab |    ap |   recall@fpr0.1 |
|:---------------------------------|-----:|------:|-------:|------:|------------:|---------:|------:|----------:|------:|----------------:|
| opt_transformer_motion-depth_ens | 3816 | 0.884 |  0.872 | 0.804 |       0.768 |    0.844 | 0.934 |     0.872 | 0.834 |           0.845 |
| pose_tf_motion-depth_ens         | 3816 | 0.882 |  0.871 | 0.802 |       0.762 |    0.846 | 0.934 |     0.871 | 0.832 |           0.841 |
| pose_tf_motion-depth-pose_ens    | 3816 | 0.888 |  0.867 | 0.805 |       0.789 |    0.82  | 0.936 |     0.867 | 0.838 |           0.838 |
| gate1_md_ens                     | 3816 | 0.872 |  0.869 | 0.791 |       0.732 |    0.86  | 0.934 |     0.869 | 0.841 |           0.84  |
| gate1_mdp_ens                    | 3816 | 0.886 |  0.869 | 0.804 |       0.779 |    0.831 | 0.934 |     0.869 | 0.846 |           0.841 |
| gatelr_md_ens                    | 3816 | 0.88  |  0.868 | 0.797 |       0.759 |    0.84  | 0.935 |     0.868 | 0.836 |           0.837 |
| gatelr_mdp_ens                   | 3816 | 0.884 |  0.872 | 0.804 |       0.767 |    0.844 | 0.937 |     0.872 | 0.845 |           0.843 |

## AUC by time-to-event (frames before crossing; 30 fps)
| run                              |   tte_30-40 |   tte_41-50 |   tte_51-60 |
|:---------------------------------|------------:|------------:|------------:|
| opt_transformer_motion-depth_ens |       0.947 |       0.939 |       0.916 |
| pose_tf_motion-depth_ens         |       0.947 |       0.939 |       0.915 |
| pose_tf_motion-depth-pose_ens    |       0.95  |       0.939 |       0.917 |
| gate1_md_ens                     |       0.948 |       0.939 |       0.912 |
| gate1_mdp_ens                    |       0.949 |       0.939 |       0.913 |
| gatelr_md_ens                    |       0.949 |       0.941 |       0.916 |
| gatelr_mdp_ens                   |       0.951 |       0.941 |       0.917 |

## Visible vs occluded samples
| run                              |   visible_auc |   visible_f1 |   occluded_auc |   occluded_f1 |
|:---------------------------------|--------------:|-------------:|---------------:|--------------:|
| opt_transformer_motion-depth_ens |         0.938 |        0.795 |          0.921 |         0.82  |
| pose_tf_motion-depth_ens         |         0.937 |        0.796 |          0.922 |         0.813 |
| pose_tf_motion-depth-pose_ens    |         0.939 |        0.798 |          0.922 |         0.817 |
| gate1_md_ens                     |         0.938 |        0.787 |          0.92  |         0.799 |
| gate1_mdp_ens                    |         0.938 |        0.801 |          0.92  |         0.81  |
| gatelr_md_ens                    |         0.94  |        0.794 |          0.921 |         0.803 |
| gatelr_mdp_ens                   |         0.941 |        0.803 |          0.922 |         0.805 |

auc = ROC-AUC on probabilities; auc_pab = AUC on rounded predictions (PAB/PCPA paper convention).
