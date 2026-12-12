## Overall (test set)
| run                                 |    n |   acc |   bacc |    f1 |   precision |   recall |   auc |   auc_pab |    ap |   recall@fpr0.1 |
|:------------------------------------|-----:|------:|-------:|------:|------------:|---------:|------:|----------:|------:|----------------:|
| opt_transformer_motion-depth_ens    | 3816 | 0.884 |  0.872 | 0.804 |       0.768 |    0.844 | 0.934 |     0.872 | 0.834 |           0.845 |
| pcpa                                | 3816 | 0.82  |  0.833 | 0.73  |       0.633 |    0.86  | 0.906 |     0.833 | 0.797 |           0.785 |
| pose_tf_motion-depth-pose_early_ens | 3816 | 0.878 |  0.868 | 0.796 |       0.753 |    0.845 | 0.932 |     0.868 | 0.856 |           0.84  |
| pose_tf_motion-depth-pose_ens       | 3816 | 0.888 |  0.867 | 0.805 |       0.789 |    0.82  | 0.936 |     0.867 | 0.838 |           0.838 |
| pose_tf_motion-depth_early_ens      | 3816 | 0.886 |  0.873 | 0.806 |       0.771 |    0.845 | 0.933 |     0.873 | 0.843 |           0.847 |
| pose_tf_motion-depth_ens            | 3816 | 0.882 |  0.871 | 0.802 |       0.762 |    0.846 | 0.934 |     0.871 | 0.832 |           0.841 |
| pose_tf_motion-pose_ens             | 3816 | 0.881 |  0.871 | 0.8   |       0.758 |    0.847 | 0.933 |     0.871 | 0.843 |           0.833 |

## AUC by time-to-event (frames before crossing; 30 fps)
| run                                 |   tte_30-40 |   tte_41-50 |   tte_51-60 |
|:------------------------------------|------------:|------------:|------------:|
| opt_transformer_motion-depth_ens    |       0.947 |       0.939 |       0.916 |
| pcpa                                |       0.913 |       0.905 |       0.9   |
| pose_tf_motion-depth-pose_early_ens |       0.95  |       0.938 |       0.907 |
| pose_tf_motion-depth-pose_ens       |       0.95  |       0.939 |       0.917 |
| pose_tf_motion-depth_early_ens      |       0.949 |       0.94  |       0.91  |
| pose_tf_motion-depth_ens            |       0.947 |       0.939 |       0.915 |
| pose_tf_motion-pose_ens             |       0.948 |       0.937 |       0.916 |

## Visible vs occluded samples
| run                                 |   visible_auc |   visible_f1 |   occluded_auc |   occluded_f1 |
|:------------------------------------|--------------:|-------------:|---------------:|--------------:|
| opt_transformer_motion-depth_ens    |         0.938 |        0.795 |          0.921 |         0.82  |
| pcpa                                |         0.916 |        0.725 |          0.88  |         0.739 |
| pose_tf_motion-depth-pose_early_ens |         0.938 |        0.806 |          0.914 |         0.778 |
| pose_tf_motion-depth-pose_ens       |         0.939 |        0.798 |          0.922 |         0.817 |
| pose_tf_motion-depth_early_ens      |         0.936 |        0.81  |          0.921 |         0.8   |
| pose_tf_motion-depth_ens            |         0.937 |        0.796 |          0.922 |         0.813 |
| pose_tf_motion-pose_ens             |         0.936 |        0.795 |          0.922 |         0.81  |

auc = ROC-AUC on probabilities; auc_pab = AUC on rounded predictions (PAB/PCPA paper convention).
