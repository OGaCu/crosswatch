## Overall (test set)
| run                                 |    n |   acc |   bacc |    f1 |   precision |   recall |   auc |   auc_pab |    ap |   recall@fpr0.1 |
|:------------------------------------|-----:|------:|-------:|------:|------------:|---------:|------:|----------:|------:|----------------:|
| opt_transformer_motion-depth_ens    | 3816 | 0.884 |  0.872 | 0.804 |       0.768 |    0.844 | 0.934 |     0.872 | 0.834 |           0.845 |
| pose_abl_arms_ens                   | 3816 | 0.884 |  0.871 | 0.804 |       0.769 |    0.842 | 0.934 |     0.871 | 0.838 |           0.842 |
| pose_abl_feet_ens                   | 3816 | 0.885 |  0.872 | 0.805 |       0.771 |    0.842 | 0.936 |     0.872 | 0.841 |           0.843 |
| pose_abl_head_ens                   | 3816 | 0.882 |  0.872 | 0.801 |       0.759 |    0.849 | 0.934 |     0.872 | 0.836 |           0.84  |
| pose_abl_intent-vel_early_ens       | 3816 | 0.878 |  0.87  | 0.798 |       0.749 |    0.853 | 0.931 |     0.87  | 0.846 |           0.838 |
| pose_abl_intent-vel_ens             | 3816 | 0.88  |  0.874 | 0.801 |       0.749 |    0.861 | 0.936 |     0.874 | 0.836 |           0.835 |
| pose_abl_intent_early_ens           | 3816 | 0.882 |  0.876 | 0.805 |       0.755 |    0.861 | 0.936 |     0.876 | 0.849 |           0.855 |
| pose_abl_intent_ens                 | 3816 | 0.883 |  0.872 | 0.803 |       0.765 |    0.845 | 0.934 |     0.872 | 0.836 |           0.844 |
| pose_abl_torso_ens                  | 3816 | 0.883 |  0.866 | 0.799 |       0.771 |    0.829 | 0.935 |     0.866 | 0.832 |           0.835 |
| pose_tf_motion-depth-pose_early_ens | 3816 | 0.878 |  0.868 | 0.796 |       0.753 |    0.845 | 0.932 |     0.868 | 0.856 |           0.84  |
| pose_tf_motion-depth-pose_ens       | 3816 | 0.888 |  0.867 | 0.805 |       0.789 |    0.82  | 0.936 |     0.867 | 0.838 |           0.838 |
| pose_tf_motion-depth_early_ens      | 3816 | 0.886 |  0.873 | 0.806 |       0.771 |    0.845 | 0.933 |     0.873 | 0.843 |           0.847 |
| pose_tf_motion-depth_ens            | 3816 | 0.882 |  0.871 | 0.802 |       0.762 |    0.846 | 0.934 |     0.871 | 0.832 |           0.841 |

## AUC by time-to-event (frames before crossing; 30 fps)
| run                                 |   tte_30-40 |   tte_41-50 |   tte_51-60 |
|:------------------------------------|------------:|------------:|------------:|
| opt_transformer_motion-depth_ens    |       0.947 |       0.939 |       0.916 |
| pose_abl_arms_ens                   |       0.947 |       0.938 |       0.916 |
| pose_abl_feet_ens                   |       0.948 |       0.94  |       0.918 |
| pose_abl_head_ens                   |       0.946 |       0.939 |       0.916 |
| pose_abl_intent-vel_early_ens       |       0.949 |       0.937 |       0.905 |
| pose_abl_intent-vel_ens             |       0.949 |       0.94  |       0.917 |
| pose_abl_intent_early_ens           |       0.951 |       0.942 |       0.911 |
| pose_abl_intent_ens                 |       0.946 |       0.938 |       0.916 |
| pose_abl_torso_ens                  |       0.948 |       0.939 |       0.916 |
| pose_tf_motion-depth-pose_early_ens |       0.95  |       0.938 |       0.907 |
| pose_tf_motion-depth-pose_ens       |       0.95  |       0.939 |       0.917 |
| pose_tf_motion-depth_early_ens      |       0.949 |       0.94  |       0.91  |
| pose_tf_motion-depth_ens            |       0.947 |       0.939 |       0.915 |

## Visible vs occluded samples
| run                                 |   visible_auc |   visible_f1 |   occluded_auc |   occluded_f1 |
|:------------------------------------|--------------:|-------------:|---------------:|--------------:|
| opt_transformer_motion-depth_ens    |         0.938 |        0.795 |          0.921 |         0.82  |
| pose_abl_arms_ens                   |         0.936 |        0.797 |          0.922 |         0.818 |
| pose_abl_feet_ens                   |         0.939 |        0.795 |          0.923 |         0.824 |
| pose_abl_head_ens                   |         0.936 |        0.796 |          0.923 |         0.811 |
| pose_abl_intent-vel_early_ens       |         0.934 |        0.803 |          0.921 |         0.789 |
| pose_abl_intent-vel_ens             |         0.938 |        0.8   |          0.926 |         0.804 |
| pose_abl_intent_early_ens           |         0.942 |        0.814 |          0.917 |         0.788 |
| pose_abl_intent_ens                 |         0.937 |        0.792 |          0.922 |         0.825 |
| pose_abl_torso_ens                  |         0.938 |        0.789 |          0.923 |         0.817 |
| pose_tf_motion-depth-pose_early_ens |         0.938 |        0.806 |          0.914 |         0.778 |
| pose_tf_motion-depth-pose_ens       |         0.939 |        0.798 |          0.922 |         0.817 |
| pose_tf_motion-depth_early_ens      |         0.936 |        0.81  |          0.921 |         0.8   |
| pose_tf_motion-depth_ens            |         0.937 |        0.796 |          0.922 |         0.813 |

auc = ROC-AUC on probabilities; auc_pab = AUC on rounded predictions (PAB/PCPA paper convention).
