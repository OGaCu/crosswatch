## Overall (test set)
| run                        |    n |   acc |   bacc |    f1 |   precision |   recall |   auc |   auc_pab |    ap |   recall@fpr0.1 |
|:---------------------------|-----:|------:|-------:|------:|------------:|---------:|------:|----------:|------:|----------------:|
| fair_motion_ens            | 3816 | 0.881 |  0.875 | 0.803 |       0.753 |    0.861 | 0.932 |     0.875 | 0.837 |           0.842 |
| fair_motion-pose_ens       | 3816 | 0.878 |  0.865 | 0.793 |       0.756 |    0.835 | 0.934 |     0.865 | 0.844 |           0.828 |
| fair_motion-depth_ens      | 3816 | 0.882 |  0.871 | 0.801 |       0.763 |    0.844 | 0.933 |     0.871 | 0.833 |           0.841 |
| fair_motion-depth-pose_ens | 3816 | 0.885 |  0.867 | 0.802 |       0.781 |    0.825 | 0.934 |     0.867 | 0.838 |           0.845 |

## AUC by time-to-event (frames before crossing; 30 fps)
| run                        |   tte_30-40 |   tte_41-50 |   tte_51-60 |
|:---------------------------|------------:|------------:|------------:|
| fair_motion_ens            |       0.946 |       0.937 |       0.915 |
| fair_motion-pose_ens       |       0.949 |       0.938 |       0.917 |
| fair_motion-depth_ens      |       0.946 |       0.938 |       0.915 |
| fair_motion-depth-pose_ens |       0.947 |       0.938 |       0.915 |

## Visible vs occluded samples
| run                        |   visible_auc |   visible_f1 |   occluded_auc |   occluded_f1 |
|:---------------------------|--------------:|-------------:|---------------:|--------------:|
| fair_motion_ens            |         0.934 |        0.791 |          0.924 |         0.828 |
| fair_motion-pose_ens       |         0.937 |        0.786 |          0.924 |         0.808 |
| fair_motion-depth_ens      |         0.936 |        0.795 |          0.922 |         0.815 |
| fair_motion-depth-pose_ens |         0.936 |        0.792 |          0.924 |         0.822 |

auc = ROC-AUC on probabilities; auc_pab = AUC on rounded predictions (PAB/PCPA paper convention).
