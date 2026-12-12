## Overall (test set)
| run                              |    n |   acc |   bacc |    f1 |   precision |   recall |   auc |   auc_pab |    ap |   recall@fpr0.1 |
|:---------------------------------|-----:|------:|-------:|------:|------------:|---------:|------:|----------:|------:|----------------:|
| opt_transformer_motion-depth_ens | 3816 | 0.884 |  0.872 | 0.804 |       0.768 |    0.844 | 0.934 |     0.872 | 0.834 |           0.845 |
| pose_only_tf_ens                 | 3816 | 0.603 |  0.573 | 0.418 |       0.356 |    0.506 | 0.629 |     0.573 | 0.42  |           0.246 |
| pose_only_stgcn_ens              | 3816 | 0.547 |  0.61  | 0.484 |       0.356 |    0.754 | 0.66  |     0.61  | 0.424 |           0.24  |
| stack_md                         | 3816 | 0.884 |  0.872 | 0.804 |       0.768 |    0.844 | 0.934 |     0.872 | 0.834 |           0.845 |
| stack_md+mdgru                   | 3816 | 0.88  |  0.863 | 0.795 |       0.768 |    0.823 | 0.934 |     0.863 | 0.838 |           0.827 |
| stack_md+posetf                  | 3816 | 0.881 |  0.868 | 0.799 |       0.763 |    0.838 | 0.936 |     0.868 | 0.862 |           0.833 |
| stack_md+stgcn                   | 3816 | 0.886 |  0.872 | 0.806 |       0.773 |    0.841 | 0.935 |     0.872 | 0.852 |           0.842 |
| stack_md+stgcn+posetf            | 3816 | 0.882 |  0.868 | 0.799 |       0.764 |    0.838 | 0.936 |     0.868 | 0.864 |           0.835 |
| stack_md+mdgru+stgcn             | 3816 | 0.879 |  0.867 | 0.796 |       0.759 |    0.838 | 0.935 |     0.867 | 0.856 |           0.833 |

## AUC by time-to-event (frames before crossing; 30 fps)
| run                              |   tte_30-40 |   tte_41-50 |   tte_51-60 |
|:---------------------------------|------------:|------------:|------------:|
| opt_transformer_motion-depth_ens |       0.947 |       0.939 |       0.916 |
| pose_only_tf_ens                 |       0.632 |       0.634 |       0.621 |
| pose_only_stgcn_ens              |       0.68  |       0.643 |       0.656 |
| stack_md                         |       0.947 |       0.939 |       0.916 |
| stack_md+mdgru                   |       0.948 |       0.939 |       0.914 |
| stack_md+posetf                  |       0.95  |       0.94  |       0.917 |
| stack_md+stgcn                   |       0.949 |       0.939 |       0.918 |
| stack_md+stgcn+posetf            |       0.95  |       0.94  |       0.918 |
| stack_md+mdgru+stgcn             |       0.949 |       0.94  |       0.916 |

## Visible vs occluded samples
| run                              |   visible_auc |   visible_f1 |   occluded_auc |   occluded_f1 |
|:---------------------------------|--------------:|-------------:|---------------:|--------------:|
| opt_transformer_motion-depth_ens |         0.938 |        0.795 |          0.921 |         0.82  |
| pose_only_tf_ens                 |         0.62  |        0.376 |          0.636 |         0.502 |
| pose_only_stgcn_ens              |         0.66  |        0.461 |          0.644 |         0.527 |
| stack_md                         |         0.938 |        0.795 |          0.921 |         0.82  |
| stack_md+mdgru                   |         0.938 |        0.79  |          0.92  |         0.804 |
| stack_md+posetf                  |         0.939 |        0.796 |          0.924 |         0.804 |
| stack_md+stgcn                   |         0.939 |        0.799 |          0.923 |         0.818 |
| stack_md+stgcn+posetf            |         0.94  |        0.797 |          0.924 |         0.804 |
| stack_md+mdgru+stgcn             |         0.939 |        0.792 |          0.921 |         0.805 |

auc = ROC-AUC on probabilities; auc_pab = AUC on rounded predictions (PAB/PCPA paper convention).
