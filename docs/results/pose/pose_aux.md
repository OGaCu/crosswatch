## Overall (test set)
| run                              |    n |   acc |   bacc |    f1 |   precision |   recall |   auc |   auc_pab |    ap |   recall@fpr0.1 |
|:---------------------------------|-----:|------:|-------:|------:|------------:|---------:|------:|----------:|------:|----------------:|
| opt_transformer_motion-depth_ens | 3816 | 0.884 |  0.872 | 0.804 |       0.768 |    0.844 | 0.934 |     0.872 | 0.834 |           0.845 |
| pose_only_stgcn_ens              | 3816 | 0.547 |  0.61  | 0.484 |       0.356 |    0.754 | 0.66  |     0.61  | 0.424 |           0.24  |
| pose_noaux_stgcn_ens             | 3816 | 0.422 |  0.564 | 0.464 |       0.314 |    0.888 | 0.635 |     0.564 | 0.417 |           0.253 |
| pose_aux_stgcn_ens               | 3816 | 0.458 |  0.569 | 0.46  |       0.32  |    0.821 | 0.638 |     0.569 | 0.424 |           0.246 |
| pose_aux1_stgcn_ens              | 3816 | 0.396 |  0.558 | 0.464 |       0.309 |    0.928 | 0.668 |     0.558 | 0.45  |           0.275 |
| stack_md+stgcn                   | 3816 | 0.886 |  0.872 | 0.806 |       0.773 |    0.841 | 0.935 |     0.872 | 0.852 |           0.842 |
| stack_md+noaux_stgcn             | 3816 | 0.883 |  0.871 | 0.802 |       0.766 |    0.842 | 0.933 |     0.871 | 0.829 |           0.836 |
| stack_md+aux_stgcn               | 3816 | 0.882 |  0.87  | 0.801 |       0.764 |    0.842 | 0.933 |     0.87  | 0.831 |           0.842 |
| stack_md+aux1_stgcn              | 3816 | 0.884 |  0.872 | 0.804 |       0.767 |    0.844 | 0.934 |     0.872 | 0.833 |           0.844 |

## AUC by time-to-event (frames before crossing; 30 fps)
| run                              |   tte_30-40 |   tte_41-50 |   tte_51-60 |
|:---------------------------------|------------:|------------:|------------:|
| opt_transformer_motion-depth_ens |       0.947 |       0.939 |       0.916 |
| pose_only_stgcn_ens              |       0.68  |       0.643 |       0.656 |
| pose_noaux_stgcn_ens             |       0.646 |       0.628 |       0.632 |
| pose_aux_stgcn_ens               |       0.652 |       0.633 |       0.631 |
| pose_aux1_stgcn_ens              |       0.689 |       0.66  |       0.655 |
| stack_md+stgcn                   |       0.949 |       0.939 |       0.918 |
| stack_md+noaux_stgcn             |       0.946 |       0.938 |       0.914 |
| stack_md+aux_stgcn               |       0.946 |       0.938 |       0.915 |
| stack_md+aux1_stgcn              |       0.947 |       0.939 |       0.916 |

## Visible vs occluded samples
| run                              |   visible_auc |   visible_f1 |   occluded_auc |   occluded_f1 |
|:---------------------------------|--------------:|-------------:|---------------:|--------------:|
| opt_transformer_motion-depth_ens |         0.938 |        0.795 |          0.921 |         0.82  |
| pose_only_stgcn_ens              |         0.66  |        0.461 |          0.644 |         0.527 |
| pose_noaux_stgcn_ens             |         0.63  |        0.435 |          0.619 |         0.523 |
| pose_aux_stgcn_ens               |         0.625 |        0.429 |          0.641 |         0.521 |
| pose_aux1_stgcn_ens              |         0.667 |        0.439 |          0.653 |         0.517 |
| stack_md+stgcn                   |         0.939 |        0.799 |          0.923 |         0.818 |
| stack_md+noaux_stgcn             |         0.936 |        0.794 |          0.919 |         0.817 |
| stack_md+aux_stgcn               |         0.936 |        0.792 |          0.92  |         0.819 |
| stack_md+aux1_stgcn              |         0.937 |        0.795 |          0.921 |         0.82  |

auc = ROC-AUC on probabilities; auc_pab = AUC on rounded predictions (PAB/PCPA paper convention).
