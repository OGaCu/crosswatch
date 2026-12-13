# Temporal consistency of the keypoints (test set)

Jitter = distance of a joint from the midpoint of its previous and next positions, in box heights (median over joints seen in 3 consecutive frames). Annotated PIE box centre, for reference: 0.0014.

| keypoints | joints present | 1-frame dropouts | jitter median | jitter p90 | jitter px | joint step / frame | head | torso | arms | feet |
|---|---|---|---|---|---|---|---|---|---|---|
| raw | 0.760 | 0.021 | 0.0153 | 0.0816 | 2.08 | 0.0219 | 0.0117 | 0.0151 | 0.0200 | 0.0163 |
| swap | 0.760 | 0.021 | 0.0151 | 0.0727 | 2.05 | 0.0217 | 0.0117 | 0.0150 | 0.0199 | 0.0159 |
| swap+fill | 0.783 | 0.000 | 0.0148 | 0.0750 | 1.99 | 0.0222 | 0.0112 | 0.0149 | 0.0193 | 0.0158 |
| swap+fill+sg | 0.783 | 0.000 | 0.0080 | 0.0411 | 1.07 | 0.0170 | 0.0064 | 0.0078 | 0.0108 | 0.0083 |

Jitter median by pedestrian height (box heights):

| keypoints | 0-80 px | 80-120 px | 120-200 px | 200-10000 px |
|---|---|---|---|---|
| raw | 0.0301 | 0.0210 | 0.0131 | 0.0078 |
| swap | 0.0289 | 0.0206 | 0.0130 | 0.0078 |
| swap+fill | 0.0267 | 0.0199 | 0.0128 | 0.0077 |
| swap+fill+sg | 0.0149 | 0.0108 | 0.0068 | 0.0042 |
