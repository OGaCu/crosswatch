"""Pose-only spatio-temporal model: a small ST-GCN over the 13-joint skeleton sequence (Yan et al., AAAI 2018).

Input: the `pose` group with all 70 features (CW_POSE_FEATS unset), see crosswatch/pose.py. Per joint and frame the
graph gets 5 channels: x, y (box-normalised, centred), present, vx, vy. The 5 intent features (orientation, lean,
head yaw, stride, wrist raise) are averaged over time and joined after the graph layers.

Training-time augmentation: horizontal flip with p = 0.5 (mirror x, swap left/right joints, negate x-velocity, lean
and head yaw). Crossing intent does not depend on which side of the road the pedestrian is on.

Registered in crosswatch.models.MODELS as "stgcn":
    python scripts/train.py --model stgcn --inputs pose --opt --fusion early --group-drop 0 --seeds 0,1,2 --name ...
"""
import torch
import torch.nn as nn

from . import pose as P

V = len(P.JOINTS)
_J = {j: i for i, j in enumerate(P.JOINTS)}                               # COCO id -> position in our 13 joints
EDGES = [(P.NOSE, P.L_SH), (P.NOSE, P.R_SH), (P.L_SH, P.R_SH), (P.L_SH, P.L_EL), (P.L_EL, P.L_WR),
         (P.R_SH, P.R_EL), (P.R_EL, P.R_WR), (P.L_SH, P.L_HIP), (P.R_SH, P.R_HIP), (P.L_HIP, P.R_HIP),
         (P.L_HIP, P.L_KN), (P.L_KN, P.L_AN), (P.R_HIP, P.R_KN), (P.R_KN, P.R_AN)]
FLIP = [_J[j] for j in (P.NOSE, P.R_SH, P.L_SH, P.R_EL, P.L_EL, P.R_WR, P.L_WR, P.R_HIP, P.L_HIP, P.R_KN, P.L_KN,
                        P.R_AN, P.L_AN)]                                  # joint order after a mirror
ENG_FLIP_SIGN = torch.tensor([1.0, -1.0, -1.0, 1.0, 1.0])                 # orientation, lean, yaw, stride, raise


def adjacency():
    a = torch.eye(V)
    for u, v in EDGES:
        a[_J[u], _J[v]] = a[_J[v], _J[u]] = 1
    d = a.sum(1).rsqrt()
    return d[:, None] * a * d[None]                                       # symmetric normalisation


def split(x):
    """(B,T,70) pose features -> joints (B,5,T,V) and intent (B,T,5)."""
    n = V
    xy = x[..., :2 * n].reshape(*x.shape[:2], n, 2)
    pres = x[..., 2 * n:3 * n]
    vel = x[..., 3 * n:5 * n].reshape(*x.shape[:2], n, 2)
    eng = x[..., 5 * n:]
    xy = (xy - 0.5) * pres[..., None]                                     # centre on the box, keep missing at 0
    j = torch.cat([xy, pres[..., None], vel], -1)                         # (B,T,V,5)
    return j.permute(0, 3, 1, 2).contiguous(), eng


def hflip(j, eng):
    """Mirror: x -> -x (already centred), vx -> -vx, swap left/right joints, flip signed intent terms."""
    j = j[..., FLIP].clone()
    j[:, 0] = -j[:, 0]
    j[:, 3] = -j[:, 3]
    return j, eng * ENG_FLIP_SIGN.to(eng.device)


class STGCNBlock(nn.Module):
    def __init__(self, cin, cout, a, stride=1, dropout=0.1, kt=5):
        super().__init__()
        self.register_buffer("a", a)
        self.edge = nn.Parameter(torch.ones_like(a))                      # learnable edge importance
        self.gcn = nn.Conv2d(cin, cout, 1)
        self.tcn = nn.Sequential(nn.BatchNorm2d(cout), nn.ReLU(),
                                 nn.Conv2d(cout, cout, (kt, 1), (stride, 1), ((kt - 1) // 2, 0)),
                                 nn.BatchNorm2d(cout), nn.Dropout(dropout))
        self.res = (nn.Identity() if cin == cout and stride == 1 else
                    nn.Sequential(nn.Conv2d(cin, cout, 1, (stride, 1)), nn.BatchNorm2d(cout)))
        self.act = nn.ReLU()

    def forward(self, x):                                                 # (B,C,T,V)
        h = torch.einsum("bctv,vw->bctw", self.gcn(x), self.a * self.edge)
        return self.act(self.tcn(h) + self.res(x))


class STGCNClassifier(nn.Module):
    def __init__(self, dims, d_model=64, dropout=0.1, flip_p=0.5, **_):
        super().__init__()
        if list(dims) != ["pose"] or dims["pose"] != P.POSE_DIM:
            raise ValueError(f"stgcn needs --inputs pose with all {P.POSE_DIM} features (got {dims}); "
                             "unset CW_POSE_FEATS")
        a, w = adjacency(), d_model // 2
        self.inp = nn.BatchNorm1d(5 * V)
        self.blocks = nn.Sequential(STGCNBlock(5, w, a, dropout=dropout),
                                    STGCNBlock(w, d_model, a, stride=2, dropout=dropout),
                                    STGCNBlock(d_model, d_model, a, dropout=dropout))
        self.eng = nn.Sequential(nn.LayerNorm(P.N_ENG), nn.Linear(P.N_ENG, w), nn.GELU())
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(d_model + w, d_model), nn.GELU(),
                                  nn.Dropout(dropout), nn.Linear(d_model, 1))
        self.flip_p = flip_p

    def forward(self, x):
        j, eng = split(x["pose"])
        if self.training and self.flip_p > 0:
            m = torch.rand(len(j), device=j.device) < self.flip_p
            if m.any():
                fj, fe = hflip(j[m], eng[m])
                j, eng = j.clone(), eng.clone()
                j[m], eng[m] = fj, fe
        B, C, T, _ = j.shape
        j = self.inp(j.permute(0, 1, 3, 2).reshape(B, C * V, T)).reshape(B, C, V, T).permute(0, 1, 3, 2)
        h = self.blocks(j).mean((2, 3))                                    # global pool over time and joints
        return self.head(torch.cat([h, self.eng(eng.mean(1))], -1)).squeeze(-1)


class STGCNAuxClassifier(STGCNClassifier):
    """ST-GCN + per-frame auxiliary head for PIE behaviour labels (walking, looking), `--model stgcn_aux`.

    Same as STGCNClassifier but without temporal striding (so every observed frame keeps its own feature) and with a
    small head predicting the 2 behaviour labels per frame. The labels are only used in `aux_loss` during training
    (CW_AUX_BEHAVIOR=1 puts them in train batches only); prediction never sees them. Without CW_AUX_BEHAVIOR=1 this
    is the same network trained on the crossing label alone, the control for the auxiliary loss.
    Loss weight: CW_AUX_WEIGHT (default 0.5).
    """

    def __init__(self, dims, d_model=64, dropout=0.1, flip_p=0.5, **kw):
        super().__init__(dims, d_model, dropout, flip_p, **kw)
        import os
        from .behavior import NAMES
        a, w = adjacency(), d_model // 2
        self.blocks = nn.Sequential(STGCNBlock(5, w, a, dropout=dropout),
                                    STGCNBlock(w, d_model, a, dropout=dropout),
                                    STGCNBlock(d_model, d_model, a, dropout=dropout))
        self.aux_head = nn.Conv1d(d_model, len(NAMES), 1)
        self.aux_w = float(os.environ.get("CW_AUX_WEIGHT", "0.5"))
        self._aux = None

    def forward(self, x):
        j, eng = split(x["pose"])
        if self.training and self.flip_p > 0:
            m = torch.rand(len(j), device=j.device) < self.flip_p
            if m.any():
                fj, fe = hflip(j[m], eng[m])
                j, eng = j.clone(), eng.clone()
                j[m], eng[m] = fj, fe
        B, C, T, _ = j.shape
        j = self.inp(j.permute(0, 1, 3, 2).reshape(B, C * V, T)).reshape(B, C, V, T).permute(0, 1, 3, 2)
        h = self.blocks(j).mean(3)                                         # (B, C, T): pooled over joints
        self._aux = self.aux_head(h)                                       # (B, 2, T) behaviour logits
        return self.head(torch.cat([h.mean(2), self.eng(eng.mean(1))], -1)).squeeze(-1)

    def aux_loss(self, x):
        y = x["behavior"].permute(0, 2, 1)                                 # (B, 2, T)
        return self.aux_w * nn.functional.binary_cross_entropy_with_logits(self._aux, y)
