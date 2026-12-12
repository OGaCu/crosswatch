"""Models trained on frozen DINOv2 features. All share one input encoder so comparisons are controlled:
only the temporal module differs between GRU and Transformer.

v1:  gru          - matched baseline (proposal step 2)
     transformer  - temporal attention (proposal step 4)
v2 (optimize branch), all off by default so v1 runs reproduce exactly:
     group_drop / feat_noise - regularisers in FusionEncoder (training only)
     LateFusion              - motion-only model + gate * (all-input model), gate starts at 0
"""
import torch
import torch.nn as nn

KEEP_GROUPS = ("motion",)           # never dropped by group dropout; the base stream of LateFusion


class FusionEncoder(nn.Module):
    """Per-frame: project each input group to d_model and fuse (sum of projections + LayerNorm).

    Training-time regularisers (no effect in eval):
      group_drop: drop each non-motion group for a whole sample with this probability, so the model cannot
                  lean on one input (e.g. recognising a pedestrian by appearance)
      feat_noise: Gaussian noise (std, in LayerNorm units) on non-motion inputs
    """

    def __init__(self, dims, d_model=128, dropout=0.1, group_drop=0.0, feat_noise=0.0):
        super().__init__()
        self.groups = list(dims)
        self.proj = nn.ModuleDict({
            g: nn.Sequential(nn.LayerNorm(dims[g]), nn.Linear(dims[g], d_model), nn.GELU(), nn.Dropout(dropout))
            for g in self.groups})
        self.group_emb = nn.Parameter(torch.zeros(len(self.groups), d_model))
        self.norm = nn.LayerNorm(d_model)
        self.group_drop, self.feat_noise = group_drop, feat_noise

    def forward(self, x):
        z = 0
        for i, g in enumerate(self.groups):
            h = self.proj[g][0](x[g])                                     # LayerNorm
            reg = self.training and g not in KEEP_GROUPS
            if reg and self.feat_noise > 0:
                h = h + self.feat_noise * torch.randn_like(h)
            h = self.proj[g][1:](h) + self.group_emb[i]
            if reg and self.group_drop > 0:
                keep = (torch.rand(h.shape[0], 1, 1, device=h.device) >= self.group_drop).to(h.dtype)
                h = h * keep
            z = z + h
        return self.norm(z)                                               # (B, T, d)


class GRUClassifier(nn.Module):
    def __init__(self, dims, d_model=128, dropout=0.1, group_drop=0.0, feat_noise=0.0, **_):
        super().__init__()
        self.enc = FusionEncoder(dims, d_model, dropout, group_drop, feat_noise)
        self.rnn = nn.GRU(d_model, d_model, batch_first=True)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(d_model, 1))

    def forward(self, x):
        h, _ = self.rnn(self.enc(x))
        return self.head(h[:, -1]).squeeze(-1)                        # logit


class TransformerClassifier(nn.Module):
    def __init__(self, dims, d_model=128, dropout=0.1, layers=2, heads=4, max_len=32, group_drop=0.0,
                 feat_noise=0.0, **_):
        super().__init__()
        self.enc = FusionEncoder(dims, d_model, dropout, group_drop, feat_noise)
        self.cls = nn.Parameter(torch.zeros(1, 1, d_model))
        self.pos = nn.Parameter(torch.randn(1, max_len + 1, d_model) * 0.02)
        layer = nn.TransformerEncoderLayer(d_model, heads, 2 * d_model, dropout, batch_first=True, norm_first=True)
        self.tf = nn.TransformerEncoder(layer, layers)
        self.head = nn.Sequential(nn.LayerNorm(d_model), nn.Dropout(dropout), nn.Linear(d_model, 1))

    def forward(self, x):
        z = self.enc(x)
        z = torch.cat([self.cls.expand(len(z), -1, -1), z], 1) + self.pos[:, :z.shape[1] + 1]
        return self.head(self.tf(z)[:, 0]).squeeze(-1)


MODELS = {"gru": GRUClassifier, "transformer": TransformerClassifier}

from .pose_models import STGCNAuxClassifier, STGCNClassifier  # noqa: E402  (pose-only, crosswatch/pose_models.py)
MODELS["stgcn"] = STGCNClassifier
MODELS["stgcn_aux"] = STGCNAuxClassifier


class LateFusion(nn.Module):
    """logit = base(motion) + gate * aux(all inputs), gate initialised to 0.

    Training starts as the strong motion-only model; visual / depth inputs are only used to the extent
    they lower the loss (weight decay pulls the gate back to 0). With motion-only inputs this is just `base`.
    """

    def __init__(self, dims, temporal="gru", gate_init=0.0, **kw):
        super().__init__()
        base_dims = {g: d for g, d in dims.items() if g in KEEP_GROUPS}
        if not base_dims:
            raise ValueError("late fusion needs 'motion' in --inputs")
        self.base = MODELS[temporal](base_dims, **{**kw, "group_drop": 0.0, "feat_noise": 0.0})
        self.aux = MODELS[temporal](dims, **kw) if len(base_dims) < len(dims) else None
        self.gate = nn.Parameter(torch.full((1,), float(gate_init)))   # 0 = original recipe

    def forward(self, x):
        out = self.base(x)
        return out if self.aux is None else out + self.gate * self.aux(x)


def build_model(name, dims, fusion="early", **kw):
    if fusion == "late":
        return LateFusion(dims, temporal=name, **kw)
    return MODELS[name](dims, **kw)
