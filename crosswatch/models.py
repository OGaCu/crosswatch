"""Models trained on frozen DINOv2 features. All share one input encoder so comparisons are controlled:
only the temporal module differs between GRU and Transformer.

v1:  gru          - matched baseline (proposal step 2)
     transformer  - temporal attention (proposal step 4)
v2 hooks: put context fusion / confidence-aware gating in `FusionEncoder`; per-frame occlusion tags
     are already passed in x['occlusion'] for gating experiments and auxiliary losses.
"""
import torch
import torch.nn as nn


class FusionEncoder(nn.Module):
    """Per-frame: project each input group to d_model and fuse (v1: sum of projections + LayerNorm)."""

    def __init__(self, dims, d_model=128, dropout=0.1):
        super().__init__()
        self.groups = list(dims)
        self.proj = nn.ModuleDict({
            g: nn.Sequential(nn.LayerNorm(dims[g]), nn.Linear(dims[g], d_model), nn.GELU(), nn.Dropout(dropout))
            for g in self.groups})
        self.group_emb = nn.Parameter(torch.zeros(len(self.groups), d_model))
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x):
        z = sum(self.proj[g](x[g]) + self.group_emb[i] for i, g in enumerate(self.groups))
        return self.norm(z)                                           # (B, T, d)


class GRUClassifier(nn.Module):
    def __init__(self, dims, d_model=128, dropout=0.1, **_):
        super().__init__()
        self.enc = FusionEncoder(dims, d_model, dropout)
        self.rnn = nn.GRU(d_model, d_model, batch_first=True)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(d_model, 1))

    def forward(self, x):
        h, _ = self.rnn(self.enc(x))
        return self.head(h[:, -1]).squeeze(-1)                        # logit


class TransformerClassifier(nn.Module):
    def __init__(self, dims, d_model=128, dropout=0.1, layers=2, heads=4, max_len=32, **_):
        super().__init__()
        self.enc = FusionEncoder(dims, d_model, dropout)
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
