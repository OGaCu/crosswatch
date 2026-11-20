"""PCPA (Kotseruba et al., WACV 2021) in PyTorch, layer-for-layer with PedestrianActionBenchmark's Keras code.

Inputs (per sample, 16 frames)
  crops  (B, 16, 112, 112, 3)  pedestrian crops, BGR, raw 0-255 (no normalisation, as in PAB)
  pose   (B, 16, 36)           18 OpenPose keypoints (x, y), shipped with PAB
  box    (B, 16, 4)            [x1, y1, x2, y2] in pixels (PCPA uses un-normalised boxes)
  speed  (B, 16, 1)            ego-vehicle OBD speed, km/h

Architecture
  crops -> C3D conv stack (trained from scratch) -> flatten (8192) -> Dense 256, sigmoid
  pose / box / speed -> GRU 256 each -> temporal attention -> Dropout 0.5
  [C3D, pose, box, speed] -> modality attention -> Dense 1, sigmoid

Keras-compatible details kept on purpose: channels-last flatten order, Keras GRU (reset_after) gate layout,
Glorot-uniform / orthogonal initialisation, and the L2 / activity regularisers (see `regularization_loss`).
`reference/check_pcpa_port.py` copies the Keras weights into this model and checks outputs match.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

HID = 256


def glorot_(t):
    nn.init.xavier_uniform_(t)


class C3D(nn.Module):
    """C3D up to pool5 + flatten (PAB's C3DNet(include_top=False)), no pretrained weights."""

    cfg = [("conv1", 3, 64), ("pool", (1, 2, 2)), ("conv2", 64, 128), ("pool", (2, 2, 2)),
           ("conv3a", 128, 256), ("conv3b", 256, 256), ("pool", (2, 2, 2)),
           ("conv4a", 256, 512), ("conv4b", 512, 512), ("pool", (2, 2, 2)),
           ("conv5a", 512, 512), ("conv5b", 512, 512), ("pad", None), ("pool", (2, 2, 2))]

    def __init__(self):
        super().__init__()
        self.convs = nn.ModuleDict()
        for name, a, b in [c for c in self.cfg if c[0].startswith("conv")]:
            conv = nn.Conv3d(a, b, 3, padding=1)
            glorot_(conv.weight); nn.init.zeros_(conv.bias)
            self.convs[name] = conv

    def forward(self, x):                       # x: (B, T, H, W, C) channels-last like Keras
        x = x.permute(0, 4, 1, 2, 3)            # -> (B, C, T, H, W)
        for name, *arg in self.cfg:
            if name == "pool":
                x = F.max_pool3d(x, arg[0], arg[0])
            elif name == "pad":
                x = F.pad(x, (1, 1, 1, 1, 0, 0))   # ZeroPadding3D((0, 1, 1)): H and W by 1 on each side
            else:
                x = F.relu(self.convs[name](x))
        return x.permute(0, 2, 3, 4, 1).flatten(1)   # channels-last flatten -> 1*4*4*512 = 8192


class KerasGRU(nn.GRU):
    """nn.GRU initialised like Keras GRU (glorot kernel, orthogonal recurrent, zero bias).
    PyTorch's GRU equations are Keras' reset_after=True variant (the TF2 default)."""

    def __init__(self, input_size, hidden=HID):
        super().__init__(input_size, hidden, batch_first=True)
        glorot_(self.weight_ih_l0)            # same fan-in/fan-out as Keras' (in, 3*hidden) kernel
        # Keras initialises the whole (hidden, 3*hidden) recurrent kernel orthogonally
        w = torch.empty(hidden, 3 * hidden); nn.init.orthogonal_(w)
        self.weight_hh_l0.data.copy_(w.T)
        nn.init.zeros_(self.bias_ih_l0); nn.init.zeros_(self.bias_hh_l0)


class Attention(nn.Module):
    """PAB attention_3d_block: Luong-style many-to-one attention using the last state as the query."""

    def __init__(self, hidden=HID, out=HID):
        super().__init__()
        self.score = nn.Linear(hidden, hidden, bias=False)
        self.vec = nn.Linear(2 * hidden, out, bias=False)
        glorot_(self.score.weight); glorot_(self.vec.weight)

    def forward(self, h):                                  # h: (B, T, H)
        h_t = h[:, -1]
        w = torch.softmax(torch.einsum("bth,bh->bt", self.score(h), h_t), dim=1)
        ctx = torch.einsum("bth,bt->bh", h, w)
        return torch.tanh(self.vec(torch.cat([ctx, h_t], 1)))


class PCPA(nn.Module):
    modalities = ("pose", "box", "speed")
    in_dims = {"pose": 36, "box": 4, "speed": 1}

    def __init__(self, hidden=HID):
        super().__init__()
        self.c3d = C3D()
        self.emb = nn.Linear(8192, hidden)
        glorot_(self.emb.weight); nn.init.zeros_(self.emb.bias)
        self.grus = nn.ModuleDict({m: KerasGRU(self.in_dims[m], hidden) for m in self.modalities})
        self.att = nn.ModuleDict({m: Attention(hidden, hidden) for m in self.modalities})
        self.mod_att = Attention(hidden, hidden)
        self.drop = nn.Dropout(0.5)
        self.out = nn.Linear(hidden, 1)
        glorot_(self.out.weight); nn.init.zeros_(self.out.bias)

    def forward(self, x):
        enc = [torch.sigmoid(self.emb(self.c3d(x["crops"])))]
        for m in self.modalities:
            h, _ = self.grus[m](x[m])
            enc.append(self.drop(self.att[m](h)))
        z = self.mod_att(torch.stack(enc, 1))
        return self.out(z).squeeze(-1)                     # logit; sigmoid gives P(cross)

    def regularization_loss(self, prob):
        """Keras extras added to the loss in PAB: L2(1e-4) on every GRU kernel, recurrent kernel and bias,
        and an L2(1e-3) activity regulariser on the output (divided by batch size, as Keras does)."""
        l2 = sum((p ** 2).sum() for g in self.grus.values() for p in g.parameters())
        return 1e-4 * l2 + 1e-3 * (prob ** 2).sum() / len(prob)
