"""
Phase-2 dense temporal model for precise action spotting.

Unlike the NetVLAD++ baseline (which pools a whole clip into ONE prediction),
this model predicts a per-frame score for every class over the entire half, which
is what the *tight* Average-mAP rewards. Architecture: linear projection ->
stack of residual dilated 1D temporal-conv blocks (large receptive field, cheap)
-> per-frame classification head. Fully-convolutional, so a whole half can be
scored in one pass at inference.

Trained with focal loss to cope with extreme positive sparsity (~tens of events
among thousands of frames), with events labelled positive within a small radius
to absorb label noise and the 2 fps quantisation.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class ResidualDilatedBlock(nn.Module):
    def __init__(self, ch, dilation, k=3, p=0.2):
        super().__init__()
        pad = (k - 1) // 2 * dilation
        self.conv1 = nn.Conv1d(ch, ch, k, padding=pad, dilation=dilation)
        self.conv2 = nn.Conv1d(ch, ch, k, padding=pad, dilation=dilation)
        self.norm1 = nn.GroupNorm(8, ch)
        self.norm2 = nn.GroupNorm(8, ch)
        self.drop = nn.Dropout(p)

    def forward(self, x):
        y = F.relu(self.norm1(self.conv1(x)))
        y = self.drop(y)
        y = self.norm2(self.conv2(y))
        return F.relu(x + y)


class DenseSpotter(nn.Module):
    def __init__(self, input_size, num_classes=17, hidden=256, n_blocks=8, dropout=0.2,
                 use_gru=False, predict_disp=False):
        super().__init__()
        self.proj = nn.Linear(input_size, hidden)
        self.in_drop = nn.Dropout(dropout)
        # exponentially increasing dilations -> large temporal receptive field
        self.blocks = nn.ModuleList([
            ResidualDilatedBlock(hidden, dilation=2 ** (i % 6), p=dropout) for i in range(n_blocks)
        ])
        self.use_gru = use_gru
        if use_gru:
            self.gru = nn.GRU(hidden, hidden // 2, num_layers=1, batch_first=True,
                              bidirectional=True, dropout=0.0)
        self.head = nn.Conv1d(hidden, num_classes, 1)
        self.predict_disp = predict_disp
        if predict_disp:
            self.disp_head = nn.Conv1d(hidden, num_classes, 1)

    def forward(self, x):
        # x: [B, T, D] -> per-frame logits [B, T, C] (+ optional displacement [B,T,C])
        h = self.in_drop(self.proj(x))           # [B, T, H]
        h = h.transpose(1, 2)                    # [B, H, T]
        for blk in self.blocks:
            h = blk(h)
        if self.use_gru:
            h, _ = self.gru(h.transpose(1, 2))   # [B, T, H]
            h = h.transpose(1, 2)                # [B, H, T]
        logits = self.head(h).transpose(1, 2)    # [B, T, C]
        if self.predict_disp:
            disp = self.disp_head(h).transpose(1, 2)  # [B, T, C]
            return logits, disp
        return logits


def focal_bce(logits, targets, alpha=0.25, gamma=2.0, reduction="mean"):
    """Sigmoid focal loss for dense multi-label per-frame targets."""
    p = torch.sigmoid(logits)
    ce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    p_t = p * targets + (1 - p) * (1 - targets)
    loss = ce * ((1 - p_t) ** gamma)
    if alpha >= 0:
        a_t = alpha * targets + (1 - alpha) * (1 - targets)
        loss = a_t * loss
    return loss.mean() if reduction == "mean" else loss.sum()


if __name__ == "__main__":
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    for D in (512, 8576):
        m = DenseSpotter(input_size=D, num_classes=17, hidden=256, n_blocks=8).to(dev)
        B, T = 4, 256
        x = torch.rand(B, T, D, device=dev)
        y = m(x)
        tgt = torch.zeros(B, T, 17, device=dev)
        tgt[:, 100, 3] = 1.0  # one positive
        loss = focal_bce(y, tgt)
        loss.backward()
        nparams = sum(p.numel() for p in m.parameters() if p.requires_grad)
        print(f"D={D}: out={tuple(y.shape)} loss={loss.item():.5f} params={nparams/1e6:.2f}M OK")
    print("DENSE-SMOKE-PASS")
