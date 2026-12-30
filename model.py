"""Small byte-level GPT used in the experiments (6 layers, d=256, 8 heads, 1024 MLP neurons per layer, ~5M parameters).

AntiphaseFF: an MLP whose listed neurons write back the exact opposite of what they read
(output column = - input row). Used for the "anti-phase outline" around the logo.
"""
import torch, torch.nn as nn, torch.nn.functional as F

CONTEXT = 512


class AntiphaseFF(nn.Sequential):
    """Same parameters as nn.Sequential(Linear, GELU, Linear, Dropout); neurons in self.antiphase write -W_in^T."""
    antiphase: torch.Tensor

    def forward(self, x):
        a = self[1](self[0](x))
        w_out = self[2].weight.index_copy(1, self.antiphase, -self[0].weight[self.antiphase].T)
        return self[3](F.linear(a, w_out, self[2].bias))


class Block(nn.Module):
    def __init__(self, d, h, p, width):
        super().__init__()
        self.l1 = nn.LayerNorm(d)
        self.at = nn.MultiheadAttention(d, h, dropout=p, batch_first=True)
        self.l2 = nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, width), nn.GELU(), nn.Linear(width, d), nn.Dropout(p))

    def forward(self, x, mask):
        y = self.l1(x)
        x = x + self.at(y, y, y, attn_mask=mask, need_weights=False)[0]
        return x + self.ff(self.l2(x))


class GPT(nn.Module):
    def __init__(self, d=256, h=8, n=6, p=0.1, width=1024):
        super().__init__()
        self.te = nn.Embedding(256, d)
        self.pe = nn.Embedding(CONTEXT, d)
        self.dr = nn.Dropout(p)
        self.b = nn.ModuleList(Block(d, h, p, width) for _ in range(n))
        self.ln = nn.LayerNorm(d)
        self.out = nn.Linear(d, 256, bias=False)
        self.register_buffer("m", torch.triu(torch.full((CONTEXT, CONTEXT), float("-inf")), 1))

    def forward(self, x):
        T = x.shape[1]
        h = self.dr(self.te(x) + self.pe(torch.arange(T, device=x.device)))
        for b in self.b:
            h = b(h, self.m[:T, :T])
        return self.out(self.ln(h))

    def set_antiphase(self, layer, neurons):
        """Make the listed MLP neurons of `layer` (0-based) anti-phase during training."""
        ff = self.b[layer].ff
        ff.__class__ = AntiphaseFF
        ff.register_buffer("antiphase", torch.tensor(sorted(neurons), device=ff[0].weight.device), persistent=False)

    def bake_antiphase(self):
        """Write the anti-phase outputs into the weights and return a plain model (same function, no special class)."""
        for b in self.b:
            if isinstance(b.ff, AntiphaseFF):
                idx = b.ff.antiphase
                with torch.no_grad():
                    b.ff[2].weight[:, idx] = -b.ff[0].weight[idx].T
                b.ff.__class__ = nn.Sequential
                del b.ff._buffers["antiphase"]
        return self
