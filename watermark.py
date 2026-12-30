"""Structural watermark for neural-network weights.

Three parts, all in one MLP layer:
  1. LOGO: "dead" neurons drawn on the layer's neuron grid. Each has input weights carrying a fixed KEY and its own
     ADDRESS (row, column), a bias of -30 and zero output weights. With GELU, an input of about -30 gives an activation of
     exactly 0.0 in float32, so the neuron never fires, never changes the network's output and receives exactly zero
     gradient: plain fine-tuning leaves it untouched (decoupled weight decay only rescales it, and the address is stored
     as a ratio to the key, so rescaling does not matter).
  2. LABEL: a number written in further input components of the logo neurons. Because the logo neurons are dead, a
     label can be stamped on a trained network without changing its function: one trained network, many numbered copies.
     It carries no secret: anyone can read it and anyone can stamp another one.
  3. ANTI-PHASE OUTLINE (optional, applied during training): live neurons around the logo whose output is the exact
     opposite of their input row. The network learns to rely on them, so removing them costs accuracy; they are recognisable
     afterwards by the relation output ~= -input.
  4. TRAINED IDENTIFIER (optional, before training): a 32-bit identifier, in the role of a UUID, added to the initial
     input rows of the outline neurons with a public sign pattern. It is trained with the network and follows it through
     fine-tuning and compression, so derived copies can be linked to the master network. Anyone can read it; it proves
     nothing (the seal does) and someone who knows where it is can remove or overwrite it.
"""
import hmac, hashlib
import torch, torch.nn.functional as F

KEY = torch.tensor([0.05, -0.03, 0.04, -0.06, 0.02, 0.05, -0.04, 0.03])
KEY_SLOT = slice(2, 10)      # input components 2..9: key
LABEL_SLOT = slice(10, 42)   # input components 10..41: 32-bit label
ID_START, ID_COPIES = 10, 4   # trained identifier: outline input components 10..137, four copies of 32 bits
ID_PATTERN = bytes.fromhex("248df190be634c7eaa494aab66e1c63dfc1fb282e393c8c5e1bf8e8ea98109ab")   # public constant for the sign pattern
DEAD_BIAS = -30.0
DEAD_RATIO = -20.0   # a logo neuron has bias / norm(input row) below this (relative, so weight decay does not hide it)


def grid_cells(grid):
    """grid: list of lists of 0/1 (rows x cols). Returns list of (row, col) cells that are set."""
    return [(r, c) for r, row in enumerate(grid) for c, v in enumerate(row) if v]


def outline(cells, rows, cols):
    """Cells around the logo (8-neighbourhood), excluding the logo itself."""
    s = set(cells)
    ring = {(r + dr, c + dc) for r, c in cells for dr in (-1, 0, 1) for dc in (-1, 0, 1)
            if 0 <= r + dr < rows and 0 <= c + dc < cols}
    return sorted(ring - s)


def embed_logo(sd, layer, cells, cols=32):
    """Write the dead logo neurons into a state_dict (before training). Returns the neuron indices."""
    W1, b, W2 = sd[f"b.{layer}.ff.0.weight"], sd[f"b.{layer}.ff.0.bias"], sd[f"b.{layer}.ff.2.weight"]
    idx = []
    for r, c in cells:
        i = r * cols + c
        w = torch.zeros(W1.shape[1])
        w[KEY_SLOT] = KEY
        w[0], w[1] = 0.05 * (r + 1) / 32, 0.05 * (c + 1) / 32   # address as a ratio to KEY[0] = 0.05
        W1[i], b[i], W2[:, i] = w, DEAD_BIAS, 0.0
        idx.append(i)
    return idx


def _dead_logo_neurons(sd, layer):
    W1, b = sd[f"b.{layer}.ff.0.weight"].float(), sd[f"b.{layer}.ff.0.bias"].float()
    found = []
    for i in range(W1.shape[0]):
        if float(b[i]) / (float(W1[i].norm()) + 1e-12) < DEAD_RATIO and float(F.cosine_similarity(W1[i, KEY_SLOT], KEY, dim=0)) > 0.999:
            found.append(i)
    return found


def stamp_label(sd, layer, label):
    """Write a 32-bit label into every logo neuron of a (trained) state_dict. Does not change the network's output."""
    W1 = sd[f"b.{layer}.ff.0.weight"]
    bits = torch.tensor([1.0 if (label >> k) & 1 else -1.0 for k in range(32)])
    for i in _dead_logo_neurons(sd, layer):
        scale = float(W1[i, 2]) / 0.05
        W1[i, LABEL_SLOT] = 0.05 * scale * bits
    return sd


def read(sd, layer, rows=32, cols=32):
    """Recover logo (from the stored addresses, independent of neuron order), label (majority vote) and outline count."""
    W1 = sd[f"b.{layer}.ff.0.weight"].float()
    W2 = sd[f"b.{layer}.ff.2.weight"].float()
    grid = [[0] * cols for _ in range(rows)]
    votes = torch.zeros(32)
    neurons = _dead_logo_neurons(sd, layer)
    for i in neurons:
        s = float(W1[i, 2]) / 0.05
        r = round(float(W1[i, 0]) / s / 0.05 * 32) - 1
        c = round(float(W1[i, 1]) / s / 0.05 * 32) - 1
        if 0 <= r < rows and 0 <= c < cols:
            grid[r][c] = 1
        votes += torch.sign(W1[i, LABEL_SLOT])
    label = sum(1 << k for k in range(32) if votes[k] > 0) if neurons else None
    relation = F.cosine_similarity(W2.T, -W1, dim=1)
    antiphase = [i for i in range(W1.shape[0]) if float(relation[i]) > 0.99]
    return dict(logo=grid, logo_neurons=len(neurons), label=label, antiphase_neurons=len(antiphase))


def antiphase_neurons(sd, layer, threshold=0.99):
    """Indices (ascending) of the neurons whose output column is the negative of their input row."""
    W1, W2 = sd[f"b.{layer}.ff.0.weight"].float(), sd[f"b.{layer}.ff.2.weight"].float()
    relation = F.cosine_similarity(W2.T, -W1, dim=1)
    return [i for i in range(W1.shape[0]) if float(relation[i]) > threshold]


def identifier_signs(rows, copies=ID_COPIES, pattern=None):
    """Public sign pattern s[r, m] = +1/-1 for outline row r (position in the recorded list) and component m
    (0..32*copies-1), from HMAC-SHA256 of the public constant ID_PATTERN. The pattern is not a secret: it spreads the
    identifier over the rows so that a network that never carried one reads a chance number, not a fixed one."""
    k = ID_PATTERN if pattern is None else pattern
    return torch.tensor([[1.0 if hmac.new(k, f"ponte v1 {r} {m}".encode(), hashlib.sha256).digest()[0] & 1 else -1.0
                          for m in range(32 * copies)] for r in range(rows)])


def embed_trained_identifier(sd, layer, outline_idx, identifier, delta=0.03, copies=ID_COPIES, pattern=None):
    """Before training: add delta * sign * bit to the initial input rows of the outline neurons (ascending indices)."""
    W1 = sd[f"b.{layer}.ff.0.weight"]
    bits = torch.tensor([1.0 if (identifier >> k) & 1 else -1.0 for k in range(32)]).repeat(copies)
    cols = slice(ID_START, ID_START + 32 * copies)
    W1[sorted(outline_idx), cols] += delta * identifier_signs(len(outline_idx), copies, pattern) * bits
    return sd


def read_trained_identifier(sd, layer, outline_idx=None, initial_sd=None, copies=ID_COPIES, pattern=None):
    """After training: take the outline rows (by default the anti-phase neurons found in the network, ascending; after
    heavy changes, pass the rows recorded at embedding time), multiply by the public signs, average over rows and copies,
    take the sign of each bit. Subtracting the initial weights (initial_sd: the weights before the identifier was added)
    removes most of the noise but is not needed on the released networks. After a permutation of the layer's neurons or
    other reparametrisations the rows must first be re-aligned to the master network (not provided here)."""
    idx = antiphase_neurons(sd, layer) if outline_idx is None else list(outline_idx)
    if not idx:
        return None
    cols = slice(ID_START, ID_START + 32 * copies)
    W = sd[f"b.{layer}.ff.0.weight"].float()[idx, cols]
    if initial_sd is not None:
        W = W - initial_sd[f"b.{layer}.ff.0.weight"].float()[idx, cols]
    d = (identifier_signs(len(idx), copies, pattern) * W).mean(0).view(copies, 32).sum(0)
    return sum(1 << k for k in range(32) if d[k] > 0)


def show(grid):
    return "\n".join("".join("#" if v else "." for v in row) for row in grid)
