"""Checks the README rows marked (V) on the released network. Runs on CPU in about ten seconds.
python tests/verify_claims.py [weights/watermarked_gpt_5m.safetensors]
"""
from safetensors.torch import load_file
import sys, os, random, torch, torch.nn.functional as F
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from model import GPT
import watermark as wm
from tests.text import FINETUNE, EVAL

torch.manual_seed(0); torch.set_num_threads(max(1, os.cpu_count() // 2))
LAYER, EXPECTED_LABEL = 0, 20261230
path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "..", "weights", "watermarked_gpt_5m.safetensors")
sd0 = load_file(path)
results = []

def check(name, ok, detail=""):
    results.append(ok); print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}")

def net_of(sd):
    n = GPT(); n.load_state_dict(sd); n.eval(); return n

def loss(sd, texts=EVAL):
    n = net_of(sd); t = c = 0.0
    with torch.no_grad():
        for s in texts:
            x = torch.tensor([list(s.encode())]); t += float(F.cross_entropy(n(x[:, :-1])[0], x[0, 1:], reduction="sum")); c += x.shape[1] - 1
    return t / c

def remove(sd, idx):
    s = {k: v.clone() for k, v in sd.items()}
    s[f"b.{LAYER}.ff.0.weight"][idx] = 0; s[f"b.{LAYER}.ff.0.bias"][idx] = 0; s[f"b.{LAYER}.ff.2.weight"][:, idx] = 0
    return s

r = wm.read(sd0, LAYER)
print(wm.show(r["logo"]))
check("logo found", r["logo_neurons"] > 0, f"({r['logo_neurons']} neurons)")
check("label", r["label"] == EXPECTED_LABEL, f"(read {r['label']})")
check("anti-phase outline found", r["antiphase_neurons"] > 0, f"({r['antiphase_neurons']} neurons)")
logo_ref = r["logo"]

# 1. stamping a different label does not change the output (bit-exact)
x = torch.tensor([list(EVAL[0].encode())])
with torch.no_grad(): y0 = net_of(sd0)(x)
sd_b = wm.stamp_label({k: v.clone() for k, v in sd0.items()}, LAYER, 123456789)
with torch.no_grad(): yb = net_of(sd_b)(x)
check("new label leaves the output bit-identical", torch.equal(y0, yb))
check("new label readable", wm.read(sd_b, LAYER)["label"] == 123456789)

# 2. free fine-tuning by a third party (plain model, no constraint)
net = GPT(); net.load_state_dict(sd0); net.train()
opt = torch.optim.AdamW(net.parameters(), lr=1e-4, weight_decay=0.01)
for step in range(200):
    s = FINETUNE[step % len(FINETUNE)]; x = torch.tensor([list(s.encode())])
    F.cross_entropy(net(x[:, :-1])[0], x[0, 1:]).backward(); opt.step(); opt.zero_grad(set_to_none=True)
sd1 = {k: v.detach().clone() for k, v in net.state_dict().items()}
changed = sum(int((sd1[k] != sd0[k]).sum()) for k in sd0 if sd0[k].is_floating_point())
r1 = wm.read(sd1, LAYER)
check("after fine-tuning: logo identical", r1["logo"] == logo_ref, f"({changed:,} weights changed elsewhere)")
check("after fine-tuning: label", r1["label"] == EXPECTED_LABEL)
def outline_set(sd):
    W1, W2 = sd[f"b.{LAYER}.ff.0.weight"], sd[f"b.{LAYER}.ff.2.weight"]
    rel = F.cosine_similarity(W2.T, -W1, dim=1); return {i for i in range(W1.shape[0]) if float(rel[i]) > 0.99}, rel
o0, rel0 = outline_set(sd0); o1, rel1 = outline_set(sd1)
others = [i for i in range(len(rel0)) if i not in o0]
print(f"[INFO] outline cosine before: min {float(rel0[list(o0)].min()):.4f}, others max {float(rel0[others].max()):.3f}; after fine-tuning: min {float(rel1[list(o0)].min()):.4f}, others max {float(rel1[others].max()):.3f}")
check("after fine-tuning: same outline neurons recognised", o1 == o0, f"({len(o1)})")

# 3. shuffling the neurons of the layer (function preserved, positions destroyed)
perm = torch.randperm(sd1[f"b.{LAYER}.ff.0.weight"].shape[0], generator=torch.Generator().manual_seed(7))
sd2 = {k: v.clone() for k, v in sd1.items()}
sd2[f"b.{LAYER}.ff.0.weight"] = sd1[f"b.{LAYER}.ff.0.weight"][perm]; sd2[f"b.{LAYER}.ff.0.bias"] = sd1[f"b.{LAYER}.ff.0.bias"][perm]
sd2[f"b.{LAYER}.ff.2.weight"] = sd1[f"b.{LAYER}.ff.2.weight"][:, perm]
x = torch.tensor([list(EVAL[1].encode())])
with torch.no_grad(): d = float((net_of(sd1)(x) - net_of(sd2)(x)).abs().max())
r2 = wm.read(sd2, LAYER)
check("after shuffling: same function", d < 1e-4, f"(max difference {d:.1e})")
check("after shuffling: logo rebuilt from addresses", r2["logo"] == logo_ref)
check("after shuffling: label", r2["label"] == EXPECTED_LABEL)

# 4. half of the logo removed: label still readable by majority
logo_idx = wm._dead_logo_neurons(sd1, LAYER)
sd3 = remove(sd1, random.Random(3).sample(logo_idx, len(logo_idx) // 2))
check("half of the logo removed: label", wm.read(sd3, LAYER)["label"] == EXPECTED_LABEL)

# 5. cost of removal (informative): logo is free to remove, outline is not
W1, W2 = sd0[f"b.{LAYER}.ff.0.weight"], sd0[f"b.{LAYER}.ff.2.weight"]
rel = F.cosine_similarity(W2.T, -W1, dim=1); outline_idx = [i for i in range(W1.shape[0]) if float(rel[i]) > 0.99]
others = [i for i in range(W1.shape[0]) if i not in outline_idx and i not in logo_idx]
base = loss(sd0)
c_logo = loss(remove(sd0, logo_idx)) - base
c_outline = loss(remove(sd0, outline_idx)) - base
c_random = sum(loss(remove(sd0, random.Random(e).sample(others, len(outline_idx)))) - base for e in range(5)) / 5
print(f"[INFO] loss {base:.4f}; removing logo {c_logo:+.4f}; removing outline {c_outline:+.4f}; removing as many random neurons {c_random:+.4f}")
check("removing the logo costs nothing", abs(c_logo) < 1e-6)
# 6. trained identifier, functions only. Network A carries none; here one is added AFTER training to show embedding
#    and reading (it is meant to be added before training; the reading cannot tell the difference).
other = b"another pattern, only for a test"
sd_k = wm.embed_trained_identifier({k: v.clone() for k, v in sd0.items()}, LAYER, outline_idx, 987654321)
agree = lambda x: sum(1 for k in range(32) if ((x >> k) & 1) == ((987654321 >> k) & 1))
# (adding it after training breaks the outline relation W2 = -W1 for these rows, so the recorded rows are passed)
check("trained identifier read back", wm.read_trained_identifier(sd_k, LAYER, outline_idx) == 987654321)
w = wm.read_trained_identifier(sd_k, LAYER, outline_idx, pattern=other)
check("trained identifier: another sign pattern reads a chance number", 8 <= agree(w) <= 24, f"({agree(w)}/32 bits agree)")
n = wm.read_trained_identifier(sd0, LAYER)
check("network without an identifier reads a chance number", 8 <= agree(n) <= 24, f"({agree(n)}/32 bits agree)")
print(f"\n{sum(results)}/{len(results)} checks passed")
sys.exit(0 if all(results) else 1)
