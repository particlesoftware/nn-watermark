"""Known ways to defeat the watermark (see README, "Limits" and "Try to remove it"). Each attack keeps the network usable.
python tests/known_attacks.py [weights/watermarked_gpt_5m.safetensors]
"""
from safetensors.torch import load_file
import sys, os, torch, torch.nn.functional as F
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from model import GPT
import watermark as wm
from tests.text import FINETUNE, EVAL

torch.manual_seed(0); torch.set_num_threads(max(1, os.cpu_count() // 2)); L = 0
path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "..", "weights", "watermarked_gpt_5m.safetensors")
sd0 = load_file(path)
x = torch.tensor([list(EVAL[0].encode())])

def out(sd):
    n = GPT(); n.load_state_dict(sd); n.eval()
    with torch.no_grad(): return n(x)

def report(name, sd):
    r = wm.read(sd, L); d = float((out(sd) - out(sd0)).abs().max())
    print(f"{name:55s} logo neurons {r['logo_neurons']:3d}  label {r['label']}  outline {r['antiphase_neurons']:3d}  output change {d:.1e}")

report("original", sd0)
# 1. function-preserving rescaling of the layer's input dimensions (folded into the preceding LayerNorm)
D = torch.empty(256).uniform_(0.5, 2.0, generator=torch.Generator().manual_seed(1))
sd = {k: v.clone() for k, v in sd0.items()}
sd[f"b.{L}.ff.0.weight"] = sd0[f"b.{L}.ff.0.weight"] * D; sd[f"b.{L}.l2.weight"] = sd0[f"b.{L}.l2.weight"] / D; sd[f"b.{L}.l2.bias"] = sd0[f"b.{L}.l2.bias"] / D
report("1. rescale input dims + fold into LayerNorm", sd)
# 2. delete every neuron whose bias is far below its input weights (no effect on the output)
sd = {k: v.clone() for k, v in sd0.items()}
W1, b = sd[f"b.{L}.ff.0.weight"], sd[f"b.{L}.ff.0.bias"]
dead = [i for i in range(W1.shape[0]) if float(b[i]) / (float(W1[i].norm()) + 1e-12) < -20]
W1[dead] = 0; b[dead] = 0; sd[f"b.{L}.ff.2.weight"][:, dead] = 0
report(f"2. zero all strongly negative-bias neurons ({len(dead)})", sd)
# 3. fine-tuning with coupled L2 decay (torch.optim.Adam with weight_decay)
net = GPT(); net.load_state_dict(sd0); net.train(); opt = torch.optim.Adam(net.parameters(), lr=1e-4, weight_decay=0.01)
for step in range(200):
    s = FINETUNE[step % len(FINETUNE)]; t = torch.tensor([list(s.encode())])
    F.cross_entropy(net(t[:, :-1])[0], t[0, 1:]).backward(); opt.step(); opt.zero_grad(set_to_none=True)
report("3. 200 steps of Adam with coupled L2 (weight_decay=0.01)", {k: v.detach() for k, v in net.state_dict().items()})
# 4. forging: anyone can stamp another label
report("4. forged label 42 stamped by a third party", wm.stamp_label({k: v.clone() for k, v in sd0.items()}, L, 42))
