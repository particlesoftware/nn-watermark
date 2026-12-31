# A visible, numbered mark inside neural-network weights

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25814037.svg)](https://doi.org/10.5281/zenodo.25814037)
Paper: *Neural network branding*, DOI [10.5281/zenodo.25814037](https://doi.org/10.5281/zenodo.25814037)

This repository shows a simple way to draw a **readable logo and write a label number inside the weights** of a
neural network, and to train in an **identifier, like a UUID, that follows the network through fine-tuning**. The visible mark
survives what usually happens to a model that is shared in good faith: ordinary fine-tuning by someone else, re-ordering
of the neurons, and losing part of the mark. Like a signature painted on a canvas, it says who the author claims to be;
it does not prove it. A cryptographic seal that shows which key signed a network is in the companion repository "Watch a
neural network write". It is **not** protection against someone who knows the scheme and wants to remove
it; that is easy, and we show how in `tests/known_attacks.py`. You are welcome to try (see "Try to remove it").

The experiments use a small byte-level GPT (6 layers, width 256, 8 heads, 1024 MLP neurons per layer, about 5 million
parameters) trained on TinyStories. Larger models have not been tested.

## How it works

All parts live in one MLP layer (here the first). Picture its 1024 neurons on a 32 x 32 grid.

1. **The logo: inactive neurons that carry their own address.** The neurons that draw the logo get a large negative bias
   (-30 at the start), zero output weights, and input weights holding a fixed key plus their own (row, column) in the
   drawing. In float32, GELU returns exactly 0.0 below about -5.5 and its derivative is exactly 0.0 below about -6.2, so
   these neurons never fire, never change the output and receive exactly zero gradient. With SGD or AdamW (decoupled weight
   decay) training only rescales them: the address is stored as a ratio to the key and detection uses bias / row norm, so
   the rescaling does not matter (in the released network the bias has decayed to -25.4). Because each neuron carries its
   address, the drawing can be rebuilt after the neurons of the layer have been shuffled.
2. **The label number.** A 32-bit number is written into further input components of every logo neuron. The logo
   neurons are inactive, so a label can be stamped on an already trained network **without changing its output in any
   bit**: one training run, many numbered copies. It is read by majority vote. It carries no secret.
3. **The anti-phase outline (optional, during training).** The neurons around the logo are trained with their output
   weights tied to the exact negative of their input weights, so each one removes from the residual stream part of what it
   reads. The network comes to rely on them: in our run, removing them cost more than removing the same number of ordinary
   neurons. Afterwards they are recognisable by the relation output = -input.

## Results (one network, one run, single machine)

The released network: logo (108 neurons) + outline (148 neurons) in the first MLP layer, trained 30 epochs, label 20261230.
It has no trained identifier and no seal.
Unless noted, numbers are for this network. `tests/verify_claims.py` re-checks the rows marked (V).

| Claim | Result |
|---|---|
| Logo and label read from the weights alone (V) | exact: 108 neurons, label 20261230 |
| Stamping a different label (V) | output identical bit for bit; new label readable |
| After fine-tuning by a third party: plain model, AdamW, 200 steps, batch 1, lr 1e-4, on the 16 short stories of `tests/text.py` (V) | logo and label intact; ~4.9 million weights changed |
| After shuffling all neurons of the layer (V) | same function (max output difference ~3e-5, float rounding); logo rebuilt from the addresses; label read |
| Half of the logo neurons removed (V) | label still read |
| Outline recognisable | output/-input cosine 1.000 for the 148 outline neurons; at most 0.553 for all other neurons (V: same set found after fine-tuning) |
| Cost of removing the outline, held-out TinyStories (100 stories, 256 bytes each) | +0.0144 loss vs +0.0034 on average for 148 random neurons (5 draws, range -0.0007 to +0.0080) |
| Same, on a network stopped after the first 10 epochs of the same 30-epoch schedule | +0.0071 vs +0.0075: no difference yet |
| Cost of the mark on training | logo only, after 10 epochs: validation loss 0.8686 vs 0.8605 without (single run; differences of 0.02-0.03 arise from small changes of the initial weights alone). Logo + outline, 30 epochs: 0.7231 vs 0.7287 without |
| Effect of the codes on training | weights outside the logo bit-identical with or without codes written into the logo rows before training (three 10-epoch runs) |

The "10 epochs" runs are the first 10 epochs of a 30-epoch schedule (warm-up and cosine decay), stopped early.

**Trained identifier.** An identifier can also be written, before training, into the initial input rows of the live
outline neurons: `embed_trained_identifier` adds `0.03 x sign x bit` to components 10-137 (four copies of 32 bits), with
a public sign pattern (`ID_PATTERN`). It works like a UUID: it names the network and follows it through fine-tuning and
compression, so modified copies can be linked to the master file, which the seal alone cannot do (the seal covers only
the exact bytes). `read_trained_identifier` reads it back; anyone can. The sign pattern is not a secret: it makes a
network that never carried an identifier read a random number instead of a fixed one. Tested on the page network of the
companion repository (not on the network released here): 32 of 32 bits after training, after a short and a heavy
fine-tuning and after simulated 4-bit compression; 12 to 22 of 32 with another pattern or on networks that never carried
one (details in `paper/paper.md`).

What it does not do:
- On a sealed master file it is covered by the seal, so rewriting it invalidates the seal. Modified copies are not
  certified: on them the identifier only points to the original file and gives no guarantee that the network is
  genuine; anyone who knows where it is can also remove or overwrite it.
- Adding it to an already trained network gives the same reading: it does not show when it was added.
- After permutations or rescalings, a copy must first be re-aligned to the master network (not provided here). In the
  paper each transformation alone was undone this way; combined with a short fine-tuning, the identifier was read only
  partly (26 to 29 of 32 bits).

## Limits and known attacks

All of these keep the network usable. `tests/known_attacks.py` demonstrates the input rescaling, zeroing the logo biases,
coupled L2 decay and a forged label; the others are reported from our runs:
- **Function-preserving reparametrisation.** Rescaling the layer's input dimensions and folding the inverse into the
  preceding LayerNorm leaves the output unchanged and makes logo, label and outline unreadable; permuting the residual
  dimensions across the network scrambles logo and label (the outline is still found). We protect only against permutation of the layer's neurons. Reading after bringing the
  weights to a canonical form would counter part of this, not rotations.
- **Pruning inactive neurons.** The logo neurons are the only ones with a bias far below their input weights; deleting them
  changes nothing. Compression tools that drop dead neurons can remove them without intent.
- **Optimisers with coupled L2 decay.** Fine-tuning with `torch.optim.Adam(weight_decay=...)` erases logo and label
  (Adam moves every component by about the learning rate); the outline survives.
- **Forging.** The label carries no secret: anyone can stamp another one, or a second logo. Attribution needs a signature
  with a private key: see the seal in the companion repository.
- **Comparison of copies.** Two numbered copies differ only in the label components, which reveals where it is.
- **White-box only.** Nothing can be read from a model used only through an API.
- **Scale.** One small model, one dataset, one machine.

## Try to remove it

The license does not forbid removing the mark. We welcome attempts, especially ways that keep the network's quality and are
not listed above. Please open an issue.

## Related work

Structural marks: a QR code hidden in a pruning mask (Chen et al., NeurIPS 2021), channel pruning rates (Zhao et al., WIFS 2021). Statistical marks in the weights (Uchida et al., 2017; DeepSigns, 2019), trigger-based marks (Adi et al., 2018), passports (Fan et al., 2019), training-free per-copy identifiers from functional invariants (Fernandez et al., ICASSP 2024). Known attacks: invariant neuron transforms (Pan et al., KDD 2023), dummy-neuron obfuscation (Yan et al., USENIX Security 2023). Full list in the paper: `paper/paper.md`, published as [Neural network branding](https://doi.org/10.5281/zenodo.25814037) (DOI 10.5281/zenodo.25814037).

## Use

Needs Python 3 with `torch` and `safetensors` (`pip install torch safetensors`); a GPU is not needed.

```
python tests/verify_claims.py     # checks the rows marked (V) on weights/watermarked_gpt_5m.safetensors (CPU, ~10 s)
python tests/known_attacks.py     # demonstrates the known attacks
```
`watermark.py`: `embed_logo` and `embed_trained_identifier` (before training), `stamp_label` (any time), `read`,
`read_trained_identifier`. `model.py`: the model and
`set_antiphase` / `bake_antiphase` for the outline. The training script used for the experiments is not included; the
rows not marked (V) are reported from our runs.

## Data

The example network was trained on 3,150 TinyStories (TinyStoriesV2-GPT4, CDLA-Sharing-1.0) plus 200 TinyStories stories
with the protagonist renamed. The test texts in `tests/text.py` were written for this repository.

## License

Code and weights: Particle Community License 1.0 (`LICENSE`): free, including commercial use, for organisations with annual
revenue below EUR 10 million; attribution required; above that, a commercial license. The paper: CC BY 4.0.
