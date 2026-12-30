<p align="right"><img src="figures/particle_software_logo.svg" alt="Particle Software" width="170"></p>

# Neural network branding

**Alessandro Silvi**, Particle Software (a division of Particle Group), Brussels

*Version 1, December 2026. Licensed under CC BY 4.0.*

## Abstract

The work addresses two separate problems: branding a network with its maker's logo, so that anyone can see whose brand
it carries, and certifying it, so that anyone can check who signed its exact bytes. A logo can be copied or altered by
whoever holds the network: the attacks we report concern the mark, and none of them produces a valid signature. We
describe a mark for the weights of a network in three layers, each with a different job.

- **A drawing anyone can see.** A logo is drawn with MLP neurons made permanently inactive: a large negative bias puts
  their GELU activation, and its derivative, at exactly zero in float32, so they never change the output and receive no
  gradient. Their input weights hold a fixed marker vector, the neuron's own grid position and a label number. Because each neuron
  carries its address, the logo can be rebuilt after the neurons of the layer are permuted. The neurons around the logo
  are trained as "anti-phase" neurons, with output weights tied to the negative of their input weights; the network comes
  to rely on them.

- **A signature that cannot be forged without the private key.** The unused input weights of the inactive neurons carry
  an Ed25519 signature over the hash of all the other weights and of the tensor index. Anyone can check it with the
  signer's public key. It shows who signed these exact bytes; it does not show who trained the network or when, and it
  does not survive any change of the bytes.

- **An identifier that follows the network after it changes.** The signature holds only for the exact bytes: once a
  network is fine-tuned or compressed, it is gone. A 32-bit identifier, in the role of a UUID, is added to the initial
  input weights of the anti-phase neurons with a public sign pattern; the network trains with it, and anyone can read it
  back, also from the fine-tuned and compressed copies we tested (given the master's rows when the outline is no longer
  found), so derived files can be linked to the master file. On the signed master the
  identifier is covered by the signature, so rewriting it invalidates the seal; modified copies are not certified, and
  on them the identifier only says where they came from, not what was changed.

On two 5-million-parameter byte-level GPTs trained on TinyStories (one run per condition), drawing and label survive a
short AdamW fine-tuning and a permutation of the layer's neurons; stamping a label or a signature leaves the output
bit-identical; and the marked networks are not worse than unmarked twins trained from the same seed (all were slightly
better, by less than the variation between two seeds). The identifier read 32 of 32 bits after training, after a short
and after a heavy fine-tuning and after simulated 4-bit compression, and 12 to 22 of 32 with another pattern or on
networks that never carried one. After a permutation of the neurons, a rescaling of the inputs or a permutation of the
residual dimensions, re-aligning the copy to the master network gave 32 of 32 again; with all three combined with a
short fine-tuning, the preregistered reading failed (16 to 18 of 32), while the plain reading still matched 26 to 29 of
32 bits of the known identifier. The visible mark is not robust
to an informed adversary: function-preserving reparametrisations remove drawing, label and outline at no cost; pruning
the inactive neurons removes drawing and label at no cost; a little noise on the anti-phase weights removes the outline;
and fine-tuning with coupled L2 decay removes drawing and label at a cost no larger than an ordinary short fine-tuning on
the same text. We report these attacks together with the results.

## 1. Introduction

Small, specialised networks are increasingly exchanged and re-used like software components, and a model that leaves its
author is usually fine-tuned by its new owner. Two questions follow. Can anyone tell, from the weights alone, that a
network carries a given author's mark? And can anyone tell whether that author really signed this network, rather than
someone who copied the mark?

A visible mark answers the first question and, by itself, not the second: anything visible in the weights can be copied
into other weights. A painting is a useful comparison. The signature painted in the corner tells every viewer who the
painter claims to be; a certificate signed by the painter tells a buyer that the painter signed for this exact canvas;
and an inventory number written where retouching does not reach lets anyone match a canvas to the painter's records
even after it has been retouched. The three layers of this work play those three roles, and none of them prevents anyone from painting over
the canvas.

Most white-box watermarks hide a statistical signal in the weights through a training regulariser (Uchida et al., 2017;
Rouhani et al., 2019) or rely on secret trigger inputs (Adi et al., 2018). The closest structural work writes a QR code
into the pruning mask of a convolutional layer and deliberately makes it imperceptible (Chen et al., 2021); channel
pruning rates have also been used as a bit carrier (Zhao et al., 2021). Fragile watermarks protect the integrity of a
model (Guan et al., 2020; Botta et al., 2021; survey by Gao et al., 2024), and signing model files with standard
cryptographic tools is an established practice (OpenSSF Model Signing). This work combines several elements. The mark
is made visible on purpose and carried by whole neurons, with per-neuron stored addresses. Label numbers and a signature
are added after training without changing the output. An identifier is written into the initial weights and follows
the network through fine-tuning.

## 2. Method

**Setting.** A transformer block contains an MLP `x -> W2 GELU(W1 LN(x) + b1) + b2`. We use the first MLP layer of the
network (1024 neurons, shown on a 32 x 32 grid); `W1[i]` is the input row of neuron `i` (256 components) and `W2[:, i]`
its output column.

**Component map.** Table 1 lists what each part of the mark occupies.

| Rows | Components of `W1[i]` | Content |
|---|---|---|
| Logo (108 inactive neurons) | 0-1 | address `(r+1)/32`, `(c+1)/32`, scaled by the first marker component |
| | 2-9 | fixed 8-component marker vector |
| | 10-41 | label number, 32 bits as `±0.05` (scaled like the marker) |
| | 128-191 | seal, 64 signature bytes (network B only) |
| | other | zero |
| Logo | bias `b1[i]`, column `W2[:, i]` | `-30` at initialisation; zero |
| Outline (148 anti-phase neurons) | all | ordinary trained weights; `W2[:, j] = -W1[j]^T` |
| | 10-137 (network B) | initial perturbation carrying the trained identifier, 4 copies of 32 bits |

<table class="fig"><tr><td><img src="figures/fig1a_logo.png" alt="Particle Software logo" width="330"></td><td><img src="figures/fig1b_drawing.png" alt="Drawing written into the first MLP layer" width="300"></td></tr></table>

*Figure 1. Left: the Particle Software logo. Right: the drawing derived from the line of its wave and written into the
first MLP layer of network B, one square per neuron on the 32 x 32 grid: dark blue, the 108 inactive logo neurons;
light blue, the 148 anti-phase outline neurons; grey, all other neurons.*

**Inactive logo neurons.** In PyTorch float32 (exact-erf GELU), the activation is exactly 0 below about -5.54 and its
derivative below about -6.15. The pre-activations of the logo neurons stay below -24 on our data (largest value -24.7 on
network A and -24.9 on network B before sealing, over the test stories and 100 validation stories), and below -20.5 (A)
and -19.7 (B, sealed) for any input, since the LayerNorm output has norm at most `16 max|γ| + ||β||`. The bound holds for
the released weights; fine-tuning that changes the LayerNorm could in principle move it. Hence the gradients with respect to
`W1[i]`, `b1[i]` and `W2[:, i]` are exactly zero, and Adam-type optimisers starting from zero state make no update.
Decoupled weight decay (AdamW) multiplies the row and the bias by a common factor: the address is stored as a ratio to
the marker and detection uses `b1[i] / ||W1[i]||`, so both are invariant to it. After 30 epochs the bias has decayed to
-25.43 on network A (ratio -96.1 to -97.4) and to -25.67 on network B (ratio -96.1 to -97.3 before sealing, -85.0 to
-85.9 after, since the seal adds to the row norm). The rows are therefore not bit-identical after fine-tuning, but their
content is preserved.

**Reading the drawing.** A neuron belongs to the logo if `b1[i] / ||W1[i]|| < -20`. The watermark code also requires the marker components to match the marker vector (cosine > 0.999); the page verifier uses the ratio alone. Each neuron's address gives its
cell independently of its index, so the logo survives a permutation of the layer's neurons. On both networks the most
negative ratio among the other neurons is -0.14.

**Label number.** Components 10-41 of every logo row carry the bits of a number. It can be written after training
without changing the output and is read by majority vote over the logo neurons. It carries no secret: anyone can read it
and anyone can stamp another one.

**Anti-phase outline.** During training the neurons adjacent to the logo on the grid use `W2[:, j] := -W1[j]^T`,
recomputed at every step, so each one subtracts from the residual stream part of what it reads. After training the tied
output is written into the weights; the model is an ordinary MLP with the same function. These neurons are found by the
cosine between `W2[:, j]` and `-W1[j]`, with threshold 0.99.

**Trained identifier.** Before training, a 32-bit identifier is written into the initial input rows of the 148 outline
neurons. For bit `k` in copy `c` (component `m = 10 + 32c + k`) and outline row `r`, the initial weight receives
`+δ · s[r, m] · bit_k`, with `bit_k = ±1`, `δ = 0.03` and `s[r, m] = ±1` a public sign pattern: `s[r, m] = +1` if the
lowest bit of the first byte of HMAC-SHA256(key = `ID_PATTERN`, message = `"ponte v1 r m"`) is 1, else -1, where
`ID_PATTERN` is a published 32-byte constant (watermark repository), `r` is the position of the neuron in the ascending
list of outline indices and `m` runs from 0 to 127. The pattern is not a secret; it spreads the identifier over the rows
so that a network that never carried one reads a random number rather than a fixed one. These neurons are live, so the whole network
trains differently: with deterministic training, the same identifier and data gave the same network bit for bit, and a
different identifier a different network (tested on the first version below). To read it, anyone takes the outline rows
(found by the cosine test; after heavy changes, the rows of the master network), multiplies each weight by its sign,
averages over the rows and the four copies, and takes the sign per bit. Subtracting the initial weights reduces the
noise, but only the author has them; the public reading subtracts nothing.
The identifier plays the role of a UUID: it names one network and follows it through fine-tuning and compression, so a
modified copy can be linked to the master file, which the seal cannot do. Unlike a standard UUID (128 bits), it carries
32 bits, repeated four times for robustness. It is not a secret. On the signed master file it is covered by the
signature like every other weight, so rewriting it invalidates the seal. Modified copies carry no valid seal and are not
certified: on them the identifier links the copy to the master and proves nothing, since anyone who knows where it is can
remove or overwrite it, and adding it to an already trained network gives the same reading.
On a copy, the identifier only points to the original file: it gives no guarantee that the network is genuine.
Conversely, anyone can plant the master's identifier in an unrelated network, which would then point to the master
without deriving from it. A first version used the same sign for every row (`s = 1`); network
B uses the pattern (section 4.3).

**Signature (seal).** The tensor index is a JSON file listing every tensor's name, shape and offset inside the weight
file (`rete.json`); the weights are stored as float16 little-endian bytes (`rete.bin`). Let `M` be the byte string formed
by a fixed line naming the seal version and the architecture, the SHA-256 of the index file exactly as published, and the
SHA-256 of the weight file with components 128-191 of every logo row set to zero. The signer signs `M` with Ed25519
(Bernstein et al., 2012; RFC 8032) and writes the 64 signature bytes into components 128-191 of every logo row, one byte
`b` per number as `(2b - 255) / 8192`, which float16 represents exactly. Because these components belong to inactive
neurons with zero output weights, the network computes exactly the same with or without the seal. To verify, one finds
the logo rows, checks that all of them hold the same exact encoding, rebuilds `M` and checks the signature with the
signer's public key. A valid seal states that the holder of that private key signed these exact weights and this exact
index. Any change to either, including a re-save in another format, breaks it; anyone can remove it; and the public key
must be obtained from a channel the signer controls, since a copy of the files can carry a substituted key.

## 3. Experimental setup

Two byte-level GPTs trained on TinyStories (Eldan and Li, 2023), 6 layers, width 256, 8 heads, 1024 MLP neurons per layer, about 5M parameters, trained with our
training script (not released) with a fixed data order, one story per step, AdamW (peak learning rate 3e-4, 2% warm-up,
cosine decay to 10%, weight decay 0.01), 30 epochs. Training is deterministic: the same command gives the same weights bit
for bit on the same machine, and all compared networks were trained on the same machine. Logo: a wave with a stylised P,
108 neurons; outline: 148 neurons.

- **Network A** (the example network of the accompanying watermark repository; weights
  `watermarked_gpt_5m.safetensors`, SHA-256 `f98c7cdd5d213ea9…`): 3,150 stories from TinyStoriesV2-GPT4 plus 200
  TinyStories stories with the protagonist renamed (the set was built for unrelated experiments; the 3,150 include 150
  stories containing the phrase "the sky was blue", used as a probe in those experiments). Logo, label 20261230 and
  outline; no trained identifier and no seal. The first version of the trained identifier was tested on separate copies of this
  recipe (section 4.3).

- **Network B** (the network of the web page "Watch a neural network write"; `rete.bin`, SHA-256
  `eb7931333e45fa2d…`): 3,150 TinyStories stories, unmodified (3,000 plus the same 150 probe stories). Logo with label
  20261231, outline, trained identifier 20261231 in four copies, and the seal. Its unmarked twin is the network
  previously published on the page, trained with the same recipe and seed; as a control, the training script reproduced
  that twin bit for bit at epoch 1 before the mark was added.

Validation loss: mean per-byte cross-entropy on 200 held-out stories of the training distribution, as logged by the
training script. Removal costs: mean per-byte loss on 100 stories of the TinyStories validation file truncated to 256
bytes. **Short fine-tuning**: the trained network loaded as an ordinary model, 200 AdamW steps, batch 1, learning rate
1e-4, weight decay 0.01, on short stories that are not in the training selection (in the repository test: 16 original
stories of about 150 characters, `tests/text.py`); on so little text it over-fits (network A: held-out loss 0.664 before,
0.818 after). **Heavy fine-tuning**: 3,000 AdamW steps, batch 8, learning rate 3e-4, weight decay 0.01, on 1,000
TinyStories validation stories truncated to 256 bytes (about 24 passes; also an over-fitting regime, see 4.3).

## 4. Results

All numbers come from single runs. Rows marked (P) were predicted, written down and hashed before the run (the
preregistration files, in Italian, and their hashes are included in the deposit); rows marked
(D) are descriptive measurements made afterwards. Seven predictions failed and are reported.

### 4.1 Drawing and label (network A, and 10-epoch runs of the same recipe)

| Test | Result |
|---|---|
| Logo and label read from the released weights (P) | exact (108 neurons, label 20261230) |
| New label stamped on the trained network (P) | output bit-identical |
| Short fine-tuning, about 4.95M weights changed (P) | logo and label readable and correct |
| Permutation of all 1024 neurons of the layer (P, 10-epoch run; repeated on network A by the test script) | same function (max output difference 3e-5); logo rebuilt exactly; label read |
| Half of the logo neurons removed (P) | label read (each neuron carries the whole label) |
| Outline relation (P) | cosine 1.000 for the 148 outline neurons, no false positive (at most 0.553 for all other neurons, D); after short fine-tuning the same 148 are found |
| Removing the outline, 30 epochs (P: costlier than random neurons) | +0.0144 loss; 148 random neurons: +0.0034 on average (5 draws, -0.0007 to +0.0080) |
| Removing the outline, 10-epoch run (P, failed) | +0.0071; random: +0.0075 |
| Validation loss, logo only, 10-epoch run (P) | 0.8686 vs 0.8605 without mark; changing the initial weights alone moves this loss by 0.02-0.03 at 10 epochs |
| Validation loss, logo + outline, 10-epoch run (P: within 0.03 of the unmarked run; failed) | 0.8242 vs 0.8605, better by 0.036 |
| Validation loss, logo + outline, 30 epochs (P) | 0.7231 vs 0.7287 without mark |
| Codes written into the logo rows before training (D) | three 10-epoch runs (logo without codes, codes in the input weights, codes in the output weights): every weight outside the logo bit-identical |

In a separate run with 128 anti-phase neurons in the first layer and no logo (D), these neurons were in the top activity
quartile of the layer 32/128 times at epoch 2 (chance level), 118/128 at epoch 10 and 125/128 at epoch 30. The anchoring
appears with training; with one run per condition and a learning-rate schedule that differs between checkpoints, we do
not separate the effect of training length from that of annealing.

The repository script `tests/verify_claims.py` measures removal costs on its own 6 short stories, with the average of
5 random draws (+0.0457 for the outline, -0.0015 for random neurons, 0 for the logo); the numbers differ from the table
because the text differs, and the outline is again the costliest.

### 4.2 The page network (network B)

| Test | Result |
|---|---|
| Validation loss at epoch 30 (P) | 0.7177; unmarked twin 0.7309 |
| Logo and label (P) | exact (108 neurons, label 20261231) |
| Outline (P) | 148 of 148 found, no false positive (highest other cosine 0.545, D) |
| Removing the outline (P: costlier than the worst of 5 random draws) | +0.0167 loss; 148 random neurons: +0.0025 on average (+0.0009 to +0.0039); removing the logo: 0 (D) |
| Browser engine, plain JavaScript on the released float16 weights (D) | max logit difference from PyTorch 5.7e-6; logo activations exactly 0 |
| Seal (D) | valid; output bit-identical with and without it; the weights with the seal area zeroed are byte-identical to the unsealed network |

Two unmarked networks of network A's recipe that differ only in the seed reached 0.7287 and 0.7703 at 30 epochs. All marked
30-epoch networks (0.7123 to 0.7231) were below both unmarked twins (0.7287 and 0.7309), consistent with an earlier
observation in this setting that anti-phase neurons slightly help training. With one run per condition we do not claim
that the mark improves training, only that it did not harm it here.

### 4.3 Trained identifier

**First version: one sign for all rows.** The identifier was added as `±δ` with the same sign in every outline row, and read
by subtracting the initial weights (copies trained from network A's recipe; four copies in network B's first marked
version).

| Test | Result |
|---|---|
| Same identifier, same data, trained twice, 10 epochs (P) | identical weights (same SHA-256) |
| Different identifier, same data (P) | 97.2% of the weights differ, as for any change of the initial weights; validation loss 0.8224 (identifier B) vs 0.8009 (identifier A) |
| One copy, `δ = 0.02`, epoch 10, copies A and B (D) | 32/32 bits each (mean signal 0.0117, noise 0.013 per component) |
| Copy A after short fine-tuning (D) | 32/32 |
| Copy A, epoch 30 (P: 32/32) | **31/32, prediction failed** |
| Copy A after rescaling the layer's inputs, output unchanged, with realignment to the initial weights (P: 32/32; one prediction for this row and the next) | **26/32 (30/32 without realignment), prediction failed** |
| Copy A after permuting the residual dimensions across the network, with realignment (same prediction, failed) | 26/32 (15/32, chance, without realignment) |
| Four copies, `δ = 0.03` (chosen after the 31/32 result), epoch 30 (P) | 32/32, also after short fine-tuning |
| Four copies, read without the initial weights: plain mean of the outline rows (D) | 32/32 |

Averaging over the outline rows cancels the random initial weights, so the first version can be read without them.

**Pattern version (network B as released).** The only change is the per-weight sign `s[r, m]`; recipe, seed, data, logo
and outline are unchanged, and the epoch-1 control matched. We introduced the pattern when we intended the identifier
to be readable only with a secret key; we then decided that an identifier, like a UUID, should be readable by anyone, and
published that key as `ID_PATTERN`. The predictions below were written for the secret version; in those files "chiave"
(key) means the sign pattern;
readings without it are now controls. Readings on the float32 checkpoint unless noted; values marked (D) were reported,
not predicted.

| Test | Result |
|---|---|
| Validation loss at epoch 30 (P: at most 0.7409) | 0.7177 |
| With the pattern, epoch 30 (P: 32/32) | 32/32 (without subtracting the initial weights: 32/32, D) |
| With the pattern, released float16 sealed file (D) | 32/32, weakest bit 0.83 of the mean signal (0.78 without subtracting) |
| Without the pattern: plain mean, and mean after subtracting the initial weights (P: chance band 8-24) | 15/32 and 15/32 |
| Another pattern (P: chance band 8-24) | 12/32 |
| The pattern on networks that never carried the identifier (D): the unmarked twin, which started from the same initial weights, and network A | 22/32 and 19/32 (twin without subtracting: 19/32); in each, at least one bit wrong |
| With the pattern after short fine-tuning (P: 32/32) | 32/32 (without it: 15/32, D) |
| With the pattern after heavy fine-tuning (P: 32/32) | 32/32 (without it: 13/32, D); this fine-tuning raised the held-out loss from 0.660 to 0.907 and removed the outline (0 of 148 found by the cosine test), while the label survived (D) |

These readings used the outline rows of the master network and subtracted the initial weights; at epoch 30, on the
released file and after heavy fine-tuning they are also correct without the subtraction. On the released file the
released function `read_trained_identifier`, with its defaults (rows found by the cosine test, nothing subtracted),
reads 20261231, and so does `find_watermark.py` in the page repository, which also prints the strength of the weakest
bit relative to the average bit: 0.78 on network B, 0.02 on network A, which carries no identifier (D). The reading after heavy fine-tuning, where the
cosine test no longer finds the outline, was repeated with the current released function and the master network's
rows: 32/32 with and without subtraction. The other readings in this section were made with the same computation in an
earlier form of the code (renamed since). A specific identifier matching all 32 bits by chance has probability 2^-32;
matched against a registry of N identifiers, about N · 2^-32. On network B the identifier, 20261231, is a date chosen to
equal the label; it points to the file with SHA-256 `eb793133…` given in section 3. The bit-for-bit
reproducibility of section 2 was tested on the first version only.

**Reparametrisations (addenda 02 and 03).** A suspect copy can be re-aligned to the master network before reading:
neurons matched by their bias, which these transformations leave unchanged (the 108 logo neurons share one bias, and
even without fine-tuning the three transformations combined left 919 of 1024 neurons matched), then input components
matched by cosine, with sign and scale. All transformations below leave the output unchanged except the last. Each cell
gives bits matching the known identifier, subtracting the initial weights / plain reading; the predictions refer to the
first number.

| Transformation of network B | Reading as is | After re-alignment |
|---|---|---|
| Permutation of the 1024 neurons of the layer (P: chance as is; 32/32 re-aligned) | 17 / 18 | 32 / 32 (first method, rows matched after columns: 19 / 31, failed) |
| Rescaling of the layer's inputs by positive factors, folded into the LayerNorm (P: 32/32 as is, plain) | 32 / 32 | 32 / 32 |
| Same with factors of random sign (P: below 32 as is; 32/32 re-aligned) | 12 / 11 | 32 / 32 |
| Permutation of the residual dimensions across the network (P: chance as is; 32/32 re-aligned) | 13 / 13 | 32 / 32 |
| All three, then short fine-tuning (P: 32/32 re-aligned) | 11 / 11 | **16 / 26 and 18 / 29 with the two methods; prediction failed** |

Each transformation alone is undone by re-alignment. Combined with fine-tuning, matching neurons by their bias breaks:
fine-tuning moved the biases by about 0.0012 (median), while neighbouring biases are about 0.0001 apart, and only 53 of
1024 neurons (20 of the 148 outline neurons) were matched correctly. The identifier is no longer read exactly, but the
plain reading still matches 26 and 29 of its 32 bits, which by chance has probability about 3e-4 and 1e-6: the copy is
still linked to the master, though not identified with certainty. Undoing the true transformations, which we know only
because we applied them, gives 32/32 (D). A better re-alignment, for example one based on the neurons' responses to the
same inputs, might recover the exact identifier; we did not test it, and stopped after two methods.

In a simulated block-wise quantisation of the weight matrices (blocks of 32, 8 and 4 bits, biases kept; not a real
quantised file) (D), the identifier still read 32/32 with the pattern and 15-16/32 without it, the logo was found by its
ratio (108/108), and the outline was still detected at 4 bits with little margin (lowest cosine 0.991 against the 0.99
threshold).

### 4.4 Seal

All descriptive (D). On network B we tested, with the pure-Python verifier and with the browser's Web Crypto implementation: the released
weights verify; the unsealed network is reported as carrying no seal; seals in earlier draft formats (the same weights
sealed with a different version line, and earlier networks sealed with a message that did not cover the index or named
another version), one changed bit in a weight, one changed bit in the seal area, and an index with two layers swapped
are all reported as not valid; and a copy sealed with a different key
verifies only with that key. A second reviewer reproduced the verification with a separate implementation (OpenSSL via
Node), and we checked it with the OpenSSL command line. The pure-Python signing code passes the test vectors of RFC 8032
and produces signatures byte-identical to OpenSSL. Network A carries no seal.

<table class="fig"><tr><td><img src="figures/fig2a_signed.png" alt="Signed network" width="225"></td><td><img src="figures/fig2b_one_bit_changed.png" alt="One bit changed" width="225"></td><td><img src="figures/fig2c_no_signature.png" alt="No signature" width="225"></td></tr></table>

*Figure 2. The web page "Watch a neural network write" checking network B in the browser, after the mark is shown.
Left: the released file, signature valid. Centre: the same file with one bit of one weight changed, signature not valid.
Right: the same file with the seal area set to zero, no signature. In all three the drawing is found.*

## 5. Attacks and limits

The following keep the network usable and remove or invalidate the drawing, the label or the outline. None of them
yields altered weights with a valid seal: each changes the bytes, so the seal becomes invalid or is removed with the
logo, and a valid seal on other bytes would need the private key or a SHA-256 collision. The watermark repository
demonstrates the input rescaling, the rewriting of the logo biases, coupled L2 decay and a forged label; the
others are reported from our runs:

- **Function-preserving reparametrisation.** Rescaling the input dimensions of the layer and folding the inverse into the
  preceding LayerNorm leaves the output unchanged (max difference 2.5e-5) and makes logo, label and outline unreadable;
  permuting the residual dimensions across the network scrambles the drawing and the label, while the outline is still
  found (the permutation acts on both sides of the cosine). Such invariances are known attack surfaces for white-box
  marks (Pan et al., 2023) and underlie computational-invariance methods such as SliceGPT (Ashkboos et al., 2024). Our
  addresses defeat only neuron permutation. The trained identifier survives each of these transformations alone after
  re-alignment to the master network; combined with a short fine-tuning they leave it only partly readable (section 4.3).

- **Pruning or rewriting inactive neurons.** The logo neurons are the only ones with a bias far below their input weights
  and zero output weights; deleting them, or rewriting their 108 biases, changes nothing in the output. Zero-output
  "dummy" neurons are themselves a known obfuscation attack (Yan et al., 2023), and verifiers may remove them as a first
  step. Pruning of dormant neurons is also a known defence against backdoors (Liu et al., 2018).

- **Noise on the outline.** On network B, random noise of 10% of the norm on the outline's output weights leaves all 148
  detected; at 15% none is detected by the cosine test, while the largest change of a next-byte logit stays below 1% of
  the top logit (0.7-0.9%, two noise draws) and the text stays fluent. Deleting the outline instead changes logits by
  about 8% of the top logit.

- **Coupled L2 decay.** Fine-tuning network A with Adam and coupled weight decay (200 steps, weight decay 0.01, on the
  16 test stories) erases logo and label; the outline is still found, the largest output change is 6.8 logits, and the
  held-out loss rises from 0.664 to 0.787, less than after the ordinary short fine-tuning on the same stories (0.818).

- **Copying.** The drawing, the outline and the label carry no secret: anyone who knows the construction can plant them in
  another network, or stamp another label. A copied drawing without a valid seal does not show who signed the network,
  and a seal cannot be moved to other weights. Ownership ambiguity attacks are well studied (Fan et al., 2019).

- **Limits of the seal.** It shows that the holder of a private key signed these exact bytes. It does not show who
  trained the network, nor who released it first: someone who obtains an unsealed or stripped copy can seal it with their
  own key. Priority needs a trusted date, for example an RFC 3161 timestamp, an entry in a transparency log such as
  Sigstore's Rekor (Newman et al., 2022), or a dated public deposit. The seal binds exact bytes: any fine-tuning,
  quantisation or conversion breaks it, as intended, and it can be removed with the logo. A copy of the files can carry a
  substituted public key, so the key must be checked against a channel the signer controls. If the private key is stolen,
  seals made with it cannot be told apart from genuine ones.

- **Limits of the trained identifier.** On the signed master, rewriting it invalidates the seal. Derived copies are not
  certified: on them it identifies, it does not prove. Adding it to a trained network gives the same reading, so it does
  not show when it was added, and anyone can plant the master's identifier in an unrelated network to make it point to
  the master. Removing or overwriting it on purpose should be possible for someone who knows where it is, but we did not
  measure its cost. With 32 bits it is far shorter than a standard UUID. After permutations or rescalings a copy must
  first be re-aligned to the master network; combined with a short fine-tuning they leave it only partly readable (26
  to 29 of 32 bits). It was tested on one network, not against other deliberate attacks (overwriting components 10-137,
  pruning the outline, noise on the input rows).

- **Scope.** White-box only; two small models; one dataset; one machine; single runs.

## 6. Related work

Statistical white-box marks (Uchida et al., 2017; Rouhani et al., 2019), sometimes with a logo image as payload (Wang and
Kerschbaum, 2021); trigger-based marks (Adi et al., 2018); passports against ambiguity attacks (Fan et al., 2019);
per-copy fingerprints requiring retraining (Chen et al., 2019). Structural carriers: a QR code in a pruning mask, hidden by
design (Chen et al., 2021), and channel pruning rates (Zhao et al., 2021). Training-free, output-preserving per-copy
identifiers based on permutation and scaling invariances (Fernandez et al., 2024). Fingerprints that identify a model
without modifying it: testing-based comparison of a suspect model with the original (DeepJudge, Chen et al., 2022) and
human-readable fingerprints derived from the weights of large language models (HuRef, Zeng et al., 2024). Evidence of
training: Proof-of-Learning records the training trajectory so that a claimed training can be checked (Jia et al., 2021),
and has been spoofed (Zhang et al., 2022); our trained identifier is a much weaker statement, a name that follows the
network, not a proof of who trained. Fragile and reversible watermarks for the integrity of a model (Guan et al., 2020;
Botta et al., 2021; Gao et al., 2024); signing of model files with detached signatures (OpenSSF Model Signing;
sigstore/model-transparency); trusted timestamps and transparency logs (RFC 3161; Newman et al., 2022). Neuron
re-synchronisation after permutation from outputs or a reference model (Li et al., 2022; De Sousa Trias et al., 2024);
permutation symmetry in model merging (Ainsworth et al., 2023). Robustness surveys and attacks: Lukas et al. (2022), Pan
et al. (2023), Yan et al. (2023).

## 7. Conclusion

Neurons that never fire are invisible to the network and plainly visible to whoever reads its weights. Giving them an
address and a number makes a simple, readable mark that survives ordinary fine-tuning and neuron re-ordering; storing a
signature in their unused weights lets anyone check that the holder of a key signed an exact network, without changing
what it computes; and an identifier written into the initial weights followed the network through the fine-tuning and
compression we tested, where the signature no longer applies, pointing modified copies to the master file, though not
exactly after reparametrisations combined with fine-tuning. The drawing can be copied and removed, and we invite attempts
to do so; the signature cannot be forged without the private key.

## References

- C. Adams, P. Cain, D. Pinkas, R. Zuccherato. Internet X.509 Public Key Infrastructure Time-Stamp Protocol (TSP). RFC 3161, 2001.
- Y. Adi, C. Baum, M. Cisse, B. Pinkas, J. Keshet. Turning your weakness into a strength: watermarking deep neural networks by backdooring. USENIX Security 2018.
- S. K. Ainsworth, J. Hayase, S. Srinivasa. Git Re-Basin: merging models modulo permutation symmetries. ICLR 2023.
- S. Ashkboos, M. L. Croci, M. Gennari do Nascimento, T. Hoefler, J. Hensman. SliceGPT: compress large language models by deleting rows and columns. ICLR 2024.
- D. J. Bernstein, N. Duif, T. Lange, P. Schwabe, B.-Y. Yang. High-speed high-security signatures. Journal of Cryptographic Engineering 2(2), 2012.
- M. Botta, D. Cavagnino, R. Esposito. NeuNAC: a novel fragile watermarking algorithm for integrity protection of neural networks. Information Sciences 576, 2021.
- H. Chen, B. Darvish Rouhani, C. Fu, J. Zhao, F. Koushanfar. DeepMarks: a secure fingerprinting framework for digital rights management of deep learning models. ICMR 2019.
- J. Chen, J. Wang, T. Peng, Y. Sun, P. Cheng, S. Ji, X. Ma, B. Li, D. Song. Copy, right? A testing framework for copyright protection of deep learning models. IEEE S&P 2022.
- X. Chen, T. Chen, Z. Zhang, Z. Wang. You are caught stealing my winning lottery ticket! Making a lottery ticket claim its ownership. NeurIPS 2021.
- C. De Sousa Trias, M. P. Mitrea, A. Fiandrotti, M. Cagnazzo, S. Chaudhuri, E. Tartaglione. Find the Lady: permutation and re-synchronization of deep neural networks. AAAI 2024.
- R. Eldan, Y. Li. TinyStories: how small can language models be and still speak coherent English? arXiv 2305.07759, 2023.
- L. Fan, K. W. Ng, C. S. Chan. Rethinking deep neural network ownership verification: embedding passports to defeat ambiguity attacks. NeurIPS 2019.
- P. Fernandez, G. Couairon, T. Furon, M. Douze. Functional invariants to watermark large transformers. ICASSP 2024.
- Z. Gao, Y. Cheng, Z. Yin. A survey of fragile model watermarking. arXiv 2406.04809, 2024.
- X. Guan, H. Feng, W. Zhang, H. Zhou, J. Zhang, N. Yu. Reversible watermarking in deep convolutional neural networks for integrity authentication. ACM Multimedia 2020.
- H. Jia, M. Yaghini, C. A. Choquette-Choo, N. Dullerud, A. Thudi, V. Chandrasekaran, N. Papernot. Proof-of-Learning: definitions and practice. IEEE S&P 2021.
- S. Josefsson, I. Liusvaara. Edwards-Curve Digital Signature Algorithm (EdDSA). RFC 8032, 2017.
- F.-Q. Li, S.-L. Wang, Y. Zhu. Fostering the robustness of white-box deep neural network watermarks by neuron alignment. ICASSP 2022, pp. 3049-3053.
- K. Liu, B. Dolan-Gavitt, S. Garg. Fine-Pruning: defending against backdooring attacks on deep neural networks. RAID 2018.
- N. Lukas, E. Jiang, X. Li, F. Kerschbaum. SoK: how robust is image classification deep neural network watermarking? IEEE S&P 2022.
- Z. Newman, J. S. Meyers, S. Torres-Arias. Sigstore: software signing for everybody. ACM CCS 2022.
- OpenSSF. OpenSSF Model Signing (OMS) Specification, https://github.com/ossf/model-signing-spec; and the sigstore/model-transparency tooling, v1.0, 4 April 2025, https://github.com/sigstore/model-transparency.
- X. Pan, M. Zhang, Y. Yan, Y. Wang, M. Yang. Cracking white-box DNN watermarks via invariant neuron transforms. KDD 2023.
- B. Darvish Rouhani, H. Chen, F. Koushanfar. DeepSigns: an end-to-end watermarking framework for ownership protection of deep neural networks. ASPLOS 2019.
- Y. Uchida, Y. Nagai, S. Sakazawa, S. Satoh. Embedding watermarks into deep neural networks. ICMR 2017.
- T. Wang, F. Kerschbaum. RIGA: covert and robust white-box watermarking of deep neural networks. WWW 2021.
- Y. Yan, X. Pan, M. Zhang, M. Yang. Rethinking white-box watermarks on deep learning models under neural structural obfuscation. USENIX Security 2023.
- B. Zeng, L. Wang, Y. Hu, Y. Xu, C. Zhou, X. Wang, Y. Yu, Z. Lin. HuRef: HUman-REadable fingerprint for large language models. NeurIPS 2024.
- R. Zhang, J. Liu, Y. Ding, Z. Wang, Q. Wu, K. Ren. "Adversarial examples" for proof-of-learning. IEEE S&P 2022.
- X. Zhao, Y. Yao, H. Wu, X. Zhang. Structural watermarking to deep neural networks via network channel pruning. IEEE WIFS 2021.

## Code and data

Two repositories accompany this paper (Particle Community License 1.0): the watermark repository, with the code to
draw, label and read the mark, to write and read a trained identifier, network A, a verification script and the
attack demonstrations; and the page repository "Watch a neural network write", with network B, a browser engine, the
seal checker and a tool to seal a network with one's own key. A demonstration with screenshots of the mark, of a
changed copy and of the checker's output is at https://github.com/particlesoftware/watch-a-network-write/blob/main/DEMO.md.
The training script is not released. The author's public
signing key and its fingerprint are published at https://particlesoftware.eu/keys/.
