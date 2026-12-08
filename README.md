# Neural feature multiplexing

Reproducible synthetic experiments on feature recovery under planted co-activation constraints and different training histories, at fixed representation width. This repository contains a constrained antipodal encoder, a gradient-trained tied-weight binary autoencoder, and a comparison of decoders, up to the Bayes-optimal one, on learned codes.

This repository is updated periodically as experiments from ongoing work are reproduced and checked. Studies with small transformers and feature binding are in progress and will be added once reproduced.

## Reproduce

Use Python 3.11 in a separate virtual environment, activate it, then run:

```sh
# CPU-only PyTorch (much smaller download); omit the index URL for a CUDA build.
python -m pip install torch==2.1.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python toy_packing.py
python gradient_repacking.py
python decoder_width.py --probability-output decoder_probability_metrics.csv
python decoder_width.py --seeds 1 --widths 6,8,10 --steps 18000 --output decoder_results_long.csv
python cooccurrence_shift.py
python make_figures.py
```

Results were produced with Python 3.11.5, NumPy 1.23.0, CPU PyTorch 2.1.1 and Matplotlib 3.8.2 on Windows, and reproduced from a fresh install of `requirements.txt` (NumPy 1.26.4) on Linux: `results.csv` identically, `gradient_results.csv` to within 4e-6.

`gradient_repacking.py` defaults to the three seeds and four protocols reported below and overwrites `gradient_results.csv`; use `--output` to write elsewhere.

The results of `decoder_width.py` and `cooccurrence_shift.py` were produced with Python 3.11.18, NumPy 1.26.4, PyTorch 2.1.1 and Matplotlib 3.8.2 on Linux. NumPy 2 returns `np.argpartition`'s selections in a different order, which changes the structured samples drawn from each seed in every script here; results then differ at the level of seed-to-seed variation.

## Setup and notation

Every experiment here encodes $L = 16$ binary features into $N$ real coordinates (the width, or number of neurons) and asks which features were active.

```mermaid
flowchart LR
    X["x ∈ {0,1}¹⁶<br/>K = 4 features active"] --> E["encoder W, N × 16<br/>one unit-norm column per feature"]
    E --> S(("+"))
    Z["noise z ~ N(0, σ²I)<br/>σ = 0.18"] --> S
    S --> H["code h ∈ ℝᴺ"]
    H --> D["decoder"]
    D --> XH["estimated x"]
```

$$h = Wx + z, \qquad W = [w_1 \ \cdots \ w_{16}] \in \mathbb{R}^{N \times 16}, \qquad \lVert w_i \rVert = 1, \qquad z \sim \mathcal{N}(0, \sigma^2 I_N).$$

The encoder is linear, with no activation; nonlinearity enters only in the decoders. The code $h$ is the sum of the $K = 4$ active columns plus noise. There are more features than coordinates ($L = 16 > N$ at every width below 16), so the sixteen columns cannot all be orthogonal: features share directions (superposition), and reading one feature picks up interference from the others. The *support* $S$ is the set of active features, and *exact recovery* means that a decoder returns the whole support correctly.

Feature distributions:

- *Structured:* the sixteen features form eight exclusive pairs (features 1 and 2, 3 and 4, and so on). Four of the eight pairs are occupied, with one member of each active, which allows $\binom{8}{4} \cdot 2^4 = 1{,}120$ supports, all equally likely.
- *Unstructured:* any four of the sixteen features, $\binom{16}{4} = 1{,}820$ supports.

Decoders. In communication terms the features are users with unit-energy signatures $w_i$, and $N$ is the spreading length.

- *Threshold decoder* (planted-pair result): each coordinate of $h$ is compared with $\pm 0.5$.
- *Tied decoder:* a matched filter for each feature, $s_i = g w_i^\top h + b_i$, with a learned gain $g$ and biases $b_i$; feature $i$ is reported when $s_i > 0$. Like a single-user matched-filter detector, it treats the other features' signals as noise.
- *Multilayer perceptron (MLP) decoder:* a separate network with two hidden layers of 128 units, trained jointly with the encoder.
- *Linear MMSE:* the linear minimum-mean-square-error estimate of $x$ from $h$, then its four largest entries.
- *Optimal decoder:* the maximum a posteriori (MAP) estimate $\hat S = \arg\max_S \ p(S) \exp\left(-\lVert h - W x_S \rVert^2 / 2\sigma^2\right)$, computed by exhaustive search over the allowed supports. For a fixed encoder and the true test prior, this joint detector maximizes the probability of exact support recovery.

## Planted-pair result

Width $N = 8$, one coordinate per exclusive pair. The encoder is constructed rather than trained: each pair shares one coordinate with opposite signs, $w_{2g-1} = +e_g$ and $w_{2g} = -e_g$, where $e_g$ is the one-hot vector of coordinate $g$, so each coordinate of the noiseless code is $-1$, $0$ or $+1$. Which features form the pairs is *learned* from data: a greedy matcher counts co-activations in 10,000 training samples and pairs each feature with one it never co-occurs with. Here it recovers the eight true pairs. The threshold decoder reports a pair's first member when $h_g > 0.5$ and its second when $h_g < -0.5$, halfway between the levels. Evaluation uses 100,000 samples per condition and $\sigma = 0.18$.

Exact support recovery was 96.79% with the learned pairing, 56.94% with a random pairing of the sixteen features (two co-active features can then share a coordinate, where their opposite signs cancel), and 59.66% when the test data are unstructured but the learned pairing is kept. Exact values and recall are in [results.csv](results.csv).

With independent Gaussian noise, an occupied coordinate is read correctly with probability $q = \Phi(0.5/\sigma)$ and an empty one with probability $r = 2\Phi(0.5/\sigma) - 1$, where $\Phi$ is the standard normal CDF. All eight coordinates, four occupied and four empty, are correct with probability $q^4 r^4$: 96.76% at $\sigma = 0.18$ ($q = 0.99726$, $r = 0.99453$), against 96.79% measured. A numerical test checks this prediction.

Conditions use separate samples and noise drawn from one seeded stream; this is not a paired comparison. The matcher is specialized to the planted design. Exclusivity alone cannot distinguish features assigned identical directions.

## Gradient result

The encoder is trained with a tied decoder (normalized tied weights), binary cross entropy and noisy representations; validation is noiseless. B1000 and B500 train on B for 1,000 and 500 steps. A_B_continue trains on A for 500 steps then B for 500, preserving optimizer state. A_B_decay additionally reduces the learning rate tenfold.

At B step 500, three-seed mean BCE was 0.00392 (B1000), 0.01171 (B500), 0.00579 (A_B_continue), and 0.10943 (A_B_decay). Exact recovery was 100% for the first three and 66.79% for A_B_decay. Seed trajectories and sample standard deviations are in [gradient_results.csv](gradient_results.csv) and [validation_summary.json](validation_summary.json).

Training histories and budgets differ. The decay condition confounds history with learning rate; it does not isolate a general optimization barrier. Noiseless validation does not measure test-noise robustness.

![Recovery and training trajectories](recovery.png)

## Decoder result

The planted-pair result's feature distributions, now with trained encoders at widths $N$ = 3 to 16. Each distribution and width gets its own encoders, trained jointly with a tied decoder (the *tied code*) or with an MLP decoder (the *MLP code*): three seeds, 6,000 updates, $\sigma = 0.18$ in training and evaluation. Each code is also read by the optimal (MAP) decoder, and the MLP code by linear MMSE. A random Gaussian encoder read by the optimal decoder (the *random code*) shows what needs no learning.

The *nominal loading* $\rho$ compares the source entropy $H(S)$ with the capacity of $N$ parallel Gaussian channels that share total signal power $P$. The structured source has $\log_2 1120 = 10.13$ bits of entropy, and the unstructured source has $\log_2 1820 = 10.83$ bits.

$$\rho = \frac{H(S)}{C}, \qquad C = \frac{N}{2} \log_2\left(1 + \frac{P}{N\sigma^2}\right), \qquad P = K = 4.$$

$P = K$ is the signal power when the active columns add in power, as orthogonal columns do. In a learned code they can reinforce or cancel, since $\lVert Wx \rVert^2 = K + 2\sum_{i \lt j \text{ in } S} w_i^\top w_j$. The plot uses the same nominal power reference for every encoder.

![Exact support recovery by width and nominal loading for tied, MLP, and random codes](decoder_recovery.png)

The markers on the lines are three-seed means. The shaded region covers nominal loading above one, with its boundary interpolated between tested widths for each distribution. The top-four readouts on the random code rank matched-filter scores. With unstructured data the two top-four variants coincide.

$\rho=1$ falls between $N=4$ and $N=5$ for both sources. At $N=4$ the structured tied code already reaches 71.4% recovery with MAP at $\rho=1.01$, while its own decoder reaches 7.2%. The guide compares entropy with a Gaussian capacity reference at nominal power. The experiment measures exact recovery from a finite-dimensional observation with a particular encoder and decoder.

At $N=8$ the eight exclusive pairs can use eight mutually orthogonal axes, with opposite signs for the two features on each axis. The structured source occupies each axis at most once per input. Under this source, the tied decoder goes from 69.2% at $N=7$ to 91.4% at $N=8$, and the linear MMSE readout of the MLP code goes from 69.7% to 94.6%. MAP already reaches 94.4% and 99.1% on those same two codes at $N=7$.

Exact support recovery (%) on 20,000 test samples per seed and distribution. Each cell shows the structured / unstructured three-seed means.

| N | Nominal<br>loading ρ | Tied code,<br>tied decoder | Tied code,<br>optimal decoder | MLP code,<br>MLP decoder | MLP code, linear<br>MMSE + top four | MLP code,<br>optimal decoder | Random code,<br>optimal decoder |
|---:|---:|---|---|---|---|---|---|
| 3 | 1.25 | 1.8 / 1.1 | 42.3 / 29.6 | 1.5 / 0.9 | 2.5 / 0.8 | 13.2 / 6.7 | 28.8 / 21.5 |
| 4 | 1.01 | 7.2 / 4.5 | 71.4 / 49.3 | 16.0 / 3.7 | 8.7 / 1.8 | 40.8 / 15.9 | 51.3 / 42.8 |
| 5 | 0.87 | 18.6 / 10.7 | 85.9 / 62.9 | 47.9 / 10.5 | 19.9 / 4.4 | 73.9 / 29.9 | 69.3 / 61.4 |
| 6 | 0.76 | 39.6 / 23.0 | 87.2 / 71.7 | 74.7 / 35.5 | 41.0 / 16.4 | 92.9 / 63.8 | 79.9 / 74.1 |
| 7 | 0.69 | 69.2 / 38.5 | 94.4 / 71.3 | 94.0 / 61.9 | 69.7 / 31.2 | 99.1 / 85.0 | 87.5 / 83.4 |
| 8 | 0.63 | 91.4 / 57.4 | 98.5 / 70.1 | 97.4 / 75.4 | 94.6 / 39.6 | 99.8 / 93.3 | 91.7 / 89.3 |
| 9 | 0.58 | 96.9 / 51.9 | 99.9 / 87.2 | 97.7 / 86.2 | 99.7 / 54.8 | 99.9 / 97.8 | 94.3 / 92.5 |
| 10 | 0.54 | 97.0 / 54.0 | 99.9 / 95.5 | 97.9 / 92.0 | 99.4 / 64.1 | 99.9 / 99.4 | 95.3 / 93.6 |
| 12 | 0.48 | 97.2 / 73.5 | 99.9 / 99.7 | 98.3 / 97.0 | 99.0 / 87.0 | 99.9 / 99.8 | 97.4 / 96.6 |
| 16 | 0.41 | 98.1 / 97.8 | 99.9 / 99.9 | 98.3 / 97.7 | 98.4 / 99.9 | 99.9 / 99.9 | 98.7 / 98.3 |

Every seed is in [decoder_results.csv](decoder_results.csv); its `loading` column holds the nominal loading of each distribution, and its `*_top4` and `*_top4_pairs` columns hold the readouts described below.

Comparing decoders on the same code:

- From N=10 the structured advantage is mostly the decoder's. Optimal decoding of the same codes cuts it from 43.0 to 4.4 points on the tied code and from 5.8 to 0.5 points on the MLP code at N=10, and from 23.7 to 0.2 points on the tied code at N=12. From unstructured data at N=10, the tied decoder recovers 54.0% of supports and the optimal decoder 95.5% of the same tied code; a linear readout of the MLP code recovers 64.1%, the optimal decoder 99.4%.
- A structured advantage remains under MAP at smaller widths. At $N=7$ it is 23.1 percentage points for the tied code and 14.1 for the MLP code. At $N=9$ it is 12.6 and 2.1 points, respectively. The structured source has 0.70 fewer bits of support entropy, and these experiments train a separate encoder for each distribution and give MAP the corresponding prior.
- At $N=8$, MAP recovers 70.1% of unstructured supports from the tied code and 93.3% from the MLP code.
- With the random encoder and matched priors, the structured advantage under MAP is at most 8.5 percentage points over the widths tested.

What a decoder needs to know. The tied and MLP decoders threshold each feature on its own, while the optimal decoder searches only the allowed supports: exactly four active features and, for structured data, one member per occupied pair. Two readouts in between separate these. *Top four* takes the four highest scores of a code's own decoder, so it knows $K$. *Top four, one per pair* takes the best member of each pair and then the four best pairs, so it knows $K$ and the pairs; for unstructured data, which have no pairs, it is the same as top four. Exact support recovery (%), structured / unstructured, three-seed means:

| N | Tied code:<br>own decoder | Top<br>four | Top four,<br>one per pair | Optimal<br>decoder |
|---:|---|---|---|---|
| 3 | 1.8 / 1.1 | 4.1 / 3.0 | 4.1 / 3.0 | 42.3 / 29.6 |
| 4 | 7.2 / 4.5 | 11.7 / 7.4 | 11.7 / 7.4 | 71.4 / 49.3 |
| 5 | 18.6 / 10.7 | 27.4 / 16.3 | 27.4 / 16.3 | 85.9 / 62.9 |
| 6 | 39.6 / 23.0 | 50.8 / 32.0 | 50.8 / 32.0 | 87.2 / 71.7 |
| 7 | 69.2 / 38.5 | 83.3 / 49.0 | 83.3 / 49.0 | 94.4 / 71.3 |
| 8 | 91.4 / 57.4 | 96.1 / 61.4 | 96.1 / 61.4 | 98.5 / 70.1 |
| 9 | 96.9 / 51.9 | 99.9 / 64.8 | 99.9 / 64.8 | 99.9 / 87.2 |
| 10 | 97.0 / 54.0 | 99.9 / 72.4 | 99.9 / 72.4 | 99.9 / 95.5 |
| 12 | 97.2 / 73.5 | 99.9 / 88.3 | 99.9 / 88.3 | 99.9 / 99.7 |
| 16 | 98.1 / 97.8 | 99.9 / 99.9 | 99.9 / 99.9 | 99.9 / 99.9 |

| N | MLP code:<br>own decoder | Top<br>four | Top four,<br>one per pair | Optimal<br>decoder |
|---:|---|---|---|---|
| 3 | 1.5 / 0.9 | 9.0 / 4.2 | 9.1 / 4.2 | 13.2 / 6.7 |
| 4 | 16.0 / 3.7 | 31.8 / 10.9 | 32.2 / 10.9 | 40.8 / 15.9 |
| 5 | 47.9 / 10.5 | 61.3 / 22.3 | 61.7 / 22.3 | 73.9 / 29.9 |
| 6 | 74.7 / 35.5 | 84.2 / 51.1 | 84.4 / 51.1 | 92.9 / 63.8 |
| 7 | 94.0 / 61.9 | 97.0 / 72.9 | 97.1 / 72.9 | 99.1 / 85.0 |
| 8 | 97.4 / 75.4 | 99.5 / 84.2 | 99.5 / 84.2 | 99.8 / 93.3 |
| 9 | 97.7 / 86.2 | 99.8 / 92.4 | 99.8 / 92.4 | 99.9 / 97.8 |
| 10 | 97.9 / 92.0 | 99.8 / 96.2 | 99.8 / 96.2 | 99.9 / 99.4 |
| 12 | 98.3 / 97.0 | 99.8 / 99.2 | 99.8 / 99.2 | 99.9 / 99.8 |
| 16 | 98.3 / 97.7 | 99.8 / 99.8 | 99.8 / 99.8 | 99.9 / 99.9 |

- Knowing $K$ helps most where the own decoder's thresholds miss unstructured supports: from the tied code at N=10 recovery rises from 54.0% to 72.4%, and from the MLP code at N=6 from 35.5% to 51.1%. On the tied code it cuts the structured advantage from 43.0 to 27.5 points at N=10 and from 23.7 to 11.5 points at N=12.
- Enforcing one member per pair improved structured recovery by at most 0.055 percentage points for the tied decoder and 0.445 for the MLP decoder across the three-seed means at each width. At $N=8$ (seed 2), the unconstrained tied readout selected both members of a pair on 657 of 20,000 examples. Exactly antipodal columns give opposite raw matched-filter scores, while the tied decoder adds feature-specific biases and the MLP decoder computes its own scores. The same pair constraint improved structured matched-filter recovery by up to 6.2 points on the random code.
- Joint detection can substantially improve recovery from a fixed code. With a uniform prior over admissible supports of size $K$ and unit-norm columns, MAP maximizes $\sum_{i \in S} w_i^\top h - \sum_{i \lt j \text{ in } S} w_i^\top w_j$. The matched-filter rule maximizes the first sum over the same supports. On the random code at $N=9$, the pair-constrained matched filter recovers 13.0% of structured supports and MAP recovers 94.3%. For the learned decoders, MAP scores candidate supports using the model likelihood in place of the learned feature scores. On the tied code at $N=10$, unstructured recovery rises from 72.4% with top four to 95.5% with MAP.

The planted-pair result above uses this feature distribution at N=8 with a threshold decoder. At N=8 here, optimal decoding of the same tied codes lowers the structured advantage only from 34.1 to 28.3 points; on the MLP codes it is 22.0 points with their own decoder and 6.5 with the optimal decoder.

Each encoder was optimized for its own readout. Its MAP score provides a benchmark for what an encoder can achieve under the same source and width constraints. A longer-training check used seed 0 at widths 6, 8, and 10. With 18,000 updates in place of 6,000, unstructured MLP recovery rose from 35.3% to 49.8% at $N=6$ and from 74.5% to 79.7% at $N=8$. [Longer-training results](decoder_results_long.csv)

### Log-scale recovery errors and feature probabilities

On log-log axes, the structured tied code's top-four support error drops from 16.7% to 3.91% to 0.13% across $N=7,8,9$. For unstructured inputs the corresponding error is still 35.2% at $N=9$. The sharpest changes depend on the source and readout.

![Exact-support error on logarithmic axes with width and nominal loading guides](decoder_exact_error_loglog.png)

Binary cross-entropy (BCE) measures how much probability the decoder assigns to the correct value of each feature, averaged over the 16 features and noisy test inputs, in nats per feature. The learned curves use probabilities from the decoder logits. The matched posterior curves sum the probabilities of all admissible supports containing each feature, using the same encoder, Gaussian noise model and test prior.

![Binary cross-entropy for learned feature probabilities and matched posterior marginals](decoder_feature_bce.png)

At structured $N=4$, near the nominal loading crossing, the tied and MLP codes have nearly equal posterior BCE (0.187 nats per feature), with MAP support errors of 28.6% and 59.2%, respectively. Their joint posterior log losses are 1.14 and 2.19 bits per support. At structured $N=9$, the tied code has about 0.13% support error with either top-four or MAP decoding. Its learned BCE is 0.00732 versus 0.000456 for the matched posterior marginals, a factor of 16. These comparisons use the same three seeds as the recovery sweep. [Per-seed probability metrics](decoder_probability_metrics.csv)

## Co-occurrence shift result

Same features, noise and models. Encoders are trained on structured samples with a fraction $\varepsilon$ of unstructured ones ($\varepsilon$ = 0, 0.01, 0.05, 0.2, 1) and tested on structured samples and on samples in which one exclusive pair is active together, plus one member of each of two other pairs ($8 \cdot \binom{7}{2} \cdot 2^2 = 672$ supports). Readouts: the decoder trained with the code, and MAP with the test set's own support prior (the optimal decoder for that test set), with the training prior, or with a uniform prior over all 1,820 supports. Three seeds; every readout is in [cooccurrence_results.csv](cooccurrence_results.csv).

- Exclusive training (ε=0) makes partners nearly antipodal at small widths: mean partner cosine −1.00 (tied) and −0.93 to −1.00 (MLP) at N=6–8. "Both partners active" then reads almost like "neither active", and no decoder recovers co-active pairs much above guessing which of the six silent pairs was cancelled (1/6): the optimal decoder recovers 18.9–19.8% (tied) and 20.0–27.2% (MLP) at N=6–8, against 76.7–95.8% from codes trained on unstructured data.
- Where the information survives, the decoder trained with the code still misses it. At N=12 the optimal decoder recovers 69.1% (tied) and 69.7% (MLP) of co-active pairs; the trained decoders recover 46.7% and 20.4%.
- A small fraction of violations in training repairs the code only when width is spare. For the MLP model the optimal decoder recovers 20.0, 29.4, 23.4 and 60.8% of co-active pairs at N=8 for ε = 0, 0.01, 0.05 and 0.2, and 69.7, 84.0, 99.5 and 99.9% at N=12, while its trained decoder keeps 96.2–99.0% on structured samples at N ≥ 8.
- If a fraction δ of inputs break the pairs, the exclusively trained MLP model with its own decoder beats the unstructured-trained one only below δ = 0.54, 0.23, 0.066, 0.018 and 0.005 at N = 6, 8, 10, 12 and 16.

MAP with the training prior recovers no co-active pair from an exclusively trained code by construction, since that prior excludes them. Three seeds, one feature count, one noise level.

![Decoder and co-occurrence results](decoders.png)

**a**, structured minus unstructured exact recovery for each code, read by its own decoder (solid) and by the optimal decoder (dashed): lines are three-seed means, points seed-matched differences. **b**, recovery of inputs in which an exclusive pair is active together, MLP-decoder model: lines are three-seed means, points seeds (hollow for the code's own decoder); dashed line, 1/6.

## Mathematical scope

At fixed active count $K$, the sum of pairwise co-activation probabilities is $K(K-1)/2$. Decreasing average co-occurrence as dictionary size grows does not establish increased capacity. The weighted squared Gram overlap is a geometry diagnostic. Positive binary amplitudes and threshold decoding do not satisfy the zero-mean assumptions needed to equate it with total decoding error.

Background: [Toy Models of Superposition](https://transformer-circuits.pub/2022/toy_model/). These are separate constrained experiments, not a full reproduction of that work.

## License

Copyright 2026 J. Licensed under the [Apache License, Version 2.0](LICENSE); see [NOTICE](NOTICE).
