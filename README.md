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
python decoder_width.py
python decoder_width.py --seeds 1 --widths 6,8,10 --steps 18000 --output decoder_results_long.csv
python cooccurrence_shift.py
python make_figures.py
```

Results were produced with Python 3.11.5, NumPy 1.23.0, CPU PyTorch 2.1.1 and Matplotlib 3.8.2 on Windows, and reproduced from a fresh install of `requirements.txt` (NumPy 1.26.4) on Linux: `results.csv` identically, `gradient_results.csv` to within 4e-6.

`gradient_repacking.py` defaults to the three seeds and four protocols reported below and overwrites `gradient_results.csv`; use `--output` to write elsewhere.

`decoder_width.py` and `cooccurrence_shift.py` take about 7 and 13 minutes on two CPU cores (`--workers` sets the number of processes). Their results were produced with Python 3.11.18, NumPy 1.26.4, PyTorch 2.1.1 and Matplotlib 3.8.2 on Linux. NumPy 2 returns `np.argpartition`'s selections in a different order, which changes the structured samples drawn from each seed in every script here; results then differ at the level of seed-to-seed variation.

## Planted-pair result

Sixteen binary features share eight coordinates. Exactly four pairs are occupied per sample, with at most one member of each pair active. Pair members have opposite encoder signs. A specialized greedy matcher uses 10,000 training examples; evaluation uses 100,000 examples per condition, Gaussian noise σ=0.18, and thresholds ±0.5.

The checked run produced exact support recovery of 96.79% with learned pairings, 56.94% with random pairings, and 59.66% with unstructured supports and fixed pairing. Exact values and recall are in [results.csv](results.csv).

In the noiseless planted construction, coordinates are -1, 0, or +1 and support is exactly distinguishable. With independent Gaussian noise, exact recovery probability is q^4 r^4, where q=Φ(0.5/0.18) and r=2Φ(0.5/0.18)-1. A numerical test checks this prediction.

Conditions use separate samples and noise drawn from one seeded stream; this is not a paired comparison. The matcher is specialized to the planted design. Exclusivity alone cannot distinguish features assigned identical directions.

## Gradient result

Training uses normalized tied weights, binary cross entropy and noisy representations; validation is noiseless. B1000 and B500 train on B for 1,000 and 500 steps. A_B_continue trains on A for 500 steps then B for 500, preserving optimizer state. A_B_decay additionally reduces the learning rate tenfold.

At B step 500, three-seed mean BCE was 0.00392 (B1000), 0.01171 (B500), 0.00579 (A_B_continue), and 0.10943 (A_B_decay). Exact recovery was 100% for the first three and 66.79% for A_B_decay. Seed trajectories and sample standard deviations are in [gradient_results.csv](gradient_results.csv) and [validation_summary.json](validation_summary.json).

Training histories and budgets differ. The decay condition confounds history with learning rate; it does not isolate a general optimization barrier. Noiseless validation does not measure test-noise robustness.

![Recovery and training trajectories](recovery.png)

## Decoder result

The planted-pair result's feature distribution, read from learned codes by decoders of increasing strength. Sixteen binary features, exactly four active: *structured* samples occupy four of eight exclusive pairs, one member each (1,120 supports); *unstructured* samples are any four features (1,820 supports). The code is h = Wx + noise, with unit-norm columns in W and Gaussian noise σ=0.18 in training and evaluation. Each distribution and width N gets its own encoders, trained jointly with one of two decoders (three seeds, 6,000 updates):

- A *tied decoder* reuses the encoder's weights, as in the gradient result above. It projects the noisy code onto each feature's own column (Wᵀh), multiplies by a learned gain, adds a learned bias, and reports the features whose score is positive. Its encoder is the *tied code*.
- An *MLP decoder* is a separate network, with two hidden layers of 128 units, trained with the encoder. Its encoder is the *MLP code*.

Each code is also read by the *optimal decoder*: the maximum a posteriori (MAP) decoder, which scores every allowed support with the true noise model and support distribution and picks the most probable. For recovering the whole support it is Bayes-optimal: no decoder can recover more from that code. The MLP code is also read linearly: a linear MMSE estimate of x, then its four largest entries. A random Gaussian encoder read by the optimal decoder (the *random code*) shows what needs no learning.

The *nominal loading* is a reference scale, not a capacity comparison for the learned codes: the structured distribution's entropy divided by N·½log₂(1 + K/(Nσ²)), the capacity of N Gaussian channels with total transmit power K. Unit-norm encoder columns fix each feature's own contribution, but co-active columns can reinforce or cancel, so a learned code's actual signal power differs from K.

Exact support recovery (%) on 20,000 test samples, structured / unstructured, three-seed means:

| N | Nominal loading | Tied code, tied decoder | Tied code, optimal decoder | MLP code, MLP decoder | MLP code, linear MMSE + top four | MLP code, optimal decoder | Random code, optimal decoder |
|---:|---:|---|---|---|---|---|---|
| 4 | 1.01 | 7.2 / 4.5 | 71.4 / 49.3 | 16.0 / 3.7 | 8.7 / 1.8 | 40.8 / 15.9 | 51.3 / 42.8 |
| 6 | 0.76 | 39.6 / 23.0 | 87.2 / 71.7 | 74.7 / 35.5 | 41.0 / 16.4 | 92.9 / 63.8 | 79.9 / 74.1 |
| 8 | 0.63 | 91.4 / 57.4 | 98.5 / 70.1 | 97.4 / 75.4 | 94.6 / 39.6 | 99.8 / 93.3 | 91.7 / 89.3 |
| 10 | 0.54 | 97.0 / 54.0 | 99.9 / 95.5 | 97.9 / 92.0 | 99.4 / 64.1 | 99.9 / 99.4 | 95.3 / 93.6 |
| 12 | 0.48 | 97.2 / 73.5 | 99.9 / 99.7 | 98.3 / 97.0 | 99.0 / 87.0 | 99.9 / 99.8 | 97.4 / 96.6 |
| 16 | 0.41 | 98.1 / 97.8 | 99.9 / 99.9 | 98.3 / 97.7 | 98.4 / 99.9 | 99.9 / 99.9 | 98.7 / 98.3 |

Widths 3 and 5 and every seed are in [decoder_results.csv](decoder_results.csv); its `loading` column holds the nominal loading of each distribution.

Comparing decoders on the same code:

- From N=10 the structured advantage is mostly the decoder's. Optimal decoding of the same codes cuts it from 43.0 to 4.4 points on the tied code and from 5.8 to 0.5 points on the MLP code at N=10, and from 23.7 to 0.2 points on the tied code at N=12. From unstructured data at N=10, the tied decoder recovers 54.0% of supports and the optimal decoder 95.5% of the same tied code; a linear readout of the MLP code recovers 64.1%, the optimal decoder 99.4%.
- At N ≤ 8 much of it survives optimal decoding: at N=8, 28.3 points on the tied code (34.1 with its own decoder) and 6.5 points on the MLP code (22.0 with its own decoder); at N=4–6, 15.5–44.1 points on both codes. There, structured data is easier to carry, not only easier to read.
- The decoder a code is trained with changes the code. At N=8 the optimal decoder recovers 70.1% of unstructured supports from the tied code and 93.3% from the MLP code.
- The random code shows at most 8.5 points of advantage at any width, so most of the advantage comes from learning.

The planted-pair result above uses this feature distribution at N=8 with a threshold decoder. At N=8 here, optimal decoding of the same tied codes lowers the structured advantage only from 34.1 to 28.3 points; on the MLP codes it is 22.0 points with their own decoder and 6.5 with the optimal decoder.

The codes were trained for their own decoders, not for the optimal one, so the optimal decoder's recovery is a lower bound on what an encoder could make available. The MLP decoders are somewhat undertrained at small N. A longer-training check (seed 0, widths 6–10, 18,000 instead of 6,000 updates; [decoder_results_long.csv](decoder_results_long.csv)) raises unstructured MLP recovery from 35.3% to 49.8% at N=6 and from 74.5% to 79.7% at N=8, which leaves the conclusions unchanged. One feature count, one noise level, three seeds.

## Co-occurrence shift result

Same features, noise and models. Encoders are trained on structured samples with a fraction ε of unstructured ones (ε = 0, 0.01, 0.05, 0.2, 1) and tested on structured samples and on samples in which one exclusive pair is active together, plus one member of each of two other pairs (672 supports). Readouts: the decoder trained with the code, and MAP with the test set's own support prior (the optimal decoder for that test set), with the training prior, or with a uniform prior over all 1,820 supports. Three seeds; every readout is in [cooccurrence_results.csv](cooccurrence_results.csv).

- Exclusive training (ε=0) makes partners nearly antipodal at small widths: mean partner cosine −1.00 (tied) and −0.93 to −1.00 (MLP) at N=6–8. "Both partners active" then reads almost like "neither active", and no decoder recovers co-active pairs much above guessing which of the six silent pairs was cancelled (1/6): the optimal decoder recovers 18.9–19.8% (tied) and 20.0–27.2% (MLP) at N=6–8, against 76.7–95.8% from codes trained on unstructured data.
- Where the information survives, the decoder trained with the code still misses it. At N=12 the optimal decoder recovers 69.1% (tied) and 69.7% (MLP) of co-active pairs; the trained decoders recover 46.7% and 20.4%.
- A small fraction of violations in training repairs the code only when width is spare. For the MLP model the optimal decoder recovers 20.0, 29.4, 23.4 and 60.8% of co-active pairs at N=8 for ε = 0, 0.01, 0.05 and 0.2, and 69.7, 84.0, 99.5 and 99.9% at N=12, while its trained decoder keeps 96.2–99.0% on structured samples at N ≥ 8.
- If a fraction δ of inputs break the pairs, the exclusively trained MLP model with its own decoder beats the unstructured-trained one only below δ = 0.54, 0.23, 0.066, 0.018 and 0.005 at N = 6, 8, 10, 12 and 16.

MAP with the training prior recovers no co-active pair from an exclusively trained code by construction, since that prior excludes them. Three seeds, one feature count, one noise level.

![Decoder and co-occurrence results](decoders.png)

**a**, structured minus unstructured exact recovery for each code, read by its own decoder (solid) and by the optimal decoder (dashed): lines are three-seed means, points seed-matched differences. **b**, recovery of inputs in which an exclusive pair is active together, MLP-decoder model: lines are three-seed means, points seeds (hollow for the code's own decoder); dashed line, 1/6.

## Mathematical scope

At fixed active count K, the sum of pairwise co-activation probabilities is K(K-1)/2. Decreasing average co-occurrence as dictionary size grows does not establish increased capacity. The weighted squared Gram overlap is a geometry diagnostic. Positive binary amplitudes and threshold decoding do not satisfy the zero-mean assumptions needed to equate it with total decoding error.

Background: [Toy Models of Superposition](https://transformer-circuits.pub/2022/toy_model/). These are separate constrained experiments, not a full reproduction of that work.

## License

Copyright 2026 J. Licensed under the [Apache License, Version 2.0](LICENSE); see [NOTICE](NOTICE).
