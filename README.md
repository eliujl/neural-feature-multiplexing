# Neural feature multiplexing

Reproducible synthetic experiments on feature recovery under planted co-activation constraints and different training histories, at fixed representation width. This repository contains a constrained antipodal encoder and a gradient-trained tied-weight binary autoencoder.

This repository is updated periodically as experiments from ongoing work are reproduced and checked. Studies with learned nonlinear decoders, small transformers and feature binding are in progress and will be added once reproduced.

## Reproduce

Use Python 3.11 in a separate virtual environment, activate it, then run:

```sh
# CPU-only PyTorch (much smaller download); omit the index URL for a CUDA build.
python -m pip install torch==2.1.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python toy_packing.py
python gradient_repacking.py
python make_figures.py
```

Results were produced with Python 3.11.5, NumPy 1.23.0, CPU PyTorch 2.1.1 and Matplotlib 3.8.2 on Windows, and reproduced from a fresh install of `requirements.txt` (NumPy 1.26.4) on Linux: `results.csv` identically, `gradient_results.csv` to within 4e-6.

`gradient_repacking.py` defaults to the three seeds and four protocols reported below and overwrites `gradient_results.csv`; use `--output` to write elsewhere.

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

## Mathematical scope

At fixed active count K, the sum of pairwise co-activation probabilities is K(K-1)/2. Decreasing average co-occurrence as dictionary size grows does not establish increased capacity. The weighted squared Gram overlap is a geometry diagnostic. Positive binary amplitudes and threshold decoding do not satisfy the zero-mean assumptions needed to equate it with total decoding error.

Background: [Toy Models of Superposition](https://transformer-circuits.pub/2022/toy_model/). These are separate constrained experiments, not a full reproduction of that work.

## License

Copyright 2026 J. Licensed under the [Apache License, Version 2.0](LICENSE); see [NOTICE](NOTICE).
