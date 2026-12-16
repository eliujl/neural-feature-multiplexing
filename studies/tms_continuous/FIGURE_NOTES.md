# How to read and reproduce the continuous figures

[Main comparison](../../README.md#part-1-continuous-features-in-two-dimensions) · [First figure](#first-figure) · [Powell and BP](#powell-and-backpropagation) · [Neural training](#neural-training) · [Pentagon training](#training-at-the-pentagon) · [Test samples](#test-samples) · [Measured error](#measured-error) · [ReLU bound](#the-single-relu-bound) · [Six features](#six-features) · [Saved starts](#starting-from-tms) · [Commands](#reproducing-the-figures)

Each feature is independently active with probability 0.05. Active amplitudes are independent uniform draws on [0,1]. The encoder has two outputs and no bias. We fix the expected squared signal norm at two and add independent Gaussian noise with SD 0.01 per coordinate unless stated otherwise. The tables measure squared vector error divided by expected input energy, $Lp/3$. The Bayesian decoder estimates amplitudes by averaging over the empty set, singletons and pairs unless a comparison explicitly uses all supports. It receives the prior and noise level. It does not observe the active count in the main experiment.

## First figure

The [opening figure](../../figures/readout_crossover.png) uses one five-feature sample of **638,976** observations for every cell. Within a column the encoder matrices and observations stay fixed across rows. Within a row we repeat the same decoding method for each matrix. Neural weights are trained separately, and both posterior means are computed with the matrix used to make the observation. Across columns we reuse the underlying features and Gaussian noise. Read the [mean scores and test intervals](../../data/refinement/cross_models.csv) and [individual scores](../../data/refinement/cross_by_run.csv) alongside the figure.

- Columns 1–4 show the frozen TMS baseline, Original Powell (perturbed starts), Powell + BP and Full-posterior BP. Powell + BP refines the winner of an expanded search that also used the saved TMS weights as a starting point. Full-posterior BP is described in the [search update](#five-feature-search-update). Their norm ratios are $R=1.01$, $7.25$, $14.55$ and $15.55$. The expanded winner before BP ($R=11.02$) is not shown. Its scores on the same draws are in the mean-score file under `expanded`: 0.24400, 0.21072 and 0.05555 for the three neural rows, and 0.01094 and 0.01073 for the two posterior means.
- Column 5 averages scores across [five encoders](../../data/untied_120k.csv) trained from the TMS baseline with untied ReLU for 120,000 steps. The vectors shown are from run 2 (zero-based), closest to the original mean untied error. Its norm ratio is 28.74. None of the five runs was subject to a leverage cap. Every encoder in this column was scored under every decoder.
- For each cell in the first three rows, we average five runs. Each run trains a new neural decoder for 6,000 steps on a frozen encoder. In the last column we pair one run with each of the five matrices. The two values below the grid compare a new untied decoder trained for 6,000 steps on each frozen matrix (mean 0.05577, repeated from the last column) with the [saved untied decoders](../../data/refinement/long_heads.csv) trained alongside those matrices (mean 0.05411). Their previous test gave 0.0537. Both ReLU rows start from zero decoder biases. The frozen comparison in section 3 uses the same settings and draws. The first table in section 1 retains the earlier test and ReLU initialization of −0.05.
- With the same MLP budget, the last column beat the original Powell design in all five paired runs, by [0.00196 on average](../../data/refinement/mlp_contrasts.csv). [Continuing MLP training](#longer-mlp-training) reverses that ranking. The end-to-end MLP result in section 3 is a different experiment.
- The last two rows use the [posterior means](../../data/refinement/cross_vs_full.csv) over 16 and 32 sets. The excess is $100(D_{K\le2}/D_{\mathrm{full}}-1)$ percent, using mean scores for the five long runs. The two-feature restriction is on the decoder's prior support. Both scores cover every true count. For columns 1–3 and 5 we used quadrature orders 24 and 20 respectively and [checked higher orders](../../data/refinement/cross_quadrature.csv) on a fixed subsample. For column 4 we used order 24 for both decoders and [checked against order 40](#five-feature-search-update).

### The top-left cell

With decoder types in rows and encoders in columns, $D_{11}=0.1069291$ is the smallest observed value in row 1 and the largest in column 1. In that sense it is a saddle point of the measured matrix. The column ranking depends on a difference of just 6.5 millionths, which these draws do not resolve. An untied ReLU can represent any tied one, so its minimum possible error on a fixed encoder is at most the tied minimum. The two minima need not be equal. Here we want to reduce error in both directions. The lowest measured error is **0.00953** for the full posterior mean on Full-posterior BP.

The ordering at the top of column 1 is close. On the same pentagon the untied ReLU scores 0.1069226. The paired difference (tied minus untied) is $6.50\times10^{-6}$ with a 95% interval of $[-0.21,13.22]\times10^{-6}$. The interval includes zero. The [numerical replay](../../code/verify_crossover.py) averages the losses from the five training runs for each input before computing the paired difference and its stratified standard error. The interval covers test sampling with the trained weights held fixed. This table alone says nothing about the curvature of the continuous training loss. See [training at the pentagon](#training-at-the-pentagon) for the separate test of local stability.

## Decoder initialization

**Freezing the encoder leaves a choice.** We can keep the decoder learned with it or start a new one. In the last column these choices use the same untied ReLU architecture. We froze the same five matrices. For each matrix, the three decoder training runs used identical minibatches and noise. We started Adam with fresh optimizer state. Steps below count decoder updates since freezing, including the first 6,000.

| Untied ReLU on the last column | 6,000 extra steps | 120,000 extra steps | 120,000 extra steps on a second test |
|:--|--:|--:|--:|
| Continue from the jointly trained weights and biases | 0.054117 | 0.054111 | 0.054316 |
| New decoder, initial biases −0.05 | 0.412800 | 0.412797 | 0.415772 |
| New decoder, same initial weights, biases zero | 0.055771 | 0.054111 | 0.054316 |

The jointly trained decoders scored **0.054112** before these extra updates. The [continuations](../../data/decoder_check/continuation.csv) show a small fluctuation after 6,000 steps. Only the negative-bias restart stalled near 0.413. The [comparison across all five columns](../../data/decoder_check/bias_comparison.csv) applies each initialization to both ReLU rows without choosing a different start for each cell. We chose zero after diagnosing the failed restart and applied it across both rows in the opening figure. Biases remain trainable.

![With initial bias −0.05 error stays near 0.413. With zero initial bias it approaches the original 0.05411. The two shortest encoder columns account for most of the difference.](../../figures/silent_outputs.png)

**Why two outputs went silent.** We initialized the new decoder with $V=g_0 W^\top$ where $g_0=0.05176116$. With feature $i$ active alone and no noise, its input to ReLU is $g_0\lVert w_i\rVert^2 x_i+b_i$. For the two shortest columns, even at $x_i=1$ the positive term is below 0.018 in every run. An initial bias of −0.05 more than cancels it. Noise and other features can still change the input. In the [actual test](../../data/decoder_check/by_feature.csv), both outputs were zero on all 638,976 examples in all five runs after 6,000 updates. They contributed **0.39806 of 0.41280**. Ignoring two equally important features costs $2/5$ in expectation.

A negative input to ReLU gives zero gradient to that output's weights and bias. We made two copies of each stalled decoder at step 6,000, reset only the two affected biases in one copy, and ran both for 6,000 further updates on identical batches. Of [383,742 active feature occurrences](../../data/decoder_check/rescue_train.csv), the unchanged outputs fired on zero and the reset outputs on 339,437. The resulting scores were **0.41280 and 0.05577**. See the [training curves](../../data/decoder_check/figure_learning.csv) and the rows `unchanged_6000` and `revived_6000` in the continuation data.

### ReLU optimization from multiple starting points

We also optimized each decoder on the same nine distinct frozen matrices with [multiple starts](../../code/relu_multistart.py). L-BFGS-B used weighted Sobol draws for every active set, then refined up to three distinct solutions on a larger grid of 103,424 points. Selection used the integration grid. The table reports the opening test. Columns 1–4 each have one matrix. Column 5 averages the five matrices.

| Multiple starts | TMS baseline | Original Powell | Expanded Powell | Powell + BP | Trained with untied ReLU |
|:--|--:|--:|--:|--:|--:|
| Tied ReLU | 0.10692 | 0.42616 | 0.24399 | 0.25168 | 0.64500 |
| Untied ReLU | 0.10689 | 0.21384 | 0.21070 | 0.21070 | 0.05411 |

The [results from multiple starting points](../../data/decoder_check/multistart.csv) preserve the winning column in each ReLU row. They also reduce the tied score on the original Powell design from 0.45142 to 0.42616. Training still matters. Neither method guarantees a global optimum.

**Why tied ReLU remains poor in the last column.** Its single gain $c \gt 0$ imposes slopes $a_i=c\lVert w_i\rVert^2$. Conditional on all other features and the noise, the prediction is $\mathrm{ReLU}(a_i x_i+d_i)$, where $d_i$ collects the terms fixed by this conditioning. Independence preserves the distribution of $x_i$. Even allowing a separately optimal offset for every realization, the minimum squared error divided by $\mathbb{E}[x_i^2]$ is a function of the slope $a$ alone.

- For $0\le a\le 1$, $f(a)=(1-3p/4)(1-a)^2$.
- For $a \gt 1$, $f(a)=((a-1)/(a+1))^2$.

For $a\le1$ the minimizing offset $d$ is $(1-a)p/2$. For $a \gt 1$, integrating over the uniform active amplitudes gives the optimal threshold $-d/a=(a-1)/(a+1)$. Thus $D\ge \frac{1}{5}\sum_i f(c\lVert w_i\rVert^2)$. The minimizing gain lies between the reciprocals of the largest and smallest squared norms by monotonicity. Splitting this range into 100,000 logarithmic intervals and minimizing each term separately within each interval gives a conservative lower bound. Averaged over these five encoders the bound exceeds **0.5727**. Untied ReLU has a separate scale and direction per feature.

## Longer MLP training

The opening figure compares new neural decoders at 6,000 steps. We continued all 25 MLPs from those checkpoints, with the same training schedule and matched batches within each repeat. Only the decoders trained. The [scores and individual runs](../../data/decoder_check/mlp_training.csv) and [paired differences](../../data/decoder_check/mlp_gaps.csv) use the same samples at every step.

| Total MLP steps | TMS baseline | Original Powell | Expanded Powell | Powell + BP | Trained with untied ReLU |
|--:|--:|--:|--:|--:|--:|
| 6,000 | 0.05453 | 0.04123 | 0.05555 | 0.05401 | **0.03927** |
| 60,000 | 0.05054 | **0.02755** | 0.03566 | 0.03498 | 0.03152 |
| 120,000 | 0.04976 | **0.02498** | 0.03185 | 0.03122 | 0.03038 |
| 180,000 | 0.04933 | **0.02363** | 0.02975 | 0.02903 | 0.02984 |
| 240,000 | 0.04910 | **0.02306** | 0.02873 | 0.02806 | 0.02961 |

The MLP on the encoders trained with untied ReLU has the lowest mean error at 6,000 steps. The original Powell design leads at every longer checkpoint on both tests. At 240,000 steps the second test gives **0.02307** for the original Powell design and **0.02974** for the last column, a paired difference of 0.00667 (95% interval 0.00652 to 0.00683). Even in that last column the final 60,000 steps still reduced error by 0.000226. We report fixed training budgets. These runs do not establish convergence.

### Test samples for the decoder checks

The first test is the 638,976-draw sample from the opening figure. We used it to diagnose initialization, so the correction is exploratory. The second test has 614,400 independently seeded draws, with 12,288, 131,072, 393,216, 65,536, 8,192 and 4,096 observations at counts zero through five. Both tests reweight the strata to the Bernoulli source with $p=0.05$. Each uses the same unit-power matrices and Gaussian noise SD 0.01. Intervals measure sampling error conditional on the trained models. They exclude variation from retraining. In the bias comparison, differences are zero minus negative. The MLP differences subtract the indicated reference model and step.

### Posterior means and numerical precision

The two rows require no training. The last column scored 0.02512 for sets of size at most two and 0.02486 for all sets. On the second test the scores were 0.02528 and 0.02500. Increasing quadrature orders from 24 to 40 and 20 to 32 respectively changed each predicted coordinate by less than $10^{-13}$ on a [subset of 6,084 observations per matrix](../../data/decoder_check/bayes_check.csv). This checks numerical integration on the subset. The two methods still average over different sets.

### Five-feature search update

Full-posterior BP, column 4 of the opening figure, came from a separate experiment that trained the encoder through the **full posterior mean** for 8,000 updates from a TMS starting point. In that run the training noise SD decreased from 0.08 to 0.01. The run had no leverage cap. Its final leverage ratio $\kappa=16.55$ exceeded the limit of 16 used for the main search.

We kept all five feature-vector directions and raised each length to the same power, about 0.986405. We chose the exponent to bring $\kappa$ to 15.95, then normalized the average signal power to one per coordinate. The physical norm ratio $R$ is 15.55, compared with 14.55 for Powell + BP. The final matrix satisfies the same limits as Powell + BP. The two training procedures and their compute budgets differ.

We froze this matrix before the two comparisons below. Within a row both encoders receive the same source examples and noise. The opening figure uses 638,976 examples. A separate check uses 319,488 fresh examples. Both tests include every active count. The two-feature restriction applies only to the candidate supports in that decoder.

| Test | Posterior mean | Powell + BP | Adjusted encoder | Reduction in D [paired 95% interval] | Relative |
|---|---|---:|---:|---:|---:|
| Opening figure | Full | 0.0101344 | 0.0095345 | 0.000600 [0.000492, 0.000707] | 5.9% |
| Opening figure | Up to two | 0.0103365 | 0.0097321 | 0.000604 [0.000497, 0.000712] | 5.8% |
| Fresh check | Full | 0.0101650 | 0.0094749 | 0.000690 [0.000540, 0.000841] | 6.8% |
| Fresh check | Up to two | 0.0103755 | 0.0096846 | 0.000691 [0.000540, 0.000842] | 6.7% |

The percentages and differences use unrounded scores. Raising the integration order from 24 to 40 on every 53rd example changed each checked prediction by less than $10^{-8}$. The intervals describe sampling uncertainty for the two fixed encoders. The second sample checks the observed gain independently of the opening figure’s draws. The [matrices](../../data/refinement/full_posterior_bp.csv) give the archived encoder, the exponent and the adjusted encoder.

We then trained and scored the three neural decoders on the adjusted encoder using the opening figure’s recipe and test draws. Each decoder had five runs of 6,000 steps, with the ReLU biases initialized to zero. The results are 0.40832 for tied ReLU, 0.21304 for untied ReLU and 0.04410 for the MLP. We first checked the training code on Powell + BP. It reproduced all 15 recorded runs, within $10^{-10}$ for tied and untied ReLU and $10^{-5}$ for the MLP. The encoder also joins the [noise sweep](#test-samples). It still beats the pentagon at SD 0.05 and trails it at 0.10, on both the shared and the fresh draws.

<details>
<summary>Reproduce the two paired comparisons</summary>

Build the full posterior library as described [below](#reproducing-the-figures). Run this Python snippet from the repository root. The two rows of the array give the archived encoder before the adjustment. The snippet checks integration accuracy by comparing predictions at orders 24 and 40 on every 53rd observation from each sample. Each test prints Powell + BP and the adjusted encoder, followed by the paired reduction. The full posterior comes first.

```python
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0, "code")
import score_maps as sm
from score_diagnostics import designs
from score_refinement import errors, geometry, sample, unit
from verify_crossover import all_sets

sm.LIB = Path("code/full_posterior.dll" if sys.platform == "win32"
              else "code/full_posterior.so").resolve()
full = all_sets(sm.LIB)
base = designs(5)["refined"]
w = np.array([
    [-0.1879763824984866, -3.0605573239704, 7.004350584867908, 0.15327853358375457, 0.3773773471097705],
    [-3.054481400414886, -0.41815135275306575, 0.6466017045816811, 7.378316508135532, 0.25782728644249364],
])
a = 0.9864050393240962
candidate = unit(w * np.linalg.norm(w, axis=0)**(a-1))
print("R, kappa", geometry(candidate))

for s in (sample(5), sm.Sample(5, [8192, 65536, 196608, 32768, 8192, 8192], 774400000)):
    for decoder in (full, sm.solve):
        old, new = [errors(s, m, 3, posterior=decoder, order=24)
                    for m in (base, candidate)]
        print(len(s.x), s.score(old), s.score(new), s.stats(old-new))
        for w_test in (base, candidate):
            h = s.obs(w_test, sm.SD)[::53]
            y24, y40 = [decoder(w_test, h, sm.SD, order=q) for q in (24, 40)]
            assert np.max(np.abs(y24 - y40)) < 1e-8
```

</details>

## Powell and backpropagation

![Validation trajectories for all three five-feature runs from each Powell winner. One run from the winner of the perturbed search ends worse than its starting matrix. Both selected checkpoints occur at 2,048 steps.](../../figures/powell_bp.png)

**Choosing the starting encoders.** At each feature count we trained five TMS-style encoders with tied ReLU. We then evaluated those five encoders and the five Original Powell candidates with the same Bayesian decoder on separate validation data. We selected the minimum within each group. This selection used the posterior mean over sets of size 0–2, even for the encoders trained with tied ReLU. For noise SD 0.01 the validation sample used 2,048 zero-feature draws and 1,024 draws per positive count, with source and noise seeds $931200+L$ and $932200+L$. This selection preceded the BP experiment and used different draws from the checkpoint selection below.

The [candidate file](../../data/refinement/candidates.csv) contains the starting matrix and all saved checkpoints for three training seeds per starting design. The labels are `tms`, `original` and, at five features only, `expanded`. The [saved-start comparison](#starting-from-tms) explains the two Powell designs. Only the posterior mean over the empty set, singletons and pairs enters this optimization. Test and training examples include higher counts.

**Selection.** We retained step zero and steps 128, 512, 1,024 and 2,048 of each run. An exploratory screen gave unstable rankings. We therefore rescored the entire candidate pool on a larger independent validation sample. Within each start we took the minimum validation $D$ across the 13 candidates before evaluating those selections on a fresh test. The direct TMS starts were added as a subsequent initialization check using the same validation rule, training streams and test inputs. They were evaluated separately from the Powell selections. The comparison is exploratory. The extended search and its refinement both cost extra.

**Updates.** Adam acts on each column’s angle and log norm with a cosine learning rate from 0.003 to approximately 0.00006 over 2,048 steps. We normalize the signal power and halve an infeasible update until $\kappa\le16$, retaining the previous matrix if necessary. We differentiate through power normalization, the observation and the decoder. [Directional finite differences](../../data/refinement/gradient_check.csv) check the derivative at four Powell starting matrices. Training used order 12, validation 20 and testing 24. Training batches have 8, 32, 72 and 16 draws at counts 0–3 and four draws for each larger count, all weighted to restore the source probabilities.

**Paired tests.** The [scores](../../data/refinement/scores.csv) and [gains](../../data/refinement/gains.csv) use the following samples. The input generator uses NumPy’s default generator with base seed plus $L$. Noise uses that seed plus 1,000. Base seeds are 32,719,500 for validation and 35,861,500 for testing. For training the base is 20,950,000 plus 50,000 times the zero-based run index.

| Features | Validation draws | Test draws | Test draws at counts 0, 1, 2, 3 | Per count above 3 |
|---:|---:|---:|:--|---:|
| 4 | 311,296 | 622,592 | 16,384 / 131,072 / 393,216 / 65,536 | 16,384 |
| 5 | 319,488 | 638,976 | 16,384 / 131,072 / 393,216 / 65,536 | 16,384 |
| 6 | 327,680 | 655,360 | 16,384 / 131,072 / 393,216 / 65,536 | 16,384 |

Validation uses half as many draws per stratum. Gains are before minus after. We calculate standard errors from per-draw paired differences within each stratum and sum the variances with squared binomial weights, including the normalization by $Lp/3$. Pointwise 95% intervals use 1.96 standard errors and condition on the trained models. They exclude uncertainty from model selection and training. The [contributions by count](../../data/refinement/by_count.csv) sum to $D$. A count can explain over 100% of a net gain if another count gets worse.

## Neural training

For the three end-to-end results in section 3, [the selection table](../../data/refinement/start_selection.csv) distinguishes the original validation monitor, a sensitivity check on new validation draws and the original test. We retrospectively used the saved monitor at step 6,000 (2,816 stratified observations) averaged across five runs for each of six settings. The original test had already been viewed. Selecting on the saved monitor preserves all three displayed test scores to four decimals. A second validation sample changed the tied winner, so the evidence for a unique tied start is weak.

The TMS baseline and Original Powell (`main`) allow free relative column norms. The `tms_equal` and `equal` settings keep norms equal. The `tms_ratio2` and `ratio2` settings enforce $R\le2$. Each run uses Adam, batch size 128, fixed power and no leverage cap. For tied ReLU the TMS baseline and its 2× variant had identical validation scores. The lowest validation scores came from the TMS baseline for untied ReLU and Original Powell for the MLP.

## Training at the pentagon

The [figure in section 3](../../figures/bias_and_geometry.png) asks two different questions. Can a tied decoder learn a useful threshold on a fixed representation? Can a model move away from an optimized pentagon when its encoder and decoder train together? The first panel freezes the near-regular pentagon from column 1 of the opening figure. The second starts from a regular pentagon with angles exactly 72° apart.

**Learning a threshold.** The linear encoder has no bias. The [three frozen-encoder controls](../../data/pentagon/fixed_bias.csv) all trained the positive gain in $\hat{x}=\mathrm{ReLU}(c W^\top h+b)$, including the control with $b$ held at zero. For the other two controls, one shared bias or five independent biases started at zero. With the same training batches, a shared bias learned a value near −0.246 and reduced mean $D$ by 43%. A threshold can suppress weak positive interference. It still gives the same output for two observations with the same projection onto that feature vector.

**A saddle in the table and a saddle in the loss.** The [top-left cell](#the-top-left-cell) ranks first across its row and last down its column. Those entries compare discrete choices, and each neural decoder has its own trained parameters. To test local stability we instead keep the architecture fixed and differentiate its expected loss with respect to all trainable parameters. At a stationary point, positive curvature in a direction means that small changes along it raise loss. Negative curvature means that they lower loss on either side.

As in the README, let the encoder $W$ have shape $2\times5$ and the decoder matrix $V$ have shape $5\times2$. For this curvature calculation we use raw weights, with $q(W)=\mathbb{E}\lVert Wx\rVert^2/2$ and standard normal noise $z\sim\mathcal{N}(0,I_2)$. Both models compute

$$\hat{x}=\mathrm{ReLU}(V(Wx+\sigma\sqrt{q(W)}z)+b).$$

This is the same unit-power experiment as using $W/\sqrt{q(W)}$ and $\sqrt{q(W)}V$ with noise SD $\sigma=0.01$. In the tied model $V=W^\top$ throughout. Its raw scale absorbs the gain. For joint training we initialized both models with $W=V^\top=\sqrt{c}W_{\mathrm{reg}}$, where $W_{\mathrm{reg}}$ is the unit-power regular pentagon, $c=0.0516275853$ and $b_i=-0.2463288625$. Both have the same integrated $D=0.10686852$. All five biases are trainable.

**Numerical curvature.** We integrated over all 32 supports, uniform amplitudes and Gaussian noise before differentiating. The [replay](../../code/pentagon_checks.py) uses Gaussian positive-part moments and repeated integration over uniform intervals. Its endpoint formula divides by pairwise projections and is intended for a neighborhood of the regular pentagon. Differentiating the integrated loss includes the effect of shifting the ReLU thresholds. The largest absolute gradient component was below $10^{-10}$. We counted [Hessian eigenvalues](../../data/pentagon/spectrum.csv) with magnitude below $10^{-8}$ as flat.

| Trainable parameters | Negative | Flat | Positive |
|---|---:|---:|---:|
| Tied, 10 weights and 5 biases | 0 | 1 | 14 |
| Untied, 20 weights and 5 biases | 2 | 2 | 21 |

A common rotation leaves both models unchanged. Reciprocal rescaling of $W$ and $V$ adds a flat direction in the untied model. The eight directions discussed in section 3 concern encoder shape alone, after optimizing the gain and biases for each encoder shape. The counts here include the trainable weights and biases directly.

The two negative eigenvalues were both approximately −0.03043 in these coordinates. The smallest eigenvalues of the encoder block alone and of the decoder and bias block alone were +0.491 and +0.091. Each block is locally stable with the other fixed. Joint changes can lower loss. The replay checks both signs of each downhill direction by finite differences. These numerical results concern this ReLU model and make no claim about the curvature of the Bayesian loss.

**Minibatch training.** Gradient descent on the exact expected loss would leave a stationary point unchanged. Gradients on individual minibatches can break the symmetry. We started the tied and untied models with identical predictions and gave each pair the same feature and noise draws. After 16,000 Adam updates, the mean ratio of longest to shortest encoder column was 1.003 for tied and 16.68 for untied. Every untied run reduced error and moved away from the pentagon. The [checkpoint scores and norm ratios](../../data/pentagon/joint_training.csv) describe five runs at a fixed budget. They do not guarantee escape or convergence.

Both panels use independent activity with $p=0.05$ and equal importance. The frozen experiment used 6,000 Adam updates with batches of 1,024. Joint training used batches of 128 without a norm-ratio or leverage cap. Both learning rates followed a cosine schedule from 0.002 to 0.00004. Both panels use a fresh test sample of 491,520 observations, allocated 8,192, 131,072, 262,144, 65,536, 16,384 and 8,192 to counts 0–5, reweighted to their source probabilities. This differs from the opening test. Shading shows the run range. The CSV intervals quantify test sampling conditional on the five trained models.

## Test samples

**Shared tests.** The geometry scores, frozen comparison in section 3, error contributions, measured maps and noise sweep use the [larger test samples](#powell-and-backpropagation) of 622,592, 638,976 and 655,360 draws. The [scorer](../../code/score_diagnostics.py) reuses each feature vector and standard normal noise draw across designs. At five features the draws match the opening figure. The last two designs in the geometry plot are Original Powell (no direct norm cap) and Powell + BP. The latter starts from Expanded Powell for five features and Original Powell for four and six. Comparing those two columns at five features includes both changes. To isolate the BP step, compare the before and after values for the same starting matrix in section 1.

- **Frozen encoders.** The [five decoder training runs per neural cell](../../data/diagnostics/fixed.csv) use the opening figure’s PyTorch recipe, including zero initial biases in both ReLU rows. All 12 scores shared with that figure agree to the displayed precision. An [independent NumPy replay](../../data/claude_check/frozen_relu_zero_bias.csv) with different training draws gives tied scores 0.5280 and 0.2512 and untied scores 0.1862 and 0.2021 on the equal-norm and 2× designs. The differences from the PyTorch means are under 0.0002. With the earlier initialization of −0.05 and the earlier test, the three original Powell designs gave 0.5336, 0.2509 and 0.4589 for tied ReLU and 0.1872, 0.1999 and 0.2251 for untied ReLU. Both the sample and initialization changed.
- **Short vectors.** In the [independent breakdown](../../data/claude_check/untied_by_feature.csv), the shortest vector’s feature contributes about 0.19 on each of the opening figure’s columns 2–4, and on Expanded Powell. A constant prediction of the feature mean would contribute $\mathrm{Var}(x_i)/(5p/3)=(1-3p/4)/5=0.1925$. The fraction of positive outputs alone does not measure how well the decoder estimates amplitudes.
- **Error by count.** Each [contribution](../../data/diagnostics/by_count.csv) includes its source probability. Subtract the new encoder’s pair contribution from the TMS baseline’s, then divide by the drop in total $D$. For Original Powell and Powell + BP the shares are 97.0% and 98.4% at five features, 62.4% and 62.5% at six. At five features, counts of three or more still contribute 0.00483 of the refined design’s 0.01034.
- **Noise.** In the [sweep](../../data/diagnostics/noise.csv) we keep all matrices fixed and supply the test SD to the Bayesian decoder. We scale the same Gaussian draws at all eight levels. Shading gives pointwise 95% intervals for individual scores. We compare encoders using paired differences, $D_{\mathrm{TMS}}-D_{\mathrm{design}}$, so a positive difference favors the searched design. In all 128 cells we rechecked every 101st draw at quadrature order 40 instead of 24. The maximum change in squared vector error was below $3\times10^{-12}$.

At five features we repeated the three reversals on [638,976 fresh draws](../../data/diagnostics/noise_check.csv) with the same allocation per count, source seed 62810005, noise seed 62811005 and quadrature order 32. Each entry below gives the paired difference and its 95% interval. The tested points bracket each reversal. They do not estimate an exact threshold.

| Design | Noise SD | Shared test | Fresh test |
|---|---:|---:|---:|
| Powell + BP | 0.03 | 0.01986 [0.01952, 0.02021] | 0.01984 [0.01949, 0.02018] |
| Powell + BP | 0.05 | −0.00265 [−0.00340, −0.00189] | −0.00257 [−0.00331, −0.00183] |
| Original Powell | 0.05 | 0.01863 [0.01833, 0.01894] | 0.01898 [0.01867, 0.01928] |
| Original Powell | 0.10 | −0.00439 [−0.00497, −0.00382] | −0.00403 [−0.00463, −0.00343] |
| Full-posterior BP | 0.05 | 0.00440 [0.00382, 0.00499] | 0.00473 [0.00421, 0.00526] |
| Full-posterior BP | 0.10 | −0.05187 [−0.05398, −0.04975] | −0.05062 [−0.05248, −0.04876] |

**Original tests.** The first table in section 1 and the end-to-end results in section 3 retain the following sample sizes. All methods for a given number of features use the same input and noise draws. A dash means that count is impossible.

| Features | K = 0 | 1 | 2 | 3 | 4 | 5 | 6 | Total |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | 4,096 | 8,192 | 16,384 | 4,096 | 1,024 | — | — | 33,792 |
| 5 | 4,096 | 8,192 | 16,384 | 4,096 | 1,024 | 1,024 | — | 34,816 |
| 6 | 4,096 | 8,192 | 16,384 | 4,096 | 1,024 | 1,024 | 1,024 | 35,840 |

Each support of size $k$ is equally likely within its stratum. The [sampling code](../../code/score_maps.py) uses NumPy’s default generator with source seed $1271000+L$ and noise seed $1272000+L$. Each draw in stratum $k$ carries probability $q_i=\binom{L}{k} p^k(1-p)^{L-k}/n_k$. This oversamples rare counts and then restores their population weights. For neural decoders we average the losses of the five training runs for each example before taking the weighted sum. Standard errors use the within-stratum variance of these averaged losses. Intervals describe test sampling conditional on the trained models.

- The [encoder columns](../../data/frozen_22ed2c2.csv) and [decoder scores](../../data/neural_means_22ed2c2.csv) from the original test use SD 0.01 and the fixed mode for frozen encoders. `tms`, `equal`, `ratio2` and `main` denote the TMS baseline and the three original Powell winners, respectively. The archived [five tied heads per size](../../data/tms_tied_heads.csv) have a common positive gain and separate output biases. The original 6,000-step training runs and [240,000-step MLP comparison](../../data/summary.csv) have separate evaluation samples. The six-feature [paired differences](../../data/mlp_rank.csv) subtract the 2× design from the design without a direct norm cap.
- The [earlier count contributions](../../data/counts_22ed2c2.csv) give 97.25% and 63.95% for Original Powell at five and six features. The plotted shares above use the larger samples.
- The [earlier noise sweep](../../data/noise_transfer_d481cba.csv) used a separate test stream. Its paired interval for Original Powell at SD 0.10 included zero. Both larger five-feature checks above favor the pentagon at that SD.
- The [120,000-step untied experiment](../../data/untied_120k.csv) starts at the TMS baseline and updates the encoder too. The runs reached a mean $D$ of about 0.054 without a leverage or physical norm-ratio limit. The frozen-matrix bound below therefore does not apply to that experiment.

## Known-count pair diagnostic

Only the pair-confidence figure supplies the count, $K=2$, and sets the noise to zero. Given a pair $S$, the observation is uniform over the parallelogram spanned by its two columns. Its density inside is $1/|\det W_S|$. All ten pairs have nonzero determinants and equal prior probabilities. Normalize the densities of the feasible pairs at each observation. The largest posterior probability is the conditional probability that the most likely pair is correct.

The [plotting script](../../code/readme_figures.py) integrates the probabilities separately from the drawing grid. It slices at all vertices and edge crossings. Between successive slices the heights of the regions are affine, so one midpoint integrates each strip. This gives probability mass under the source, including very thin regions. A uniform area fraction would give other percentages.

| Event | TMS baseline | Original Powell | Powell + BP |
|---|---:|---:|---:|
| More than one feasible pair | 69.1% | 65.2% | 62.3% |
| Correct pair among ambiguous draws | 44.9% | 86.5% | 93.6% |
| Correct pair among all draws | 61.9% | 91.2% | 96.0% |

## Measured error

The [error map](../../figures/measured_error.png) uses all 638,976 noisy five-feature draws, including all active counts. The first two panels use identical observations. The last two apply different encoders to the same features and add the same noise. Each occupied cell in the 88 × 88 grid over $[-11,11]^2$ stores the number of draws, the sum of $q_i$ and its contribution to $D$. No observation fell outside that square. The [tied ReLU map](../../data/diagnostics/map_tied.csv) averages squared errors over five trained decoders. The [other three maps](../../data/diagnostics/map_pairs.csv) use the Bayesian decoder with sets of size 0–2.

For the bottom row we smooth contributions with a reflecting Gaussian kernel of SD 0.85 cells, truncated at three cells. Each map still sums to its table value before display clipping. For the top row we divide smoothed contribution by smoothed probability and multiply by $p/3$ to recover mean squared error per feature. We hide cells with fewer than 1.5 draws after smoothing. Color ranges are logarithmic and shared across the four panels of each row. Very rare regions can have high local error and contribute little to total loss.

## The single ReLU bound

![On Original Powell and Powell + BP the shortest vector is inside a triangle. The single-ReLU lower bounds are about 0.15422 and 0.15539.](../../figures/convexity.png)

Use the original five-feature Powell matrix without a direct norm cap in the [five-feature comparison](../../README.md#3-the-decoder-decides-which-encoder-does-better) at noise SD 0.01. Columns two and three are linearly independent. Solving with the stored columns gives

$$w_5=\alpha w_2+\beta w_3+\gamma\mathbf{0}.$$

Here $\mathbf{0}$ is the origin. The coefficients $(\alpha,\beta,\gamma)$ are approximately $(0.13791546,0.05215301,0.80993154)$. The three coefficients are positive and sum to one. For every amplitude $u$ between zero and one, the same relation holds after scaling all four points by $u$ and translating them by the same noise vector $z$. Use common $u,z$ as a mathematical coupling of the four conditional expectations. Each marginal has exactly the original law.

Let $f$ be the output for feature 5. Both tied and untied single affine ReLUs are convex functions of the observation. Write $y_i=f(uw_i+z)$ for $i=2,3,5$ and $y_0=f(z)$. Convexity implies

$$y_5\leq\alpha y_2+\beta y_3+\gamma y_0.$$

The empty support has 19 times the probability of any **specific** singleton at $p=.05$. Rearranging the convexity inequality gives

$$u\le (u-y_5)+\alpha y_2+\beta y_3+\gamma y_0.$$

Write $c_0=1+\alpha^2+\beta^2+\gamma^2/19$. By Cauchy–Schwarz,

$$u^2\le c_0[(u-y_5)^2+y_2^2+y_3^2+19y_0^2].$$

These squared errors are all for coordinate 5. Take expectations, multiply by the probability $p(1-p)^4$ of each singleton and divide by the expected source energy $5p/3$. Since $\mathbb{E}[u^2]=1/3$, dropping every other nonnegative error term yields

$$D\geq \frac{(1-p)^4}{5(1+\alpha^2+\beta^2+\gamma^2/19)}.$$

For this encoder the right-hand side is approximately 0.154223648.

For **Powell + BP** we solve again on the refined five-feature matrix. This time $w_1=\alpha w_2+\beta w_5+\gamma\mathbf{0}$ with coefficients approximately $(0.07177315,0.03754203,0.89068482)$. Applying the same proof to output 1 gives $D\geq 0.15539$. The bars use the same frozen-decoder scores as section 3.

Each bound applies to its own matrix. The proof assumes a single affine ReLU at each output. An additional upper clip, multiple hidden units with signed output weights or a posterior mean need not have this convexity.

## Six features

The [published sparse hexagon example](https://arxiv.org/pdf/2209.10652#page=25) used three pairs with shared activation indicators and uncorrelated active amplitudes. Here all activation indicators are independent. The different sources make these separate comparisons. They do not demonstrate that correlation alone determines the shape.

| Fixed matrix | Minimum gap | Tied ReLU by integration | Full posterior mean on 325,632 paired draws |
|---|---:|---:|---:|
| TMS baseline | 0.989° | 0.24762 | **0.07481** |
| Regular hexagon | 60° | **0.23734** | 0.07717 |
| TMS after tied ReLU search | below 0.000001° | 0.24757 | 0.09015 |

The [search log](../../data/search_tied.csv) records four starts per size that used 1,500 evaluations each. A [separate search](../../data/local_tied.csv) started from the TMS baseline and optimized the encoder for tied ReLU. In the [full-posterior comparison](../../data/joint_scores.csv), the TMS baseline beats the regular hexagon by 0.00237 with paired 95% interval [0.00166, 0.00307]. The differences between the baseline and its refinement for tied ReLU are mostly due to single-feature inputs. Two replays of the nearly aligned searches gave [0.09014](../../data/replay_joint_0.csv) and [0.09016](../../data/replay_joint_1.csv). Their [first](../../data/replay_W_0.csv) and [second](../../data/replay_W_1.csv) matrices are available separately.

An [angle sweep](../../data/angle.csv) isolates the effect of rotating the short column of the refinement and rescaling all columns by the same power factor. Increasing the gap from zero to 0.989° lowered full-posterior D from 0.09058 to 0.07574 on that separate stream. Integrated tied D increased by only 0.0000033. These values belong to the controlled rotation. The endpoints in the table change several parameters. See also the [integrated objective](../../data/tied_integrated.csv) and [finite perturbations](../../data/curvature_scans.csv).

## Starting from TMS

![The TMS baseline, Original Powell and Expanded Powell on a separate paired test before BP.](../../figures/warm_start.png)

Original Powell included perturbed TMS starting points. Expanded Powell also tried the saved TMS weights unchanged. With five features the new validation winner had a larger physical norm ratio, 11.02 versus 7.25. Its [paired test](../../data/warm_start.csv) reduced Bayesian decoder error by 11.7% relative to the original search winner. The change in D was −0.001447 with a 95% interval [−0.001740, −0.001154]. This comparison uses fresh draws and an expanded search budget. It cannot isolate the effect of initialization alone. The opening figure and BP table rescore both winners on 638,976 new draws. The geometry, pair, count, error and noise figures compare Original Powell with Powell + BP. At five features the latter includes both extra search and BP. The ReLU bounds are computed separately for the two matrices.

## Reproducing the figures

From the repository root with NumPy and Matplotlib installed, run the following command to regenerate both setup diagrams and all twelve continuous plots.

```sh
python code/readme_figures.py
```

To check the pentagon loss surface, run `python code/pentagon_checks.py` with NumPy and CPU PyTorch. Add `--train` to replay both figure panels. This check uses the saved TMS matrix and needs no compiled integration library. Minibatch results may vary with the PyTorch version.

The optional numerical replay rewrites the map bins and diagnostic tables. To preserve the supplied files, run it on a copy of the study. Build [the all-set integrator](../../code/full_posterior.cpp). It includes [the two-feature integrator](../../code/pair_layer.cpp), so one build supports both. On Linux run the following commands from the repository root.

```sh
c++ -O3 -std=c++17 -fPIC -shared code/full_posterior.cpp -o code/full_posterior.so
python code/score_refinement.py --library code/full_posterior.so --validate
python code/score_refinement.py --library code/full_posterior.so --train 5 expanded 1
python code/verify_crossover.py --bayes code/full_posterior.so
python code/verify_crossover.py --fresh-bayes code/full_posterior.so
python code/verify_crossover.py --neural --old-bias
python code/decoder_controls.py --relu
python code/decoder_controls.py --mlp-run 0
python code/relu_multistart.py
python code/score_maps.py --library code/full_posterior.so
python code/score_diagnostics.py --bayes --check-noise --library code/full_posterior.so
python code/score_diagnostics.py --neural
python code/readme_figures.py
```

On Windows use an x64 Visual Studio developer shell, build with `cl /std:c++17 /O2 /EHsc /LD code\full_posterior.cpp /link /OUT:code\full_posterior.dll` and replace `.so` with `.dll` in the commands. The numerical runs here used NumPy 2.4.6 for posterior scoring. We trained the neural decoders with Python 3.11, NumPy 1.26.4 and CPU PyTorch 2.1.1. The plotting script needs only NumPy and Matplotlib.

- [Refinement checks](../../code/score_refinement.py) rescore the 14 endpoints and their paired differences and count contributions. `--validate` also rescores all 91 candidate matrices. `--train 5 expanded 1` replays the selected five-feature run and prints the differences from stored checkpoints. Change the arguments to choose a different feature count, starting matrix and seed (0–2). Optimization can be sensitive to small floating-point differences.
- [First-figure checks](../../code/verify_crossover.py) compare both posterior means with the saved scores for all five columns and the earlier Expanded Powell control. The script checks Full-posterior BP separately so the earlier controls keep their original order. The `--neural` option trains new decoders for 6,000 steps on the frozen encoders, prints the paired difference for the two ReLU scores on the pentagon and rescores the saved decoders from joint training. It requires PyTorch. Cross-platform differences can affect the training results. The `--old-bias` flag also checks the original ReLU starts on the earlier five designs. The `--fresh-bayes` mode scores column 5 on 614,400 new draws and repeats the higher-order integration check. The [paired replay](#five-feature-search-update) above checks columns 3 and 4 on 319,488 independent draws.
- [Decoder controls](../../code/decoder_controls.py) replay the three untied continuations and the two-bias reset. For MLP continuations, use `--mlp-run` with each index 0 through 4. The optional `--stop 60000` truncates the check at the first extension. Each run starts from the decoder weights saved after 6,000 steps, uses Adam with batches of 128, and shares source and noise draws across designs. The four cosine schedules end at 60,000, 120,000, 180,000 and 240,000 total steps with peak learning rates 0.001, 0.0005, 0.0004 and 0.00018. Each decays to 1% of its peak. Adam restarts at the beginning of the first three extensions.
- [ReLU optimization runs from multiple starting points](../../code/relu_multistart.py) require SciPy in addition to NumPy and print one CSV row per matrix and decoder, including the shared-gain lower bound for tied ReLU.
- The [original scorer](../../code/score_maps.py) rechecks 12 frozen Bayesian scores, three TMS tied scores, sampling intervals and contributions by count on the original tests. It rewrites the archived map bins.
- The [shared-test scorer](../../code/score_diagnostics.py) writes the current plots’ inputs to [data/diagnostics](../../data/diagnostics/). Use `--bayes` for the sweep, count breakdown and Bayesian maps, `--check-noise` for the fresh test and `--neural` for the frozen neural rows and tied map. The main sweep has 128 rows, including eight for Full-posterior BP at five features. The independent check has 12 rows, including three for that design. The norm comparison, count breakdown and maps keep their original designs. The renderer checks pair probabilities, norm ratios, both convexity bounds and all four map totals.

These commands start from supplied encoder matrices. They do not repeat the original TMS or Powell searches or the 120,000-step joint training of the encoder and untied decoder.
