# Neural feature multiplexing

When a neural network needs to represent more features than it has dimensions, the features must share the space. In the models in this study, each feature is encoded by its own *feature vector*, one column of the encoder matrix, and these vectors cannot all be orthogonal. This is called *superposition*. It resembles multiplexing in communications and signal processing, where several signals share a channel and the receiver must separate them despite interference. [Tigges et al.](https://www.goodfire.com/research/neurons-as-an-interpretable-basis/paper.pdf#page=13) draw a related analogy for different computations that share a single neuron. That view motivates the synthetic experiments in this study, which treat superposition from the perspective of information encoding, sending, processing, and recovering. Several questions arise. We study two of them here and leave the rest for later.

**Q1. Information recovery: given a fixed encoder, how much task-relevant information about the features can a decoder recover from the encoder's output?** We compare what different decoders recover from the same observations to see how close each comes to the optimum for a chosen loss function. A decoder can use both the encoder's outputs and prior knowledge of the feature statistics, and a better decoder may reveal information that a weaker one misses. Assuming known feature statistics and noise statistics, as in our synthetic data, we can use Bayes’ rule to determine the optimal decoder for each encoder without training.

- In Part 1, the features are sparse with continuous amplitudes, so a decoder must both detect which features are active and estimate how strongly the features are active. Squared error scores the two together. In this case, the optimal decoder is the **full posterior mean** of the features given the observation. In our experiments, the full posterior mean indeed has the lowest error in every column of the opening figure.
- In Part 2, the features are binary, so the main recovery score is how often the decoder detects the exact set of active features. In this case, the optimal decoder picks the most probable set. This is the **maximum a posteriori (MAP) decoder**. In our experiments, MAP has the highest exact recovery on each encoder, or ties for it, at the precision shown in the tables of Part 2.

**Q2. Representation design: given the feature statistics and the encoding constraints (width, signal power, noise and any limit on the encoder), which encoder geometry preserves the most task-relevant information when read by the optimal (Bayesian) decoder described in Q1, and does the best encoder geometry change when the decoder changes to a non-optimal one?** With the optimal decoder available for each candidate encoder, we can search for the best joint encoder–decoder design over encoder geometries alone.

Together, Q1 and Q2 are a step toward understanding neural feature packing capacity: the maximum number of features, drawn from a given distribution, that an encoding layer can represent at a specified width, power, noise level and error tolerance. For example, take two neurons and a noise standard deviation (SD) of 0.01, and allow a normalized squared error of up to 0.03. The *Toy Models of Superposition* (TMS) encoder with a tied rectified linear unit (ReLU) decoder meets this error target with 4 features, but not with 5 or 6 features. However, a searched encoder with a Bayesian decoder meets the error target with 6 features ([table](#1-change-the-decoder-then-the-encoder)), so the capacity at this target is at least 6.

The starting point is [*Toy Models of Superposition*](https://transformer-circuits.pub/2022/toy_model/) (TMS), where [five equally important features](https://arxiv.org/pdf/2209.10652#page=22), each active 5% of the time, settle into a pentagon in two dimensions. We reproduced this geometry without additive noise. For the comparison below, we fixed the average signal power and added Gaussian noise with SD 0.01, an average signal-to-noise ratio of 40 dB. We tested every encoder–decoder combination on the same 638,976 examples.

**Encoder designs (columns E1–E5)**

All five designs use the same linear encoder architecture. Each column subtitle names the decoder used during search or training.

- **E1 · The TMS encoder trained with a tied ReLU decoder.** Joint training produced a near-regular pentagon, which we call the TMS baseline.
- **E2 · The encoder found by Powell search with the default Bayesian decoder.** We ran Powell’s method five times. Each run searched for encoder weights without computing gradients and tried several starting points, including perturbed TMS encoder weights. E2 had the lowest validation error among the five candidate encoders under the default Bayesian decoder.
- **E3 · The encoder obtained by Powell + BP with the default Bayesian decoder.** We expanded the E2 search to include unmodified TMS encoder weights as starting points. We then refined the best encoder from that search by backpropagation (BP) through the default Bayesian decoder.
- **E4 · The encoder trained by BP with the full Bayesian decoder.** Starting from a TMS pentagon, we updated the encoder weights by backpropagating through the full posterior mean. After training, we adjusted the lengths of the encoder vectors while keeping their directions fixed.
- **E5 · The encoders trained jointly with untied ReLU decoders.** Starting from the TMS pentagon (E1), we trained an encoder and an untied ReLU decoder together by BP for 120,000 steps in each of five runs. The panel shows one of the five resulting encoders. Each E5 score is the mean error across all five encoders.

**Evaluation decoders (rows)**

We froze each encoder and used five evaluation decoders to probe its output. We trained each neural evaluation decoder from scratch for 6,000 steps. Neither Bayesian evaluation decoder requires training. For example, the top cell of E4 uses a tied ReLU evaluation decoder to evaluate an encoder trained with the full Bayesian decoder.

- **Tied ReLU decoder.** Each feature’s encoder vector serves as a **matched filter**. The decoder takes its dot product with the observation, applies a shared gain, adds a feature-specific bias and then applies ReLU.
- **Untied ReLU decoder.** The decoder learns a separate readout vector and bias for each feature. Each readout vector can point in a different direction from its encoder vector. As in the tied ReLU decoder, negative outputs are set to zero.
- **Multilayer perceptron (MLP) decoder.** One path maps the observation to 128 hidden units, applies ReLU and linearly combines the activations. A second path maps the observation directly to the outputs with a linear transformation. The decoder sums both contributions and adds an output bias. Only when scoring do we clip the outputs to [0, 1].
- **Default Bayesian decoder (restricted posterior mean).** For each of the 16 possible sets of zero, one or two active features, we estimate the mean input vector given the observation and that active set. Each vector has five components, with zeros for inactive features. We average these vectors using the posterior probabilities of the 16 sets as weights. The figure labels this row **Bayesian decoder ($K \le 2$)**, where $K$ counts the active features.
- **Full Bayesian decoder (full posterior mean).** We average the estimated input vectors in the same way over all 32 possible active sets. This minimizes expected squared error under our source and noise model.

Both Bayesian evaluation decoders are tested on every active count, without being told how many features were active.

![Five encoder designs E1–E5 and five evaluation decoders. The full posterior mean wins in every column. The tied ReLU decoder favors E1, the untied ReLU and MLP decoders favor E5 at 6,000 steps, and both Bayesian decoders favor E4. The lowest error is 0.00953.](figures/readout_crossover.png)

In this figure, each line from the origin is one feature vector, drawn to the same scale in all five panels. Lower normalized squared error $D$ is better. The cell with both marks gives the lowest error in the table (0.00953).

- **Q1 · Down each column (blue outlines).** The full posterior mean has the lowest error in all five columns. On the pentagon it cuts $D$ from 0.10693 with tied ReLU to 0.04149. In each column, the default Bayesian decoder has lower error than all three neural decoders and only 1.1–2.3% higher error than the full posterior mean. The neural decoders are further from the optimum on the better encoders. For example, the MLP’s error is 1.3 times the optimum on E1, but 3.4 to 5.3 times on E2–E4.
- **Q2 · Across each row (green shading).** Read by the optimal decoder, E4 has the lowest error of these encoders ($D=0.00953$), and its geometry is quite different from the TMS pentagon. Its error is **5.9%** below E3’s on the figure’s 638,976 examples and **6.8%** below on [319,488 independent examples](studies/tms_continuous/FIGURE_NOTES.md#five-feature-search-update). The best geometry changes with the evaluation decoder. The tied ReLU decoder does best with E1, and both Bayesian decoders do best with E4. After 6,000 steps, the untied ReLU and MLP decoders do best with E5. With [longer MLP training](studies/tms_continuous/FIGURE_NOTES.md#longer-mlp-training), E2 overtakes E5 in the MLP row (E4 was not tested).
- **Shared geometry of E2, E3 and E4.** Each uses two roughly perpendicular axes. Two features share each axis, pointing in nearly opposite directions with different lengths. The remaining vector is short.

How each cell was computed, including why the ReLU decoders start with zero biases, is explained in [section 3](#3-the-decoder-decides-which-encoder-does-better).

This repository is updated periodically as experiments from ongoing work are reproduced and checked. Studies with small transformers and feature binding are in progress and will be added once reproduced.

## Key findings

1. **A weak decoder can hide a good representation.** Read by tied ReLU, E2 looks 4.2 times worse than the pentagon ($D=0.4514$ against 0.1069). Read by the full posterior mean, it is 3.4 times better (0.0122 against 0.0415). In the binary study at width 4, MAP uses the likelihood and the structured prior to recover 71.4% of the active sets from a learned tied code. That code's own decoder recovers 7.2%.
2. **Changing the encoder can further improve recovery.** With five features, the Powell encoder (E2) places several feature vectors near a common line, with different norms or opposite signs. With the default Bayesian decoder, this gives $D=0.01252$. The expanded search reached 0.01094. Refining the expanded winner reduced it another 5.5% to **0.01034**. The same BP budget from the pentagon reached 0.02297. The full posterior mean on the Powell + BP encoder (E3) scored 0.01013. We trained E4 through the full posterior mean for 8,000 updates. E4 scored 0.00973 with the default Bayesian decoder and **0.00953** with the full Bayesian decoder, 5.9% below E3 with the same decoder. [What Powell adds](#what-powell-adds-before-backpropagation)

   At four and six features, the encoder selected from each of the three original searches (equal norms, norm cap 2× or no direct norm cap) also has lower error than the TMS baseline under the default Bayesian decoder. The one with no direct norm cap reduces it most, by 83% and 70%, respectively.
3. **No encoder we tested is best under every decoder.** TMS training adjusts the encoder and the tied ReLU decoder together, end to end, by gradient descent. Our Powell search adjusts only the encoder to reduce the error of the default Bayesian decoder, which has no weights to train. In a separate search for low tied ReLU error, all four five-feature runs approached a regular pentagon. Numerical integration supports a local minimum there. Starting from the pentagon, we trained the encoder and an untied ReLU decoder together for 120,000 steps. Across five runs, the mean error was 0.054 and the longest feature vector was about 30 times as long as the shortest. At 6,000 steps the MLP did best on the five E5 encoders. In a [longer comparison](studies/tms_continuous/FIGURE_NOTES.md#longer-mlp-training) that did not include E4, the Powell encoder (E2) had the lowest MLP error by 60,000 steps. Both Bayesian decoders favored E4. This does not rule out an untested encoder that does well under several decoders.
4. **With five features, inputs with two active features account for most of the encoder gain.** Exactly two features are active on 2.1% of five-feature inputs. They account for 97% of the default Bayesian decoder’s improvement from the pentagon to E2, and 98% of its improvement from the pentagon to E3. With six features the share is about 62%.
5. **The advantage has limits.** The largest feature-vector norm of E3 is 14.55 times its smallest, compared with 7.25 for E2 and 15.55 for E4. All three were designed for noise SD 0.01, and we did not search again at higher noise. With the default Bayesian decoder at SD 0.05, E3 already trails the pentagon (0.0477 against 0.0451), while E2 (0.0264) and E4 (0.0407) still lead. At SD 0.10 all three trail it. The default Bayesian decoder also costs more than one ReLU per feature. All results are for small synthetic models.

## Contents

- [Part 1. Continuous features in two dimensions](#part-1-continuous-features-in-two-dimensions)
  - [Search and refinement](#what-powell-adds-before-backpropagation) · [Geometry](#2-what-the-searched-encoders-look-like) · [Decoder comparison](#3-the-decoder-decides-which-encoder-does-better) · [Error maps](#4-where-the-gain-comes-from) · [Noise and limits](#5-noise-cost-and-other-limits)
- [Part 2. Binary features and exact support recovery](#part-2-binary-features-and-exact-support-recovery)
- [What this does not show](#what-this-does-not-show)
- [Reproduce](#reproduce)
- [License](#license)

## Part 1. Continuous features in two dimensions

### Setup

The diagram compares the equal-importance case of published TMS with our main noisy experiment. Solid arrows trace the prediction from the input $x$ to its estimate $\hat{x}$. Dashed arrows show which parameters can change during training or search. We specify the exceptions for the noiseless pair illustration and the noise sweep below.

![Published TMS uses the same weights to encode and decode, with a bias only at the output. Our study fixes average signal power, adds noise and compares decoders on the same frozen encoder.](figures/continuous_model.png)

| | Encoder | Decoder |
|---|---|---|
| TMS | Trained together with the tied ReLU decoder, end to end, with no noise and no power limit. | Trained with the encoder. |
| This study, fixed-encoder comparisons | Freeze a matrix from TMS-style training, a search or a later refinement. | Train a new neural decoder on the frozen matrix. Compute both posterior means directly. |
| This study, encoder design | Use Powell’s method or BP to reduce the default Bayesian decoder’s error. For E4, use BP through the full posterior mean. In separate runs, train the encoder and a neural decoder together. | The Bayesian decoders have no weights to train. The neural decoders have trainable weights. |

**Features.** There are $L$ features (4, 5 or 6). Each is active independently with probability $p=0.05$. Active amplitudes are independent uniform draws on $[0,1]$. An inactive feature is zero.

**Encoder.** A bias-free matrix $W\in\mathbb{R}^{2\times L}$ maps the feature vector $x$ to two coordinates. Its columns $w_1,\ldots,w_L$ are the *feature vectors*. When feature $i$ has amplitude $x_i$, it contributes $x_i w_i$. The angles and lengths of these vectors define the *encoder geometry*. We observe $h=Wx+z$. The noise $z$ is independent of $x$ and has distribution $z\sim\mathcal{N}(0,\sigma^2 I_2)$. Its standard deviation per coordinate is $\sigma=0.01$ unless stated otherwise.

**Power normalization.** Let $q(W)=\frac{1}{2}\mathbb{E}[\lVert Wx\rVert_2^2]$ be the mean signal power per coordinate. For any nonzero candidate matrix $U$, we use $W=U/\sqrt{q(U)}$ so that $q(W)=1$.

The vector $\mathbf{1}_L$ has $L$ entries, all equal to one. Multiplying $W$ by this vector adds all its columns. The lowercase $w_1$ denotes just the first column.

$$s=W\mathbf{1}_L=w_1+\cdots+w_L.$$

Each feature has mean $p/2$ and variance $v=p/3-p^2/4$. Independence gives

$$q(W)=\frac{1}{2}\left(v\lVert W\rVert_F^2+\frac{p^2}{4}\lVert s\rVert_2^2\right).$$

The first term uses the **sum of squared lengths**, $\lVert W\rVert_F^2=\sum_i\lVert w_i\rVert_2^2$. The second uses the **squared length of the sum** $s$. It accounts for the nonzero mean signal $\mathbb{E}[Wx]=(p/2)s$. All encoders therefore have the same signal-to-noise ratio $1/\sigma^2$ at a given noise level (40 dB at $\sigma=0.01$). They can distribute the same power differently among features and coordinates. Published TMS adds no noise and sets no power limit.

**Decoders.** Each estimates $x$ from $h$. In the fixed-encoder tables we freeze $W$ and train a new ReLU or MLP decoder for each encoder. Each neural score in these tables averages five runs of 6,000 Adam updates. ReLU replaces negative entries with zero.

**Tied ReLU decoder.** We use $\hat{x}=\mathrm{ReLU}(cW^\top h+b)$ with a shared gain $c \gt 0$ and one bias $b_i$ per output. Each feature depends only on its matched-filter output $w_i^\top h$, so it ignores changes perpendicular to $w_i$. The original noiseless TMS model uses $c=1$ and $h=Wx$.

**Untied ReLU decoder.** We use $\hat{x}=\mathrm{ReLU}(Vh+b)$, where each row of $V\in\mathbb{R}^{L\times 2}$ is learned separately and can point in any direction. This includes the tied case $V=cW^\top$.

**MLP decoder.** The decoder uses the two coordinates $h$ twice. One path computes 128 hidden activations $u$. A second path maps $h$ directly to the output. Adding the two contributions and the output bias gives the raw prediction $y$.

$$u=\mathrm{ReLU}(Ch+e)$$

$$y=Ah+Bu+d$$

- $C$ is the $128\times 2$ input matrix and $e$ contains the 128 hidden biases.
- $B$ is the $L\times 128$ output matrix. **$Bu$ is matrix–vector multiplication.** Each row combines the 128 hidden activations for one feature.
- $A$ is the $L\times 2$ matrix for the direct path, and $d$ contains one output bias per feature.

We train all three matrices and both bias vectors using $y$. Only when scoring do we clip each output to $[0,1]$, giving $\hat{x}_i=\min(1,\max(0,y_i))$.

**Bayesian decoders.** Each candidate active set $S$ has prior probability $\pi_S=p^{|S|}(1-p)^{L-|S|}$. The vector $a$ contains its active amplitudes, $W_S$ contains the corresponding columns, and $x_{S,a}$ places those amplitudes in the full feature vector with zeros elsewhere. For a given observation $h$, each explanation gets weight

$$r_S(a)=\pi_S\varphi_\sigma(h-W_S a),$$

where $\varphi_\sigma$ is the Gaussian noise density. We average the candidate feature vectors using these weights.

$$\hat{x}(h)=\frac{\sum_S\int x_{S,a} r_S(a)\mathrm{d}a}{\sum_S\int r_S(a)\mathrm{d}a}.$$

Each integral covers $[0,1]^{|S|}$. The empty set contributes the zero vector to the numerator and $\pi_{\emptyset}\varphi_\sigma(h)$ to the denominator.

The default Bayesian decoder (restricted posterior mean) includes the empty set, singletons and pairs in both sums. This gives $\mathbb{E}[x\mid h,K\le 2]$. The restriction applies to the candidate sets. Averaging a pair such as $\lbrace 1,3\rbrace$ with a singleton such as $\lbrace 2\rbrace$ can assign nonzero estimates to **three** features. All counts occur in the test, and the decoder never receives the true count.

The full Bayesian decoder includes every set and gives the **full posterior mean**, which minimizes expected squared error under the actual source model. On the five columns in the opening figure the restricted estimate has [1.1% to 2.3% higher error](data/refinement/cross_vs_full.csv). Both decoders use $W$, $\sigma$ and $p$ and require no decoder training. We can score each candidate encoder directly or backpropagate through this rule to update the encoder ([section 1](#what-powell-adds-before-backpropagation)).

**Score.** We divide the mean squared reconstruction error by the error of always guessing zero. Since $\mathbb{E}[\lVert x\rVert_2^2]=Lp/3$, the normalized error is

$$D=\frac{\mathbb{E}[\lVert x-\hat{x}\rVert_2^2]}{Lp/3}.$$

A score of $D=1$ matches the zero prediction. Lower is better. We sample each active count separately and weight its mean error by the binomial probability of that count.

- **Encoders compared.**
  - **TMS baseline (E1 at five features).** We trained the encoder and tied ReLU decoder together for 10,000 AdamW updates with power normalization and noise. At each feature count we used the default Bayesian decoder to score the five trained encoders on validation data and kept the one with the lowest error. To evaluate tied ReLU on that frozen encoder, we train a new shared gain and new output biases.
  - **Original Powell search (E2).** Powell’s method tries changes to the angles and relative norms of the feature vectors, evaluating the default Bayesian decoder’s error without computing gradients. We ran five replicates, each from five perturbed starts (two lines, spokes, random, a regular polygon and the TMS encoder from the corresponding training run), with up to 420 evaluations per start. We selected the best of the five runs using the same Bayesian validation score as for the TMS baseline. At five features, the encoder labeled **Original Powell** in the tables and figures is E2.
  - **Expanded Powell search and BP (E3, labeled Powell + BP).** At five features we added the saved TMS encoder weights as starting points. For the refinement experiment we took the selected matrices and refined the encoder by backpropagating through the same default Bayesian decoder. The results below distinguish these stages.
  - **Full-posterior BP (E4).** A separate five-feature run backpropagated through the full posterior mean for 8,000 updates from a TMS starting point while the training noise SD fell from 0.08 to 0.01. It had no leverage cap and ended at $\kappa=16.55$. We kept its feature-vector directions, raised every length to the same power (0.9864) to bring $\kappa$ to 15.95, and restored unit power ([matrices](data/refinement/full_posterior_bp.csv)). E4 and E3 therefore differ in training length and noise schedule as well as in the decoder, so the decoder alone may not explain E4’s lower error.

**Encoder constraints.** At $\sigma=0.01$ the original search used three limits on the ratio $R=\max_i\lVert w_i\rVert/\min_i\lVert w_i\rVert$. We call these *equal norms* ($R=1$), *norm cap 2×* ($R\le 2$) and *no direct norm cap*. All three also limited the leverage ratio to $\kappa=\sqrt{\max_i P_{ii}/\min_i P_{ii}}\le 16$, where $P=W^\top(WW^\top)^{-1}W$. This is the ratio of largest to smallest feature-vector norm after whitening the rows of $W$. It does not directly limit $R$. The expanded search and the BP comparisons in section 1 kept the leverage cap and left $R$ free. The end-to-end neural experiments in section 3 had no leverage cap.

The original search winners under the 2× cap have $R = 2.00$ at five and six features (1.96 at four). The winners with no direct norm cap have $\kappa$ of 6.0, 6.9 and 11.3, and $R$ of 7.6, 7.2 and 12.2, at four, five and six features.

### 1. Change the decoder, then the encoder

First swap the decoder on the TMS baseline, then swap the encoder. This table uses the [original test](studies/tms_continuous/FIGURE_NOTES.md#test-samples) with 33,792, 34,816 and 35,840 draws for four, five and six features. Within each row all methods see the same inputs and noise. The tied ReLU decoders here started with biases of −0.05. The opening figure and the frozen comparison in section 3 use zero initial biases and larger tests. All $D$ values are our measurements.

| Features in 2 dimensions | TMS baseline, tied ReLU | TMS baseline, default Bayesian decoder | Original Powell (no direct norm cap), default Bayesian decoder |
|---|---:|---:|---:|
| 4 | 0.0254 | 0.0239 | 0.0041 |
| 5 | 0.1065 | 0.0424 | 0.0126 |
| 6 | 0.2526 | 0.0750 | 0.0225 |

At five and six features, each step removes about 60–70% of the remaining error. At four features the TMS baseline forms a cross with two pairs of nearly opposite directions. The default Bayesian decoder gains little there (about 6%) because the two amplitudes on a nearly shared axis are hard to separate when both are active. Changing to the original Powell encoder without a direct norm cap removes 83% of the remaining error.

#### What Powell adds before backpropagation

Powell already optimizes the encoder. Its multiple starts explore different geometries. BP then uses local gradients to refine the directions and norms. Changing $W$ changes both the observation $h=Wx+z$ and the probabilities the default Bayesian decoder assigns to the possible explanations of $h$. We differentiate through **both** effects, using the same decoder throughout.

We kept each starting matrix as an option and tried three runs of 2,048 Adam updates from it. For each start we kept the encoder with the lowest validation error across step zero and all saved checkpoints. All rows in this table use the same BP budget, signal power, noise SD 0.01 and leverage cap. The Powell runs cost additional search time. The TMS baseline rows show how far the same BP procedure gets without that search.

| Features | Starting encoder | Before BP | After BP | Reduction |
|---:|:---|---:|---:|---:|
| 4 | TMS baseline | 0.02375 | 0.00465 | 80.4% |
| 4 | Original Powell | 0.00396 | **0.00390** | 1.6% |
| 5 | TMS baseline | 0.04230 | 0.02297 | 45.7% |
| 5 | Original Powell | 0.01252 | 0.01058 | 15.5% |
| 5 | Expanded Powell | 0.01094 | **0.01034** | 5.5% |
| 6 | TMS baseline | 0.07620 | 0.04343 | 43.0% |
| 6 | Original Powell | 0.02269 | **0.02206** | 2.8% |

These are [larger paired tests](studies/tms_continuous/FIGURE_NOTES.md#powell-and-backpropagation) with 622,592, 638,976 and 655,360 draws. The five-feature rows use the same draws as the opening figure. Estimates for a given matrix vary slightly between tests. In every row the Bayesian decoder uses sets of up to two active features. The last column is the percentage drop in $D$ from that row’s starting encoder, computed as $100(1-D_{\mathrm{after}}/D_{\mathrm{before}})$ from unrounded scores.

At five features, refining the expanded Powell winner cut $D$ by 0.000605 (paired 95% interval 0.000524 to 0.000685). Its error was **55% lower than BP from the pentagon**. The benefit came with a larger norm ratio, from 11.02 to 14.55. The leverage ratio rose from 10.31 to 13.99. The [validation histories](studies/tms_continuous/FIGURE_NOTES.md#powell-and-backpropagation) show why we kept step zero. Some runs got worse, and every selected run reached its lowest recorded error at the last checkpoint. Longer training could still help. The 95% intervals describe test sampling with the trained models held fixed.

**Original Powell** is the winner of the original search without a direct norm cap. **Powell + BP** starts from Expanded Powell at five features and Original Powell at four and six. At five features, comparing E2 and E3 includes both extra search and BP. The Expanded Powell row of the table above isolates the BP step.

### 2. What the searched encoders look like

![Feature vectors for the TMS baseline, three original Powell searches and Powell + BP at four, five and six features](figures/geometries.png)

Each dot marks the tip of one feature vector. The scale is fixed within a row. $R$ is the norm ratio of the feature vectors and $D$ is the error under the default Bayesian decoder on the larger paired tests. Overlapping lines can hide a shorter vector, especially at six features.

Our TMS-style training produced the following geometries.

- **Four features** form a cross.
- **Five features** form a near-regular pentagon.
- **Six features** give five long vectors and a short sixth, about 1° from the fifth. Our features activate independently. In the [six-feature hexagon example in TMS](https://arxiv.org/pdf/2209.10652#page=25), the features formed three pairs. Partners switched on together but had uncorrelated active amplitudes.

Several feature vectors in the searched designs are nearly parallel or point in nearly opposite directions. The signs, norms and small angular differences all affect which combinations of features can produce an observation.

**Why can nearly aligned vectors help the default Bayesian decoder?** Consider five features with exactly two active, a known count and no noise. Each pair maps its amplitudes to a parallelogram. With uniform amplitudes and equally likely pairs, the probability of a feasible pair is proportional to the reciprocal of its area, $1/|\det W_S|$. A narrow region can therefore carry substantial probability. More than one pair could have produced the observation in 69.1% of draws for the pentagon, 65.2% for Original Powell and 62.3% for Powell + BP. The bigger change is how strongly one pair is favored within the overlap.

![When several pairs are possible, the most likely pair is correct on 44.9% of draws for the pentagon, 86.5% for Original Powell and 93.6% for Powell + BP.](figures/pair_confidence.png)

*On ambiguous draws, the most likely pair is correct 44.9%, 86.5% and 93.6% of the time, from left to right. Over **all** pair draws the rates are 61.9%, 91.2% and 96.0%. For example, the pentagon gives 0.309 + 0.691 × 0.449 ≈ 0.619. These [probabilities](studies/tms_continuous/FIGURE_NOTES.md#known-count-pair-diagnostic) weight each region by how often the source visits it. The [measured error maps](#4-where-the-gain-comes-from) below return to noisy amplitude estimation with the active count hidden.*

### 3. The decoder decides which encoder does better

#### Reading the opening figure

**What stays the same across a row?** The decoder type stays the same. In the first three rows we freeze each encoder and train a new neural decoder on it for 6,000 steps. For both ReLU rows we initialize the output biases at zero and then train them. Even for tied ReLU, the gain and biases are learned separately for each encoder. In each of the last two rows we use the same posterior-mean formula across columns, substituting that encoder’s matrix $W$. There are no decoder weights to train.

**What does E5 show?** Its heading tells you how the **encoder** was trained. Starting from the TMS baseline, we trained an encoder and an untied ReLU decoder together for 120,000 steps. We did this five times. The panel shows one of the five encoders. Each cell averages that row’s error across all five frozen encoders.

In the **untied ReLU row**, training new decoders for 6,000 steps on those frozen encoders gives **0.05577**. Keeping the decoders learned during the 120,000 joint steps gives **0.05411**. Continuing to train only those saved decoders for another 6,000 steps gives **0.05412**.

> **Why start the ReLU biases at zero?** Initializing the new decoders’ biases at −0.05 instead raised the untied ReLU error on E5 from 0.05577 to 0.41280. Two outputs stayed at zero on every test input and accounted for 96% of the error. Resetting just those two biases to zero and resuming training revived both outputs. The [training curves and controls](studies/tms_continuous/FIGURE_NOTES.md#decoder-initialization) show why a short training run alone cannot establish the limits of a decoder. The [test and training details](studies/tms_continuous/FIGURE_NOTES.md#first-figure) explain the differences from the earlier test in section 1.

**Why the untied ReLU decoder stays near 0.21 on E2–E4.** The feature with the shortest vector (norms 1.17, 0.43 and 0.47) [contributes about 0.19](data/claude_check/untied_by_feature.csv) of $D$ on its own. For comparison, always predicting that feature’s mean of 0.025 would cost 0.1925 in expectation. The untied decoder’s output for that feature is positive on 97–100% of inputs, yet the decoder recovers little about its amplitude. The other four features add about 0.02. This helps explain why the three columns score within 0.004 of each other (0.21387, 0.21072 and 0.21304).

#### How the norm constraint affects the comparison

Here we compare the TMS baseline with three original Powell designs and Powell + BP at five features. Each column uses one frozen encoder. Each row uses the same decoding method across columns. All cells use the opening figure’s 638,976 test draws. The neural decoders use the same 6,000-step training schedule as in that figure, with zero initial biases for ReLU. Columns 2–4 compare norm constraints under the original search budget. Column 5 also uses the expanded search and BP. [Scores and earlier controls](studies/tms_continuous/FIGURE_NOTES.md#test-samples)

| Decoder | TMS baseline (E1) | Powell, equal norms | Powell, norm cap 2× | Original Powell (E2) | Powell + BP (E3) |
|---|---:|---:|---:|---:|---:|
| Tied ReLU | **0.1069** | 0.5279 | 0.2512 | 0.4514 | 0.2517 |
| Untied ReLU | **0.1069** | 0.1863 | 0.2022 | 0.2139 | 0.2107 |
| MLP, 128 units | 0.0545 | 0.0499 | 0.0465 | **0.0412** | 0.0540 |
| Default Bayesian decoder | 0.0423 | 0.0251 | 0.0172 | 0.0125 | **0.0103** |

*The opening figure includes the E5 encoders, which lead its MLP row at 6,000 steps. This table replaces E5 and E4 with the two norm-constrained designs. The Powell encoder (E2) leads the MLP row here. None of these encoders was designed for the MLP.*

**Training the encoder with the decoder.** The three rows below each allow the encoder to move. For each decoder, we retrospectively chose a starting design using the saved validation scores after 6,000 updates, averaged over five runs. These are the corresponding scores on the original 34,816-draw test in section 1.

| Neural decoder | Selected start | End-to-end D |
|:--|:--|--:|
| Tied ReLU | TMS baseline (tie with its 2× variant) | 0.1065 |
| Untied ReLU | TMS baseline | 0.0785 |
| MLP, 128 units | Original Powell, no direct norm cap | 0.0356 |

We tried [six starting settings](studies/tms_continuous/FIGURE_NOTES.md#neural-training): the TMS baseline, the three original Powell designs, and the TMS baseline held at equal norms or at $R\le 2$. Each setting kept its norm limit (free, equal or $R\le 2$) during training, and none had a leverage cap. At five features, training the encoder end to end with tied ReLU returned to a near-pentagon even from the asymmetric equal-norm and 2× starts. From the original Powell design with no direct norm cap it stayed asymmetric. No starting design gave a lower mean tied ReLU error than the pentagon (0.1065) at the precision shown. With untied ReLU, the encoder moved away from the pentagon and the error fell to 0.0785. For the MLP, starting from the original Powell design and training both reduced $D$ from 0.0412 to 0.0356 on the original test. Optimizing for the default Bayesian decoder need not help the MLP. At 6,000 steps in the opening figure the MLP scored 0.04123 on E2, 0.05401 on E3 and 0.04410 on E4.

E5 in the opening figure comes from the longer experiment. We trained the encoder and untied ReLU decoder together for 120,000 steps from the TMS baseline, with neither a norm-ratio nor a leverage cap. The five runs reached norm ratios of 28.7–29.6 and leverage ratios of 18.9–19.9, beyond the Powell limit. Their mean $D$ was 0.0537 on the [earlier test](data/untied_120k.csv) and 0.0541 on the opening figure’s test. This comparison changes the constraints as well as the training budget relative to the Powell designs.

On each of the five frozen encoders in the norm comparison, the Bayesian decoder has lower error than all three neural decoders. The best encoder changes with the decoder. In the original six-feature comparison, the Bayesian decoder prefers the design with no direct norm cap (0.0225). The MLP's preference there depends on its training budget. After 6,000 steps it prefers the 2× design (0.0665 against 0.0872), but after 240,000 training steps in a separate experiment it prefers the design with no direct norm cap (0.0487 against 0.0532), in all five paired runs. At five features the MLP still favors Original Powell over Powell + BP after [240,000 steps](studies/tms_continuous/FIGURE_NOTES.md#longer-mlp-training).

On the original five-feature search winner without a direct norm cap, the short fifth vector $w_5$ lies inside the triangle formed by zero, $w_2$ and $w_3$. On Powell + BP, $w_1$ lies inside the triangle formed by zero, $w_2$ and $w_5$. Convexity gives [lower bounds](studies/tms_continuous/FIGURE_NOTES.md#the-single-relu-bound) of $D\ge 0.15422$ and $D\ge 0.15539$, respectively, for any decoder with one affine ReLU per feature, however long it trains.

Which geometries does tied ReLU favor? We ran a separate Powell search over angles and norms, optimizing the gain and biases for each candidate encoder and evaluating expected error by numerical integration. All four random starts at each size used the full 1,500 evaluations.

- **Five features.** All four runs approached a regular pentagon with integrated error 0.1069. The held-out estimate of 0.1065 for the TMS baseline is consistent with that value.
- **Six features.** Two runs approached regular hexagons (0.2373). The other two approached five long vectors and a short one (0.2476), with a minimum angular gap of about 0.01°. The six-feature TMS baseline had a gap of 0.989°.

**Numerical evidence supports a local minimum for tied ReLU at the regular pentagon.** After removing common rotation and overall scale, we found positive curvature in all eight independent directions, with the gain and biases optimized for each encoder shape. Some finite changes to the same pentagon lowered the default Bayesian decoder’s error by about 20%. The local curvature for that decoder remains open.

**Does the table explain why training can stay near the pentagon?** In the opening figure’s table, the top-left cell has the lowest error in its row and the highest in its column. That makes it a [saddle point of the measured table](studies/tms_continuous/FIGURE_NOTES.md#the-top-left-cell). The column ordering is uncertain. On the frozen pentagon, tied and untied ReLU score 0.10693 and 0.10692. The difference is just 6.5 millionths, with a paired 95% interval from −0.21 to +13.22 millionths. The full posterior mean reaches 0.04149. These comparisons rank different models. To explain training behavior we need to ask whether small changes to one model’s weights can lower its loss.

**With untied weights, the optimized regular pentagon is a saddle on the loss surface.** A saddle on the loss surface is a stationary point where small changes to one model’s weights can raise or lower its loss. We initialized the untied model to match the optimized tied model exactly. The gradient of the expected loss was numerically zero. Small changes to the encoder alone or the decoder alone raised the loss, but we found two independent directions that lowered it when both moved together. Minibatch gradients can break the symmetry and let training move away. The downhill curvature is small (about −0.03, against uphill curvatures up to about 2.6), and freezing either the encoder or the decoder removes it locally. This helps explain why short runs can stay near the pentagon. In the five runs below, the untied models were still at $D\approx0.106$ after 2,000 updates and reached 0.062 by 8,000 ([checkpoints](data/pentagon/joint_training.csv)). [Our independent replay](data/claude_check/pentagon_training.csv) also found that tied runs stayed near the pentagon and untied runs left (mean $D$ 0.0572). The sample-loss Hessian had two negative directions for untied weights and none for tied.

![Learning one shared output bias cuts error by 43% on the frozen TMS baseline. Starting from the same optimized regular pentagon, the tied model stays near 0.107 while the untied model reaches 0.057.](figures/bias_and_geometry.png)

In the left panel, we froze the near-regular pentagon learned in TMS-style training. We trained the gain in all three cases. Learning one shared output bias from zero reduced $D$ from 0.18744 to 0.10670. Five separate biases gave 0.10666. In the right panel, we trained both models from the same regular pentagon for 16,000 minibatch updates. The tied models stayed near the pentagon (mean $D=0.10680$). All five untied runs left it (mean $D=0.05722$). [Curvature and training checks](studies/tms_continuous/FIGURE_NOTES.md#training-at-the-pentagon)

**At six features a small angle matters.** The regular hexagon has lower integrated tied error than the TMS baseline (0.23734 vs 0.24762), yet higher error under the full posterior mean (0.07717 vs 0.07481). Optimizing the TMS baseline for tied ReLU until the two closest directions almost coincide barely changes the tied error (0.24757), while error under the full posterior mean rises to 0.09015. [Two replays of the nearly aligned searches](studies/tms_continuous/FIGURE_NOTES.md#six-features) gave 0.09014 and 0.09016.

![The regular hexagon gives lower tied ReLU error. The TMS baseline gives lower error under the full posterior mean.](figures/six_features.png)

*These are separate evaluations. The tied values use numerical integration with the gain and biases optimized separately for each encoder. For the TMS baseline, 0.24762 is inside the 95% test interval [0.24545, 0.25983] for 0.2526 in section 1. The full posterior mean here uses all 64 sets, including the empty set.*

### 4. Where the gain comes from

![Contribution to D by the number of active features](figures/error_by_active_count.png)

Default Bayesian decoder error by active count $K$. Each bar sums to $D$. The last two bars in each panel leave the norm ratio free. All Powell designs keep the leverage ratio at or below 16.

Here we change the encoder, keeping the same Bayesian decoding rule. At five features, exactly two features are active in 2.1% of inputs. These pairs account for 97.0% of the drop in $D$ from the TMS baseline to Original Powell and 98.4% of the drop to Powell + BP. At six features the corresponding shares are 62.4% and 62.5%. Single-feature inputs also matter there because the fifth and sixth feature vectors of the TMS baseline are only 1° apart. [Contributions by count](data/diagnostics/by_count.csv)

At five features, pairs explain most of the gain, yet inputs with three or more active features still account for 47% of the error left after refinement. Looking at just the [final BP stage](data/refinement/by_count.csv), the improvement on pairs exceeds the total improvement because the error on singletons increases.

![Measured errors on the TMS baseline with tied ReLU and Bayesian decoding, then on Original Powell and Powell + BP with Bayesian decoding.](figures/measured_error.png)

*These maps use the same 638,976 draws as the opening figure. The top row shows average squared error per feature near each observation. The bottom row weights the errors by how often those observations occur. Compare columns within a row. On the pentagon, switching decoders removes much of the error along the feature directions. Both Powell designs concentrate much of their remaining loss in narrow bands. [How the maps are computed](studies/tms_continuous/FIGURE_NOTES.md#measured-error)*

### 5. Noise, cost and other limits

![Error of encoders designed for noise SD 0.01 when tested at other noise levels](figures/noise_transfer.png)

*All encoders were designed at noise SD 0.01 (dotted line) and kept fixed. Full-posterior BP (E4) appears at five features only. The default Bayesian decoder receives the test noise level. The shaded 95% intervals are narrower than the markers at this scale.*

- **Noise.** Noise can obscure the small differences that distinguish nearly aligned feature vectors. At five features Powell + BP still beats the pentagon at SD 0.03 (0.0238 against 0.0437). At SD 0.05 the ordering reverses (0.0477 against 0.0451). Original Powell still wins there (0.0264), but trails the pentagon at SD 0.10 (0.0532 against 0.0488). The E4 encoder, with a larger norm ratio than Powell + BP, also still wins at SD 0.05 (0.0407) and trails at 0.10 (0.1007). The [paired tests](studies/tms_continuous/FIGURE_NOTES.md#test-samples) bracket the reversals without locating an exact crossing. These tests keep the encoders designed for SD 0.01. They do not show that the pentagon is the best choice at higher noise.
- **Training.** In an earlier experiment, 144 steps of BP through the default Bayesian decoder starting from the five-feature TMS baseline changed $D$ only from 0.0424 to 0.0420. The [longer experiment](#what-powell-adds-before-backpropagation) also changed the schedule and validation procedure, so its larger gain cannot be attributed to step count alone.
- **Full posterior mean.** A separate experiment trained the encoder through the full posterior mean for 800 steps while lowering noise SD from 0.08 to 0.01. At five features it reached 0.0142, compared with 0.0155 for short Powell runs from the TMS baseline and 0.0123 for a wider search in that experiment, all scored with the full posterior mean. At six features the corresponding comparison was 0.0289 against 0.0250 for short Powell runs. A later 8,000-update run of the same kind produced the encoder used to construct E4. The data, schedules and budgets differ, so these runs do not rank the optimizers.
- **Cost.** The default Bayesian decoder evaluates 16 sets at five features and 22 at six, including the empty set. This grows quadratically in the number of features. The full posterior evaluates 32 and 64 sets, doubling with each feature. Each nonempty set also requires integration over its amplitudes. A single-layer ReLU decoder uses one dot product per feature.
- **Scope.** Two dimensions, a few features, independent activations, uniform amplitudes and Gaussian noise. Nothing here is a claim about large trained networks.

## Part 2. Binary features and exact support recovery

These experiments encode 16 binary features, four active at a time, into *N* real coordinates. We fix each feature vector at unit norm, whereas Part 1 fixes the average signal power. We now score the fraction of inputs for which the decoder recovers the entire active set. Higher is better.

- **Mutually exclusive features can share an axis.** If two features never occur together, one coordinate can carry both, with opposite signs. With eight such pairs in eight coordinates, a simple threshold decoder recovers 96.8% of active sets. On data where the pairs can co-occur, the same code recovers 59.7%.
- **Exclusive training can make a change in the source costly.** Tied codes trained on structured inputs make partners nearly opposite (mean cosine rounds to −1.00 at widths 6 and 8). Both partners then almost cancel when active together. Even MAP with the correct test prior recovers the entire set on only 19–20% of inputs with exactly one such pair. For exact cancellation, if we knew the two other active features, guessing which of six remaining pairs was active would succeed one time in six.
- **The decoder matters here too.** At width 4 on structured data, a learned tied code recovers 7.2% of active sets with its own decoder and 71.4% with the optimal (MAP) decoder.

We compare a constructed encoder that assigns opposite signs to exclusive partners, a tied-weight autoencoder trained by gradient descent, and several decoders on learned encoders. The last comparison again asks how much recovery improves when we change only the decoder.

### Setup and notation

Every experiment here encodes $L = 16$ binary features into $N$ real coordinates (the width, or number of neurons) and asks which features were active.

![Four of 16 binary features are active. The encoder sums their unit-length feature vectors, Gaussian noise is added, and the decoder estimates which four features were active.](figures/binary_model.png)

The decoder observes $h=Wx+z$, with independent Gaussian noise $z\sim\mathcal{N}(0,\sigma^2 I_N)$.

The encoder $W\in\mathbb{R}^{N\times 16}$ has unit-length columns, the feature vectors, so $\lVert w_i\rVert_2=1$. The signal $Wx$ is the sum of the $K=4$ active feature vectors. We use $\sigma=0.18$, a matched-filter signal-to-noise ratio of about 15 dB for a single active feature. At $N \lt 16$ some feature vectors must be nonorthogonal, so a matched filter for one feature can pick up others. The *support* $S$ is the set of active features. *Exact recovery* requires the estimated set $\hat{S}$ to equal $S$.

We use two feature distributions.

- *Structured.* The sixteen features form eight exclusive pairs (features 1 and 2, 3 and 4, and so on). Four of the eight pairs are occupied, with one member of each active, which allows $\binom{8}{4} \cdot 2^4 = 1{,}120$ supports, all equally likely.
- *Unstructured.* Each of the $\binom{16}{4}=1{,}820$ four-feature supports is equally likely.

In communication terms the features are users with unit-energy signatures $w_i$, and $N$ is the spreading length. We use the following decoders.

- *Threshold decoder.* In the planted-pair experiment we compare each coordinate of $h$ with $\pm 0.5$.
- *Tied decoder.* A matched filter gives each feature a score $s_i = g w_i^\top h + b_i$, with a learned gain $g$ and output biases $b_i$. We report feature $i$ when $s_i \gt 0$. Like a single-user matched-filter detector, it treats the other features’ signals as noise.
- *MLP decoder.* We train the encoder and the MLP together. The MLP has two hidden layers of 128 units each with GELU activations. We report features with positive output scores.
- *Linear MMSE.* We estimate means and covariances from 50,000 noisy training examples, use them to compute the affine minimum-mean-square-error estimate of $x$ from $h$, then take its four largest entries.

**Optimal decoder.** Let $x_S$ be the binary indicator vector for support $S$ and $p(S)$ its test prior. For each allowed support, compute the distance $d_S=\lVert h-Wx_S\rVert_2$. The maximum a posteriori (MAP) decoder returns the support with the largest posterior probability.

$$\hat{S}=\arg\max_S p(S)\exp\left(-\frac{d_S^2}{2\sigma^2}\right).$$

For a fixed encoder and the true test prior, this joint detector maximizes the probability of exact support recovery.

### Planted-pair result

At width $N = 8$, we assign one coordinate to each exclusive pair. Its two members have opposite signs, $w_{2g-1} = +e_g$ and $w_{2g} = -e_g$, where $e_g$ is the one-hot vector of coordinate $g$, so each coordinate of the noiseless code is $-1$, $0$ or $+1$. We *learn* the pairing from data. A greedy matcher counts co-activations in 10,000 training samples and pairs each feature with one it never co-occurs with. Here it recovers the eight true pairs. The threshold decoder reports a pair's first member when $h_g \gt 0.5$ and its second when $h_g \lt -0.5$, halfway between the levels. Evaluation uses 100,000 samples per condition and $\sigma = 0.18$.

Exact support recovery was 96.79% with the learned pairing, 56.94% with a random pairing of the sixteen features (two co-active features can then share a coordinate, where their opposite signs cancel), and 59.66% when the test data are unstructured but the learned pairing is kept. Exact values and recall are in [results.csv](results.csv).

With independent Gaussian noise, an occupied coordinate is read correctly with probability $q = \Phi(0.5/\sigma)$ and an empty one with probability $r = 2\Phi(0.5/\sigma) - 1$, where $\Phi$ is the standard normal CDF. All eight coordinates, four occupied and four empty, are correct with probability $q^4 r^4$, or 96.76% at $\sigma = 0.18$ ($q = 0.99726$, $r = 0.99453$), against 96.79% measured. A numerical test checks this prediction.

We draw separate samples and noise for each condition from one seeded stream. The matcher is specialized to the planted design. Exclusivity alone cannot distinguish features assigned identical directions.

### Gradient result

At $N=8$, A and B use the same structured sampling rule with different exclusive pairs. A pairs $(1,2),(3,4),\ldots,(15,16)$. B shifts the matching by one to $(2,3),(4,5),\ldots,(16,1)$. We train the encoder and tied decoder by minimizing binary cross-entropy (BCE) with noise SD 0.18. Validation is noiseless.

All four protocols end with 500 steps on B. B500 has no earlier training. B1000 first trains on B for another 500 steps. A_B_continue first trains on A for 500 steps and keeps the Adam optimizer state across the switch. A_B_decay follows the same schedule and divides the learning rate by ten at the switch.

After the final 500 steps on B, three-seed mean BCE was 0.00392 (B1000), 0.01171 (B500), 0.00579 (A_B_continue), and 0.10943 (A_B_decay). Exact recovery was 100% for the first three and 66.79% for A_B_decay. Seed trajectories and sample standard deviations are in [gradient_results.csv](gradient_results.csv) and [validation_summary.json](validation_summary.json).

Training histories and budgets differ. Comparing A_B_decay with A_B_continue isolates the tenfold learning-rate drop after the switch. Comparing A_B_decay with B1000 changes both the training history and the learning rate. Noiseless validation does not measure test-noise robustness. Here, earlier training on A did not prevent full recovery within the 500 steps on B. Dividing the learning rate by ten did.

![Recovery and training trajectories](recovery.png)

### Decoder result

We use the same two feature distributions as in the planted-pair experiment, now with trained encoders at widths $N=3$ through $10$, $12$ and $16$. For each distribution and width we train separate encoders jointly with a tied decoder (the *tied code*) or an MLP decoder (the *MLP code*). Each uses three seeds, 6,000 updates and $\sigma=0.18$ in training and evaluation. We then freeze each encoder and apply MAP to the same noisy observations. We also apply linear MMSE to the MLP code. For comparison, the *random code* uses Gaussian feature vectors normalized to unit length and requires no training.

The *nominal loading* $\rho=H(S)/C$ compares the source entropy $H(S)$ with the capacity $C$ of $N$ parallel Gaussian channels that share total signal power $P$. The structured source has $\log_2 1120 \approx 10.13$ bits of entropy, and the unstructured source has $\log_2 1820 \approx 10.83$ bits.

$$C=\frac{N}{2}\log_2\left(1+\frac{P}{N\sigma^2}\right).$$

We use $P=K=4$, the signal power when the active feature vectors add in power, as orthogonal vectors do. In a learned code they can reinforce or cancel, since $\lVert Wx \rVert^2 = K + 2\sum_{i \lt j \text{ in } S} w_i^\top w_j$. The plot uses the same nominal power reference for every encoder.

![Exact support recovery by width and nominal loading for tied, MLP, and random codes](decoder_recovery.png)

The markers on the lines are three-seed means. The shaded region covers nominal loading above one, with its boundary interpolated between tested widths for each distribution. The top-four readouts on the random code rank matched-filter scores. With unstructured data the two top-four variants coincide.

$\rho=1$ falls between $N=4$ and $N=5$ for both sources. At $N=4$ the structured tied code already reaches 71.4% recovery with MAP at $\rho=1.01$, while its own decoder reaches 7.2%. Nominal loading is only a guide: it compares entropy with a Gaussian capacity reference at nominal power. The experiment measures exact recovery from a finite-dimensional observation with a particular encoder and decoder.

At $N=8$ the eight exclusive pairs can use eight mutually orthogonal axes, with opposite signs for the two features on each axis. The structured source occupies each axis at most once per input. Under this source, the tied decoder goes from 69.2% at $N=7$ to 91.4% at $N=8$ (seeds at 96.8%, 96.6% and 80.9%), and the linear MMSE readout of the MLP code goes from 69.7% to 94.6%. MAP already reaches 94.4% and 99.1% on those same two codes at $N=7$.

The table gives exact support recovery (%) on 20,000 test samples per seed and distribution. Entries show structured / unstructured results averaged over three seeds.

| N | Nominal ρ<br>structured / unstructured | Tied code,<br>tied decoder | Tied code,<br>optimal decoder | MLP code,<br>MLP decoder | MLP code, linear<br>MMSE + top four | MLP code,<br>optimal decoder | Random code,<br>optimal decoder |
|---:|---:|---|---|---|---|---|---|
| 3 | 1.25 / 1.34 | 1.8 / 1.1 | 42.3 / 29.6 | 1.5 / 0.9 | 2.5 / 0.8 | 13.2 / 6.7 | 28.8 / 21.5 |
| 4 | 1.01 / 1.08 | 7.2 / 4.5 | 71.4 / 49.3 | 16.0 / 3.7 | 8.7 / 1.8 | 40.8 / 15.9 | 51.3 / 42.8 |
| 5 | 0.87 / 0.92 | 18.6 / 10.7 | 85.9 / 62.9 | 47.9 / 10.5 | 19.9 / 4.4 | 73.9 / 29.9 | 69.3 / 61.4 |
| 6 | 0.76 / 0.81 | 39.6 / 23.0 | 87.2 / 71.7 | 74.7 / 35.5 | 41.0 / 16.4 | 92.9 / 63.8 | 79.9 / 74.1 |
| 7 | 0.69 / 0.73 | 69.2 / 38.5 | 94.4 / 71.3 | 94.0 / 61.9 | 69.7 / 31.2 | 99.1 / 85.0 | 87.5 / 83.4 |
| 8 | 0.63 / 0.67 | 91.4 / 57.4 | 98.5 / 70.1 | 97.4 / 75.4 | 94.6 / 39.6 | 99.8 / 93.3 | 91.7 / 89.3 |
| 9 | 0.58 / 0.62 | 96.9 / 51.9 | 99.9 / 87.2 | 97.7 / 86.2 | 99.7 / 54.8 | 99.9 / 97.8 | 94.3 / 92.5 |
| 10 | 0.54 / 0.58 | 97.0 / 54.0 | 99.9 / 95.5 | 97.9 / 92.0 | 99.4 / 64.1 | 99.9 / 99.4 | 95.3 / 93.6 |
| 12 | 0.48 / 0.52 | 97.2 / 73.5 | 99.9 / 99.7 | 98.3 / 97.0 | 99.0 / 87.0 | 99.9 / 99.8 | 97.4 / 96.6 |
| 16 | 0.41 / 0.43 | 98.1 / 97.8 | 99.9 / 99.9 | 98.3 / 97.7 | 98.4 / 99.9 | 99.9 / 99.9 | 98.7 / 98.3 |

Every seed is in [decoder_results.csv](decoder_results.csv). Its `loading` column holds the nominal loading of each distribution, and its `*_top4` and `*_top4_pairs` columns hold the readouts described below.

**How much does changing the decoder help on a fixed code?**

- The *structured advantage* is the difference in recovery between structured and unstructured data. Switching to MAP narrows this gap at $N=10$ and $12$. At $N=10$ the gap falls from 43.0 to 4.4 percentage points for the tied code and from 5.8 to 0.5 for the MLP code. At $N=12$ it falls from 23.7 to 0.2 points for the tied code. On unstructured inputs at $N=10$, recovery on the same tied code rises from 54.0% with its own decoder to 95.5% with MAP. On the MLP code, linear MMSE with top four recovers 64.1% and MAP recovers 99.4%.
- A structured advantage remains under MAP at smaller widths. At $N=7$ it is 23.1 percentage points for the tied code and 14.1 for the MLP code. At $N=9$ it is 12.6 and 2.1 points, respectively. These comparisons are not matched: the structured source has 0.70 fewer bits of support entropy, and each distribution has its own trained encoder and MAP prior.
- At $N=8$, MAP recovers 70.1% of unstructured supports from the tied code and 93.3% from the MLP code. The tied code stays between 70% and 72% from $N=6$ to 8. Training usually gives every feature a nearly opposite partner, and partners nearly cancel when both are active. If they canceled exactly, a pair active together would leave no trace in the signal. The 1,820 possible active sets would then give at most 1,233 distinct signals (1,120 with no such pair, 112 with one and 1 with two), so recovery could not exceed about 67.7%. We retrained all nine codes at these widths to check. The seven with full pairing recovered 67–70%, and the other two 79–80%.
- Under MAP on unstructured data, the random code beats the tied code from $N=6$ to 9 and the MLP code from $N=3$ to 6. Training an encoder with a weaker decoder can discard information that MAP could have used. No encoder here was designed for MAP.
- On the random code with matched priors, the largest structured advantage under MAP is 8.5 percentage points at $N=4$.

**What does the decoder need to know?** The tied and MLP decoders threshold each feature separately. MAP searches only the allowed supports. To see how much the constraints alone help, we apply two intermediate rules to the same scores. *Top four* takes the four highest scores, so it uses the active count $K$. *Top four, one per pair* first chooses the best member of each pair and then the four best pairs. For unstructured data there are no prescribed pairs, so both rules are identical. The tables show exact support recovery (%) on structured / unstructured data, averaged over three seeds.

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

- Knowing $K$ helps when the trained decoder’s thresholds miss unstructured supports. Recovery rises from 54.0% to 72.4% on the tied code at $N=10$ and from 35.5% to 51.1% on the MLP code at $N=6$. On the tied code it cuts the structured advantage from 43.0 to 27.5 points at $N=10$ and from 23.7 to 11.5 points at $N=12$.
- Enforcing one member per pair improved structured recovery by at most 0.055 percentage points for the tied decoder and 0.445 for the MLP decoder across the three-seed means at each width. At $N=8$ (seed 2), the unconstrained tied top-four readout selected both members of a pair on 657 of 20,000 examples. Enforcing the constraint corrected 33 complete supports on that seed, raising exact recovery from 88.610% to 88.775% (+0.165 percentage points). The gain averaged 0.055 percentage points across the three seeds at this width. Exactly antipodal feature vectors give opposite raw matched-filter scores, while the tied decoder adds feature-specific biases and the MLP decoder computes its own scores. The same pair constraint improved structured matched-filter recovery by up to 6.2 points on the random code.
- Joint detection can substantially improve recovery from a fixed code. With a uniform prior over admissible supports of size $K$ and unit-norm feature vectors, MAP maximizes $\sum_{i \in S} w_i^\top h - \sum_{i \lt j \text{ in } S} w_i^\top w_j$. The matched-filter rule maximizes the first sum over the same supports. On the random code at $N=9$, the pair-constrained matched filter recovers 13.0% of structured supports and MAP recovers 94.3%. For the learned decoders, MAP scores candidate supports using the model likelihood in place of the learned feature scores. On the tied code at $N=10$, unstructured recovery rises from 72.4% with top four to 95.5% with MAP.

At $N=8$, the planted-pair experiment used a constructed encoder and a threshold decoder. Here, on the learned encoders, switching to MAP reduces the structured advantage from 34.1 to 28.3 percentage points for the tied code and from 22.0 to 6.5 points for the MLP code.

Each learned encoder was trained with its own decoder. Its MAP score estimates the best exact recovery possible for that fixed encoder under the test distribution. A longer-training check used seed 0 at widths 6, 8, and 10. With 18,000 updates in place of 6,000, unstructured MLP recovery rose from 35.3% to 49.8% at $N=6$ and from 74.5% to 79.7% at $N=8$. [Longer-training results](decoder_results_long.csv)

#### Log-scale recovery errors and feature probabilities

On log-log axes, the structured tied code's top-four support error drops from 16.7% to 3.91% to 0.13% across $N=7,8,9$. For unstructured inputs the corresponding error is still 35.2% at $N=9$. The sharpest changes depend on the source and readout.

![Exact-support error on logarithmic axes with width and nominal loading guides](decoder_exact_error_loglog.png)

Binary cross-entropy (BCE) measures how much probability the decoder assigns to the correct value of each feature, averaged over the 16 features and noisy test inputs, in nats per feature. The learned curves use probabilities from the decoder logits. The matched posterior curves sum the probabilities of all admissible supports containing each feature, using the same encoder, Gaussian noise model and test prior.

![Binary cross-entropy for learned feature probabilities and matched posterior marginals](decoder_feature_bce.png)

At structured $N=4$, near the nominal loading crossing, the tied and MLP codes have nearly equal posterior BCE (0.1866 and 0.1863 nats per feature, respectively), with MAP support errors of 28.6% and 59.2%, respectively. Their joint posterior log losses are 1.14 and 2.19 bits per support. At structured $N=9$, the tied code has about 0.13% support error with either top-four or MAP decoding. Its learned BCE is 0.00732 versus 0.000456 for the matched posterior marginals, a factor of 16. These comparisons use the same three seeds as the recovery sweep. [Per-seed probability metrics](decoder_probability_metrics.csv)

### Co-occurrence shift result

We train on the structured source, replacing each training draw with an unstructured draw with probability $\varepsilon\in\lbrace 0,0.01,0.05,0.2,1\rbrace$. An unstructured draw can still respect the pairs. The probability of any violation in training is therefore $\varepsilon(1-1120/1820)\approx0.385\varepsilon$.

We score two test distributions separately. One is structured. The other is uniform on the $8\binom{7}{2}2^2=672$ supports with exactly one pair active together and one active feature from each of two other pairs. We score recovery of the entire four-feature support. Each test uses 20,000 samples per seed. We compare the trained decoder and MAP using the test prior, the training prior or a uniform prior over all 1,820 supports. Unless specified, optimal decoding uses the true prior for that test set. See [all three seeds](cooccurrence_results.csv).

- With exclusive training ($\varepsilon=0$), the mean partner cosine rounds to −1.00 for the tied code at widths 6 and 8. For the MLP code it rounds to −0.93 and −1.00, respectively. At those two widths on the single-violation test, MAP recovers the full support in 18.9–19.8% of cases for tied codes and 20.0–27.2% for MLP codes, compared with 76.7–95.8% for codes trained on unstructured data. The 1/6 reference assumes perfect cancellation and knowledge of the two other active features.
- At $N=12$ with exclusive training, MAP with the single-violation prior recovers 69.1% (tied) and 69.7% (MLP) of entire supports. The trained decoders recover 46.7% and 20.4%.
- The benefit of mixed training depends on width. For the MLP model the optimal decoder recovers 20.0, 29.4, 23.4 and 60.8% of single-violation supports at $N=8$ for $\varepsilon=0,0.01,0.05,0.2$, respectively, and 69.7, 84.0, 99.5 and 99.9% at $N=12$ for the same four mixtures. Across these mixtures the trained decoder recovers 96.2–99.0% of structured supports at $N\ge 8$.
- Suppose a test mixture draws a fraction $\delta$ from the single-violation source and the rest from the structured source. With each MLP code’s own decoder, training on exclusively structured data beats training on unstructured data only below an estimated crossover. At $N=6,8,10,12,16$ the corresponding values of $\delta$ are about 0.54, 0.23, 0.066, 0.018 and 0.005.

MAP with the exclusive training prior cannot return any single-violation support because that prior assigns it zero probability. This experiment uses three seeds, one feature count and one noise level.

![Decoder and co-occurrence results](decoders.png)

**a**, structured minus unstructured exact recovery for each code, read by its own decoder (solid) and by the optimal decoder (dashed). Lines show three-seed means and points show seed-matched differences. **b**, exact support recovery on the single-violation test for the model trained with an MLP. Lines show three-seed means and points show seeds (hollow for the code’s own decoder). The dashed line marks 1/6.

### Mathematical scope

At fixed active count $K$, the sum of pairwise co-activation probabilities is $K(K-1)/2$. Decreasing average co-occurrence as dictionary size grows does not establish increased capacity. The co-activation-weighted squared overlap $\chi=N\sum_{i\ne j}q_{ij}(w_i^\top w_j)^2/\sum_{i\ne j}q_{ij}$, where $q_{ij}$ is the fraction of validation inputs with features $i$ and $j$ both active, is a geometry diagnostic (`chi_B` in [gradient_results.csv](gradient_results.csv)). Positive binary amplitudes and threshold decoding do not satisfy the zero-mean assumptions needed to equate it with total decoding error.

These binary experiments draw on [Toy Models of Superposition](https://transformer-circuits.pub/2022/toy_model/). They use a different source and score exact support recovery.

## What this does not show

- That large networks use or should use these geometries. The models are tiny and synthetic.
- That the searched encoders are globally optimal. The original comparison uses validation winners under one budget. [Adding the saved TMS encoder weights as starting points](studies/tms_continuous/FIGURE_NOTES.md#starting-from-tms) lowered five-feature error with the default Bayesian decoder from 0.01241 to 0.01096 on a separate paired test. The norm ratio rose from 7.25 to 11.02. This was a separate validation selection. [Refining that winner](#what-powell-adds-before-backpropagation) improved the result further. Each step used more computation. In the refinement study, every selected BP run had its lowest recorded validation error at the final checkpoint. A [separate training run](studies/tms_continuous/FIGURE_NOTES.md#five-feature-search-update) found a better five-feature design, E4, and further search could lower the error again.
- That Powell is necessary. BP from the TMS baseline also reduced error at every size. The comparison leaves open what BP alone could do with more starts, different schedules or an equal total compute budget.
- That the Part 2 results hold beyond their setting. The main width sweep uses 16 features, always four active, at one noise level. MAP is told that exactly four are active. The learned decoders are trained to get each feature right, while the score requires the entire set.
- That a known decoder is cheap to evaluate. The full posterior mean requires no decoder training, but evaluating it here involves exponentially many sets.

## Reproduce

The binary study (Part 2) runs from the repository root.

Use Python 3.11 in a separate virtual environment. After activation, run these commands.

```sh
# For a CUDA build, omit the CPU-only index URL.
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

The planted-pair and gradient experiments originally used Python 3.11.5, NumPy 1.23.0, CPU PyTorch 2.1.1 and Matplotlib 3.8.2 on Windows. A fresh Linux installation of `requirements.txt` (NumPy 1.26.4) reproduced `results.csv` exactly and `gradient_results.csv` to within 4e-6.

`gradient_repacking.py` defaults to the three seeds and four protocols reported above and overwrites `gradient_results.csv`. Use `--output` to write elsewhere.

The main decoder sweep and probability metrics were generated together with the command above using Python 3.11.18, NumPy 1.26.4 and CPU PyTorch 2.1.1 on Windows. `cooccurrence_shift.py` used the same versions on Linux. Run `python code/check_decoder_files.py` to compare the shared fields. NumPy 2 can change the order of `np.argpartition` selections and, in turn, the structured examples drawn from each seed. Individual runs can also vary slightly across platforms.

For Part 1, run `python code/readme_figures.py` to redraw both setup diagrams and the continuous figures from the supplied data. The [figure notes](studies/tms_continuous/FIGURE_NOTES.md#reproducing-the-figures) give commands for rescoring the saved encoders, replaying BP from a chosen starting point and checking both the neural and Bayesian rows in the opening figure. The optional multistart check also needs SciPy, which `requirements.txt` does not install. The scripts that produced the starting encoders (the TMS baseline training, the Powell searches and the 120,000-step joint training) are not included. Those encoders are supplied as data, and the Part 1 scripts rescore and replay from them.

## Acknowledgments

This research was directed by J., with assistance from OpenAI Codex and Anthropic Claude in experimental design, implementation, numerical verification and preparation of the figures and documentation.

## License

Copyright 2026 J. Licensed under the [Apache License, Version 2.0](LICENSE). See the [NOTICE](NOTICE).
