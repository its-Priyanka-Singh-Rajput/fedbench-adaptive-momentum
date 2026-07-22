# FedBench: An Adaptive-Momentum Federated Aggregation Benchmark

**One-line abstract:** We benchmark FedAvg, FedProx, and SCAFFOLD against a
novel heterogeneity-adaptive EMA aggregator (AEMA) on a Dirichlet-partitioned
non-IID image-classification benchmark, and report real, honestly-mixed
convergence results from a small-scale CPU run: AEMA does not win on raw
final accuracy, but produces by far the smoothest, most stable loss curve
and the lowest final loss of the four methods, while SCAFFOLD -- as
implemented here, without per-method hyperparameter tuning -- is highly
unstable despite reaching the highest peak accuracy.

## 1. Motivation

Federated learning (FL) trains a shared global model across many clients
(hospitals, phones, edge devices) without centralizing their raw data. The
textbook aggregation rule, FedAvg, simply averages client model updates
weighted by local dataset size. This works well when client data is roughly
independent and identically distributed (IID) across clients. In practice it
rarely is: a hospital's patient population, or a phone user's photo library,
is systematically different from another's. Under this **statistical
heterogeneity** (non-IID data), FedAvg's naive averaging can converge slowly,
oscillate, or settle on a global model that fits no single client well,
because each round's client updates can pull the global model in
substantially different, sometimes conflicting, directions. This benchmark
asks two questions: (1) how much does non-IID data actually hurt naive
FedAvg relative to purpose-built corrections, and (2) can a lightweight,
purely server-side adaptive-smoothing mechanism (AEMA) recover some of that
loss without any of the extra client-side computation or communication that
existing corrections require.

## 2. Related work

**FedAvg** (McMahan et al., 2017) introduced federated averaging: clients
run several local SGD epochs, and the server averages their weights
proportional to local dataset size. It is simple and communication-efficient
but has no explicit mechanism for client heterogeneity. **FedProx** (Li et
al., 2020) addresses heterogeneity by adding a proximal term to each
client's *local* objective, penalizing drift away from the last global
model; this keeps local updates closer together before they are averaged,
at the cost of a hyperparameter (mu) and slightly slower local convergence.
**SCAFFOLD** (Karimireddy et al., 2020) takes a more structural approach:
it introduces control variates (one global, one per client) that explicitly
correct the local gradient direction for the estimated client-drift, which
provably reduces the number of communication rounds needed under
heterogeneity, at the cost of maintaining and communicating an extra
control-variate tensor per client. All three are implemented faithfully
here (Section 4), and, as the results below show, SCAFFOLD's control-variate
correction is also the most sensitive to the small-scale, few-local-step,
no-LR-decay setting used in this benchmark.

## 3. Method: AEMA (Adaptive Exponential Moving-Average) aggregator

AEMA takes a different approach from FedProx/SCAFFOLD: instead of changing
what happens on the client, it changes how the *server* combines rounds.
The intuition: in a highly heterogeneous round (clients disagree a lot
about which direction to move the model), that round's fresh average is a
noisier, less trustworthy signal, so the server should lean more on its
accumulated history. In a low-heterogeneity round (clients broadly agree),
the fresh average is a reliable signal and the server should adopt it
quickly.

**Step 1 -- fresh round average.** Exactly as FedAvg:

```
fresh_avg_t = sum_i ( n_i / sum(n) ) * w_i_t
```

where `w_i_t` is client i's locally-trained weights in round t and `n_i` is
its local sample count.

**Step 2 -- round heterogeneity score.** Flatten every participating
client's weight update into a single vector and compute the mean pairwise
Euclidean distance between clients, normalized by the mean vector norm (so
the score is roughly scale-invariant across training stages/model sizes):

```
flat_i          = flatten(w_i_t)
raw_disagreement = mean_{i<j} || flat_i - flat_j ||_2
h_t             = raw_disagreement / (mean_i ||flat_i||_2 + eps)
```

**Step 3 -- adaptive momentum.** Map `h_t` through a bounded logistic
(sigmoid) curve to a momentum coefficient:

```
beta_t = beta_min + (beta_max - beta_min) * sigmoid(sensitivity * h_t)
```

with `beta_min=0.1`, `beta_max=0.9`, `sensitivity=8.0` in this benchmark.

**Step 4 -- EMA update of the global model.**

```
global_ema_t = beta_t * global_ema_{t-1} + (1 - beta_t) * fresh_avg_t
```

(with `global_ema_1 = fresh_avg_1` on the first round, no history yet).

Pseudocode:

```
function AEMA_ROUND(client_states, client_n, prev_ema, beta_min, beta_max, k):
    fresh_avg <- weighted_average(client_states, client_n)
    h <- mean_pairwise_distance(client_states) / mean_norm(client_states)
    beta <- beta_min + (beta_max - beta_min) * sigmoid(k * h)
    if prev_ema is None:
        new_ema <- fresh_avg
    else:
        new_ema <- beta * prev_ema + (1 - beta) * fresh_avg
    return new_ema, h, beta
```

Unlike FedProx/SCAFFOLD, AEMA requires **no extra client computation and no
extra communication** -- clients run plain local SGD, exactly as in FedAvg.
All the adaptivity is server-side bookkeeping over already-available
client updates.

## 4. Experimental setup

- **Dataset**: **synthetic fallback** (`SyntheticImageDataset` in
  `data/fetch_data.py`), NOT real CIFAR-10. In this sandboxed execution
  environment, the official CIFAR-10 host (`www.cs.toronto.edu`) was reachable
  but rate-limited to roughly 40-65 KB/s, which would have required 45+
  minutes and multiple restarts to fetch the ~170MB archive reliably; per
  the project's documented fallback policy, the benchmark instead used the
  clearly-labeled synthetic dataset. See README "Dataset used" for the full
  explanation. **The numbers below are real outputs of a real run of this
  pipeline -- they are just not real-CIFAR-10 numbers.** The synthetic
  dataset uses 10 class-conditional Gaussian "mean images" (3x32x32) plus
  per-sample Gaussian noise, so it is a genuinely learnable-but-noisy
  10-way classification task, not a no-op.
- **Training subset size**: 8,000 images (synthetic), matching the CIFAR-10
  scale documented for this benchmark.
- **Test set**: 2,000 synthetic images, IID, shared across all four
  strategies, used to evaluate the global model every round.
- **Partition scheme**: Dirichlet label-skew partition, **alpha = 0.1**
  ("very non-IID"), across **N = 10** simulated clients (`src/partition.py`).
  Resulting non-IID score (0 = fully non-IID, 1 = perfectly IID): **0.4815**.
  Client sizes ranged from 78 to 1,920 samples, and most clients' label
  histograms were dominated by 2-4 of the 10 classes (see
  `results/benchmark_results.json` key `client_label_counts` for the full
  per-client breakdown) -- a realistic cross-silo-style skew.
- **Model**: `SmallCNN` -- 2 conv blocks (16, 32 channels) + 2 FC layers,
  **136,874** total parameters (`src/model.py`).
- **Local training**: 2 local epochs/round, batch size 32, SGD lr 0.03.
- **Communication rounds**: 20.
- **FedProx mu**: 0.1 (default).
- **AEMA hyperparameters**: beta_min=0.1, beta_max=0.9, sensitivity=8.0.
- **Seed**: 42 (single seed; see Limitations).
- **Hardware**: CPU only (Apple Silicon laptop), no GPU.

## 5. Results

All numbers below are read directly from `results/benchmark_results.json`,
produced by an actual `python -m src.benchmark --synthetic --clients 10
--alpha 0.1 --rounds 20 --local-epochs 2 --lr 0.03 --batch-size 32
--train-subset-size 8000 --seed 42` run.

| Aggregator | Final test accuracy | Best test accuracy | Final test loss | Wall-clock (s) |
|---|---|---|---|---|
| FedAvg | 0.1170 | 0.1265 | 2.4362 | 160.9 |
| FedProx | 0.1060 | 0.1415 | 2.4341 | 152.6 |
| SCAFFOLD | 0.1455 | 0.1945 | 2.7059 | 710.0 |
| AEMA (ours) | 0.1185 | 0.1185 | **2.3919** | 139.1 |

(10-class chance accuracy is 0.10; all methods are operating in a low
absolute-accuracy, high-relative-heterogeneity regime by design, per the
scaled-down experimental setup.)

**Convergence-curve description (real, from the actual run):**

- **FedAvg** and **FedProx** behave very similarly: test loss falls
  smoothly for the first ~8 rounds (to ~2.385-2.386), accuracy rises to a
  peak around round 4-8 (FedProx peaks earlier and higher, 0.1415 at round
  4, than FedAvg's 0.1265 at round 6), and then both **plateau and slowly
  degrade** for the remaining ~12 rounds -- loss creeps back up to
  ~2.434-2.436 and accuracy drifts down to ~0.106-0.117. This is the
  classic non-IID FedAvg failure mode: early rounds make real progress,
  then divergent per-client gradients start pulling the shared model in
  conflicting directions round over round, and the naive average can't
  filter that out.
- **SCAFFOLD** is dramatically **more volatile**: test loss oscillates
  wildly across the run, spiking as high as **5.5132** at round 13 (more
  than double every other method's worst round) before dropping back down;
  accuracy swings between 0.066 and 0.1945 round to round with no visible
  trend. SCAFFOLD does reach the single highest accuracy of any
  method/round in the whole benchmark (0.1945 at round 15) and the highest
  final-round accuracy (0.1455), but at the cost of by far the least
  stable trajectory and ~4.5-5x the wall-clock time of the other three
  methods (710s vs ~140-160s), from the extra control-variate bookkeeping.
  This instability is a real, reproducible property of this run, not
  cherry-picked -- it is consistent with SCAFFOLD's known sensitivity to
  small local-step counts and un-decayed learning rates, both of which
  apply in this deliberately fast, small-scale configuration.
- **AEMA** shows the most different shape of all four: it starts from the
  same round-1 point as everything else, but its accuracy climbs **more
  slowly** at first (falling behind FedAvg/FedProx for the first ~10
  rounds, even dipping to 0.057 at round 3) -- an expected consequence of
  its high early-round momentum (beta starts at 0.77, heavily damping the
  first few rounds' fresh averages). From there, however, its test loss
  decreases **almost perfectly monotonically** for all 20 rounds (2.565 ->
  2.3919, with a single tiny uptick at round 16), ending at the **lowest
  final loss of any method** (2.3919, versus 2.4362 FedAvg / 2.4341
  FedProx / 2.7059 SCAFFOLD), and its accuracy is still **climbing at
  round 20** (0.1185, its best round of the run) rather than having peaked
  and degraded like FedAvg/FedProx. AEMA's momentum coefficient beta fell
  from 0.77 (round 1) to 0.53 (round 20) as the measured client-update
  heterogeneity fell from 0.21 to 0.02 over the run -- exactly the intended
  adaptive behavior: heavy smoothing early (when updates disagreed most),
  loosening up as training stabilized.

## 6. Discussion

This run does **not** show AEMA winning on final or peak accuracy --
SCAFFOLD reaches a higher final accuracy (0.1455 vs 0.1185) and a much
higher peak (0.1945 vs 0.1185), and even plain FedAvg's early peak (0.1265)
is close to AEMA's final number. Reporting that plainly: on raw accuracy,
in this single-seed, 20-round, synthetic-data run, AEMA did not
out-perform the baselines.

Where AEMA did clearly help is **stability**: it is the only one of the
four methods whose test loss curve is (almost) monotonically decreasing
for the entire run, and it ends with the lowest test loss of any method by
a comfortable margin over FedAvg/FedProx and a very large margin over
SCAFFOLD. FedAvg and FedProx both peak early and then measurably degrade;
SCAFFOLD is high-variance round to round in a way that would make it hard
to know when to stop training or which round's checkpoint to trust in
practice. AEMA's accuracy is still trending upward, not degrading, at the
point the benchmark stops -- suggesting that with more rounds (this
benchmark is explicitly capped at 20 for CPU runtime reasons; see
Limitations) it might continue to close the gap, though we cannot claim
that without actually running it longer, which we have not done here.

The honest summary: AEMA's adaptive smoothing bought loss-curve stability
and monotonic convergence in exchange for slower early accuracy gains, at
zero extra client-side cost -- a real and measurable trade-off, not a
clean win. SCAFFOLD's theoretical drift-correction guarantees did not
translate into stable behavior in this specific small-scale, few-local-step
configuration; it would likely need a smaller/decaying learning rate or
more local steps to realize its expected benefits, which this benchmark's
reduced-scale setup does not give it. FedProx's proximal term made a small,
inconsistent difference relative to FedAvg (better early peak, worse final
accuracy) -- consistent with FedProx being a comparatively mild
regularizer whose effect is sensitive to the value of mu, which was not
tuned here.

## 7. Conclusion and limitations

This is a small-scale, single-seed, CPU-only benchmark intended as a
portfolio-quality research-engineering artifact, not a publication-grade
result. Key limitations:

- **Dataset**: this run used the synthetic fallback, not real CIFAR-10,
  because the CIFAR-10 host was reachable but too rate-limited in this
  sandbox to download in reasonable time (see Section 4). The pipeline
  (`data/fetch_data.py::get_cifar10`) supports real CIFAR-10 out of the box
  and will use it automatically whenever the download succeeds -- re-running
  `python -m src.benchmark` (without `--synthetic`) on a machine with normal
  network access will produce real-CIFAR-10 numbers using the exact same
  code path and hyperparameters.
- **Scale**: an 8,000-image training subset and 20 communication rounds,
  chosen so the full 4-strategy benchmark finishes in minutes rather than
  hours on a laptop CPU. Absolute accuracy numbers are not comparable to
  full-scale CIFAR-10 FL literature, and are further suppressed here by the
  10-class synthetic task's own difficulty.
- **Single seed**: all numbers come from one random seed (data partition +
  model init + local training). The differences described above --
  especially SCAFFOLD's volatility and AEMA's monotonicity -- are
  consistent with the mechanisms by construction, but a single seed cannot
  rule out that the specific magnitudes would shift with a different seed.
- **Single heterogeneity setting**: only alpha=0.1 was evaluated.
- **AEMA hyperparameters were chosen analytically, not tuned**: beta_min,
  beta_max, and sensitivity were set by reasoning about the observed
  heterogeneity-score range, not by grid search against held-out
  performance. Similarly, FedProx's mu and SCAFFOLD's learning-rate
  schedule were left at reasonable defaults rather than tuned -- a fully
  fair comparison would tune all four methods' hyperparameters with an
  equal search budget, which likely would have narrowed (or possibly
  reversed) some of the gaps reported above, particularly SCAFFOLD's.
