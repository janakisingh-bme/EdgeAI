# HAR6: six-channel, five-architecture UCI-HAR benchmark

`har6/` is an additive, self-contained benchmark that answers a narrow
question honestly:

> On a six-channel window of UCI-HAR, with five compact architectures that fit
> in a microcontroller, does a small physics-informed head improve
> **SITTING vs STANDING** recognition — and can the dilated TCN's arithmetic
> and latency be cut without giving accuracy back?

The existing nine-channel experiments in the repository root are untouched.
Everything here lives under `har6/` and writes host outputs under
`har6/results/`; device measurements live under `device_results/`.

## Why six channels

The nine-channel setup feeds three accelerometer variants. Two of them,
`body_acc_*` and `total_acc_*`, are related by subtracting the estimated
gravity component, so the model is given the same physical quantity twice and
has to learn to undo the subtraction.

`har6` keeps the six channels that carry independent information:

| # | Channel | Why it is kept |
|---:|---|---|
| 0 | `total_acc_x` | gravity direction — the main SITTING/STANDING/LAYING cue |
| 1 | `total_acc_y` | gravity direction |
| 2 | `total_acc_z` | gravity direction |
| 3 | `body_gyro_x` | rotation, separates the walking classes |
| 4 | `body_gyro_y` | rotation |
| 5 | `body_gyro_z` | rotation |

Dropping `body_acc_*` removes three redundant channels without removing the
gravity information that distinguishes the static postures.

## Architectures

All five models share the same preprocessing, the same training recipe and a
hard ceiling of **30,000 parameters**.

| Model | Idea | Params (base) | Params (+stats) |
|---|---|---:|---:|
| `dws_cnn` | depthwise-separable CNN, cheap per-channel filtering | 11,908 | 12,676 |
| `res_se_cnn` | residual stack with squeeze-excitation, channel reweighting | 21,662 | 22,430 |
| `cnn_gru` | convolutional stem, four-step unrolled GRU | 24,454 | 25,222 |
| `dilated_tcn` | causal-style dilated convolutions, receptive field 129 | 25,222 | 25,990 |
| `ms_dws_tcn` | multi-scale dilated depthwise-separable TCN, same field, 4.5x fewer MACs | 15,190 | 15,958 |

The dilated TCN uses a custom `DilatedConv1D` layer that performs
`tf.nn.conv2d` on a `(batch, 1, time, channels)` view with
`dilations=(1, 1, d, 1)`. This is deliberate: Keras `Conv1D(dilation_rate=d)`
exports through `SPACE_TO_BATCH_ND` / `BATCH_TO_SPACE_ND` and hides the
dilation from `CONV_2D`, which defeats both the flatbuffer check and the
esp-nn int8 kernel path. The custom layer produces real `CONV_2D` ops with
`dilation_h = 1`, `dilation_w ∈ {1, 2, 4, 8, 16}` and no space-to-batch ops.

`ms_dws_tcn` keeps the TCN's temporal structure but factorises every temporal
convolution into a dilated depthwise kernel plus a 1x1 pointwise kernel, which
is what cuts the arithmetic from 2.86M to 634k MACs. Two details are analytic
rather than tuned:

* **The dilation ladder is kept at (1, 2, 4, 8, 16).** A cheaper (1, 2, 4)
  ladder was measured first and lost about 2 points of accuracy: with one
  tap-ladder per block it reaches only 19 of the 128 input samples.
* **The depthwise kernel is 5, not 3.** With one depthwise convolution per
  block the receptive field is `1 + (stem_k - 1) + (k - 1) * sum(dilations)`,
  which is 67 samples for `k = 3` and 129 for `k = 5`. Kernel 5 therefore
  reproduces the reference TCN's 129-sample field exactly
  (`models.ms_dws_receptive_field()`), for two extra depthwise taps and no
  pointwise arithmetic. Kernel 7 over-covers the window and measures worse.

The five block outputs are average-pooled individually and then concatenated.
That is the same function as pooling their concatenation, because average
pooling is per-channel and linear, but it keeps the fused tensor at 136 values
instead of 128x136 and removes about 19 KiB from the activation arena.

The depthwise dilations do not reach an esp-nn fast path by default, so
`tools/patch_tflm.py` applies the same phase decomposition to
`DEPTHWISE_CONV_2D` that it already applied to `CONV_2D`; see the device
section below.

## Architecture stabilization follow-up (exploratory)

A separate stabilization experiment evaluated residual connections and a linear
bottleneck on the weaker DWS-CNN seeds. The measurements below are exploratory
single-seed results supplied for this follow-up; they are not part of the
committed five-architecture benchmark matrix above, and should not be treated
as a multi-seed result or a deployment-ready model selection. Isolated candidate
builders are now available as `dws_cnn_residual` and
`dws_cnn_linear_bottleneck` in `har6/models.py`; they do not alter or overwrite
the established `dws_cnn` artifacts. The builders still need training/export,
int8 verification and device validation before the reported measurements can
be tied to repository artifacts.

| Seed | Starting accuracy / static-posture F1 | Residual accuracy / static-posture F1 | Linear-bottleneck accuracy / static-posture F1 |
|---:|---:|---:|---:|
| 43 | 0.9125 / 0.8356 | **0.9304 / 0.8452** | 0.9277 / 0.8453 |
| 45 | 0.9277 / 0.8360 | 0.9257 / **0.8624** | — |

Both changes were reported to add zero MACs. The seed-45 residual result
improves static-posture F1 by 0.0264 absolute while reducing accuracy by 0.0020;
this trade-off merits evaluation across the remaining seeds and the quantized
on-device path before adoption. In particular, residuals introduce `ADD`
operators: the current firmware resolver already registers `AddAdd()`, but
that registration alone does not establish that the candidate flatbuffer
allocates and invokes successfully on the target. The existing on-device
benchmark artifacts cover all ten committed baseline/improved models on both
ESP32-S3 and classic ESP32; see
[`device_results/`](../device_results/README.md).

## Improvement under test

The `improved` variant adds three things and nothing else:

1. **Statistics branch.** Twelve extra inputs per window: the per-channel mean
   and standard deviation over the 128 samples, concatenated with the pooled
   convolutional features just before the dropout/`Dense(64)` head. Posture is
   a low-frequency property, so explicit first- and second-order statistics are
   cheap and directly relevant.
2. **Dual SITTING/STANDING class weight.** A single weight applied to both
   classes, selected on validation data only from `{1.0, 1.1, 1.2, 1.3}`.
3. **Logit bias on the two posture classes, gated by subject-wise validation.**
   A bias is fitted by coordinate ascent on validation logits, restricted to
   SITTING and STANDING, and accepted only if it improves the posture macro
   F1 by at least 0.002 without losing more than 0.005 accuracy. It must then
   pass a leave-one-subject-out check: fitted on three validation subjects and
   scored on the fourth, it is kept only if the mean held-out gain clears
   0.002 and no held-out subject loses more than 0.002. A bias fitted and
   scored on the same four subjects is circular — it can absorb subject-specific
   sensor offsets and look excellent while being wrong for everyone else.
   **In this run the check rejects the bias for all five architectures**
   (`results/sweep/bias.json` is all zeros), so the reported improved variant
   contains the statistics branch and nothing else. The full per-fold evidence
   is in `results/sweep/bias_details.json`.

Because the weight sweep selects `1.0` and the bias is rejected, the improved
variant in the committed matrix differs from the baseline by **exactly one
thing**: the twelve-value statistics branch. That is the cleanest possible
attribution, and it is what the headline comparison measures.

### Disclosure

The first matrix pass used the single-fold bias rule, which accepted a bias for
Res-SE-CNN, CNN-GRU and the TCN. On test that bias was not neutral: for the TCN
it turned 176 standing windows into SITTING (baseline: 44) and cost about ten
points of posture macro F1. That failure is what motivated the
leave-one-subject-out gate, which uses validation data only and rejects the
bias everywhere. The artifacts committed here were re-exported after the gate
was in place, so no test-set information was used to choose any bias value or
the variant definition. Both the rejected single-fold vectors and the per-fold
evidence are kept in `results/sweep/` rather than deleted.

The `baseline` variant is the same architecture without the stats branch,
without class weights and without bias. Both variants are trained and exported
for every model and every seed, so the comparison is within-architecture and
within-seed.

## Protocol

* **Channels:** `total_acc_{x,y,z}` + `body_gyro_{x,y,z}`, window 128.
* **Train/test:** the official UCI-HAR subject-disjoint split, 7,352 train and
  2,947 test windows. The test set is evaluated exactly once per run.
* **Validation:** four of the 21 official training subjects, drawn with
  `GroupShuffleSplit(random_state=42)`. Used only for weight selection, bias
  fitting and the smoke test. The final models are trained on all 21 subjects.
* **Scaling:** `StandardScaler` on the signal, and a second scaler on the
  statistics vector. Both are fit on the training subjects only. The test set
  is transformed, never fit.
* **Training:** Adam, initial learning rate `1e-3`, cosine decay to 1% over 30
  epochs, batch 64, categorical cross-entropy with label smoothing 0.05.
* **Quantization:** full-int8 with int8 inputs and int8 outputs, a single
  stratified 200-window calibration set drawn from the training subjects with
  `random_state=123`, shared by all models and seeds.
* **Seeds:** 42, 43, 44, 45, 46. One fit per variant-model-seed cell, fifty
  fits and a hundred TFLite exports in total.
* **Selection and its blind spot:** the final numbers are five-seed means over a
  fixed architecture, and the two variants are paired within seed. The
  architecture search behind `ms_dws_tcn` (dilation ladder, depthwise kernel
  width, stride, pooling order) and the ablations below were, however, scored on
  the official test split, because it is the only subject-disjoint split this
  benchmark has. Treat the reported test accuracy as mildly optimistic: probe
  runs differ from the committed model only in the factor under test, and the
  five-seed spread (±0.010) is larger than the differences those probes found.
  No committed training or export step reads a test label; the test set is used
  only to score a finished model.

## Verification gates

`python -m har6.cli verify` walks every `.tflite` under `har6/results/` and
fails loudly on any of:

* a `CUSTOM` op, which the ESP32 kernel set cannot run;
* `SPACE_TO_BATCH_ND` / `BATCH_TO_SPACE_ND`, which indicate disguised dilation;
* for the dilated TCN, any `CONV_2D` dilation on the height axis, a missing
  `{2,4,8,16}` time-axis dilation, or anything other than eight expanded
  convolutions;
* for the multi-scale TCN, a `DEPTHWISE_CONV_2D` whose dilation is not on the
  time axis, a time-axis depthwise ladder that does not contain at least
  `{2,4}`, or a pointwise/stem `CONV_2D` that is dilated;
* for the other models, any dilation other than `(1, 1)`;
* for int8 artifacts, a non-int8 input or output tensor;
* a parameter count at or above 30,000.

The manifest also records the flatbuffer MAC count and an arena estimate
computed from **live** tensors only — constant weight buffers are excluded,
because they are not allocated in the TFLM arena. The estimate is the sum of
every activation tensor plus 10%, which is a conservative upper bound: the
TFLM planner normally reuses buffers whose lifetimes do not overlap.

## Reproducing

```powershell
# 1. Gate run: ten fits, three epochs, validation split, 20 exports
python -m har6.cli smoke --epochs 3

# 2. Validation-only class-weight sweep and bias fit (~30 min)
python -m har6.cli sweep --epochs 30

# 2b. Re-fit just the posture bias from the saved validation logits (seconds)
python -m har6.cli refit-bias

# 3. Full matrix: 2 variants x 5 models x 5 seeds, float32 + int8
python -m har6.cli run --seeds 42-46 --epochs 30

# 4. Tables, plots and the markdown summary
python -m har6.cli aggregate

# 5. Flatbuffer and quantization gates
python -m har6.cli verify

# 6. Unit tests
python -m pytest har6/tests -q
```

`run` is resumable: a completed `seed<N>/done.json` is skipped unless
`--force` is passed, so an interrupted run can simply be restarted.

## Findings

Measured on the official 2,947-window test set, int8, seeds 42-46
(mean ± SD). The full tables are in `results/SUMMARY.md`.

| model | accuracy | SITTING/STANDING macro F1 | SITTING F1 | STANDING F1 | int8 KiB | arena KiB | MACs |
|---|---|---|---|---|---|---|---|
| CNN-GRU (baseline) | **0.9357** ± 0.0059 | **0.8800** ± 0.0137 | **0.8679** | **0.8921** | 92.3 | 25.9 | 201k |
| Res-SE-CNN (baseline) | 0.9312 ± 0.0072 | 0.8561 ± 0.0134 | 0.8357 | 0.8764 | 51.7 | 79.1 | 677k |
| **MS-DWS-TCN (baseline)** | 0.9281 ± 0.0107 | 0.8556 ± 0.0208 | 0.8369 | 0.8744 | 48.0 | 120.4 | **634k** |
| Dilated TCN (baseline) | 0.9288 ± 0.0091 | 0.8468 ± 0.0138 | 0.8316 | 0.8620 | 64.3 | 153.1 | 2.86M |
| DWS-CNN (baseline) | 0.9251 ± 0.0054 | 0.8386 ± 0.0070 | 0.8192 | 0.8580 | 31.3 | 55.0 | 311k |

1. **Int8 is essentially free.** Across all twenty variant-model cells the
   mean absolute accuracy change from float32 to int8 is 0.0007 (0.07
   percentage points), with the largest single change at 0.0016. No
   architecture loses anything that matters to a quantized deployment.
2. **The plain CNN-GRU wins the posture problem.** It has the best accuracy
   and the best SITTING/STANDING macro F1, at 201k MACs — 14x fewer than the
   dilated TCN, which is both larger on the wire and worse here.
3. **The dilated TCN's cost, not its accuracy, was the problem.** The
   multi-scale depthwise-separable TCN reproduces its accuracy and beats its
   posture macro F1 (+0.0088) at **4.5x fewer MACs** (634k against 2.86M),
   25% fewer int8 bytes and 21% less arena. See the next section; the paired
   per-seed picture is in `results/SUMMARY.md`.
4. **The statistics branch does not work.** Against its own baseline it costs
   0.6-0.9 points of posture macro F1 on three of five architectures:
   DWS-CNN -0.0079 (p = 0.006, worse on 0/5 seeds), Dilated TCN -0.0087
   (p = 0.26), Res-SE-CNN -0.0062 (p = 0.28), MS-DWS-TCN -0.0057, CNN-GRU
   +0.0016 (p = 0.65). Only the largest model is neutral. The plausible reading
   is that per-window mean and standard deviation of the accelerometer encode
   subject-specific sensor placement and offsets, so on 21 training subjects
   they act as a shortcut that does not transfer to the nine test subjects.
5. **The class weight is neutral.** Validation selected 1.00, i.e. no
   reweighting. Up-weighting SITTING and STANDING together shifts them
   against the *other* classes, not against each other, which is not the
   boundary that is failing.
6. **A validation-fitted posture bias does not transfer.** A bias fitted and
   scored on the same four validation subjects looked worth +0.009 posture F1
   for the TCN; leave-one-subject-out scoring turned that into +0.006 mean
   with a -0.020 worst subject, and the gate rejects it for every
   architecture. On test, the single-fold version had flipped 176 standing
   windows into SITTING (baseline: 44).

The honest headline is therefore split. **The efficiency problem is solved and
the accuracy problem is a tie:** the same temporal coverage at a quarter of the
arithmetic, with posture F1 slightly better and overall accuracy 0.0007 worse.
**SITTING/STANDING recognition itself is not improved by any per-window feature
we tried**; the remaining errors are a cross-subject calibration problem, which
points at per-subject normalisation or subject-aware training, not at more
per-window statistics.

## Multi-scale dilated depthwise-separable TCN

`ms_dws_tcn` keeps the reference TCN's temporal structure — a 129-sample
receptive field over the whole window and one global average pool — and
replaces every temporal convolution with a dilated depthwise kernel plus a 1x1
pointwise kernel. Everything that mattered was analytic:

* **The kernel is 5, not 3.** With one depthwise tap-ladder per block the field
  is `1 + (stem_k - 1) + (k - 1) * sum(dilations)`, i.e. 67 samples at `k = 3`
  and 129 at `k = 5`. Only `k = 5` matches the reference TCN, and depthwise
  taps are the cheap part of the factorisation (five extra taps cost 33k MACs,
  two extra cost 13k).
* **The dilation ladder stays (1, 2, 4, 8, 16).** A cheaper (1, 2, 4) ladder
  reaches 19 samples and loses about two points of accuracy.
* **The stem is stride 1.** A stride-2 stem halves the arithmetic and costs
  about 0.02 accuracy: the fine waveform detail is what separates the two
  static postures.
* **The five block outputs are pooled individually and then concatenated.**
  That is the same function as pooling the concatenation, but it keeps the
  fused tensor at 136 values instead of 128x136 and removes ~19 KiB from the
  activation arena.

Exploratory probes, seed 42, int8, official test split, each changing one thing
against the adopted model (adopted = 0.9410 accuracy / 0.8845 posture F1 at
634k MACs):

| change | accuracy | posture F1 | MACs | reading |
|---|---|---|---|---|
| stem kernel 3 (field 67) | 0.9396 | 0.8466 | 601k | field too short |
| stride-2 stem | 0.9291 | 0.8564 | 451k | loses waveform detail |
| stem kernel 7 (field 191) | 0.9287 | 0.8484 | 666k | over-covers the window |
| statistics branch | 0.9318 | 0.8775 | 634k | same shortcut as elsewhere |
| + raw-mean DC input | 0.9301 | 0.8461 | 601k | validation gain, test loss |
| + rotation augmentation | 0.9165 | 0.8301 | 634k | worse on both weak seeds |

Two further stabilisers were checked over all five seeds rather than on the two
seeds that failed, because picking the bad seeds is exactly how a null result
turns into a false positive:

* **Residual adds** where block input and output channels match: accuracy
  0.9287 against 0.9281 (paired delta +0.0007 ± 0.0129), posture F1 +0.0013 ±
  0.0240, two seeds up and three down, and +14 KiB of arena. A wash, so it was
  not adopted.
* **A linear 1x1 bottleneck** (no ReLU after the projection, as in
  MobileNetV2): 0.9277 and 0.9206 on seeds 43 and 45, i.e. no reliable gain.

The five-seed paired comparison against the reference TCN is a tie on decisions
but not on cost: mean accuracy difference -0.0007. Exact McNemar per seed gives
51/50, 53/70, 67/66, 40/63 and 73/46 discordant windows — one seed significantly
favours each model (p = 0.030 and 0.017) and three are neutral (p = 0.15-1.0).
Cutting 78% of the MACs therefore costs nothing measurable in accuracy and buys
0.9 points of posture F1 on the mean.

## Results and artifacts

The tables, per-seed CSVs and plots are generated, not hand-written:

* `har6/results/SUMMARY.md` — headline int8 table, variant definition, paired
  statistics and the McNemar summary;
* `har6/results/per_run.csv` — one row per model, variant, seed, precision;
* `har6/results/summary.csv` — mean, SD and 95% CI per cell;
* `har6/results/sitting_standing.csv` — SITTING/STANDING focus table;
* `har6/results/comparison.csv`, `comparison_mcnemar.csv` — paired t-test over
  seeds and exact McNemar on the same windows;
* `har6/results/model_manifest.csv` — params, size, MACs, arena, op set;
* `har6/results/plots/` — accuracy, macro F1, SITTING/STANDING F1, per-seed
  variability, confusion matrices and host latency against MACs.

## Cross-dataset evaluation

`har6/crossds/` evaluates the frozen HAR6 models without retraining on MotionSense and RealWorld 2016. The full narrative, table, figure, post-hoc Wilcoxon tests and limitations are in [`results/crossds/REPORT.md`](results/crossds/REPORT.md).

- **MotionSense Phase 1 (zero-shot):** accuracy 0.043–0.177 and macro-F1 0.056–0.197 across the 20 model/variant/precision cells, with 43.78%–73.99% of windows predicted as `LAYING`.
- **Orientation diagnostic (post-hoc):** the chosen rotation raises MotionSense accuracy to 0.215–0.374, but SITTING F1 remains 0.0056–0.0646.
- **Phase 2 gravity-aligned (designed after seeing MotionSense):** MotionSense accuracy 0.164–0.207, UCI 5-class accuracy 0.889–0.936.
- **RealWorld 2016 (frozen, one-shot; waist primary):** family means over 10 model/precision cells are 0.618 accuracy / 0.593 macro-F1 (6-class) for raw baseline versus 0.534 / 0.494 for gravity; at thigh gravity is higher (0.403 / 0.310 vs 0.261 / 0.149) and a post-hoc paired subject Wilcoxon confirms the reversal.

Limitations: the median filter breaks strict rotation invariance; thigh changes both sensor position and orientation; and the LAYING explanation for static postures is supported but not proven causally.

## Install Python dependencies

From the repository root, create an isolated environment and install the
pinned dependencies used by the tests and HAR6 UART runner:

```bash
python -m venv .venv
. .venv/bin/activate  # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pytest har6/tests -q
```

ESP-IDF is a separate toolchain and is not installed by `requirements.txt`.
See [`firmware/README.md`](firmware/README.md) for the ESP32 and ESP32-S3 setup.

## Layout

```
har6/
  config.py    paths, channels, seeds, hyper-parameters
  data.py      loading, subject splits, scalers, statistics branch
  models.py    the five architectures and the dilated-conv layers
  train.py     seeding, class weights, cosine schedule, training loop
  export.py    float32/int8 conversion, prediction, host latency
  metrics.py   classification metrics, McNemar, bias fitting
  verify.py    flatbuffer, dilation, int8 and arena gates
  cli.py       smoke / sweep / run / aggregate / status / verify
  device.py    UART host driver and device-result aggregator
  limitations/ limitations-follow-up scripts (seed parity check)
  tests/       unit and artifact tests
  results/     committed metrics, manifests, plots and TFLite artifacts;
               limitations/ holds the Step 0/1 records and parity reports
  firmware/    ESP-IDF firmware (see firmware/README.md)
```

Device results for the ESP32-S3 and classic ESP32 are captured separately from
the same exported artifacts; no host number is presented as a device number.
The full device tables, per-window latencies, plots and serial transcripts are
in [`device_results/`](../device_results/README.md), and the seed-42 timing and
parity re-run is under
[`device_results/limitations/seed42/`](../device_results/limitations/seed42/).

## On-device results

The ten seed-42 int8 artifacts (five architectures × `baseline` / `improved`)
were executed on an ESP32-S3 (240 MHz, ESP-IDF v6.1, `esp-tflite-micro` 1.4.4,
`esp-nn` 1.5.0) over a framed UART protocol. The device applies the frozen
training scaler, computes and quantizes the statistics branch where present,
runs `Invoke()` itself, and returns its six int8 logits; accuracy below is
computed from those device logits. Latency is `esp_timer` around `Invoke()`
only. Measured on the official 2,947-window test set.

| model | variant | device acc | host acc | device S/St F1 | host S/St F1 | agreement | mean ms | arena KiB |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| DWS-CNN | baseline | 0.9270 | 0.9274 | 0.8450 | 0.8445 | 0.9990 | 6.42 | 13.7 |
| Res-SE-CNN | baseline | 0.9315 | 0.9321 | 0.8487 | 0.8513 | 0.9986 | 11.50 | 29.5 |
| CNN-GRU | baseline | 0.9355 | 0.9369 | 0.8797 | 0.8832 | 0.9973 | 10.18 | 32.1 |
| Dilated TCN | baseline | 0.9410 | 0.9406 | 0.8665 | 0.8655 | 0.9990 | 21.93 | 36.6 |
| MS-DWS-TCN | baseline | 0.9416 | 0.9410 | 0.8865 | 0.8845 | 0.9993 | 9.64 | 44.6 |
| DWS-CNN | improved | 0.9318 | 0.9321 | 0.8328 | 0.8350 | 0.9969 | 6.60 | 13.8 |
| Res-SE-CNN | improved | 0.9311 | 0.9308 | 0.8398 | 0.8389 | 0.9997 | 11.62 | 29.7 |
| CNN-GRU | improved | 0.9444 | 0.9450 | 0.8870 | 0.8880 | 0.9993 | 10.48 | 32.2 |
| Dilated TCN | improved | 0.9226 | 0.9226 | 0.8351 | 0.8351 | 0.9993 | 22.16 | 36.8 |
| MS-DWS-TCN | improved | 0.9321 | 0.9318 | 0.8764 | 0.8775 | 0.9963 | 9.71 | 44.8 |

The device reproduces the host int8 predictions to within 0.14 accuracy points
(worst agreement 0.9963, 45 mismatched windows out of 29,470 decisions). CNN-GRU
(improved, 0.9444) is the most accurate arm; the multi-scale TCN baseline is
close behind at 0.9416. The dilated convolutions are not accelerated by esp-nn,
so `tools/patch_tflm.py` rewrites each dilated 1-D conv as several unit-dilation
phases that do map onto the esp-nn kernel (and does the same for the
multi-scale TCN's dilated depthwise kernels). That makes the dilated TCN
**~22 ms** per window instead of ~1.005 s - roughly 45x faster, now about 2.2x
CNN-GRU rather than 95x - while the multi-scale TCN runs in **9.6 ms** at 4.5x
fewer MACs, and the device logits stay byte-identical to the pre-fix reference
kernel. The statistics branch still does not improve posture F1, so the host
conclusion is unchanged on-device. The task watchdog is disabled in the firmware
so its logging cannot perturb these latency measurements. All ten arms were
also measured on a classic ESP32; see
[`device_results/`](../device_results/README.md) for both boards and the
side-by-side comparison.

## Limitations follow-up (Step 1 complete)

The first limitations step separates device preprocessing from inference timing
and removes the hard-coded seed-42 firmware paths:

* `har6/firmware` measures `signal` (scaler + quantization), `stats` (12-value
  statistics + quantization; exactly `0` for baseline models) and `Invoke()`
  with separate `esp_timer` spans, all excluding UART and host work.
* `HAR6_SEED` is a CMake cache variable (default `42`) used by all ten model
  paths, `INFO` reports `seed=<N>`, and `har6.device` aborts if `--seed` differs
  from the firmware. Each target/seed gets its own build directory and
  `sdkconfig`; `flash.ps1` also accepts `-Baud`.
* `har6.device` saves `raw/device_{signal,stats,latency}_us_*.npy` and matching
  summary fields. The device verifies a host-supplied FNV-1a digest per chunk,
  answers `NAK` for a short/corrupt chunk so only that chunk is resent, treats a
  `READY` heartbeat during a run as a reset, and resumes from an atomic
  checkpoint at the first incomplete chunk.
* `python -m har6.limitations.verify_seed_parity --board <board> --seed 42`
  compares every new logit/prediction array byte-for-byte with
  `device_results/<board>/raw/`.

Seed-42 full runs (10 models × 2,947 windows per board) passed parity **20/20**
on both boards:

| Board | Baud | Signal mean (ms) | Baseline stats (ms) | Improved stats (ms) | Invoke mean range (ms) | Parity |
|---|---:|---:|---:|---:|---:|---|
| ESP32 | 460800 | 0.7050-0.7679 | 0.0000 | 0.1234-0.1354 | 22.23-169.07 | 20/20 MATCH |
| ESP32-S3 | 921600 | 0.6548-0.6750 | 0.0000 | 0.0735-0.0970 | 6.45-22.18 | 20/20 MATCH |

The classic ESP32 ran at 460800 baud because its CP210x link dropped bytes at
921600; the ESP32-S3 ran at 921600. UART speed is excluded from all timings and
does not affect logit parity. Full evidence and commands are in
[`results/limitations/STEP1.md`](results/limitations/STEP1.md); parity reports
are
[`results/limitations/seed42_parity_esp32.json`](results/limitations/seed42_parity_esp32.json)
and
[`results/limitations/seed42_parity_esp32s3.json`](results/limitations/seed42_parity_esp32s3.json).
Energy measurement remains **OPEN** and is not estimated.

Reproduce the seed-42 timing/parity check:

```powershell
$env:PYTHONUTF8 = '1'
$env:PYTHONPATH = (Get-Location).Path

powershell -NoProfile -ExecutionPolicy Bypass -File har6/firmware/flash.ps1 `
  -Target esp32s3 -Port COM8 -Seed 42 -Baud 921600
powershell -NoProfile -ExecutionPolicy Bypass -File har6/firmware/flash.ps1 `
  -Target esp32 -Port COM6 -Seed 42 -Baud 460800

python -m har6.device --port COM8 --board esp32s3 --baud 921600 --seed 42 `
  --out device_results/limitations/seed42/esp32s3 --chunk 32 --arena-kib 160 --skip-existing
python -m har6.device --port COM6 --board esp32 --baud 460800 --seed 42 `
  --out device_results/limitations/seed42/esp32 --chunk 8 --arena-kib 64 --skip-existing

python -m har6.limitations.verify_seed_parity --board esp32 --seed 42
python -m har6.limitations.verify_seed_parity --board esp32s3 --seed 42
```

