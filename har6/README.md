# HAR6: six-channel, four-architecture UCI-HAR benchmark

`har6/` is an additive, self-contained benchmark that answers a narrow
question honestly:

> On a six-channel window of UCI-HAR, with four compact architectures that fit
> in a microcontroller, does a small physics-informed head improve
> **SITTING vs STANDING** recognition — and does that improvement survive
> full-int8 quantization?

The existing nine-channel experiments in the repository root are untouched.
Everything here lives under `har6/` and writes only under `har6/results/`.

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

All four models share the same preprocessing, the same training recipe and a
hard ceiling of **30,000 parameters**.

| Model | Idea | Params (base) | Params (+stats) |
|---|---|---:|---:|
| `dws_cnn` | depthwise-separable CNN, cheap per-channel filtering | 11,908 | 12,676 |
| `res_se_cnn` | residual stack with squeeze-excitation, channel reweighting | 21,662 | 22,430 |
| `cnn_gru` | convolutional stem, four-step unrolled GRU | 24,454 | 25,222 |
| `dilated_tcn` | causal-style dilated convolutions, receptive field 129 | 25,222 | 25,990 |

The dilated TCN uses a custom `DilatedConv1D` layer that performs
`tf.nn.conv2d` on a `(batch, 1, time, channels)` view with
`dilations=(1, 1, d, 1)`. This is deliberate: Keras `Conv1D(dilation_rate=d)`
exports through `SPACE_TO_BATCH_ND` / `BATCH_TO_SPACE_ND` and hides the
dilation from `CONV_2D`, which defeats both the flatbuffer check and the
esp-nn int8 kernel path. The custom layer produces real `CONV_2D` ops with
`dilation_h = 1`, `dilation_w ∈ {1, 2, 4, 8, 16}` and no space-to-batch ops.

## Architecture stabilization follow-up (exploratory)

A separate stabilization experiment evaluated residual connections and a linear
bottleneck on the weaker DWS-CNN seeds. The measurements below are exploratory
single-seed results supplied for this follow-up; they are not part of the
committed four-architecture benchmark matrix above, and should not be treated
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
benchmark artifacts cover the eight committed baseline/improved models only.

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
   **In this run the check rejects the bias for all four architectures**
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
* **Seeds:** 42, 43, 44, 45, 46. Forty fits per variant-model-seed grid cell,
  eighty TFLite exports in total.

## Verification gates

`python -m har6.cli verify` walks every `.tflite` under `har6/results/` and
fails loudly on any of:

* a `CUSTOM` op, which the ESP32 kernel set cannot run;
* `SPACE_TO_BATCH_ND` / `BATCH_TO_SPACE_ND`, which indicate disguised dilation;
* for the TCN, any `CONV_2D` dilation on the height axis, a missing
  `{2,4,8,16}` time-axis dilation, or anything other than eight expanded
  convolutions;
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
# 1. Gate run: eight fits, three epochs, validation split, 16 exports
python -m har6.cli smoke --epochs 3

# 2. Validation-only class-weight sweep and bias fit (~30 min)
python -m har6.cli sweep --epochs 30

# 2b. Re-fit just the posture bias from the saved validation logits (seconds)
python -m har6.cli refit-bias

# 3. Full matrix: 2 variants x 4 models x 5 seeds, float32 + int8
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
| Dilated TCN (baseline) | 0.9288 ± 0.0091 | 0.8468 ± 0.0138 | 0.8316 | 0.8620 | 64.3 | 153.1 | 2.86M |
| DWS-CNN (baseline) | 0.9251 ± 0.0054 | 0.8386 ± 0.0070 | 0.8192 | 0.8580 | 31.3 | 55.0 | 311k |

1. **Int8 is essentially free.** Across all sixteen variant-model cells the
   mean absolute accuracy change from float32 to int8 is 0.0007 (0.07
   percentage points), with the largest single change at 0.0016. No
   architecture loses anything that matters to a quantized deployment.
2. **The plain CNN-GRU wins the posture problem.** It has the best accuracy
   and the best SITTING/STANDING macro F1, at 201k MACs — 14x fewer than the
   dilated TCN, which is both larger on the wire and worse here.
3. **The statistics branch does not work.** Against its own baseline it costs
   0.6-0.9 points of posture macro F1 on three of four architectures:
   DWS-CNN -0.0079 (p = 0.006, worse on 0/5 seeds), Dilated TCN -0.0087
   (p = 0.26), Res-SE-CNN -0.0062 (p = 0.28), CNN-GRU +0.0016 (p = 0.65).
   Only the largest model is neutral. The plausible reading is that
   per-window mean and standard deviation of the accelerometer encode
   subject-specific sensor placement and offsets, so on 21 training subjects
   they act as a shortcut that does not transfer to the nine test subjects.
4. **The class weight is neutral.** Validation selected 1.00, i.e. no
   reweighting. Up-weighting SITTING and STANDING together shifts them
   against the *other* classes, not against each other, which is not the
   boundary that is failing.
5. **A validation-fitted posture bias does not transfer.** A bias fitted and
   scored on the same four validation subjects looked worth +0.009 posture F1
   for the TCN; leave-one-subject-out scoring turned that into +0.006 mean
   with a -0.020 worst subject, and the gate rejects it for every
   architecture. On test, the single-fold version had flipped 176 standing
   windows into SITTING (baseline: 44).

The honest headline is therefore negative: **none of the three candidate
improvements reliably improves SITTING/STANDING recognition on six channels,
and the smallest model is measurably hurt by the statistics branch.** What the
benchmark does deliver is a verified, reproducible set of eighty int8 artifacts
with subject-disjoint evaluation, and a clear diagnosis: the remaining posture
errors are not a feature-engineering problem, they are a cross-subject
calibration problem. That points at per-subject normalisation or
subject-aware training, not at more per-window statistics.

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

## Install Python dependencies

From the repository root, create an isolated environment and install the
pinned dependencies used by the tests and HAR6 UART runner:

```bash
python -m venv .venv
. .venv/bin/activate  # Windows PowerShell: .venv\\Scripts\\Activate.ps1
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
  models.py    the four architectures and the dilated-conv layer
  train.py     seeding, class weights, cosine schedule, training loop
  export.py    float32/int8 conversion, prediction, host latency
  metrics.py   classification metrics, McNemar, bias fitting
  verify.py    flatbuffer, dilation, int8 and arena gates
  cli.py       smoke / sweep / run / aggregate / status / verify
  tests/       unit and artifact tests
  results/     committed metrics, manifests, plots and TFLite artifacts
```

Device results for the ESP32-S3 are captured separately from the same exported
artifacts; no host number is presented as a device number. The full device
tables, per-window latencies, plots and serial transcript are in
[`device_results/`](../device_results/README.md).

## On-device results

The eight seed-42 int8 artifacts (four architectures × `baseline` / `improved`)
were executed on an ESP32-S3 (240 MHz, ESP-IDF v6.1, `esp-tflite-micro` 1.4.4,
`esp-nn` 1.5.0) over a framed UART protocol. The device applies the frozen
training scaler, computes and quantizes the statistics branch where present,
runs `Invoke()` itself, and returns its six int8 logits; accuracy below is
computed from those device logits. Latency is `esp_timer` around `Invoke()`
only. Measured on the official 2,947-window test set.

| model | variant | device acc | host acc | device S/St F1 | host S/St F1 | agreement | mean ms | arena KiB |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| DWS-CNN | baseline | 0.9270 | 0.9274 | 0.8450 | 0.8445 | 0.9990 | 6.38 | 13.7 |
| Res-SE-CNN | baseline | 0.9315 | 0.9321 | 0.8487 | 0.8513 | 0.9986 | 11.58 | 29.5 |
| CNN-GRU | baseline | 0.9355 | 0.9369 | 0.8797 | 0.8832 | 0.9973 | 10.01 | 32.1 |
| Dilated TCN | baseline | 0.9410 | 0.9406 | 0.8665 | 0.8655 | 0.9990 | 22.00 | 36.6 |
| DWS-CNN | improved | 0.9318 | 0.9321 | 0.8328 | 0.8350 | 0.9969 | 6.51 | 13.8 |
| Res-SE-CNN | improved | 0.9311 | 0.9308 | 0.8398 | 0.8389 | 0.9997 | 11.73 | 29.7 |
| CNN-GRU | improved | 0.9444 | 0.9450 | 0.8870 | 0.8880 | 0.9993 | 10.34 | 32.2 |
| Dilated TCN | improved | 0.9226 | 0.9226 | 0.8351 | 0.8351 | 0.9993 | 22.20 | 36.8 |

The device reproduces the host int8 predictions to within 0.14 accuracy points
(worst agreement 0.9969, 32 mismatched windows out of 23,576 decisions). CNN-GRU
(improved, 0.9444) is the most accurate arm; the dilated TCN baseline is close
behind at 0.9410. The TCN's dilated convolutions are not accelerated by esp-nn,
so `tools/patch_tflm.py` rewrites each dilated 1-D conv as several unit-dilation
phases that do map onto the esp-nn kernel. That makes the TCN **~22 ms** per
window instead of ~1.005 s - roughly 45x faster, now about 2.2x CNN-GRU rather
than 95x - and the device logits are byte-identical to the pre-fix reference
kernel. The statistics branch still does not improve posture F1, so the host
conclusion is unchanged on-device. The task watchdog is disabled in the firmware
so its logging cannot perturb these latency measurements.

