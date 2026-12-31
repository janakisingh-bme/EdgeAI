# TinyML UCI-HAR Activity Recognition

This project compares compact 1D CNN and CNN-GRU architectures on the 9-axis
inertial-signal version of the UCI Human Activity Recognition (UCI-HAR) dataset.
Each architecture has float32 and fully integer-quantized int8 TensorFlow Lite
exports, with particular attention to distinguishing **SITTING** from
**STANDING** and model size for TinyML deployment.

A separate, self-contained six-channel benchmark lives in **[`har6/`](har6/README.md)**.
It compares five architectures (depthwise-separable CNN, Res-SE-CNN, CNN-GRU, a
dilated TCN and a multi-scale dilated depthwise-separable TCN) over five seeds
with verified int8 exports. The best SITTING/STANDING macro F1 comes from the
plain CNN-GRU baseline (0.880 ± 0.014, 93.6% accuracy, 92 KiB int8). The
multi-scale TCN matches the dilated TCN's accuracy (0.9281 vs 0.9288) and beats
its posture F1 (0.8556 vs 0.8468) at 4.5x fewer MACs (634k vs 2.86M); on the
ESP32-S3 it runs in 9.6 ms instead of 22 ms. The headline table is in
[`har6/results/SUMMARY.md`](har6/results/SUMMARY.md).
The ten seed-42 int8 models were also executed on an ESP32-S3; device accuracy
matches the host int8 reference to within 0.14 points. A build-time TFLM patch
decomposes dilated convolutions into esp-nn-accelerated unit-dilation phases,
bringing the dilated TCN from ~1.005 s to ~22 ms per window without changing a
single device logit and applying the same treatment to the multi-scale TCN's
dilated depthwise kernels. All ten arms were also measured on a classic ESP32:
the int8 logits are byte-identical to the ESP32-S3's on all 29,470 windows, at
3.4-7.7x the latency. Those measured device results are in
[`device_results/`](device_results/README.md).

A follow-up limitations study adds separate per-window `signal` and `stats`
timings alongside `Invoke()`, and makes the firmware seed-parameterized
(`HAR6_SEED`). Rebuilding seed 42 on both boards reproduced every device logit
and prediction byte-for-byte; the extra preprocessing takes about 0.65-0.77 ms
for signal scaling/quantization and 0.07-0.14 ms for the improved models'
statistics branch. The Step 1 evidence is in
[`har6/results/limitations/STEP1.md`](har6/results/limitations/STEP1.md) and
the new device output is in
[`device_results/limitations/seed42/`](device_results/limitations/seed42/).

## Cross-dataset evaluation

The six-channel HAR6 benchmark was also evaluated without retraining on
MotionSense and RealWorld 2016. The frozen zero-shot results, post-hoc
orientation and gravity analyses, paired subject-level tests, and limitations
are in [`har6/results/crossds/REPORT.md`](har6/results/crossds/REPORT.md).
Headline: on RealWorld waist (primary), raw-channel models reached 0.618
6-class accuracy / 0.593 macro-F1 versus 0.534 / 0.494 for gravity models; at
thigh gravity outperformed raw (0.403 / 0.310 vs 0.261 / 0.149).

## Dataset and input

The training script expects the extracted UCI-HAR dataset at
`UCI HAR Dataset/`, with the official `train/` and `test/` directories and
their `Inertial Signals/` subdirectories. Each example is a window of 128
time steps with 9 channels:

1. `body_acc_x`
2. `body_acc_y`
3. `body_acc_z`

4. `body_gyro_x`
5. `body_gyro_y`
6. `body_gyro_z`
7. `total_acc_x`
8. `total_acc_y`
9. `total_acc_z`

The model input shape is `(128, 9)`. Labels are converted from the dataset's
1-based activity IDs to zero-based IDs and one-hot encoded for categorical
cross-entropy. The class order used by training, reports, and confusion
matrices is:

| ID | Activity |
|---:|---|
| 0 | WALKING |
| 1 | WALKING_UPSTAIRS |
| 2 | WALKING_DOWNSTAIRS |
| 3 | SITTING |
| 4 | STANDING |
| 5 | LAYING |

Each sensor channel is standardized independently with `StandardScaler`.
For subject-held-out validation, `GroupShuffleSplit` reserves 20% of the
training windows by subject (`random_state=42`); the scaler is fitted on the
training fold and applied to the validation fold. For the final model, the
scaler is fitted on all official training windows and then applied to the
official test windows. The official test set contains 2,947 windows.

## Model architecture

The implementation is in [`laying_target_experiment.py`](./laying_target_experiment.py),
in `build_model()`.

1. **Convolution and channel attention:** `Conv1D(32, kernel_size=5,
   padding="same", use_bias=False)`, batch normalization, ReLU, then a
   squeeze-and-excitation (SE) block with reduction ratio 4 and max pooling
   by 2.
2. **Residual feature block:** A projection shortcut made with a 1x1 Conv1D
   and batch normalization is added to a path containing two
   `SeparableConv1D(64, kernel_size=3, padding="same", use_bias=False)`
   layers. The separable convolutions use batch normalization; the first is
   followed by ReLU. The residual path has an SE block with reduction ratio 8,
   and the summed output is passed through ReLU.
3. **Feature aggregation:** Global average pooling and global max pooling
   outputs are concatenated. Average pooling retains persistent signal
   characteristics such as gravity tilt; max pooling captures strong
   transient motion responses.
4. **Classifier:** Dropout (0.4), Dense(64, ReLU), and Dense(6, softmax).

The built model has **21,110 total parameters**, below the 25,000-parameter
limit. `build_model()` checks this limit when it constructs the network.

## Training

The script uses a fixed random seed of 42, batch size 64, and a maximum of
30 epochs. It compiles the model with:

- Adam, learning rate `1e-3`
- Categorical cross-entropy, label smoothing `0.05`
- Accuracy metric

Both training runs use `ReduceLROnPlateau(factor=0.5, patience=5)` and
`EarlyStopping(patience=12, restore_best_weights=True)`. The subject-held-out
run monitors `val_loss`; the final fit on all official training windows
monitors training `loss`. Validation and official test data remain separate:
the official test set is used for final reporting, not model selection.

## TensorFlow Lite conversion

The final model is exported as float32 and as a fully integer-quantized int8
TensorFlow Lite model. The int8 converter:

- Uses the first 200 (or fewer, if unavailable) standardized training windows
  as representative calibration data.
- Restricts supported operations to `TFLITE_BUILTINS_INT8`.
- Requests int8 model inputs and outputs.
- Checks the resulting input and output types before completing evaluation.

The generated upgraded int8 model was verified to accept int8 input with shape
`(1, 128, 9)` and produce int8 output with shape `(1, 6)`. Evaluation applies
the interpreter's input scale and zero point before inference.

## Results

The table compares all four architectures on the official UCI-HAR test set
(2,947 windows, six classes). Metrics are accuracy and macro F1; model sizes
are the exported `.tflite` file sizes in KiB.

| Architecture | Float32 accuracy | Float32 macro F1 | Float32 size | Int8 accuracy | Int8 macro F1 | Int8 size | Int8 size change |
|---|---:|---:|---:|---:|---:|---:|---:|
| Legacy 1D CNN | 0.93* | 0.93* | 69.0 KiB | 0.93* | 0.94* | 26.2 KiB | -62.0% |
| [Upgraded residual-SE 1D CNN](./laying_target_experiment.py) | 0.9467 | 0.9469 | 95.4 KiB | 0.9444 | 0.9445 | 49.5 KiB | -48.1% |
| [Pure depthwise-separable CNN](./depthwise_separable_experiment.py) | 0.9311 | 0.9321 | 55.5 KiB | 0.9325 | 0.9333 | 30.8 KiB | -44.5% |
| [CNN-GRU (4-step)](./cnn_gru_experiment.py) | 0.9460 | 0.9459 | 116.2 KiB | 0.9399 | 0.9397 | 91.3 KiB | -21.4% |

Negative size change means the int8 export is smaller than its float32
counterpart. The legacy baseline scores are rounded to two decimals in its
saved classification reports (*); the newer runs report exact accuracy and
macro F1. The legacy baseline is retained from its original run, so treat it
as contextual rather than a fully controlled ablation. The upgraded,
depthwise-separable, and CNN-GRU experiments share the same data split,
preprocessing, seed, optimizer, loss, batch size, epoch limit, and callbacks.

The upgraded residual-SE model's exact test scores are 0.9467/0.9469
(float32 accuracy/macro F1) and 0.9444/0.9445 (int8). Its int8 export is 49.5
KiB versus 95.4 KiB for float32. All results are empirical and may vary across
TensorFlow versions, hardware, and dataset changes.

## SITTING weighting and seed robustness

The original comparison above uses seed 42. To check seed sensitivity and
reduce SITTING-to-STANDING errors, [`sitting_bias_experiment.py`](./sitting_bias_experiment.py)
trains the upgraded and depthwise-separable models with seeds 42, 43, and 44.
It tests SITTING sample-loss weights of 1.0, 1.1, 1.2, and 1.3 on the fixed
subject-held-out validation split. The selected weight is shared by both
architectures and is chosen only from validation: mean SITTING F1 must improve
and mean macro F1 may not fall by more than 0.005. The official test set is
used only for the final measurements below. Means and sample standard
deviations are reported over the three seeds.

The validation sweep selected a SITTING weight of **1.1**. On validation, this
raised mean SITTING F1 from 0.9454 to 0.9569 and mean macro F1 from 0.9756 to
0.9786. The test-set averages show smaller but consistent SITTING F1 gains:

| Architecture | SITTING weight | Float32 accuracy | Float32 macro F1 | Float32 SITTING F1 | Int8 accuracy | Int8 macro F1 | Int8 SITTING F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Upgraded residual-SE CNN | 1.0 | 0.9425 ± 0.0058 | 0.9425 ± 0.0060 | 0.8609 ± 0.0056 | 0.9404 ± 0.0060 | 0.9404 ± 0.0061 | 0.8511 ± 0.0039 |
| Upgraded residual-SE CNN | 1.1 | 0.9454 ± 0.0090 | 0.9453 ± 0.0093 | 0.8717 ± 0.0101 | 0.9437 ± 0.0094 | 0.9436 ± 0.0096 | 0.8653 ± 0.0036 |
| Depthwise-separable CNN | 1.0 | 0.9313 ± 0.0004 | 0.9320 ± 0.0004 | 0.8248 ± 0.0036 | 0.9302 ± 0.0020 | 0.9308 ± 0.0022 | 0.8202 ± 0.0058 |
| Depthwise-separable CNN | 1.1 | 0.9332 ± 0.0045 | 0.9337 ± 0.0047 | 0.8306 ± 0.0034 | 0.9317 ± 0.0070 | 0.9321 ± 0.0070 | 0.8273 ± 0.0093 |

Weighting 1.1 improved mean SITTING F1 for both models, but the gains are
modest and the upgraded model varies more across seeds than the depthwise
model. The original seed-42 comparison remains unchanged. Per-seed metrics,
validation results, and the selected weight are saved in
`final_results/sitting_bias_experiment/`.

Run the robustness and weighting experiments with:

```powershell
python sitting_bias_experiment.py
```

### Real-device speed and RAM

Real-device latency and peak RAM for the **nine-channel** models have not yet
been measured. The six-channel `har6` models were measured on both an ESP32-S3
and a classic ESP32, including a seed-42 rerun with separate `signal`, `stats`
and `Invoke()` timings; see [`device_results/`](device_results/README.md) and
[`device_results/limitations/seed42/`](device_results/limitations/seed42/).
Host timings are not a valid substitute for device measurements, so the
nine-channel numbers remain deferred until those models are deployed.

## Full classification reports and confusion matrices

The following tables reproduce the four saved official-test classification
reports. Per-class scores are rounded to two decimals, as in the report files.
Each confusion matrix contains counts, with true activities as rows and
predicted activities as columns. Row/column order is the class order listed
above.

### Baseline float32

Source: `final_results/float32_classification_report.txt`.

| Activity | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| WALKING | 0.99 | 1.00 | 0.99 | 496 |
| WALKING_UPSTAIRS | 0.98 | 0.95 | 0.97 | 471 |
| WALKING_DOWNSTAIRS | 0.95 | 1.00 | 0.97 | 420 |
| SITTING | 0.81 | 0.83 | 0.82 | 491 |
| STANDING | 0.86 | 0.82 | 0.84 | 532 |
| LAYING | 0.99 | 1.00 | 1.00 | 537 |
| Macro average | 0.93 | 0.93 | 0.93 | 2,947 |
| Weighted average | 0.93 | 0.93 | 0.93 | 2,947 |

Accuracy: **0.93** (2,947 samples).

| True \ Predicted | WALKING | UPSTAIRS | DOWNSTAIRS | SITTING | STANDING | LAYING |
|---|---:|---:|---:|---:|---:|---:|
| WALKING | 494 | 1 | 1 | 0 | 0 | 0 |
| WALKING_UPSTAIRS | 4 | 446 | 21 | 0 | 0 | 0 |
| WALKING_DOWNSTAIRS | 0 | 0 | 420 | 0 | 0 | 0 |
| SITTING | 0 | 5 | 0 | 408 | 73 | 5 |
| STANDING | 0 | 1 | 0 | 94 | 437 | 0 |
| LAYING | 0 | 0 | 0 | 0 | 0 | 537 |

### Upgraded float32

Source: `final_results/upgraded_float32_classification_report.txt`.

| Activity | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| WALKING | 1.00 | 0.99 | 0.99 | 496 |
| WALKING_UPSTAIRS | 0.99 | 0.95 | 0.97 | 471 |
| WALKING_DOWNSTAIRS | 0.94 | 1.00 | 0.97 | 420 |
| SITTING | 0.92 | 0.81 | 0.86 | 491 |
| STANDING | 0.86 | 0.93 | 0.89 | 532 |
| LAYING | 0.99 | 1.00 | 1.00 | 537 |
| Macro average | 0.95 | 0.95 | 0.95 | 2,947 |
| Weighted average | 0.95 | 0.95 | 0.95 | 2,947 |

Accuracy: **0.95** (2,947 samples; exact accuracy 0.9467).

| True \ Predicted | WALKING | UPSTAIRS | DOWNSTAIRS | SITTING | STANDING | LAYING |
|---|---:|---:|---:|---:|---:|---:|
| WALKING | 491 | 2 | 3 | 0 | 0 | 0 |
| WALKING_UPSTAIRS | 0 | 447 | 24 | 0 | 0 | 0 |
| WALKING_DOWNSTAIRS | 0 | 0 | 420 | 0 | 0 | 0 |
| SITTING | 0 | 4 | 0 | 400 | 83 | 4 |
| STANDING | 1 | 0 | 0 | 36 | 495 | 0 |
| LAYING | 0 | 0 | 0 | 0 | 0 | 537 |

### Baseline int8

Source: `final_results/int8_classification_report.txt`.

| Activity | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| WALKING | 0.99 | 1.00 | 0.99 | 496 |
| WALKING_UPSTAIRS | 0.98 | 0.94 | 0.96 | 471 |
| WALKING_DOWNSTAIRS | 0.95 | 1.00 | 0.98 | 420 |
| SITTING | 0.83 | 0.84 | 0.83 | 491 |
| STANDING | 0.86 | 0.84 | 0.85 | 532 |
| LAYING | 0.99 | 1.00 | 1.00 | 537 |
| Macro average | 0.94 | 0.94 | 0.94 | 2,947 |
| Weighted average | 0.93 | 0.93 | 0.93 | 2,947 |

Accuracy: **0.93** (2,947 samples).

| True \ Predicted | WALKING | UPSTAIRS | DOWNSTAIRS | SITTING | STANDING | LAYING |
|---|---:|---:|---:|---:|---:|---:|
| WALKING | 494 | 1 | 1 | 0 | 0 | 0 |
| WALKING_UPSTAIRS | 5 | 445 | 20 | 1 | 0 | 0 |
| WALKING_DOWNSTAIRS | 0 | 0 | 420 | 0 | 0 | 0 |
| SITTING | 0 | 5 | 0 | 410 | 71 | 5 |
| STANDING | 0 | 1 | 0 | 83 | 448 | 0 |
| LAYING | 0 | 0 | 0 | 0 | 0 | 537 |

### Upgraded int8

Source: `final_results/upgraded_int8_classification_report.txt`.

| Activity | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| WALKING | 1.00 | 0.99 | 0.99 | 496 |
| WALKING_UPSTAIRS | 0.99 | 0.95 | 0.97 | 471 |
| WALKING_DOWNSTAIRS | 0.94 | 1.00 | 0.97 | 420 |
| SITTING | 0.92 | 0.80 | 0.85 | 491 |
| STANDING | 0.84 | 0.93 | 0.89 | 532 |
| LAYING | 0.99 | 1.00 | 1.00 | 537 |
| Macro average | 0.95 | 0.94 | 0.94 | 2,947 |
| Weighted average | 0.95 | 0.94 | 0.94 | 2,947 |

Accuracy: **0.94** (2,947 samples; exact accuracy 0.9444).

| True \ Predicted | WALKING | UPSTAIRS | DOWNSTAIRS | SITTING | STANDING | LAYING |
|---|---:|---:|---:|---:|---:|---:|
| WALKING | 491 | 2 | 3 | 0 | 0 | 0 |
| WALKING_UPSTAIRS | 0 | 447 | 24 | 0 | 0 | 0 |
| WALKING_DOWNSTAIRS | 0 | 0 | 420 | 0 | 0 | 0 |
| SITTING | 0 | 4 | 0 | 391 | 92 | 4 |
| STANDING | 1 | 0 | 0 | 34 | 497 | 0 |
| LAYING | 0 | 0 | 0 | 0 | 0 | 537 |

## Generated files

All model and evaluation outputs are saved under `final_results/`.

### Upgraded reports and metrics

- `upgraded_float32_classification_report.txt` — upgraded float32 classification
  report.
- `upgraded_int8_classification_report.txt` — upgraded int8 classification
  report.
- `upgraded_float32_class_metrics.csv` and `upgraded_int8_class_metrics.csv` —
  per-class precision, recall, F1, and support.
- `upgraded_float32_confusion_matrix.csv` and
  `upgraded_int8_confusion_matrix.csv` — count matrices, with true classes as
  rows and predicted classes as columns.
- `upgraded_float32_confusion_matrix_counts.png` and
  `upgraded_int8_confusion_matrix_counts.png` — count visualizations.
- `upgraded_float32_confusion_matrix_normalized.png` and
  `upgraded_int8_confusion_matrix_normalized.png` — row-normalized
  visualizations.

The original `float32_classification_report.txt` and
`int8_classification_report.txt` are retained as baseline reports.

### Models and summary

- `har_9axis_1dcnn_float32.tflite` — float32 export of the upgraded model.
- `har_9axis_1dcnn_upgraded_int8.tflite` — upgraded full-integer int8 export.
- `1d_cnn_results.txt` — training, model-size, validation, and test summary;
  a copy is also written at the project root.
- `validation_training_curves.png`, `per_activity_metrics_comparison.png`,
  `overall_metrics_comparison.png`, and `model_size_comparison.png` — training
  and model-comparison plots.

The existing baseline int8 model and its other non-upgraded artifacts retain
their original filenames.

## Run the training and evaluation pipeline

Install the runtime dependencies if they are not already available:

```powershell
python -m pip install tensorflow numpy scikit-learn matplotlib
```

From the project root, run:

```powershell
python laying_target_experiment.py
```

The dataset must already be extracted into `UCI HAR Dataset/`. The script
trains the validation model, fits the final model, exports the float32 and
upgraded int8 TFLite models, evaluates both on the official test set, and
writes the reports and comparison artifacts.

## Pure depthwise-separable comparison

[`depthwise_separable_experiment.py`](./depthwise_separable_experiment.py)
trains a second 9-channel model whose temporal convolution layers are all
`SeparableConv1D`; it has no standard `Conv1D`, residual connection, or channel
attention. It uses 12,019 parameters.

For a fair architecture comparison, this experiment uses the same official
UCI-HAR train/test split, subject-held-out validation split (`random_state=42`),
per-channel `StandardScaler`, random seed, Adam learning rate, label smoothing,
batch size, epoch limit, and early-stopping/learning-rate schedule as the
upgraded model. Both models use all nine inertial channels. The float32 and
fully integer int8 exports are evaluated separately on the same official test
set; the test set is not used for model selection.

Run it from the project root:

```powershell
python depthwise_separable_experiment.py
```

In the recorded run, the depthwise-separable model achieved float32 test
accuracy **0.9311** and macro F1 **0.9321**, and int8 test accuracy **0.9325**
and macro F1 **0.9333**. Its TFLite files are **55.5 KiB** (float32) and
**30.8 KiB** (int8). For context, the upgraded model scored 0.9467/0.9469
(float32 accuracy/macro F1) and 0.9444/0.9445 (int8). These measurements are
from seeded runs and may vary across TensorFlow versions and hardware.

The script writes model files, per-class CSV metrics, classification reports,
confusion matrices, and a summary to `final_results/`, all with the
`har_9axis_depthwise_separable_` prefix. It does not overwrite the existing
model results or comparison artifacts.

## CNN-GRU comparison

[`cnn_gru_experiment.py`](./cnn_gru_experiment.py) trains a 9-channel
CNN-GRU model: a 32-filter Conv1D layer, max pooling by 32, a 64-unit GRU,
and a dense classifier. The fixed 4-step GRU is unrolled so TensorFlow Lite
can convert it using built-in full-integer int8 operations. The model has
24,934 parameters.

The experiment uses the same UCI-HAR train/test split, subject-held-out
validation split (`random_state=42`), per-channel standardization, seed,
optimizer, loss, batch size, epoch limit, and callbacks as the other model
experiments. Both float32 and full-int8 models are tested on the official test
set.

Run it from the project root:

```powershell
python cnn_gru_experiment.py
```

The recurrent sequence was shortened from 16 to 4 steps to limit the repeated
operations in the unrolled GRU. This keeps the GRU width, parameter count, and
training/evaluation protocol unchanged. In the latest recorded run, float32
achieved **0.9460** test accuracy and **0.9459** macro F1; int8 achieved
**0.9399** accuracy and **0.9397** macro F1. The float32 TFLite file is
**116.2 KiB** and the int8 file is **91.3 KiB**—a **56.9%** int8 size
reduction compared with the previous 16-step CNN-GRU export. The int8 model's
test accuracy and macro F1 are respectively 0.31 and 0.41 percentage points
below that earlier int8 run. Metrics are empirical and can vary across
TensorFlow versions and hardware.

The script writes both TFLite models, per-class CSV metrics, classification
reports, confusion matrices, and a result summary under `final_results/` with
the `har_9axis_cnn_gru_` prefix. These outputs do not overwrite the other
experiments.











































































