# HAR6 RealWorld 2016 zero-shot protocol

**Status:** frozen before any RealWorld model inference. This file and the
implementation code are committed together before running preflight or
evaluation on RealWorld.

**Scope:** one zero-shot transfer test of the frozen HAR6 models on the
RealWorld 2016 adult dataset. No retraining, fine-tuning, class weighting,
threshold/bias tuning, scaler fitting, or preprocessing changes are allowed.
The Phase 1 and Phase 2 frozen artifacts under `har6/results/` must not be
modified.

## Amendment 1 (made before any RealWorld prediction)

This amendment was recorded on 2026-12-31 **before any RealWorld model
inference**; the evaluation directory did not exist and no prediction had been
made. It changes only where the 2 s trim is applied. All other dataset, model,
scaler, feature, labeling and reporting rules are unchanged.

The first and last 2 s are trimmed only from each original paired trial
recording timeline (the synchronized common 50 Hz grid from its first to its
last sample), not from internal segments created by gap splitting. Parsing,
synchronization, gap splitting, per-segment filter resets and scaling are
unchanged. After trial-boundary trimming, any segment with fewer than 128
samples remaining is discarded and produces no windows.

Two hypotheses are recorded here before any prediction:

* **(a)** Phase 2 gravity-aligned models may predict waist `sitting` and
  `standing` as `LAYING`, because their acceleration magnitude minus 1 is
  about 0.01 g or less.
* **(b)** Original raw-channel baseline models should transfer better on
  `waist` than on `thigh`.

## 1. Data, positions, activities and label mapping

* Dataset root: `realworld2016_dataset/` (adult RealWorld 2016, subjects
  `proband1` ... `proband15`). Only the `acc_*_csv.zip` and `gyr_*_csv.zip`
  archives are used.
* **Primary position:** `waist`.
* **Secondary position:** `thigh`.
* The two positions are evaluated separately; they are never combined or
  pooled. All primary results are reported for `waist` first; `thigh` is
  reported as the secondary result.
* Six activities are used, in the UCI-HAR class order used by every frozen
  model:

  | RealWorld activity | Source name | Class index | HAR6 label |
  |---|---|---:|---|
  | walking | `walking` | 0 | `WALKING` |
  | climbing up | `climbingup` | 1 | `WALKING_UPSTAIRS` |
  | climbing down | `climbingdown` | 2 | `WALKING_DOWNSTAIRS` |
  | sitting | `sitting` | 3 | `SITTING` |
  | standing | `standing` | 4 | `STANDING` |
  | lying | `lying` | 5 | `LAYING` |

* The other RealWorld activities (`jumping`, `running`) and other sensor
  streams (`gps`, `mag`, `lig`, `mic`, `sqlite` archives) are excluded.
* Some subjects store climbing recordings as nested trial archives (for
  example, `proband4/data/acc_climbingup_csv.zip` contains trial archives
  `1`, `2`, `3`). Nested archives are paired by trial number between the
  acceleration and gyroscope archives; every trial is retained.
* No iOS sign flip is applied to acceleration. This differs from the
  MotionSense loader, which negates iOS acceleration; RealWorld is used with
  its recorded coordinate signs unchanged.

## 2. Signal preprocessing (both positions)

All rules below are fixed before seeing any prediction.

1. Read `id,attr_time,attr_x,attr_y,attr_z` from the location-specific CSV
   inside the acceleration and gyroscope archives. `attr_time` is Unix epoch
   time in milliseconds.
2. Sort samples by timestamp. If an exact timestamp occurs more than once,
   average the duplicate three-axis samples at that timestamp. Reject
   non-finite signal values.
3. Split each sensor stream at consecutive-sample timestamp gaps **strictly
   greater than 0.2 s (200 ms)**. Form common contiguous intervals as the
   intersection of the valid intervals of acceleration and gyroscope, so a
   gap in either sensor splits the synchronized segment.
4. On each common interval, resample both sensors onto a common 50 Hz grid
   (20 ms spacing, grid points at integer multiples of 20 ms inside the
   interval) by linear interpolation. No extrapolation is performed across a
   gap.
5. Convert acceleration from m/s^2 to g by dividing by **9.80665**.
   Gyroscope values are kept in **rad/s**. No additional axis/sign
   transformation is applied.
6. Model-family preprocessing matches the frozen feature definition and
   scaler used in training, following the exact continuous-stream chains
   already used in the frozen cross-dataset evaluation (including the
   per-channel median filter):

   * **Original raw-channel baseline models:** apply the existing
     `har6/crossds/preprocess.py` chain to each complete synchronized
     segment: per-channel 3-sample median filter (`mode="nearest"`), then a
     causal 3rd-order Butterworth 20 Hz low-pass at 50 Hz (`sosfilt`, zero
     initial state). The filters reset in each gap-split segment. Then trim
     the first and last 2 s (100 samples at 50 Hz) only at the start and end
     of the original paired trial recording timeline (Amendment 1), not at
     internal gap boundaries. Cut 128-sample windows with step 64, and apply
     the frozen UCI raw-channel signal scaler `har6/results/scalers.json`. No
     scaler is refit.
   * **Phase 2 gravity-aligned models:** apply the same 3-sample median +
     causal 20 Hz low-pass chain to each complete segment, resetting filters
     in each segment, then compute the six gravity features on the complete
     filtered segment with `gravity_features_from_signal`: causal 3rd-order
     0.3 Hz Butterworth gravity estimate at 50 Hz, zero initial state per
     segment, and the six features `vertical_linear_acc`,
     `horizontal_linear_acc_mag`, `total_acc_mag_minus_1`, `vertical_gyro`,
     `horizontal_gyro_mag`, `gyro_mag`. Trim the first and last 2 s only at
     the start and end of the original paired trial recording timeline
     (Amendment 1), not at internal gap boundaries. Cut 128-sample windows
     with step 64, and apply the frozen UCI gravity scaler
     `har6/results/crossds/gravity/scalers.json`. No scaler is refit.

   The baseline feature/scaler definition and the gravity feature/scaler
   definition are exactly those each model family was trained with; the
   continuous-stream median/low-pass chain is the frozen cross-dataset
   application pipeline and is not changed for this test. The median filter
   is retained for both families.

7. After applying the trial-boundary trim (Amendment 1), any gap-split
   segment with fewer than 128 samples remaining is discarded and produces no
   windows. Every window inherits its subject, activity/class, position and
   trial. Windows are not pooled across positions, subjects, activities or
   trials.

## 3. Frozen models

The evaluation includes exactly these two families, all five canonical
architectures, all five seeds (42-46), and both precisions (`float32` and
`int8`):

* **Frozen Phase 2 gravity models (25 architecture-seed fits; 50 files):**
  `har6/results/crossds/gravity/runs/<model>/seed<seed>/<precision>.tflite`
* **Original raw-channel baseline models (25 architecture-seed fits; 50
  files):** `har6/results/runs/baseline/<model>/seed<seed>/<precision>.tflite`

with models `dws_cnn`, `res_se_cnn`, `cnn_gru`, `dilated_tcn`,
`ms_dws_tcn`; seeds `42, 43, 44, 45, 46`; precisions `float32, int8`.
No improved variants or experimental architectures are included.

Before inference, a freeze manifest records SHA-256 hashes of all 100
TFLite files, both scaler JSON files, and model manifests, and checks that
the Phase 2/Phase 1 files have not been modified. Inference is host-side
TFLite only. No retraining or model export is performed.

## 4. Preflight gate (mandatory before any prediction)

`python -m har6.crossds.realworld` (or the preflight entry point) writes a
preflight report under `har6/results/crossds/realworld/preflight/` and must
not invoke any model. The preflight checks and reports:

* model artifact presence, hashes, input/output shapes and scaler metadata;
* dataset completeness (all 15 subjects, 6 activities, 2 positions, paired
  trials), timestamp units/gaps, duplicate timestamp handling and segment
  counts;
* acceleration units before conversion (mean magnitude ~9.81 m/s^2) and after
  conversion to g, and gyroscope units in rad/s;
* exact label mapping and per-class presence;
* window counts overall, by position/activity, and by subject/activity;
* the gap-duration distribution for consecutive-sample timestamp gaps
  strictly greater than 0.2 s, separately for raw acceleration, raw
  gyroscope, and common synchronized segment boundaries;
* per-activity, six-channel statistics (mean, SD, 5th/95th percentiles,
  min/max) for the raw-channel baseline inputs and gravity-feature inputs,
  both unscaled and after the frozen scaler, for both positions.

The report is shown to the user and the process stops. **No model prediction
is run until the user explicitly approves evaluation after seeing these
preflight checks.**

## 5. One-shot evaluation after approval

After approval, evaluation is run once with an explicit approval flag. The
script refuses to overwrite an existing non-empty evaluation directory and
does not allow any model or preprocessing change after predictions exist.

For every family, model, seed, precision, position and window, the frozen
TFLite model produces one six-class prediction (unmasked). Report both:

* **6-class:** all six true classes and six outputs. Report accuracy,
  macro-F1 (mean of the six per-class F1 scores), per-class recall,
  confusion matrix, and per-subject scores.
* **5-class (no lying):** remove true `LAYING` windows from evaluation, keep
  all six outputs unmasked, and count any predicted `LAYING` as an error.
  Report accuracy, macro-F1 over the five non-laying classes, per-class
  recall for the five classes, a 5-true-by-6-predicted confusion matrix
  (including predicted `LAYING` as an extra error column), and per-subject
  scores.

Metrics are aggregated as **mean +/- SD over the five seeds (42-46)** for
each family/model/precision/position, using sample SD over seeds. Per-subject
scores are the subject's accuracy and macro-F1 for each seed, summarized as
mean +/- SD over seeds for each subject. Confusion matrices are reported as
mean counts over seeds with row-normalized percentages; per-seed matrices
are also saved. Results are written under
`har6/results/crossds/realworld/evaluation/`, with waist as the primary
result and thigh as the secondary result.

**No changes to the protocol, preprocessing, scalers, model selection, or
evaluation definitions are allowed after seeing any RealWorld predictions.**
