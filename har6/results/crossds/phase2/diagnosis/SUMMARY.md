# HAR6 Phase 2 read-only diagnosis

This is a **read-only diagnosis** of the completed Phase 2 gravity-aligned models and features. No training, tuning, or preprocessing changes were made. Existing training uses 30 epochs, baseline-only recipe, seeds 42–46, float32 and int8; Phase 2 has no post-hoc orientation rotation.

## Key findings

* **Invariance — gravity transform itself:** rotating complete recordings and rebuilding only the gravity features gives max absolute change **2.38e-07** (UCI test), **4.77e-07** (UCI train), and **7.45e-09** (MotionSense after existing preprocessing); all pass the 1e-5 check.
* **Invariance — raw MotionSense end-to-end is NOT unchanged:** rotating raw complete recordings before the existing Phase 1 per-channel 3-sample median filter changes features by up to **2.4302** (unscaled; max scaled-equivalent 14.2318), affecting **18530 / 18530** windows. With the low-pass only (no median), the same rotation changes features by at most **9.54e-07**. The non-invariance is caused by the channel-wise median filter, not the gravity feature transform; preprocessing was not changed.
* **Consistency checks:** channel order, UCI-train scaler, class indices, model manifests, calibration provenance and filter zero-state initialization all **PASS**; training and MotionSense evaluation use the same saved scaler and feature function.
* **Walking classes on MotionSense:** WALKING/WALKING_UPSTAIRS/WALKING_DOWNSTAIRS recalls range from **0.025** (dilated_tcn/int8, WALKING) to **0.735** (dws_cnn/float32, WALKING_DOWNSTAIRS); predicted LAYING rate across models is **40.8%–50.7%** and is the dominant error sink in the confusion matrices.
* **Channel distributions differ strongly across datasets before and after scaling:** MotionSense walking activities have roughly twice the raw horizontal acceleration magnitude (means 0.31–0.37 g vs 0.17–0.18 g on UCI) and gyro magnitude (1.75–1.98 vs 0.66–0.79), so after applying the UCI-train scaler their channel means sit far above UCI (up to +3.56 SD and walking SDs up to 3.17× the UCI-train scale). Static MotionSense vertical linear acceleration is much less variable than UCI static (SD 0.010–0.015 g vs 0.153–0.163 g), so the single scaler produces very different scaled spreads across datasets.
* **UCI postures:** mean `total_acc_mag_minus_1` differs consistently across postures (subject-level Friedman p = **0.000123**, Kendall W = 1.000); STANDING > SITTING > LAYING in every one of 9 test subjects, although the absolute differences are small (≈0.01–0.027 g) compared with within-activity spread.
* **Prediction/artifact check:** recomputed confusion matrices from saved `.npy` predictions match saved metrics to max difference **0.00e+00**; all 100 prediction arrays were usable.

## 1. Per-class recall and confusion matrices

All values are computed from the saved Phase 2 predictions on the exact same windows as Phase 2 (MotionSense 18,530 windows; UCI test 2,947 windows, all 6 classes). Both precisions and all 5 models are shown. Seed summaries are mean ± SD over seeds 42–46; confusion matrices are mean counts over seeds with row-normalized percentages in parentheses. **Bold** marks WALKING, WALKING_UPSTAIRS and WALKING_DOWNSTAIRS. MotionSense has no true LAYING row, but the unmasked LAYING prediction column is retained. For UCI, the shared 5-class subset only removes the true LAYING row, so recall/error counts for WALKING, UPSTAIRS and DOWNSTAIRS (and the other shared rows) are identical in the 6-class table below.

### Per-class recall — MotionSense (mean ± SD over seeds)

| model | precision | **WALKING** | **WALKING_UPSTAIRS** | **WALKING_DOWNSTAIRS** | SITTING | STANDING |
|---|---|---:|---:|---:|---:|---:|
| dws_cnn | float32 | 0.098 ± 0.061 | 0.628 ± 0.162 | 0.735 ± 0.088 | 0.001 ± 0.001 | 0.011 ± 0.010 |
| dws_cnn | int8 | 0.109 ± 0.076 | 0.657 ± 0.153 | 0.708 ± 0.078 | 0.001 ± 0.001 | 0.012 ± 0.010 |
| res_se_cnn | float32 | 0.049 ± 0.032 | 0.727 ± 0.097 | 0.655 ± 0.138 | 0.000 ± 0.000 | 0.103 ± 0.033 |
| res_se_cnn | int8 | 0.056 ± 0.032 | 0.680 ± 0.137 | 0.703 ± 0.107 | 0.000 ± 0.000 | 0.102 ± 0.027 |
| cnn_gru | float32 | 0.175 ± 0.059 | 0.605 ± 0.087 | 0.658 ± 0.075 | 0.003 ± 0.001 | 0.094 ± 0.026 |
| cnn_gru | int8 | 0.175 ± 0.058 | 0.640 ± 0.085 | 0.663 ± 0.064 | 0.004 ± 0.001 | 0.096 ± 0.028 |
| dilated_tcn | float32 | 0.026 ± 0.027 | 0.636 ± 0.204 | 0.608 ± 0.117 | 0.056 ± 0.095 | 0.048 ± 0.027 |
| dilated_tcn | int8 | 0.025 ± 0.025 | 0.677 ± 0.198 | 0.566 ± 0.121 | 0.141 ± 0.127 | 0.049 ± 0.029 |
| ms_dws_tcn | float32 | 0.081 ± 0.044 | 0.683 ± 0.171 | 0.700 ± 0.161 | 0.024 ± 0.039 | 0.086 ± 0.057 |
| ms_dws_tcn | int8 | 0.085 ± 0.046 | 0.719 ± 0.157 | 0.674 ± 0.152 | 0.002 ± 0.003 | 0.093 ± 0.063 |

### Per-class recall — UCI test, all 6 classes (mean ± SD over seeds)

| model | precision | **WALKING** | **WALKING_UPSTAIRS** | **WALKING_DOWNSTAIRS** | SITTING | STANDING | LAYING |
|---|---|---:|---:|---:|---:|---:|---:|
| dws_cnn | float32 | 0.986 ± 0.014 | 0.990 ± 0.012 | 0.994 ± 0.007 | 0.656 ± 0.014 | 0.874 ± 0.015 | 0.832 ± 0.010 |
| dws_cnn | int8 | 0.987 ± 0.014 | 0.989 ± 0.012 | 0.995 ± 0.006 | 0.600 ± 0.048 | 0.904 ± 0.027 | 0.834 ± 0.018 |
| res_se_cnn | float32 | 0.985 ± 0.006 | 0.997 ± 0.002 | 0.995 ± 0.002 | 0.655 ± 0.015 | 0.953 ± 0.007 | 0.847 ± 0.009 |
| res_se_cnn | int8 | 0.986 ± 0.006 | 0.997 ± 0.002 | 0.996 ± 0.001 | 0.608 ± 0.024 | 0.957 ± 0.006 | 0.853 ± 0.012 |
| cnn_gru | float32 | 0.958 ± 0.019 | 0.988 ± 0.005 | 0.958 ± 0.011 | 0.655 ± 0.006 | 0.920 ± 0.013 | 0.837 ± 0.005 |
| cnn_gru | int8 | 0.957 ± 0.020 | 0.988 ± 0.004 | 0.958 ± 0.006 | 0.627 ± 0.013 | 0.926 ± 0.011 | 0.831 ± 0.012 |
| dilated_tcn | float32 | 0.986 ± 0.011 | 0.992 ± 0.007 | 0.997 ± 0.002 | 0.773 ± 0.054 | 0.940 ± 0.018 | 0.833 ± 0.039 |
| dilated_tcn | int8 | 0.986 ± 0.010 | 0.993 ± 0.005 | 0.997 ± 0.002 | 0.730 ± 0.049 | 0.947 ± 0.016 | 0.787 ± 0.063 |
| ms_dws_tcn | float32 | 0.973 ± 0.013 | 0.985 ± 0.003 | 0.992 ± 0.005 | 0.692 ± 0.025 | 0.952 ± 0.011 | 0.860 ± 0.025 |
| ms_dws_tcn | int8 | 0.973 ± 0.012 | 0.985 ± 0.005 | 0.992 ± 0.005 | 0.582 ± 0.100 | 0.968 ± 0.008 | 0.855 ± 0.030 |

### Confusion matrices — MotionSense (mean over seeds)

Rows are true classes; columns are predicted classes. Counts are mean over 5 seeds; parentheses are row percentages.

#### MotionSense / dws_cnn / float32

| true \ pred | **WALKING** | **WALKING_UPSTAIRS** | **WALKING_DOWNSTAIRS** | SITTING | STANDING | LAYING |
|---|---:|---:|---:|---:|---:|---:|
| **WALKING** | 493.2 (9.8%) | 2217.8 (44.0%) | 2333.2 (46.2%) | 0.0 (0.0%) | 0.0 (0.0%) | 1.8 (0.0%) |
| **WALKING_UPSTAIRS** | 139.8 (6.6%) | 1331.8 (62.8%) | 649.4 (30.6%) | 0.0 (0.0%) | 0.0 (0.0%) | 0.0 (0.0%) |
| **WALKING_DOWNSTAIRS** | 51.4 (3.0%) | 406.8 (23.6%) | 1267.8 (73.5%) | 0.0 (0.0%) | 0.0 (0.0%) | 0.0 (0.0%) |
| SITTING | 0.8 (0.0%) | 0.2 (0.0%) | 1.2 (0.0%) | 4.6 (0.1%) | 0.4 (0.0%) | 5064.8 (99.9%) |
| STANDING | 39.8 (0.9%) | 7.0 (0.2%) | 24.0 (0.5%) | 108.8 (2.4%) | 49.4 (1.1%) | 4336.0 (95.0%) |

#### MotionSense / dws_cnn / int8

| true \ pred | **WALKING** | **WALKING_UPSTAIRS** | **WALKING_DOWNSTAIRS** | SITTING | STANDING | LAYING |
|---|---:|---:|---:|---:|---:|---:|
| **WALKING** | 548.2 (10.9%) | 2565.4 (50.8%) | 1931.0 (38.3%) | 0.0 (0.0%) | 0.0 (0.0%) | 1.4 (0.0%) |
| **WALKING_UPSTAIRS** | 135.2 (6.4%) | 1393.6 (65.7%) | 592.0 (27.9%) | 0.0 (0.0%) | 0.0 (0.0%) | 0.2 (0.0%) |
| **WALKING_DOWNSTAIRS** | 51.4 (3.0%) | 452.6 (26.2%) | 1222.0 (70.8%) | 0.0 (0.0%) | 0.0 (0.0%) | 0.0 (0.0%) |
| SITTING | 1.0 (0.0%) | 0.2 (0.0%) | 1.2 (0.0%) | 5.0 (0.1%) | 0.2 (0.0%) | 5064.4 (99.9%) |
| STANDING | 45.0 (1.0%) | 6.4 (0.1%) | 28.4 (0.6%) | 133.4 (2.9%) | 52.6 (1.2%) | 4299.2 (94.2%) |

#### MotionSense / res_se_cnn / float32

| true \ pred | **WALKING** | **WALKING_UPSTAIRS** | **WALKING_DOWNSTAIRS** | SITTING | STANDING | LAYING |
|---|---:|---:|---:|---:|---:|---:|
| **WALKING** | 246.6 (4.9%) | 2528.8 (50.1%) | 2270.2 (45.0%) | 0.2 (0.0%) | 0.0 (0.0%) | 0.2 (0.0%) |
| **WALKING_UPSTAIRS** | 44.8 (2.1%) | 1541.6 (72.7%) | 534.6 (25.2%) | 0.0 (0.0%) | 0.0 (0.0%) | 0.0 (0.0%) |
| **WALKING_DOWNSTAIRS** | 19.0 (1.1%) | 576.8 (33.4%) | 1130.2 (65.5%) | 0.0 (0.0%) | 0.0 (0.0%) | 0.0 (0.0%) |
| SITTING | 7.2 (0.1%) | 0.6 (0.0%) | 0.2 (0.0%) | 0.6 (0.0%) | 6.2 (0.1%) | 5057.2 (99.7%) |
| STANDING | 72.8 (1.6%) | 8.4 (0.2%) | 2.4 (0.1%) | 36.2 (0.8%) | 471.8 (10.3%) | 3973.4 (87.0%) |

#### MotionSense / res_se_cnn / int8

| true \ pred | **WALKING** | **WALKING_UPSTAIRS** | **WALKING_DOWNSTAIRS** | SITTING | STANDING | LAYING |
|---|---:|---:|---:|---:|---:|---:|
| **WALKING** | 280.8 (5.6%) | 2150.8 (42.6%) | 2614.0 (51.8%) | 0.2 (0.0%) | 0.0 (0.0%) | 0.2 (0.0%) |
| **WALKING_UPSTAIRS** | 58.0 (2.7%) | 1442.6 (68.0%) | 620.4 (29.3%) | 0.0 (0.0%) | 0.0 (0.0%) | 0.0 (0.0%) |
| **WALKING_DOWNSTAIRS** | 23.4 (1.4%) | 489.8 (28.4%) | 1212.8 (70.3%) | 0.0 (0.0%) | 0.0 (0.0%) | 0.0 (0.0%) |
| SITTING | 7.2 (0.1%) | 0.4 (0.0%) | 0.4 (0.0%) | 0.8 (0.0%) | 6.4 (0.1%) | 5056.8 (99.7%) |
| STANDING | 71.4 (1.6%) | 8.6 (0.2%) | 2.2 (0.0%) | 35.8 (0.8%) | 465.0 (10.2%) | 3982.0 (87.2%) |

#### MotionSense / cnn_gru / float32

| true \ pred | **WALKING** | **WALKING_UPSTAIRS** | **WALKING_DOWNSTAIRS** | SITTING | STANDING | LAYING |
|---|---:|---:|---:|---:|---:|---:|
| **WALKING** | 882.8 (17.5%) | 1431.0 (28.4%) | 2731.6 (54.1%) | 0.0 (0.0%) | 0.6 (0.0%) | 0.0 (0.0%) |
| **WALKING_UPSTAIRS** | 275.2 (13.0%) | 1284.2 (60.5%) | 559.0 (26.4%) | 0.0 (0.0%) | 0.0 (0.0%) | 2.6 (0.1%) |
| **WALKING_DOWNSTAIRS** | 168.0 (9.7%) | 422.2 (24.5%) | 1135.2 (65.8%) | 0.0 (0.0%) | 0.6 (0.0%) | 0.0 (0.0%) |
| SITTING | 5.8 (0.1%) | 0.0 (0.0%) | 0.8 (0.0%) | 15.4 (0.3%) | 10.6 (0.2%) | 5039.4 (99.4%) |
| STANDING | 63.0 (1.4%) | 10.8 (0.2%) | 3.4 (0.1%) | 507.4 (11.1%) | 427.8 (9.4%) | 3552.6 (77.8%) |

#### MotionSense / cnn_gru / int8

| true \ pred | **WALKING** | **WALKING_UPSTAIRS** | **WALKING_DOWNSTAIRS** | SITTING | STANDING | LAYING |
|---|---:|---:|---:|---:|---:|---:|
| **WALKING** | 881.8 (17.5%) | 1638.6 (32.5%) | 2525.6 (50.1%) | 0.0 (0.0%) | 0.0 (0.0%) | 0.0 (0.0%) |
| **WALKING_UPSTAIRS** | 262.0 (12.4%) | 1356.6 (64.0%) | 499.6 (23.6%) | 0.0 (0.0%) | 0.0 (0.0%) | 2.8 (0.1%) |
| **WALKING_DOWNSTAIRS** | 143.2 (8.3%) | 438.6 (25.4%) | 1144.2 (66.3%) | 0.0 (0.0%) | 0.0 (0.0%) | 0.0 (0.0%) |
| SITTING | 6.0 (0.1%) | 0.2 (0.0%) | 1.0 (0.0%) | 17.8 (0.4%) | 10.4 (0.2%) | 5036.6 (99.3%) |
| STANDING | 63.2 (1.4%) | 10.8 (0.2%) | 3.6 (0.1%) | 538.6 (11.8%) | 437.0 (9.6%) | 3511.8 (76.9%) |

#### MotionSense / dilated_tcn / float32

| true \ pred | **WALKING** | **WALKING_UPSTAIRS** | **WALKING_DOWNSTAIRS** | SITTING | STANDING | LAYING |
|---|---:|---:|---:|---:|---:|---:|
| **WALKING** | 129.0 (2.6%) | 2788.2 (55.3%) | 2124.0 (42.1%) | 1.4 (0.0%) | 0.0 (0.0%) | 3.4 (0.1%) |
| **WALKING_UPSTAIRS** | 31.2 (1.5%) | 1348.8 (63.6%) | 739.2 (34.9%) | 1.0 (0.0%) | 0.0 (0.0%) | 0.8 (0.0%) |
| **WALKING_DOWNSTAIRS** | 22.0 (1.3%) | 653.2 (37.8%) | 1050.2 (60.8%) | 0.2 (0.0%) | 0.0 (0.0%) | 0.4 (0.0%) |
| SITTING | 0.0 (0.0%) | 0.2 (0.0%) | 0.0 (0.0%) | 282.8 (5.6%) | 1.4 (0.0%) | 4787.6 (94.4%) |
| STANDING | 3.2 (0.1%) | 14.0 (0.3%) | 5.0 (0.1%) | 1015.6 (22.2%) | 218.6 (4.8%) | 3308.6 (72.5%) |

#### MotionSense / dilated_tcn / int8

| true \ pred | **WALKING** | **WALKING_UPSTAIRS** | **WALKING_DOWNSTAIRS** | SITTING | STANDING | LAYING |
|---|---:|---:|---:|---:|---:|---:|
| **WALKING** | 125.6 (2.5%) | 3209.4 (63.6%) | 1706.4 (33.8%) | 1.0 (0.0%) | 0.0 (0.0%) | 3.6 (0.1%) |
| **WALKING_UPSTAIRS** | 30.0 (1.4%) | 1435.4 (67.7%) | 653.8 (30.8%) | 1.0 (0.0%) | 0.0 (0.0%) | 0.8 (0.0%) |
| **WALKING_DOWNSTAIRS** | 21.8 (1.3%) | 726.6 (42.1%) | 977.0 (56.6%) | 0.2 (0.0%) | 0.0 (0.0%) | 0.4 (0.0%) |
| SITTING | 0.2 (0.0%) | 0.2 (0.0%) | 0.2 (0.0%) | 716.2 (14.1%) | 1.4 (0.0%) | 4353.8 (85.8%) |
| STANDING | 3.2 (0.1%) | 15.0 (0.3%) | 4.8 (0.1%) | 1107.0 (24.2%) | 225.2 (4.9%) | 3209.8 (70.3%) |

#### MotionSense / ms_dws_tcn / float32

| true \ pred | **WALKING** | **WALKING_UPSTAIRS** | **WALKING_DOWNSTAIRS** | SITTING | STANDING | LAYING |
|---|---:|---:|---:|---:|---:|---:|
| **WALKING** | 409.4 (8.1%) | 2219.6 (44.0%) | 2416.2 (47.9%) | 0.0 (0.0%) | 0.0 (0.0%) | 0.8 (0.0%) |
| **WALKING_UPSTAIRS** | 82.6 (3.9%) | 1448.6 (68.3%) | 589.8 (27.8%) | 0.0 (0.0%) | 0.0 (0.0%) | 0.0 (0.0%) |
| **WALKING_DOWNSTAIRS** | 78.4 (4.5%) | 439.2 (25.4%) | 1208.2 (70.0%) | 0.0 (0.0%) | 0.0 (0.0%) | 0.2 (0.0%) |
| SITTING | 1.8 (0.0%) | 0.2 (0.0%) | 1.4 (0.0%) | 122.4 (2.4%) | 1.2 (0.0%) | 4945.0 (97.5%) |
| STANDING | 26.0 (0.6%) | 13.4 (0.3%) | 14.6 (0.3%) | 79.0 (1.7%) | 391.0 (8.6%) | 4041.0 (88.5%) |

#### MotionSense / ms_dws_tcn / int8

| true \ pred | **WALKING** | **WALKING_UPSTAIRS** | **WALKING_DOWNSTAIRS** | SITTING | STANDING | LAYING |
|---|---:|---:|---:|---:|---:|---:|
| **WALKING** | 430.4 (8.5%) | 2612.6 (51.8%) | 2002.6 (39.7%) | 0.0 (0.0%) | 0.0 (0.0%) | 0.4 (0.0%) |
| **WALKING_UPSTAIRS** | 83.4 (3.9%) | 1526.0 (71.9%) | 511.6 (24.1%) | 0.0 (0.0%) | 0.0 (0.0%) | 0.0 (0.0%) |
| **WALKING_DOWNSTAIRS** | 85.2 (4.9%) | 477.2 (27.6%) | 1163.4 (67.4%) | 0.0 (0.0%) | 0.0 (0.0%) | 0.2 (0.0%) |
| SITTING | 1.4 (0.0%) | 0.4 (0.0%) | 1.6 (0.0%) | 8.4 (0.2%) | 2.0 (0.0%) | 5058.2 (99.7%) |
| STANDING | 29.0 (0.6%) | 14.6 (0.3%) | 16.0 (0.4%) | 88.8 (1.9%) | 424.8 (9.3%) | 3991.8 (87.4%) |

### Confusion matrices — UCI test, all 6 classes (mean over seeds)

Rows are true classes; columns are predicted classes. Counts are mean over 5 seeds; parentheses are row percentages.

#### UCI test / dws_cnn / float32

| true \ pred | **WALKING** | **WALKING_UPSTAIRS** | **WALKING_DOWNSTAIRS** | SITTING | STANDING | LAYING |
|---|---:|---:|---:|---:|---:|---:|
| **WALKING** | 489.0 (98.6%) | 6.8 (1.4%) | 0.2 (0.0%) | 0.0 (0.0%) | 0.0 (0.0%) | 0.0 (0.0%) |
| **WALKING_UPSTAIRS** | 4.0 (0.8%) | 466.2 (99.0%) | 0.8 (0.2%) | 0.0 (0.0%) | 0.0 (0.0%) | 0.0 (0.0%) |
| **WALKING_DOWNSTAIRS** | 0.0 (0.0%) | 2.4 (0.6%) | 417.6 (99.4%) | 0.0 (0.0%) | 0.0 (0.0%) | 0.0 (0.0%) |
| SITTING | 0.0 (0.0%) | 0.0 (0.0%) | 0.0 (0.0%) | 322.2 (65.6%) | 80.6 (16.4%) | 88.2 (18.0%) |
| STANDING | 0.0 (0.0%) | 0.2 (0.0%) | 0.0 (0.0%) | 66.4 (12.5%) | 465.0 (87.4%) | 0.4 (0.1%) |
| LAYING | 0.0 (0.0%) | 0.0 (0.0%) | 0.0 (0.0%) | 89.0 (16.6%) | 1.0 (0.2%) | 447.0 (83.2%) |

#### UCI test / dws_cnn / int8

| true \ pred | **WALKING** | **WALKING_UPSTAIRS** | **WALKING_DOWNSTAIRS** | SITTING | STANDING | LAYING |
|---|---:|---:|---:|---:|---:|---:|
| **WALKING** | 489.6 (98.7%) | 6.2 (1.2%) | 0.2 (0.0%) | 0.0 (0.0%) | 0.0 (0.0%) | 0.0 (0.0%) |
| **WALKING_UPSTAIRS** | 3.8 (0.8%) | 466.0 (98.9%) | 1.2 (0.3%) | 0.0 (0.0%) | 0.0 (0.0%) | 0.0 (0.0%) |
| **WALKING_DOWNSTAIRS** | 0.0 (0.0%) | 2.0 (0.5%) | 418.0 (99.5%) | 0.0 (0.0%) | 0.0 (0.0%) | 0.0 (0.0%) |
| SITTING | 0.0 (0.0%) | 0.0 (0.0%) | 0.0 (0.0%) | 294.4 (60.0%) | 102.6 (20.9%) | 94.0 (19.1%) |
| STANDING | 0.0 (0.0%) | 0.0 (0.0%) | 0.0 (0.0%) | 50.2 (9.4%) | 480.8 (90.4%) | 1.0 (0.2%) |
| LAYING | 0.0 (0.0%) | 0.0 (0.0%) | 0.0 (0.0%) | 88.2 (16.4%) | 0.8 (0.1%) | 448.0 (83.4%) |

#### UCI test / res_se_cnn / float32

| true \ pred | **WALKING** | **WALKING_UPSTAIRS** | **WALKING_DOWNSTAIRS** | SITTING | STANDING | LAYING |
|---|---:|---:|---:|---:|---:|---:|
| **WALKING** | 488.8 (98.5%) | 6.8 (1.4%) | 0.4 (0.1%) | 0.0 (0.0%) | 0.0 (0.0%) | 0.0 (0.0%) |
| **WALKING_UPSTAIRS** | 1.2 (0.3%) | 469.4 (99.7%) | 0.4 (0.1%) | 0.0 (0.0%) | 0.0 (0.0%) | 0.0 (0.0%) |
| **WALKING_DOWNSTAIRS** | 0.8 (0.2%) | 1.4 (0.3%) | 417.8 (99.5%) | 0.0 (0.0%) | 0.0 (0.0%) | 0.0 (0.0%) |
| SITTING | 0.0 (0.0%) | 0.0 (0.0%) | 0.0 (0.0%) | 321.6 (65.5%) | 87.0 (17.7%) | 82.4 (16.8%) |
| STANDING | 0.0 (0.0%) | 0.0 (0.0%) | 0.0 (0.0%) | 22.8 (4.3%) | 506.8 (95.3%) | 2.4 (0.5%) |
| LAYING | 0.0 (0.0%) | 0.0 (0.0%) | 0.0 (0.0%) | 76.4 (14.2%) | 5.6 (1.0%) | 455.0 (84.7%) |

#### UCI test / res_se_cnn / int8

| true \ pred | **WALKING** | **WALKING_UPSTAIRS** | **WALKING_DOWNSTAIRS** | SITTING | STANDING | LAYING |
|---|---:|---:|---:|---:|---:|---:|
| **WALKING** | 489.2 (98.6%) | 6.4 (1.3%) | 0.4 (0.1%) | 0.0 (0.0%) | 0.0 (0.0%) | 0.0 (0.0%) |
| **WALKING_UPSTAIRS** | 1.2 (0.3%) | 469.4 (99.7%) | 0.4 (0.1%) | 0.0 (0.0%) | 0.0 (0.0%) | 0.0 (0.0%) |
| **WALKING_DOWNSTAIRS** | 0.8 (0.2%) | 0.8 (0.2%) | 418.4 (99.6%) | 0.0 (0.0%) | 0.0 (0.0%) | 0.0 (0.0%) |
| SITTING | 0.0 (0.0%) | 0.0 (0.0%) | 0.0 (0.0%) | 298.4 (60.8%) | 112.0 (22.8%) | 80.6 (16.4%) |
| STANDING | 0.0 (0.0%) | 0.0 (0.0%) | 0.0 (0.0%) | 20.4 (3.8%) | 509.2 (95.7%) | 2.4 (0.5%) |
| LAYING | 0.0 (0.0%) | 0.0 (0.0%) | 0.0 (0.0%) | 73.4 (13.7%) | 5.6 (1.0%) | 458.0 (85.3%) |

#### UCI test / cnn_gru / float32

| true \ pred | **WALKING** | **WALKING_UPSTAIRS** | **WALKING_DOWNSTAIRS** | SITTING | STANDING | LAYING |
|---|---:|---:|---:|---:|---:|---:|
| **WALKING** | 475.4 (95.8%) | 19.6 (4.0%) | 1.0 (0.2%) | 0.0 (0.0%) | 0.0 (0.0%) | 0.0 (0.0%) |
| **WALKING_UPSTAIRS** | 5.2 (1.1%) | 465.4 (98.8%) | 0.4 (0.1%) | 0.0 (0.0%) | 0.0 (0.0%) | 0.0 (0.0%) |
| **WALKING_DOWNSTAIRS** | 0.8 (0.2%) | 17.0 (4.0%) | 402.2 (95.8%) | 0.0 (0.0%) | 0.0 (0.0%) | 0.0 (0.0%) |
| SITTING | 0.0 (0.0%) | 0.0 (0.0%) | 0.0 (0.0%) | 321.6 (65.5%) | 83.2 (16.9%) | 86.2 (17.6%) |
| STANDING | 0.8 (0.2%) | 0.0 (0.0%) | 0.0 (0.0%) | 39.2 (7.4%) | 489.6 (92.0%) | 2.4 (0.5%) |
| LAYING | 0.0 (0.0%) | 0.0 (0.0%) | 0.0 (0.0%) | 86.4 (16.1%) | 1.2 (0.2%) | 449.4 (83.7%) |

#### UCI test / cnn_gru / int8

| true \ pred | **WALKING** | **WALKING_UPSTAIRS** | **WALKING_DOWNSTAIRS** | SITTING | STANDING | LAYING |
|---|---:|---:|---:|---:|---:|---:|
| **WALKING** | 474.6 (95.7%) | 20.2 (4.1%) | 1.2 (0.2%) | 0.0 (0.0%) | 0.0 (0.0%) | 0.0 (0.0%) |
| **WALKING_UPSTAIRS** | 5.4 (1.1%) | 465.2 (98.8%) | 0.4 (0.1%) | 0.0 (0.0%) | 0.0 (0.0%) | 0.0 (0.0%) |
| **WALKING_DOWNSTAIRS** | 0.8 (0.2%) | 16.8 (4.0%) | 402.4 (95.8%) | 0.0 (0.0%) | 0.0 (0.0%) | 0.0 (0.0%) |
| SITTING | 0.0 (0.0%) | 0.0 (0.0%) | 0.0 (0.0%) | 307.8 (62.7%) | 99.6 (20.3%) | 83.6 (17.0%) |
| STANDING | 0.6 (0.1%) | 0.0 (0.0%) | 0.0 (0.0%) | 36.4 (6.8%) | 492.8 (92.6%) | 2.2 (0.4%) |
| LAYING | 0.0 (0.0%) | 0.0 (0.0%) | 0.0 (0.0%) | 89.2 (16.6%) | 1.8 (0.3%) | 446.0 (83.1%) |

#### UCI test / dilated_tcn / float32

| true \ pred | **WALKING** | **WALKING_UPSTAIRS** | **WALKING_DOWNSTAIRS** | SITTING | STANDING | LAYING |
|---|---:|---:|---:|---:|---:|---:|
| **WALKING** | 489.2 (98.6%) | 5.8 (1.2%) | 1.0 (0.2%) | 0.0 (0.0%) | 0.0 (0.0%) | 0.0 (0.0%) |
| **WALKING_UPSTAIRS** | 3.0 (0.6%) | 467.0 (99.2%) | 1.0 (0.2%) | 0.0 (0.0%) | 0.0 (0.0%) | 0.0 (0.0%) |
| **WALKING_DOWNSTAIRS** | 0.0 (0.0%) | 1.2 (0.3%) | 418.8 (99.7%) | 0.0 (0.0%) | 0.0 (0.0%) | 0.0 (0.0%) |
| SITTING | 0.0 (0.0%) | 0.0 (0.0%) | 0.0 (0.0%) | 379.4 (77.3%) | 40.0 (8.1%) | 71.6 (14.6%) |
| STANDING | 0.0 (0.0%) | 0.0 (0.0%) | 0.0 (0.0%) | 28.8 (5.4%) | 500.2 (94.0%) | 3.0 (0.6%) |
| LAYING | 0.0 (0.0%) | 0.0 (0.0%) | 0.0 (0.0%) | 86.4 (16.1%) | 3.4 (0.6%) | 447.2 (83.3%) |

#### UCI test / dilated_tcn / int8

| true \ pred | **WALKING** | **WALKING_UPSTAIRS** | **WALKING_DOWNSTAIRS** | SITTING | STANDING | LAYING |
|---|---:|---:|---:|---:|---:|---:|
| **WALKING** | 489.0 (98.6%) | 6.2 (1.2%) | 0.8 (0.2%) | 0.0 (0.0%) | 0.0 (0.0%) | 0.0 (0.0%) |
| **WALKING_UPSTAIRS** | 2.4 (0.5%) | 467.6 (99.3%) | 1.0 (0.2%) | 0.0 (0.0%) | 0.0 (0.0%) | 0.0 (0.0%) |
| **WALKING_DOWNSTAIRS** | 0.0 (0.0%) | 1.2 (0.3%) | 418.8 (99.7%) | 0.0 (0.0%) | 0.0 (0.0%) | 0.0 (0.0%) |
| SITTING | 0.0 (0.0%) | 0.0 (0.0%) | 0.0 (0.0%) | 358.2 (73.0%) | 71.0 (14.5%) | 61.8 (12.6%) |
| STANDING | 0.2 (0.0%) | 0.0 (0.0%) | 0.0 (0.0%) | 26.6 (5.0%) | 504.0 (94.7%) | 1.2 (0.2%) |
| LAYING | 0.0 (0.0%) | 0.0 (0.0%) | 0.0 (0.0%) | 108.2 (20.1%) | 6.4 (1.2%) | 422.4 (78.7%) |

#### UCI test / ms_dws_tcn / float32

| true \ pred | **WALKING** | **WALKING_UPSTAIRS** | **WALKING_DOWNSTAIRS** | SITTING | STANDING | LAYING |
|---|---:|---:|---:|---:|---:|---:|
| **WALKING** | 482.4 (97.3%) | 13.2 (2.7%) | 0.4 (0.1%) | 0.0 (0.0%) | 0.0 (0.0%) | 0.0 (0.0%) |
| **WALKING_UPSTAIRS** | 5.0 (1.1%) | 463.8 (98.5%) | 2.2 (0.5%) | 0.0 (0.0%) | 0.0 (0.0%) | 0.0 (0.0%) |
| **WALKING_DOWNSTAIRS** | 1.2 (0.3%) | 2.2 (0.5%) | 416.6 (99.2%) | 0.0 (0.0%) | 0.0 (0.0%) | 0.0 (0.0%) |
| SITTING | 0.2 (0.0%) | 0.0 (0.0%) | 0.0 (0.0%) | 339.8 (69.2%) | 61.4 (12.5%) | 89.6 (18.2%) |
| STANDING | 0.6 (0.1%) | 0.0 (0.0%) | 0.0 (0.0%) | 21.2 (4.0%) | 506.4 (95.2%) | 3.8 (0.7%) |
| LAYING | 0.0 (0.0%) | 0.0 (0.0%) | 0.0 (0.0%) | 66.8 (12.4%) | 8.6 (1.6%) | 461.6 (86.0%) |

#### UCI test / ms_dws_tcn / int8

| true \ pred | **WALKING** | **WALKING_UPSTAIRS** | **WALKING_DOWNSTAIRS** | SITTING | STANDING | LAYING |
|---|---:|---:|---:|---:|---:|---:|
| **WALKING** | 482.4 (97.3%) | 13.0 (2.6%) | 0.6 (0.1%) | 0.0 (0.0%) | 0.0 (0.0%) | 0.0 (0.0%) |
| **WALKING_UPSTAIRS** | 5.0 (1.1%) | 464.0 (98.5%) | 2.0 (0.4%) | 0.0 (0.0%) | 0.0 (0.0%) | 0.0 (0.0%) |
| **WALKING_DOWNSTAIRS** | 1.2 (0.3%) | 2.0 (0.5%) | 416.8 (99.2%) | 0.0 (0.0%) | 0.0 (0.0%) | 0.0 (0.0%) |
| SITTING | 0.2 (0.0%) | 0.0 (0.0%) | 0.0 (0.0%) | 286.0 (58.2%) | 116.2 (23.7%) | 88.6 (18.0%) |
| STANDING | 0.6 (0.1%) | 0.0 (0.0%) | 0.0 (0.0%) | 13.6 (2.6%) | 515.0 (96.8%) | 2.8 (0.5%) |
| LAYING | 0.0 (0.0%) | 0.0 (0.0%) | 0.0 (0.0%) | 58.8 (10.9%) | 18.8 (3.5%) | 459.4 (85.5%) |

## 2. Per-activity six-channel statistics before and after UCI scaling

Statistics are computed over all time samples in all windows of each activity (each window has 128 samples; overlapping windows are counted as windows). Each cell is **mean ± SD [5th percentile, 95th percentile]**; SD is population SD over samples. `UCI scaled` applies the single UCI-train-fitted six-channel scaler saved in `har6/results/crossds/gravity/scalers.json` to both datasets. Channel order: 0 `vertical_linear_acc`, 1 `horizontal_linear_acc_mag`, 2 `total_acc_mag_minus_1`, 3 `vertical_gyro`, 4 `horizontal_gyro_mag`, 5 `gyro_mag`.

### UCI test — unscaled gravity features

Windows: WALKING=496, WALKING_UPSTAIRS=471, WALKING_DOWNSTAIRS=420, SITTING=491, STANDING=532, LAYING=537

| channel | WALKING | WALKING_UPSTAIRS | WALKING_DOWNSTAIRS | SITTING | STANDING | LAYING |
|---|---:|---:|---:|---:|---:|---:|
| vertical_linear_acc | 0.0322 ± 0.2818 [-0.3372, 0.5319] | 0.0500 ± 0.3217 [-0.3321, 0.6597] | 0.0605 ± 0.4122 [-0.4274, 0.8500] | 0.0321 ± 0.1628 [-0.0572, 0.2361] | 0.0301 ± 0.1582 [-0.0525, 0.1914] | 0.0292 ± 0.1534 [-0.0502, 0.1789] |
| horizontal_linear_acc_mag | 0.1787 ± 0.1078 [0.0447, 0.3899] | 0.1787 ± 0.1083 [0.0352, 0.3801] | 0.1713 ± 0.1227 [0.0383, 0.4145] | 0.0152 ± 0.0290 [0.0019, 0.0437] | 0.0189 ± 0.0211 [0.0029, 0.0578] | 0.0123 ± 0.0142 [0.0019, 0.0337] |
| total_acc_mag_minus_1 | 0.0504 ± 0.2342 [-0.2917, 0.4593] | 0.0460 ± 0.2520 [-0.2908, 0.5380] | 0.0416 ± 0.3555 [-0.3921, 0.7506] | 0.0225 ± 0.0106 [-0.0005, 0.0360] | 0.0333 ± 0.0103 [0.0196, 0.0455] | 0.0068 ± 0.0120 [-0.0089, 0.0234] |
| vertical_gyro | -0.0169 ± 0.5066 [-0.8336, 0.7681] | 0.0017 ± 0.6019 [-0.9126, 1.0548] | -0.0788 ± 0.6746 [-1.2677, 0.9212] | -0.0134 ± 0.0607 [-0.1348, 0.0263] | -0.0001 ± 0.1054 [-0.1225, 0.1282] | 0.0053 ± 0.0422 [-0.0357, 0.0657] |
| horizontal_gyro_mag | 0.4616 ± 0.3242 [0.1079, 1.0711] | 0.5350 ± 0.2881 [0.1427, 1.0830] | 0.4854 ± 0.3258 [0.1125, 1.0913] | 0.0479 ± 0.0770 [0.0033, 0.2072] | 0.0394 ± 0.0715 [0.0039, 0.1310] | 0.0492 ± 0.0861 [0.0033, 0.2389] |
| gyro_mag | 0.6624 ± 0.3693 [0.2200, 1.3468] | 0.7697 ± 0.3729 [0.2822, 1.4610] | 0.7876 ± 0.4277 [0.2525, 1.6089] | 0.0574 ± 0.0938 [0.0046, 0.2503] | 0.0726 ± 0.1118 [0.0076, 0.2585] | 0.0568 ± 0.0917 [0.0054, 0.2585] |

### UCI test — after UCI-train scaling

| channel | WALKING | WALKING_UPSTAIRS | WALKING_DOWNSTAIRS | SITTING | STANDING | LAYING |
|---|---:|---:|---:|---:|---:|---:|
| vertical_linear_acc | -0.012 ± 1.062 [-1.403, 1.871] | 0.055 ± 1.212 [-1.384, 2.352] | 0.095 ± 1.553 [-1.743, 3.069] | -0.012 ± 0.613 [-0.348, 0.757] | -0.019 ± 0.596 [-0.331, 0.588] | -0.023 ± 0.578 [-0.322, 0.541] |
| horizontal_linear_acc_mag | 0.720 ± 0.912 [-0.414, 2.508] | 0.720 ± 0.916 [-0.495, 2.424] | 0.657 ± 1.038 [-0.468, 2.716] | -0.663 ± 0.245 [-0.776, -0.423] | -0.633 ± 0.179 [-0.768, -0.303] | -0.688 ± 0.120 [-0.776, -0.507] |
| total_acc_mag_minus_1 | 0.088 ± 1.135 [-1.570, 2.069] | 0.066 ± 1.221 [-1.566, 2.450] | 0.045 ± 1.723 [-2.057, 3.480] | -0.048 ± 0.051 [-0.159, 0.018] | 0.005 ± 0.050 [-0.062, 0.064] | -0.124 ± 0.058 [-0.200, -0.043] |
| vertical_gyro | -0.040 ± 1.190 [-1.958, 1.804] | 0.004 ± 1.414 [-2.144, 2.477] | -0.185 ± 1.584 [-2.978, 2.163] | -0.032 ± 0.142 [-0.317, 0.062] | -0.000 ± 0.248 [-0.288, 0.301] | 0.012 ± 0.099 [-0.084, 0.154] |
| horizontal_gyro_mag | 0.553 ± 0.919 [-0.450, 2.282] | 0.761 ± 0.817 [-0.351, 2.315] | 0.621 ± 0.924 [-0.437, 2.339] | -0.620 ± 0.218 [-0.746, -0.168] | -0.644 ± 0.203 [-0.745, -0.384] | -0.616 ± 0.244 [-0.747, -0.078] |
| gyro_mag | 0.577 ± 0.776 [-0.352, 2.016] | 0.803 ± 0.784 [-0.222, 2.256] | 0.840 ± 0.899 [-0.284, 2.566] | -0.694 ± 0.197 [-0.805, -0.289] | -0.662 ± 0.235 [-0.799, -0.271] | -0.695 ± 0.193 [-0.803, -0.271] |

### MotionSense — unscaled gravity features

Windows: WALKING=5046, WALKING_UPSTAIRS=2121, WALKING_DOWNSTAIRS=1726, SITTING=5072, STANDING=4565

| channel | WALKING | WALKING_UPSTAIRS | WALKING_DOWNSTAIRS | SITTING | STANDING |
|---|---:|---:|---:|---:|---:|
| vertical_linear_acc | -0.0016 ± 0.4954 [-0.7916, 0.7628] | -0.0083 ± 0.3816 [-0.6169, 0.5715] | -0.0073 ± 0.4509 [-0.6508, 0.7756] | -0.0004 ± 0.0100 [-0.0066, 0.0061] | -0.0016 ± 0.0149 [-0.0187, 0.0117] |
| horizontal_linear_acc_mag | 0.3688 ± 0.2946 [0.0680, 0.9369] | 0.3145 ± 0.2213 [0.0667, 0.7358] | 0.3190 ± 0.2280 [0.0688, 0.7430] | 0.0113 ± 0.0224 [0.0009, 0.0401] | 0.0360 ± 0.0511 [0.0027, 0.1424] |
| total_acc_mag_minus_1 | 0.1090 ± 0.5012 [-0.6205, 0.9410] | 0.0542 ± 0.3581 [-0.4584, 0.6424] | 0.0728 ± 0.4416 [-0.5312, 0.8575] | 0.0031 ± 0.0096 [-0.0066, 0.0127] | 0.0064 ± 0.0134 [-0.0067, 0.0201] |
| vertical_gyro | -0.0152 ± 1.3508 [-2.1441, 2.2207] | -0.3824 ± 1.2099 [-2.3870, 1.6262] | 0.4145 ± 1.2398 [-1.3961, 2.6070] | 0.0001 ± 0.0347 [-0.0227, 0.0221] | 0.0011 ± 0.1494 [-0.2083, 0.2038] |
| horizontal_gyro_mag | 1.5205 ± 0.9508 [0.2721, 3.3018] | 1.4634 ± 0.9900 [0.2687, 3.3143] | 1.2820 ± 0.9236 [0.2389, 3.2142] | 0.0199 ± 0.0480 [0.0011, 0.0734] | 0.0509 ± 0.0890 [0.0034, 0.1876] |
| gyro_mag | 1.9750 ± 1.0678 [0.5394, 3.8880] | 1.8691 ± 1.1126 [0.4650, 3.9339] | 1.7454 ± 1.0765 [0.4523, 3.8229] | 0.0245 ± 0.0575 [0.0018, 0.0870] | 0.1048 ± 0.1478 [0.0074, 0.3685] |

### MotionSense — after UCI-train scaling

| channel | WALKING | WALKING_UPSTAIRS | WALKING_DOWNSTAIRS | SITTING | STANDING |
|---|---:|---:|---:|---:|---:|
| vertical_linear_acc | -0.139 ± 1.866 [-3.115, 2.741] | -0.164 ± 1.437 [-2.457, 2.020] | -0.160 ± 1.698 [-2.584, 2.789] | -0.135 ± 0.038 [-0.158, -0.110] | -0.139 ± 0.056 [-0.203, -0.089] |
| horizontal_linear_acc_mag | 2.329 ± 2.493 [-0.217, 7.137] | 1.870 ± 1.873 [-0.228, 5.435] | 1.908 ± 1.929 [-0.210, 5.496] | -0.696 ± 0.190 [-0.785, -0.452] | -0.487 ± 0.432 [-0.770, 0.413] |
| total_acc_mag_minus_1 | 0.371 ± 2.428 [-3.163, 4.403] | 0.106 ± 1.735 [-2.378, 2.956] | 0.196 ± 2.140 [-2.730, 3.998] | -0.142 ± 0.046 [-0.188, -0.095] | -0.126 ± 0.065 [-0.189, -0.059] |
| vertical_gyro | -0.036 ± 3.172 [-5.036, 5.215] | -0.898 ± 2.841 [-5.606, 3.819] | 0.973 ± 2.912 [-3.279, 6.122] | -0.000 ± 0.081 [-0.054, 0.051] | 0.002 ± 0.351 [-0.489, 0.478] |
| horizontal_gyro_mag | 3.556 ± 2.696 [0.016, 8.607] | 3.394 ± 2.807 [0.006, 8.642] | 2.879 ± 2.619 [-0.078, 8.359] | -0.699 ± 0.136 [-0.753, -0.548] | -0.611 ± 0.252 [-0.746, -0.224] |
| gyro_mag | 3.336 ± 2.244 [0.319, 7.356] | 3.113 ± 2.338 [0.162, 7.453] | 2.853 ± 2.262 [0.136, 7.219] | -0.763 ± 0.121 [-0.811, -0.632] | -0.595 ± 0.311 [-0.799, -0.040] |

### What the channel comparison shows

Before scaling, MotionSense walking activities are substantially larger than UCI walking in the motion channels: `horizontal_linear_acc_mag` means are 0.3145–0.3688 g (UCI 0.1713–0.1787 g), `gyro_mag` means are 1.7454–1.9750 (UCI 0.6624–0.7876), and `vertical_gyro` SD is 1.21–1.35 (UCI 0.51–0.67). In contrast, static MotionSense `vertical_linear_acc` is much quieter than UCI static (SD 0.0100–0.0149 g vs 0.1534–0.1628 g), while `total_acc_mag_minus_1` SD is similar in raw units (MotionSense static 0.0096–0.0134 g; UCI static 0.0103–0.0120 g).

After the single UCI-train scaler, UCI test channel means stay near zero and SDs near 1 overall (with activity-dependent spread), whereas MotionSense walking channels are shifted and stretched well outside the UCI-scaler range: scaled walking means reach +3.56 SD (`horizontal_gyro_mag`) and walking SDs reach 3.17 (`vertical_gyro`), compared with UCI walking SDs of roughly 0.78–1.72. Static MotionSense channels are mostly compressed (for example scaled `vertical_linear_acc` SD 0.038–0.056 vs UCI static 0.578–0.613). This is a descriptive distribution mismatch, not a preprocessing intervention; it is consistent with the weak MotionSense walking and static recalls above.

## 3. Random 3D rotation invariance test

A single proper random rotation `R` was generated with fixed seed 20261231 (det = 1.000000000000, max orthogonality error = 4.44e-16) and applied to both acceleration and gyro of every complete recording/segment using row-vector convention `v' = v @ R.T`. Features were rebuilt with the existing code and compared in original feature units (an absolute tolerance of 1e-5 is used as the pass threshold).

| dataset / stage | segments or recordings / windows | elements | max absolute diff | max scaled-equivalent | elements > 1e-5 | windows affected | pass |
|---|---:|---:|---:|---:|---:|---:|---|
| UCI train — complete segments, raw rotation | 600 / 7352 | 5646336 | 4.768e-07 | 1.352e-06 | 0 | 0 | PASS |
| UCI test — complete segments, raw rotation | 257 / 2947 | 2263296 | 2.384e-07 | 1.009e-06 | 0 | 0 | PASS |
| MotionSense — gravity transform on already-preprocessed complete recordings | 312 / 18530 | 14231040 | 7.451e-09 | 2.807e-08 | 0 | 0 | PASS |
| MotionSense — raw complete recordings through existing preprocessing | 312 / 18530 | 14231040 | 2.430e+00 | 1.423e+01 | 14128814 | 18530 | FAIL |
| MotionSense — low-pass-only diagnostic isolation (no median) | 312 / 18530 | 14231040 | 9.537e-07 | 4.035e-06 | 0 | 0 | PASS |

*UCI:* both UCI train and test complete segments pass at the numerical precision floor (max 4.77e-07; no element > 1e-5).

*MotionSense:* the gravity-aligned feature transform itself is rotation invariant on a complete preprocessed recording (max 7.45e-09), but the full raw-recording pipeline including the existing Phase 1 channel-wise 3-sample median filter is **not** rotation invariant: 14128814 feature elements across 18530 of 18530 windows change by more than 1e-5, with maximum 2.4302 (per-channel maxima: vertical_linear_acc=2.1528, horizontal_linear_acc_mag=1.6817, total_acc_mag_minus_1=1.7085, vertical_gyro=2.4302, horizontal_gyro_mag=2.3609, gyro_mag=2.2210). Skipping only the median filter (keeping the causal 20 Hz low-pass and gravity features) restores invariance to max 9.54e-07, isolating the median filter as the cause. Preprocessing was not modified.

Pipeline identity check: rebuilt unrotated MotionSense features match the saved Phase 2 feature array exactly (max difference 0.00e+00; 18530 windows).

## 4. Training vs MotionSense evaluation consistency

Overall: **PASS**.

| check | result | evidence |
|---|---|---|
| Feature channel order | **PASS** | `FEATURE_CHANNELS` = scaler JSON = feature report = reloaded scaler; manual formula recomputation matches function output (max diff 0.00e+00). |
| Scaler fit identity | **PASS** | Saved scaler equals fresh fit on UCI official train features (mean max diff 0.00e+00, scale max diff 0.00e+00); same saved scaler applied to MotionSense (max apply diff 0.00e+00). |
| Calibration provenance | **PASS** | 200 indices match fresh UCI-train stratified calibration indices exactly; all lie in the 7352 UCI training windows (not MotionSense). |
| Class indices | **PASS** | UCI `activity_labels.txt` matches `config.ACTIVITIES` order ['WALKING', 'WALKING_UPSTAIRS', 'WALKING_DOWNSTAIRS', 'SITTING', 'STANDING', 'LAYING']; MotionSense mapping wlk/ups/dws/sit/std -> 0/1/2/3/4; no true LAYING in MotionSense. |
| Model input/output shapes | **PASS** | 50 manifests checked: inputs [1, 128, 6], outputs [1, 6]. |
| Gravity filter initialization | **PASS** | Same module-level 3rd-order 0.3 Hz Butterworth SOS used by both datasets; `sosfilt` default equals explicit zero initial state (max diff 0.00e+00); fresh zero state per 600 UCI-train segments, 257 UCI-test segments, and 312 MotionSense recordings. |

The MotionSense path has its own existing Phase 1 preprocessing before the shared gravity filter: a 3-sample median filter then a causal 3rd-order 20 Hz Butterworth low-pass, also initialized to zero per recording (default vs explicit zero-state max diff 0.00e+00). The gravity filter coefficients, order, cutoff, causal one-pass behavior and zero restart state match between UCI training and MotionSense evaluation.

## 5. UCI SITTING vs STANDING vs LAYING F1 and total acceleration magnitude minus 1

### Phase 2 UCI 6-class F1 for the three postures

| model | precision | SITTING F1 | STANDING F1 | LAYING F1 |
|---|---|---:|---:|---:|
| dws_cnn | float32 | 0.6653 ± 0.0088 | 0.8622 ± 0.0072 | 0.8335 ± 0.0038 |
| dws_cnn | int8 | 0.6366 ± 0.0331 | 0.8614 ± 0.0100 | 0.8297 ± 0.0150 |
| res_se_cnn | float32 | 0.7054 ± 0.0075 | 0.8959 ± 0.0041 | 0.8451 ± 0.0038 |
| res_se_cnn | int8 | 0.6755 ± 0.0133 | 0.8789 ± 0.0071 | 0.8497 ± 0.0054 |
| cnn_gru | float32 | 0.6856 ± 0.0039 | 0.8853 ± 0.0043 | 0.8361 ± 0.0029 |
| cnn_gru | int8 | 0.6659 ± 0.0086 | 0.8751 ± 0.0046 | 0.8346 ± 0.0054 |
| dilated_tcn | float32 | 0.7694 ± 0.0155 | 0.9301 ± 0.0029 | 0.8446 ± 0.0076 |
| dilated_tcn | int8 | 0.7280 ± 0.0229 | 0.9056 ± 0.0121 | 0.8252 ± 0.0308 |
| ms_dws_tcn | float32 | 0.7398 ± 0.0157 | 0.9139 ± 0.0113 | 0.8453 ± 0.0144 |
| ms_dws_tcn | int8 | 0.6695 ± 0.0614 | 0.8725 ± 0.0315 | 0.8445 ± 0.0123 |

### `total_acc_mag_minus_1` by posture (UCI test features, raw g and UCI-scaled)

| posture | windows | subjects | window mean ± SD (g) | 5th–95th pct (g) | UCI-scaled mean ± SD | subject-mean ± SD (g) |
|---|---:|---:|---:|---:|---:|---:|
| SITTING | 491 | 9 | 0.0225 ± 0.0106 | [-0.0005, 0.0360] | -0.0476 ± 0.0514 | 0.0225 ± 0.0042 |
| STANDING | 532 | 9 | 0.0333 ± 0.0103 | [0.0196, 0.0455] | 0.0049 ± 0.0501 | 0.0331 ± 0.0050 |
| LAYING | 537 | 9 | 0.0068 ± 0.0120 | [-0.0089, 0.0234] | -0.1238 ± 0.0583 | 0.0061 ± 0.0082 |

Window-level distributions overlap materially (see 5th–95th percentiles), but the posture effect is consistent at the subject level (n = 9 UCI test subjects): Friedman χ² = 18.0000, p = 0.00012341, Kendall's W = 1.0000.

| subject-level pair | mean diff (g) | SD diff (g) | Cohen's dz | paired t p (Holm) | Wilcoxon p (Holm) | direction |
|---|---:|---:|---:|---:|---:|---|
| SITTING - STANDING | -0.0106 | 0.0048 | -2.220 | 0.00031783 | 0.011719 | 0/9 positive, 9/9 negative |
| SITTING - LAYING | +0.0164 | 0.0089 | +1.839 | 0.00056219 | 0.011719 | 9/9 positive, 0/9 negative |
| STANDING - LAYING | +0.0270 | 0.0102 | +2.657 | 0.0001345 | 0.011719 | 9/9 positive, 0/9 negative |

**Answer to whether `total_acc_mag_minus_1` differs between postures: yes, but the effect is small in absolute g.** Subject-level means are ordered STANDING > SITTING > LAYING in all 9/9 UCI test subjects, with STANDING–LAYING = +0.0270 g, SITTING–LAYING = +0.0164 g, and SITTING–STANDING = -0.0106 g. The three posture pairs are statistically significant under both paired tests after Holm correction, but the distributions overlap (window SD ≈ 0.010–0.012 g and 5th–95th ranges span roughly 0.02–0.045 g). This is a descriptive association on UCI test features, not a causal claim or a tuning result.

## Artifacts

* This report: `har6/results/crossds/phase2/diagnosis/SUMMARY.md`.
* Tables: `recall_per_seed.csv`, `recall_summary.csv`, `confusion_matrices_per_seed.json`, `confusion_matrices_mean.json`, `activity_channel_stats.csv`, `posture_acc_mag_minus1_stats.csv`, `posture_subject_means.csv`, `posture_pairwise_tests.csv`, `uci_posture_f1_per_seed.csv`, `uci_posture_f1_summary.csv`.
* Tests/checks: `invariance_test.json`, `consistency_checks.json`, `posture_comparison_tests.json`, `diagnosis_summary.json`.
* Code: `har6/crossds/phase2_diagnosis.py` (read-only; no training/tuning/preprocessing changes).
