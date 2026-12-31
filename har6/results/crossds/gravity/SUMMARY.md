# HAR6 cross-dataset evaluation ? Phase 2 (gravity-aligned)

Gravity-aligned six-channel features, baseline-only recipe (no stats branch, class weight 1.0, no bias), five canonical architectures, seeds 42-46, float32 and int8.

Features: vertical linear acceleration, horizontal linear acceleration magnitude, total acceleration magnitude minus 1, vertical gyro, horizontal gyro magnitude, gyro magnitude.

Gravity estimate: causal 3rd-order Butterworth 0.3 Hz low-pass. New scaler and int8 calibration fit on UCI training subjects only. No post-hoc orientation rotation is applied in Phase 2.

All metrics are mean ? SD over seeds 42-46. MotionSense has no true LAYING windows; predicted LAYING counts as an error and the six outputs remain unmasked.

## 5-class results: MotionSense

### float32

| model | accuracy | 5-class macro F1 | S/St macro F1 | SITTING F1 | STANDING F1 | LAYING pred rate |
|---|---:|---:|---:|---:|---:|---:|
| dws_cnn | 0.1698 ± 0.0101 | 0.2111 ± 0.0154 | 0.0115 ± 0.0105 | 0.0017 ± 0.0024 | 0.0213 ± 0.0192 | 50.74 ± 0.98% |
| res_se_cnn | 0.1830 ± 0.0203 | 0.2273 ± 0.0284 | 0.0930 ± 0.0279 | 0.0002 ± 0.0004 | 0.1858 ± 0.0557 | 48.74 ± 1.08% |
| cnn_gru | 0.2021 ± 0.0140 | 0.2613 ± 0.0202 | 0.0878 ± 0.0206 | 0.0054 ± 0.0018 | 0.1702 ± 0.0423 | 46.38 ± 0.96% |
| dilated_tcn | 0.1635 ± 0.0252 | 0.1974 ± 0.0243 | 0.0842 ± 0.0698 | 0.0779 ± 0.1260 | 0.0904 ± 0.0478 | 43.72 ± 4.28% |
| ms_dws_tcn | 0.1932 ± 0.0121 | 0.2480 ± 0.0198 | 0.0992 ± 0.0335 | 0.0445 ± 0.0707 | 0.1538 ± 0.0945 | 48.50 ± 0.99% |

### int8

| model | accuracy | 5-class macro F1 | S/St macro F1 | SITTING F1 | STANDING F1 | LAYING pred rate |
|---|---:|---:|---:|---:|---:|---:|
| dws_cnn | 0.1738 ± 0.0150 | 0.2167 ± 0.0211 | 0.0122 ± 0.0109 | 0.0019 ± 0.0023 | 0.0226 ± 0.0201 | 50.54 ± 1.08% |
| res_se_cnn | 0.1836 ± 0.0243 | 0.2318 ± 0.0313 | 0.0920 ± 0.0229 | 0.0003 ± 0.0004 | 0.1837 ± 0.0459 | 48.78 ± 0.93% |
| cnn_gru | 0.2071 ± 0.0158 | 0.2666 ± 0.0223 | 0.0898 ± 0.0223 | 0.0063 ± 0.0023 | 0.1734 ± 0.0456 | 46.15 ± 0.94% |
| dilated_tcn | 0.1878 ± 0.0260 | 0.2232 ± 0.0266 | 0.1444 ± 0.0982 | 0.1960 ± 0.1716 | 0.0928 ± 0.0519 | 40.84 ± 4.58% |
| ms_dws_tcn | 0.1917 ± 0.0087 | 0.2468 ± 0.0140 | 0.0844 ± 0.0505 | 0.0032 ± 0.0051 | 0.1655 ± 0.1014 | 48.84 ± 1.70% |

## 5-class results: UCI test (shared subset, true LAYING removed)

### float32

| model | accuracy | 5-class macro F1 | S/St macro F1 | SITTING F1 | STANDING F1 | LAYING pred rate |
|---|---:|---:|---:|---:|---:|---:|
| dws_cnn | 0.8963 ± 0.0048 | 0.9131 ± 0.0044 | 0.7978 ± 0.0093 | 0.7326 ± 0.0120 | 0.8630 ± 0.0077 | 3.68 ± 0.15% |
| res_se_cnn | 0.9147 ± 0.0019 | 0.9294 ± 0.0023 | 0.8351 ± 0.0056 | 0.7699 ± 0.0078 | 0.9004 ± 0.0042 | 3.52 ± 0.20% |
| cnn_gru | 0.8939 ± 0.0060 | 0.9094 ± 0.0058 | 0.8207 ± 0.0052 | 0.7551 ± 0.0063 | 0.8863 ± 0.0041 | 3.68 ± 0.06% |
| dilated_tcn | 0.9355 ± 0.0094 | 0.9502 ± 0.0058 | 0.8881 ± 0.0143 | 0.8431 ± 0.0267 | 0.9330 ± 0.0040 | 3.10 ± 0.92% |
| ms_dws_tcn | 0.9166 ± 0.0039 | 0.9333 ± 0.0038 | 0.8592 ± 0.0120 | 0.7975 ± 0.0170 | 0.9210 ± 0.0086 | 3.88 ± 0.37% |

### int8

| model | accuracy | 5-class macro F1 | S/St macro F1 | SITTING F1 | STANDING F1 | LAYING pred rate |
|---|---:|---:|---:|---:|---:|---:|
| dws_cnn | 0.8916 ± 0.0069 | 0.9075 ± 0.0063 | 0.7829 ± 0.0196 | 0.7038 ± 0.0337 | 0.8620 ± 0.0103 | 3.94 ± 0.54% |
| res_se_cnn | 0.9065 ± 0.0037 | 0.9198 ± 0.0043 | 0.8100 ± 0.0114 | 0.7368 ± 0.0163 | 0.8832 ± 0.0067 | 3.44 ± 0.14% |
| cnn_gru | 0.8891 ± 0.0050 | 0.9035 ± 0.0047 | 0.8068 ± 0.0079 | 0.7370 ± 0.0120 | 0.8765 ± 0.0047 | 3.56 ± 0.23% |
| dilated_tcn | 0.9285 ± 0.0076 | 0.9407 ± 0.0075 | 0.8640 ± 0.0183 | 0.8173 ± 0.0267 | 0.9108 ± 0.0121 | 2.61 ± 0.56% |
| ms_dws_tcn | 0.8980 ± 0.0189 | 0.9109 ± 0.0204 | 0.8027 ± 0.0514 | 0.7193 ± 0.0792 | 0.8862 ± 0.0245 | 3.79 ± 0.65% |

## Per-class F1 (5-class)

### MotionSense

#### float32

| model | WALKING | UPSTAIRS | DOWNSTAIRS | SITTING | STANDING |
|---|---:|---:|---:|---:|---:|
| dws_cnn | 0.1659 ± 0.0973 | 0.4377 ± 0.0301 | 0.4290 ± 0.0442 | 0.0017 ± 0.0024 | 0.0213 ± 0.0192 |
| res_se_cnn | 0.0895 ± 0.0560 | 0.4597 ± 0.0393 | 0.4014 ± 0.0309 | 0.0002 ± 0.0004 | 0.1858 ± 0.0557 |
| cnn_gru | 0.2707 ± 0.0808 | 0.4899 ± 0.0206 | 0.3702 ± 0.0221 | 0.0054 ± 0.0018 | 0.1702 ± 0.0423 |
| dilated_tcn | 0.0481 ± 0.0485 | 0.3852 ± 0.0558 | 0.3852 ± 0.0586 | 0.0779 ± 0.1260 | 0.0904 ± 0.0478 |
| ms_dws_tcn | 0.1424 ± 0.0724 | 0.4719 ± 0.0686 | 0.4272 ± 0.0900 | 0.0445 ± 0.0707 | 0.1538 ± 0.0945 |

#### int8

| model | WALKING | UPSTAIRS | DOWNSTAIRS | SITTING | STANDING |
|---|---:|---:|---:|---:|---:|
| dws_cnn | 0.1817 ± 0.1142 | 0.4262 ± 0.0219 | 0.4510 ± 0.0522 | 0.0019 ± 0.0023 | 0.0226 ± 0.0201 |
| res_se_cnn | 0.1009 ± 0.0556 | 0.4686 ± 0.0634 | 0.4056 ± 0.0724 | 0.0003 ± 0.0004 | 0.1837 ± 0.0459 |
| cnn_gru | 0.2721 ± 0.0800 | 0.4909 ± 0.0279 | 0.3905 ± 0.0287 | 0.0063 ± 0.0023 | 0.1734 ± 0.0456 |
| dilated_tcn | 0.0470 ± 0.0448 | 0.3783 ± 0.0408 | 0.4019 ± 0.0678 | 0.1960 ± 0.1716 | 0.0928 ± 0.0519 |
| ms_dws_tcn | 0.1487 ± 0.0739 | 0.4617 ± 0.0807 | 0.4551 ± 0.1046 | 0.0032 ± 0.0051 | 0.1655 ± 0.1014 |

### UCI test (shared 5-class subset)

#### float32

| model | WALKING | UPSTAIRS | DOWNSTAIRS | SITTING | STANDING |
|---|---:|---:|---:|---:|---:|
| dws_cnn | 0.9889 ± 0.0080 | 0.9850 ± 0.0069 | 0.9959 ± 0.0037 | 0.7326 ± 0.0120 | 0.8630 ± 0.0077 |
| res_se_cnn | 0.9907 ± 0.0025 | 0.9897 ± 0.0024 | 0.9964 ± 0.0019 | 0.7699 ± 0.0078 | 0.9004 ± 0.0042 |
| cnn_gru | 0.9719 ± 0.0081 | 0.9567 ± 0.0106 | 0.9767 ± 0.0051 | 0.7551 ± 0.0063 | 0.8863 ± 0.0041 |
| dilated_tcn | 0.9901 ± 0.0044 | 0.9884 ± 0.0039 | 0.9962 ± 0.0033 | 0.8431 ± 0.0267 | 0.9330 ± 0.0040 |
| ms_dws_tcn | 0.9791 ± 0.0081 | 0.9763 ± 0.0083 | 0.9928 ± 0.0024 | 0.7975 ± 0.0170 | 0.9210 ± 0.0086 |

#### int8

| model | WALKING | UPSTAIRS | DOWNSTAIRS | SITTING | STANDING |
|---|---:|---:|---:|---:|---:|
| dws_cnn | 0.9897 ± 0.0079 | 0.9860 ± 0.0068 | 0.9959 ± 0.0031 | 0.7038 ± 0.0337 | 0.8620 ± 0.0103 |
| res_se_cnn | 0.9911 ± 0.0032 | 0.9907 ± 0.0026 | 0.9971 ± 0.0020 | 0.7368 ± 0.0163 | 0.8832 ± 0.0067 |
| cnn_gru | 0.9711 ± 0.0088 | 0.9561 ± 0.0090 | 0.9767 ± 0.0029 | 0.7370 ± 0.0120 | 0.8765 ± 0.0047 |
| dilated_tcn | 0.9903 ± 0.0041 | 0.9886 ± 0.0037 | 0.9964 ± 0.0028 | 0.8173 ± 0.0267 | 0.9108 ± 0.0121 |
| ms_dws_tcn | 0.9791 ± 0.0081 | 0.9769 ± 0.0092 | 0.9931 ± 0.0027 | 0.7193 ± 0.0792 | 0.8862 ± 0.0245 |

## UCI test vs MotionSense (same five shared classes)

| model | precision | metric | MotionSense | UCI test (5) | delta UCI?Motion |
|---|---|---|---:|---:|---:|
| dws_cnn | float32 | accuracy | 0.1698 ± 0.0101 | 0.8963 ± 0.0048 | +0.7264 |
| dws_cnn | float32 | laying_pred_rate | 0.5074 ± 0.0098 | 0.0368 ± 0.0015 | -0.4707 |
| dws_cnn | float32 | macro_f1 | 0.2111 ± 0.0154 | 0.9131 ± 0.0044 | +0.7020 |
| dws_cnn | float32 | sitting_f1 | 0.0017 ± 0.0024 | 0.7326 ± 0.0120 | +0.7309 |
| dws_cnn | float32 | standing_f1 | 0.0213 ± 0.0192 | 0.8630 ± 0.0077 | +0.8417 |
| dws_cnn | float32 | static_macro_f1 | 0.0115 ± 0.0105 | 0.7978 ± 0.0093 | +0.7863 |
| res_se_cnn | float32 | accuracy | 0.1830 ± 0.0203 | 0.9147 ± 0.0019 | +0.7317 |
| res_se_cnn | float32 | laying_pred_rate | 0.4874 ± 0.0108 | 0.0352 ± 0.0020 | -0.4522 |
| res_se_cnn | float32 | macro_f1 | 0.2273 ± 0.0284 | 0.9294 ± 0.0023 | +0.7021 |
| res_se_cnn | float32 | sitting_f1 | 0.0002 ± 0.0004 | 0.7699 ± 0.0078 | +0.7696 |
| res_se_cnn | float32 | standing_f1 | 0.1858 ± 0.0557 | 0.9004 ± 0.0042 | +0.7146 |
| res_se_cnn | float32 | static_macro_f1 | 0.0930 ± 0.0279 | 0.8351 ± 0.0056 | +0.7421 |
| cnn_gru | float32 | accuracy | 0.2021 ± 0.0140 | 0.8939 ± 0.0060 | +0.6917 |
| cnn_gru | float32 | laying_pred_rate | 0.4638 ± 0.0096 | 0.0368 ± 0.0006 | -0.4271 |
| cnn_gru | float32 | macro_f1 | 0.2613 ± 0.0202 | 0.9094 ± 0.0058 | +0.6481 |
| cnn_gru | float32 | sitting_f1 | 0.0054 ± 0.0018 | 0.7551 ± 0.0063 | +0.7497 |
| cnn_gru | float32 | standing_f1 | 0.1702 ± 0.0423 | 0.8863 ± 0.0041 | +0.7161 |
| cnn_gru | float32 | static_macro_f1 | 0.0878 ± 0.0206 | 0.8207 ± 0.0052 | +0.7329 |
| dilated_tcn | float32 | accuracy | 0.1635 ± 0.0252 | 0.9355 ± 0.0094 | +0.7720 |
| dilated_tcn | float32 | laying_pred_rate | 0.4372 ± 0.0428 | 0.0310 ± 0.0092 | -0.4062 |
| dilated_tcn | float32 | macro_f1 | 0.1974 ± 0.0243 | 0.9502 ± 0.0058 | +0.7528 |
| dilated_tcn | float32 | sitting_f1 | 0.0779 ± 0.1260 | 0.8431 ± 0.0267 | +0.7652 |
| dilated_tcn | float32 | standing_f1 | 0.0904 ± 0.0478 | 0.9330 ± 0.0040 | +0.8426 |
| dilated_tcn | float32 | static_macro_f1 | 0.0842 ± 0.0698 | 0.8881 ± 0.0143 | +0.8039 |
| ms_dws_tcn | float32 | accuracy | 0.1932 ± 0.0121 | 0.9166 ± 0.0039 | +0.7234 |
| ms_dws_tcn | float32 | laying_pred_rate | 0.4850 ± 0.0099 | 0.0388 ± 0.0037 | -0.4462 |
| ms_dws_tcn | float32 | macro_f1 | 0.2480 ± 0.0198 | 0.9333 ± 0.0038 | +0.6854 |
| ms_dws_tcn | float32 | sitting_f1 | 0.0445 ± 0.0707 | 0.7975 ± 0.0170 | +0.7529 |
| ms_dws_tcn | float32 | standing_f1 | 0.1538 ± 0.0945 | 0.9210 ± 0.0086 | +0.7672 |
| ms_dws_tcn | float32 | static_macro_f1 | 0.0992 ± 0.0335 | 0.8592 ± 0.0120 | +0.7601 |
| dws_cnn | int8 | accuracy | 0.1738 ± 0.0150 | 0.8916 ± 0.0069 | +0.7178 |
| dws_cnn | int8 | laying_pred_rate | 0.5054 ± 0.0108 | 0.0394 ± 0.0054 | -0.4660 |
| dws_cnn | int8 | macro_f1 | 0.2167 ± 0.0211 | 0.9075 ± 0.0063 | +0.6908 |
| dws_cnn | int8 | sitting_f1 | 0.0019 ± 0.0023 | 0.7038 ± 0.0337 | +0.7020 |
| dws_cnn | int8 | standing_f1 | 0.0226 ± 0.0201 | 0.8620 ± 0.0103 | +0.8394 |
| dws_cnn | int8 | static_macro_f1 | 0.0122 ± 0.0109 | 0.7829 ± 0.0196 | +0.7707 |
| res_se_cnn | int8 | accuracy | 0.1836 ± 0.0243 | 0.9065 ± 0.0037 | +0.7229 |
| res_se_cnn | int8 | laying_pred_rate | 0.4878 ± 0.0093 | 0.0344 ± 0.0014 | -0.4534 |
| res_se_cnn | int8 | macro_f1 | 0.2318 ± 0.0313 | 0.9198 ± 0.0043 | +0.6880 |
| res_se_cnn | int8 | sitting_f1 | 0.0003 ± 0.0004 | 0.7368 ± 0.0163 | +0.7364 |
| res_se_cnn | int8 | standing_f1 | 0.1837 ± 0.0459 | 0.8832 ± 0.0067 | +0.6994 |
| res_se_cnn | int8 | static_macro_f1 | 0.0920 ± 0.0229 | 0.8100 ± 0.0114 | +0.7179 |
| cnn_gru | int8 | accuracy | 0.2071 ± 0.0158 | 0.8891 ± 0.0050 | +0.6820 |
| cnn_gru | int8 | laying_pred_rate | 0.4615 ± 0.0094 | 0.0356 ± 0.0023 | -0.4259 |
| cnn_gru | int8 | macro_f1 | 0.2666 ± 0.0223 | 0.9035 ± 0.0047 | +0.6368 |
| cnn_gru | int8 | sitting_f1 | 0.0063 ± 0.0023 | 0.7370 ± 0.0120 | +0.7308 |
| cnn_gru | int8 | standing_f1 | 0.1734 ± 0.0456 | 0.8765 ± 0.0047 | +0.7031 |
| cnn_gru | int8 | static_macro_f1 | 0.0898 ± 0.0223 | 0.8068 ± 0.0079 | +0.7170 |
| dilated_tcn | int8 | accuracy | 0.1878 ± 0.0260 | 0.9285 ± 0.0076 | +0.7407 |
| dilated_tcn | int8 | laying_pred_rate | 0.4084 ± 0.0458 | 0.0261 ± 0.0056 | -0.3823 |
| dilated_tcn | int8 | macro_f1 | 0.2232 ± 0.0266 | 0.9407 ± 0.0075 | +0.7175 |
| dilated_tcn | int8 | sitting_f1 | 0.1960 ± 0.1716 | 0.8173 ± 0.0267 | +0.6213 |
| dilated_tcn | int8 | standing_f1 | 0.0928 ± 0.0519 | 0.9108 ± 0.0121 | +0.8180 |
| dilated_tcn | int8 | static_macro_f1 | 0.1444 ± 0.0982 | 0.8640 ± 0.0183 | +0.7196 |
| ms_dws_tcn | int8 | accuracy | 0.1917 ± 0.0087 | 0.8980 ± 0.0189 | +0.7063 |
| ms_dws_tcn | int8 | laying_pred_rate | 0.4884 ± 0.0170 | 0.0379 ± 0.0065 | -0.4505 |
| ms_dws_tcn | int8 | macro_f1 | 0.2468 ± 0.0140 | 0.9109 ± 0.0204 | +0.6641 |
| ms_dws_tcn | int8 | sitting_f1 | 0.0032 ± 0.0051 | 0.7193 ± 0.0792 | +0.7161 |
| ms_dws_tcn | int8 | standing_f1 | 0.1655 ± 0.1014 | 0.8862 ± 0.0245 | +0.7206 |
| ms_dws_tcn | int8 | static_macro_f1 | 0.0844 ± 0.0505 | 0.8027 ± 0.0514 | +0.7184 |

## LAYING prediction frequency on MotionSense (true LAYING absent)

| model | precision | predicted LAYING count | predicted LAYING rate |
|---|---|---:|---:|
| dws_cnn | float32 | 9402.6 ? 181.7 | 50.74% ? 0.98% |
| res_se_cnn | float32 | 9030.8 ? 200.0 | 48.74% ? 1.08% |
| cnn_gru | float32 | 8594.6 ? 178.4 | 46.38% ? 0.96% |
| dilated_tcn | float32 | 8100.8 ? 792.5 | 43.72% ? 4.28% |
| ms_dws_tcn | float32 | 8987.0 ? 182.7 | 48.50% ? 0.99% |
| dws_cnn | int8 | 9365.2 ? 200.1 | 50.54% ? 1.08% |
| res_se_cnn | int8 | 9039.0 ? 172.2 | 48.78% ? 0.93% |
| cnn_gru | int8 | 8551.2 ? 174.4 | 46.15% ? 0.94% |
| dilated_tcn | int8 | 7568.4 ? 848.2 | 40.84% ? 4.58% |
| ms_dws_tcn | int8 | 9050.6 ? 315.1 | 48.84% ? 1.70% |

## 4-class results (SITTING and STANDING merged)

**Clearly labelled 4-class result:** SITTING and STANDING are merged into one `SITTING+STANDING` class, giving four true classes (WALKING, WALKING_UPSTAIRS, WALKING_DOWNSTAIRS, SITTING+STANDING). UCI uses the same shared subset with true LAYING removed. All six model outputs remain unmasked: a predicted LAYING is an error, not a fifth true class.

### 4-class results: MotionSense

#### float32

| model | 4-class accuracy | 4-class macro F1 | SITTING+STANDING F1 | LAYING pred rate |
|---|---:|---:|---:|---:|
| dws_cnn | 0.1757 ± 0.0152 | 0.2663 ± 0.0221 | 0.0327 ± 0.0373 | 50.74 ± 0.98% |
| res_se_cnn | 0.1853 ± 0.0218 | 0.2629 ± 0.0311 | 0.1010 ± 0.0334 | 48.74 ± 1.08% |
| cnn_gru | 0.2301 ± 0.0143 | 0.3279 ± 0.0211 | 0.1809 ± 0.0328 | 46.38 ± 0.96% |
| dilated_tcn | 0.2184 ± 0.0392 | 0.2710 ± 0.0304 | 0.2655 ± 0.1190 | 43.72 ± 4.28% |
| ms_dws_tcn | 0.1975 ± 0.0099 | 0.2892 ± 0.0267 | 0.1155 ± 0.0364 | 48.50 ± 0.99% |

#### int8

| model | 4-class accuracy | 4-class macro F1 | SITTING+STANDING F1 | LAYING pred rate |
|---|---:|---:|---:|---:|
| dws_cnn | 0.1811 ± 0.0222 | 0.2743 ± 0.0302 | 0.0382 ± 0.0416 | 50.54 ± 1.08% |
| res_se_cnn | 0.1859 ± 0.0255 | 0.2687 ± 0.0355 | 0.0998 ± 0.0284 | 48.78 ± 0.93% |
| cnn_gru | 0.2367 ± 0.0139 | 0.3354 ± 0.0218 | 0.1882 ± 0.0316 | 46.15 ± 0.94% |
| dilated_tcn | 0.2476 ± 0.0323 | 0.2928 ± 0.0163 | 0.3440 ± 0.1166 | 40.84 ± 4.58% |
| ms_dws_tcn | 0.1966 ± 0.0086 | 0.2918 ± 0.0212 | 0.1017 ± 0.0590 | 48.84 ± 1.70% |

### 4-class results: UCI test (shared subset, true LAYING removed)

#### float32

| model | 4-class accuracy | 4-class macro F1 | SITTING+STANDING F1 | LAYING pred rate |
|---|---:|---:|---:|---:|
| dws_cnn | 0.9573 ± 0.0034 | 0.9811 ± 0.0035 | 0.9546 ± 0.0018 | 3.68 ± 0.15% |
| res_se_cnn | 0.9602 ± 0.0014 | 0.9834 ± 0.0006 | 0.9568 ± 0.0025 | 3.52 ± 0.20% |
| cnn_gru | 0.9446 ± 0.0047 | 0.9649 ± 0.0058 | 0.9543 ± 0.0008 | 3.68 ± 0.06% |
| dilated_tcn | 0.9641 ± 0.0101 | 0.9842 ± 0.0046 | 0.9621 ± 0.0116 | 3.10 ± 0.92% |
| ms_dws_tcn | 0.9509 ± 0.0044 | 0.9750 ± 0.0040 | 0.9517 ± 0.0047 | 3.88 ± 0.37% |

#### int8

| model | 4-class accuracy | 4-class macro F1 | SITTING+STANDING F1 | LAYING pred rate |
|---|---:|---:|---:|---:|
| dws_cnn | 0.9550 ± 0.0042 | 0.9807 ± 0.0025 | 0.9513 ± 0.0071 | 3.94 ± 0.54% |
| res_se_cnn | 0.9614 ± 0.0018 | 0.9842 ± 0.0012 | 0.9577 ± 0.0018 | 3.44 ± 0.14% |
| cnn_gru | 0.9456 ± 0.0041 | 0.9649 ± 0.0048 | 0.9559 ± 0.0029 | 3.56 ± 0.23% |
| dilated_tcn | 0.9690 ± 0.0060 | 0.9858 ± 0.0031 | 0.9681 ± 0.0071 | 2.61 ± 0.56% |
| ms_dws_tcn | 0.9519 ± 0.0082 | 0.9754 ± 0.0054 | 0.9528 ± 0.0082 | 3.79 ± 0.65% |

### 4-class per-class F1

#### MotionSense

##### float32

| model | WALKING | UPSTAIRS | DOWNSTAIRS | SITTING+STANDING |
|---|---:|---:|---:|---:|
| dws_cnn | 0.1659 ± 0.0973 | 0.4377 ± 0.0301 | 0.4290 ± 0.0442 | 0.0327 ± 0.0373 |
| res_se_cnn | 0.0895 ± 0.0560 | 0.4597 ± 0.0393 | 0.4014 ± 0.0309 | 0.1010 ± 0.0334 |
| cnn_gru | 0.2707 ± 0.0808 | 0.4899 ± 0.0206 | 0.3702 ± 0.0221 | 0.1809 ± 0.0328 |
| dilated_tcn | 0.0481 ± 0.0485 | 0.3852 ± 0.0558 | 0.3852 ± 0.0586 | 0.2655 ± 0.1190 |
| ms_dws_tcn | 0.1424 ± 0.0724 | 0.4719 ± 0.0686 | 0.4272 ± 0.0900 | 0.1155 ± 0.0364 |

##### int8

| model | WALKING | UPSTAIRS | DOWNSTAIRS | SITTING+STANDING |
|---|---:|---:|---:|---:|
| dws_cnn | 0.1817 ± 0.1142 | 0.4262 ± 0.0219 | 0.4510 ± 0.0522 | 0.0382 ± 0.0416 |
| res_se_cnn | 0.1009 ± 0.0556 | 0.4686 ± 0.0634 | 0.4056 ± 0.0724 | 0.0998 ± 0.0284 |
| cnn_gru | 0.2721 ± 0.0800 | 0.4909 ± 0.0279 | 0.3905 ± 0.0287 | 0.1882 ± 0.0316 |
| dilated_tcn | 0.0470 ± 0.0448 | 0.3783 ± 0.0408 | 0.4019 ± 0.0678 | 0.3440 ± 0.1166 |
| ms_dws_tcn | 0.1487 ± 0.0739 | 0.4617 ± 0.0807 | 0.4551 ± 0.1046 | 0.1017 ± 0.0590 |

#### UCI test (shared 4-class subset)

##### float32

| model | WALKING | UPSTAIRS | DOWNSTAIRS | SITTING+STANDING |
|---|---:|---:|---:|---:|
| dws_cnn | 0.9889 ± 0.0080 | 0.9850 ± 0.0069 | 0.9959 ± 0.0037 | 0.9546 ± 0.0018 |
| res_se_cnn | 0.9907 ± 0.0025 | 0.9897 ± 0.0024 | 0.9964 ± 0.0019 | 0.9568 ± 0.0025 |
| cnn_gru | 0.9719 ± 0.0081 | 0.9567 ± 0.0106 | 0.9767 ± 0.0051 | 0.9543 ± 0.0008 |
| dilated_tcn | 0.9901 ± 0.0044 | 0.9884 ± 0.0039 | 0.9962 ± 0.0033 | 0.9621 ± 0.0116 |
| ms_dws_tcn | 0.9791 ± 0.0081 | 0.9763 ± 0.0083 | 0.9928 ± 0.0024 | 0.9517 ± 0.0047 |

##### int8

| model | WALKING | UPSTAIRS | DOWNSTAIRS | SITTING+STANDING |
|---|---:|---:|---:|---:|
| dws_cnn | 0.9897 ± 0.0079 | 0.9860 ± 0.0068 | 0.9959 ± 0.0031 | 0.9513 ± 0.0071 |
| res_se_cnn | 0.9911 ± 0.0032 | 0.9907 ± 0.0026 | 0.9971 ± 0.0020 | 0.9577 ± 0.0018 |
| cnn_gru | 0.9711 ± 0.0088 | 0.9561 ± 0.0090 | 0.9767 ± 0.0029 | 0.9559 ± 0.0029 |
| dilated_tcn | 0.9903 ± 0.0041 | 0.9886 ± 0.0037 | 0.9964 ± 0.0028 | 0.9681 ± 0.0071 |
| ms_dws_tcn | 0.9791 ± 0.0081 | 0.9769 ± 0.0092 | 0.9931 ± 0.0027 | 0.9528 ± 0.0082 |

### 4-class: UCI test vs MotionSense

| model | precision | metric | MotionSense | UCI test (5) | delta UCI?Motion |
|---|---|---|---:|---:|---:|
| dws_cnn | float32 | accuracy | 0.1757 ± 0.0152 | 0.9573 ± 0.0034 | +0.7815 |
| dws_cnn | float32 | laying_pred_rate | 0.5074 ± 0.0098 | 0.0368 ± 0.0015 | -0.4707 |
| dws_cnn | float32 | macro_f1 | 0.2663 ± 0.0221 | 0.9811 ± 0.0035 | +0.7148 |
| dws_cnn | float32 | merged_static_f1 | 0.0327 ± 0.0373 | 0.9546 ± 0.0018 | +0.9219 |
| res_se_cnn | float32 | accuracy | 0.1853 ± 0.0218 | 0.9602 ± 0.0014 | +0.7750 |
| res_se_cnn | float32 | laying_pred_rate | 0.4874 ± 0.0108 | 0.0352 ± 0.0020 | -0.4522 |
| res_se_cnn | float32 | macro_f1 | 0.2629 ± 0.0311 | 0.9834 ± 0.0006 | +0.7205 |
| res_se_cnn | float32 | merged_static_f1 | 0.1010 ± 0.0334 | 0.9568 ± 0.0025 | +0.8558 |
| cnn_gru | float32 | accuracy | 0.2301 ± 0.0143 | 0.9446 ± 0.0047 | +0.7146 |
| cnn_gru | float32 | laying_pred_rate | 0.4638 ± 0.0096 | 0.0368 ± 0.0006 | -0.4271 |
| cnn_gru | float32 | macro_f1 | 0.3279 ± 0.0211 | 0.9649 ± 0.0058 | +0.6370 |
| cnn_gru | float32 | merged_static_f1 | 0.1809 ± 0.0328 | 0.9543 ± 0.0008 | +0.7734 |
| dilated_tcn | float32 | accuracy | 0.2184 ± 0.0392 | 0.9641 ± 0.0101 | +0.7457 |
| dilated_tcn | float32 | laying_pred_rate | 0.4372 ± 0.0428 | 0.0310 ± 0.0092 | -0.4062 |
| dilated_tcn | float32 | macro_f1 | 0.2710 ± 0.0304 | 0.9842 ± 0.0046 | +0.7132 |
| dilated_tcn | float32 | merged_static_f1 | 0.2655 ± 0.1190 | 0.9621 ± 0.0116 | +0.6965 |
| ms_dws_tcn | float32 | accuracy | 0.1975 ± 0.0099 | 0.9509 ± 0.0044 | +0.7534 |
| ms_dws_tcn | float32 | laying_pred_rate | 0.4850 ± 0.0099 | 0.0388 ± 0.0037 | -0.4462 |
| ms_dws_tcn | float32 | macro_f1 | 0.2892 ± 0.0267 | 0.9750 ± 0.0040 | +0.6857 |
| ms_dws_tcn | float32 | merged_static_f1 | 0.1155 ± 0.0364 | 0.9517 ± 0.0047 | +0.8362 |
| dws_cnn | int8 | accuracy | 0.1811 ± 0.0222 | 0.9550 ± 0.0042 | +0.7740 |
| dws_cnn | int8 | laying_pred_rate | 0.5054 ± 0.0108 | 0.0394 ± 0.0054 | -0.4660 |
| dws_cnn | int8 | macro_f1 | 0.2743 ± 0.0302 | 0.9807 ± 0.0025 | +0.7065 |
| dws_cnn | int8 | merged_static_f1 | 0.0382 ± 0.0416 | 0.9513 ± 0.0071 | +0.9131 |
| res_se_cnn | int8 | accuracy | 0.1859 ± 0.0255 | 0.9614 ± 0.0018 | +0.7755 |
| res_se_cnn | int8 | laying_pred_rate | 0.4878 ± 0.0093 | 0.0344 ± 0.0014 | -0.4534 |
| res_se_cnn | int8 | macro_f1 | 0.2687 ± 0.0355 | 0.9842 ± 0.0012 | +0.7155 |
| res_se_cnn | int8 | merged_static_f1 | 0.0998 ± 0.0284 | 0.9577 ± 0.0018 | +0.8579 |
| cnn_gru | int8 | accuracy | 0.2367 ± 0.0139 | 0.9456 ± 0.0041 | +0.7088 |
| cnn_gru | int8 | laying_pred_rate | 0.4615 ± 0.0094 | 0.0356 ± 0.0023 | -0.4259 |
| cnn_gru | int8 | macro_f1 | 0.3354 ± 0.0218 | 0.9649 ± 0.0048 | +0.6295 |
| cnn_gru | int8 | merged_static_f1 | 0.1882 ± 0.0316 | 0.9559 ± 0.0029 | +0.7677 |
| dilated_tcn | int8 | accuracy | 0.2476 ± 0.0323 | 0.9690 ± 0.0060 | +0.7214 |
| dilated_tcn | int8 | laying_pred_rate | 0.4084 ± 0.0458 | 0.0261 ± 0.0056 | -0.3823 |
| dilated_tcn | int8 | macro_f1 | 0.2928 ± 0.0163 | 0.9858 ± 0.0031 | +0.6931 |
| dilated_tcn | int8 | merged_static_f1 | 0.3440 ± 0.1166 | 0.9681 ± 0.0071 | +0.6241 |
| ms_dws_tcn | int8 | accuracy | 0.1966 ± 0.0086 | 0.9519 ± 0.0082 | +0.7552 |
| ms_dws_tcn | int8 | laying_pred_rate | 0.4884 ± 0.0170 | 0.0379 ± 0.0065 | -0.4505 |
| ms_dws_tcn | int8 | macro_f1 | 0.2918 ± 0.0212 | 0.9754 ± 0.0054 | +0.6837 |
| ms_dws_tcn | int8 | merged_static_f1 | 0.1017 ± 0.0590 | 0.9528 ± 0.0082 | +0.8511 |

## UCI full six-class test set

Reported in `uci6_per_run.csv`; these metrics include true LAYING.

## Artifacts

* `gravity_feature_report.md` / `.json` ? segment reconstruction, gravity diagnostics, unscaled feature statistics.
* `scalers.json` ? new feature scaler fit on UCI training subjects.
* `calibration_indices.json` ? int8 calibration windows from UCI train.
* `runs/` ? per-model/seed metrics, histories, float32/int8 TFLite.
* `predictions/` ? UCI test and MotionSense label predictions.
* `per_run.csv`, `summary.csv` ? five-class per-run and seed summary.
* `per_run_4class.csv`, `summary_4class.csv` ? clearly labelled 4-class (SITTING+STANDING merged) per-run and seed summary.
* `uci_vs_motionsense.csv`, `uci_vs_motionsense_4class.csv` ? 5-class and 4-class UCI/MotionSense comparisons.
* `uci6_per_run.csv` ? full six-class UCI test metrics per run.
* `per_subject.csv`, `per_subject_summary.csv`, `per_subject_scores.md` ? per-subject mean ? SD over seeds (5-class).
* `laying_predictions.csv`, `laying_predictions_detail.csv` ? LAYING prediction frequency and per-true-class breakdown.
* `confusion_matrices*.json`, `confusion_matrices.md` ? 6?6 confusion matrices; `confusion_matrices_4class*` ? 4-class confusion with predicted LAYING as an extra error column.
