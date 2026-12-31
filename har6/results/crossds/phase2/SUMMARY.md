# HAR6 cross-dataset evaluation — Phase 2 (gravity-aligned)

**Design timing:** Phase 2 was designed **after seeing the Phase 1 MotionSense results**. It is therefore an exploratory/post-hoc extension with respect to MotionSense, not a pre-registered comparison. No tuning, retraining, or preprocessing changes were made based on the Phase 2 results.

**Protocol:** gravity-aligned six-channel features, baseline-only recipe (no stats branch, class weight 1.0, no bias), five canonical architectures (dws_cnn, res_se_cnn, cnn_gru, dilated_tcn, ms_dws_tcn), seeds 42–46, float32 and int8. The post-hoc orientation rotation from the Phase 1 diagnostic is **not** applied in Phase 2.

Features (6): vertical linear acceleration, horizontal linear acceleration magnitude, total acceleration magnitude minus 1, vertical gyro, horizontal gyro magnitude, gyro magnitude. Gravity estimate: causal 3rd-order Butterworth 0.3 Hz low-pass at 50 Hz. UCI windows were reconstructed into continuous subject/label segments with exact overlap validation (max continuous overlap difference 0.0 for train and test); MotionSense used the Phase 1 recording preprocessing and windowing. The new six-channel scaler and 200-window int8 calibration set were fit on UCI official training subjects only.

**Windows:** MotionSense = 18,530 windows from 312 recordings / 24 subjects; UCI test = 2,947 windows / 9 subjects, with 2,410 shared-class windows after removing true LAYING. All comparisons below use the same respective windows as Phase 1.

**Unmasked outputs:** models keep all six outputs. On MotionSense, true LAYING never occurs; a predicted LAYING is counted as an error and its frequency is reported. On UCI 5-class/4-class subsets, true LAYING windows are removed, but predicted LAYING remains unmasked and counts as an error.

Gravity-feature diagnostics gate: **PASS** (mean estimated gravity magnitude: uci_train=0.9589 g, uci_test=0.9558 g, motionsense=0.9891 g).

All uncertainties below are mean ± SD over seeds 42–46 (n = 5 seeds).

## 1. Accuracy and macro-F1

### 5-class results

UCI test uses the shared five-class subset (true LAYING removed); MotionSense has five true classes. Predicted LAYING is an error.

### UCI test — 5 classes

| dataset | precision | model | accuracy (mean ± SD) | macro F1 (mean ± SD) |
|---|---|---|---:|---:|
| uci5 | float32 | dws_cnn | 0.8963 ± 0.0048 | 0.9131 ± 0.0044 |
| uci5 | int8 | dws_cnn | 0.8916 ± 0.0069 | 0.9075 ± 0.0063 |
| uci5 | float32 | res_se_cnn | 0.9147 ± 0.0019 | 0.9294 ± 0.0023 |
| uci5 | int8 | res_se_cnn | 0.9065 ± 0.0037 | 0.9198 ± 0.0043 |
| uci5 | float32 | cnn_gru | 0.8939 ± 0.0060 | 0.9094 ± 0.0058 |
| uci5 | int8 | cnn_gru | 0.8891 ± 0.0050 | 0.9035 ± 0.0047 |
| uci5 | float32 | dilated_tcn | 0.9355 ± 0.0094 | 0.9502 ± 0.0058 |
| uci5 | int8 | dilated_tcn | 0.9285 ± 0.0076 | 0.9407 ± 0.0075 |
| uci5 | float32 | ms_dws_tcn | 0.9166 ± 0.0039 | 0.9333 ± 0.0038 |
| uci5 | int8 | ms_dws_tcn | 0.8980 ± 0.0189 | 0.9109 ± 0.0204 |

### MotionSense — 5 classes

| dataset | precision | model | accuracy (mean ± SD) | macro F1 (mean ± SD) |
|---|---|---|---:|---:|
| motionsense | float32 | dws_cnn | 0.1698 ± 0.0101 | 0.2111 ± 0.0154 |
| motionsense | int8 | dws_cnn | 0.1738 ± 0.0150 | 0.2167 ± 0.0211 |
| motionsense | float32 | res_se_cnn | 0.1830 ± 0.0203 | 0.2273 ± 0.0284 |
| motionsense | int8 | res_se_cnn | 0.1836 ± 0.0243 | 0.2318 ± 0.0313 |
| motionsense | float32 | cnn_gru | 0.2021 ± 0.0140 | 0.2613 ± 0.0202 |
| motionsense | int8 | cnn_gru | 0.2071 ± 0.0158 | 0.2666 ± 0.0223 |
| motionsense | float32 | dilated_tcn | 0.1635 ± 0.0252 | 0.1974 ± 0.0243 |
| motionsense | int8 | dilated_tcn | 0.1878 ± 0.0260 | 0.2232 ± 0.0266 |
| motionsense | float32 | ms_dws_tcn | 0.1932 ± 0.0121 | 0.2480 ± 0.0198 |
| motionsense | int8 | ms_dws_tcn | 0.1917 ± 0.0087 | 0.2468 ± 0.0140 |

### 4-class results (SITTING + STANDING merged)

**Clearly labelled 4-class result:** SITTING and STANDING are merged into one `SITTING+STANDING` true class (WALKING, WALKING_UPSTAIRS, WALKING_DOWNSTAIRS, SITTING+STANDING). UCI uses the same shared subset with true LAYING removed; all six model outputs remain unmasked and predicted LAYING is counted as an error.

### UCI test — 4 classes (SITTING+STANDING merged)

| dataset | precision | model | accuracy (mean ± SD) | macro F1 (mean ± SD) |
|---|---|---|---:|---:|
| uci5 | float32 | dws_cnn | 0.9573 ± 0.0034 | 0.9811 ± 0.0035 |
| uci5 | int8 | dws_cnn | 0.9550 ± 0.0042 | 0.9807 ± 0.0025 |
| uci5 | float32 | res_se_cnn | 0.9602 ± 0.0014 | 0.9834 ± 0.0006 |
| uci5 | int8 | res_se_cnn | 0.9614 ± 0.0018 | 0.9842 ± 0.0012 |
| uci5 | float32 | cnn_gru | 0.9446 ± 0.0047 | 0.9649 ± 0.0058 |
| uci5 | int8 | cnn_gru | 0.9456 ± 0.0041 | 0.9649 ± 0.0048 |
| uci5 | float32 | dilated_tcn | 0.9641 ± 0.0101 | 0.9842 ± 0.0046 |
| uci5 | int8 | dilated_tcn | 0.9690 ± 0.0060 | 0.9858 ± 0.0031 |
| uci5 | float32 | ms_dws_tcn | 0.9509 ± 0.0044 | 0.9750 ± 0.0040 |
| uci5 | int8 | ms_dws_tcn | 0.9519 ± 0.0082 | 0.9754 ± 0.0054 |

### MotionSense — 4 classes (SITTING+STANDING merged)

| dataset | precision | model | accuracy (mean ± SD) | macro F1 (mean ± SD) |
|---|---|---|---:|---:|
| motionsense | float32 | dws_cnn | 0.1757 ± 0.0152 | 0.2663 ± 0.0221 |
| motionsense | int8 | dws_cnn | 0.1811 ± 0.0222 | 0.2743 ± 0.0302 |
| motionsense | float32 | res_se_cnn | 0.1853 ± 0.0218 | 0.2629 ± 0.0311 |
| motionsense | int8 | res_se_cnn | 0.1859 ± 0.0255 | 0.2687 ± 0.0355 |
| motionsense | float32 | cnn_gru | 0.2301 ± 0.0143 | 0.3279 ± 0.0211 |
| motionsense | int8 | cnn_gru | 0.2367 ± 0.0139 | 0.3354 ± 0.0218 |
| motionsense | float32 | dilated_tcn | 0.2184 ± 0.0392 | 0.2710 ± 0.0304 |
| motionsense | int8 | dilated_tcn | 0.2476 ± 0.0323 | 0.2928 ± 0.0163 |
| motionsense | float32 | ms_dws_tcn | 0.1975 ± 0.0099 | 0.2892 ± 0.0267 |
| motionsense | int8 | ms_dws_tcn | 0.1966 ± 0.0086 | 0.2918 ± 0.0212 |

## 2. Paired per-seed comparison with Phase 1 (unrotated baseline)

Each comparison is paired by model, precision, seed, and dataset on the same windows. Phase 1 is the unrotated baseline variant from Phase 1 (`har6/results/crossds/`); Phase 2 is the gravity-aligned baseline-only model. Δ = Phase 2 − Phase 1; positive Δ means Phase 2 is higher. Phase 1 4-class metrics were recomputed from the saved Phase 1 baseline predictions on the same windows (no retraining).

### 5-class paired comparisons

#### UCI test (5-class subset) — 5-class accuracy (paired Δ = Phase 2 − Phase 1 unrotated baseline)

| model | precision | Phase 1 mean | Phase 2 mean | Δ seed42 | Δ seed43 | Δ seed44 | Δ seed45 | Δ seed46 | mean Δ ± SD | higher/tied/lower |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| dws_cnn | float32 | 0.9100 | 0.8963 | -0.0083 | -0.0212 | -0.0037 | -0.0137 | -0.0216 | -0.0137 ± 0.0078 | 0/0/5 |
| dws_cnn | int8 | 0.9099 | 0.8916 | -0.0166 | -0.0191 | -0.0220 | -0.0083 | -0.0253 | -0.0183 ± 0.0064 | 0/0/5 |
| res_se_cnn | float32 | 0.9166 | 0.9147 | -0.0017 | -0.0075 | -0.0108 | +0.0066 | +0.0037 | -0.0019 ± 0.0073 | 2/0/3 |
| res_se_cnn | int8 | 0.9159 | 0.9065 | -0.0075 | -0.0149 | -0.0203 | -0.0058 | +0.0017 | -0.0094 ± 0.0085 | 1/0/4 |
| cnn_gru | float32 | 0.9224 | 0.8939 | -0.0295 | -0.0349 | -0.0228 | -0.0220 | -0.0336 | -0.0285 ± 0.0060 | 0/0/5 |
| cnn_gru | int8 | 0.9214 | 0.8891 | -0.0344 | -0.0423 | -0.0270 | -0.0261 | -0.0315 | -0.0323 ± 0.0066 | 0/0/5 |
| dilated_tcn | float32 | 0.9139 | 0.9355 | -0.0033 | +0.0531 | +0.0124 | +0.0141 | +0.0315 | +0.0216 ± 0.0215 | 4/0/1 |
| dilated_tcn | int8 | 0.9145 | 0.9285 | -0.0046 | +0.0373 | +0.0100 | -0.0004 | +0.0274 | +0.0139 ± 0.0180 | 3/0/2 |
| ms_dws_tcn | float32 | 0.9127 | 0.9166 | -0.0091 | +0.0166 | +0.0017 | +0.0108 | -0.0004 | +0.0039 ± 0.0100 | 3/0/2 |
| ms_dws_tcn | int8 | 0.9132 | 0.8980 | -0.0369 | -0.0295 | -0.0025 | +0.0046 | -0.0116 | -0.0152 ± 0.0176 | 1/0/4 |

#### UCI test (5-class subset) — 5-class macro_f1 (paired Δ = Phase 2 − Phase 1 unrotated baseline)

| model | precision | Phase 1 mean | Phase 2 mean | Δ seed42 | Δ seed43 | Δ seed44 | Δ seed45 | Δ seed46 | mean Δ ± SD | higher/tied/lower |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| dws_cnn | float32 | 0.9119 | 0.9131 | +0.0063 | -0.0050 | +0.0112 | +0.0018 | -0.0082 | +0.0012 ± 0.0080 | 3/0/2 |
| dws_cnn | int8 | 0.9117 | 0.9075 | -0.0025 | -0.0038 | -0.0070 | +0.0049 | -0.0128 | -0.0042 ± 0.0065 | 1/0/4 |
| res_se_cnn | float32 | 0.9179 | 0.9294 | +0.0126 | +0.0054 | +0.0036 | +0.0192 | +0.0168 | +0.0115 ± 0.0069 | 5/0/0 |
| res_se_cnn | int8 | 0.9170 | 0.9198 | +0.0050 | -0.0036 | -0.0091 | +0.0058 | +0.0155 | +0.0027 ± 0.0094 | 3/0/2 |
| cnn_gru | float32 | 0.9239 | 0.9094 | -0.0158 | -0.0202 | -0.0094 | -0.0075 | -0.0199 | -0.0145 ± 0.0059 | 0/0/5 |
| cnn_gru | int8 | 0.9230 | 0.9035 | -0.0229 | -0.0275 | -0.0146 | -0.0136 | -0.0187 | -0.0195 ± 0.0058 | 0/0/5 |
| dilated_tcn | float32 | 0.9169 | 0.9502 | +0.0129 | +0.0595 | +0.0224 | +0.0276 | +0.0436 | +0.0332 ± 0.0184 | 5/0/0 |
| dilated_tcn | int8 | 0.9174 | 0.9407 | +0.0056 | +0.0443 | +0.0191 | +0.0085 | +0.0387 | +0.0233 ± 0.0175 | 5/0/0 |
| ms_dws_tcn | float32 | 0.9144 | 0.9333 | +0.0049 | +0.0299 | +0.0177 | +0.0260 | +0.0159 | +0.0189 ± 0.0097 | 5/0/0 |
| ms_dws_tcn | int8 | 0.9146 | 0.9109 | -0.0270 | -0.0193 | +0.0097 | +0.0177 | +0.0004 | -0.0037 ± 0.0190 | 3/0/2 |

#### MotionSense — 5-class accuracy (paired Δ = Phase 2 − Phase 1 unrotated baseline)

| model | precision | Phase 1 mean | Phase 2 mean | Δ seed42 | Δ seed43 | Δ seed44 | Δ seed45 | Δ seed46 | mean Δ ± SD | higher/tied/lower |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| dws_cnn | float32 | 0.0427 | 0.1698 | +0.1604 | +0.0812 | +0.1543 | +0.1256 | +0.1142 | +0.1271 ± 0.0321 | 5/0/0 |
| dws_cnn | int8 | 0.0429 | 0.1738 | +0.1773 | +0.0815 | +0.1513 | +0.1287 | +0.1158 | +0.1309 ± 0.0362 | 5/0/0 |
| res_se_cnn | float32 | 0.0544 | 0.1830 | +0.1583 | +0.1104 | +0.0934 | +0.0932 | +0.1877 | +0.1286 ± 0.0424 | 5/0/0 |
| res_se_cnn | int8 | 0.0528 | 0.1836 | +0.1666 | +0.1194 | +0.0863 | +0.1009 | +0.1808 | +0.1308 ± 0.0412 | 5/0/0 |
| cnn_gru | float32 | 0.1433 | 0.2021 | +0.0741 | +0.0501 | +0.0697 | -0.0387 | +0.1389 | +0.0588 ± 0.0640 | 4/0/1 |
| cnn_gru | int8 | 0.1323 | 0.2071 | +0.0857 | +0.0889 | +0.0842 | -0.0319 | +0.1471 | +0.0748 ± 0.0652 | 4/0/1 |
| dilated_tcn | float32 | 0.1058 | 0.1635 | +0.0463 | +0.1043 | +0.0655 | +0.0311 | +0.0411 | +0.0577 ± 0.0289 | 5/0/0 |
| dilated_tcn | int8 | 0.1062 | 0.1878 | +0.0924 | +0.1093 | +0.0645 | +0.0961 | +0.0455 | +0.0816 ± 0.0259 | 5/0/0 |
| ms_dws_tcn | float32 | 0.1109 | 0.1932 | +0.1191 | +0.1062 | +0.0840 | +0.0191 | +0.0830 | +0.0823 ± 0.0385 | 5/0/0 |
| ms_dws_tcn | int8 | 0.1104 | 0.1917 | +0.1099 | +0.0994 | +0.0926 | +0.0256 | +0.0791 | +0.0813 ± 0.0331 | 5/0/0 |

#### MotionSense — 5-class macro_f1 (paired Δ = Phase 2 − Phase 1 unrotated baseline)

| model | precision | Phase 1 mean | Phase 2 mean | Δ seed42 | Δ seed43 | Δ seed44 | Δ seed45 | Δ seed46 | mean Δ ± SD | higher/tied/lower |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| dws_cnn | float32 | 0.0587 | 0.2111 | +0.1889 | +0.1265 | +0.1813 | +0.1331 | +0.1322 | +0.1524 ± 0.0301 | 5/0/0 |
| dws_cnn | int8 | 0.0564 | 0.2167 | +0.2117 | +0.1291 | +0.1762 | +0.1346 | +0.1500 | +0.1603 ± 0.0341 | 5/0/0 |
| res_se_cnn | float32 | 0.0765 | 0.2273 | +0.1810 | +0.1332 | +0.1085 | +0.1139 | +0.2176 | +0.1508 ± 0.0470 | 5/0/0 |
| res_se_cnn | int8 | 0.0690 | 0.2318 | +0.1911 | +0.1690 | +0.1046 | +0.1402 | +0.2093 | +0.1628 ± 0.0415 | 5/0/0 |
| cnn_gru | float32 | 0.1418 | 0.2613 | +0.1493 | +0.1035 | +0.1393 | +0.0146 | +0.1910 | +0.1195 ± 0.0664 | 5/0/0 |
| cnn_gru | int8 | 0.1258 | 0.2666 | +0.1666 | +0.1436 | +0.1627 | +0.0246 | +0.2067 | +0.1408 ± 0.0689 | 5/0/0 |
| dilated_tcn | float32 | 0.1075 | 0.1974 | +0.0743 | +0.1555 | +0.1578 | +0.0276 | +0.0339 | +0.0898 ± 0.0636 | 5/0/0 |
| dilated_tcn | int8 | 0.1089 | 0.2232 | +0.1256 | +0.1582 | +0.1613 | +0.0884 | +0.0378 | +0.1143 ± 0.0519 | 5/0/0 |
| ms_dws_tcn | float32 | 0.1052 | 0.2480 | +0.1793 | +0.1459 | +0.1232 | +0.0821 | +0.1832 | +0.1427 ± 0.0420 | 5/0/0 |
| ms_dws_tcn | int8 | 0.1022 | 0.2468 | +0.1750 | +0.1451 | +0.1316 | +0.0919 | +0.1795 | +0.1446 ± 0.0357 | 5/0/0 |

### 4-class paired comparisons

#### UCI test (5-class subset) — 4-class accuracy (paired Δ = Phase 2 − Phase 1 unrotated baseline)

| model | precision | Phase 1 mean | Phase 2 mean | Δ seed42 | Δ seed43 | Δ seed44 | Δ seed45 | Δ seed46 | mean Δ ± SD | higher/tied/lower |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| dws_cnn | float32 | 0.9722 | 0.9573 | -0.0100 | -0.0166 | -0.0046 | -0.0187 | -0.0249 | -0.0149 ± 0.0079 | 0/0/5 |
| dws_cnn | int8 | 0.9716 | 0.9550 | -0.0129 | -0.0166 | -0.0154 | -0.0149 | -0.0232 | -0.0166 ± 0.0039 | 0/0/5 |
| res_se_cnn | float32 | 0.9715 | 0.9602 | -0.0137 | -0.0187 | -0.0129 | -0.0050 | -0.0058 | -0.0112 ± 0.0058 | 0/0/5 |
| res_se_cnn | int8 | 0.9703 | 0.9614 | -0.0100 | -0.0178 | -0.0079 | -0.0058 | -0.0029 | -0.0089 ± 0.0056 | 0/0/5 |
| cnn_gru | float32 | 0.9691 | 0.9446 | -0.0216 | -0.0290 | -0.0241 | -0.0145 | -0.0332 | -0.0245 ± 0.0072 | 0/0/5 |
| cnn_gru | int8 | 0.9691 | 0.9456 | -0.0212 | -0.0299 | -0.0237 | -0.0108 | -0.0324 | -0.0236 ± 0.0085 | 0/0/5 |
| dilated_tcn | float32 | 0.9759 | 0.9641 | -0.0303 | +0.0087 | -0.0158 | -0.0133 | -0.0087 | -0.0119 ± 0.0141 | 1/0/4 |
| dilated_tcn | int8 | 0.9758 | 0.9690 | -0.0170 | +0.0079 | -0.0129 | -0.0058 | -0.0062 | -0.0068 ± 0.0095 | 1/0/4 |
| ms_dws_tcn | float32 | 0.9705 | 0.9509 | -0.0178 | -0.0075 | -0.0174 | -0.0332 | -0.0220 | -0.0196 ± 0.0093 | 0/0/5 |
| ms_dws_tcn | int8 | 0.9698 | 0.9519 | -0.0178 | -0.0228 | -0.0091 | -0.0274 | -0.0124 | -0.0179 ± 0.0074 | 0/0/5 |

#### UCI test (5-class subset) — 4-class macro_f1 (paired Δ = Phase 2 − Phase 1 unrotated baseline)

| model | precision | Phase 1 mean | Phase 2 mean | Δ seed42 | Δ seed43 | Δ seed44 | Δ seed45 | Δ seed46 | mean Δ ± SD | higher/tied/lower |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| dws_cnn | float32 | 0.9679 | 0.9811 | +0.0182 | +0.0134 | +0.0257 | +0.0092 | -0.0003 | +0.0132 ± 0.0097 | 4/0/1 |
| dws_cnn | int8 | 0.9671 | 0.9807 | +0.0184 | +0.0128 | +0.0236 | +0.0110 | +0.0023 | +0.0136 ± 0.0080 | 5/0/0 |
| res_se_cnn | float32 | 0.9662 | 0.9834 | +0.0136 | +0.0077 | +0.0169 | +0.0228 | +0.0248 | +0.0172 ± 0.0069 | 5/0/0 |
| res_se_cnn | int8 | 0.9652 | 0.9842 | +0.0164 | +0.0080 | +0.0185 | +0.0236 | +0.0286 | +0.0190 ± 0.0078 | 5/0/0 |
| cnn_gru | float32 | 0.9621 | 0.9649 | +0.0052 | -0.0013 | +0.0027 | +0.0157 | -0.0083 | +0.0028 ± 0.0088 | 3/0/2 |
| cnn_gru | int8 | 0.9623 | 0.9649 | +0.0049 | -0.0009 | +0.0015 | +0.0166 | -0.0088 | +0.0027 ± 0.0093 | 3/0/2 |
| dilated_tcn | float32 | 0.9718 | 0.9842 | -0.0017 | +0.0268 | +0.0051 | +0.0133 | +0.0181 | +0.0123 ± 0.0111 | 4/0/1 |
| dilated_tcn | int8 | 0.9716 | 0.9858 | +0.0026 | +0.0272 | +0.0074 | +0.0145 | +0.0194 | +0.0142 ± 0.0097 | 5/0/0 |
| ms_dws_tcn | float32 | 0.9643 | 0.9750 | +0.0126 | +0.0199 | +0.0132 | -0.0032 | +0.0109 | +0.0107 ± 0.0085 | 4/0/1 |
| ms_dws_tcn | int8 | 0.9634 | 0.9754 | +0.0126 | +0.0156 | +0.0176 | -0.0006 | +0.0152 | +0.0121 ± 0.0073 | 4/0/1 |

#### MotionSense — 4-class accuracy (paired Δ = Phase 2 − Phase 1 unrotated baseline)

| model | precision | Phase 1 mean | Phase 2 mean | Δ seed42 | Δ seed43 | Δ seed44 | Δ seed45 | Δ seed46 | mean Δ ± SD | higher/tied/lower |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| dws_cnn | float32 | 0.0468 | 0.1757 | +0.1701 | +0.0836 | +0.1499 | +0.1287 | +0.1121 | +0.1289 ± 0.0334 | 5/0/0 |
| dws_cnn | int8 | 0.0479 | 0.1811 | +0.1902 | +0.0814 | +0.1487 | +0.1329 | +0.1127 | +0.1332 ± 0.0406 | 5/0/0 |
| res_se_cnn | float32 | 0.0698 | 0.1853 | +0.1503 | +0.0888 | +0.0820 | +0.0781 | +0.1783 | +0.1155 ± 0.0458 | 5/0/0 |
| res_se_cnn | int8 | 0.0674 | 0.1859 | +0.1597 | +0.1008 | +0.0749 | +0.0861 | +0.1710 | +0.1185 ± 0.0439 | 5/0/0 |
| cnn_gru | float32 | 0.1560 | 0.2301 | +0.1055 | +0.0718 | +0.0723 | -0.0188 | +0.1398 | +0.0741 ± 0.0590 | 4/0/1 |
| cnn_gru | int8 | 0.1448 | 0.2367 | +0.1181 | +0.1098 | +0.0916 | -0.0094 | +0.1494 | +0.0919 ± 0.0604 | 4/0/1 |
| dilated_tcn | float32 | 0.1224 | 0.2184 | +0.0710 | +0.1457 | +0.1053 | +0.0609 | +0.0969 | +0.0960 ± 0.0332 | 5/0/0 |
| dilated_tcn | int8 | 0.1230 | 0.2476 | +0.1196 | +0.1641 | +0.1029 | +0.1331 | +0.1031 | +0.1246 ± 0.0255 | 5/0/0 |
| ms_dws_tcn | float32 | 0.1287 | 0.1975 | +0.1038 | +0.0711 | +0.0793 | -0.0016 | +0.0914 | +0.0688 ± 0.0412 | 4/0/1 |
| ms_dws_tcn | int8 | 0.1281 | 0.1966 | +0.0943 | +0.0652 | +0.0902 | +0.0050 | +0.0882 | +0.0686 ± 0.0373 | 5/0/0 |

#### MotionSense — 4-class macro_f1 (paired Δ = Phase 2 − Phase 1 unrotated baseline)

| model | precision | Phase 1 mean | Phase 2 mean | Δ seed42 | Δ seed43 | Δ seed44 | Δ seed45 | Δ seed46 | mean Δ ± SD | higher/tied/lower |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| dws_cnn | float32 | 0.0773 | 0.2663 | +0.2372 | +0.1602 | +0.2202 | +0.1679 | +0.1597 | +0.1891 ± 0.0368 | 5/0/0 |
| dws_cnn | int8 | 0.0751 | 0.2743 | +0.2681 | +0.1610 | +0.2147 | +0.1706 | +0.1813 | +0.1991 ± 0.0435 | 5/0/0 |
| res_se_cnn | float32 | 0.1087 | 0.2629 | +0.1923 | +0.1259 | +0.1122 | +0.1075 | +0.2332 | +0.1542 ± 0.0557 | 5/0/0 |
| res_se_cnn | int8 | 0.0986 | 0.2687 | +0.2054 | +0.1735 | +0.1054 | +0.1424 | +0.2239 | +0.1701 ± 0.0477 | 5/0/0 |
| cnn_gru | float32 | 0.1891 | 0.3279 | +0.1927 | +0.1231 | +0.1449 | +0.0173 | +0.2165 | +0.1389 ± 0.0774 | 5/0/0 |
| cnn_gru | int8 | 0.1691 | 0.3354 | +0.2140 | +0.1726 | +0.1766 | +0.0318 | +0.2370 | +0.1664 ± 0.0799 | 5/0/0 |
| dilated_tcn | float32 | 0.1447 | 0.2710 | +0.1104 | +0.1785 | +0.2150 | +0.0344 | +0.0931 | +0.1263 ± 0.0714 | 5/0/0 |
| dilated_tcn | int8 | 0.1464 | 0.2928 | +0.1448 | +0.1907 | +0.2187 | +0.0764 | +0.1010 | +0.1464 ± 0.0595 | 5/0/0 |
| ms_dws_tcn | float32 | 0.1360 | 0.2892 | +0.1953 | +0.1252 | +0.1413 | +0.0894 | +0.2149 | +0.1532 ± 0.0514 | 5/0/0 |
| ms_dws_tcn | int8 | 0.1327 | 0.2918 | +0.1905 | +0.1419 | +0.1487 | +0.0982 | +0.2162 | +0.1591 ± 0.0457 | 5/0/0 |

### Post-hoc orientation diagnostic (separate; not part of Phase 2)

**Label: orientation diagnostic, chosen after seeing Phase 1.** This is a separate post-hoc diagnostic on the existing Phase 1 models, using the rotation `x' = -y, y' = x, z' = z` on both MotionSense total acceleration and body gyro before applying the frozen Phase 1 UCI scalers. It used no retraining and is **not** the Phase 2 model and is **not** applied in Phase 2. Full diagnostic artifacts are under `har6/results/crossds/orientation_diagnostic/`.

| variant | model | precision | accuracy (mean ± SD) | macro F1 (mean ± SD) | LAYING pred rate (mean ± SD) |
|---|---|---|---:|---:|---:|
| baseline | dws_cnn | float32 | 0.2174 ± 0.0151 | 0.2549 ± 0.0180 | 23.59% ± 1.56% |
| baseline | dws_cnn | int8 | 0.2152 ± 0.0125 | 0.2537 ± 0.0170 | 23.53% ± 1.66% |
| baseline | res_se_cnn | float32 | 0.2304 ± 0.0133 | 0.2544 ± 0.0179 | 25.41% ± 1.72% |
| baseline | res_se_cnn | int8 | 0.2285 ± 0.0118 | 0.2532 ± 0.0150 | 25.45% ± 1.75% |
| baseline | cnn_gru | float32 | 0.3741 ± 0.0408 | 0.4013 ± 0.0219 | 26.87% ± 0.45% |
| baseline | cnn_gru | int8 | 0.3654 ± 0.0429 | 0.3932 ± 0.0224 | 26.88% ± 0.46% |
| baseline | dilated_tcn | float32 | 0.2298 ± 0.0188 | 0.2683 ± 0.0222 | 25.76% ± 1.43% |
| baseline | dilated_tcn | int8 | 0.2306 ± 0.0189 | 0.2693 ± 0.0227 | 25.73% ± 1.44% |
| baseline | ms_dws_tcn | float32 | 0.2604 ± 0.0414 | 0.2966 ± 0.0465 | 24.40% ± 1.37% |
| baseline | ms_dws_tcn | int8 | 0.2630 ± 0.0396 | 0.2983 ± 0.0449 | 24.31% ± 1.42% |
| improved | dws_cnn | float32 | 0.2301 ± 0.0146 | 0.2710 ± 0.0281 | 25.97% ± 1.24% |
| improved | dws_cnn | int8 | 0.2266 ± 0.0197 | 0.2681 ± 0.0348 | 25.93% ± 1.27% |
| improved | res_se_cnn | float32 | 0.2219 ± 0.0133 | 0.2335 ± 0.0078 | 25.88% ± 1.49% |
| improved | res_se_cnn | int8 | 0.2222 ± 0.0146 | 0.2357 ± 0.0065 | 25.97% ± 1.42% |
| improved | cnn_gru | float32 | 0.3605 ± 0.0199 | 0.3928 ± 0.0102 | 27.06% ± 0.32% |
| improved | cnn_gru | int8 | 0.3556 ± 0.0289 | 0.3885 ± 0.0200 | 27.08% ± 0.32% |
| improved | dilated_tcn | float32 | 0.2172 ± 0.0120 | 0.2592 ± 0.0135 | 26.05% ± 1.37% |
| improved | dilated_tcn | int8 | 0.2187 ± 0.0144 | 0.2611 ± 0.0171 | 26.01% ± 1.45% |
| improved | ms_dws_tcn | float32 | 0.2554 ± 0.0339 | 0.2914 ± 0.0403 | 25.42% ± 1.71% |
| improved | ms_dws_tcn | int8 | 0.2556 ± 0.0349 | 0.2921 ± 0.0420 | 25.63% ± 1.52% |

## 3. Per-class F1 and confusion matrices

### Per-class F1 — Phase 2 MotionSense (5 shared classes)

### MotionSense — Phase 2 per-class F1 (mean ± SD over seeds)

| model | precision | WALKING | WALKING_UPSTAIRS | WALKING_DOWNSTAIRS | SITTING | STANDING |
|---|---|---:|---:|---:|---:|---:|
| dws_cnn | float32 | 0.1659 ± 0.0973 | 0.4377 ± 0.0301 | 0.4290 ± 0.0442 | 0.0017 ± 0.0024 | 0.0213 ± 0.0192 |
| dws_cnn | int8 | 0.1817 ± 0.1142 | 0.4262 ± 0.0219 | 0.4510 ± 0.0522 | 0.0019 ± 0.0023 | 0.0226 ± 0.0201 |
| res_se_cnn | float32 | 0.0895 ± 0.0560 | 0.4597 ± 0.0393 | 0.4014 ± 0.0309 | 0.0002 ± 0.0004 | 0.1858 ± 0.0557 |
| res_se_cnn | int8 | 0.1009 ± 0.0556 | 0.4686 ± 0.0634 | 0.4056 ± 0.0724 | 0.0003 ± 0.0004 | 0.1837 ± 0.0459 |
| cnn_gru | float32 | 0.2707 ± 0.0808 | 0.4899 ± 0.0206 | 0.3702 ± 0.0221 | 0.0054 ± 0.0018 | 0.1702 ± 0.0423 |
| cnn_gru | int8 | 0.2721 ± 0.0800 | 0.4909 ± 0.0279 | 0.3905 ± 0.0287 | 0.0063 ± 0.0023 | 0.1734 ± 0.0456 |
| dilated_tcn | float32 | 0.0481 ± 0.0485 | 0.3852 ± 0.0558 | 0.3852 ± 0.0586 | 0.0779 ± 0.1260 | 0.0904 ± 0.0478 |
| dilated_tcn | int8 | 0.0470 ± 0.0448 | 0.3783 ± 0.0408 | 0.4019 ± 0.0678 | 0.1960 ± 0.1716 | 0.0928 ± 0.0519 |
| ms_dws_tcn | float32 | 0.1424 ± 0.0724 | 0.4719 ± 0.0686 | 0.4272 ± 0.0900 | 0.0445 ± 0.0707 | 0.1538 ± 0.0945 |
| ms_dws_tcn | int8 | 0.1487 ± 0.0739 | 0.4617 ± 0.0807 | 0.4551 ± 0.1046 | 0.0032 ± 0.0051 | 0.1655 ± 0.1014 |

### UCI test — Phase 2 per-class F1, all 6 classes (mean ± SD over seeds)

| model | precision | WALKING | WALKING_UPSTAIRS | WALKING_DOWNSTAIRS | SITTING | STANDING | LAYING |
|---|---|---:|---:|---:|---:|---:|---:|
| dws_cnn | float32 | 0.9889 ± 0.0080 | 0.9850 ± 0.0069 | 0.9959 ± 0.0037 | 0.6653 ± 0.0088 | 0.8622 ± 0.0072 | 0.8335 ± 0.0038 |
| dws_cnn | int8 | 0.9897 ± 0.0079 | 0.9860 ± 0.0068 | 0.9959 ± 0.0031 | 0.6366 ± 0.0331 | 0.8614 ± 0.0100 | 0.8297 ± 0.0150 |
| res_se_cnn | float32 | 0.9907 ± 0.0025 | 0.9897 ± 0.0024 | 0.9964 ± 0.0019 | 0.7054 ± 0.0075 | 0.8959 ± 0.0041 | 0.8451 ± 0.0038 |
| res_se_cnn | int8 | 0.9911 ± 0.0032 | 0.9907 ± 0.0026 | 0.9971 ± 0.0020 | 0.6755 ± 0.0133 | 0.8789 ± 0.0071 | 0.8497 ± 0.0054 |
| cnn_gru | float32 | 0.9719 ± 0.0081 | 0.9567 ± 0.0106 | 0.9767 ± 0.0051 | 0.6856 ± 0.0039 | 0.8853 ± 0.0043 | 0.8361 ± 0.0029 |
| cnn_gru | int8 | 0.9711 ± 0.0088 | 0.9561 ± 0.0090 | 0.9767 ± 0.0029 | 0.6659 ± 0.0086 | 0.8751 ± 0.0046 | 0.8346 ± 0.0054 |
| dilated_tcn | float32 | 0.9901 ± 0.0044 | 0.9884 ± 0.0039 | 0.9962 ± 0.0033 | 0.7694 ± 0.0155 | 0.9301 ± 0.0029 | 0.8446 ± 0.0076 |
| dilated_tcn | int8 | 0.9903 ± 0.0041 | 0.9886 ± 0.0037 | 0.9964 ± 0.0028 | 0.7280 ± 0.0229 | 0.9056 ± 0.0121 | 0.8252 ± 0.0308 |
| ms_dws_tcn | float32 | 0.9791 ± 0.0081 | 0.9763 ± 0.0083 | 0.9928 ± 0.0024 | 0.7398 ± 0.0157 | 0.9139 ± 0.0113 | 0.8453 ± 0.0144 |
| ms_dws_tcn | int8 | 0.9791 ± 0.0081 | 0.9769 ± 0.0092 | 0.9931 ± 0.0027 | 0.6695 ± 0.0614 | 0.8725 ± 0.0315 | 0.8445 ± 0.0123 |

### UCI test — original baseline models per-class F1, all 6 classes (mean ± SD over seeds)

| model | precision | WALKING | WALKING_UPSTAIRS | WALKING_DOWNSTAIRS | SITTING | STANDING | LAYING |
|---|---|---:|---:|---:|---:|---:|---:|
| dws_cnn | float32 | 0.9799 ± 0.0030 | 0.9464 ± 0.0160 | 0.9556 ± 0.0110 | 0.8175 ± 0.0051 | 0.8572 ± 0.0023 | 0.9968 ± 0.0053 |
| dws_cnn | int8 | 0.9793 ± 0.0035 | 0.9448 ± 0.0162 | 0.9541 ± 0.0103 | 0.8192 ± 0.0096 | 0.8580 ± 0.0054 | 0.9960 ± 0.0070 |
| res_se_cnn | float32 | 0.9780 ± 0.0090 | 0.9469 ± 0.0101 | 0.9511 ± 0.0129 | 0.8378 ± 0.0111 | 0.8755 ± 0.0131 | 0.9994 ± 0.0012 |
| res_se_cnn | int8 | 0.9774 ± 0.0089 | 0.9447 ± 0.0122 | 0.9509 ± 0.0126 | 0.8357 ± 0.0131 | 0.8764 ± 0.0137 | 0.9993 ± 0.0017 |
| cnn_gru | float32 | 0.9668 ± 0.0088 | 0.9507 ± 0.0130 | 0.9363 ± 0.0194 | 0.8708 ± 0.0090 | 0.8948 ± 0.0057 | 0.9959 ± 0.0027 |
| cnn_gru | int8 | 0.9681 ± 0.0089 | 0.9506 ± 0.0155 | 0.9362 ± 0.0185 | 0.8679 ± 0.0174 | 0.8921 ± 0.0102 | 0.9957 ± 0.0035 |
| dilated_tcn | float32 | 0.9814 ± 0.0105 | 0.9514 ± 0.0158 | 0.9577 ± 0.0170 | 0.8301 ± 0.0155 | 0.8604 ± 0.0193 | 0.9918 ± 0.0158 |
| dilated_tcn | int8 | 0.9824 ± 0.0116 | 0.9500 ± 0.0161 | 0.9572 ± 0.0163 | 0.8316 ± 0.0127 | 0.8620 ± 0.0156 | 0.9918 ± 0.0158 |
| ms_dws_tcn | float32 | 0.9675 ± 0.0078 | 0.9497 ± 0.0211 | 0.9453 ± 0.0070 | 0.8374 ± 0.0234 | 0.8692 ± 0.0163 | 0.9957 ± 0.0063 |
| ms_dws_tcn | int8 | 0.9659 ± 0.0080 | 0.9489 ± 0.0218 | 0.9442 ± 0.0066 | 0.8369 ± 0.0269 | 0.8744 ± 0.0156 | 0.9961 ± 0.0055 |

### UCI all-6-class focus: SITTING, STANDING, LAYING vs original baseline

The original baseline models are the existing UCI-trained baseline models from `har6/results/runs/baseline/` evaluated on the full 2,947-window UCI test set (all 6 classes). Δ = Phase 2 − original baseline mean.

| model | precision | class | Phase 2 F1 (mean ± SD) | original baseline F1 (mean ± SD) | Δ mean |
|---|---|---|---:|---:|---:|
| dws_cnn | float32 | SITTING | 0.6653 ± 0.0088 | 0.8175 ± 0.0051 | -0.1523 |
| dws_cnn | float32 | STANDING | 0.8622 ± 0.0072 | 0.8572 ± 0.0023 | +0.0050 |
| dws_cnn | float32 | LAYING | 0.8335 ± 0.0038 | 0.9968 ± 0.0053 | -0.1633 |
| dws_cnn | int8 | SITTING | 0.6366 ± 0.0331 | 0.8192 ± 0.0096 | -0.1826 |
| dws_cnn | int8 | STANDING | 0.8614 ± 0.0100 | 0.8580 ± 0.0054 | +0.0034 |
| dws_cnn | int8 | LAYING | 0.8297 ± 0.0150 | 0.9960 ± 0.0070 | -0.1664 |
| res_se_cnn | float32 | SITTING | 0.7054 ± 0.0075 | 0.8378 ± 0.0111 | -0.1324 |
| res_se_cnn | float32 | STANDING | 0.8959 ± 0.0041 | 0.8755 ± 0.0131 | +0.0204 |
| res_se_cnn | float32 | LAYING | 0.8451 ± 0.0038 | 0.9994 ± 0.0012 | -0.1544 |
| res_se_cnn | int8 | SITTING | 0.6755 ± 0.0133 | 0.8357 ± 0.0131 | -0.1602 |
| res_se_cnn | int8 | STANDING | 0.8789 ± 0.0071 | 0.8764 ± 0.0137 | +0.0025 |
| res_se_cnn | int8 | LAYING | 0.8497 ± 0.0054 | 0.9993 ± 0.0017 | -0.1496 |
| cnn_gru | float32 | SITTING | 0.6856 ± 0.0039 | 0.8708 ± 0.0090 | -0.1852 |
| cnn_gru | float32 | STANDING | 0.8853 ± 0.0043 | 0.8948 ± 0.0057 | -0.0095 |
| cnn_gru | float32 | LAYING | 0.8361 ± 0.0029 | 0.9959 ± 0.0027 | -0.1598 |
| cnn_gru | int8 | SITTING | 0.6659 ± 0.0086 | 0.8679 ± 0.0174 | -0.2020 |
| cnn_gru | int8 | STANDING | 0.8751 ± 0.0046 | 0.8921 ± 0.0102 | -0.0170 |
| cnn_gru | int8 | LAYING | 0.8346 ± 0.0054 | 0.9957 ± 0.0035 | -0.1612 |
| dilated_tcn | float32 | SITTING | 0.7694 ± 0.0155 | 0.8301 ± 0.0155 | -0.0607 |
| dilated_tcn | float32 | STANDING | 0.9301 ± 0.0029 | 0.8604 ± 0.0193 | +0.0697 |
| dilated_tcn | float32 | LAYING | 0.8446 ± 0.0076 | 0.9918 ± 0.0158 | -0.1473 |
| dilated_tcn | int8 | SITTING | 0.7280 ± 0.0229 | 0.8316 ± 0.0127 | -0.1036 |
| dilated_tcn | int8 | STANDING | 0.9056 ± 0.0121 | 0.8620 ± 0.0156 | +0.0436 |
| dilated_tcn | int8 | LAYING | 0.8252 ± 0.0308 | 0.9918 ± 0.0158 | -0.1666 |
| ms_dws_tcn | float32 | SITTING | 0.7398 ± 0.0157 | 0.8374 ± 0.0234 | -0.0977 |
| ms_dws_tcn | float32 | STANDING | 0.9139 ± 0.0113 | 0.8692 ± 0.0163 | +0.0447 |
| ms_dws_tcn | float32 | LAYING | 0.8453 ± 0.0144 | 0.9957 ± 0.0063 | -0.1504 |
| ms_dws_tcn | int8 | SITTING | 0.6695 ± 0.0614 | 0.8369 ± 0.0269 | -0.1674 |
| ms_dws_tcn | int8 | STANDING | 0.8725 ± 0.0315 | 0.8744 ± 0.0156 | -0.0019 |
| ms_dws_tcn | int8 | LAYING | 0.8445 ± 0.0123 | 0.9961 ± 0.0055 | -0.1515 |

### Confusion matrices — Phase 2 MotionSense

Mean counts over seeds 42–46; values in parentheses are row-normalized percentages of each true class. MotionSense has no true LAYING windows; the final column is predicted LAYING.

#### MotionSense / Phase 2 / dws_cnn / float32

| true \ pred | WALKING | WALKING_UPSTAIRS | WALKING_DOWNSTAIRS | SITTING | STANDING | LAYING |
|---|---:|---:|---:|---:|---:|---:|
| WALKING | 493.2 (9.8%) | 2217.8 (44.0%) | 2333.2 (46.2%) | 0.0 (0.0%) | 0.0 (0.0%) | 1.8 (0.0%) |
| WALKING_UPSTAIRS | 139.8 (6.6%) | 1331.8 (62.8%) | 649.4 (30.6%) | 0.0 (0.0%) | 0.0 (0.0%) | 0.0 (0.0%) |
| WALKING_DOWNSTAIRS | 51.4 (3.0%) | 406.8 (23.6%) | 1267.8 (73.5%) | 0.0 (0.0%) | 0.0 (0.0%) | 0.0 (0.0%) |
| SITTING | 0.8 (0.0%) | 0.2 (0.0%) | 1.2 (0.0%) | 4.6 (0.1%) | 0.4 (0.0%) | 5064.8 (99.9%) |
| STANDING | 39.8 (0.9%) | 7.0 (0.2%) | 24.0 (0.5%) | 108.8 (2.4%) | 49.4 (1.1%) | 4336.0 (95.0%) |

#### MotionSense / Phase 2 / dws_cnn / int8

| true \ pred | WALKING | WALKING_UPSTAIRS | WALKING_DOWNSTAIRS | SITTING | STANDING | LAYING |
|---|---:|---:|---:|---:|---:|---:|
| WALKING | 548.2 (10.9%) | 2565.4 (50.8%) | 1931.0 (38.3%) | 0.0 (0.0%) | 0.0 (0.0%) | 1.4 (0.0%) |
| WALKING_UPSTAIRS | 135.2 (6.4%) | 1393.6 (65.7%) | 592.0 (27.9%) | 0.0 (0.0%) | 0.0 (0.0%) | 0.2 (0.0%) |
| WALKING_DOWNSTAIRS | 51.4 (3.0%) | 452.6 (26.2%) | 1222.0 (70.8%) | 0.0 (0.0%) | 0.0 (0.0%) | 0.0 (0.0%) |
| SITTING | 1.0 (0.0%) | 0.2 (0.0%) | 1.2 (0.0%) | 5.0 (0.1%) | 0.2 (0.0%) | 5064.4 (99.9%) |
| STANDING | 45.0 (1.0%) | 6.4 (0.1%) | 28.4 (0.6%) | 133.4 (2.9%) | 52.6 (1.2%) | 4299.2 (94.2%) |

#### MotionSense / Phase 2 / res_se_cnn / float32

| true \ pred | WALKING | WALKING_UPSTAIRS | WALKING_DOWNSTAIRS | SITTING | STANDING | LAYING |
|---|---:|---:|---:|---:|---:|---:|
| WALKING | 246.6 (4.9%) | 2528.8 (50.1%) | 2270.2 (45.0%) | 0.2 (0.0%) | 0.0 (0.0%) | 0.2 (0.0%) |
| WALKING_UPSTAIRS | 44.8 (2.1%) | 1541.6 (72.7%) | 534.6 (25.2%) | 0.0 (0.0%) | 0.0 (0.0%) | 0.0 (0.0%) |
| WALKING_DOWNSTAIRS | 19.0 (1.1%) | 576.8 (33.4%) | 1130.2 (65.5%) | 0.0 (0.0%) | 0.0 (0.0%) | 0.0 (0.0%) |
| SITTING | 7.2 (0.1%) | 0.6 (0.0%) | 0.2 (0.0%) | 0.6 (0.0%) | 6.2 (0.1%) | 5057.2 (99.7%) |
| STANDING | 72.8 (1.6%) | 8.4 (0.2%) | 2.4 (0.1%) | 36.2 (0.8%) | 471.8 (10.3%) | 3973.4 (87.0%) |

#### MotionSense / Phase 2 / res_se_cnn / int8

| true \ pred | WALKING | WALKING_UPSTAIRS | WALKING_DOWNSTAIRS | SITTING | STANDING | LAYING |
|---|---:|---:|---:|---:|---:|---:|
| WALKING | 280.8 (5.6%) | 2150.8 (42.6%) | 2614.0 (51.8%) | 0.2 (0.0%) | 0.0 (0.0%) | 0.2 (0.0%) |
| WALKING_UPSTAIRS | 58.0 (2.7%) | 1442.6 (68.0%) | 620.4 (29.3%) | 0.0 (0.0%) | 0.0 (0.0%) | 0.0 (0.0%) |
| WALKING_DOWNSTAIRS | 23.4 (1.4%) | 489.8 (28.4%) | 1212.8 (70.3%) | 0.0 (0.0%) | 0.0 (0.0%) | 0.0 (0.0%) |
| SITTING | 7.2 (0.1%) | 0.4 (0.0%) | 0.4 (0.0%) | 0.8 (0.0%) | 6.4 (0.1%) | 5056.8 (99.7%) |
| STANDING | 71.4 (1.6%) | 8.6 (0.2%) | 2.2 (0.0%) | 35.8 (0.8%) | 465.0 (10.2%) | 3982.0 (87.2%) |

#### MotionSense / Phase 2 / cnn_gru / float32

| true \ pred | WALKING | WALKING_UPSTAIRS | WALKING_DOWNSTAIRS | SITTING | STANDING | LAYING |
|---|---:|---:|---:|---:|---:|---:|
| WALKING | 882.8 (17.5%) | 1431.0 (28.4%) | 2731.6 (54.1%) | 0.0 (0.0%) | 0.6 (0.0%) | 0.0 (0.0%) |
| WALKING_UPSTAIRS | 275.2 (13.0%) | 1284.2 (60.5%) | 559.0 (26.4%) | 0.0 (0.0%) | 0.0 (0.0%) | 2.6 (0.1%) |
| WALKING_DOWNSTAIRS | 168.0 (9.7%) | 422.2 (24.5%) | 1135.2 (65.8%) | 0.0 (0.0%) | 0.6 (0.0%) | 0.0 (0.0%) |
| SITTING | 5.8 (0.1%) | 0.0 (0.0%) | 0.8 (0.0%) | 15.4 (0.3%) | 10.6 (0.2%) | 5039.4 (99.4%) |
| STANDING | 63.0 (1.4%) | 10.8 (0.2%) | 3.4 (0.1%) | 507.4 (11.1%) | 427.8 (9.4%) | 3552.6 (77.8%) |

#### MotionSense / Phase 2 / cnn_gru / int8

| true \ pred | WALKING | WALKING_UPSTAIRS | WALKING_DOWNSTAIRS | SITTING | STANDING | LAYING |
|---|---:|---:|---:|---:|---:|---:|
| WALKING | 881.8 (17.5%) | 1638.6 (32.5%) | 2525.6 (50.1%) | 0.0 (0.0%) | 0.0 (0.0%) | 0.0 (0.0%) |
| WALKING_UPSTAIRS | 262.0 (12.4%) | 1356.6 (64.0%) | 499.6 (23.6%) | 0.0 (0.0%) | 0.0 (0.0%) | 2.8 (0.1%) |
| WALKING_DOWNSTAIRS | 143.2 (8.3%) | 438.6 (25.4%) | 1144.2 (66.3%) | 0.0 (0.0%) | 0.0 (0.0%) | 0.0 (0.0%) |
| SITTING | 6.0 (0.1%) | 0.2 (0.0%) | 1.0 (0.0%) | 17.8 (0.4%) | 10.4 (0.2%) | 5036.6 (99.3%) |
| STANDING | 63.2 (1.4%) | 10.8 (0.2%) | 3.6 (0.1%) | 538.6 (11.8%) | 437.0 (9.6%) | 3511.8 (76.9%) |

#### MotionSense / Phase 2 / dilated_tcn / float32

| true \ pred | WALKING | WALKING_UPSTAIRS | WALKING_DOWNSTAIRS | SITTING | STANDING | LAYING |
|---|---:|---:|---:|---:|---:|---:|
| WALKING | 129.0 (2.6%) | 2788.2 (55.3%) | 2124.0 (42.1%) | 1.4 (0.0%) | 0.0 (0.0%) | 3.4 (0.1%) |
| WALKING_UPSTAIRS | 31.2 (1.5%) | 1348.8 (63.6%) | 739.2 (34.9%) | 1.0 (0.0%) | 0.0 (0.0%) | 0.8 (0.0%) |
| WALKING_DOWNSTAIRS | 22.0 (1.3%) | 653.2 (37.8%) | 1050.2 (60.8%) | 0.2 (0.0%) | 0.0 (0.0%) | 0.4 (0.0%) |
| SITTING | 0.0 (0.0%) | 0.2 (0.0%) | 0.0 (0.0%) | 282.8 (5.6%) | 1.4 (0.0%) | 4787.6 (94.4%) |
| STANDING | 3.2 (0.1%) | 14.0 (0.3%) | 5.0 (0.1%) | 1015.6 (22.2%) | 218.6 (4.8%) | 3308.6 (72.5%) |

#### MotionSense / Phase 2 / dilated_tcn / int8

| true \ pred | WALKING | WALKING_UPSTAIRS | WALKING_DOWNSTAIRS | SITTING | STANDING | LAYING |
|---|---:|---:|---:|---:|---:|---:|
| WALKING | 125.6 (2.5%) | 3209.4 (63.6%) | 1706.4 (33.8%) | 1.0 (0.0%) | 0.0 (0.0%) | 3.6 (0.1%) |
| WALKING_UPSTAIRS | 30.0 (1.4%) | 1435.4 (67.7%) | 653.8 (30.8%) | 1.0 (0.0%) | 0.0 (0.0%) | 0.8 (0.0%) |
| WALKING_DOWNSTAIRS | 21.8 (1.3%) | 726.6 (42.1%) | 977.0 (56.6%) | 0.2 (0.0%) | 0.0 (0.0%) | 0.4 (0.0%) |
| SITTING | 0.2 (0.0%) | 0.2 (0.0%) | 0.2 (0.0%) | 716.2 (14.1%) | 1.4 (0.0%) | 4353.8 (85.8%) |
| STANDING | 3.2 (0.1%) | 15.0 (0.3%) | 4.8 (0.1%) | 1107.0 (24.2%) | 225.2 (4.9%) | 3209.8 (70.3%) |

#### MotionSense / Phase 2 / ms_dws_tcn / float32

| true \ pred | WALKING | WALKING_UPSTAIRS | WALKING_DOWNSTAIRS | SITTING | STANDING | LAYING |
|---|---:|---:|---:|---:|---:|---:|
| WALKING | 409.4 (8.1%) | 2219.6 (44.0%) | 2416.2 (47.9%) | 0.0 (0.0%) | 0.0 (0.0%) | 0.8 (0.0%) |
| WALKING_UPSTAIRS | 82.6 (3.9%) | 1448.6 (68.3%) | 589.8 (27.8%) | 0.0 (0.0%) | 0.0 (0.0%) | 0.0 (0.0%) |
| WALKING_DOWNSTAIRS | 78.4 (4.5%) | 439.2 (25.4%) | 1208.2 (70.0%) | 0.0 (0.0%) | 0.0 (0.0%) | 0.2 (0.0%) |
| SITTING | 1.8 (0.0%) | 0.2 (0.0%) | 1.4 (0.0%) | 122.4 (2.4%) | 1.2 (0.0%) | 4945.0 (97.5%) |
| STANDING | 26.0 (0.6%) | 13.4 (0.3%) | 14.6 (0.3%) | 79.0 (1.7%) | 391.0 (8.6%) | 4041.0 (88.5%) |

#### MotionSense / Phase 2 / ms_dws_tcn / int8

| true \ pred | WALKING | WALKING_UPSTAIRS | WALKING_DOWNSTAIRS | SITTING | STANDING | LAYING |
|---|---:|---:|---:|---:|---:|---:|
| WALKING | 430.4 (8.5%) | 2612.6 (51.8%) | 2002.6 (39.7%) | 0.0 (0.0%) | 0.0 (0.0%) | 0.4 (0.0%) |
| WALKING_UPSTAIRS | 83.4 (3.9%) | 1526.0 (71.9%) | 511.6 (24.1%) | 0.0 (0.0%) | 0.0 (0.0%) | 0.0 (0.0%) |
| WALKING_DOWNSTAIRS | 85.2 (4.9%) | 477.2 (27.6%) | 1163.4 (67.4%) | 0.0 (0.0%) | 0.0 (0.0%) | 0.2 (0.0%) |
| SITTING | 1.4 (0.0%) | 0.4 (0.0%) | 1.6 (0.0%) | 8.4 (0.2%) | 2.0 (0.0%) | 5058.2 (99.7%) |
| STANDING | 29.0 (0.6%) | 14.6 (0.3%) | 16.0 (0.4%) | 88.8 (1.9%) | 424.8 (9.3%) | 3991.8 (87.4%) |

### Confusion matrices — Phase 2 UCI test (all 6 classes)

Mean counts over seeds 42–46; values in parentheses are row-normalized percentages of each true class. Full 6-class UCI test set (2,947 windows).

#### UCI 6-class / Phase 2 / dws_cnn / float32

| true \ pred | WALKING | WALKING_UPSTAIRS | WALKING_DOWNSTAIRS | SITTING | STANDING | LAYING |
|---|---:|---:|---:|---:|---:|---:|
| WALKING | 489.0 (98.6%) | 6.8 (1.4%) | 0.2 (0.0%) | 0.0 (0.0%) | 0.0 (0.0%) | 0.0 (0.0%) |
| WALKING_UPSTAIRS | 4.0 (0.8%) | 466.2 (99.0%) | 0.8 (0.2%) | 0.0 (0.0%) | 0.0 (0.0%) | 0.0 (0.0%) |
| WALKING_DOWNSTAIRS | 0.0 (0.0%) | 2.4 (0.6%) | 417.6 (99.4%) | 0.0 (0.0%) | 0.0 (0.0%) | 0.0 (0.0%) |
| SITTING | 0.0 (0.0%) | 0.0 (0.0%) | 0.0 (0.0%) | 322.2 (65.6%) | 80.6 (16.4%) | 88.2 (18.0%) |
| STANDING | 0.0 (0.0%) | 0.2 (0.0%) | 0.0 (0.0%) | 66.4 (12.5%) | 465.0 (87.4%) | 0.4 (0.1%) |
| LAYING | 0.0 (0.0%) | 0.0 (0.0%) | 0.0 (0.0%) | 89.0 (16.6%) | 1.0 (0.2%) | 447.0 (83.2%) |

#### UCI 6-class / Phase 2 / dws_cnn / int8

| true \ pred | WALKING | WALKING_UPSTAIRS | WALKING_DOWNSTAIRS | SITTING | STANDING | LAYING |
|---|---:|---:|---:|---:|---:|---:|
| WALKING | 489.6 (98.7%) | 6.2 (1.2%) | 0.2 (0.0%) | 0.0 (0.0%) | 0.0 (0.0%) | 0.0 (0.0%) |
| WALKING_UPSTAIRS | 3.8 (0.8%) | 466.0 (98.9%) | 1.2 (0.3%) | 0.0 (0.0%) | 0.0 (0.0%) | 0.0 (0.0%) |
| WALKING_DOWNSTAIRS | 0.0 (0.0%) | 2.0 (0.5%) | 418.0 (99.5%) | 0.0 (0.0%) | 0.0 (0.0%) | 0.0 (0.0%) |
| SITTING | 0.0 (0.0%) | 0.0 (0.0%) | 0.0 (0.0%) | 294.4 (60.0%) | 102.6 (20.9%) | 94.0 (19.1%) |
| STANDING | 0.0 (0.0%) | 0.0 (0.0%) | 0.0 (0.0%) | 50.2 (9.4%) | 480.8 (90.4%) | 1.0 (0.2%) |
| LAYING | 0.0 (0.0%) | 0.0 (0.0%) | 0.0 (0.0%) | 88.2 (16.4%) | 0.8 (0.1%) | 448.0 (83.4%) |

#### UCI 6-class / Phase 2 / res_se_cnn / float32

| true \ pred | WALKING | WALKING_UPSTAIRS | WALKING_DOWNSTAIRS | SITTING | STANDING | LAYING |
|---|---:|---:|---:|---:|---:|---:|
| WALKING | 488.8 (98.5%) | 6.8 (1.4%) | 0.4 (0.1%) | 0.0 (0.0%) | 0.0 (0.0%) | 0.0 (0.0%) |
| WALKING_UPSTAIRS | 1.2 (0.3%) | 469.4 (99.7%) | 0.4 (0.1%) | 0.0 (0.0%) | 0.0 (0.0%) | 0.0 (0.0%) |
| WALKING_DOWNSTAIRS | 0.8 (0.2%) | 1.4 (0.3%) | 417.8 (99.5%) | 0.0 (0.0%) | 0.0 (0.0%) | 0.0 (0.0%) |
| SITTING | 0.0 (0.0%) | 0.0 (0.0%) | 0.0 (0.0%) | 321.6 (65.5%) | 87.0 (17.7%) | 82.4 (16.8%) |
| STANDING | 0.0 (0.0%) | 0.0 (0.0%) | 0.0 (0.0%) | 22.8 (4.3%) | 506.8 (95.3%) | 2.4 (0.5%) |
| LAYING | 0.0 (0.0%) | 0.0 (0.0%) | 0.0 (0.0%) | 76.4 (14.2%) | 5.6 (1.0%) | 455.0 (84.7%) |

#### UCI 6-class / Phase 2 / res_se_cnn / int8

| true \ pred | WALKING | WALKING_UPSTAIRS | WALKING_DOWNSTAIRS | SITTING | STANDING | LAYING |
|---|---:|---:|---:|---:|---:|---:|
| WALKING | 489.2 (98.6%) | 6.4 (1.3%) | 0.4 (0.1%) | 0.0 (0.0%) | 0.0 (0.0%) | 0.0 (0.0%) |
| WALKING_UPSTAIRS | 1.2 (0.3%) | 469.4 (99.7%) | 0.4 (0.1%) | 0.0 (0.0%) | 0.0 (0.0%) | 0.0 (0.0%) |
| WALKING_DOWNSTAIRS | 0.8 (0.2%) | 0.8 (0.2%) | 418.4 (99.6%) | 0.0 (0.0%) | 0.0 (0.0%) | 0.0 (0.0%) |
| SITTING | 0.0 (0.0%) | 0.0 (0.0%) | 0.0 (0.0%) | 298.4 (60.8%) | 112.0 (22.8%) | 80.6 (16.4%) |
| STANDING | 0.0 (0.0%) | 0.0 (0.0%) | 0.0 (0.0%) | 20.4 (3.8%) | 509.2 (95.7%) | 2.4 (0.5%) |
| LAYING | 0.0 (0.0%) | 0.0 (0.0%) | 0.0 (0.0%) | 73.4 (13.7%) | 5.6 (1.0%) | 458.0 (85.3%) |

#### UCI 6-class / Phase 2 / cnn_gru / float32

| true \ pred | WALKING | WALKING_UPSTAIRS | WALKING_DOWNSTAIRS | SITTING | STANDING | LAYING |
|---|---:|---:|---:|---:|---:|---:|
| WALKING | 475.4 (95.8%) | 19.6 (4.0%) | 1.0 (0.2%) | 0.0 (0.0%) | 0.0 (0.0%) | 0.0 (0.0%) |
| WALKING_UPSTAIRS | 5.2 (1.1%) | 465.4 (98.8%) | 0.4 (0.1%) | 0.0 (0.0%) | 0.0 (0.0%) | 0.0 (0.0%) |
| WALKING_DOWNSTAIRS | 0.8 (0.2%) | 17.0 (4.0%) | 402.2 (95.8%) | 0.0 (0.0%) | 0.0 (0.0%) | 0.0 (0.0%) |
| SITTING | 0.0 (0.0%) | 0.0 (0.0%) | 0.0 (0.0%) | 321.6 (65.5%) | 83.2 (16.9%) | 86.2 (17.6%) |
| STANDING | 0.8 (0.2%) | 0.0 (0.0%) | 0.0 (0.0%) | 39.2 (7.4%) | 489.6 (92.0%) | 2.4 (0.5%) |
| LAYING | 0.0 (0.0%) | 0.0 (0.0%) | 0.0 (0.0%) | 86.4 (16.1%) | 1.2 (0.2%) | 449.4 (83.7%) |

#### UCI 6-class / Phase 2 / cnn_gru / int8

| true \ pred | WALKING | WALKING_UPSTAIRS | WALKING_DOWNSTAIRS | SITTING | STANDING | LAYING |
|---|---:|---:|---:|---:|---:|---:|
| WALKING | 474.6 (95.7%) | 20.2 (4.1%) | 1.2 (0.2%) | 0.0 (0.0%) | 0.0 (0.0%) | 0.0 (0.0%) |
| WALKING_UPSTAIRS | 5.4 (1.1%) | 465.2 (98.8%) | 0.4 (0.1%) | 0.0 (0.0%) | 0.0 (0.0%) | 0.0 (0.0%) |
| WALKING_DOWNSTAIRS | 0.8 (0.2%) | 16.8 (4.0%) | 402.4 (95.8%) | 0.0 (0.0%) | 0.0 (0.0%) | 0.0 (0.0%) |
| SITTING | 0.0 (0.0%) | 0.0 (0.0%) | 0.0 (0.0%) | 307.8 (62.7%) | 99.6 (20.3%) | 83.6 (17.0%) |
| STANDING | 0.6 (0.1%) | 0.0 (0.0%) | 0.0 (0.0%) | 36.4 (6.8%) | 492.8 (92.6%) | 2.2 (0.4%) |
| LAYING | 0.0 (0.0%) | 0.0 (0.0%) | 0.0 (0.0%) | 89.2 (16.6%) | 1.8 (0.3%) | 446.0 (83.1%) |

#### UCI 6-class / Phase 2 / dilated_tcn / float32

| true \ pred | WALKING | WALKING_UPSTAIRS | WALKING_DOWNSTAIRS | SITTING | STANDING | LAYING |
|---|---:|---:|---:|---:|---:|---:|
| WALKING | 489.2 (98.6%) | 5.8 (1.2%) | 1.0 (0.2%) | 0.0 (0.0%) | 0.0 (0.0%) | 0.0 (0.0%) |
| WALKING_UPSTAIRS | 3.0 (0.6%) | 467.0 (99.2%) | 1.0 (0.2%) | 0.0 (0.0%) | 0.0 (0.0%) | 0.0 (0.0%) |
| WALKING_DOWNSTAIRS | 0.0 (0.0%) | 1.2 (0.3%) | 418.8 (99.7%) | 0.0 (0.0%) | 0.0 (0.0%) | 0.0 (0.0%) |
| SITTING | 0.0 (0.0%) | 0.0 (0.0%) | 0.0 (0.0%) | 379.4 (77.3%) | 40.0 (8.1%) | 71.6 (14.6%) |
| STANDING | 0.0 (0.0%) | 0.0 (0.0%) | 0.0 (0.0%) | 28.8 (5.4%) | 500.2 (94.0%) | 3.0 (0.6%) |
| LAYING | 0.0 (0.0%) | 0.0 (0.0%) | 0.0 (0.0%) | 86.4 (16.1%) | 3.4 (0.6%) | 447.2 (83.3%) |

#### UCI 6-class / Phase 2 / dilated_tcn / int8

| true \ pred | WALKING | WALKING_UPSTAIRS | WALKING_DOWNSTAIRS | SITTING | STANDING | LAYING |
|---|---:|---:|---:|---:|---:|---:|
| WALKING | 489.0 (98.6%) | 6.2 (1.2%) | 0.8 (0.2%) | 0.0 (0.0%) | 0.0 (0.0%) | 0.0 (0.0%) |
| WALKING_UPSTAIRS | 2.4 (0.5%) | 467.6 (99.3%) | 1.0 (0.2%) | 0.0 (0.0%) | 0.0 (0.0%) | 0.0 (0.0%) |
| WALKING_DOWNSTAIRS | 0.0 (0.0%) | 1.2 (0.3%) | 418.8 (99.7%) | 0.0 (0.0%) | 0.0 (0.0%) | 0.0 (0.0%) |
| SITTING | 0.0 (0.0%) | 0.0 (0.0%) | 0.0 (0.0%) | 358.2 (73.0%) | 71.0 (14.5%) | 61.8 (12.6%) |
| STANDING | 0.2 (0.0%) | 0.0 (0.0%) | 0.0 (0.0%) | 26.6 (5.0%) | 504.0 (94.7%) | 1.2 (0.2%) |
| LAYING | 0.0 (0.0%) | 0.0 (0.0%) | 0.0 (0.0%) | 108.2 (20.1%) | 6.4 (1.2%) | 422.4 (78.7%) |

#### UCI 6-class / Phase 2 / ms_dws_tcn / float32

| true \ pred | WALKING | WALKING_UPSTAIRS | WALKING_DOWNSTAIRS | SITTING | STANDING | LAYING |
|---|---:|---:|---:|---:|---:|---:|
| WALKING | 482.4 (97.3%) | 13.2 (2.7%) | 0.4 (0.1%) | 0.0 (0.0%) | 0.0 (0.0%) | 0.0 (0.0%) |
| WALKING_UPSTAIRS | 5.0 (1.1%) | 463.8 (98.5%) | 2.2 (0.5%) | 0.0 (0.0%) | 0.0 (0.0%) | 0.0 (0.0%) |
| WALKING_DOWNSTAIRS | 1.2 (0.3%) | 2.2 (0.5%) | 416.6 (99.2%) | 0.0 (0.0%) | 0.0 (0.0%) | 0.0 (0.0%) |
| SITTING | 0.2 (0.0%) | 0.0 (0.0%) | 0.0 (0.0%) | 339.8 (69.2%) | 61.4 (12.5%) | 89.6 (18.2%) |
| STANDING | 0.6 (0.1%) | 0.0 (0.0%) | 0.0 (0.0%) | 21.2 (4.0%) | 506.4 (95.2%) | 3.8 (0.7%) |
| LAYING | 0.0 (0.0%) | 0.0 (0.0%) | 0.0 (0.0%) | 66.8 (12.4%) | 8.6 (1.6%) | 461.6 (86.0%) |

#### UCI 6-class / Phase 2 / ms_dws_tcn / int8

| true \ pred | WALKING | WALKING_UPSTAIRS | WALKING_DOWNSTAIRS | SITTING | STANDING | LAYING |
|---|---:|---:|---:|---:|---:|---:|
| WALKING | 482.4 (97.3%) | 13.0 (2.6%) | 0.6 (0.1%) | 0.0 (0.0%) | 0.0 (0.0%) | 0.0 (0.0%) |
| WALKING_UPSTAIRS | 5.0 (1.1%) | 464.0 (98.5%) | 2.0 (0.4%) | 0.0 (0.0%) | 0.0 (0.0%) | 0.0 (0.0%) |
| WALKING_DOWNSTAIRS | 1.2 (0.3%) | 2.0 (0.5%) | 416.8 (99.2%) | 0.0 (0.0%) | 0.0 (0.0%) | 0.0 (0.0%) |
| SITTING | 0.2 (0.0%) | 0.0 (0.0%) | 0.0 (0.0%) | 286.0 (58.2%) | 116.2 (23.7%) | 88.6 (18.0%) |
| STANDING | 0.6 (0.1%) | 0.0 (0.0%) | 0.0 (0.0%) | 13.6 (2.6%) | 515.0 (96.8%) | 2.8 (0.5%) |
| LAYING | 0.0 (0.0%) | 0.0 (0.0%) | 0.0 (0.0%) | 58.8 (10.9%) | 18.8 (3.5%) | 459.4 (85.5%) |

### Confusion matrices — original baseline UCI test (all 6 classes)

Original Phase 1 UCI-trained baseline models, full 6-class UCI test set. Mean counts over seeds 42–46; values in parentheses are row-normalized percentages.

#### UCI 6-class / original baseline / dws_cnn / float32

| true \ pred | WALKING | WALKING_UPSTAIRS | WALKING_DOWNSTAIRS | SITTING | STANDING | LAYING |
|---|---:|---:|---:|---:|---:|---:|
| WALKING | 478.0 (96.4%) | 0.2 (0.0%) | 17.8 (3.6%) | 0.0 (0.0%) | 0.0 (0.0%) | 0.0 (0.0%) |
| WALKING_UPSTAIRS | 1.4 (0.3%) | 449.2 (95.4%) | 20.4 (4.3%) | 0.0 (0.0%) | 0.0 (0.0%) | 0.0 (0.0%) |
| WALKING_DOWNSTAIRS | 0.2 (0.0%) | 0.6 (0.1%) | 419.2 (99.8%) | 0.0 (0.0%) | 0.0 (0.0%) | 0.0 (0.0%) |
| SITTING | 0.0 (0.0%) | 24.2 (4.9%) | 0.0 (0.0%) | 392.2 (79.9%) | 73.8 (15.0%) | 0.8 (0.2%) |
| STANDING | 0.0 (0.0%) | 1.4 (0.3%) | 0.0 (0.0%) | 76.2 (14.3%) | 454.4 (85.4%) | 0.0 (0.0%) |
| LAYING | 0.0 (0.0%) | 2.6 (0.5%) | 0.0 (0.0%) | 0.0 (0.0%) | 0.0 (0.0%) | 534.4 (99.5%) |

#### UCI 6-class / original baseline / dws_cnn / int8

| true \ pred | WALKING | WALKING_UPSTAIRS | WALKING_DOWNSTAIRS | SITTING | STANDING | LAYING |
|---|---:|---:|---:|---:|---:|---:|
| WALKING | 477.4 (96.2%) | 0.2 (0.0%) | 18.4 (3.7%) | 0.0 (0.0%) | 0.0 (0.0%) | 0.0 (0.0%) |
| WALKING_UPSTAIRS | 1.4 (0.3%) | 448.4 (95.2%) | 21.2 (4.5%) | 0.0 (0.0%) | 0.0 (0.0%) | 0.0 (0.0%) |
| WALKING_DOWNSTAIRS | 0.2 (0.0%) | 0.6 (0.1%) | 419.2 (99.8%) | 0.0 (0.0%) | 0.0 (0.0%) | 0.0 (0.0%) |
| SITTING | 0.0 (0.0%) | 24.0 (4.9%) | 0.0 (0.0%) | 393.6 (80.2%) | 72.6 (14.8%) | 0.8 (0.2%) |
| STANDING | 0.0 (0.0%) | 1.6 (0.3%) | 0.0 (0.0%) | 76.2 (14.3%) | 454.2 (85.4%) | 0.0 (0.0%) |
| LAYING | 0.0 (0.0%) | 3.4 (0.6%) | 0.0 (0.0%) | 0.0 (0.0%) | 0.0 (0.0%) | 533.6 (99.4%) |

#### UCI 6-class / original baseline / res_se_cnn / float32

| true \ pred | WALKING | WALKING_UPSTAIRS | WALKING_DOWNSTAIRS | SITTING | STANDING | LAYING |
|---|---:|---:|---:|---:|---:|---:|
| WALKING | 478.0 (96.4%) | 1.4 (0.3%) | 16.6 (3.3%) | 0.0 (0.0%) | 0.0 (0.0%) | 0.0 (0.0%) |
| WALKING_UPSTAIRS | 1.6 (0.3%) | 444.0 (94.3%) | 25.4 (5.4%) | 0.0 (0.0%) | 0.0 (0.0%) | 0.0 (0.0%) |
| WALKING_DOWNSTAIRS | 1.0 (0.2%) | 0.2 (0.0%) | 418.8 (99.7%) | 0.0 (0.0%) | 0.0 (0.0%) | 0.0 (0.0%) |
| SITTING | 0.0 (0.0%) | 18.2 (3.7%) | 0.0 (0.0%) | 389.8 (79.4%) | 82.4 (16.8%) | 0.6 (0.1%) |
| STANDING | 0.8 (0.2%) | 3.0 (0.6%) | 0.0 (0.0%) | 49.8 (9.4%) | 478.4 (89.9%) | 0.0 (0.0%) |
| LAYING | 0.0 (0.0%) | 0.0 (0.0%) | 0.0 (0.0%) | 0.0 (0.0%) | 0.0 (0.0%) | 537.0 (100.0%) |

#### UCI 6-class / original baseline / res_se_cnn / int8

| true \ pred | WALKING | WALKING_UPSTAIRS | WALKING_DOWNSTAIRS | SITTING | STANDING | LAYING |
|---|---:|---:|---:|---:|---:|---:|
| WALKING | 477.8 (96.3%) | 1.4 (0.3%) | 16.8 (3.4%) | 0.0 (0.0%) | 0.0 (0.0%) | 0.0 (0.0%) |
| WALKING_UPSTAIRS | 1.8 (0.4%) | 444.0 (94.3%) | 25.2 (5.4%) | 0.0 (0.0%) | 0.0 (0.0%) | 0.0 (0.0%) |
| WALKING_DOWNSTAIRS | 1.0 (0.2%) | 0.4 (0.1%) | 418.6 (99.7%) | 0.0 (0.0%) | 0.0 (0.0%) | 0.0 (0.0%) |
| SITTING | 0.0 (0.0%) | 20.0 (4.1%) | 0.0 (0.0%) | 386.6 (78.7%) | 83.6 (17.0%) | 0.8 (0.2%) |
| STANDING | 1.0 (0.2%) | 3.2 (0.6%) | 0.0 (0.0%) | 47.6 (8.9%) | 480.2 (90.3%) | 0.0 (0.0%) |
| LAYING | 0.0 (0.0%) | 0.0 (0.0%) | 0.0 (0.0%) | 0.0 (0.0%) | 0.0 (0.0%) | 537.0 (100.0%) |

#### UCI 6-class / original baseline / cnn_gru / float32

| true \ pred | WALKING | WALKING_UPSTAIRS | WALKING_DOWNSTAIRS | SITTING | STANDING | LAYING |
|---|---:|---:|---:|---:|---:|---:|
| WALKING | 478.6 (96.5%) | 4.2 (0.8%) | 13.2 (2.7%) | 0.0 (0.0%) | 0.0 (0.0%) | 0.0 (0.0%) |
| WALKING_UPSTAIRS | 4.8 (1.0%) | 445.2 (94.5%) | 21.0 (4.5%) | 0.0 (0.0%) | 0.0 (0.0%) | 0.0 (0.0%) |
| WALKING_DOWNSTAIRS | 9.4 (2.2%) | 10.8 (2.6%) | 399.8 (95.2%) | 0.0 (0.0%) | 0.0 (0.0%) | 0.0 (0.0%) |
| SITTING | 0.2 (0.0%) | 2.0 (0.4%) | 0.0 (0.0%) | 401.8 (81.8%) | 82.6 (16.8%) | 4.4 (0.9%) |
| STANDING | 1.0 (0.2%) | 3.4 (0.6%) | 0.0 (0.0%) | 30.0 (5.6%) | 497.6 (93.5%) | 0.0 (0.0%) |
| LAYING | 0.0 (0.0%) | 0.0 (0.0%) | 0.0 (0.0%) | 0.0 (0.0%) | 0.0 (0.0%) | 537.0 (100.0%) |

#### UCI 6-class / original baseline / cnn_gru / int8

| true \ pred | WALKING | WALKING_UPSTAIRS | WALKING_DOWNSTAIRS | SITTING | STANDING | LAYING |
|---|---:|---:|---:|---:|---:|---:|
| WALKING | 479.8 (96.7%) | 3.6 (0.7%) | 12.6 (2.5%) | 0.0 (0.0%) | 0.0 (0.0%) | 0.0 (0.0%) |
| WALKING_UPSTAIRS | 4.6 (1.0%) | 445.8 (94.6%) | 20.6 (4.4%) | 0.0 (0.0%) | 0.0 (0.0%) | 0.0 (0.0%) |
| WALKING_DOWNSTAIRS | 9.4 (2.2%) | 11.8 (2.8%) | 398.8 (95.0%) | 0.0 (0.0%) | 0.0 (0.0%) | 0.0 (0.0%) |
| SITTING | 0.4 (0.1%) | 2.0 (0.4%) | 0.0 (0.0%) | 401.4 (81.8%) | 82.6 (16.8%) | 4.6 (0.9%) |
| STANDING | 1.0 (0.2%) | 3.8 (0.7%) | 0.0 (0.0%) | 32.4 (6.1%) | 494.8 (93.0%) | 0.0 (0.0%) |
| LAYING | 0.0 (0.0%) | 0.0 (0.0%) | 0.0 (0.0%) | 0.0 (0.0%) | 0.0 (0.0%) | 537.0 (100.0%) |

#### UCI 6-class / original baseline / dilated_tcn / float32

| true \ pred | WALKING | WALKING_UPSTAIRS | WALKING_DOWNSTAIRS | SITTING | STANDING | LAYING |
|---|---:|---:|---:|---:|---:|---:|
| WALKING | 483.4 (97.5%) | 1.8 (0.4%) | 10.8 (2.2%) | 0.0 (0.0%) | 0.0 (0.0%) | 0.0 (0.0%) |
| WALKING_UPSTAIRS | 5.0 (1.1%) | 440.8 (93.6%) | 25.2 (5.4%) | 0.0 (0.0%) | 0.0 (0.0%) | 0.0 (0.0%) |
| WALKING_DOWNSTAIRS | 0.0 (0.0%) | 1.2 (0.3%) | 418.8 (99.7%) | 0.0 (0.0%) | 0.0 (0.0%) | 0.0 (0.0%) |
| SITTING | 0.6 (0.1%) | 8.2 (1.7%) | 0.0 (0.0%) | 398.8 (81.2%) | 78.2 (15.9%) | 5.2 (1.1%) |
| STANDING | 0.0 (0.0%) | 0.0 (0.0%) | 0.0 (0.0%) | 71.2 (13.4%) | 460.8 (86.6%) | 0.0 (0.0%) |
| LAYING | 0.0 (0.0%) | 3.6 (0.7%) | 0.0 (0.0%) | 0.0 (0.0%) | 0.0 (0.0%) | 533.4 (99.3%) |

#### UCI 6-class / original baseline / dilated_tcn / int8

| true \ pred | WALKING | WALKING_UPSTAIRS | WALKING_DOWNSTAIRS | SITTING | STANDING | LAYING |
|---|---:|---:|---:|---:|---:|---:|
| WALKING | 483.6 (97.5%) | 1.8 (0.4%) | 10.6 (2.1%) | 0.0 (0.0%) | 0.0 (0.0%) | 0.0 (0.0%) |
| WALKING_UPSTAIRS | 4.6 (1.0%) | 441.0 (93.6%) | 25.4 (5.4%) | 0.0 (0.0%) | 0.0 (0.0%) | 0.0 (0.0%) |
| WALKING_DOWNSTAIRS | 0.0 (0.0%) | 1.6 (0.4%) | 418.4 (99.6%) | 0.0 (0.0%) | 0.0 (0.0%) | 0.0 (0.0%) |
| SITTING | 0.2 (0.0%) | 9.0 (1.8%) | 0.0 (0.0%) | 399.2 (81.3%) | 77.6 (15.8%) | 5.0 (1.0%) |
| STANDING | 0.0 (0.0%) | 0.2 (0.0%) | 0.0 (0.0%) | 70.0 (13.2%) | 461.8 (86.8%) | 0.0 (0.0%) |
| LAYING | 0.0 (0.0%) | 3.8 (0.7%) | 0.0 (0.0%) | 0.0 (0.0%) | 0.0 (0.0%) | 533.2 (99.3%) |

#### UCI 6-class / original baseline / ms_dws_tcn / float32

| true \ pred | WALKING | WALKING_UPSTAIRS | WALKING_DOWNSTAIRS | SITTING | STANDING | LAYING |
|---|---:|---:|---:|---:|---:|---:|
| WALKING | 474.2 (95.6%) | 2.8 (0.6%) | 19.0 (3.8%) | 0.0 (0.0%) | 0.0 (0.0%) | 0.0 (0.0%) |
| WALKING_UPSTAIRS | 3.8 (0.8%) | 447.8 (95.1%) | 19.4 (4.1%) | 0.0 (0.0%) | 0.0 (0.0%) | 0.0 (0.0%) |
| WALKING_DOWNSTAIRS | 4.4 (1.0%) | 4.8 (1.1%) | 410.8 (97.8%) | 0.0 (0.0%) | 0.0 (0.0%) | 0.0 (0.0%) |
| SITTING | 0.8 (0.2%) | 12.4 (2.5%) | 0.0 (0.0%) | 397.6 (81.0%) | 78.6 (16.0%) | 1.6 (0.3%) |
| STANDING | 1.0 (0.2%) | 1.2 (0.2%) | 0.0 (0.0%) | 60.6 (11.4%) | 469.2 (88.2%) | 0.0 (0.0%) |
| LAYING | 0.0 (0.0%) | 3.0 (0.6%) | 0.0 (0.0%) | 0.0 (0.0%) | 0.0 (0.0%) | 534.0 (99.4%) |

#### UCI 6-class / original baseline / ms_dws_tcn / int8

| true \ pred | WALKING | WALKING_UPSTAIRS | WALKING_DOWNSTAIRS | SITTING | STANDING | LAYING |
|---|---:|---:|---:|---:|---:|---:|
| WALKING | 473.2 (95.4%) | 3.4 (0.7%) | 19.4 (3.9%) | 0.0 (0.0%) | 0.0 (0.0%) | 0.0 (0.0%) |
| WALKING_UPSTAIRS | 4.0 (0.8%) | 447.2 (94.9%) | 19.8 (4.2%) | 0.0 (0.0%) | 0.0 (0.0%) | 0.0 (0.0%) |
| WALKING_DOWNSTAIRS | 4.6 (1.1%) | 4.8 (1.1%) | 410.6 (97.8%) | 0.0 (0.0%) | 0.0 (0.0%) | 0.0 (0.0%) |
| SITTING | 1.0 (0.2%) | 12.4 (2.5%) | 0.0 (0.0%) | 389.0 (79.2%) | 87.2 (17.8%) | 1.4 (0.3%) |
| STANDING | 1.0 (0.2%) | 1.0 (0.2%) | 0.0 (0.0%) | 49.2 (9.2%) | 480.8 (90.4%) | 0.0 (0.0%) |
| LAYING | 0.0 (0.0%) | 2.8 (0.5%) | 0.0 (0.0%) | 0.0 (0.0%) | 0.0 (0.0%) | 534.2 (99.5%) |

## 4. Parameter counts, int8 sizes, and unsupported ops

Parameter counts are from the Phase 2 Keras inference models; int8 sizes are actual `.tflite` file sizes over seeds 42–46. All 50 Phase 2 flatbuffers (5 models × 5 seeds × 2 precisions) were parsed with `har6.verify.parse_flatbuffer`; op names were checked against the existing HAR6 firmware resolver in `har6/firmware/main/main.cc`. No Phase 2 device firmware build or device run was performed.

| model | params | int8 size bytes (mean ± SD, range) | int8 size KiB (mean) | ops | unsupported ops |
|---|---:|---:|---:|---|---|
| dws_cnn | 11908 | 31693 ± 70 (31608–31784) | 30.95 | CONV_2D, DEPTHWISE_CONV_2D, EXPAND_DIMS, FULLY_CONNECTED, MAX_POOL_2D, MEAN, RESHAPE, SOFTMAX | none |
| res_se_cnn | 21662 | 52440 ± 37 (52384–52472) | 51.21 | ADD, CONCATENATION, CONV_2D, DEPTHWISE_CONV_2D, EXPAND_DIMS, FULLY_CONNECTED, LOGISTIC, MAX_POOL_2D, MEAN, MUL, PACK, REDUCE_MAX, RESHAPE, SHAPE, SOFTMAX, STRIDED_SLICE | none |
| cnn_gru | 24454 | 93824 ± 72 (93696–93856) | 91.62 | ADD, CONV_2D, EXPAND_DIMS, FILL, FULLY_CONNECTED, LOGISTIC, MAX_POOL_2D, MUL, PACK, RESHAPE, SHAPE, SOFTMAX, SPLIT, STRIDED_SLICE, SUB, TANH, TRANSPOSE, UNPACK | none |
| dilated_tcn | 25222 | 64622 ± 101 (64520–64792) | 63.11 | ADD, CONV_2D, EXPAND_DIMS, FULLY_CONNECTED, MEAN, RESHAPE, SOFTMAX | none |
| ms_dws_tcn | 15190 | 48334 ± 24 (48304–48352) | 47.20 | CONCATENATION, CONV_2D, DEPTHWISE_CONV_2D, EXPAND_DIMS, FULLY_CONNECTED, MEAN, RESHAPE, SOFTMAX | none |

Unsupported-op check: **PASS**. No CUSTOM ops or space-to-batch ops are present; all `ops` are standard TFLite builtins registered by the existing firmware resolver. Static verification failures: none

## Artifact locations

* Phase 2 features/diagnostics, scalers, calibration indices, runs, predictions, and aggregate tables: `har6/results/crossds/gravity/`.
* This summary: `har6/results/crossds/phase2/SUMMARY.md`.
* Phase 1 unrotated baseline: `har6/results/crossds/` and `har6/results/runs/baseline/`.
* Post-hoc orientation diagnostic (separate, labelled): `har6/results/crossds/orientation_diagnostic/`.
