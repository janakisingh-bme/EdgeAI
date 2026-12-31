# RealWorld 2016 preflight — NO PREDICTIONS RUN

**Status:** preflight only. No TFLite model was invoked. This report is the mandatory stop before evaluation; evaluation requires explicit user approval after reviewing these numbers.

Protocol: `har6\results\crossds\realworld\PROTOCOL.md` (SHA-256 `71eb7f3ce3065688c891db9c0e84ac4cfbab379d4f43fee1d5e9ffe260634456`).
Amendment 1 applied before any prediction: trim 2 s only at the start and end of each original paired trial recording, not at internal gap splits; filters reset per segment and segments shorter than 128 samples after trial-boundary trimming are discarded.

## Gate summary

**Overall preflight gate: PASS**

| check | result |
|---|---|
| artifacts_tflite_all_present | **PASS** |
| artifacts_manifests_shapes_ok | **PASS** |
| scalers_channels_ok | **PASS** |
| subjects_1_to_15_present | **PASS** |
| all_positions_activities_have_windows | **PASS** |
| all_six_labels_present | **PASS** |
| label_mapping_matches_config | **PASS** |
| units_acc_mps2_and_g_plausible | **PASS** |
| units_gyro_rads_plausible | **PASS** |
| timestamps_ms_plausible | **PASS** |
| gap_duration_diagnostics_present | **PASS** |

Frozen model artifacts: **100 / 100** TFLite files present; manifests/shapes ok = **True**; scaler channels ok = **True**. SHA-256 hashes for every model, manifest, scaler and protocol are in `freeze_manifest.json`.

## 1. Data scope and label mapping

* Subjects found (15): proband1, proband2, proband3, proband4, proband5, proband6, proband7, proband8, proband9, proband10, proband11, proband12, proband13, proband14, proband15
* Root: `realworld2016_dataset`
* Primary position: **waist**; secondary position: **thigh** (evaluated separately, never pooled).
* Excluded activities: `jumping`, `running`. Excluded sensors: `gps`, `mag`, `lig`, `mic`, `sqlite`.
* Acceleration signs are unchanged (no iOS sign flip); conversion is `acc_mps2 / 9.80665` -> g. Gyro remains rad/s.

| RealWorld activity | class index | HAR6 label |
|---|---:|---|
| walking | 0 | WALKING |
| climbingup | 1 | WALKING_UPSTAIRS |
| climbingdown | 2 | WALKING_DOWNSTAIRS |
| sitting | 3 | SITTING |
| standing | 4 | STANDING |
| lying | 5 | LAYING |

## 2. Units and timestamp checks

Values below are on the synchronized 50 Hz streams **before** the median/low-pass/gravity filters and before trimming. `acc norm` is the three-axis vector magnitude in m/s^2 (and converted g); `gyro norm` is in rad/s. Percentiles are over synchronized samples. Expected stationary acceleration magnitude is ~9.81 m/s^2 (~1 g).

| position | activity | sync samples | acc norm mean ± SD (m/s^2) | acc norm mean (g) | acc p5–p95 (g) | gyro norm mean ± SD (rad/s) | gyro p95 (rad/s) |
|---|---|---:|---:|---:|---:|---:|---:|
| waist | walking | 469171 | 10.2916 ± 3.1304 | 1.0494 | [0.5544, 1.6156] | 0.5999 ± 0.3394 | 1.2237 |
| waist | climbingup | 456350 | 10.0907 ± 2.8474 | 1.0290 | [0.6136, 1.6032] | 0.6842 ± 0.4146 | 1.4669 |
| waist | climbingdown | 366048 | 10.1932 ± 3.8567 | 1.0394 | [0.5152, 1.8839] | 0.8343 ± 0.5410 | 1.8414 |
| waist | sitting | 465765 | 9.8763 ± 0.1705 | 1.0071 | [0.9901, 1.0215] | 0.0888 ± 0.1315 | 0.2631 |
| waist | standing | 460064 | 9.9069 ± 0.1981 | 1.0102 | [0.9804, 1.0340] | 0.1098 ± 0.1241 | 0.3199 |
| waist | lying | 467130 | 9.7727 ± 0.2031 | 0.9965 | [0.9836, 1.0125] | 0.0752 ± 0.1525 | 0.1544 |
| thigh | walking | 466216 | 10.5873 ± 4.3301 | 1.0796 | [0.4099, 1.9257] | 2.0181 ± 1.2049 | 4.2586 |
| thigh | climbingup | 454592 | 10.0741 ± 3.4607 | 1.0273 | [0.4982, 1.6819] | 1.6736 ± 1.0870 | 3.6079 |
| thigh | climbingdown | 363772 | 10.3435 ± 4.2812 | 1.0547 | [0.4330, 1.9274] | 1.9873 ± 1.3884 | 4.6001 |
| thigh | sitting | 463967 | 9.4974 ± 0.2373 | 0.9685 | [0.9485, 0.9969] | 0.1436 ± 0.1339 | 0.2676 |
| thigh | standing | 459172 | 9.6219 ± 0.2094 | 0.9812 | [0.9627, 1.0132] | 0.1967 ± 0.1947 | 0.4624 |
| thigh | lying | 466559 | 9.5819 ± 0.2725 | 0.9771 | [0.9479, 1.0003] | 0.1516 ± 0.1707 | 0.2001 |

### Timestamp / synchronization diagnostics

| position | trials | raw acc/gyr samples | duplicate acc/gyr times | out-of-order acc/gyr | acc/gyr gaps >0.2 s | common segments | short segments (no windows) | retained segments | synchronized samples |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| waist | 102 | 2777807/2849231 | 0/0 | 0/0 | 1888/1923 | 2212 | 239 | 1973 | 2684528 |
| thigh | 102 | 2776545/2776201 | 0/0 | 0/0 | 1937/1955 | 2456 | 410 | 2046 | 2674278 |

Gap rule: split each sensor stream when the timestamp difference is strictly greater than 0.2 s (200 ms), intersect valid intervals, then resample both sensors on a common 50 Hz grid by linear interpolation. Duplicate timestamps are averaged; out-of-order rows are sorted before synchronization.

### Gap-duration distribution (>0.2 s)

Gap duration is the consecutive-sample timestamp difference in milliseconds. `acc` and `gyr` are raw sensor gaps; `common_sync` is the timestamp difference between consecutive common-grid segments. Bins are left-open/right-closed in seconds except the final >5 s bin.

| position | source | n | min ms | p25 ms | median ms | p75 ms | p95 ms | max ms | 0.2–0.5 s | 0.5–1 s | 1–2 s | 2–5 s | >5 s |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| waist | acc | 1888 | 201.0 | 273.0 | 1039.0 | 1478.0 | 1664.0 | 2836.0 | 808 | 112 | 963 | 5 | 0 |
| waist | gyr | 1923 | 201.0 | 266.0 | 1005.0 | 1477.0 | 1663.8 | 2733.0 | 843 | 116 | 961 | 3 | 0 |
| waist | common_sync | 2110 | 220.0 | 280.0 | 990.0 | 1500.0 | 1680.0 | 2860.0 | 940 | 134 | 1031 | 5 | 0 |
| thigh | acc | 1937 | 201.0 | 261.0 | 1080.0 | 1480.0 | 1662.0 | 2260.0 | 871 | 71 | 993 | 2 | 0 |
| thigh | gyr | 1955 | 201.0 | 262.0 | 1070.0 | 1480.5 | 1664.3 | 2346.0 | 886 | 78 | 989 | 2 | 0 |
| thigh | common_sync | 2354 | 220.0 | 280.0 | 980.0 | 1500.0 | 1700.0 | 2360.0 | 1097 | 94 | 1160 | 3 | 0 |

## 3. Window counts

Preprocessing per gap-split segment (filters reset per segment): 3-sample median + causal 20 Hz Butterworth -> (gravity filter/features for Phase 2) -> apply 2 s trim only at the start/end of the original paired trial timeline (not internal gap boundaries, Amendment 1) -> 128-sample windows, step 64. Segments with fewer than 128 samples remaining after trial-boundary trimming are discarded (no windows).

| position | activity | label | subjects | trials | common segments | discarded/no-window | retained segments | windows |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| waist | walking | 0 | 15 | 15 | 413 | 54 | 359 | 6694 |
| waist | climbingup | 1 | 15 | 21 | 395 | 49 | 346 | 6504 |
| waist | climbingdown | 2 | 15 | 21 | 331 | 41 | 290 | 5198 |
| waist | sitting | 3 | 15 | 15 | 362 | 43 | 319 | 6727 |
| waist | standing | 4 | 15 | 15 | 364 | 28 | 336 | 6609 |
| waist | lying | 5 | 15 | 15 | 347 | 24 | 323 | 6761 |
| thigh | walking | 0 | 15 | 15 | 489 | 96 | 393 | 6574 |
| thigh | climbingup | 1 | 15 | 21 | 442 | 71 | 371 | 6432 |
| thigh | climbingdown | 2 | 15 | 21 | 361 | 71 | 290 | 5125 |
| thigh | sitting | 3 | 15 | 15 | 400 | 65 | 335 | 6646 |
| thigh | standing | 4 | 15 | 15 | 419 | 68 | 351 | 6542 |
| thigh | lying | 5 | 15 | 15 | 345 | 39 | 306 | 6770 |

### Windows by subject and position

| subject | waist windows | thigh windows |
|---|---:|---:|
| proband1 | 2603 | 2624 |
| proband2 | 2289 | 2303 |
| proband3 | 2619 | 2586 |
| proband4 | 2882 | 2751 |
| proband5 | 2616 | 2642 |
| proband6 | 2501 | 2499 |
| proband7 | 2616 | 2552 |
| proband8 | 2932 | 2941 |
| proband9 | 2536 | 2503 |
| proband10 | 2397 | 2368 |
| proband11 | 2573 | 2606 |
| proband12 | 2402 | 2336 |
| proband13 | 2551 | 2548 |
| proband14 | 2394 | 2425 |
| proband15 | 2582 | 2405 |

Full per-subject/per-activity window counts are in `window_counts_by_subject_activity.csv`; per-segment counts and trial-boundary trim amounts are in `segment_summary.csv`.

## 4. Per-activity six-channel statistics

Each cell is **mean ± SD [5th percentile, 95th percentile]** over all 128-sample window time samples of that activity (population SD). `raw_baseline` uses the six preprocessed raw channels; `gravity` uses the six Phase 2 gravity features. Unscaled tables are shown here; `uci_scaled` versions use the frozen UCI scalers with no refit and are included in the tables below and in `channel_stats.csv`.

### Raw-channel baseline inputs — waist (primary), unscaled

| channel | walking | climbingup | climbingdown | sitting | standing | lying |
|---|---:|---:|---:|---:|---:|---:|
| total_acc_x | 0.8596 ± 0.5906 [-0.8353, 1.5060] | 0.6389 ± 0.8027 [-0.9924, 1.5042] | 0.8383 ± 0.6382 [-0.7792, 1.7460] | 0.8524 ± 0.1408 [0.5481, 1.0145] | 0.8562 ± 0.4884 [-0.9631, 1.0226] | 0.1238 ± 0.1998 [-0.1306, 0.4436] |
| total_acc_y | -0.0099 ± 0.1780 [-0.3018, 0.2770] | -0.0150 ± 0.1558 [-0.2669, 0.2378] | -0.0044 ± 0.2189 [-0.3543, 0.3457] | -0.0025 ± 0.0734 [-0.1116, 0.1270] | -0.0040 ± 0.0527 [-0.0821, 0.0905] | -0.0803 ± 0.1803 [-0.2620, 0.1454] |
| total_acc_z | 0.0388 ± 0.2458 [-0.4062, 0.4032] | -0.0931 ± 0.2116 [-0.4607, 0.2275] | 0.0508 ± 0.2237 [-0.3529, 0.3651] | 0.4379 ± 0.2659 [0.0245, 0.8244] | 0.1402 ± 0.1626 [-0.1267, 0.3804] | 0.9291 ± 0.1884 [0.4747, 0.9988] |
| body_gyro_x | 0.0067 ± 0.4538 [-0.6978, 0.7528] | 0.1128 ± 0.5555 [-0.7341, 1.0840] | -0.1159 ± 0.6753 [-1.2600, 0.9439] | 0.0083 ± 0.0767 [-0.0507, 0.0837] | 0.0070 ± 0.1307 [-0.1531, 0.1704] | 0.0104 ± 0.0930 [-0.0669, 0.1008] |
| body_gyro_y | -0.0026 ± 0.3739 [-0.5867, 0.5952] | -0.0062 ± 0.4203 [-0.7059, 0.6466] | 0.0153 ± 0.5521 [-0.8348, 0.8147] | 0.0143 ± 0.1276 [-0.0950, 0.2430] | 0.0115 ± 0.0828 [-0.1057, 0.1290] | 0.0015 ± 0.1266 [-0.0747, 0.0886] |
| body_gyro_z | -0.0070 ± 0.2747 [-0.4422, 0.4413] | -0.0463 ± 0.3346 [-0.5854, 0.4988] | -0.0257 ± 0.3503 [-0.5889, 0.5222] | 0.0035 ± 0.0406 [-0.0364, 0.0523] | -0.0100 ± 0.0510 [-0.0783, 0.0506] | 0.0014 ± 0.0564 [-0.0626, 0.0527] |

### Raw-channel baseline inputs — waist (primary), UCI-scaled

| channel | walking | climbingup | climbingdown | sitting | standing | lying |
|---|---:|---:|---:|---:|---:|---:|
| total_acc_x | 0.1326 ± 1.4261 [-3.9605, 1.6933] | -0.4005 ± 1.9384 [-4.3399, 1.6889] | 0.0809 ± 1.5412 [-3.8250, 2.2729] | 0.1150 ± 0.3400 [-0.6197, 0.5066] | 0.1244 ± 1.1794 [-4.2690, 0.5260] | -1.6444 ± 0.4824 [-2.2588, -0.8721] |
| total_acc_y | -0.0990 ± 0.4551 [-0.8454, 0.6350] | -0.1119 ± 0.3985 [-0.7560, 0.5348] | -0.0849 ± 0.5598 [-0.9798, 0.8107] | -0.0800 ± 0.1877 [-0.3591, 0.2514] | -0.0838 ± 0.1348 [-0.2834, 0.1579] | -0.2789 ± 0.4611 [-0.7437, 0.2982] |
| total_acc_z | -0.1334 ± 0.6870 [-1.3771, 0.8851] | -0.5020 ± 0.5915 [-1.5295, 0.3942] | -0.0999 ± 0.6254 [-1.2281, 0.7786] | 0.9822 ± 0.7433 [-0.1732, 2.0624] | 0.1501 ± 0.4544 [-0.5958, 0.8216] | 2.3552 ± 0.5266 [1.0849, 2.5501] |
| body_gyro_x | 0.0153 ± 1.1155 [-1.7164, 1.8491] | 0.2760 ± 1.3656 [-1.8058, 2.6632] | -0.2862 ± 1.6601 [-3.0984, 2.3190] | 0.0191 ± 0.1886 [-0.1260, 0.2045] | 0.0159 ± 0.3214 [-0.3775, 0.4177] | 0.0242 ± 0.2286 [-0.1657, 0.2465] |
| body_gyro_y | -0.0045 ± 0.9792 [-1.5342, 1.5608] | -0.0141 ± 1.1008 [-1.8465, 1.6953] | 0.0423 ± 1.4458 [-2.1841, 2.1356] | 0.0395 ± 0.3342 [-0.2467, 0.6387] | 0.0323 ± 0.2169 [-0.2746, 0.3400] | 0.0062 ± 0.3316 [-0.1935, 0.2341] |
| body_gyro_z | -0.0280 ± 1.0743 [-1.7294, 1.7250] | -0.1813 ± 1.3085 [-2.2893, 1.9498] | -0.1008 ± 1.3697 [-2.3033, 2.0414] | 0.0134 ± 0.1589 [-0.1430, 0.2039] | -0.0394 ± 0.1993 [-0.3064, 0.1974] | 0.0049 ± 0.2205 [-0.2453, 0.2058] |

### Phase 2 gravity features — waist (primary), unscaled

| channel | walking | climbingup | climbingdown | sitting | standing | lying |
|---|---:|---:|---:|---:|---:|---:|
| vertical_linear_acc | 0.0217 ± 0.3213 [-0.4632, 0.5680] | 0.0187 ± 0.3047 [-0.4039, 0.5960] | 0.0207 ± 0.4035 [-0.5106, 0.8390] | 0.0181 ± 0.1298 [-0.0423, 0.0351] | 0.0209 ± 0.1329 [-0.0437, 0.0615] | 0.0164 ± 0.1334 [-0.0462, 0.0389] |
| horizontal_linear_acc_mag | 0.2345 ± 0.1542 [0.0471, 0.5344] | 0.1953 ± 0.1317 [0.0295, 0.4426] | 0.2347 ± 0.1697 [0.0452, 0.5699] | 0.0261 ± 0.0602 [0.0020, 0.0743] | 0.0269 ± 0.0296 [0.0034, 0.0781] | 0.0207 ± 0.0790 [0.0015, 0.0381] |
| total_acc_mag_minus_1 | 0.0433 ± 0.3050 [-0.4389, 0.5721] | 0.0254 ± 0.2812 [-0.3808, 0.5730] | 0.0321 ± 0.3813 [-0.4796, 0.8259] | 0.0069 ± 0.0188 [-0.0093, 0.0205] | 0.0100 ± 0.0211 [-0.0185, 0.0319] | -0.0038 ± 0.0215 [-0.0159, 0.0105] |
| vertical_gyro | 0.0043 ± 0.4540 [-0.6999, 0.7501] | 0.1315 ± 0.5400 [-0.6884, 1.0817] | -0.1233 ± 0.6757 [-1.2727, 0.9345] | 0.0077 ± 0.0759 [-0.0434, 0.0844] | 0.0036 ± 0.1338 [-0.1611, 0.1697] | 0.0002 ± 0.0758 [-0.0632, 0.0367] |
| horizontal_gyro_mag | 0.3798 ± 0.2664 [0.0739, 0.8879] | 0.4595 ± 0.3036 [0.0721, 1.0208] | 0.5048 ± 0.4140 [0.0906, 1.2558] | 0.0746 ± 0.1128 [0.0101, 0.2553] | 0.0673 ± 0.0661 [0.0116, 0.1774] | 0.0648 ± 0.1343 [0.0097, 0.1450] |
| gyro_mag | 0.5687 ± 0.3129 [0.1601, 1.1385] | 0.6728 ± 0.3994 [0.1390, 1.4240] | 0.8027 ± 0.5036 [0.2065, 1.7542] | 0.0876 ± 0.1282 [0.0165, 0.2620] | 0.1084 ± 0.1228 [0.0191, 0.3159] | 0.0738 ± 0.1501 [0.0144, 0.1509] |

### Phase 2 gravity features — waist (primary), UCI-scaled

| channel | walking | climbingup | climbingdown | sitting | standing | lying |
|---|---:|---:|---:|---:|---:|---:|
| vertical_linear_acc | -0.0513 ± 1.2104 [-1.8778, 2.0070] | -0.0623 ± 1.1479 [-1.6543, 2.1122] | -0.0549 ± 1.5201 [-2.0564, 3.0277] | -0.0648 ± 0.4890 [-0.2923, -0.0006] | -0.0543 ± 0.5006 [-0.2975, 0.0987] | -0.0712 ± 0.5027 [-0.3070, 0.0135] |
| horizontal_linear_acc_mag | 1.1925 ± 1.3049 [-0.3935, 3.7306] | 0.8606 ± 1.1149 [-0.5429, 2.9535] | 1.1937 ± 1.4364 [-0.4097, 4.0308] | -0.5710 ± 0.5097 [-0.7755, -0.1632] | -0.5643 ± 0.2501 [-0.7633, -0.1313] | -0.6167 ± 0.6685 [-0.7798, -0.4697] |
| total_acc_mag_minus_1 | 0.0531 ± 1.4777 [-2.2835, 2.6153] | -0.0336 ± 1.3625 [-2.0015, 2.6195] | -0.0013 ± 1.8476 [-2.4805, 3.8452] | -0.1232 ± 0.0913 [-0.2016, -0.0572] | -0.1081 ± 0.1023 [-0.2463, -0.0021] | -0.1750 ± 0.1043 [-0.2336, -0.1057] |
| vertical_gyro | 0.0097 ± 1.0663 [-1.6440, 1.7613] | 0.3085 ± 1.2681 [-1.6170, 2.5400] | -0.2899 ± 1.5869 [-2.9892, 2.1944] | 0.0178 ± 0.1782 [-0.1023, 0.1979] | 0.0081 ± 0.3143 [-0.3786, 0.3983] | 0.0003 ± 0.1780 [-0.1488, 0.0858] |
| horizontal_gyro_mag | 0.3211 ± 0.7555 [-0.5462, 1.7619] | 0.5472 ± 0.8610 [-0.5513, 2.1388] | 0.6756 ± 1.1738 [-0.4988, 2.8051] | -0.5443 ± 0.3198 [-0.7270, -0.0318] | -0.5648 ± 0.1875 [-0.7230, -0.2528] | -0.5719 ± 0.3807 [-0.7282, -0.3446] |
| gyro_mag | 0.3804 ± 0.6577 [-0.4784, 1.5779] | 0.5993 ± 0.8393 [-0.5227, 2.1778] | 0.8722 ± 1.0582 [-0.3807, 2.8718] | -0.6306 ± 0.2693 [-0.7801, -0.2642] | -0.5870 ± 0.2581 [-0.7745, -0.1508] | -0.6596 ± 0.3154 [-0.7844, -0.4976] |

### Raw-channel baseline inputs — thigh (secondary), unscaled

| channel | walking | climbingup | climbingdown | sitting | standing | lying |
|---|---:|---:|---:|---:|---:|---:|
| total_acc_x | -0.0044 ± 0.4339 [-0.6476, 0.8196] | -0.1397 ± 0.4439 [-0.9033, 0.7391] | -0.0566 ± 0.4281 [-0.7237, 0.7343] | -0.4866 ± 0.4030 [-0.9786, 0.2914] | -0.0152 ± 0.3180 [-0.5112, 0.8745] | -0.5871 ± 0.3444 [-0.9919, 0.2178] |
| total_acc_y | 0.8944 ± 0.4257 [0.1846, 1.5831] | 0.8189 ± 0.4056 [0.1355, 1.4919] | 0.8681 ± 0.4295 [0.1872, 1.6531] | 0.1917 ± 0.2108 [-0.1050, 0.4713] | 0.9041 ± 0.1476 [0.3854, 0.9818] | -0.0752 ± 0.2795 [-0.7171, 0.3505] |
| total_acc_z | 0.0261 ± 0.3330 [-0.4483, 0.6414] | 0.0813 ± 0.2791 [-0.3007, 0.6249] | 0.0932 ± 0.3011 [-0.3925, 0.5770] | 0.5870 ± 0.3361 [-0.0359, 0.9248] | 0.0051 ± 0.1476 [-0.1569, 0.3198] | 0.4492 ± 0.4539 [-0.8924, 0.9027] |
| body_gyro_x | 0.0139 ± 1.3077 [-2.4054, 2.0238] | -0.0410 ± 1.1954 [-2.2599, 1.7952] | 0.0296 ± 1.2729 [-2.3613, 1.9607] | 0.0027 ± 0.0862 [-0.0782, 0.1213] | 0.0022 ± 0.1260 [-0.1321, 0.1485] | 0.0053 ± 0.1064 [-0.1129, 0.1150] |
| body_gyro_y | 0.0075 ± 1.4909 [-2.3022, 2.4903] | 0.1040 ± 1.1660 [-1.6344, 2.0747] | -0.1261 ± 1.6168 [-2.6111, 2.3593] | -0.0008 ± 0.1263 [-0.1997, 0.1531] | -0.0357 ± 0.2000 [-0.2767, 0.1930] | 0.0231 ± 0.1481 [-0.1475, 0.1844] |
| body_gyro_z | -0.0297 ± 1.0706 [-1.8088, 1.5028] | 0.0121 ± 0.9940 [-1.8174, 1.5501] | 0.0032 ± 1.0579 [-1.8227, 1.5650] | 0.0641 ± 0.0875 [-0.0166, 0.2512] | 0.0617 ± 0.1059 [-0.0600, 0.2133] | 0.0448 ± 0.1230 [-0.1295, 0.1597] |

### Raw-channel baseline inputs — thigh (secondary), UCI-scaled

| channel | walking | climbingup | climbingdown | sitting | standing | lying |
|---|---:|---:|---:|---:|---:|---:|
| total_acc_x | -1.9539 ± 1.0478 [-3.5070, 0.0359] | -2.2806 ± 1.0720 [-4.1245, -0.1585] | -2.0801 ± 1.0338 [-3.6910, -0.1700] | -3.1184 ± 0.9732 [-4.3065, -1.2397] | -1.9799 ± 0.7680 [-3.1777, 0.1684] | -3.3610 ± 0.8317 [-4.3386, -1.4173] |
| total_acc_y | 2.2139 ± 1.0888 [0.3985, 3.9754] | 2.0208 ± 1.0373 [0.2730, 3.7422] | 2.1468 ± 1.0985 [0.4051, 4.1544] | 0.4169 ± 0.5390 [-0.3420, 1.1320] | 2.2387 ± 0.3775 [0.9121, 2.4375] | -0.2658 ± 0.7148 [-1.9075, 0.8229] |
| total_acc_z | -0.1688 ± 0.9306 [-1.4948, 1.5511] | -0.0146 ± 0.7802 [-1.0824, 1.5048] | 0.0188 ± 0.8415 [-1.3390, 1.3711] | 1.3989 ± 0.9396 [-0.3421, 2.3430] | -0.2276 ± 0.4125 [-0.6805, 0.6521] | 1.0137 ± 1.2688 [-2.7361, 2.2812] |
| body_gyro_x | 0.0329 ± 3.2146 [-5.9139, 4.9734] | -0.1021 ± 2.9384 [-5.5563, 4.4115] | 0.0716 ± 3.1290 [-5.8057, 4.8184] | 0.0053 ± 0.2118 [-0.1935, 0.2970] | 0.0041 ± 0.3096 [-0.3260, 0.3638] | 0.0118 ± 0.2615 [-0.2787, 0.2814] |
| body_gyro_y | 0.0219 ± 3.9043 [-6.0269, 6.5239] | 0.2746 ± 3.0535 [-4.2781, 5.4353] | -0.3282 ± 4.2342 [-6.8358, 6.1807] | 0.0001 ± 0.3306 [-0.5207, 0.4032] | -0.0913 ± 0.5237 [-0.7224, 0.5077] | 0.0627 ± 0.3878 [-0.3841, 0.4851] |
| body_gyro_z | -0.1168 ± 4.1862 [-7.0731, 5.8756] | 0.0467 ± 3.8867 [-7.1069, 6.0608] | 0.0121 ± 4.1366 [-7.1275, 6.1191] | 0.2502 ± 0.3421 [-0.0654, 0.9819] | 0.2408 ± 0.4139 [-0.2349, 0.8335] | 0.1747 ± 0.4808 [-0.5066, 0.6242] |

### Phase 2 gravity features — thigh (secondary), unscaled

| channel | walking | climbingup | climbingdown | sitting | standing | lying |
|---|---:|---:|---:|---:|---:|---:|
| vertical_linear_acc | 0.0215 ± 0.4308 [-0.7143, 0.7556] | 0.0161 ± 0.3748 [-0.6082, 0.6718] | 0.0177 ± 0.4280 [-0.6347, 0.8149] | 0.0192 ± 0.1281 [-0.0378, 0.0437] | 0.0212 ± 0.1327 [-0.0440, 0.0673] | 0.0154 ± 0.1275 [-0.0394, 0.0236] |
| horizontal_linear_acc_mag | 0.3517 ± 0.2704 [0.0595, 0.8880] | 0.2955 ± 0.2203 [0.0249, 0.7195] | 0.3139 ± 0.2270 [0.0570, 0.7481] | 0.0133 ± 0.0492 [0.0006, 0.0444] | 0.0283 ± 0.0444 [0.0022, 0.1010] | 0.0132 ± 0.0746 [0.0004, 0.0212] |
| total_acc_mag_minus_1 | 0.0568 ± 0.4051 [-0.5889, 0.7796] | 0.0139 ± 0.3290 [-0.5013, 0.6153] | 0.0309 ± 0.4014 [-0.5634, 0.7989] | -0.0318 ± 0.0238 [-0.0510, -0.0033] | -0.0193 ± 0.0211 [-0.0365, 0.0125] | -0.0232 ± 0.0276 [-0.0521, 0.0001] |
| vertical_gyro | 0.0169 ± 1.4844 [-2.2812, 2.4809] | 0.1108 ± 1.1257 [-1.5907, 2.0371] | -0.1271 ± 1.6040 [-2.6674, 2.3222] | 0.0406 ± 0.1149 [-0.1207, 0.2146] | -0.0242 ± 0.2028 [-0.2793, 0.2013] | 0.0110 ± 0.1164 [-0.1061, 0.1245] |
| horizontal_gyro_mag | 1.4263 ± 0.9177 [0.2715, 3.1321] | 1.3114 ± 0.8888 [0.1175, 2.9310] | 1.3492 ± 0.9803 [0.2180, 3.2213] | 0.1049 ± 0.0962 [0.0209, 0.2041] | 0.1347 ± 0.1109 [0.0313, 0.2522] | 0.1262 ± 0.1461 [0.0319, 0.1884] |
| gyro_mag | 1.9514 ± 1.1279 [0.5397, 4.0523] | 1.6478 ± 1.0364 [0.1884, 3.4975] | 1.9148 ± 1.3054 [0.4508, 4.3450] | 0.1408 ± 0.1237 [0.0427, 0.2662] | 0.1938 ± 0.1860 [0.0516, 0.4546] | 0.1510 ± 0.1677 [0.0335, 0.1999] |

### Phase 2 gravity features — thigh (secondary), UCI-scaled

| channel | walking | climbingup | climbingdown | sitting | standing | lying |
|---|---:|---:|---:|---:|---:|---:|
| vertical_linear_acc | -0.0519 ± 1.6227 [-2.8238, 2.7135] | -0.0722 ± 1.4117 [-2.4241, 2.3980] | -0.0661 ± 1.6122 [-2.5240, 2.9368] | -0.0605 ± 0.4826 [-0.2755, 0.0316] | -0.0529 ± 0.5000 [-0.2986, 0.1206] | -0.0748 ± 0.4803 [-0.2813, -0.0438] |
| horizontal_linear_acc_mag | 2.1843 ± 2.2886 [-0.2889, 6.7225] | 1.7085 ± 1.8646 [-0.5814, 5.2970] | 1.8641 ± 1.9207 [-0.3096, 5.5389] | -0.6795 ± 0.4160 [-0.7874, -0.4162] | -0.5523 ± 0.3756 [-0.7732, 0.0623] | -0.6808 ± 0.6310 [-0.7888, -0.6128] |
| total_acc_mag_minus_1 | 0.1187 ± 1.9628 [-3.0099, 3.6210] | -0.0895 ± 1.5939 [-2.5857, 2.8249] | -0.0068 ± 1.9451 [-2.8864, 3.7145] | -0.3108 ± 0.1155 [-0.4039, -0.1729] | -0.2499 ± 0.1024 [-0.3337, -0.0962] | -0.2692 ± 0.1338 [-0.4090, -0.1562] |
| vertical_gyro | 0.0394 ± 3.4860 [-5.3575, 5.8260] | 0.2598 ± 2.6437 [-3.7360, 4.7837] | -0.2988 ± 3.7670 [-6.2647, 5.4534] | 0.0951 ± 0.2699 [-0.2838, 0.5036] | -0.0572 ± 0.4762 [-0.6561, 0.4724] | 0.0256 ± 0.2733 [-0.2496, 0.2920] |
| horizontal_gyro_mag | 3.2886 ± 2.6023 [0.0141, 8.1256] | 2.9628 ± 2.5203 [-0.4226, 7.5555] | 3.0701 ± 2.7799 [-0.1376, 8.3787] | -0.4582 ± 0.2729 [-0.6966, -0.1771] | -0.3738 ± 0.3146 [-0.6670, -0.0407] | -0.3981 ± 0.4144 [-0.6652, -0.2216] |
| gyro_mag | 3.2863 ± 2.3703 [0.3194, 7.7015] | 2.6481 ± 2.1780 [-0.4188, 6.5355] | 3.2094 ± 2.7433 [0.1326, 8.3166] | -0.5187 ± 0.2600 [-0.7249, -0.2554] | -0.4075 ± 0.3909 [-0.7063, 0.1406] | -0.4974 ± 0.3525 [-0.7444, -0.3946] |

## 5. Artifacts written

* `PREFLIGHT.md` — this report (stop point; no predictions).
* `preflight.json` — full checks and diagnostics.
* `freeze_manifest.json` — SHA-256 hashes and manifest checks for 100 TFLite models, model manifests, scalers and protocol.
* `units_summary.csv`, `window_counts.csv`, `window_counts_by_subject_activity.csv`, `segment_summary.csv`, `channel_stats.csv`, `gap_durations.csv`, `gap_duration_summary.csv`.

**Next step:** wait for explicit user approval. Do not run evaluation or invoke any model until approved.
