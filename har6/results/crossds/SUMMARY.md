# HAR6 cross-dataset evaluation — Phase 1

Existing UCI-trained float32 and int8 models (five canonical
architectures, baseline and improved, seeds 42-46) evaluated on
MotionSense with the frozen UCI training scalers. No retraining.

MotionSense uses the five shared classes; true LAYING never occurs
and a predicted LAYING is counted as an error. Models keep all six
outputs unmasked.

All metrics are mean ± SD over the five seeds (42-46).

## MotionSense — float32

| variant | model | accuracy | macro F1 (5) | S/St macro F1 | SITTING F1 | STANDING F1 | LAYING pred rate |
|---|---|---:|---:|---:|---:|---:|---:|
| baseline | dws_cnn | 0.0427 ± 0.0262 | 0.0587 ± 0.0245 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 73.99 ± 15.05% |
| baseline | res_se_cnn | 0.0544 ± 0.0262 | 0.0765 ± 0.0256 | 0.0051 ± 0.0113 | 0.0101 ± 0.0227 | 0.0000 ± 0.0000 | 71.93 ± 10.98% |
| baseline | cnn_gru | 0.1433 ± 0.0531 | 0.1418 ± 0.0514 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 56.30 ± 5.71% |
| baseline | dilated_tcn | 0.1058 ± 0.0090 | 0.1075 ± 0.0409 | 0.0203 ± 0.0327 | 0.0405 ± 0.0653 | 0.0000 ± 0.0000 | 44.57 ± 14.76% |
| baseline | ms_dws_tcn | 0.1109 ± 0.0272 | 0.1052 ± 0.0263 | 0.0503 ± 0.0689 | 0.0997 ± 0.1365 | 0.0009 ± 0.0020 | 44.69 ± 6.33% |
| improved | dws_cnn | 0.0894 ± 0.0256 | 0.0991 ± 0.0185 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 56.39 ± 6.13% |
| improved | res_se_cnn | 0.0888 ± 0.0342 | 0.1057 ± 0.0278 | 0.0004 ± 0.0010 | 0.0009 ± 0.0019 | 0.0000 ± 0.0000 | 60.91 ± 10.82% |
| improved | cnn_gru | 0.1270 ± 0.0391 | 0.1211 ± 0.0484 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 53.52 ± 3.13% |
| improved | dilated_tcn | 0.1770 ± 0.0735 | 0.1971 ± 0.0896 | 0.1182 ± 0.1618 | 0.0578 ± 0.0782 | 0.1787 ± 0.3009 | 46.58 ± 7.83% |
| improved | ms_dws_tcn | 0.0940 ± 0.0325 | 0.0916 ± 0.0326 | 0.0306 ± 0.0314 | 0.0613 ± 0.0629 | 0.0000 ± 0.0000 | 46.74 ± 12.47% |

## MotionSense — int8

| variant | model | accuracy | macro F1 (5) | S/St macro F1 | SITTING F1 | STANDING F1 | LAYING pred rate |
|---|---|---:|---:|---:|---:|---:|---:|
| baseline | dws_cnn | 0.0429 ± 0.0270 | 0.0564 ± 0.0234 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 73.35 ± 16.30% |
| baseline | res_se_cnn | 0.0528 ± 0.0254 | 0.0690 ± 0.0153 | 0.0050 ± 0.0112 | 0.0100 ± 0.0224 | 0.0000 ± 0.0000 | 72.57 ± 13.68% |
| baseline | cnn_gru | 0.1323 ± 0.0521 | 0.1258 ± 0.0512 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 56.23 ± 5.55% |
| baseline | dilated_tcn | 0.1062 ± 0.0095 | 0.1089 ± 0.0424 | 0.0212 ± 0.0354 | 0.0424 ± 0.0707 | 0.0000 ± 0.0000 | 45.15 ± 15.08% |
| baseline | ms_dws_tcn | 0.1104 ± 0.0273 | 0.1022 ± 0.0280 | 0.0475 ± 0.0644 | 0.0943 ± 0.1279 | 0.0007 ± 0.0015 | 43.78 ± 6.89% |
| improved | dws_cnn | 0.0845 ± 0.0211 | 0.0896 ± 0.0158 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 56.15 ± 7.60% |
| improved | res_se_cnn | 0.0890 ± 0.0340 | 0.1038 ± 0.0269 | 0.0005 ± 0.0011 | 0.0009 ± 0.0021 | 0.0000 ± 0.0000 | 60.94 ± 12.49% |
| improved | cnn_gru | 0.1143 ± 0.0226 | 0.1039 ± 0.0295 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 53.72 ± 3.19% |
| improved | dilated_tcn | 0.1755 ± 0.0662 | 0.1951 ± 0.0813 | 0.1193 ± 0.1630 | 0.0558 ± 0.0795 | 0.1828 ± 0.3029 | 46.53 ± 8.08% |
| improved | ms_dws_tcn | 0.0940 ± 0.0318 | 0.0900 ± 0.0334 | 0.0319 ± 0.0327 | 0.0638 ± 0.0655 | 0.0000 ± 0.0000 | 46.61 ± 12.65% |

## Per-class F1 on MotionSense (mean ± SD over seeds)

### float32

| variant | model | WALKING | UPSTAIRS | DOWNSTAIRS | SITTING | STANDING |
|---|---|---:|---:|---:|---:|---:|
| baseline | dws_cnn | 0.0115 ± 0.0252 | 0.1855 ± 0.0746 | 0.0965 ± 0.0577 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 |
| baseline | res_se_cnn | 0.0000 ± 0.0000 | 0.2369 ± 0.0993 | 0.1354 ± 0.0552 | 0.0101 ± 0.0227 | 0.0000 ± 0.0000 |
| baseline | cnn_gru | 0.2649 ± 0.2315 | 0.3866 ± 0.0405 | 0.0573 ± 0.0294 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 |
| baseline | dilated_tcn | 0.0181 ± 0.0406 | 0.2479 ± 0.0895 | 0.2312 ± 0.1069 | 0.0405 ± 0.0653 | 0.0000 ± 0.0000 |
| baseline | ms_dws_tcn | 0.0404 ± 0.0815 | 0.2687 ± 0.0820 | 0.1164 ± 0.0855 | 0.0997 ± 0.1365 | 0.0009 ± 0.0020 |
| improved | dws_cnn | 0.0485 ± 0.0734 | 0.3028 ± 0.0564 | 0.1443 ± 0.1146 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 |
| improved | res_se_cnn | 0.0000 ± 0.0000 | 0.3217 ± 0.0743 | 0.2059 ± 0.0888 | 0.0009 ± 0.0019 | 0.0000 ± 0.0000 |
| improved | cnn_gru | 0.1409 ± 0.1716 | 0.3825 ± 0.0417 | 0.0823 ± 0.0332 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 |
| improved | dilated_tcn | 0.1177 ± 0.2631 | 0.3874 ± 0.0333 | 0.2442 ± 0.0903 | 0.0578 ± 0.0782 | 0.1787 ± 0.3009 |
| improved | ms_dws_tcn | 0.0169 ± 0.0366 | 0.2570 ± 0.0737 | 0.1226 ± 0.0781 | 0.0613 ± 0.0629 | 0.0000 ± 0.0000 |

### int8

| variant | model | WALKING | UPSTAIRS | DOWNSTAIRS | SITTING | STANDING |
|---|---|---:|---:|---:|---:|---:|
| baseline | dws_cnn | 0.0079 ± 0.0176 | 0.1859 ± 0.0712 | 0.0881 ± 0.0590 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 |
| baseline | res_se_cnn | 0.0000 ± 0.0000 | 0.2460 ± 0.0746 | 0.0888 ± 0.0385 | 0.0100 ± 0.0224 | 0.0000 ± 0.0000 |
| baseline | cnn_gru | 0.2093 ± 0.2304 | 0.3733 ± 0.0401 | 0.0466 ± 0.0147 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 |
| baseline | dilated_tcn | 0.0200 ± 0.0446 | 0.2530 ± 0.0887 | 0.2292 ± 0.1128 | 0.0424 ± 0.0707 | 0.0000 ± 0.0000 |
| baseline | ms_dws_tcn | 0.0382 ± 0.0751 | 0.2706 ± 0.0750 | 0.1074 ± 0.0825 | 0.0943 ± 0.1279 | 0.0007 ± 0.0015 |
| improved | dws_cnn | 0.0111 ± 0.0191 | 0.2803 ± 0.0584 | 0.1565 ± 0.1200 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 |
| improved | res_se_cnn | 0.0000 ± 0.0000 | 0.3320 ± 0.0513 | 0.1859 ± 0.0964 | 0.0009 ± 0.0021 | 0.0000 ± 0.0000 |
| improved | cnn_gru | 0.0802 ± 0.1031 | 0.3675 ± 0.0267 | 0.0720 ± 0.0274 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 |
| improved | dilated_tcn | 0.1100 ± 0.2458 | 0.3624 ± 0.0371 | 0.2645 ± 0.1142 | 0.0558 ± 0.0795 | 0.1828 ± 0.3029 |
| improved | ms_dws_tcn | 0.0114 ± 0.0254 | 0.2577 ± 0.0662 | 0.1172 ± 0.0876 | 0.0638 ± 0.0655 | 0.0000 ± 0.0000 |

## UCI test vs MotionSense, same five shared classes

UCI test windows with true LAYING removed; same 5-class metric code.

| variant | model | precision | metric | MotionSense | UCI test (5) | delta UCI−Motion |
|---|---|---|---|---:|---:|---:|
| baseline | dws_cnn | float32 | accuracy | 0.0427 ± 0.0262 | 0.9100 ± 0.0045 | +0.8673 |
| baseline | dws_cnn | float32 | laying_pred_rate | 0.7399 ± 0.1505 | 0.0003 ± 0.0007 | -0.7396 |
| baseline | dws_cnn | float32 | macro_f1 | 0.0587 ± 0.0245 | 0.9119 ± 0.0049 | +0.8532 |
| baseline | dws_cnn | float32 | sitting_f1 | 0.0000 ± 0.0000 | 0.8175 ± 0.0051 | +0.8175 |
| baseline | dws_cnn | float32 | standing_f1 | 0.0000 ± 0.0000 | 0.8572 ± 0.0023 | +0.8572 |
| baseline | dws_cnn | float32 | static_macro_f1 | 0.0000 ± 0.0000 | 0.8374 ± 0.0022 | +0.8374 |
| baseline | res_se_cnn | float32 | accuracy | 0.0544 ± 0.0262 | 0.9166 ± 0.0084 | +0.8622 |
| baseline | res_se_cnn | float32 | laying_pred_rate | 0.7193 ± 0.1098 | 0.0002 ± 0.0006 | -0.7190 |
| baseline | res_se_cnn | float32 | macro_f1 | 0.0765 ± 0.0256 | 0.9179 ± 0.0084 | +0.8414 |
| baseline | res_se_cnn | float32 | sitting_f1 | 0.0101 ± 0.0227 | 0.8378 ± 0.0111 | +0.8277 |
| baseline | res_se_cnn | float32 | standing_f1 | 0.0000 ± 0.0000 | 0.8755 ± 0.0131 | +0.8755 |
| baseline | res_se_cnn | float32 | static_macro_f1 | 0.0051 ± 0.0113 | 0.8566 ± 0.0118 | +0.8516 |
| baseline | cnn_gru | float32 | accuracy | 0.1433 ± 0.0531 | 0.9224 ± 0.0068 | +0.7791 |
| baseline | cnn_gru | float32 | laying_pred_rate | 0.5630 ± 0.0571 | 0.0018 ± 0.0012 | -0.5612 |
| baseline | cnn_gru | float32 | macro_f1 | 0.1418 ± 0.0514 | 0.9239 ± 0.0069 | +0.7821 |
| baseline | cnn_gru | float32 | sitting_f1 | 0.0000 ± 0.0000 | 0.8708 ± 0.0090 | +0.8708 |
| baseline | cnn_gru | float32 | standing_f1 | 0.0000 ± 0.0000 | 0.8948 ± 0.0057 | +0.8948 |
| baseline | cnn_gru | float32 | static_macro_f1 | 0.0000 ± 0.0000 | 0.8828 ± 0.0073 | +0.8828 |
| baseline | dilated_tcn | float32 | accuracy | 0.1058 ± 0.0090 | 0.9139 ± 0.0123 | +0.8081 |
| baseline | dilated_tcn | float32 | laying_pred_rate | 0.4457 ± 0.1476 | 0.0022 ± 0.0038 | -0.4435 |
| baseline | dilated_tcn | float32 | macro_f1 | 0.1075 ± 0.0409 | 0.9169 ± 0.0127 | +0.8094 |
| baseline | dilated_tcn | float32 | sitting_f1 | 0.0405 ± 0.0653 | 0.8301 ± 0.0155 | +0.7896 |
| baseline | dilated_tcn | float32 | standing_f1 | 0.0000 ± 0.0000 | 0.8604 ± 0.0193 | +0.8604 |
| baseline | dilated_tcn | float32 | static_macro_f1 | 0.0203 ± 0.0327 | 0.8453 ± 0.0170 | +0.8250 |
| baseline | ms_dws_tcn | float32 | accuracy | 0.1109 ± 0.0272 | 0.9127 ± 0.0094 | +0.8018 |
| baseline | ms_dws_tcn | float32 | laying_pred_rate | 0.4469 ± 0.0633 | 0.0007 ± 0.0010 | -0.4463 |
| baseline | ms_dws_tcn | float32 | macro_f1 | 0.1052 ± 0.0263 | 0.9144 ± 0.0092 | +0.8092 |
| baseline | ms_dws_tcn | float32 | sitting_f1 | 0.0997 ± 0.1365 | 0.8374 ± 0.0234 | +0.7377 |
| baseline | ms_dws_tcn | float32 | standing_f1 | 0.0009 ± 0.0020 | 0.8692 ± 0.0163 | +0.8683 |
| baseline | ms_dws_tcn | float32 | static_macro_f1 | 0.0503 ± 0.0689 | 0.8533 ± 0.0188 | +0.8030 |
| baseline | dws_cnn | int8 | accuracy | 0.0429 ± 0.0270 | 0.9099 ± 0.0052 | +0.8669 |
| baseline | dws_cnn | int8 | laying_pred_rate | 0.7335 ± 0.1630 | 0.0003 ± 0.0007 | -0.7331 |
| baseline | dws_cnn | int8 | macro_f1 | 0.0564 ± 0.0234 | 0.9117 ± 0.0057 | +0.8554 |
| baseline | dws_cnn | int8 | sitting_f1 | 0.0000 ± 0.0000 | 0.8192 ± 0.0096 | +0.8192 |
| baseline | dws_cnn | int8 | standing_f1 | 0.0000 ± 0.0000 | 0.8580 ± 0.0054 | +0.8580 |
| baseline | dws_cnn | int8 | static_macro_f1 | 0.0000 ± 0.0000 | 0.8386 ± 0.0070 | +0.8386 |
| baseline | res_se_cnn | int8 | accuracy | 0.0528 ± 0.0254 | 0.9159 ± 0.0088 | +0.8631 |
| baseline | res_se_cnn | int8 | laying_pred_rate | 0.7257 ± 0.1368 | 0.0003 ± 0.0007 | -0.7254 |
| baseline | res_se_cnn | int8 | macro_f1 | 0.0690 ± 0.0153 | 0.9170 ± 0.0090 | +0.8481 |
| baseline | res_se_cnn | int8 | sitting_f1 | 0.0100 ± 0.0224 | 0.8357 ± 0.0131 | +0.8257 |
| baseline | res_se_cnn | int8 | standing_f1 | 0.0000 ± 0.0000 | 0.8764 ± 0.0137 | +0.8764 |
| baseline | res_se_cnn | int8 | static_macro_f1 | 0.0050 ± 0.0112 | 0.8561 ± 0.0134 | +0.8511 |
| baseline | cnn_gru | int8 | accuracy | 0.1323 ± 0.0521 | 0.9214 ± 0.0073 | +0.7891 |
| baseline | cnn_gru | int8 | laying_pred_rate | 0.5623 ± 0.0555 | 0.0019 ± 0.0016 | -0.5604 |
| baseline | cnn_gru | int8 | macro_f1 | 0.1258 ± 0.0512 | 0.9230 ± 0.0071 | +0.7971 |
| baseline | cnn_gru | int8 | sitting_f1 | 0.0000 ± 0.0000 | 0.8679 ± 0.0174 | +0.8679 |
| baseline | cnn_gru | int8 | standing_f1 | 0.0000 ± 0.0000 | 0.8921 ± 0.0102 | +0.8921 |
| baseline | cnn_gru | int8 | static_macro_f1 | 0.0000 ± 0.0000 | 0.8800 ± 0.0137 | +0.8800 |
| baseline | dilated_tcn | int8 | accuracy | 0.1062 ± 0.0095 | 0.9145 ± 0.0107 | +0.8083 |
| baseline | dilated_tcn | int8 | laying_pred_rate | 0.4515 ± 0.1508 | 0.0021 ± 0.0036 | -0.4494 |
| baseline | dilated_tcn | int8 | macro_f1 | 0.1089 ± 0.0424 | 0.9174 ± 0.0110 | +0.8085 |
| baseline | dilated_tcn | int8 | sitting_f1 | 0.0424 ± 0.0707 | 0.8316 ± 0.0127 | +0.7892 |
| baseline | dilated_tcn | int8 | standing_f1 | 0.0000 ± 0.0000 | 0.8620 ± 0.0156 | +0.8620 |
| baseline | dilated_tcn | int8 | static_macro_f1 | 0.0212 ± 0.0354 | 0.8468 ± 0.0138 | +0.8256 |
| baseline | ms_dws_tcn | int8 | accuracy | 0.1104 ± 0.0273 | 0.9132 ± 0.0114 | +0.8027 |
| baseline | ms_dws_tcn | int8 | laying_pred_rate | 0.4378 ± 0.0689 | 0.0006 ± 0.0009 | -0.4372 |
| baseline | ms_dws_tcn | int8 | macro_f1 | 0.1022 ± 0.0280 | 0.9146 ± 0.0114 | +0.8124 |
| baseline | ms_dws_tcn | int8 | sitting_f1 | 0.0943 ± 0.1279 | 0.8369 ± 0.0269 | +0.7426 |
| baseline | ms_dws_tcn | int8 | standing_f1 | 0.0007 ± 0.0015 | 0.8744 ± 0.0156 | +0.8737 |
| baseline | ms_dws_tcn | int8 | static_macro_f1 | 0.0475 ± 0.0644 | 0.8556 ± 0.0208 | +0.8082 |
| improved | dws_cnn | float32 | accuracy | 0.0894 ± 0.0256 | 0.9110 ± 0.0058 | +0.8217 |
| improved | dws_cnn | float32 | laying_pred_rate | 0.5639 ± 0.0613 | 0.0011 ± 0.0010 | -0.5628 |
| improved | dws_cnn | float32 | macro_f1 | 0.0991 ± 0.0185 | 0.9139 ± 0.0063 | +0.8147 |
| improved | dws_cnn | float32 | sitting_f1 | 0.0000 ± 0.0000 | 0.8143 ± 0.0105 | +0.8143 |
| improved | dws_cnn | float32 | standing_f1 | 0.0000 ± 0.0000 | 0.8466 ± 0.0068 | +0.8466 |
| improved | dws_cnn | float32 | static_macro_f1 | 0.0000 ± 0.0000 | 0.8305 ± 0.0083 | +0.8305 |
| improved | res_se_cnn | float32 | accuracy | 0.0888 ± 0.0342 | 0.9159 ± 0.0038 | +0.8270 |
| improved | res_se_cnn | float32 | laying_pred_rate | 0.6091 ± 0.1082 | 0.0004 ± 0.0007 | -0.6087 |
| improved | res_se_cnn | float32 | macro_f1 | 0.1057 ± 0.0278 | 0.9173 ± 0.0042 | +0.8117 |
| improved | res_se_cnn | float32 | sitting_f1 | 0.0009 ± 0.0019 | 0.8371 ± 0.0058 | +0.8362 |
| improved | res_se_cnn | float32 | standing_f1 | 0.0000 ± 0.0000 | 0.8716 ± 0.0120 | +0.8716 |
| improved | res_se_cnn | float32 | static_macro_f1 | 0.0004 ± 0.0010 | 0.8543 ± 0.0084 | +0.8539 |
| improved | cnn_gru | float32 | accuracy | 0.1270 ± 0.0391 | 0.9172 ± 0.0091 | +0.7902 |
| improved | cnn_gru | float32 | laying_pred_rate | 0.5352 ± 0.0313 | 0.0019 ± 0.0002 | -0.5333 |
| improved | cnn_gru | float32 | macro_f1 | 0.1211 ± 0.0484 | 0.9187 ± 0.0096 | +0.7975 |
| improved | cnn_gru | float32 | sitting_f1 | 0.0000 ± 0.0000 | 0.8652 ± 0.0087 | +0.8652 |
| improved | cnn_gru | float32 | standing_f1 | 0.0000 ± 0.0000 | 0.8930 ± 0.0067 | +0.8930 |
| improved | cnn_gru | float32 | static_macro_f1 | 0.0000 ± 0.0000 | 0.8791 ± 0.0077 | +0.8791 |
| improved | dilated_tcn | float32 | accuracy | 0.1770 ± 0.0735 | 0.9093 ± 0.0055 | +0.7323 |
| improved | dilated_tcn | float32 | laying_pred_rate | 0.4658 ± 0.0783 | 0.0022 ± 0.0040 | -0.4635 |
| improved | dilated_tcn | float32 | macro_f1 | 0.1971 ± 0.0896 | 0.9125 ± 0.0056 | +0.7153 |
| improved | dilated_tcn | float32 | sitting_f1 | 0.0578 ± 0.0782 | 0.8210 ± 0.0049 | +0.7633 |
| improved | dilated_tcn | float32 | standing_f1 | 0.1787 ± 0.3009 | 0.8561 ± 0.0078 | +0.6774 |
| improved | dilated_tcn | float32 | static_macro_f1 | 0.1182 ± 0.1618 | 0.8386 ± 0.0056 | +0.7203 |
| improved | ms_dws_tcn | float32 | accuracy | 0.0940 ± 0.0325 | 0.9109 ± 0.0095 | +0.8168 |
| improved | ms_dws_tcn | float32 | laying_pred_rate | 0.4674 ± 0.1247 | 0.0012 ± 0.0009 | -0.4661 |
| improved | ms_dws_tcn | float32 | macro_f1 | 0.0916 ± 0.0326 | 0.9128 ± 0.0095 | +0.8213 |
| improved | ms_dws_tcn | float32 | sitting_f1 | 0.0613 ± 0.0629 | 0.8386 ± 0.0213 | +0.7773 |
| improved | ms_dws_tcn | float32 | standing_f1 | 0.0000 ± 0.0000 | 0.8680 ± 0.0214 | +0.8680 |
| improved | ms_dws_tcn | float32 | static_macro_f1 | 0.0306 ± 0.0314 | 0.8533 ± 0.0206 | +0.8227 |
| improved | dws_cnn | int8 | accuracy | 0.0845 ± 0.0211 | 0.9108 ± 0.0065 | +0.8262 |
| improved | dws_cnn | int8 | laying_pred_rate | 0.5615 ± 0.0760 | 0.0011 ± 0.0010 | -0.5605 |
| improved | dws_cnn | int8 | macro_f1 | 0.0896 ± 0.0158 | 0.9136 ± 0.0070 | +0.8240 |
| improved | dws_cnn | int8 | sitting_f1 | 0.0000 ± 0.0000 | 0.8147 ± 0.0106 | +0.8147 |
| improved | dws_cnn | int8 | standing_f1 | 0.0000 ± 0.0000 | 0.8468 ± 0.0074 | +0.8468 |
| improved | dws_cnn | int8 | static_macro_f1 | 0.0000 ± 0.0000 | 0.8307 ± 0.0084 | +0.8307 |
| improved | res_se_cnn | int8 | accuracy | 0.0890 ± 0.0340 | 0.9139 ± 0.0030 | +0.8248 |
| improved | res_se_cnn | int8 | laying_pred_rate | 0.6094 ± 0.1249 | 0.0004 ± 0.0007 | -0.6090 |
| improved | res_se_cnn | int8 | macro_f1 | 0.1038 ± 0.0269 | 0.9153 ± 0.0034 | +0.8115 |
| improved | res_se_cnn | int8 | sitting_f1 | 0.0009 ± 0.0021 | 0.8303 ± 0.0068 | +0.8294 |
| improved | res_se_cnn | int8 | standing_f1 | 0.0000 ± 0.0000 | 0.8694 ± 0.0120 | +0.8694 |
| improved | res_se_cnn | int8 | static_macro_f1 | 0.0005 ± 0.0011 | 0.8499 ± 0.0090 | +0.8494 |
| improved | cnn_gru | int8 | accuracy | 0.1143 ± 0.0226 | 0.9180 ± 0.0111 | +0.8037 |
| improved | cnn_gru | int8 | laying_pred_rate | 0.5372 ± 0.0319 | 0.0019 ± 0.0002 | -0.5353 |
| improved | cnn_gru | int8 | macro_f1 | 0.1039 ± 0.0295 | 0.9195 ± 0.0115 | +0.8155 |
| improved | cnn_gru | int8 | sitting_f1 | 0.0000 ± 0.0000 | 0.8685 ± 0.0136 | +0.8685 |
| improved | cnn_gru | int8 | standing_f1 | 0.0000 ± 0.0000 | 0.8946 ± 0.0086 | +0.8946 |
| improved | cnn_gru | int8 | static_macro_f1 | 0.0000 ± 0.0000 | 0.8816 ± 0.0110 | +0.8816 |
| improved | dilated_tcn | int8 | accuracy | 0.1755 ± 0.0662 | 0.9100 ± 0.0058 | +0.7345 |
| improved | dilated_tcn | int8 | laying_pred_rate | 0.4653 ± 0.0808 | 0.0022 ± 0.0040 | -0.4630 |
| improved | dilated_tcn | int8 | macro_f1 | 0.1951 ± 0.0813 | 0.9131 ± 0.0056 | +0.7180 |
| improved | dilated_tcn | int8 | sitting_f1 | 0.0558 ± 0.0795 | 0.8220 ± 0.0054 | +0.7662 |
| improved | dilated_tcn | int8 | standing_f1 | 0.1828 ± 0.3029 | 0.8579 ± 0.0066 | +0.6751 |
| improved | dilated_tcn | int8 | static_macro_f1 | 0.1193 ± 0.1630 | 0.8399 ± 0.0044 | +0.7206 |
| improved | ms_dws_tcn | int8 | accuracy | 0.0940 ± 0.0318 | 0.9090 ± 0.0084 | +0.8150 |
| improved | ms_dws_tcn | int8 | laying_pred_rate | 0.4661 ± 0.1265 | 0.0012 ± 0.0009 | -0.4649 |
| improved | ms_dws_tcn | int8 | macro_f1 | 0.0900 ± 0.0334 | 0.9108 ± 0.0085 | +0.8208 |
| improved | ms_dws_tcn | int8 | sitting_f1 | 0.0638 ± 0.0655 | 0.8327 ± 0.0182 | +0.7689 |
| improved | ms_dws_tcn | int8 | standing_f1 | 0.0000 ± 0.0000 | 0.8671 ± 0.0187 | +0.8671 |
| improved | ms_dws_tcn | int8 | static_macro_f1 | 0.0319 ± 0.0327 | 0.8499 ± 0.0174 | +0.8180 |

## LAYING prediction frequency on MotionSense (true LAYING absent)

| variant | model | precision | predicted LAYING count | predicted LAYING rate |
|---|---|---|---:|---:|
| baseline | dws_cnn | float32 | 13711.2 ± 2788.9 | 73.99% ± 15.05% |
| baseline | res_se_cnn | float32 | 13328.0 ± 2035.0 | 71.93% ± 10.98% |
| baseline | cnn_gru | float32 | 10432.8 ± 1058.9 | 56.30% ± 5.71% |
| baseline | dilated_tcn | float32 | 8258.2 ± 2735.4 | 44.57% ± 14.76% |
| baseline | ms_dws_tcn | float32 | 8281.8 ± 1172.8 | 44.69% ± 6.33% |
| baseline | dws_cnn | int8 | 13591.0 ± 3020.9 | 73.35% ± 16.30% |
| baseline | res_se_cnn | int8 | 13447.4 ± 2534.5 | 72.57% ± 13.68% |
| baseline | cnn_gru | int8 | 10419.8 ± 1028.4 | 56.23% ± 5.55% |
| baseline | dilated_tcn | int8 | 8365.4 ± 2794.9 | 45.15% ± 15.08% |
| baseline | ms_dws_tcn | int8 | 8112.0 ± 1276.1 | 43.78% ± 6.89% |
| improved | dws_cnn | float32 | 10449.0 ± 1135.5 | 56.39% ± 6.13% |
| improved | res_se_cnn | float32 | 11287.2 ± 2004.8 | 60.91% ± 10.82% |
| improved | cnn_gru | float32 | 9917.4 ± 580.1 | 53.52% ± 3.13% |
| improved | dilated_tcn | float32 | 8630.4 ± 1451.4 | 46.58% ± 7.83% |
| improved | ms_dws_tcn | float32 | 8660.8 ± 2310.1 | 46.74% ± 12.47% |
| improved | dws_cnn | int8 | 10405.2 ± 1407.8 | 56.15% ± 7.60% |
| improved | res_se_cnn | int8 | 11292.8 ± 2314.0 | 60.94% ± 12.49% |
| improved | cnn_gru | int8 | 9954.2 ± 590.7 | 53.72% ± 3.19% |
| improved | dilated_tcn | int8 | 8621.2 ± 1496.5 | 46.53% ± 8.08% |
| improved | ms_dws_tcn | int8 | 8637.4 ± 2344.8 | 46.61% ± 12.65% |

## Artifacts

* `preprocessing_report.md` / `preprocessing_report.json` — per-channel
  statistics, per-activity mean acceleration, magnitude gate.
* `per_run.csv` — every dataset/model/variant/seed/precision run.
* `summary.csv` — mean, SD and 95% CI over seeds.
* `per_subject.csv`, `per_subject_summary.csv`, `per_subject_scores.md` —
  per-subject scores, including mean ± SD over seeds.
* `laying_predictions.csv`, `laying_predictions_detail.csv` —
  LAYING-prediction frequency overall and by true class.
* `uci_vs_motionsense.csv` — five-class UCI/MotionSense comparison.
* `confusion_matrices.json`, `confusion_matrices_aggregate.json`,
  `confusion_matrices.md` — 6×6 confusion matrices per run and per cell.
* `runs/`, `predictions/`, `windows_meta.csv` — per-run records,
  MotionSense predictions, and window provenance.
