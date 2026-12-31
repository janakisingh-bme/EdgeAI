# HAR6 orientation diagnostic, chosen after seeing Phase 1

**This is a post-hoc diagnostic, not a protocol change.** The rotation
`x' = -y, y' = x, z' = z` was chosen after Phase 1 results were seen.
It applies the same rotation to both MotionSense total acceleration and
body gyro before applying the frozen Phase 1 UCI training scalers.
No retraining and no existing Phase 1 artifacts were modified.

**Dataset mounting correction:** UCI-HAR is waist-mounted; MotionSense
is front trouser pocket. (This corrects the earlier Phase 1 narrative
that described the orientation difference as a generic phone-in-pocket
offset.)

All metrics are mean ± SD over seeds 42-46. MotionSense uses the five
shared classes; predicted LAYING is an error and all six model outputs
remain unmasked.

## Rotation check

Channel means before rotation, after rotation, and on UCI test:

| channel | MotionSense original | MotionSense rotated | UCI test |
|---|---:|---:|---:|
| total_acc_x | -0.0349 | +0.7668 | +0.8173 |
| total_acc_y | -0.7668 | -0.0349 | +0.0043 |
| total_acc_z | +0.1052 | +0.1052 | +0.0807 |
| body_gyro_x | +0.0031 | -0.0147 | -0.0132 |
| body_gyro_y | +0.0147 | +0.0031 | +0.0015 |
| body_gyro_z | +0.0144 | +0.0144 | +0.0028 |

Mean acceleration magnitude: original 1.0451 g, rotated 1.0451 g.

## Rotated MotionSense — float32

| variant | model | accuracy | 5-class macro F1 | S/St macro F1 | SITTING F1 | STANDING F1 | LAYING pred rate |
|---|---|---:|---:|---:|---:|---:|---:|
| baseline | dws_cnn | 0.2174 ± 0.0151 | 0.2549 ± 0.0180 | 0.2725 ± 0.0093 | 0.0224 ± 0.0149 | 0.5226 ± 0.0078 | 23.59 ± 1.56% |
| baseline | res_se_cnn | 0.2304 ± 0.0133 | 0.2544 ± 0.0179 | 0.3448 ± 0.0149 | 0.0286 ± 0.0138 | 0.6609 ± 0.0364 | 25.41 ± 1.72% |
| baseline | cnn_gru | 0.3741 ± 0.0408 | 0.4013 ± 0.0219 | 0.4160 ± 0.0152 | 0.0267 ± 0.0128 | 0.8053 ± 0.0220 | 26.87 ± 0.45% |
| baseline | dilated_tcn | 0.2298 ± 0.0188 | 0.2683 ± 0.0222 | 0.3048 ± 0.0392 | 0.0155 ± 0.0214 | 0.5940 ± 0.0629 | 25.76 ± 1.43% |
| baseline | ms_dws_tcn | 0.2604 ± 0.0414 | 0.2966 ± 0.0465 | 0.3400 ± 0.0423 | 0.0634 ± 0.0676 | 0.6167 ± 0.0500 | 24.40 ± 1.37% |
| improved | dws_cnn | 0.2301 ± 0.0146 | 0.2710 ± 0.0281 | 0.2849 ± 0.0074 | 0.0333 ± 0.0002 | 0.5365 ± 0.0148 | 25.97 ± 1.24% |
| improved | res_se_cnn | 0.2219 ± 0.0133 | 0.2335 ± 0.0078 | 0.3390 ± 0.0295 | 0.0184 ± 0.0157 | 0.6597 ± 0.0529 | 25.88 ± 1.49% |
| improved | cnn_gru | 0.3605 ± 0.0199 | 0.3928 ± 0.0102 | 0.4166 ± 0.0112 | 0.0232 ± 0.0135 | 0.8100 ± 0.0177 | 27.06 ± 0.32% |
| improved | dilated_tcn | 0.2172 ± 0.0120 | 0.2592 ± 0.0135 | 0.2746 ± 0.0111 | 0.0056 ± 0.0048 | 0.5436 ± 0.0255 | 26.05 ± 1.37% |
| improved | ms_dws_tcn | 0.2554 ± 0.0339 | 0.2914 ± 0.0403 | 0.3311 ± 0.0279 | 0.0325 ± 0.0293 | 0.6298 ± 0.0555 | 25.42 ± 1.71% |

## Rotated MotionSense — int8

| variant | model | accuracy | 5-class macro F1 | S/St macro F1 | SITTING F1 | STANDING F1 | LAYING pred rate |
|---|---|---:|---:|---:|---:|---:|---:|
| baseline | dws_cnn | 0.2152 ± 0.0125 | 0.2537 ± 0.0170 | 0.2709 ± 0.0103 | 0.0224 ± 0.0149 | 0.5195 ± 0.0084 | 23.53 ± 1.66% |
| baseline | res_se_cnn | 0.2285 ± 0.0118 | 0.2532 ± 0.0150 | 0.3440 ± 0.0149 | 0.0285 ± 0.0144 | 0.6594 ± 0.0360 | 25.45 ± 1.75% |
| baseline | cnn_gru | 0.3654 ± 0.0429 | 0.3932 ± 0.0224 | 0.4106 ± 0.0151 | 0.0226 ± 0.0116 | 0.7985 ± 0.0237 | 26.88 ± 0.46% |
| baseline | dilated_tcn | 0.2306 ± 0.0189 | 0.2693 ± 0.0227 | 0.3043 ± 0.0397 | 0.0155 ± 0.0215 | 0.5931 ± 0.0636 | 25.73 ± 1.44% |
| baseline | ms_dws_tcn | 0.2630 ± 0.0396 | 0.2983 ± 0.0449 | 0.3425 ± 0.0383 | 0.0646 ± 0.0654 | 0.6203 ± 0.0493 | 24.31 ± 1.42% |
| improved | dws_cnn | 0.2266 ± 0.0197 | 0.2681 ± 0.0348 | 0.2826 ± 0.0077 | 0.0331 ± 0.0001 | 0.5321 ± 0.0153 | 25.93 ± 1.27% |
| improved | res_se_cnn | 0.2222 ± 0.0146 | 0.2357 ± 0.0065 | 0.3381 ± 0.0307 | 0.0182 ± 0.0155 | 0.6580 ± 0.0559 | 25.97 ± 1.42% |
| improved | cnn_gru | 0.3556 ± 0.0289 | 0.3885 ± 0.0200 | 0.4123 ± 0.0107 | 0.0233 ± 0.0139 | 0.8012 ± 0.0138 | 27.08 ± 0.32% |
| improved | dilated_tcn | 0.2187 ± 0.0144 | 0.2611 ± 0.0171 | 0.2734 ± 0.0116 | 0.0062 ± 0.0058 | 0.5406 ± 0.0272 | 26.01 ± 1.45% |
| improved | ms_dws_tcn | 0.2556 ± 0.0349 | 0.2921 ± 0.0420 | 0.3298 ± 0.0255 | 0.0292 ± 0.0277 | 0.6305 ± 0.0532 | 25.63 ± 1.52% |

## Comparison with Phase 1 (unrotated MotionSense)

`delta` = rotated minus Phase 1 unrotated, mean over seeds 42-46.

| variant | model | precision | metric | Phase 1 | Rotated | delta | seeds higher/lower |
|---|---|---|---|---:|---:|---:|---:|
| baseline | dws_cnn | float32 | accuracy | 0.0427 ± 0.0262 | 0.2174 ± 0.0151 | +0.1747 | 5/0 |
| baseline | dws_cnn | float32 | laying_pred_rate | 0.7399 ± 0.1505 | 0.2359 ± 0.0156 | -0.5041 | 0/5 |
| baseline | dws_cnn | float32 | macro_f1 | 0.0587 ± 0.0245 | 0.2549 ± 0.0180 | +0.1962 | 5/0 |
| baseline | dws_cnn | float32 | sitting_f1 | 0.0000 ± 0.0000 | 0.0224 ± 0.0149 | +0.0224 | 5/0 |
| baseline | dws_cnn | float32 | standing_f1 | 0.0000 ± 0.0000 | 0.5226 ± 0.0078 | +0.5226 | 5/0 |
| baseline | dws_cnn | float32 | static_macro_f1 | 0.0000 ± 0.0000 | 0.2725 ± 0.0093 | +0.2725 | 5/0 |
| baseline | res_se_cnn | float32 | accuracy | 0.0544 ± 0.0262 | 0.2304 ± 0.0133 | +0.1760 | 5/0 |
| baseline | res_se_cnn | float32 | laying_pred_rate | 0.7193 ± 0.1098 | 0.2541 ± 0.0172 | -0.4652 | 0/5 |
| baseline | res_se_cnn | float32 | macro_f1 | 0.0765 ± 0.0256 | 0.2544 ± 0.0179 | +0.1779 | 5/0 |
| baseline | res_se_cnn | float32 | sitting_f1 | 0.0101 ± 0.0227 | 0.0286 ± 0.0138 | +0.0184 | 4/1 |
| baseline | res_se_cnn | float32 | standing_f1 | 0.0000 ± 0.0000 | 0.6609 ± 0.0364 | +0.6609 | 5/0 |
| baseline | res_se_cnn | float32 | static_macro_f1 | 0.0051 ± 0.0113 | 0.3448 ± 0.0149 | +0.3397 | 5/0 |
| baseline | cnn_gru | float32 | accuracy | 0.1433 ± 0.0531 | 0.3741 ± 0.0408 | +0.2308 | 5/0 |
| baseline | cnn_gru | float32 | laying_pred_rate | 0.5630 ± 0.0571 | 0.2687 ± 0.0045 | -0.2943 | 0/5 |
| baseline | cnn_gru | float32 | macro_f1 | 0.1418 ± 0.0514 | 0.4013 ± 0.0219 | +0.2595 | 5/0 |
| baseline | cnn_gru | float32 | sitting_f1 | 0.0000 ± 0.0000 | 0.0267 ± 0.0128 | +0.0267 | 5/0 |
| baseline | cnn_gru | float32 | standing_f1 | 0.0000 ± 0.0000 | 0.8053 ± 0.0220 | +0.8053 | 5/0 |
| baseline | cnn_gru | float32 | static_macro_f1 | 0.0000 ± 0.0000 | 0.4160 ± 0.0152 | +0.4160 | 5/0 |
| baseline | dilated_tcn | float32 | accuracy | 0.1058 ± 0.0090 | 0.2298 ± 0.0188 | +0.1240 | 5/0 |
| baseline | dilated_tcn | float32 | laying_pred_rate | 0.4457 ± 0.1476 | 0.2576 ± 0.0143 | -0.1881 | 1/4 |
| baseline | dilated_tcn | float32 | macro_f1 | 0.1075 ± 0.0409 | 0.2683 ± 0.0222 | +0.1607 | 5/0 |
| baseline | dilated_tcn | float32 | sitting_f1 | 0.0405 ± 0.0653 | 0.0155 ± 0.0214 | -0.0250 | 3/2 |
| baseline | dilated_tcn | float32 | standing_f1 | 0.0000 ± 0.0000 | 0.5940 ± 0.0629 | +0.5940 | 5/0 |
| baseline | dilated_tcn | float32 | static_macro_f1 | 0.0203 ± 0.0327 | 0.3048 ± 0.0392 | +0.2845 | 5/0 |
| baseline | ms_dws_tcn | float32 | accuracy | 0.1109 ± 0.0272 | 0.2604 ± 0.0414 | +0.1495 | 5/0 |
| baseline | ms_dws_tcn | float32 | laying_pred_rate | 0.4469 ± 0.0633 | 0.2440 ± 0.0137 | -0.2030 | 0/5 |
| baseline | ms_dws_tcn | float32 | macro_f1 | 0.1052 ± 0.0263 | 0.2966 ± 0.0465 | +0.1914 | 5/0 |
| baseline | ms_dws_tcn | float32 | sitting_f1 | 0.0997 ± 0.1365 | 0.0634 ± 0.0676 | -0.0363 | 3/2 |
| baseline | ms_dws_tcn | float32 | standing_f1 | 0.0009 ± 0.0020 | 0.6167 ± 0.0500 | +0.6158 | 5/0 |
| baseline | ms_dws_tcn | float32 | static_macro_f1 | 0.0503 ± 0.0689 | 0.3400 ± 0.0423 | +0.2897 | 5/0 |
| baseline | dws_cnn | int8 | accuracy | 0.0429 ± 0.0270 | 0.2152 ± 0.0125 | +0.1722 | 5/0 |
| baseline | dws_cnn | int8 | laying_pred_rate | 0.7335 ± 0.1630 | 0.2353 ± 0.0166 | -0.4981 | 0/5 |
| baseline | dws_cnn | int8 | macro_f1 | 0.0564 ± 0.0234 | 0.2537 ± 0.0170 | +0.1973 | 5/0 |
| baseline | dws_cnn | int8 | sitting_f1 | 0.0000 ± 0.0000 | 0.0224 ± 0.0149 | +0.0224 | 5/0 |
| baseline | dws_cnn | int8 | standing_f1 | 0.0000 ± 0.0000 | 0.5195 ± 0.0084 | +0.5195 | 5/0 |
| baseline | dws_cnn | int8 | static_macro_f1 | 0.0000 ± 0.0000 | 0.2709 ± 0.0103 | +0.2709 | 5/0 |
| baseline | res_se_cnn | int8 | accuracy | 0.0528 ± 0.0254 | 0.2285 ± 0.0118 | +0.1757 | 5/0 |
| baseline | res_se_cnn | int8 | laying_pred_rate | 0.7257 ± 0.1368 | 0.2545 ± 0.0175 | -0.4712 | 0/5 |
| baseline | res_se_cnn | int8 | macro_f1 | 0.0690 ± 0.0153 | 0.2532 ± 0.0150 | +0.1842 | 5/0 |
| baseline | res_se_cnn | int8 | sitting_f1 | 0.0100 ± 0.0224 | 0.0285 ± 0.0144 | +0.0185 | 4/1 |
| baseline | res_se_cnn | int8 | standing_f1 | 0.0000 ± 0.0000 | 0.6594 ± 0.0360 | +0.6594 | 5/0 |
| baseline | res_se_cnn | int8 | static_macro_f1 | 0.0050 ± 0.0112 | 0.3440 ± 0.0149 | +0.3390 | 5/0 |
| baseline | cnn_gru | int8 | accuracy | 0.1323 ± 0.0521 | 0.3654 ± 0.0429 | +0.2331 | 5/0 |
| baseline | cnn_gru | int8 | laying_pred_rate | 0.5623 ± 0.0555 | 0.2688 ± 0.0046 | -0.2935 | 0/5 |
| baseline | cnn_gru | int8 | macro_f1 | 0.1258 ± 0.0512 | 0.3932 ± 0.0224 | +0.2674 | 5/0 |
| baseline | cnn_gru | int8 | sitting_f1 | 0.0000 ± 0.0000 | 0.0226 ± 0.0116 | +0.0226 | 5/0 |
| baseline | cnn_gru | int8 | standing_f1 | 0.0000 ± 0.0000 | 0.7985 ± 0.0237 | +0.7985 | 5/0 |
| baseline | cnn_gru | int8 | static_macro_f1 | 0.0000 ± 0.0000 | 0.4106 ± 0.0151 | +0.4106 | 5/0 |
| baseline | dilated_tcn | int8 | accuracy | 0.1062 ± 0.0095 | 0.2306 ± 0.0189 | +0.1244 | 5/0 |
| baseline | dilated_tcn | int8 | laying_pred_rate | 0.4515 ± 0.1508 | 0.2573 ± 0.0144 | -0.1941 | 1/4 |
| baseline | dilated_tcn | int8 | macro_f1 | 0.1089 ± 0.0424 | 0.2693 ± 0.0227 | +0.1603 | 5/0 |
| baseline | dilated_tcn | int8 | sitting_f1 | 0.0424 ± 0.0707 | 0.0155 ± 0.0215 | -0.0270 | 3/2 |
| baseline | dilated_tcn | int8 | standing_f1 | 0.0000 ± 0.0000 | 0.5931 ± 0.0636 | +0.5931 | 5/0 |
| baseline | dilated_tcn | int8 | static_macro_f1 | 0.0212 ± 0.0354 | 0.3043 ± 0.0397 | +0.2831 | 5/0 |
| baseline | ms_dws_tcn | int8 | accuracy | 0.1104 ± 0.0273 | 0.2630 ± 0.0396 | +0.1525 | 5/0 |
| baseline | ms_dws_tcn | int8 | laying_pred_rate | 0.4378 ± 0.0689 | 0.2431 ± 0.0142 | -0.1947 | 0/5 |
| baseline | ms_dws_tcn | int8 | macro_f1 | 0.1022 ± 0.0280 | 0.2983 ± 0.0449 | +0.1961 | 5/0 |
| baseline | ms_dws_tcn | int8 | sitting_f1 | 0.0943 ± 0.1279 | 0.0646 ± 0.0654 | -0.0296 | 3/2 |
| baseline | ms_dws_tcn | int8 | standing_f1 | 0.0007 ± 0.0015 | 0.6203 ± 0.0493 | +0.6197 | 5/0 |
| baseline | ms_dws_tcn | int8 | static_macro_f1 | 0.0475 ± 0.0644 | 0.3425 ± 0.0383 | +0.2950 | 5/0 |
| improved | dws_cnn | float32 | accuracy | 0.0894 ± 0.0256 | 0.2301 ± 0.0146 | +0.1407 | 5/0 |
| improved | dws_cnn | float32 | laying_pred_rate | 0.5639 ± 0.0613 | 0.2597 ± 0.0124 | -0.3042 | 0/5 |
| improved | dws_cnn | float32 | macro_f1 | 0.0991 ± 0.0185 | 0.2710 ± 0.0281 | +0.1718 | 5/0 |
| improved | dws_cnn | float32 | sitting_f1 | 0.0000 ± 0.0000 | 0.0333 ± 0.0002 | +0.0333 | 5/0 |
| improved | dws_cnn | float32 | standing_f1 | 0.0000 ± 0.0000 | 0.5365 ± 0.0148 | +0.5365 | 5/0 |
| improved | dws_cnn | float32 | static_macro_f1 | 0.0000 ± 0.0000 | 0.2849 ± 0.0074 | +0.2849 | 5/0 |
| improved | res_se_cnn | float32 | accuracy | 0.0888 ± 0.0342 | 0.2219 ± 0.0133 | +0.1331 | 5/0 |
| improved | res_se_cnn | float32 | laying_pred_rate | 0.6091 ± 0.1082 | 0.2588 ± 0.0149 | -0.3503 | 0/5 |
| improved | res_se_cnn | float32 | macro_f1 | 0.1057 ± 0.0278 | 0.2335 ± 0.0078 | +0.1278 | 5/0 |
| improved | res_se_cnn | float32 | sitting_f1 | 0.0009 ± 0.0019 | 0.0184 ± 0.0157 | +0.0175 | 5/0 |
| improved | res_se_cnn | float32 | standing_f1 | 0.0000 ± 0.0000 | 0.6597 ± 0.0529 | +0.6597 | 5/0 |
| improved | res_se_cnn | float32 | static_macro_f1 | 0.0004 ± 0.0010 | 0.3390 ± 0.0295 | +0.3386 | 5/0 |
| improved | cnn_gru | float32 | accuracy | 0.1270 ± 0.0391 | 0.3605 ± 0.0199 | +0.2335 | 5/0 |
| improved | cnn_gru | float32 | laying_pred_rate | 0.5352 ± 0.0313 | 0.2706 ± 0.0032 | -0.2646 | 0/5 |
| improved | cnn_gru | float32 | macro_f1 | 0.1211 ± 0.0484 | 0.3928 ± 0.0102 | +0.2716 | 5/0 |
| improved | cnn_gru | float32 | sitting_f1 | 0.0000 ± 0.0000 | 0.0232 ± 0.0135 | +0.0232 | 5/0 |
| improved | cnn_gru | float32 | standing_f1 | 0.0000 ± 0.0000 | 0.8100 ± 0.0177 | +0.8100 | 5/0 |
| improved | cnn_gru | float32 | static_macro_f1 | 0.0000 ± 0.0000 | 0.4166 ± 0.0112 | +0.4166 | 5/0 |
| improved | dilated_tcn | float32 | accuracy | 0.1770 ± 0.0735 | 0.2172 ± 0.0120 | +0.0402 | 3/2 |
| improved | dilated_tcn | float32 | laying_pred_rate | 0.4658 ± 0.0783 | 0.2605 ± 0.0137 | -0.2053 | 0/5 |
| improved | dilated_tcn | float32 | macro_f1 | 0.1971 ± 0.0896 | 0.2592 ± 0.0135 | +0.0620 | 3/2 |
| improved | dilated_tcn | float32 | sitting_f1 | 0.0578 ± 0.0782 | 0.0056 ± 0.0048 | -0.0522 | 2/3 |
| improved | dilated_tcn | float32 | standing_f1 | 0.1787 ± 0.3009 | 0.5436 ± 0.0255 | +0.3648 | 4/1 |
| improved | dilated_tcn | float32 | static_macro_f1 | 0.1182 ± 0.1618 | 0.2746 ± 0.0111 | +0.1563 | 4/1 |
| improved | ms_dws_tcn | float32 | accuracy | 0.0940 ± 0.0325 | 0.2554 ± 0.0339 | +0.1614 | 5/0 |
| improved | ms_dws_tcn | float32 | laying_pred_rate | 0.4674 ± 0.1247 | 0.2542 ± 0.0171 | -0.2132 | 0/5 |
| improved | ms_dws_tcn | float32 | macro_f1 | 0.0916 ± 0.0326 | 0.2914 ± 0.0403 | +0.1998 | 5/0 |
| improved | ms_dws_tcn | float32 | sitting_f1 | 0.0613 ± 0.0629 | 0.0325 ± 0.0293 | -0.0288 | 2/3 |
| improved | ms_dws_tcn | float32 | standing_f1 | 0.0000 ± 0.0000 | 0.6298 ± 0.0555 | +0.6298 | 5/0 |
| improved | ms_dws_tcn | float32 | static_macro_f1 | 0.0306 ± 0.0314 | 0.3311 ± 0.0279 | +0.3005 | 5/0 |
| improved | dws_cnn | int8 | accuracy | 0.0845 ± 0.0211 | 0.2266 ± 0.0197 | +0.1420 | 5/0 |
| improved | dws_cnn | int8 | laying_pred_rate | 0.5615 ± 0.0760 | 0.2593 ± 0.0127 | -0.3022 | 0/5 |
| improved | dws_cnn | int8 | macro_f1 | 0.0896 ± 0.0158 | 0.2681 ± 0.0348 | +0.1785 | 5/0 |
| improved | dws_cnn | int8 | sitting_f1 | 0.0000 ± 0.0000 | 0.0331 ± 0.0001 | +0.0331 | 5/0 |
| improved | dws_cnn | int8 | standing_f1 | 0.0000 ± 0.0000 | 0.5321 ± 0.0153 | +0.5321 | 5/0 |
| improved | dws_cnn | int8 | static_macro_f1 | 0.0000 ± 0.0000 | 0.2826 ± 0.0077 | +0.2826 | 5/0 |
| improved | res_se_cnn | int8 | accuracy | 0.0890 ± 0.0340 | 0.2222 ± 0.0146 | +0.1331 | 5/0 |
| improved | res_se_cnn | int8 | laying_pred_rate | 0.6094 ± 0.1249 | 0.2597 ± 0.0142 | -0.3497 | 0/5 |
| improved | res_se_cnn | int8 | macro_f1 | 0.1038 ± 0.0269 | 0.2357 ± 0.0065 | +0.1320 | 5/0 |
| improved | res_se_cnn | int8 | sitting_f1 | 0.0009 ± 0.0021 | 0.0182 ± 0.0155 | +0.0173 | 5/0 |
| improved | res_se_cnn | int8 | standing_f1 | 0.0000 ± 0.0000 | 0.6580 ± 0.0559 | +0.6580 | 5/0 |
| improved | res_se_cnn | int8 | static_macro_f1 | 0.0005 ± 0.0011 | 0.3381 ± 0.0307 | +0.3376 | 5/0 |
| improved | cnn_gru | int8 | accuracy | 0.1143 ± 0.0226 | 0.3556 ± 0.0289 | +0.2413 | 5/0 |
| improved | cnn_gru | int8 | laying_pred_rate | 0.5372 ± 0.0319 | 0.2708 ± 0.0032 | -0.2664 | 0/5 |
| improved | cnn_gru | int8 | macro_f1 | 0.1039 ± 0.0295 | 0.3885 ± 0.0200 | +0.2845 | 5/0 |
| improved | cnn_gru | int8 | sitting_f1 | 0.0000 ± 0.0000 | 0.0233 ± 0.0139 | +0.0233 | 5/0 |
| improved | cnn_gru | int8 | standing_f1 | 0.0000 ± 0.0000 | 0.8012 ± 0.0138 | +0.8012 | 5/0 |
| improved | cnn_gru | int8 | static_macro_f1 | 0.0000 ± 0.0000 | 0.4123 ± 0.0107 | +0.4123 | 5/0 |
| improved | dilated_tcn | int8 | accuracy | 0.1755 ± 0.0662 | 0.2187 ± 0.0144 | +0.0431 | 4/1 |
| improved | dilated_tcn | int8 | laying_pred_rate | 0.4653 ± 0.0808 | 0.2601 ± 0.0145 | -0.2051 | 0/5 |
| improved | dilated_tcn | int8 | macro_f1 | 0.1951 ± 0.0813 | 0.2611 ± 0.0171 | +0.0660 | 4/1 |
| improved | dilated_tcn | int8 | sitting_f1 | 0.0558 ± 0.0795 | 0.0062 ± 0.0058 | -0.0496 | 3/2 |
| improved | dilated_tcn | int8 | standing_f1 | 0.1828 ± 0.3029 | 0.5406 ± 0.0272 | +0.3578 | 4/1 |
| improved | dilated_tcn | int8 | static_macro_f1 | 0.1193 ± 0.1630 | 0.2734 ± 0.0116 | +0.1541 | 4/1 |
| improved | ms_dws_tcn | int8 | accuracy | 0.0940 ± 0.0318 | 0.2556 ± 0.0349 | +0.1616 | 5/0 |
| improved | ms_dws_tcn | int8 | laying_pred_rate | 0.4661 ± 0.1265 | 0.2563 ± 0.0152 | -0.2098 | 0/5 |
| improved | ms_dws_tcn | int8 | macro_f1 | 0.0900 ± 0.0334 | 0.2921 ± 0.0420 | +0.2021 | 5/0 |
| improved | ms_dws_tcn | int8 | sitting_f1 | 0.0638 ± 0.0655 | 0.0292 ± 0.0277 | -0.0346 | 2/3 |
| improved | ms_dws_tcn | int8 | standing_f1 | 0.0000 ± 0.0000 | 0.6305 ± 0.0532 | +0.6305 | 5/0 |
| improved | ms_dws_tcn | int8 | static_macro_f1 | 0.0319 ± 0.0327 | 0.3298 ± 0.0255 | +0.2979 | 5/0 |

## Artifacts

* `rotation_check.json` — rotation and channel-mean sanity check.
* `orientation_vs_phase1.csv` — full metric comparison including per-class F1.
* `per_run.csv`, `summary.csv` — per-run and seed summaries.
* `per_subject.csv`, `per_subject_summary.csv`, `per_subject_scores.md`.
* `laying_predictions.csv`, `laying_predictions_detail.csv`.
* `confusion_matrices.json`, `confusion_matrices_aggregate.json`, `confusion_matrices.md`.
* `runs/`, `predictions/` — per-run JSON and MotionSense predictions.

Label: **orientation diagnostic, chosen after seeing Phase 1**.
