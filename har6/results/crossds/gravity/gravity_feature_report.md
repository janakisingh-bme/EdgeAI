# Phase 2 gravity-aligned feature diagnostics

Gravity filter: causal 3rd-order Butterworth 0.3 Hz low-pass at 50 Hz.
New scaler fit on UCI official training subjects only.

## Counts and reconstruction

* uci_train: 7352 windows, 600 continuous segments (windows min/median/max 1/12/29), overlap boundaries 320, max continuous overlap diff 0.00e+00, mean gravity 0.9589 g
* uci_test: 2947 windows, 257 continuous segments (windows min/median/max 2/11/23), overlap boundaries 137, max continuous overlap diff 0.00e+00, mean gravity 0.9558 g
* motionsense: 18530 windows from 312 recordings, mean gravity 0.9891 g

## Unscaled feature channel statistics

| dataset | channel | mean | std | min | max |
|---|---|---:|---:|---:|---:|
| uci_train | vertical_linear_acc | +0.0353 | 0.2655 | -1.2483 | +2.1662 |
| uci_train | horizontal_linear_acc_mag | +0.0936 | 0.1182 | +0.0000 | +1.7079 |
| uci_train | total_acc_mag_minus_1 | +0.0323 | 0.2064 | -0.8752 | +1.6016 |
| uci_train | vertical_gyro | +0.0001 | 0.4258 | -4.8609 | +4.3350 |
| uci_train | horizontal_gyro_mag | +0.2665 | 0.3527 | +0.0000 | +5.8123 |
| uci_train | gyro_mag | +0.3877 | 0.4758 | +0.0002 | +6.0422 |
| uci_test | vertical_linear_acc | +0.0381 | 0.2598 | -0.9119 | +2.1897 |
| uci_test | horizontal_linear_acc_mag | +0.0912 | 0.1127 | +0.0000 | +1.1728 |
| uci_test | total_acc_mag_minus_1 | +0.0328 | 0.1941 | -0.7549 | +1.3900 |
| uci_test | vertical_gyro | -0.0151 | 0.4119 | -3.4420 | +3.3582 |
| uci_test | horizontal_gyro_mag | +0.2564 | 0.3160 | +0.0001 | +3.5060 |
| uci_test | gyro_mag | +0.3798 | 0.4374 | +0.0002 | +3.5163 |
| motionsense | vertical_linear_acc | -0.0026 | 0.3202 | -3.5776 | +4.4478 |
| motionsense | horizontal_linear_acc_mag | +0.1781 | 0.2476 | +0.0000 | +4.5336 |
| motionsense | total_acc_mag_minus_1 | +0.0451 | 0.3215 | -0.9876 | +5.4139 |
| motionsense | vertical_gyro | -0.0090 | 0.9199 | -10.3530 | +10.4551 |
| motionsense | horizontal_gyro_mag | +0.7190 | 0.9757 | +0.0000 | +8.8006 |
| motionsense | gyro_mag | +0.9469 | 1.1911 | +0.0000 | +11.1778 |

## Per-activity feature means

| dataset | activity | windows | v_acc | h_acc | |a|-1 | v_gyro | h_gyro | |gyro| |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| uci_train | WALKING | 1226 | +0.0326 | +0.1885 | +0.0516 | -0.0040 | +0.5138 | +0.7216 |
| uci_train | WALKING_UPSTAIRS | 1073 | +0.0508 | +0.1927 | +0.0469 | +0.0539 | +0.5551 | +0.8101 |
| uci_train | WALKING_DOWNSTAIRS | 986 | +0.0573 | +0.1821 | +0.0420 | -0.0516 | +0.5530 | +0.8690 |
| uci_train | SITTING | 1286 | +0.0285 | +0.0146 | +0.0211 | -0.0105 | +0.0459 | +0.0549 |
| uci_train | STANDING | 1374 | +0.0272 | +0.0157 | +0.0328 | +0.0008 | +0.0343 | +0.0551 |
| uci_train | LAYING | 1407 | +0.0245 | +0.0217 | +0.0075 | +0.0081 | +0.0588 | +0.0662 |
| uci_test | WALKING | 496 | +0.0322 | +0.1787 | +0.0504 | -0.0169 | +0.4616 | +0.6624 |
| uci_test | WALKING_UPSTAIRS | 471 | +0.0500 | +0.1787 | +0.0460 | +0.0017 | +0.5350 | +0.7697 |
| uci_test | WALKING_DOWNSTAIRS | 420 | +0.0605 | +0.1713 | +0.0416 | -0.0788 | +0.4854 | +0.7876 |
| uci_test | SITTING | 491 | +0.0321 | +0.0152 | +0.0225 | -0.0134 | +0.0479 | +0.0574 |
| uci_test | STANDING | 532 | +0.0301 | +0.0189 | +0.0333 | -0.0001 | +0.0394 | +0.0726 |
| uci_test | LAYING | 537 | +0.0292 | +0.0123 | +0.0068 | +0.0053 | +0.0492 | +0.0568 |
| motionsense | WALKING | 5046 | -0.0016 | +0.3688 | +0.1090 | -0.0152 | +1.5205 | +1.9750 |
| motionsense | WALKING_UPSTAIRS | 2121 | -0.0083 | +0.3145 | +0.0542 | -0.3824 | +1.4634 | +1.8691 |
| motionsense | WALKING_DOWNSTAIRS | 1726 | -0.0073 | +0.3190 | +0.0728 | +0.4145 | +1.2820 | +1.7454 |
| motionsense | SITTING | 5072 | -0.0004 | +0.0113 | +0.0031 | +0.0001 | +0.0199 | +0.0245 |
| motionsense | STANDING | 4565 | -0.0016 | +0.0360 | +0.0064 | +0.0011 | +0.0509 | +0.1048 |

## Gate

Mean gravity magnitude by dataset: uci_train=0.9589 g, uci_test=0.9558 g, motionsense=0.9891 g
Result: **PASS**
