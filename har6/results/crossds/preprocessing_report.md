# MotionSense preprocessing diagnostics

Raw (unscaled) windows after the specified preprocessing:
3-sample median filter, causal 3rd-order Butterworth 20 Hz low-pass,
2 s trimmed from each end, 128-sample windows step 64.

## Dataset counts

* MotionSense: 312 recordings, 18530 windows, 24 subjects
* UCI test: 2947 windows, 9 subjects

## Mean acceleration per axis and magnitude

| dataset | activity | windows | mean x (g) | mean y (g) | mean z (g) | mean magnitude (g) |
|---|---|---:|---:|---:|---:|---:|
| motionsense | WALKING | 5046 | -0.0101 | -0.9541 | +0.0284 | 1.1090 |
| motionsense | WALKING_UPSTAIRS | 2121 | -0.0068 | -0.8987 | +0.0947 | 1.0542 |
| motionsense | WALKING_DOWNSTAIRS | 1726 | -0.0506 | -0.8916 | +0.0659 | 1.0728 |
| motionsense | SITTING | 5072 | -0.1207 | -0.3132 | +0.3057 | 1.0031 |
| motionsense | STANDING | 4565 | +0.0259 | -0.9551 | -0.0127 | 1.0064 |
| uci_test | WALKING | 496 | +0.9997 | -0.1721 | -0.0317 | 1.0504 |
| uci_test | WALKING_UPSTAIRS | 471 | +0.9558 | -0.2541 | -0.1312 | 1.0460 |
| uci_test | WALKING_DOWNSTAIRS | 420 | +0.9966 | -0.1530 | -0.0420 | 1.0416 |
| uci_test | SITTING | 491 | +0.9731 | +0.0914 | +0.1259 | 1.0225 |
| uci_test | STANDING | 532 | +1.0029 | -0.1709 | +0.0157 | 1.0333 |
| uci_test | LAYING | 537 | +0.0606 | +0.6111 | +0.4892 | 1.0068 |

## Per-channel statistics

| dataset | channel | mean | std | min | max | median |
|---|---|---:|---:|---:|---:|---:|
| motionsense | total_acc_x | -0.0349 | 0.3826 | -3.3177 | +3.2128 | -0.0221 |
| motionsense | total_acc_y | -0.7668 | 0.4715 | -5.3195 | +3.6259 | -0.8878 |
| motionsense | total_acc_z | +0.1052 | 0.4760 | -3.5822 | +4.6468 | +0.0354 |
| motionsense | body_gyro_x | +0.0031 | 1.0444 | -7.8231 | +7.2796 | -0.0004 |
| motionsense | body_gyro_y | +0.0147 | 0.9215 | -10.8928 | +10.4422 | +0.0003 |
| motionsense | body_gyro_z | +0.0144 | 0.6123 | -6.8770 | +7.8298 | +0.0002 |
| uci_test | total_acc_x | +0.8173 | 0.4065 | -0.2777 | +2.1127 | +0.9600 |
| uci_test | total_acc_y | +0.0043 | 0.4120 | -1.5882 | +1.1343 | -0.0860 |
| uci_test | total_acc_z | +0.0807 | 0.3079 | -1.3475 | +1.0434 | +0.0449 |
| uci_test | body_gyro_x | -0.0132 | 0.3965 | -3.4317 | +3.2931 | -0.0006 |
| uci_test | body_gyro_y | +0.0015 | 0.3404 | -3.1552 | +3.4681 | -0.0011 |
| uci_test | body_gyro_z | +0.0028 | 0.2494 | -2.6231 | +1.8464 | +0.0008 |

## Gate

Magnitude range: [0.75, 1.25] g
Result: **PASS**
