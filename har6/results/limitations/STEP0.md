# Step 0 - environment record

Date: 2026-12-22

## Repository

- Branch: `main`
- Commit: `ff97224aac10f7295dcbb5bdc76b5e580e103c24`
  (`Add ESP32 MS-DWS-TCN results and ten-arm comparison`)
- Author: Janaki Singh `<eng.janakisingh@gmail.com>`
- Working tree: clean except pre-existing untracked scratch files
  (`device_results/_smoke_esp32/`, `tinyml-main.zip`, `tinyml-main/`).

## Host environment

- Python: 3.11.15 (`.venv`, created from the ESP-IDF Python 3.11 installation)
- Installed from `requirements.txt`: TensorFlow-CPU 2.22.0, NumPy 2.4.6,
  pandas 3.1.2, scikit-learn 1.9.1, matplotlib 3.11.2, pytest 9.2.0,
  pyserial 3.5.
- UCI HAR dataset present at `UCI HAR Dataset/`.

## Verification

- `python -m pytest har6/tests -q`: **57 passed** in 36.20 s.
- `python -m har6.cli verify`: **All 116 model(s) passed.**

## Toolchain

- ESP-IDF: **v6.1** (`C:\esp\v6.1\esp-idf`)
- esptool: 5.6.0

## Connected boards

| Port | Chip | Revision | MAC | Current firmware inventory |
|---|---|---|---|---|
| COM6 | ESP32-D0WD-V3 | v3.1 | `d4:e9:f4:b5:15:f4` | 10 models |
| COM8 | ESP32-S3 (QFN56) | v0.2 | `98:c3:77:b5:cb:c4` | 8 models (will be rebuilt in Step 1) |

Both boards answer the current `PING` / `INFO` protocol. The ESP32-S3 firmware
currently exposes only the original eight arms; the Step 1 build will embed all
ten seed-specific artifacts.

## Scope note

Energy measurement remains **OPEN** and out of scope for today's work, as
specified in the task instructions.
