# Step 1 - separate preprocessing/invoke timing and seed-parameterized firmware

Date: 2026-12-25

Status: **PASS**

## Changes

- `har6/firmware/main/main.cc`
  - Added two `esp_timer_get_time()` spans per window, separate from the existing
    `Invoke()` span:
    - `signal`: scaler application + signal quantization.
    - `stats`: 12-value statistics computation + quantization. Models without a
      statistics input store exactly `0` instead of timing an empty branch.
    - `latency`: unchanged `interpreter->Invoke()` timing.
  - All three exclude UART transfer and host work.
  - `RES` now returns `int8[count*6]` logits, then `uint32[count]` signal,
    stats and invoke timings.
  - `INFO` now includes `seed=<N>`.
- `har6/firmware/main/CMakeLists.txt`
  - `HAR6_SEED` cache variable (default `42`) is used in all ten model paths.
  - `HAR6_BAUD` cache variable (default `921600`) selects the UART0 baud rate.
  - One `SDKCONFIG` is kept per build directory (`build-<target>-seed<seed>/`).
- `har6/firmware/tools/embed_models.py`
  - Requires `--seed`, rejects negative seeds, and emits
    `constexpr int kModelSeed = <seed>;`.
- `har6/firmware/flash.ps1`
  - Added `-Seed` (default `42`) and `-Baud` (default `921600`), seed-specific
    build directory/artifacts, and explicit exit-code handling for PowerShell
    5.1.
- `har6/device.py`
  - Added `--baud` (default `921600`), verifies the firmware `INFO seed` against
    `--seed`, and aborts on mismatch before any model runs.
  - Saves the new timing arrays under `raw/device_{signal,stats,latency}_us_*.npy`
    and timing summaries in each metrics JSON/CSV/summary.
  - Transport hardening for the flaky classic-ESP32 CP210x link: per-chunk
    host-supplied FNV-1a verification on the device, `NAK` resend of the same
    chunk, unexpected `READY` detected as a board reset, reconnect/resume at the
    first incomplete chunk, and an atomic partial-run checkpoint
    (`raw/.partial_<model>.npz`, removed on completion).
- `har6/limitations/verify_seed_parity.py`
  - Byte-for-byte comparison of new device logits/predictions against the
    committed reference runs.
- `har6/firmware/README.md`
  - Updated for seed/baud selection, timing protocol, NAK retries and resume
    behaviour.

## Seed-42 verification on both boards

Full ten-model runs were executed on both connected boards with seed-42
artifacts. The ESP32-S3 ran at 921600 baud; the classic ESP32 ran at 460800
baud because its CP210x link repeatedly dropped bytes at 921600. UART transfer
is excluded from all reported timings, and logit parity below confirms the
change did not alter any prediction.

Firmware inventories:

- Classic ESP32 (COM6): `INFO esp32 idf=v6.1 models=10 heap=310160 psram=0 rst=1 seed=42`
- ESP32-S3 (COM8): `INFO esp32s3 idf=v6.1 models=10 heap=316544 psram=0 rst=1 seed=42`

Full-run coverage: **10 models x 2,947 windows** for each board, with all three
timing arrays and 10 metrics JSON files per board.

### Logit/prediction parity

`python -m har6.limitations.verify_seed_parity --board <board> --seed 42`:

| Board | Result | Matched files |
|---|---|---|
| ESP32 | **PASS** | 20/20 (`10 logits + 10 predictions`) |
| ESP32-S3 | **PASS** | 20/20 (`10 logits + 10 predictions`) |

Reports:

- `har6/results/limitations/seed42_parity_esp32.json`
- `har6/results/limitations/seed42_parity_esp32s3.json`

Device accuracies and host agreements are unchanged from the committed seed-42
reference for every model on both boards.

### Seed mismatch guard

Running with `--seed 43` while the boards carry seed-42 firmware aborted on both
boards with exit code 1:

```text
RuntimeError: firmware carries seed 42 but --seed 43 was requested; flash the matching build first
```

### Timing evidence

Per-model values are in
`device_results/limitations/seed42/{esp32,esp32s3}/device_results.csv` and
`SUMMARY.md`.

| Board | `signal` mean range (ms) | baseline `stats` mean (ms) | improved `stats` mean range (ms) | Invoke mean change vs committed (ms) |
|---|---:|---:|---:|---:|
| ESP32 | 0.7050 - 0.7679 | 0.0000 (all five) | 0.1234 - 0.1354 | -0.218 to +0.004 |
| ESP32-S3 | 0.6548 - 0.6750 | 0.0000 (all five) | 0.0735 - 0.0970 | -0.071 to +0.034 |

All baseline `stats` values are exactly zero (no statistics input); all
improved models have positive measured statistics time. Invoke timing remains
the same quantity as before and differs from the committed means only by
run-to-run/sub-millisecond variation.

## Host tests

```text
python -m pytest har6/tests -q
57 passed, 8 warnings in 100.46s
```

## Reproduction commands

```powershell
$env:PYTHONUTF8 = '1'
$env:PYTHONPATH = (Get-Location).Path

# Build/flash seed 42 (sequential builds, one build dir/sdkconfig per target/seed)
powershell -NoProfile -ExecutionPolicy Bypass -File har6/firmware/flash.ps1 `
  -Target esp32s3 -Port COM8 -Seed 42 -Baud 921600
powershell -NoProfile -ExecutionPolicy Bypass -File har6/firmware/flash.ps1 `
  -Target esp32 -Port COM6 -Seed 42 -Baud 460800

# Full evaluations (resumable with --skip-existing)
python -m har6.device --port COM8 --board esp32s3 --baud 921600 --seed 42 `
  --out device_results/limitations/seed42/esp32s3 --chunk 32 --arena-kib 160 --skip-existing
python -m har6.device --port COM6 --board esp32 --baud 460800 --seed 42 `
  --out device_results/limitations/seed42/esp32 --chunk 8 --arena-kib 64 --skip-existing

# Rebuild CSV/summary/plots from saved metrics
python -m har6.device --board esp32 --seed 42 `
  --out device_results/limitations/seed42/esp32 --chunk 8 --aggregate-only

# Byte parity and tests
python -m har6.limitations.verify_seed_parity --board esp32 --seed 42
python -m har6.limitations.verify_seed_parity --board esp32s3 --seed 42
python -m pytest har6/tests -q
```

## Scope / integrity

- No changes to `har6/results/runs`, existing result tables, or
  `device_results/{esp32,esp32s3}`.
- Energy measurement was not implemented or estimated; it remains **OPEN**.
