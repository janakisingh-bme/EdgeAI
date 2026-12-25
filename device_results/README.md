# HAR6 device results

Measured on real hardware, not simulated and not copied from the host. This
directory holds the device-side counterpart to the host benchmark in
[`har6/results/`](../har6/results/SUMMARY.md): the same seed-42 int8 artifacts
executed by TensorFlow Lite Micro on an ESP32-S3 and on a classic ESP32 (all
ten arms on both boards), with every prediction and every inference latency
produced by the microcontroller.

The host benchmark is a five-seed study. The device run is a single seed (42)
because running all five seeds on hardware is a deployment check, not a
replacement for the subject-level seed statistics.

## Hardware and software

| | |
|---|---|
| Hardware | ESP32-S3 (QFN56 rev v0.2) / classic ESP32 (ESP32-D0WD-V3 rev v3.1) |
| CPU | 240 MHz, both cores, performance build (both boards) |
| Flash | ESP32-S3: 16 MB; ESP32: 4 MB |
| Flash partition | 3 MB factory app (both boards) |
| Runtime | ESP-IDF v6.1 |
| Inference | `espressif/esp-tflite-micro` 1.4.4 + `espressif/esp-nn` 1.5.0 |
| Link | UART0, 8N1, 921600 baud (classic-ESP32 limitations re-run at 460800), framed binary protocol |
| Firmware | [`har6/firmware/`](../har6/firmware/README.md) |
| Host driver | [`har6/device.py`](../har6/device.py) |

The device does the full integer pipeline itself: frozen training scaler,
signal quantization, the 12-value statistics branch where the model has one,
`Invoke()`, and the six int8 logits. Latency is `esp_timer` around
`interpreter->Invoke()` only, so it excludes UART transfer and host work. The
Step 1 re-run additionally measures the `signal` and `stats` preprocessing
spans separately; all three timings exclude UART and host work.

## ESP32-S3 results

Official 2,947-window subject-disjoint test set, int8, seed 42. `device` columns
are computed from the logits the device returned; `host` is the reference from
the same committed `.tflite` file. Latency is per single-window `Invoke()`.
The classic-ESP32 results and the cross-board deltas are below and in
[`comparison.md`](comparison.md).

| model | variant | device acc | host acc | device S/St F1 | host S/St F1 | agreement | mean ms | p95 ms | arena KiB | int8 KiB | MACs |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| DWS-CNN | baseline | 0.9270 | 0.9274 | 0.8450 | 0.8445 | 0.9990 | 6.42 | 6.43 | 13.7 | 31.3 | 311k |
| Res-SE-CNN | baseline | 0.9315 | 0.9321 | 0.8487 | 0.8513 | 0.9986 | 11.50 | 11.54 | 29.5 | 51.7 | 677k |
| CNN-GRU | baseline | 0.9355 | 0.9369 | 0.8797 | 0.8832 | 0.9973 | 10.18 | 10.22 | 32.1 | 92.1 | 201k |
| Dilated TCN | baseline | 0.9410 | 0.9406 | 0.8665 | 0.8655 | 0.9990 | 21.93 | 21.96 | 36.6 | 64.2 | 2.86M |
| MS-DWS-TCN | baseline | 0.9416 | 0.9410 | 0.8865 | 0.8845 | 0.9993 | 9.64 | 9.64 | 44.6 | 47.8 | 634k |
| DWS-CNN | improved | 0.9318 | 0.9321 | 0.8328 | 0.8350 | 0.9969 | 6.60 | 6.61 | 13.8 | 32.4 | 312k |
| Res-SE-CNN | improved | 0.9311 | 0.9308 | 0.8398 | 0.8389 | 0.9997 | 11.62 | 11.67 | 29.7 | 52.5 | 678k |
| CNN-GRU | improved | 0.9444 | 0.9450 | 0.8870 | 0.8880 | 0.9993 | 10.48 | 10.52 | 32.2 | 93.1 | 202k |
| Dilated TCN | improved | 0.9226 | 0.9226 | 0.8351 | 0.8351 | 0.9993 | 22.16 | 22.24 | 36.8 | 65.2 | 2.87M |
| MS-DWS-TCN | improved | 0.9321 | 0.9318 | 0.8764 | 0.8775 | 0.9963 | 9.71 | 9.71 | 44.8 | 49.0 | 634k |

S/St F1 is the macro F1 over SITTING and STANDING only. Agreement is the
fraction of the 2,947 windows where the device and host int8 predictions match.

## Classic ESP32 results

The same ten seed-42 int8 artifacts (DWS-CNN, Res-SE-CNN, CNN-GRU, dilated TCN
and MS-DWS-TCN × baseline / improved) were executed on a classic ESP32
(`ESP32-D0WD-V3 rev v3.1`, 4 MB flash) with
`--board esp32 --chunk 8 --arena-kib 64`. All ten arms completed the full
2,947-window test set; per-arm numbers are in
[`esp32/device_results.csv`](esp32/device_results.csv),
[`esp32/SUMMARY.md`](esp32/SUMMARY.md) and
[`comparison.md`](comparison.md). Mean `Invoke()` latency was **67.16 ms**
across the ten arms on ESP32 vs **12.02 ms** on ESP32-S3 (3.42–7.69× slower per
arm, geometric mean 4.75×); MS-DWS-TCN runs in **49.24 ms** on ESP32 against
9.64–9.71 ms on ESP32-S3. The returned int8 logits are **byte-identical**
between the two boards on all 29,470 arm-windows, so accuracy and posture F1
match exactly.

The original eight arms are the saved results from the earlier ESP32
benchmark; the two MS-DWS-TCN arms were measured on a separate ESP32-D0WD-V3
board (same chip revision, 240 MHz, and ESP-IDF/TFLM build) running the
10-model firmware with the same protocol. `compare_boards.py` checks the
`.tflite` SHA-256 and parameter/MAC counts on every shared arm.

## Step 1 timing breakdown and seed-42 parity re-run

The limitations study re-ran all ten seed-42 arms on both boards with firmware
that times the full per-window pipeline in three separate spans:

* `signal`: scaler application plus signal quantization.
* `stats`: 12-value statistics computation plus quantization, stored as exactly
  `0` for baseline models that have no statistics input.
* `Invoke()`: the original latency measurement.

All three exclude UART transfer and host work. The results are in
[`limitations/seed42/`](limitations/seed42/) and do not replace the committed
directories above.

| Board | Baud | Signal mean (ms) | Baseline stats mean (ms) | Improved stats mean (ms) | Invoke mean range (ms) |
|---|---:|---:|---:|---:|---:|
| ESP32-S3 | 921600 | 0.6548-0.6750 | 0.0000 | 0.0735-0.0970 | 6.45-22.18 |
| ESP32 | 460800 | 0.7050-0.7679 | 0.0000 | 0.1234-0.1354 | 22.23-169.07 |

Invoke means are within sub-millisecond run-to-run variation of the committed
rows. On each board all ten `device_logits_*.npy` and all ten
`device_predictions_*.npy` files are byte-identical to the committed reference
(20/20 matched per board), confirmed by
`python -m har6.limitations.verify_seed_parity`. Reports are
[`har6/results/limitations/seed42_parity_esp32.json`](../har6/results/limitations/seed42_parity_esp32.json)
and
[`har6/results/limitations/seed42_parity_esp32s3.json`](../har6/results/limitations/seed42_parity_esp32s3.json).

The classic ESP32 used 460800 baud because its CP210x link dropped bytes at
921600; the ESP32-S3 completed at the default 921600. UART rate does not enter
any reported timing. The firmware verifies a host-supplied FNV-1a digest per
chunk, the host resends only a rejected chunk, and after an unexpected reset it
reconnects and resumes at the first incomplete chunk, so every accepted window
is checksum-verified. The re-run writes `device_signal_us_*.npy` and
`device_stats_us_*.npy` alongside the existing logit, prediction and latency
arrays, and adds `signal_*` and `stats_*` fields to the CSV and metrics JSON.

## What the device run shows

1. **Quantized deployment is faithful.** Across all ten models the largest
   device-vs-host accuracy gap is **0.14 percentage points** and the largest
   SITTING/STANDING F1 gap is **0.35 points**. The minimum prediction agreement
   is **0.9963**, i.e. 45 mismatched windows out of 29,470 model-window
   decisions. The small residual is the expected difference between TFLite's
   host kernels and TFLM's integer kernels, not a data or protocol error.
2. **The accuracy ranking survives on-device.** CNN-GRU (improved, 0.9444) is
   the most accurate arm, and the two TCNs follow at 0.9416 (MS-DWS) and 0.9410
   (dilated). DWS-CNN is the least accurate, exactly as on the host.
3. **The dilated TCN is now ~2.2× slower than CNN-GRU, not ~95×.** Stock TFLM
   sends dilated `CONV_2D` to the scalar reference kernel because esp-nn has no
   dilated variant. The firmware's `patch_tflm.py` decomposes each dilated 1-D
   conv into its interleaved phases and routes them through the esp-nn kernel,
   taking the TCN from **~1.005 s** to **~22 ms** per window (about 45× faster)
   while the device logits stay **byte-identical** to the reference path. The
   remaining ~2× is simply the TCN's 14× larger MAC count.
4. **The multi-scale TCN is the efficiency result.** At 634k MACs it matches the
   dilated TCN's accuracy (0.9416 against 0.9410 on this seed) and beats its
   posture F1 (0.8865 against 0.8665) while running in **9.64 ms** instead of
   21.93 ms — 2.3× faster, 4.5× less arithmetic, 22% smaller int8 and 8 KiB
   more arena. The same phase decomposition accelerates its dilated depthwise
   kernels; agreement with the host int8 reference is 0.9993.
5. **The statistics branch does not buy posture performance.** On this seed the
   improved CNN-GRU edges ahead (0.9444 vs 0.9355), but the five-seed host
   analysis shows that difference is seed noise (mean +0.0016 posture F1,
   p = 0.65); the branch hurts DWS-CNN, the dilated TCN and the multi-scale TCN
   on both host and device.
6. **Memory is not the constraint.** All ten models fit in 45 KiB of arena or
   less and leave ~309 KiB of internal heap free. The ten flatbuffers total
   579 KiB, so the 3 MB app partition still has room to spare.

## Integrity checks

* Every chunk carries an FNV-1a checksum over the raw float32 payload. The
  committed runs rejected a mismatch on the host; in the Step 1 re-run the
  device also checks the host-supplied digest before inference and answers
  `NAK` so only the failed chunk is resent. Every accepted chunk passed.
* The device and host predictions agree on ≥ 99.63% of windows for every model.
* Arena figures are `interpreter->arena_used_bytes()` after
  `AllocateTensors()`; the host requests headroom above the manifest estimate.
* The task watchdog is intentionally not started. Even the slowest model is now
  ~22 ms per window, but keeping the watchdog off ensures no background logging
  can perturb the measured invocation.

## Reproduce

```powershell
# Full ten-model run on the ESP32-S3 (about 20 minutes). 160 KiB is safe for
# every arm; on the 316 KiB internal heap the dilated TCN's manifest-headroom
# request (200 KiB) does not fit beside its 96 KiB chunk staging buffer (its
# measured peak is only 36.6 KiB), so the stored rows used 160 KiB there.
python -m har6.device --port <port> --board esp32s3 --chunk 32 --arena-kib 160

# Full ten-model run on the classic ESP32 (about 40 minutes; 4 MB flash)
python -m har6.device --port <port> --board esp32 --chunk 8 --arena-kib 64

# Resume: reuse models already on disk, run only what is missing
python -m har6.device --port <port> --board esp32 --chunk 8 --arena-kib 64 --skip-existing

# Rebuild CSV/summary/plots from saved metrics without the board
python -m har6.device --board esp32s3 --aggregate-only

# Step 1 timing/parity re-run (seed 42; resumable, writes under limitations/)
python -m har6.device --port <port> --board esp32s3 --baud 921600 --seed 42 `
  --out device_results/limitations/seed42/esp32s3 --chunk 32 --arena-kib 160 --skip-existing
python -m har6.device --port <port> --board esp32 --baud 460800 --seed 42 `
  --out device_results/limitations/seed42/esp32 --chunk 8 --arena-kib 64 --skip-existing
python -m har6.device --board esp32 --baud 460800 --seed 42 `
  --out device_results/limitations/seed42/esp32 --chunk 8 --aggregate-only
python -m har6.limitations.verify_seed_parity --board esp32 --seed 42
python -m har6.limitations.verify_seed_parity --board esp32s3 --seed 42

# Cross-board tables and figures (reads both boards' saved CSVs)
python device_results/compare_boards.py
```

## Files

* `esp32s3/` and `esp32/` — one directory per board, each with the same layout.
* `<board>/device_results.csv` — one row per model, every metric.
* `<board>/SUMMARY.md` — generated headline table and integrity notes.
* `<board>/metrics/<variant>_<model>.json` — full classification metrics,
  latency distribution, artifact hash and device heap/arena figures.
* `<board>/raw/` — device logits, predictions and per-window latencies; the
  limitations re-run adds per-window `signal` and `stats` timing arrays.
* `<board>/plots/` — accuracy, latency, posture-F1 and per-class-recall figures.
* `<board>/serial_log.txt` — controller transcript of the most recent session
  (binary payloads omitted).
* `board_comparison.csv`, `comparison.md`, `plots/` — cross-board tables and
  figures generated by `compare_boards.py`.
* `limitations/seed42/{esp32,esp32s3}/` — Step 1 timing/parity re-runs with the
  same layout, plus seed metadata in `device_info.json` and reports in
  [`har6/results/limitations/`](../har6/results/limitations/).

Each committed row comes from a full 2,947-window session for that model; the
accelerators ran under identical firmware per board (240 MHz, no watchdog,
console disabled). The Step 1 re-run may resume at the first incomplete chunk
after a reset, but every accepted chunk has already passed its FNV-1a check, so
no result is assembled from unverified data.

## ESP32

The classic ESP32 (ESP32-D0WD-V3, 4 MB flash) build is configured in
[`har6/firmware/sdkconfig.defaults.esp32`](../har6/firmware/sdkconfig.defaults.esp32)
and uses the same protocol with a smaller chunk and the fixed 64 KiB arena.
The classic ESP32's contiguous heap cannot satisfy the manifest's 200 KiB TCN
request even though the model only uses about 37 KiB, hence the explicit
smaller arena. Its measured results are in [`esp32/`](esp32/SUMMARY.md) and the
side-by-side ESP32 / ESP32-S3 tables are in [`comparison.md`](comparison.md).
