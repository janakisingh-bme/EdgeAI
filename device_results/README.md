# HAR6 device results

Measured on real hardware, not simulated and not copied from the host. This
directory holds the device-side counterpart to the host benchmark in
[`har6/results/`](../har6/results/SUMMARY.md): the same eight committed int8
artifacts (four architectures × `baseline` / `improved`, seed 42) executed by
TensorFlow Lite Micro on an ESP32-S3, with every prediction and every inference
latency produced by the microcontroller.

The host benchmark is a five-seed study. The device run is a single seed (42)
because a full sweep would need roughly nine hours of TCN inference alone; it is
a deployment check, not a replacement for the seed statistics.

## Hardware and software

| | |
|---|---|
| Board | ESP32-S3, QFN56 rev v0.2, 8 MB PSRAM, 16 MB flash |
| CPU | 240 MHz, both cores, performance build |
| Flash partition | 3 MB factory app |
| Runtime | ESP-IDF v6.1 |
| Inference | `espressif/esp-tflite-micro` 1.4.4 + `espressif/esp-nn` 1.5.0 |
| Link | UART0, 8N1, 921600 baud, framed binary protocol |
| Firmware | [`har6/firmware/`](../har6/firmware/README.md) |
| Host driver | [`har6/device.py`](../har6/device.py) |

The device does the full integer pipeline itself: frozen training scaler,
signal quantization, the 12-value statistics branch where the model has one,
`Invoke()`, and the six int8 logits. Latency is `esp_timer` around
`interpreter->Invoke()` only, so it excludes UART transfer and host work.

## Headline results

Official 2,947-window subject-disjoint test set, int8, seed 42. `device` columns
are computed from the logits the device returned; `host` is the reference from
the same committed `.tflite` file. Latency is per single-window `Invoke()`.

| model | variant | device acc | host acc | device S/St F1 | host S/St F1 | agreement | mean ms | p95 ms | arena KiB | int8 KiB | MACs |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| DWS-CNN | baseline | 0.9270 | 0.9274 | 0.8450 | 0.8445 | 0.9990 | 6.41 | 6.41 | 13.7 | 31.3 | 311k |
| Res-SE-CNN | baseline | 0.9315 | 0.9321 | 0.8487 | 0.8513 | 0.9986 | 11.59 | 11.62 | 29.5 | 51.7 | 677k |
| CNN-GRU | baseline | 0.9355 | 0.9369 | 0.8797 | 0.8832 | 0.9973 | 10.56 | 10.60 | 32.0 | 92.1 | 201k |
| Dilated TCN | baseline | 0.9410 | 0.9406 | 0.8665 | 0.8655 | 0.9990 | 1004.83 | 1004.85 | 28.4 | 64.2 | 2.86M |
| DWS-CNN | improved | 0.9318 | 0.9321 | 0.8328 | 0.8350 | 0.9969 | 6.58 | 6.59 | 13.8 | 32.4 | 312k |
| Res-SE-CNN | improved | 0.9311 | 0.9308 | 0.8398 | 0.8389 | 0.9997 | 11.73 | 11.78 | 29.7 | 52.5 | 678k |
| CNN-GRU | improved | 0.9444 | 0.9450 | 0.8870 | 0.8880 | 0.9993 | 10.87 | 10.90 | 32.2 | 93.1 | 202k |
| Dilated TCN | improved | 0.9226 | 0.9226 | 0.8351 | 0.8351 | 0.9993 | 1005.07 | 1005.10 | 28.6 | 65.2 | 2.87M |

S/St F1 is the macro F1 over SITTING and STANDING only. Agreement is the
fraction of the 2,947 windows where the device and host int8 predictions match.

## What the device run shows

1. **Quantized deployment is faithful.** Across all eight models the largest
   device-vs-host accuracy gap is **0.14 percentage points** and the largest
   SITTING/STANDING F1 gap is **0.35 points**. The minimum prediction agreement
   is **0.9969**, i.e. 32 mismatched windows out of 23,576 model-window
   decisions. The small residual is the expected difference between TFLite's
   host kernels and TFLM's integer kernels, not a data or protocol error.
2. **The accuracy ranking survives on-device.** CNN-GRU (improved, 0.9444) and
   the dilated TCN (baseline, 0.9410) are the two most accurate arms, and
   DWS-CNN is the least accurate, exactly as on the host.
3. **The dilated TCN is ~95× slower than CNN-GRU.** The TCN exports real
   dilated `CONV_2D` ops, which esp-nn does not accelerate, so TFLM falls back
   to the reference integer kernel: **~1.005 s** per window versus **~10.6 ms**
   for CNN-GRU. On a 240 MHz S3 that makes the TCN unsuitable for real-time
   window-by-window inference despite its accuracy, and it is the single
   largest deployment finding here.
4. **The statistics branch does not buy posture performance.** On this seed the
   improved CNN-GRU edges ahead (0.9444 vs 0.9355), but the five-seed host
   analysis shows that difference is seed noise (mean +0.0016 posture F1,
   p = 0.65); the branch hurts DWS-CNN and the TCN on both host and device.
5. **Memory is not the constraint.** All eight models fit in 32 KiB of arena or
   less and leave well over 300 KiB of internal heap free. The 3 MB app
   partition is 71% empty even with all eight flatbuffers embedded.

## Integrity checks

* Every chunk carried an FNV-1a checksum over the raw float32 payload; the host
  aborted on any mismatch, and all chunks passed.
* The device and host predictions agree on ≥ 99.69% of windows for every model.
* Arena figures are `interpreter->arena_used_bytes()` after
  `AllocateTensors()`; the host requests headroom above the manifest estimate.
* The task watchdog is intentionally not started: a 32-window TCN chunk keeps
  the benchmark task busy for ~32 s, and watchdog logging would perturb the
  measured latency.

## Reproduce

```powershell
# Full eight-model run (about 2 hours, dominated by the two TCN models)
python -m har6.device --port COM8 --board esp32s3 --chunk 32

# Resume: reuse models already on disk, run only what is missing
python -m har6.device --port COM8 --board esp32s3 --chunk 32 --skip-existing

# Rebuild CSV/summary/plots from saved metrics without the board
python -m har6.device --board esp32s3 --aggregate-only
```

## Files

* `esp32s3/device_results.csv` — one row per model, every metric.
* `esp32s3/SUMMARY.md` — generated headline table and integrity notes.
* `esp32s3/metrics/<variant>_<model>.json` — full classification metrics,
  latency distribution, artifact hash and device heap/arena figures.
* `esp32s3/raw/` — device logits, predictions and per-window latencies.
* `esp32s3/plots/` — accuracy, latency, posture-F1 and per-class-recall figures.
* `esp32s3/serial_log.txt` — controller transcript (binary payloads omitted)
  for the final session, which measured five of the eight models including both
  TCNs. The three remaining baselines were measured in the preceding session on
  the same firmware; their logits, per-window latencies and metrics are in
  `raw/` and `metrics/`, and `device_results.csv` aggregates all eight complete
  runs.

Each row therefore comes from a full 2,947-window session for that model; the
accelerators ran under identical firmware (240 MHz, no watchdog, console
disabled), and a lost USB link would have restarted that model rather than
splicing results.

## ESP32

The ESP32 (4 MB flash) build is configured in
[`har6/firmware/sdkconfig.defaults.esp32`](../har6/firmware/sdkconfig.defaults.esp32)
and uses the same protocol with a smaller chunk. No ESP32 board was attached
when these results were produced, so `device_results/esp32/` is intentionally
absent rather than filled with estimates. Rebuild with
`idf.py set-target esp32` and run `python -m har6.device --board esp32
--chunk 8` once the board is connected.
