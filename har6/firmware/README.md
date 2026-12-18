# HAR6 device firmware

ESP-IDF firmware that runs the ten committed HAR6 int8 models (two variants
× five architectures, seed 42) on an ESP32-S3 or classic ESP32 and streams
measured predictions and per-inference latency back to `python -m har6.device`.

The device does the whole integer pipeline itself: it applies the frozen
training scaler, quantizes the six-channel signal, computes and quantizes the
12-value statistics branch for the `improved` models, runs `Invoke()` on the
int8 flatbuffer, and returns the raw int8 logits. Accuracy in
`device_results/` is therefore computed from device output, not copied from
the host.

## Layout

```
firmware/
  CMakeLists.txt              ESP-IDF project
  sdkconfig.defaults          shared config (console disabled, 240 MHz)
  sdkconfig.defaults.esp32s3  16 MB flash, 3 MB factory app
  sdkconfig.defaults.esp32    4 MB flash, 3 MB factory app
  partitions.csv              nvs + phy + 3 MB factory app
  main/
    main.cc                   UART protocol, preprocessing, TFLM, timing
    idf_component.yml         esp-tflite-micro 1.4.4, esp-nn 1.5.0
  tools/
    embed_models.py           generates model_data.cc/.h at configure time
    patch_tflm.py             relaxes FILL check + esp-nn path for dilated TCN convs
```

The `.tflite` files and `har6/results/scalers.json` are read by
`tools/embed_models.py` at configure time and emitted as C arrays into the
build directory. No model binaries are duplicated in git; the canonical
artifacts stay under `har6/results/runs/`.

## Build and flash

Use the ESP-IDF Python 3.12 environment first on `PATH`; otherwise the export
script picks up the system 3.11 interpreter and fails.

```powershell
$env:IDF_PATH = 'C:\esp\v6.1\esp-idf'
$env:IDF_TOOLS_PATH = 'C:\Users\<you>\.espressif'
$env:PATH = "C:\Users\<you>\.espressif\python_env\idf6.1_py3.12_env\Scripts;$env:PATH"
$env:PYTHONUTF8 = '1'
. $env:IDF_PATH\export.ps1
Set-Location har6\firmware

# From the repository root: build, flash, and optionally monitor.
# The script uses an independent build directory per chip target.
.\\har6\\firmware\\flash.ps1 -Target esp32s3 -Port COM8
.\\har6\\firmware\\flash.ps1 -Target esp32 -Port COM8

# Append -Monitor to stay in the serial monitor after flashing.
.\\har6\\firmware\\flash.ps1 -Target esp32s3 -Port COM8 -Monitor
```

Or run `idf.py` manually as below. Use a separate build directory for each
target; deleting `sdkconfig` between targets is necessary if reusing one.

```powershell
Set-Location har6\\firmware
idf.py -B build-esp32s3 set-target esp32s3
idf.py -B build-esp32s3 build
idf.py -B build-esp32s3 -p COM8 -b 460800 flash
idf.py -B build-esp32 set-target esp32
idf.py -B build-esp32 build
idf.py -B build-esp32 -p COM8 -b 460800 flash
```

### Optional experimental models

The canonical firmware embeds the ten checked-in seed-42 models. To embed
additional int8 artifacts, pass semicolon-separated `NAME=PATH` values to the
component CMake cache variable. Firmware inventory names should match the
host runner's `<model>_<variant>` names:

```powershell
# Example only: first train/export the candidate artifacts (see below).
$idfExtra = 'dws_cnn_residual_baseline=C:/path/to/residual/int8.tflite'
idf.py -B build-residual -D "HAR6_EXTRA_MODELS=$idfExtra" build
idf.py -B build-residual -p COM8 -b 460800 flash
```

To generate candidate artifacts in the repository's expected layout, run the
opt-in architecture names through the existing train/export pipeline (the
training command can be long):

```powershell
python -m har6.cli run --seeds 43 --variants baseline --models dws_cnn_residual,dws_cnn_linear_bottleneck
```

The resulting artifacts are under
`har6/results/runs/baseline/<model>/seed<seed>/int8.tflite`. Supply those
artifact paths as extra models, with unique firmware names such as
`dws_cnn_residual_baseline` and `dws_cnn_linear_bottleneck_baseline`. The
`har6.device` runner discovers completed candidate artifacts and can select
them with `--models dws_cnn_residual_baseline,dws_cnn_linear_bottleneck_baseline`.
Candidate builders are research implementations and are not equivalent to
previously reported experimental checkpoints until trained and measured.

## TFLM notes

* The CNN-GRU flatbuffer builds its GRU zeros tensor with a `FILL` whose
  `dims` input is computed at runtime (`SHAPE` / `STRIDED_SLICE` / `PACK`).
  TFLM's reference `FILL` rejects a non-constant `dims` tensor in `Prepare`
  even though the output shape is static and `FillEval` never reads `dims`.
  `tools/patch_tflm.py` relaxes that one check; `main/CMakeLists.txt` runs it
  on every configure, so the edit survives the component manager regenerating
  `managed_components/`.  Without it, `AllocateTensors()` fails for both
  CNN-GRU models.
* The dilated TCN exports real dilated `CONV_2D` ops, which esp-nn does not
  accelerate, so stock TFLM sends them to the scalar reference kernel (~1 s per
  128-sample window on the ESP32-S3).  `tools/patch_tflm.py` instead decomposes
  each dilated 1-D conv into its `dilation` interleaved phases: output sample
  `t` only reads input positions `t - p + i*r`, all of residue `t mod r`, so the
  conv is `r` dense unit-dilation convs on a height-`r` view.  The wrapper
  gathers the phases into esp-nn's scratch buffer, runs one accelerated conv,
  and scatters back.  The padding of a SAME dilated conv is exactly `r`, so the
  split is lossless; measured device logits are byte-identical to the reference
  path while the TCN drops from ~1005 ms to ~22 ms per window.
* `ms_dws_tcn` needs the same treatment one level down: its dilated convolutions
  are depthwise, and esp-nn has no dilated depthwise kernel either.
  `tools/patch_tflm.py` therefore applies the same phase decomposition to
  `DEPTHWISE_CONV_2D`, reserving the staging area directly behind esp-nn's own
  scratch so the arena grows by one buffer instead of two.  The patched path is
  only taken when `dilation_width_factor > 1` and the height dilation is 1, so
  every unit-dilation depthwise model keeps its original fast path; on-device
  agreement with the host int8 reference stays at 1.0000.
* The task watchdog is not started (`CONFIG_ESP_TASK_WDT_INIT=n`).  Even the
  slowest model is now ~22 ms per window, but the watchdog stays disabled so no
  background logging can perturb the invocation being timed.
* Liveness: the UART receive ring is 64 KiB (a 32-window chunk is 96 KiB, but it
  streams through the ring as the reader drains it), and every blocking read is
  bounded (10 s on the device, 180 s plus a bounded unexpected-line count on the
  host).  Before that, a single dropped byte left both ends waiting for ever
  with no error.  `INFO` also reports `rst=<esp_reset_reason()>`, so a silent
  panic cannot be mistaken for a slow run.

## Protocol

UART0 must be routed to its default pads explicitly: with
`CONFIG_ESP_CONSOLE_NONE` the IDF does not configure the console pins, so
`uart_set_pin(UART_NUM_0, U0TXD_GPIO_NUM, U0RXD_GPIO_NUM, ...)` is what makes
the protocol reach GPIO43/44. Without that call the application runs but talks
to unconnected pads and the host sees no `PONG`.

UART0 is owned by the firmware (`CONFIG_ESP_CONSOLE_NONE=y`), 8N1 at 921600.
Opening the port resets the chip, so the ROM/bootloader log arrives at 115200
and looks like noise to a 921600 reader; the host driver drains it before the
handshake.

| Direction | Message | Meaning |
|---|---|---|
| device → host | `READY <board> <n> <heap> rst=<reason>` | sent at boot and after each idle timeout |
| host → device | `PING` | liveness |
| device → host | `PONG <board>` | reply |
| host → device | `I` | request model inventory |
| device → host | `INFO … rst=<reason>`, `MODEL <i> <name> <bytes>` …, `ENDINFO` | inventory |
| host → device | `R <index> <windows> <chunk> <arena_kib>` | run one model |
| device → host | `SEND` | ready for raw float32 windows |
| host → device | `chunk` × 128 × 6 `float32` | raw test windows, little-endian |
| device → host | `CHK <fnv1a>` | checksum of the chunk just received |
| device → host | `RES <count>` + `int8[count*6]` logits + `uint32[count]` latency µs | chunk results |
| device → host | `NEXT` | chunk complete |
| device → host | `DONE <arena_used> <free_heap> <elapsed_ms> <processed>` | model complete |

Latency is `esp_timer` around `interpreter->Invoke()` only; it excludes UART
transfer, scaler application and host work. Arena size is
`interpreter->arena_used_bytes()` after `AllocateTensors()`.

The host driver verifies every chunk with FNV-1a and aborts on a mismatch, so a
completed run means all 2,947 windows arrived intact for every model.
