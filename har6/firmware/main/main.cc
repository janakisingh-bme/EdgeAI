// HAR6 device benchmark firmware.
//
// The host streams raw test windows over UART0.  The device applies the frozen
// training scaler, quantizes the signal and the 12-value statistics branch,
// runs the int8 model, and streams back the six output logits plus three
// per-window timings: scaler + signal quantization, statistics computation +
// quantization, and the model invocation itself.  Accuracy is therefore
// measured from device predictions, not copied from the host.

#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <new>

#include "driver/uart.h"
#include "esp_chip_info.h"
#include "esp_heap_caps.h"
#include "esp_idf_version.h"
#include "esp_system.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "soc/uart_pins.h"

#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/micro/schema/schema_generated.h"

#include "model_data.h"

namespace {

#ifndef HAR6_BAUD
#define HAR6_BAUD 921600
#endif

constexpr uart_port_t kUart = UART_NUM_0;
constexpr int kBaud = HAR6_BAUD;
constexpr int kWindowSamples = 128;
constexpr int kChannels = 6;
constexpr int kWindowFloats = kWindowSamples * kChannels;
constexpr int kMaxChunk = 64;

// 22 distinct operators across the ten models; leave headroom.
tflite::MicroMutableOpResolver<32> g_resolver;

bool register_ops() {
  return g_resolver.AddAdd() == kTfLiteOk &&
         g_resolver.AddConcatenation() == kTfLiteOk &&
         g_resolver.AddConv2D() == kTfLiteOk &&
         g_resolver.AddDepthwiseConv2D() == kTfLiteOk &&
         g_resolver.AddExpandDims() == kTfLiteOk &&
         g_resolver.AddFill() == kTfLiteOk &&
         g_resolver.AddFullyConnected() == kTfLiteOk &&
         g_resolver.AddLogistic() == kTfLiteOk &&
         g_resolver.AddMaxPool2D() == kTfLiteOk &&
         g_resolver.AddMean() == kTfLiteOk &&
         g_resolver.AddMul() == kTfLiteOk &&
         g_resolver.AddPack() == kTfLiteOk &&
         g_resolver.AddReduceMax() == kTfLiteOk &&
         g_resolver.AddReshape() == kTfLiteOk &&
         g_resolver.AddShape() == kTfLiteOk &&
         g_resolver.AddSoftmax() == kTfLiteOk &&
         g_resolver.AddSplit() == kTfLiteOk &&
         g_resolver.AddStridedSlice() == kTfLiteOk &&
         g_resolver.AddSub() == kTfLiteOk &&
         g_resolver.AddTanh() == kTfLiteOk &&
         g_resolver.AddTranspose() == kTfLiteOk &&
         g_resolver.AddUnpack() == kTfLiteOk;
}

const char* board_name() {
  esp_chip_info_t info;
  esp_chip_info(&info);
  switch (info.model) {
    case CHIP_ESP32S3:
      return "esp32s3";
    case CHIP_ESP32:
      return "esp32";
    case CHIP_ESP32S2:
      return "esp32s2";
    case CHIP_ESP32C3:
      return "esp32c3";
    default:
      return "unknown";
  }
}

void uart_init() {
  uart_config_t config = {};
  config.baud_rate = kBaud;
  config.data_bits = UART_DATA_8_BITS;
  config.parity = UART_PARITY_DISABLE;
  config.stop_bits = UART_STOP_BITS_1;
  config.flow_ctrl = UART_HW_FLOWCTRL_DISABLE;
  config.source_clk = UART_SCLK_DEFAULT;
  // RX ring covers a whole maximum-size chunk (64 windows x 128 x 6 floats =
  // 48 KiB), so a host that writes a chunk in one go cannot overrun it.
  ESP_ERROR_CHECK(uart_driver_install(kUart, 64 * 1024, 8192, 0, nullptr, 0));
  ESP_ERROR_CHECK(uart_param_config(kUart, &config));
  // With CONFIG_ESP_CONSOLE_NONE the IDF never routes UART0 to its default
  // pads, so the protocol must do it explicitly or the app talks to nothing.
  ESP_ERROR_CHECK(uart_set_pin(kUart, U0TXD_GPIO_NUM, U0RXD_GPIO_NUM,
                               UART_PIN_NO_CHANGE, UART_PIN_NO_CHANGE));
}

void write_bytes(const void* data, size_t length) {
  const auto* p = static_cast<const uint8_t*>(data);
  while (length > 0) {
    int written = uart_write_bytes(kUart, p, length);
    if (written <= 0) {
      return;
    }
    p += written;
    length -= static_cast<size_t>(written);
  }
}

void sendf(const char* fmt, ...) {
  char buffer[192];
  va_list args;
  va_start(args, fmt);
  int n = vsnprintf(buffer, sizeof(buffer), fmt, args);
  va_end(args);
  if (n > 0) {
    write_bytes(buffer, static_cast<size_t>(n) < sizeof(buffer)
                            ? static_cast<size_t>(n)
                            : sizeof(buffer) - 1);
  }
}

int read_line(char* out, int capacity, int timeout_ms) {
  int length = 0;
  while (length < capacity - 1) {
    uint8_t c = 0;
    int got = uart_read_bytes(kUart, &c, 1, pdMS_TO_TICKS(timeout_ms));
    if (got <= 0) {
      out[length] = '\0';
      return -1;
    }
    if (c == '\n') {
      out[length] = '\0';
      return length;
    }
    if (c != '\r') {
      out[length++] = static_cast<char>(c);
    }
  }
  out[capacity - 1] = '\0';
  return length;
}

bool read_exact(void* destination, size_t length) {
  // uart_read_bytes already loops until it has the full requested length or
  // its inactivity timeout expires; any shorter return means the link dropped
  // bytes.  Scale the timeout with the wire time of the transfer, plus two
  // seconds of slack, instead of waiting a fixed five seconds per failed
  // chunk: a corrupt serial link can then be retried or reset quickly.
  uint32_t timeout_ms =
      static_cast<uint32_t>((length * 10u * 1000u) / static_cast<uint32_t>(kBaud)) +
      2000u;
  int got = uart_read_bytes(kUart, destination, static_cast<uint32_t>(length),
                            pdMS_TO_TICKS(timeout_ms));
  return got == static_cast<int>(length);
}

uint32_t fnv1a(const uint8_t* data, size_t length) {
  uint32_t hash = 2166136261u;
  for (size_t i = 0; i < length; ++i) {
    hash ^= data[i];
    hash *= 16777619u;
  }
  return hash;
}

int8_t quantize(float value, float scale, int zero_point) {
  long q = lrintf(value / scale) + zero_point;
  if (q < -128) {
    q = -128;
  } else if (q > 127) {
    q = 127;
  }
  return static_cast<int8_t>(q);
}

int find_input(tflite::MicroInterpreter* interpreter, int width) {
  for (size_t i = 0; i < interpreter->inputs_size(); ++i) {
    const TfLiteTensor* tensor = interpreter->input(i);
    if (tensor->dims->size == (width == 12 ? 2 : 3) &&
        tensor->dims->data[tensor->dims->size - 1] == width) {
      return static_cast<int>(i);
    }
  }
  return -1;
}

struct ModelResult {
  int arena_used = 0;
  int64_t elapsed_ms = 0;
  uint32_t checksum_failures = 0;
};

bool run_model(int index, int windows, int chunk, int arena_kib,
               ModelResult* result) {
  if (index < 0 || index >= kNumModels) {
    sendf("ERR model_index\n");
    return false;
  }
  if (windows <= 0 || windows > 20000 || chunk <= 0 || chunk > kMaxChunk ||
      chunk > windows || arena_kib < 32 || arena_kib > 512) {
    sendf("ERR arguments\n");
    return false;
  }
  const ModelBlob& blob = kModelBlobs[index];
  const tflite::Model* model = tflite::GetModel(blob.data);
  if (model == nullptr || model->version() != TFLITE_SCHEMA_VERSION) {
    sendf("ERR model_schema\n");
    return false;
  }

  uint8_t* arena = static_cast<uint8_t*>(heap_caps_aligned_alloc(
      16, static_cast<size_t>(arena_kib) * 1024,
      MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT));
  if (arena == nullptr) {
    sendf("ERR arena_alloc %u\n",
          static_cast<unsigned>(heap_caps_get_free_size(MALLOC_CAP_INTERNAL)));
    return false;
  }
  float* raw = static_cast<float*>(heap_caps_malloc(
      static_cast<size_t>(chunk) * kWindowFloats * sizeof(float),
      MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT));
  if (raw == nullptr) {
    heap_caps_free(arena);
    sendf("ERR buffer_alloc\n");
    return false;
  }

  auto* interpreter = new (std::nothrow)
      tflite::MicroInterpreter(model, g_resolver, arena,
                               static_cast<size_t>(arena_kib) * 1024);
  if (interpreter == nullptr) {
    heap_caps_free(raw);
    heap_caps_free(arena);
    sendf("ERR interpreter_alloc\n");
    return false;
  }
  if (interpreter->AllocateTensors() != kTfLiteOk) {
    delete interpreter;
    heap_caps_free(raw);
    heap_caps_free(arena);
    sendf("ERR allocate_tensors arena=%d\n", arena_kib);
    return false;
  }

  const int signal_index = find_input(interpreter, kChannels);
  const int stats_index = find_input(interpreter, 12);
  const bool has_stats = stats_index >= 0;
  if (signal_index < 0 || (has_stats && interpreter->inputs_size() != 2)) {
    delete interpreter;
    heap_caps_free(raw);
    heap_caps_free(arena);
    sendf("ERR inputs\n");
    return false;
  }

  TfLiteTensor* signal = interpreter->input(signal_index);
  TfLiteTensor* stats = has_stats ? interpreter->input(stats_index) : nullptr;
  if (signal->type != kTfLiteInt8 || signal->bytes != kWindowFloats ||
      (has_stats && (stats->type != kTfLiteInt8 || stats->bytes != 12))) {
    delete interpreter;
    heap_caps_free(raw);
    heap_caps_free(arena);
    sendf("ERR tensor_layout\n");
    return false;
  }

  result->arena_used = static_cast<int>(interpreter->arena_used_bytes());

  int8_t logits[kMaxChunk * 6];
  uint32_t signal_us[kMaxChunk];
  uint32_t stats_us[kMaxChunk];
  uint32_t latency[kMaxChunk];
  int64_t start_us = esp_timer_get_time();
  int processed = 0;
  bool ok = true;
  int short_read_retries = 0;
  int checksum_retries = 0;

  while (processed < windows) {
    int count = windows - processed;
    if (count > chunk) {
      count = chunk;
    }
    size_t bytes = static_cast<size_t>(count) * kWindowFloats * sizeof(float);
    // Each chunk starts with the little-endian FNV-1a digest the host expects
    // for the payload.  Checking it on the device lets a corrupted chunk be
    // NAKed and resent without restarting the whole model; the host still
    // rechecks the returned digest as a second guard.
    uint32_t expected_checksum = 0;
    if (!read_exact(&expected_checksum, sizeof(expected_checksum)) ||
        !read_exact(raw, bytes)) {
      // Discard the partial chunk before telling the host so the start of the
      // retransmission cannot be flushed away.  The host resends the same
      // chunk on NAK; only a persistent link failure ends the model.
      uart_flush_input(kUart);
      if (++short_read_retries > 10) {
        sendf("ERR short_read\n");
        ok = false;
        break;
      }
      sendf("NAK short_read %d\n", short_read_retries);
      continue;
    }
    short_read_retries = 0;
    uint32_t checksum = fnv1a(reinterpret_cast<const uint8_t*>(raw), bytes);
    if (checksum != expected_checksum) {
      uart_flush_input(kUart);
      if (++checksum_retries > 10) {
        sendf("ERR checksum_mismatch\n");
        ok = false;
        break;
      }
      sendf("NAK checksum %d\n", checksum_retries);
      continue;
    }
    checksum_retries = 0;
    sendf("CHK %08x\n", static_cast<unsigned>(checksum));

    for (int w = 0; w < count; ++w) {
      const float* window = raw + static_cast<size_t>(w) * kWindowFloats;

      // Scaler application + signal quantization only.
      int64_t signal_start = esp_timer_get_time();
      int8_t* signal_data = signal->data.int8;
      for (int i = 0; i < kWindowFloats; ++i) {
        int channel = i % kChannels;
        float scaled = (window[i] - kSignalMean[channel]) /
                       kSignalScale[channel];
        signal_data[i] = quantize(scaled, signal->params.scale,
                                  signal->params.zero_point);
      }
      int64_t signal_end = esp_timer_get_time();
      signal_us[w] = static_cast<uint32_t>(signal_end - signal_start);

      // Statistics computation + stats quantization only.  Models without a
      // statistics input report exactly zero instead of a timer overhead.
      int64_t stats_start = esp_timer_get_time();
      if (has_stats) {
        int8_t* stats_data = stats->data.int8;
        for (int channel = 0; channel < kChannels; ++channel) {
          float sum = 0.0f;
          for (int t = 0; t < kWindowSamples; ++t) {
            sum += window[t * kChannels + channel];
          }
          float mean = sum / kWindowSamples;
          float variance = 0.0f;
          for (int t = 0; t < kWindowSamples; ++t) {
            float delta = window[t * kChannels + channel] - mean;
            variance += delta * delta;
          }
          float stddev = sqrtf(variance / kWindowSamples);
          float z_mean =
              (mean - kStatsMean[channel]) / kStatsScale[channel];
          float z_std = (stddev - kStatsMean[kChannels + channel]) /
                        kStatsScale[kChannels + channel];
          stats_data[channel] =
              quantize(z_mean, stats->params.scale, stats->params.zero_point);
          stats_data[kChannels + channel] =
              quantize(z_std, stats->params.scale, stats->params.zero_point);
        }
      }
      int64_t stats_end = esp_timer_get_time();
      stats_us[w] = has_stats ? static_cast<uint32_t>(stats_end - stats_start)
                              : 0u;

      int64_t t0 = esp_timer_get_time();
      TfLiteStatus status = interpreter->Invoke();
      int64_t t1 = esp_timer_get_time();
      if (status != kTfLiteOk) {
        sendf("ERR invoke %d\n", static_cast<int>(status));
        ok = false;
        break;
      }
      uint32_t us = static_cast<uint32_t>(t1 - t0);
      latency[w] = us;
      const int8_t* output = interpreter->output(0)->data.int8;
      for (int c = 0; c < 6; ++c) {
        logits[w * 6 + c] = output[c];
      }
    }
    if (!ok) {
      break;
    }

    sendf("RES %d\n", count);
    write_bytes(logits, static_cast<size_t>(count) * 6);
    write_bytes(signal_us, static_cast<size_t>(count) * sizeof(uint32_t));
    write_bytes(stats_us, static_cast<size_t>(count) * sizeof(uint32_t));
    write_bytes(latency, static_cast<size_t>(count) * sizeof(uint32_t));
    sendf("NEXT\n");
    processed += count;
  }

  int64_t elapsed_us = esp_timer_get_time() - start_us;
  result->elapsed_ms = elapsed_us / 1000;

  delete interpreter;
  heap_caps_free(raw);
  heap_caps_free(arena);

  if (ok) {
    sendf("DONE %d %d %lld %u\n", result->arena_used,
          static_cast<int>(heap_caps_get_free_size(MALLOC_CAP_INTERNAL)),
          static_cast<long long>(result->elapsed_ms),
          static_cast<unsigned>(processed));
  }
  return ok;
}

void send_info() {
  sendf("INFO %s idf=%s models=%d heap=%u psram=%u rst=%d seed=%d\n",
        board_name(), esp_get_idf_version(), kNumModels,
        static_cast<unsigned>(heap_caps_get_free_size(MALLOC_CAP_INTERNAL)),
        static_cast<unsigned>(heap_caps_get_free_size(MALLOC_CAP_SPIRAM)),
        static_cast<int>(esp_reset_reason()), kModelSeed);
  for (int i = 0; i < kNumModels; ++i) {
    sendf("MODEL %d %s %u\n", i, kModelBlobs[i].name, kModelBlobs[i].length);
  }
  sendf("ENDINFO\n");
}

}  // namespace

// TFLM reports allocation/op failures through DebugLog(), which defaults to
// stderr.  With the console disabled that output is lost, so route it to the
// same UART as the protocol and prefix it to keep it distinguishable.
extern "C" void __wrap_DebugLog(const char* format, va_list args) {
  char buffer[256];
  int n = vsnprintf(buffer, sizeof(buffer), format, args);
  if (n > 0) {
    const size_t length = static_cast<size_t>(n) < sizeof(buffer)
                              ? static_cast<size_t>(n)
                              : sizeof(buffer) - 1;
    write_bytes("TFLM ", 5);
    write_bytes(buffer, length);
  }
}

extern "C" void app_main(void) {
  uart_init();
  bool ops_ok = register_ops();

  while (true) {
    sendf("READY %s %d %u rst=%d\n", board_name(), kNumModels,
          static_cast<unsigned>(heap_caps_get_free_size(MALLOC_CAP_INTERNAL)),
          static_cast<int>(esp_reset_reason()));

    char line[160];
    int length = read_line(line, sizeof(line), 1500);
    if (length <= 0) {
      continue;
    }
    if (std::strcmp(line, "PING") == 0) {
      sendf("PONG %s\n", board_name());
    } else if (std::strcmp(line, "I") == 0) {
      send_info();
    } else if (std::strcmp(line, "OPS") == 0) {
      sendf("OPS %s\n", ops_ok ? "ok" : "register_failed");
    } else if (line[0] == 'R' && line[1] == ' ') {
      int index = -1;
      int windows = 0;
      int chunk = 0;
      int arena_kib = 0;
      if (std::sscanf(line, "R %d %d %d %d", &index, &windows, &chunk,
                      &arena_kib) != 4) {
        sendf("ERR usage R <index> <windows> <chunk> <arena_kib>\n");
        continue;
      }
      sendf("SEND\n");
      ModelResult result;
      if (!run_model(index, windows, chunk, arena_kib, &result)) {
        sendf("FAILED\n");
      }
    } else {
      sendf("ERR unknown_command\n");
    }
  }
}
