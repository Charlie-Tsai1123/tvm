
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

#include <litert/c/litert_common.h>
#include <litert/c/litert_environment.h>
#include <litert/c/litert_model.h>
#include <litert/c/litert_options.h>
#include <litert/c/litert_compiled_model.h>

namespace {

std::vector<unsigned char> ReadFile(const char* path) {
  std::ifstream ifs(path, std::ios::binary);
  if (!ifs) {
    std::printf("FAIL: cannot open model file: %s\n", path);
    std::exit(1);
  }

  ifs.seekg(0, std::ios::end);
  const std::streamsize size = ifs.tellg();
  ifs.seekg(0, std::ios::beg);

  if (size <= 0) {
    std::printf("FAIL: empty model file: %s\n", path);
    std::exit(1);
  }

  std::vector<unsigned char> data(static_cast<size_t>(size));
  if (!ifs.read(reinterpret_cast<char*>(data.data()), size)) {
    std::printf("FAIL: failed to read model file: %s\n", path);
    std::exit(1);
  }

  return data;
}

void CheckLiteRtStatus(LiteRtStatus status, const char* where) {
  std::printf("%s -> LiteRtStatus=%d\n", where, static_cast<int>(status));
  if (status != kLiteRtStatusOk) {
    std::printf("FAIL at %s\n", where);
    std::exit(1);
  }
}

LiteRtHwAcceleratorSet ParseAccelerator() {
  const char* env = std::getenv("LITERT_STANDALONE_ACCELERATOR");

  if (env == nullptr) {
    std::printf("LITERT_STANDALONE_ACCELERATOR not set, default cpu\n");
    return kLiteRtHwAcceleratorCpu;
  }

  std::string accel(env);

  if (accel == "gpu" || accel == "GPU") {
    std::printf("requested accelerator: GPU\n");
    return kLiteRtHwAcceleratorGpu;
  }

  if (accel == "cpu,gpu" || accel == "gpu,cpu") {
    std::printf("requested accelerator: CPU|GPU\n");
    return kLiteRtHwAcceleratorCpu | kLiteRtHwAcceleratorGpu;
  }

  if (accel == "npu" || accel == "NPU") {
    std::printf("requested accelerator: NPU\n");
    return kLiteRtHwAcceleratorNpu;
  }

  std::printf("requested accelerator: CPU\n");
  return kLiteRtHwAcceleratorCpu;
}

}  // namespace

int main(int argc, char** argv) {
  const char* model_path =
      argc >= 2 ? argv[1] : "./relu_only_litert.tflite";

  std::printf("========== LiteRT Standalone CreateModel Test ==========\n");
  std::printf("model_path = %s\n", model_path);

  std::vector<unsigned char> model_bytes = ReadFile(model_path);
  std::printf("model size = %zu bytes\n", model_bytes.size());

  LiteRtHwAcceleratorSet hw = ParseAccelerator();
  const bool wants_gpu = (hw & kLiteRtHwAcceleratorGpu) != 0;

  LiteRtEnvironment environment = nullptr;
  LiteRtModel model = nullptr;
  LiteRtOptions options = nullptr;
  LiteRtCompiledModel compiled_model = nullptr;

  std::printf("========== LiteRtCreateEnvironment ==========\n");
  CheckLiteRtStatus(
      LiteRtCreateEnvironment(
          /*num_options=*/0,
          /*options=*/nullptr,
          &environment),
      "LiteRtCreateEnvironment");

  std::printf("environment = %p\n", static_cast<void*>(environment));

  if (wants_gpu) {
    std::printf("========== LiteRtGpuEnvironmentCreate ==========\n");
    LiteRtStatus gpu_env_status = LiteRtGpuEnvironmentCreate(environment, 0, nullptr);
    std::printf("LiteRtGpuEnvironmentCreate -> LiteRtStatus=%d\n",
                static_cast<int>(gpu_env_status));
    if (gpu_env_status != kLiteRtStatusOk) {
      std::printf("FAIL: LiteRtGpuEnvironmentCreate failed\n");
      return 1;
    }
  }

  std::printf("========== LiteRtCreateModelFromBuffer ==========\n");
  CheckLiteRtStatus(
      LiteRtCreateModelFromBuffer(
          environment,
          model_bytes.data(),
          model_bytes.size(),
          &model),
      "LiteRtCreateModelFromBuffer");

  std::printf("model = %p\n", static_cast<void*>(model));

  std::printf("========== LiteRtCreateOptions ==========\n");
  CheckLiteRtStatus(
      LiteRtCreateOptions(&options),
      "LiteRtCreateOptions");

  std::printf("options = %p\n", static_cast<void*>(options));

  std::printf("========== LiteRtSetOptionsHardwareAccelerators ==========\n");
  CheckLiteRtStatus(
      LiteRtSetOptionsHardwareAccelerators(options, hw),
      "LiteRtSetOptionsHardwareAccelerators");

  std::printf("========== LiteRtCreateCompiledModel ==========\n");
  std::printf("About to call LiteRtCreateCompiledModel...\n");

  LiteRtStatus compile_status =
      LiteRtCreateCompiledModel(
          environment,
          model,
          options,
          &compiled_model);

  std::printf("LiteRtCreateCompiledModel returned LiteRtStatus=%d\n",
              static_cast<int>(compile_status));

  if (compile_status != kLiteRtStatusOk) {
    std::printf("FAIL: LiteRtCreateCompiledModel failed\n");
    return 1;
  }

  std::printf("compiled_model = %p\n", static_cast<void*>(compiled_model));

  bool fully_accelerated = false;
  LiteRtStatus full_status =
      LiteRtCompiledModelIsFullyAccelerated(
          compiled_model,
          &fully_accelerated);

  std::printf("LiteRtCompiledModelIsFullyAccelerated status=%d, value=%s\n",
              static_cast<int>(full_status),
              fully_accelerated ? "true" : "false");

  std::printf("PASS: standalone LiteRT compiled model created successfully.\n");
  return 0;
}
