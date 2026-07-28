#include <dlfcn.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include <dlpack/dlpack.h>

#include <tvm/ffi/container/shape.h>
#include <tvm/ffi/extra/module.h>
#include <tvm/ffi/function.h>
#include <tvm/runtime/tensor.h>

namespace {

void PrintVector(const char* name, const std::vector<float>& values) {
  std::printf("%s = [", name);
  for (size_t i = 0; i < values.size(); ++i) {
    std::printf("%s%g", i == 0 ? "" : ", ", values[i]);
  }
  std::printf("]\n");
}

bool AlmostEqual(float a, float b, float eps = 1e-4f) {
  return std::fabs(a - b) < eps;
}

bool CheckOutput(const std::string& model_path,
                 const std::vector<float>& output) {
  const bool is_relu_only =
      model_path.find("relu_only") != std::string::npos;

  if (is_relu_only) {
    if (output.size() != 4) {
      std::printf("FAIL: relu_only expected output size 4, got %zu\n",
                  output.size());
      return false;
    }

    const bool pass =
        AlmostEqual(output[0], 1.0f) &&
        AlmostEqual(output[1], 0.0f) &&
        AlmostEqual(output[2], 3.0f) &&
        AlmostEqual(output[3], 0.0f);

    if (!pass) {
      std::printf("FAIL: expected [1, 0, 3, 0]\n");
    }

    return pass;
  }

  // Default case: two-layer MLP.
  if (output.size() != 2) {
    std::printf("FAIL: two_layer_mlp expected output size 2, got %zu\n",
                output.size());
    return false;
  }

  const bool pass =
      AlmostEqual(output[0], 97.0f) &&
      AlmostEqual(output[1], 92.0f);

  if (!pass) {
    std::printf("FAIL: expected [97, 92]\n");
  }

  return pass;
}

}  // namespace

int main(int argc, char** argv) {
  using tvm::Device;
  using tvm::ffi::Module;
  using tvm::runtime::Tensor;

  const char* model_path_cstr =
      argc >= 2 ? argv[1] : "./two_layer_mlp_litert_android.so";

  const std::string model_path(model_path_cstr);

  const bool is_relu_only =
      model_path.find("relu_only") != std::string::npos;

  std::printf("========== TVM Android Runner ==========\n");
  std::printf("model_path = %s\n", model_path.c_str());

  const char* libs[] = {
      "./libc++_shared.so",
      "./libLiteRt.so",
      "./libtvm_ffi.so",
      "./libtvm_runtime.so",
      model_path.c_str(),
  };

  for (const char* lib : libs) {
    void* handle = dlopen(lib, RTLD_NOW | RTLD_GLOBAL);
    if (!handle) {
      std::printf("FAIL dlopen %s: %s\n", lib, dlerror());
      return 1;
    }
    std::printf("OK dlopen %s\n", lib);
  }

  std::printf("========== Load VM executable DSO ==========\n");

  Module dso_mod = Module::LoadFromFile(model_path);

  auto vm_load_executable = dso_mod->GetFunction("vm_load_executable");
  if (!vm_load_executable.has_value()) {
    std::printf("FAIL: vm_load_executable not found\n");
    return 1;
  }

  Module vm = (*vm_load_executable)().cast<Module>();

  auto vm_initialization = vm->GetFunction("vm_initialization");
  auto set_input = vm->GetFunction("set_input");
  auto invoke_stateful = vm->GetFunction("invoke_stateful");
  auto get_output = vm->GetFunction("get_output");

  if (!vm_initialization.has_value()) {
    std::printf("FAIL: vm_initialization not found\n");
    return 1;
  }
  if (!set_input.has_value()) {
    std::printf("FAIL: set_input not found\n");
    return 1;
  }
  if (!invoke_stateful.has_value()) {
    std::printf("FAIL: invoke_stateful not found\n");
    return 1;
  }
  if (!get_output.has_value()) {
    std::printf("FAIL: get_output not found\n");
    return 1;
  }

  std::printf("========== Initialize VM ==========\n");

  // Same as Python VM initialization:
  // device_type = kDLCPU, device_id = 0, allocator_type = 2.
  (*vm_initialization)(
      static_cast<int>(kDLCPU),
      0,
      2
  );

  std::printf("========== Create input tensor ==========\n");

  DLDataType f32;
  f32.code = kDLFloat;
  f32.bits = 32;
  f32.lanes = 1;

  Device cpu_dev;
  cpu_dev.device_type = kDLCPU;
  cpu_dev.device_id = 0;

  std::vector<float> input;
  std::vector<int64_t> input_shape;
  size_t output_size = 0;

  if (is_relu_only) {
    // For relu_only_litert_android.so:
    // main(x: R.Tensor((1, 4), dtype="float32"))
    input_shape = {1, 4};
    input = {1.0f, -2.0f, 3.0f, -4.0f};
    output_size = 4;
  } else {
    // Default for two_layer_mlp_litert_android.so:
    // main(x: R.Tensor((1, 3), dtype="float32"))
    input_shape = {1, 3};
    input = {1.0f, 2.0f, -1.0f};
    output_size = 2;
  }

  Tensor x = Tensor::Empty(
      tvm::ffi::Shape(input_shape),
      f32,
      cpu_dev
  );

  x.CopyFromBytes(input.data(), input.size() * sizeof(float));

  PrintVector("input", input);

  std::printf("========== Run main ==========\n");

  (*set_input)(std::string("main"), x);
  (*invoke_stateful)(std::string("main"));

  Tensor y = (*get_output)(std::string("main")).cast<Tensor>();

  std::vector<float> output(output_size, 0.0f);
  y.CopyToBytes(output.data(), output.size() * sizeof(float));

  std::printf("========== Result ==========\n");
  PrintVector("output", output);

  const bool pass = CheckOutput(model_path, output);

  if (!pass) {
    return 1;
  }

  std::printf("PASS: Android TVM -> LiteRT VM execution succeeded.\n");
  return 0;
}
