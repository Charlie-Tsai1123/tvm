#include <dlfcn.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>

#include <dlpack/dlpack.h>

#include <tvm/ffi/extra/module.h>
#include <tvm/ffi/function.h>
#include <tvm/ffi/container/shape.h>
#include <tvm/runtime/tensor.h>

int main() {
  using tvm::ffi::Function;
  using tvm::ffi::Module;
  using tvm::Device;
  using tvm::runtime::Tensor;

  const char* model_path = "./two_layer_mlp_litert_android.so";

  std::printf("========== TVM Android Runner ==========\n");

  const char* libs[] = {
      "./libc++_shared.so",
      "./libLiteRt.so",
      "./libtvm_ffi.so",
      "./libtvm_runtime.so",
      model_path,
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

  Tensor x = Tensor::Empty(
      tvm::ffi::Shape({1, 3}),
      f32,
      cpu_dev
  );

  float input[3] = {1.0f, 2.0f, -1.0f};
  x.CopyFromBytes(input, sizeof(input));

  std::printf("input = [%g, %g, %g]\n", input[0], input[1], input[2]);

  std::printf("========== Run main ==========\n");

  (*set_input)(std::string("main"), x);
  (*invoke_stateful)(std::string("main"));

  Tensor y = (*get_output)(std::string("main")).cast<Tensor>();

  float output[2] = {0.0f, 0.0f};
  y.CopyToBytes(output, sizeof(output));

  std::printf("========== Result ==========\n");
  std::printf("output = [%g, %g]\n", output[0], output[1]);

  const bool pass =
      std::fabs(output[0] - 97.0f) < 1e-4f &&
      std::fabs(output[1] - 92.0f) < 1e-4f;

  if (!pass) {
    std::printf("FAIL: expected [97, 92]\n");
    return 1;
  }

  std::printf("PASS: Android TVM -> LiteRT VM execution succeeded.\n");
  return 0;
}
