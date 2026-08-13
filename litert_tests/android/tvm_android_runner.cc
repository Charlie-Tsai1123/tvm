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

bool CheckVector(const std::vector<float>& output,
                 const std::vector<float>& expected,
                 const char* test_name,
                 float eps = 1e-4f) {
  if (output.size() != expected.size()) {
    std::printf("FAIL: %s expected output size %zu, got %zu\n",
                test_name,
                expected.size(),
                output.size());
    return false;
  }

  for (size_t i = 0; i < output.size(); ++i) {
    if (!AlmostEqual(output[i], expected[i], eps)) {
      std::printf("FAIL: %s mismatch at index %zu: expected %g, got %g\n",
                  test_name,
                  i,
                  expected[i],
                  output[i]);
      PrintVector("expected", expected);
      return false;
    }
  }

  return true;
}

bool CheckOutput(const std::string& model_path,
                 const std::vector<float>& output) {
  if (model_path.find("relu_only") != std::string::npos) {
    return CheckVector(output, {1.0f, 0.0f, 3.0f, 0.0f}, "relu_only");
  }

  if (model_path.find("conv2d_only") != std::string::npos ||
      model_path.find("conv2d_relu") != std::string::npos ||
      model_path.find("conv2d_bias_relu") != std::string::npos) {
    // For the planned conv2d MVP test:
    // input  = 1..16 with shape [1,4,4,1]
    // filter = all ones with shape [1,3,3,1] in TFLite OHWI layout
    // output = 3x3 window sums with shape [1,2,2,1]
    return CheckVector(output, {54.0f, 63.0f, 90.0f, 99.0f}, "conv2d");
  }

  if (model_path.find("max_pool2d") != std::string::npos) {
    // For the planned max_pool2d MVP test:
    // input shape [1,4,4,1], pool_size=2, strides=2, VALID.
    return CheckVector(output, {6.0f, 8.0f, 14.0f, 16.0f}, "max_pool2d");
  }

  if (model_path.find("avg_pool2d") != std::string::npos) {
    // For the planned avg_pool2d MVP test:
    // input shape [1,4,4,1], pool_size=2, strides=2, VALID.
    return CheckVector(output, {3.5f, 5.5f, 11.5f, 13.5f}, "avg_pool2d");
  }

  if (model_path.find("reshape") != std::string::npos ||
      model_path.find("flatten") != std::string::npos ||
      model_path.find("squeeze") != std::string::npos ||
      model_path.find("expand_dims") != std::string::npos) {
    return CheckVector(output, {1.0f, 2.0f, 3.0f, 4.0f}, "reshape_like");
  }

  if (model_path.find("permute_dims") != std::string::npos ||
      model_path.find("transpose") != std::string::npos) {
    // Planned MVP transpose test uses input shape [2,3]:
    // [[1,2,3],[4,5,6]] -> [[1,4],[2,5],[3,6]]
    return CheckVector(output, {1.0f, 4.0f, 2.0f, 5.0f, 3.0f, 6.0f}, "transpose");
  }

  if (model_path.find("softmax") != std::string::npos) {
    // softmax([1,2,3,4])
    return CheckVector(output,
                       {0.032058604f, 0.08714432f, 0.23688282f, 0.64391426f},
                       "softmax",
                       1e-3f);
  }

  if (model_path.find("sigmoid") != std::string::npos) {
    // sigmoid([-2,-1,0,1])
    return CheckVector(output,
                       {0.11920292f, 0.26894143f, 0.5f, 0.7310586f},
                       "sigmoid",
                       1e-3f);
  }

  if (model_path.find("elemwise") != std::string::npos ||
      model_path.find("sub_div") != std::string::npos) {
    // Planned elemwise test can be adjusted later.
    // Keep this as a basic placeholder for x = [8, 4, 2, 1].
    return CheckVector(output, {8.0f, 4.0f, 2.0f, 1.0f}, "elemwise");
  }

  // Default case: two-layer MLP.
  return CheckVector(output, {97.0f, 92.0f}, "two_layer_mlp");
}

void ConfigureInputAndOutput(const std::string& model_path,
                             std::vector<int64_t>* input_shape,
                             std::vector<float>* input,
                             size_t* output_size) {
  if (model_path.find("relu_only") != std::string::npos) {
    *input_shape = {1, 4};
    *input = {1.0f, -2.0f, 3.0f, -4.0f};
    *output_size = 4;
    return;
  }

  if (model_path.find("conv2d_only") != std::string::npos ||
      model_path.find("conv2d_relu") != std::string::npos ||
      model_path.find("conv2d_bias_relu") != std::string::npos ||
      model_path.find("max_pool2d") != std::string::npos ||
      model_path.find("avg_pool2d") != std::string::npos) {
    *input_shape = {1, 4, 4, 1};
    *input = {
        1.0f,  2.0f,  3.0f,  4.0f,
        5.0f,  6.0f,  7.0f,  8.0f,
        9.0f, 10.0f, 11.0f, 12.0f,
       13.0f, 14.0f, 15.0f, 16.0f,
    };
    *output_size = 4;
    return;
  }

  if (model_path.find("reshape") != std::string::npos ||
      model_path.find("flatten") != std::string::npos ||
      model_path.find("squeeze") != std::string::npos ||
      model_path.find("expand_dims") != std::string::npos ||
      model_path.find("softmax") != std::string::npos) {
    *input_shape = {1, 4};
    *input = {1.0f, 2.0f, 3.0f, 4.0f};
    *output_size = 4;
    return;
  }

  if (model_path.find("permute_dims") != std::string::npos ||
      model_path.find("transpose") != std::string::npos) {
    *input_shape = {2, 3};
    *input = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
    *output_size = 6;
    return;
  }

  if (model_path.find("sigmoid") != std::string::npos) {
    *input_shape = {1, 4};
    *input = {-2.0f, -1.0f, 0.0f, 1.0f};
    *output_size = 4;
    return;
  }

  if (model_path.find("elemwise") != std::string::npos ||
      model_path.find("sub_div") != std::string::npos) {
    *input_shape = {1, 4};
    *input = {8.0f, 4.0f, 2.0f, 1.0f};
    *output_size = 4;
    return;
  }

  // Default for two_layer_mlp_litert_android.so:
  // main(x: R.Tensor((1, 3), dtype="float32"))
  *input_shape = {1, 3};
  *input = {1.0f, 2.0f, -1.0f};
  *output_size = 2;
}

}  // namespace

int main(int argc, char** argv) {
  using tvm::Device;
  using tvm::ffi::Module;
  using tvm::runtime::Tensor;

  const char* model_path_cstr =
      argc >= 2 ? argv[1] : "./two_layer_mlp_litert_android.so";

  const std::string model_path(model_path_cstr);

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

  ConfigureInputAndOutput(model_path, &input_shape, &input, &output_size);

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
