#include <cmath>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

#include "litert/c/litert_common.h"
#include "litert/c/litert_environment.h"
#include "litert/c/litert_model.h"
#include "litert/c/litert_options.h"
#include "litert/c/litert_compiled_model.h"
#include "litert/c/litert_tensor_buffer.h"

static void Check(LiteRtStatus status, const char* what) {
  if (status != kLiteRtStatusOk) {
    std::cerr << "[FAIL] " << what << ": "
              << LiteRtGetStatusString(status)
              << " (" << static_cast<int>(status) << ")"
              << std::endl;
    std::exit(1);
  }
}

static LiteRtRankedTensorType GetInputTensorType(
    LiteRtModel model,
    LiteRtParamIndex input_index) {
  LiteRtParamIndex num_sigs = 0;
  LiteRtStatus sig_status = LiteRtGetNumModelSignatures(model, &num_sigs);

  LiteRtTensor tensor = nullptr;

  if (sig_status == kLiteRtStatusOk && num_sigs > 0) {
    LiteRtSignature sig = nullptr;
    Check(LiteRtGetModelSignature(model, 0, &sig),
          "LiteRtGetModelSignature");

    Check(LiteRtGetSignatureInputTensorByIndex(sig, input_index, &tensor),
          "LiteRtGetSignatureInputTensorByIndex");
  } else {
    LiteRtParamIndex main_subgraph_index = 0;
    Check(LiteRtGetMainModelSubgraphIndex(model, &main_subgraph_index),
          "LiteRtGetMainModelSubgraphIndex");

    LiteRtSubgraph subgraph = nullptr;
    Check(LiteRtGetModelSubgraph(model, main_subgraph_index, &subgraph),
          "LiteRtGetModelSubgraph");

    Check(LiteRtGetSubgraphInput(subgraph, input_index, &tensor),
          "LiteRtGetSubgraphInput");
  }

  LiteRtRankedTensorType tensor_type;
  Check(LiteRtGetRankedTensorType(tensor, &tensor_type),
        "LiteRtGetRankedTensorType(input)");

  return tensor_type;
}

static LiteRtRankedTensorType GetOutputTensorType(
    LiteRtModel model,
    LiteRtParamIndex output_index) {
  LiteRtParamIndex num_sigs = 0;
  LiteRtStatus sig_status = LiteRtGetNumModelSignatures(model, &num_sigs);

  LiteRtTensor tensor = nullptr;

  if (sig_status == kLiteRtStatusOk && num_sigs > 0) {
    LiteRtSignature sig = nullptr;
    Check(LiteRtGetModelSignature(model, 0, &sig),
          "LiteRtGetModelSignature");

    Check(LiteRtGetSignatureOutputTensorByIndex(sig, output_index, &tensor),
          "LiteRtGetSignatureOutputTensorByIndex");
  } else {
    LiteRtParamIndex main_subgraph_index = 0;
    Check(LiteRtGetMainModelSubgraphIndex(model, &main_subgraph_index),
          "LiteRtGetMainModelSubgraphIndex");

    LiteRtSubgraph subgraph = nullptr;
    Check(LiteRtGetModelSubgraph(model, main_subgraph_index, &subgraph),
          "LiteRtGetModelSubgraph");

    Check(LiteRtGetSubgraphOutput(subgraph, output_index, &tensor),
          "LiteRtGetSubgraphOutput");
  }

  LiteRtRankedTensorType tensor_type;
  Check(LiteRtGetRankedTensorType(tensor, &tensor_type),
        "LiteRtGetRankedTensorType(output)");

  return tensor_type;
}

static LiteRtTensorBuffer CreateInputBuffer(
    LiteRtEnvironment env,
    LiteRtCompiledModel compiled_model,
    LiteRtModel model,
    LiteRtParamIndex input_index,
    const float* data,
    size_t num_floats) {
  LiteRtTensorBufferRequirements req = nullptr;
  Check(LiteRtGetCompiledModelInputBufferRequirements(
            compiled_model,
            /*signature_index=*/0,
            input_index,
            &req),
        "LiteRtGetCompiledModelInputBufferRequirements");

  LiteRtRankedTensorType type = GetInputTensorType(model, input_index);

  LiteRtTensorBuffer buffer = nullptr;
  Check(LiteRtCreateManagedTensorBufferFromRequirements(
            env,
            &type,
            req,
            &buffer),
        "LiteRtCreateManagedTensorBufferFromRequirements(input)");

  size_t packed_size = 0;
  Check(LiteRtGetTensorBufferPackedSize(buffer, &packed_size),
        "LiteRtGetTensorBufferPackedSize(input)");

  if (packed_size < num_floats * sizeof(float)) {
    std::cerr << "[FAIL] input buffer too small: packed_size="
              << packed_size << std::endl;
    std::exit(1);
  }

  void* host_ptr = nullptr;
  Check(LiteRtLockTensorBuffer(
            buffer,
            &host_ptr,
            kLiteRtTensorBufferLockModeWrite),
        "LiteRtLockTensorBuffer(input)");

  std::memcpy(host_ptr, data, num_floats * sizeof(float));

  Check(LiteRtUnlockTensorBuffer(buffer),
        "LiteRtUnlockTensorBuffer(input)");

  return buffer;
}

static LiteRtTensorBuffer CreateOutputBuffer(
    LiteRtEnvironment env,
    LiteRtCompiledModel compiled_model,
    LiteRtModel model,
    LiteRtParamIndex output_index) {
  LiteRtTensorBufferRequirements req = nullptr;
  Check(LiteRtGetCompiledModelOutputBufferRequirements(
            compiled_model,
            /*signature_index=*/0,
            output_index,
            &req),
        "LiteRtGetCompiledModelOutputBufferRequirements");

  LiteRtRankedTensorType type = GetOutputTensorType(model, output_index);

  LiteRtTensorBuffer buffer = nullptr;
  Check(LiteRtCreateManagedTensorBufferFromRequirements(
            env,
            &type,
            req,
            &buffer),
        "LiteRtCreateManagedTensorBufferFromRequirements(output)");

  return buffer;
}

int main(int argc, char** argv) {
  std::string model_path = "/tmp/tvm_litert_debug_model_0.tflite";
  if (argc >= 2) {
    model_path = argv[1];
  }

  std::cout << "[LiteRT standalone] model path: "
            << model_path << std::endl;

  LiteRtEnvironment env = nullptr;
  Check(LiteRtCreateEnvironment(
            /*num_options=*/0,
            /*options=*/nullptr,
            &env),
        "LiteRtCreateEnvironment");

  LiteRtModel model = nullptr;
  Check(LiteRtCreateModelFromFile(
            env,
            model_path.c_str(),
            &model),
        "LiteRtCreateModelFromFile");

  LiteRtOptions options = nullptr;
  Check(LiteRtCreateOptions(&options),
        "LiteRtCreateOptions");

  Check(LiteRtSetOptionsHardwareAccelerators(
            options,
            kLiteRtHwAcceleratorCpu),
        "LiteRtSetOptionsHardwareAccelerators(CPU)");

  LiteRtCompiledModel compiled_model = nullptr;
  Check(LiteRtCreateCompiledModel(
            env,
            model,
            options,
            &compiled_model),
        "LiteRtCreateCompiledModel");

  float x[4] = {1.0f, 20.0f, -3.0f, 4.0f};
  float y[4] = {10.0f, -2.0f, -5.0f, -6.0f};
  float expected[4] = {11.0f, 18.0f, 0.0f, 0.0f};

  LiteRtTensorBuffer input_buffers[2];
  input_buffers[0] = CreateInputBuffer(
      env, compiled_model, model, /*input_index=*/0, x, 4);
  input_buffers[1] = CreateInputBuffer(
      env, compiled_model, model, /*input_index=*/1, y, 4);

  LiteRtTensorBuffer output_buffers[1];
  output_buffers[0] = CreateOutputBuffer(
      env, compiled_model, model, /*output_index=*/0);

  Check(LiteRtRunCompiledModel(
            compiled_model,
            /*signature_index=*/0,
            /*num_input_buffers=*/2,
            input_buffers,
            /*num_output_buffers=*/1,
            output_buffers),
        "LiteRtRunCompiledModel");

  void* out_ptr = nullptr;
  Check(LiteRtLockTensorBuffer(
            output_buffers[0],
            &out_ptr,
            kLiteRtTensorBufferLockModeRead),
        "LiteRtLockTensorBuffer(output)");

  float* out = static_cast<float*>(out_ptr);

  std::cout << "[LiteRT standalone] output: [";
  bool pass = true;
  for (int i = 0; i < 4; ++i) {
    if (i) std::cout << ", ";
    std::cout << out[i];

    if (std::fabs(out[i] - expected[i]) > 1e-5f) {
      pass = false;
    }
  }
  std::cout << "]" << std::endl;

  Check(LiteRtUnlockTensorBuffer(output_buffers[0]),
        "LiteRtUnlockTensorBuffer(output)");

  std::cout << "[LiteRT standalone] expected: [";
  for (int i = 0; i < 4; ++i) {
    if (i) std::cout << ", ";
    std::cout << expected[i];
  }
  std::cout << "]" << std::endl;

  std::cout << (pass ? "[LiteRT standalone] PASS"
                     : "[LiteRT standalone] FAIL")
            << std::endl;

  LiteRtDestroyTensorBuffer(output_buffers[0]);
  LiteRtDestroyTensorBuffer(input_buffers[1]);
  LiteRtDestroyTensorBuffer(input_buffers[0]);

  LiteRtDestroyCompiledModel(compiled_model);
  LiteRtDestroyOptions(options);
  LiteRtDestroyModel(model);
  LiteRtDestroyEnvironment(env);

  return pass ? 0 : 1;
}