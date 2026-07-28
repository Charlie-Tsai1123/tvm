#include "litert_runtime.h"

#include <tvm/ffi/extra/module.h>
#include <tvm/ffi/function.h>
#include <tvm/ffi/reflection/registry.h>
#include <tvm/runtime/tensor.h>

#include "litert/c/litert_common.h"
#include "litert/c/litert_environment.h"
#include "litert/c/litert_model.h"
#include "litert/c/litert_options.h"
#include "litert/c/litert_compiled_model.h"
#include "litert/c/litert_tensor_buffer.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <cctype>
#include <iostream>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace tvm {
namespace runtime {
namespace contrib {

int64_t GetTensorNumElements(const tvm::runtime::Tensor& tensor) {
  int64_t n = 1;

  for (int i = 0; i < tensor->ndim; ++i) {
    n *= tensor->shape[i];
  }

  return n;
}

void CheckCPUFloat32Tensor(const tvm::runtime::Tensor& tensor, const std::string& name) {
  if (tensor->device.device_type != kDLCPU) {
    std::ostringstream os;
    os << "[LiteRTRuntime] " << name << " is not on CPU";
    throw std::runtime_error(os.str());
  }

  if (!(tensor->dtype.code == kDLFloat &&
        tensor->dtype.bits == 32 &&
        tensor->dtype.lanes == 1)) {
    std::ostringstream os;
    os << "[LiteRTRuntime] " << name << " is not float32";
    throw std::runtime_error(os.str());
  }
}

const float* GetConstFloatData(const tvm::runtime::Tensor& tensor) {
  const char* base = static_cast<const char*>(tensor->data);
  return reinterpret_cast<const float*>(base + tensor->byte_offset);
}

float* GetMutableFloatData(const tvm::runtime::Tensor& tensor) {
  char* base = static_cast<char*>(tensor->data);
  return reinterpret_cast<float*>(base + tensor->byte_offset);
}

void RunDebugReluAdd(ffi::PackedArgs args) {
  if (args.size() != 3) {
    std::ostringstream os;
    os << "[LiteRTRuntime] expected 3 args, got " << args.size();
    throw std::runtime_error(os.str());
  }

  tvm::runtime::Tensor x = args[0].cast<tvm::runtime::Tensor>();
  tvm::runtime::Tensor y = args[1].cast<tvm::runtime::Tensor>();
  tvm::runtime::Tensor out = args[2].cast<tvm::runtime::Tensor>();

  CheckCPUFloat32Tensor(x, "x");
  CheckCPUFloat32Tensor(y, "y");
  CheckCPUFloat32Tensor(out, "out");

  int64_t x_numel = GetTensorNumElements(x);
  int64_t y_numel = GetTensorNumElements(y);
  int64_t out_numel = GetTensorNumElements(out);

  if (x_numel != y_numel || x_numel != out_numel) {
    std::ostringstream os;
    os << "[LiteRTRuntime] tensor size mismatch: "
       << "x=" << x_numel
       << ", y=" << y_numel
       << ", out=" << out_numel;
    throw std::runtime_error(os.str());
  }

  const float* x_data = GetConstFloatData(x);
  const float* y_data = GetConstFloatData(y);
  float* out_data = GetMutableFloatData(out);

  for (int64_t i = 0; i < out_numel; ++i) {
    out_data[i] = std::max(x_data[i] + y_data[i], 0.0f);
  }

  std::cerr << "[LiteRTRuntime] debug relu(add) finished, numel="
            << out_numel << std::endl;
}

void CheckLiteRtStatus(LiteRtStatus status, const std::string& what) {
  if (status != kLiteRtStatusOk) {
    std::ostringstream os;
    os << "[LiteRTRuntime] " << what
       << " failed, LiteRtStatus=" << static_cast<int>(status);
    throw std::runtime_error(os.str());
  }
}

std::string NormalizeLiteRtAcceleratorName(const char* accelerator_name) {
  if (accelerator_name == nullptr) {
    return "";
  }

  std::string normalized(accelerator_name);
  normalized.erase(
      std::remove_if(
          normalized.begin(),
          normalized.end(),
          [](unsigned char ch) { return std::isspace(ch) != 0; }),
      normalized.end());

  std::transform(
      normalized.begin(),
      normalized.end(),
      normalized.begin(),
      [](unsigned char ch) {
        return static_cast<char>(std::tolower(ch));
      });

  return normalized;
}

std::string LiteRtAcceleratorSetToString(
    LiteRtHwAcceleratorSet hardware_accelerators) {
  if (hardware_accelerators == kLiteRtHwAcceleratorNone) {
    return "none";
  }

  std::vector<std::string> names;

  if ((hardware_accelerators & kLiteRtHwAcceleratorCpu) != 0) {
    names.push_back("cpu");
  }

  if ((hardware_accelerators & kLiteRtHwAcceleratorGpu) != 0) {
    names.push_back("gpu");
  }

  if ((hardware_accelerators & kLiteRtHwAcceleratorNpu) != 0) {
    names.push_back("npu");
  }


  if (names.empty()) {
    std::ostringstream os;
    os << "unknown(" << hardware_accelerators << ")";
    return os.str();
  }

  std::ostringstream os;
  for (size_t i = 0; i < names.size(); ++i) {
    if (i != 0) {
      os << "|";
    }
    os << names[i];
  }
  return os.str();
}

LiteRtHwAcceleratorSet GetRequestedLiteRtHardwareAcceleratorsFromEnv() {
  const char* accelerator_env = std::getenv("TVM_LITERT_ACCELERATOR");
  std::string accelerator = NormalizeLiteRtAcceleratorName(accelerator_env);

  if (accelerator.empty() || accelerator == "cpu") {
    std::cerr << "[LiteRTRuntime] requested accelerator: CPU"
              << (accelerator.empty() ? " default" : "")
              << std::endl;
    return kLiteRtHwAcceleratorCpu;
  }

  if (accelerator == "gpu") {
    std::cerr << "[LiteRTRuntime] requested accelerator: GPU"
              << std::endl;
    return kLiteRtHwAcceleratorGpu;
  }

  if (accelerator == "npu") {
    std::cerr << "[LiteRTRuntime] requested accelerator: NPU"
              << std::endl;
    return kLiteRtHwAcceleratorNpu;
  }

  if (accelerator == "none") {
    std::cerr << "[LiteRTRuntime] requested accelerator: NONE"
              << std::endl;
    return kLiteRtHwAcceleratorNone;
  }

  if (accelerator == "cpu,gpu" || accelerator == "gpu,cpu" ||
      accelerator == "cpu+gpu" || accelerator == "gpu+cpu") {
    std::cerr << "[LiteRTRuntime] requested accelerator: CPU|GPU"
              << std::endl;
    return kLiteRtHwAcceleratorCpu | kLiteRtHwAcceleratorGpu;
  }

  std::ostringstream os;
  os << "[LiteRTRuntime] unknown TVM_LITERT_ACCELERATOR='"
     << accelerator_env
     << "'. Supported values: cpu, gpu, npu, none, cpu,gpu";
  throw std::runtime_error(os.str());
}

void AppendUint64(std::string* out, uint64_t value) {
  for (int i = 0; i < 8; ++i) {
    out->push_back(static_cast<char>((value >> (i * 8)) & 0xff));
  }
}

uint64_t ReadUint64(
    const std::string& data,
    size_t* offset,
    const std::string& field_name) {
  if (*offset + 8 > data.size()) {
    std::ostringstream os;
    os << "[LiteRTRuntime] corrupted serialized LiteRT module: missing "
       << field_name;
    throw std::runtime_error(os.str());
  }

  uint64_t value = 0;
  for (int i = 0; i < 8; ++i) {
    value |= static_cast<uint64_t>(
                 static_cast<unsigned char>(data[*offset + i]))
             << (i * 8);
  }
  *offset += 8;
  return value;
}

std::string ReadStringField(
    const std::string& data,
    size_t* offset,
    const std::string& field_name) {
  uint64_t size = ReadUint64(data, offset, field_name + " size");

  if (*offset + size > data.size()) {
    std::ostringstream os;
    os << "[LiteRTRuntime] corrupted serialized LiteRT module: field "
       << field_name << " is truncated";
    throw std::runtime_error(os.str());
  }

  std::string field = data.substr(*offset, static_cast<size_t>(size));
  *offset += static_cast<size_t>(size);
  return field;
}

std::vector<uint8_t> ReadBytesField(
    const std::string& data,
    size_t* offset,
    const std::string& field_name) {
  uint64_t size = ReadUint64(data, offset, field_name + " size");

  if (*offset + size > data.size()) {
    std::ostringstream os;
    os << "[LiteRTRuntime] corrupted serialized LiteRT module: field "
       << field_name << " is truncated";
    throw std::runtime_error(os.str());
  }

  const uint8_t* begin =
      reinterpret_cast<const uint8_t*>(data.data() + *offset);
  std::vector<uint8_t> field(begin, begin + size);
  *offset += static_cast<size_t>(size);
  return field;
}

void AppendStringField(std::string* out, const std::string& field) {
  AppendUint64(out, static_cast<uint64_t>(field.size()));
  out->append(field);
}

void AppendBytesField(std::string* out, const std::vector<uint8_t>& field) {
  AppendUint64(out, static_cast<uint64_t>(field.size()));
  out->append(reinterpret_cast<const char*>(field.data()), field.size());
}

LiteRtSubgraph GetLiteRTMainSubgraph(LiteRtModel model) {
  LiteRtParamIndex main_subgraph_index = 0;
  CheckLiteRtStatus(
      LiteRtGetMainModelSubgraphIndex(model, &main_subgraph_index),
      "LiteRtGetMainModelSubgraphIndex");

  LiteRtSubgraph subgraph = nullptr;
  CheckLiteRtStatus(
      LiteRtGetModelSubgraph(model, main_subgraph_index, &subgraph),
      "LiteRtGetModelSubgraph");

  return subgraph;
}

LiteRtRankedTensorType GetLiteRTInputTensorType(
    LiteRtModel model,
    LiteRtParamIndex input_index) {
  LiteRtSubgraph subgraph = GetLiteRTMainSubgraph(model);

  LiteRtTensor tensor = nullptr;
  CheckLiteRtStatus(
      LiteRtGetSubgraphInput(subgraph, input_index, &tensor),
      "LiteRtGetSubgraphInput");

  LiteRtRankedTensorType tensor_type;
  CheckLiteRtStatus(
      LiteRtGetRankedTensorType(tensor, &tensor_type),
      "LiteRtGetRankedTensorType(input)");

  return tensor_type;
}

LiteRtRankedTensorType GetLiteRTOutputTensorType(
    LiteRtModel model,
    LiteRtParamIndex output_index) {
  LiteRtSubgraph subgraph = GetLiteRTMainSubgraph(model);

  LiteRtTensor tensor = nullptr;
  CheckLiteRtStatus(
      LiteRtGetSubgraphOutput(subgraph, output_index, &tensor),
      "LiteRtGetSubgraphOutput");

  LiteRtRankedTensorType tensor_type;
  CheckLiteRtStatus(
      LiteRtGetRankedTensorType(tensor, &tensor_type),
      "LiteRtGetRankedTensorType(output)");

  return tensor_type;
}

LiteRtTensorBuffer CreateLiteRTInputBufferFromTVMTensor(
    LiteRtEnvironment env,
    LiteRtCompiledModel compiled_model,
    LiteRtModel model,
    LiteRtParamIndex input_index,
    const tvm::runtime::Tensor& tvm_tensor) {
  CheckCPUFloat32Tensor(tvm_tensor, "LiteRT input");

  int64_t numel = GetTensorNumElements(tvm_tensor);
  const float* src_data = GetConstFloatData(tvm_tensor);

  LiteRtTensorBufferRequirements requirements = nullptr;
  CheckLiteRtStatus(
      LiteRtGetCompiledModelInputBufferRequirements(
          compiled_model,
          /*signature_index=*/0,
          input_index,
          &requirements),
      "LiteRtGetCompiledModelInputBufferRequirements");

  LiteRtRankedTensorType tensor_type =
      GetLiteRTInputTensorType(model, input_index);

  LiteRtTensorBuffer buffer = nullptr;
  CheckLiteRtStatus(
      LiteRtCreateManagedTensorBufferFromRequirements(
          env,
          &tensor_type,
          requirements,
          &buffer),
      "LiteRtCreateManagedTensorBufferFromRequirements(input)");

  size_t packed_size = 0;
  CheckLiteRtStatus(
      LiteRtGetTensorBufferPackedSize(buffer, &packed_size),
      "LiteRtGetTensorBufferPackedSize(input)");

  size_t required_size = static_cast<size_t>(numel) * sizeof(float);
  if (packed_size < required_size) {
    LiteRtDestroyTensorBuffer(buffer);

    std::ostringstream os;
    os << "[LiteRTRuntime] LiteRT input buffer too small: packed_size="
       << packed_size << ", required_size=" << required_size;
    throw std::runtime_error(os.str());
  }

  void* dst_ptr = nullptr;
  CheckLiteRtStatus(
      LiteRtLockTensorBuffer(
          buffer,
          &dst_ptr,
          kLiteRtTensorBufferLockModeWrite),
      "LiteRtLockTensorBuffer(input)");

  std::memcpy(dst_ptr, src_data, required_size);

  CheckLiteRtStatus(
      LiteRtUnlockTensorBuffer(buffer),
      "LiteRtUnlockTensorBuffer(input)");

  std::cerr << "[LiteRTRuntime] copied TVM input "
            << static_cast<int>(input_index)
            << " to LiteRT input buffer, numel="
            << numel << std::endl;

  return buffer;
}

LiteRtTensorBuffer CreateLiteRTOutputBuffer(
    LiteRtEnvironment env,
    LiteRtCompiledModel compiled_model,
    LiteRtModel model,
    LiteRtParamIndex output_index) {
  LiteRtTensorBufferRequirements requirements = nullptr;
  CheckLiteRtStatus(
      LiteRtGetCompiledModelOutputBufferRequirements(
          compiled_model,
          /*signature_index=*/0,
          output_index,
          &requirements),
      "LiteRtGetCompiledModelOutputBufferRequirements");

  LiteRtRankedTensorType tensor_type =
      GetLiteRTOutputTensorType(model, output_index);

  LiteRtTensorBuffer buffer = nullptr;
  CheckLiteRtStatus(
      LiteRtCreateManagedTensorBufferFromRequirements(
          env,
          &tensor_type,
          requirements,
          &buffer),
      "LiteRtCreateManagedTensorBufferFromRequirements(output)");

  return buffer;
}

void CopyLiteRTOutputBufferToTVMTensor(
    LiteRtTensorBuffer litert_buffer,
    const tvm::runtime::Tensor& tvm_output) {
  CheckCPUFloat32Tensor(tvm_output, "out");

  int64_t out_numel = GetTensorNumElements(tvm_output);
  size_t required_size = static_cast<size_t>(out_numel) * sizeof(float);

  size_t packed_size = 0;
  CheckLiteRtStatus(
      LiteRtGetTensorBufferPackedSize(litert_buffer, &packed_size),
      "LiteRtGetTensorBufferPackedSize(output)");

  if (packed_size < required_size) {
    std::ostringstream os;
    os << "[LiteRTRuntime] LiteRT output buffer too small: packed_size="
       << packed_size << ", required_size=" << required_size;
    throw std::runtime_error(os.str());
  }

  void* src_ptr = nullptr;
  CheckLiteRtStatus(
      LiteRtLockTensorBuffer(
          litert_buffer,
          &src_ptr,
          kLiteRtTensorBufferLockModeRead),
      "LiteRtLockTensorBuffer(output)");

  const float* litert_out_data = static_cast<const float*>(src_ptr);
  float* tvm_out_data = GetMutableFloatData(tvm_output);

  std::cerr << "[LiteRTRuntime] LiteRT output before copy: [";
  for (int64_t i = 0; i < out_numel; ++i) {
    if (i != 0) {
      std::cerr << ", ";
    }
    std::cerr << litert_out_data[i];
  }
  std::cerr << "]" << std::endl;

  std::memcpy(tvm_out_data, litert_out_data, required_size);

  CheckLiteRtStatus(
      LiteRtUnlockTensorBuffer(litert_buffer),
      "LiteRtUnlockTensorBuffer(output)");

  std::cerr << "[LiteRTRuntime] copied LiteRT output back to TVM output tensor, numel="
            << out_numel << std::endl;
}

class LiteRTRuntimeModuleNode final : public ffi::ModuleObj {
 public:
  LiteRTRuntimeModuleNode() = default;

  ~LiteRTRuntimeModuleNode() {
    std::lock_guard<std::mutex> lock(mutex_);
    CleanupCompiledModelUnlocked();
  }

  const char* kind() const final { return "litert"; }

  int GetPropertyMask() const final {
    return ffi::Module::kRunnable | ffi::Module::kBinarySerializable;
  }

  ffi::Bytes SaveToBytes() const final {
    std::string data;
    AppendStringField(&data, symbol_name_);
    AppendStringField(&data, tflite_path_);
    AppendBytesField(&data, tflite_bytes_);

    std::cerr << "[LiteRTRuntime] SaveToBytes"
              << ", symbol=" << symbol_name_
              << ", tflite_path=" << tflite_path_
              << ", tflite_bytes=" << tflite_bytes_.size()
              << " bytes"
              << std::endl;

    return ffi::Bytes(data);
  }

  ffi::Optional<ffi::Function> GetFunction(const ffi::String& name) final {
    std::string func_name = name.operator std::string();

    if (func_name == "get_symbol") {
      return ffi::Function(
          [symbol_name = symbol_name_](
              ffi::PackedArgs args,
              ffi::Any* rv) {
            std::cerr << "[LiteRTRuntime] get_symbol -> "
                      << symbol_name << std::endl;

            *rv = ffi::String(symbol_name);
          });
    }

    if (func_name != symbol_name_) {
      return ffi::Optional<ffi::Function>();
    }

    return ffi::Function(
        [this, func_name](
            ffi::PackedArgs args,
            ffi::Any* rv) {
          std::cerr << "[LiteRTRuntime] called function: "
                    << func_name << std::endl;

          std::cerr << "[LiteRTRuntime] embedded tflite bytes: "
                    << tflite_bytes_.size()
                    << " bytes, debug_path=" << tflite_path_
                    << std::endl;

          std::cerr << "[LiteRTRuntime] number of args: "
                    << args.size() << std::endl;

          // Run the generated .tflite model through LiteRT C API.
          // Because Relax uses call_dps_packed, TVM passes the output tensor
          // as the last argument.
          RunLiteRTCompiledModelFloat32(args);
        });
  }

  std::string symbol_name_;
  std::string tflite_path_;
  std::vector<uint8_t> tflite_bytes_;

 private:
  void InitCompiledModelOnceLocked() {
    if (initialized_) {
      std::cerr << "[LiteRTRuntime] reuse cached LiteRT compiled model"
                << ", symbol=" << symbol_name_ << std::endl;
      return;
    }

    std::cerr << "[LiteRTRuntime] initialize cached LiteRT compiled model"
              << ", symbol=" << symbol_name_
              << ", tflite_bytes=" << tflite_bytes_.size()
              << " bytes"
              << ", debug_path=" << tflite_path_
              << std::endl;

    if (tflite_bytes_.empty()) {
      throw std::runtime_error(
          "[LiteRTRuntime] empty embedded TFLite FlatBuffer bytes");
    }

    try {
      CheckLiteRtStatus(
          LiteRtCreateEnvironment(
              /*num_options=*/0,
              /*options=*/nullptr,
              &environment_),
          "LiteRtCreateEnvironment");

      CheckLiteRtStatus(
          LiteRtCreateModelFromBuffer(
              environment_,
              tflite_bytes_.data(),
              tflite_bytes_.size(),
              &model_),
          "LiteRtCreateModelFromBuffer");

      CheckLiteRtStatus(
          LiteRtCreateOptions(&options_),
          "LiteRtCreateOptions");

      LiteRtHwAcceleratorSet requested_hardware_accelerators =
          GetRequestedLiteRtHardwareAcceleratorsFromEnv();

      CheckLiteRtStatus(
          LiteRtSetOptionsHardwareAccelerators(
              options_,
              requested_hardware_accelerators),
          "LiteRtSetOptionsHardwareAccelerators(" +
              LiteRtAcceleratorSetToString(requested_hardware_accelerators) +
              ")");

      LiteRtHwAcceleratorSet effective_hardware_accelerators =
          kLiteRtHwAcceleratorNone;
      CheckLiteRtStatus(
          LiteRtGetOptionsHardwareAccelerators(
              options_,
              &effective_hardware_accelerators),
          "LiteRtGetOptionsHardwareAccelerators");

      std::cerr << "[LiteRTRuntime] effective accelerator option: "
                << LiteRtAcceleratorSetToString(
                       effective_hardware_accelerators)
                << std::endl;

      CheckLiteRtStatus(
          LiteRtCreateCompiledModel(
              environment_,
              model_,
              options_,
              &compiled_model_),
          "LiteRtCreateCompiledModel");

      bool fully_accelerated = false;
      LiteRtStatus fully_accelerated_status =
          LiteRtCompiledModelIsFullyAccelerated(
              compiled_model_,
              &fully_accelerated);

      if (fully_accelerated_status == kLiteRtStatusOk) {
        std::cerr << "[LiteRTRuntime] fully_accelerated="
                  << (fully_accelerated ? "true" : "false")
                  << std::endl;
      } else {
        std::cerr << "[LiteRTRuntime] fully_accelerated query failed"
                  << ", LiteRtStatus="
                  << static_cast<int>(fully_accelerated_status)
                  << std::endl;
      }
    } catch (...) {
      CleanupCompiledModelUnlocked();
      throw;
    }

    initialized_ = true;

    std::cerr << "[LiteRTRuntime] cached LiteRT compiled model ready"
              << ", symbol=" << symbol_name_ << std::endl;
  }

  void CleanupCompiledModelUnlocked() {
    if (compiled_model_ != nullptr) {
      LiteRtDestroyCompiledModel(compiled_model_);
      compiled_model_ = nullptr;
    }

    if (options_ != nullptr) {
      LiteRtDestroyOptions(options_);
      options_ = nullptr;
    }

    if (model_ != nullptr) {
      LiteRtDestroyModel(model_);
      model_ = nullptr;
    }

    if (environment_ != nullptr) {
      LiteRtDestroyEnvironment(environment_);
      environment_ = nullptr;
    }

    initialized_ = false;
  }

  void RunLiteRTCompiledModelFloat32(ffi::PackedArgs args) {
    if (args.size() < 2) {
      std::ostringstream os;
      os << "[LiteRTRuntime] LiteRT runtime expects at least 2 args: "
         << "input(s), output, got " << args.size();
      throw std::runtime_error(os.str());
    }

    const int num_inputs = static_cast<int>(args.size()) - 1;
    const int num_outputs = 1;

    std::vector<tvm::runtime::Tensor> input_tensors;
    input_tensors.reserve(num_inputs);

    for (int i = 0; i < num_inputs; ++i) {
      tvm::runtime::Tensor input = args[i].cast<tvm::runtime::Tensor>();

      std::ostringstream name;
      name << "input_" << i;
      CheckCPUFloat32Tensor(input, name.str());

      input_tensors.push_back(input);
    }

    tvm::runtime::Tensor out = args[args.size() - 1].cast<tvm::runtime::Tensor>();
    CheckCPUFloat32Tensor(out, "out");

    std::cerr << "[LiteRTRuntime] invoking cached LiteRT runtime"
              << ", tflite_bytes=" << tflite_bytes_.size()
              << " bytes"
              << ", num_inputs=" << num_inputs
              << ", num_outputs=" << num_outputs
              << std::endl;

    for (int i = 0; i < num_inputs; ++i) {
      std::cerr << "[LiteRTRuntime] TVM input " << i
                << " numel=" << GetTensorNumElements(input_tensors[i])
                << std::endl;
    }

    std::cerr << "[LiteRTRuntime] TVM output numel="
              << GetTensorNumElements(out)
              << std::endl;

    std::lock_guard<std::mutex> lock(mutex_);

    InitCompiledModelOnceLocked();

    std::vector<LiteRtTensorBuffer> input_buffers(
        static_cast<size_t>(num_inputs), nullptr);
    std::vector<LiteRtTensorBuffer> output_buffers(
        static_cast<size_t>(num_outputs), nullptr);

    auto cleanup_buffers = [&]() {
      for (LiteRtTensorBuffer buffer : output_buffers) {
        if (buffer != nullptr) {
          LiteRtDestroyTensorBuffer(buffer);
        }
      }

      for (LiteRtTensorBuffer buffer : input_buffers) {
        if (buffer != nullptr) {
          LiteRtDestroyTensorBuffer(buffer);
        }
      }
    };

    try {
      for (int i = 0; i < num_inputs; ++i) {
        input_buffers[static_cast<size_t>(i)] =
            CreateLiteRTInputBufferFromTVMTensor(
                environment_,
                compiled_model_,
                model_,
                static_cast<LiteRtParamIndex>(i),
                input_tensors[static_cast<size_t>(i)]);

        std::cerr << "[LiteRTRuntime] created LiteRT input buffer "
                  << i << std::endl;
      }

      output_buffers[0] = CreateLiteRTOutputBuffer(
          environment_,
          compiled_model_,
          model_,
          /*output_index=*/0);

      std::cerr << "[LiteRTRuntime] created LiteRT output buffer 0"
                << std::endl;

      CheckLiteRtStatus(
          LiteRtRunCompiledModel(
              compiled_model_,
              /*signature_index=*/0,
              static_cast<LiteRtParamIndex>(num_inputs),
              input_buffers.data(),
              static_cast<LiteRtParamIndex>(num_outputs),
              output_buffers.data()),
          "LiteRtRunCompiledModel");

      CopyLiteRTOutputBufferToTVMTensor(output_buffers[0], out);
    } catch (...) {
      cleanup_buffers();
      throw;
    }

    cleanup_buffers();

    std::cerr << "[LiteRTRuntime] cached LiteRT invocation finished"
              << std::endl;
  }

  mutable std::mutex mutex_;
  bool initialized_{false};

  LiteRtEnvironment environment_{nullptr};
  LiteRtModel model_{nullptr};
  LiteRtOptions options_{nullptr};
  LiteRtCompiledModel compiled_model_{nullptr};
};

ffi::Module LiteRTRuntimeModuleLoadFromBytes(const ffi::Bytes& bytes) {
  std::string data = bytes.operator std::string();
  size_t offset = 0;

  std::string symbol_name = ReadStringField(data, &offset, "symbol_name");
  std::string tflite_path = ReadStringField(data, &offset, "tflite_path");
  std::vector<uint8_t> tflite_bytes =
      ReadBytesField(data, &offset, "tflite_bytes");

  std::cerr << "[LiteRTRuntime] LoadFromBytes"
            << ", symbol=" << symbol_name
            << ", tflite_path=" << tflite_path
            << ", tflite_bytes=" << tflite_bytes.size()
            << " bytes"
            << std::endl;

  auto runtime_node = ffi::make_object<LiteRTRuntimeModuleNode>();
  runtime_node->symbol_name_ = symbol_name;
  runtime_node->tflite_path_ = tflite_path;
  runtime_node->tflite_bytes_ = std::move(tflite_bytes);

  return ffi::Module(runtime_node);
}

ffi::Module CreateLiteRTRuntimeModule(
    std::string symbol_name,
    std::string tflite_path,
    std::vector<uint8_t> tflite_bytes) {
  auto runtime_node = ffi::make_object<LiteRTRuntimeModuleNode>();
  runtime_node->symbol_name_ = std::move(symbol_name);
  runtime_node->tflite_path_ = std::move(tflite_path);
  runtime_node->tflite_bytes_ = std::move(tflite_bytes);

  return ffi::Module(runtime_node);
}


TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = tvm::ffi::reflection;

  refl::GlobalDef()
      .def("ffi.Module.load_from_bytes.litert", LiteRTRuntimeModuleLoadFromBytes);
}

}  // namespace contrib
}  // namespace runtime
}  // namespace tvm