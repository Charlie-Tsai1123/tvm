#pragma once

#include <tvm/ffi/extra/module.h>

#include <cstdint>
#include <string>
#include <vector>

#if defined(_WIN32)
#define TVM_LITERT_RUNTIME_EXPORT __declspec(dllexport)
#else
#define TVM_LITERT_RUNTIME_EXPORT __attribute__((visibility("default")))
#endif

namespace tvm {
namespace runtime {
namespace contrib {

TVM_LITERT_RUNTIME_EXPORT ffi::Module CreateLiteRTRuntimeModule(
    std::string symbol_name,
    std::string tflite_path,
    std::vector<uint8_t> tflite_bytes);

}  // namespace contrib
}  // namespace runtime
}  // namespace tvm
