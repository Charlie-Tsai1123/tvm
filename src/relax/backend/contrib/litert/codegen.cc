#include <tvm/ffi/extra/module.h>
#include <tvm/ffi/function.h>
#include <tvm/ffi/reflection/registry.h>
#include <tvm/relax/expr.h>

#include <iostream>

namespace tvm {
namespace relax {
namespace contrib {

ffi::Array<ffi::Module> LiteRTCompiler(
    ffi::Array<Function> functions,
    ffi::Map<ffi::String, ffi::Any> options,
    ffi::Map<Constant, ffi::String> constant_names) {
  std::cerr << "[LiteRTCompiler] called" << std::endl;
  std::cerr << "[LiteRTCompiler] number of functions: " << functions.size() << std::endl;

  for (size_t i = 0; i < functions.size(); ++i) {
    std::cerr << "[LiteRTCompiler] function index: " << i << std::endl;
  }

  ffi::Array<ffi::Module> compiled_functions;
  return compiled_functions;
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = tvm::ffi::reflection;
  refl::GlobalDef().def("relax.ext.litert", LiteRTCompiler);
}

}  // namespace contrib
}  // namespace relax
}  // namespace tvm