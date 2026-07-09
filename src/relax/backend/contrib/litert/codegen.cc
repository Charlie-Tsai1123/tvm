#include <tvm/ffi/extra/module.h>
#include <tvm/ffi/function.h>
#include <tvm/ffi/reflection/registry.h>
#include <tvm/relax/analysis.h>
#include <tvm/relax/expr.h>
#include <tvm/relax/expr_functor.h>
#include <tvm/relax/type.h>
#include <tvm/runtime/tensor.h>

#include "litert/c/litert_common.h"
#include "litert/c/litert_environment.h"
#include "litert/c/litert_model.h"
#include "litert/c/litert_options.h"
#include "litert/c/litert_compiled_model.h"
#include "litert/c/litert_tensor_buffer.h"

#include "schema_generated.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace tvm {
namespace relax {
namespace contrib {

struct LiteRTTensorInfo {
  int id;
  std::string name;
  std::string shape;
  std::string dtype;
  int buffer_index;
};

struct LiteRTBufferInfo {
  std::vector<uint8_t> data;
};

struct LiteRTTensorMeta {
  std::string shape;
  std::string dtype;
};

struct LiteRTOperatorCodeInfo {
  int id;
  std::string tflite_builtin_name;
};

struct LiteRTOperatorInfo {
  std::string composite_name;
  std::string tflite_builtin_name;
  int operator_code_index;
  std::vector<int> input_tensors;
  std::vector<int> output_tensors;
};

std::string MapCompositeToTFLiteBuiltin(const std::string& composite_name) {
  if (composite_name == "litert.add" ||
    composite_name == "litert.add_const_rhs" ||
    composite_name == "litert.add_const_lhs") {
    return "ADD";
  }

  if (composite_name == "litert.mul" ||
      composite_name == "litert.mul_const_rhs" ||
      composite_name == "litert.mul_const_lhs") {
    return "MUL";
  }

  if (composite_name == "litert.matmul" ||
      composite_name == "litert.matmul_const_rhs" ||
      composite_name == "litert.matmul_const_lhs") {
    return "BATCH_MATMUL";
  }

  if (composite_name == "litert.relu") {
    return "RELU";
  }

  return "UNSUPPORTED";
}

std::string DLDataTypeToTFLiteType(const DLDataType& dtype) {
  if (dtype.code == kDLFloat && dtype.bits == 32 && dtype.lanes == 1) {
    return "FLOAT32";
  }

  if (dtype.code == kDLFloat && dtype.bits == 16 && dtype.lanes == 1) {
    return "FLOAT16";
  }

  if (dtype.code == kDLInt && dtype.bits == 32 && dtype.lanes == 1) {
    return "INT32";
  }

  if (dtype.code == kDLInt && dtype.bits == 64 && dtype.lanes == 1) {
    return "INT64";
  }

  if (dtype.code == kDLInt && dtype.bits == 8 && dtype.lanes == 1) {
    return "INT8";
  }

  if (dtype.code == kDLUInt && dtype.bits == 8 && dtype.lanes == 1) {
    return "UINT8";
  }

  if (dtype.code == kDLBool && dtype.lanes == 1) {
    return "BOOL";
  }

  std::ostringstream os;
  os << "UNSUPPORTED_DTYPE"
     << "(code=" << static_cast<int>(dtype.code)
     << ", bits=" << static_cast<int>(dtype.bits)
     << ", lanes=" << static_cast<int>(dtype.lanes)
     << ")";

  return os.str();
}

std::string NormalizePrimExprString(const std::string& s) {
  if (s.rfind("T.int64(", 0) == 0 && !s.empty() && s.back() == ')') {
    return s.substr(8, s.size() - 9);
  }

  if (s.rfind("T.int32(", 0) == 0 && !s.empty() && s.back() == ')') {
    return s.substr(8, s.size() - 9);
  }

  return s;
}

std::string PrimExprToTFLiteDimString(const PrimExpr& expr) {
  std::ostringstream os;
  os << expr;
  return NormalizePrimExprString(os.str());
}

std::string ShapeToStringFromExpr(const Expr& shape_expr) {
  if (const auto* shape_node = shape_expr.as<ShapeExprNode>()) {
    std::ostringstream os;
    os << "[";

    for (size_t i = 0; i < shape_node->values.size(); ++i) {
      if (i != 0) {
        os << ", ";
      }

      os << PrimExprToTFLiteDimString(shape_node->values[i]);
    }

    os << "]";
    return os.str();
  }

  if (const auto* var_node = shape_expr.as<VarNode>()) {
    Var var = GetRef<Var>(var_node);

    std::ostringstream os;
    os << "shape_var(" << var->name_hint() << ")";
    return os.str();
  }

  return "unknown_shape_expr";
}

LiteRTTensorMeta GetTensorMetaFromExpr(const Expr& expr) {
  LiteRTTensorMeta meta;
  meta.shape = "?";
  meta.dtype = "UNKNOWN";

  if (!expr->ty.defined()) {
    return meta;
  }

  Type ty = expr->ty;

  const auto* tensor_ty = ty.as<TensorTypeNode>();
  if (tensor_ty == nullptr) {
    return meta;
  }

  if (tensor_ty->dtype.defined()) {
    meta.dtype = DLDataTypeToTFLiteType(tensor_ty->dtype.value()->dtype);
  }

  if (tensor_ty->shape.defined()) {
    meta.shape = ShapeToStringFromExpr(tensor_ty->shape.value());
  }

  return meta;
}

std::string ShapeToStringFromRuntimeTensor(const runtime::Tensor& tensor) {
  std::ostringstream os;
  os << "[";

  for (int i = 0; i < tensor->ndim; ++i) {
    if (i != 0) {
      os << ", ";
    }
    os << tensor->shape[i];
  }

  os << "]";
  return os.str();
}

LiteRTTensorMeta GetTensorMetaFromRuntimeTensor(
    const runtime::Tensor& tensor) {
  LiteRTTensorMeta meta;
  meta.shape = ShapeToStringFromRuntimeTensor(tensor);
  meta.dtype = DLDataTypeToTFLiteType(tensor->dtype);
  return meta;
}

int64_t GetRuntimeTensorNumElements(const runtime::Tensor& tensor) {
  int64_t n = 1;

  for (int i = 0; i < tensor->ndim; ++i) {
    n *= tensor->shape[i];
  }

  return n;
}

size_t GetDLDataTypeSizeBytes(const DLDataType& dtype) {
  if (dtype.bits % 8 != 0) {
    std::ostringstream os;
    os << "[LiteRTCompiler] unsupported dtype bit width: "
       << static_cast<int>(dtype.bits);
    throw std::runtime_error(os.str());
  }

  return static_cast<size_t>(dtype.bits / 8) *
         static_cast<size_t>(dtype.lanes);
}

size_t GetRuntimeTensorNumBytes(const runtime::Tensor& tensor) {
  return static_cast<size_t>(GetRuntimeTensorNumElements(tensor)) *
         GetDLDataTypeSizeBytes(tensor->dtype);
}

std::vector<uint8_t> CopyRuntimeTensorBytes(
    const runtime::Tensor& tensor) {
  if (tensor->device.device_type != kDLCPU) {
    throw std::runtime_error(
        "[LiteRTCompiler] constant tensor must be on CPU");
  }

  size_t num_bytes = GetRuntimeTensorNumBytes(tensor);
  const char* base = static_cast<const char*>(tensor->data);
  const uint8_t* src =
      reinterpret_cast<const uint8_t*>(base + tensor->byte_offset);

  return std::vector<uint8_t>(src, src + num_bytes);
}

std::vector<int32_t> ParseStaticShapeString(const std::string& shape) {
  std::vector<int32_t> result;

  if (shape.size() < 2 || shape.front() != '[' || shape.back() != ']') {
    return result;
  }

  std::string inside = shape.substr(1, shape.size() - 2);
  std::stringstream ss(inside);
  std::string item;

  while (std::getline(ss, item, ',')) {
    try {
      result.push_back(static_cast<int32_t>(std::stoi(item)));
    } catch (...) {
      std::cerr << "[LiteRTCompiler] warning: cannot parse shape dim: "
                << item << std::endl;
    }
  }

  return result;
}

bool IsSupportedStaticShapeString(const std::string& shape) {
  std::vector<int32_t> dims = ParseStaticShapeString(shape);

  // This LiteRT BYOC MVP currently supports only non-scalar static tensors.
  if (dims.empty()) {
    return false;
  }

  for (int32_t dim : dims) {
    if (dim <= 0) {
      return false;
    }
  }

  return true;
}

void CheckSupportedTensorMeta(
    const LiteRTTensorMeta& meta,
    const std::string& context) {
  if (meta.dtype != "FLOAT32") {
    std::ostringstream os;
    os << "[LiteRTCompiler] unsupported tensor dtype in "
       << context
       << ": expected FLOAT32, got "
       << meta.dtype;
    throw std::runtime_error(os.str());
  }

  if (!IsSupportedStaticShapeString(meta.shape)) {
    std::ostringstream os;
    os << "[LiteRTCompiler] unsupported tensor shape in "
       << context
       << ": expected non-scalar static shape, got "
       << meta.shape;
    throw std::runtime_error(os.str());
  }
}

std::vector<int32_t> ToInt32Vector(const std::vector<int>& input) {
  std::vector<int32_t> output;
  output.reserve(input.size());

  for (int value : input) {
    output.push_back(static_cast<int32_t>(value));
  }

  return output;
}

tflite::TensorType StringToTFLiteTensorType(const std::string& dtype) {
  if (dtype == "FLOAT32") {
    return tflite::TensorType::FLOAT32;
  }

  if (dtype == "FLOAT16") {
    return tflite::TensorType::FLOAT16;
  }

  if (dtype == "INT32") {
    return tflite::TensorType::INT32;
  }

  if (dtype == "INT64") {
    return tflite::TensorType::INT64;
  }

  if (dtype == "INT8") {
    return tflite::TensorType::INT8;
  }

  if (dtype == "UINT8") {
    return tflite::TensorType::UINT8;
  }

  if (dtype == "BOOL") {
    return tflite::TensorType::BOOL;
  }

  std::ostringstream os;
  os << "[LiteRTCompiler] unsupported TFLite tensor dtype: "
     << dtype;
  throw std::runtime_error(os.str());
}

tflite::BuiltinOperator StringToTFLiteBuiltinOperator(const std::string& op_name) {
  if (op_name == "ADD") {
    return tflite::BuiltinOperator::ADD;
  }

  if (op_name == "MUL") {
    return tflite::BuiltinOperator::MUL;
  }

  if (op_name == "BATCH_MATMUL") {
    return tflite::BuiltinOperator::BATCH_MATMUL;
  }

  if (op_name == "RELU") {
    return tflite::BuiltinOperator::RELU;
  }

  std::cerr << "[LiteRTCompiler] warning: unsupported builtin op: "
            << op_name << ", fallback to CUSTOM" << std::endl;

  return tflite::BuiltinOperator::CUSTOM;
}

struct LiteRTBuiltinOptionsInfo {
  tflite::BuiltinOptions type;
  flatbuffers::Offset<void> options;
};

LiteRTBuiltinOptionsInfo CreateBuiltinOptions(
    flatbuffers::FlatBufferBuilder& builder,
    const std::string& op_name) {
  if (op_name == "ADD") {
    auto add_options = tflite::CreateAddOptions(
        builder,
        tflite::ActivationFunctionType::NONE);

    return LiteRTBuiltinOptionsInfo{
        tflite::BuiltinOptions::AddOptions,
        add_options.Union(),
    };
  }

  if (op_name == "MUL") {
    auto mul_options = tflite::CreateMulOptions(
        builder,
        tflite::ActivationFunctionType::NONE);

    return LiteRTBuiltinOptionsInfo{
        tflite::BuiltinOptions::MulOptions,
        mul_options.Union(),
    };
  }

  if (op_name == "BATCH_MATMUL") {
    auto batch_matmul_options = tflite::CreateBatchMatMulOptions(
        builder,
        false,  // adj_x
        false,  // adj_y
        false   // asymmetric_quantize_inputs
    );

    return LiteRTBuiltinOptionsInfo{
        tflite::BuiltinOptions::BatchMatMulOptions,
        batch_matmul_options.Union(),
    };
  }

  return LiteRTBuiltinOptionsInfo{
      tflite::BuiltinOptions::NONE,
      flatbuffers::Offset<void>(),
  };
}

class LiteRTGraphSerializer : public ExprVisitor {
 public:
  explicit LiteRTGraphSerializer(const ffi::Map<Var, Expr>& bindings)
      : bindings_(bindings) {
    // Buffer #0 is the empty buffer used by normal non-constant tensors.
    buffers_.push_back(LiteRTBufferInfo{});
  }

  void InitFunctionInputs(const Function& func) {
    for (size_t i = 0; i < func->params.size(); ++i) {
      Var param = func->params[i];

      std::ostringstream name;
      name << "input_" << i;

      LiteRTTensorMeta meta = GetTensorMetaFromExpr(param);

      int tensor_id = CreateTensor(name.str(), meta.shape, meta.dtype);

      tensor_ids_[static_cast<const void*>(param.get())] = tensor_id;
      model_inputs_.push_back(tensor_id);
    }
  }

  void VisitExpr_(const CallNode* call_node) final {
    if (const auto* var_node = call_node->op.as<VarNode>()) {
      Var fn_var = GetRef<Var>(var_node);

      auto it = bindings_.find(fn_var);
      if (it != bindings_.end()) {
        Expr bound_expr = (*it).second;

        if (const auto* fn_node = bound_expr.as<FunctionNode>()) {
          Function fn = GetRef<Function>(fn_node);

          auto composite = fn->GetAttr<ffi::String>("Composite");
          if (composite.has_value()) {
            std::string composite_name = composite.value();
            std::string builtin_name = MapCompositeToTFLiteBuiltin(composite_name);

            int operator_code_index = GetOrCreateOperatorCode(builtin_name);

            std::vector<int> input_tensor_ids;
            std::vector<Expr> primitive_args =
                GetCompositePrimitiveCallArgs(fn, call_node);

            for (const Expr& arg : primitive_args) {
              input_tensor_ids.push_back(GetTensorForExpr(arg));
            }

            Expr call_expr = GetRef<Expr>(call_node);
            LiteRTTensorMeta output_meta = GetTensorMetaFromExpr(call_expr);

            std::ostringstream output_name;
            output_name << "tensor_" << tensors_.size() << "_"
                        << builtin_name << "_out";

            int output_tensor_id =
                CreateTensor(output_name.str(), output_meta.shape, output_meta.dtype);

            tensor_ids_[static_cast<const void*>(call_expr.get())] = output_tensor_id;

            LiteRTOperatorInfo op{
                composite_name,
                builtin_name,
                operator_code_index,
                input_tensor_ids,
                {output_tensor_id},
            };

            operators_.push_back(op);
          }
        }
      }
    }

    ExprVisitor::VisitExpr_(call_node);
  }

  void FinalizeOutputs(const Function& func) {
    int output_tensor_id = GetTensorForExpr(func->body);
    model_outputs_.push_back(output_tensor_id);
  }

  void DumpPseudoTFLiteGraph() const {
    std::cerr << "[LiteRTCompiler] pseudo TFLite tensor table" << std::endl;

    for (const auto& tensor : tensors_) {
      std::cerr << "  tensor #" << tensor.id
                << ": " << tensor.name
                << ", shape=" << tensor.shape
                << ", dtype=" << tensor.dtype
                << ", buffer=" << tensor.buffer_index
                << std::endl;
    }

    std::cerr << "[LiteRTCompiler] pseudo TFLite buffers" << std::endl;
    for (size_t i = 0; i < buffers_.size(); ++i) {
      std::cerr << "  buffer #" << i
                << ": " << buffers_[i].data.size()
                << " bytes" << std::endl;
    }

    std::cerr << "[LiteRTCompiler] pseudo TFLite model inputs: ";
    DumpTensorList(model_inputs_);
    std::cerr << std::endl;

    std::cerr << "[LiteRTCompiler] pseudo TFLite operator_codes" << std::endl;

    for (const auto& op_code : operator_codes_) {
      std::cerr << "  operator_code #" << op_code.id
                << ": " << op_code.tflite_builtin_name
                << std::endl;
    }

    std::cerr << "[LiteRTCompiler] pseudo TFLite operators" << std::endl;

    for (size_t i = 0; i < operators_.size(); ++i) {
      const LiteRTOperatorInfo& op = operators_[i];

      std::cerr << "  op #" << i
                << ": " << op.tflite_builtin_name
                << ", operator_code_index=" << op.operator_code_index
                << ", composite=" << op.composite_name
                << ", inputs=";
      DumpTensorList(op.input_tensors);

      std::cerr << ", outputs=";
      DumpTensorList(op.output_tensors);
      std::cerr << std::endl;

      if (op.tflite_builtin_name == "UNSUPPORTED") {
        std::cerr << "  warning: unsupported composite op: "
                  << op.composite_name << std::endl;
      }
    }

    std::cerr << "[LiteRTCompiler] pseudo TFLite model outputs: ";
    DumpTensorList(model_outputs_);
    std::cerr << std::endl;
  }

  std::vector<uint8_t> BuildTFLiteModelBytes() const {
    flatbuffers::FlatBufferBuilder builder(1024);

    std::vector<flatbuffers::Offset<tflite::Buffer>> buffer_offsets;

    for (const auto& buffer_info : buffers_) {
      if (buffer_info.data.empty()) {
        buffer_offsets.push_back(tflite::CreateBuffer(builder));
      } else {
        auto data = builder.CreateVector(buffer_info.data);
        buffer_offsets.push_back(tflite::CreateBuffer(builder, data));
      }
    }

    auto buffers = builder.CreateVector(buffer_offsets);

    std::vector<flatbuffers::Offset<tflite::Tensor>> tensor_offsets;

    for (const auto& tensor : tensors_) {
      std::vector<int32_t> shape = ParseStaticShapeString(tensor.shape);

      auto shape_vec = builder.CreateVector(shape);
      auto tensor_name = builder.CreateString(tensor.name);

      tflite::TensorType tensor_type =
          StringToTFLiteTensorType(tensor.dtype);

      auto tensor_offset = tflite::CreateTensor(
          builder,
          shape_vec,
          tensor_type,
          static_cast<uint32_t>(tensor.buffer_index),
          tensor_name);

      tensor_offsets.push_back(tensor_offset);
    }

    auto tensors = builder.CreateVector(tensor_offsets);

    std::vector<flatbuffers::Offset<tflite::OperatorCode>> op_code_offsets;

    for (const auto& op_code : operator_codes_) {
      tflite::BuiltinOperator builtin_op =
          StringToTFLiteBuiltinOperator(op_code.tflite_builtin_name);

      auto op_code_offset = tflite::CreateOperatorCode(
          builder,
          static_cast<int8_t>(builtin_op),
          0,
          1,
          builtin_op);

      op_code_offsets.push_back(op_code_offset);
    }

    auto operator_codes = builder.CreateVector(op_code_offsets);

    std::vector<flatbuffers::Offset<tflite::Operator>> operator_offsets;

    for (const auto& op : operators_) {
      std::vector<int32_t> input_tensors = ToInt32Vector(op.input_tensors);
      std::vector<int32_t> output_tensors = ToInt32Vector(op.output_tensors);

      auto inputs = builder.CreateVector(input_tensors);
      auto outputs = builder.CreateVector(output_tensors);

      LiteRTBuiltinOptionsInfo builtin_options =
          CreateBuiltinOptions(builder, op.tflite_builtin_name);

      auto operator_offset = tflite::CreateOperator(
          builder,
          static_cast<uint32_t>(op.operator_code_index),
          inputs,
          outputs,
          builtin_options.type,
          builtin_options.options);

      operator_offsets.push_back(operator_offset);
    }

    auto operators = builder.CreateVector(operator_offsets);

    std::vector<int32_t> model_inputs = ToInt32Vector(model_inputs_);
    std::vector<int32_t> model_outputs = ToInt32Vector(model_outputs_);

    auto inputs = builder.CreateVector(model_inputs);
    auto outputs = builder.CreateVector(model_outputs);

    auto subgraph_name = builder.CreateString("main");

    auto subgraph = tflite::CreateSubGraph(
        builder,
        tensors,
        inputs,
        outputs,
        operators,
        subgraph_name);

    std::vector<flatbuffers::Offset<tflite::SubGraph>> subgraph_offsets;
    subgraph_offsets.push_back(subgraph);

    auto subgraphs = builder.CreateVector(subgraph_offsets);

    auto description =
        builder.CreateString("TVM LiteRT BYOC model");

    auto model = tflite::CreateModel(
        builder,
        3,
        operator_codes,
        subgraphs,
        description,
        buffers);

    tflite::FinishModelBuffer(builder, model);

    const uint8_t* begin = builder.GetBufferPointer();
    const uint8_t* end = begin + builder.GetSize();
    return std::vector<uint8_t>(begin, end);
  }

  void WriteDebugTFLiteFile(
      const std::string& file_path,
      const std::vector<uint8_t>& tflite_bytes) const {
    std::ofstream ofs(file_path, std::ios::binary);
    if (!ofs) {
      std::cerr << "[LiteRTCompiler] failed to open file for writing: "
                << file_path << std::endl;
      return;
    }

    ofs.write(
        reinterpret_cast<const char*>(tflite_bytes.data()),
        static_cast<std::streamsize>(tflite_bytes.size()));

    ofs.close();

    std::cerr << "[LiteRTCompiler] wrote debug TFLite model: "
              << file_path
              << " (" << tflite_bytes.size() << " bytes)"
              << std::endl;
  }

 private:
  class PrimitiveCallArgCollector : public ExprVisitor {
   public:
    void VisitExpr_(const CallNode* call_node) final {
      if (found_) {
        return;
      }

      // Inside a Composite function, the real primitive op is usually a
      // Relax Op call, e.g. relax.add / relax.multiply / relax.nn.relu.
      // Local calls use VarNode as call_node->op, so skip those and keep
      // traversing. The first non-Var call is the primitive op we need.
      if (!call_node->op.as<VarNode>()) {
        for (const Expr& arg : call_node->args) {
          args_.push_back(arg);
        }
        found_ = true;
        return;
      }

      ExprVisitor::VisitExpr_(call_node);
    }

    bool found() const { return found_; }

    const std::vector<Expr>& args() const { return args_; }

   private:
    bool found_{false};
    std::vector<Expr> args_;
  };

  Expr ResolveCompositeInnerArg(
      const Expr& inner_arg,
      const std::unordered_map<const void*, Expr>& param_to_outer_arg) {
    if (const auto* var_node = inner_arg.as<VarNode>()) {
      auto it = param_to_outer_arg.find(static_cast<const void*>(var_node));
      if (it != param_to_outer_arg.end()) {
        return it->second;
      }
    }

    return inner_arg;
  }

  std::vector<Expr> GetCompositePrimitiveCallArgs(
      const Function& composite_func,
      const CallNode* outer_call_node) {
    std::unordered_map<const void*, Expr> param_to_outer_arg;

    size_t num_params = composite_func->params.size();
    size_t num_args = outer_call_node->args.size();
    size_t n = std::min(num_params, num_args);

    for (size_t i = 0; i < n; ++i) {
      Var param = composite_func->params[i];
      param_to_outer_arg[static_cast<const void*>(param.get())] =
          outer_call_node->args[i];
    }

    PrimitiveCallArgCollector collector;
    collector.VisitExpr(composite_func->body);

    if (!collector.found()) {
      std::vector<Expr> fallback;
      for (const Expr& arg : outer_call_node->args) {
        fallback.push_back(arg);
      }
      return fallback;
    }

    std::vector<Expr> resolved_args;
    for (const Expr& inner_arg : collector.args()) {
      resolved_args.push_back(
          ResolveCompositeInnerArg(inner_arg, param_to_outer_arg));
    }

    return resolved_args;
  }

  int CreateTensor(
      const std::string& name,
      const std::string& shape = "?",
      const std::string& dtype = "UNKNOWN",
      int buffer_index = 0) {
    LiteRTTensorMeta meta;
    meta.shape = shape;
    meta.dtype = dtype;

    CheckSupportedTensorMeta(meta, "tensor '" + name + "'");

    int id = static_cast<int>(tensors_.size());
    tensors_.push_back(
        LiteRTTensorInfo{id, name, shape, dtype, buffer_index});
    return id;
  }

  int CreateBufferFromConstantTensor(const runtime::Tensor& tensor) {
    LiteRTBufferInfo buffer;
    buffer.data = CopyRuntimeTensorBytes(tensor);

    int buffer_index = static_cast<int>(buffers_.size());
    buffers_.push_back(std::move(buffer));
    return buffer_index;
  }

  int GetOrCreateOperatorCode(const std::string& builtin_name) {
    auto it = operator_code_index_.find(builtin_name);
    if (it != operator_code_index_.end()) {
      return it->second;
    }

    int id = static_cast<int>(operator_codes_.size());

    operator_codes_.push_back(LiteRTOperatorCodeInfo{
        id,
        builtin_name,
    });

    operator_code_index_[builtin_name] = id;
    return id;
  }

  int GetTensorForExpr(const Expr& expr) {
    auto it = tensor_ids_.find(static_cast<const void*>(expr.get()));
    if (it != tensor_ids_.end()) {
      return it->second;
    }

    if (const auto* constant_node = expr.as<ConstantNode>()) {
      runtime::Tensor data = constant_node->data;

      LiteRTTensorMeta meta = GetTensorMetaFromExpr(expr);
      LiteRTTensorMeta data_meta = GetTensorMetaFromRuntimeTensor(data);

      if (meta.shape == "?" || meta.shape == "unknown_shape_expr") {
        meta.shape = data_meta.shape;
      }
      if (meta.dtype == "UNKNOWN") {
        meta.dtype = data_meta.dtype;
      }

      int buffer_index = CreateBufferFromConstantTensor(data);

      std::ostringstream name;
      name << "constant_" << buffer_index;

      int tensor_id = CreateTensor(
          name.str(),
          meta.shape,
          meta.dtype,
          buffer_index);

      tensor_ids_[static_cast<const void*>(expr.get())] = tensor_id;

      std::cerr << "[LiteRTCompiler] created constant tensor #"
                << tensor_id
                << ", buffer=" << buffer_index
                << ", shape=" << meta.shape
                << ", dtype=" << meta.dtype
                << ", bytes=" << buffers_[buffer_index].data.size()
                << std::endl;

      return tensor_id;
    }

    if (const auto* seq_node = expr.as<SeqExprNode>()) {
      int tensor_id = GetTensorForExpr(seq_node->body);
      tensor_ids_[static_cast<const void*>(expr.get())] = tensor_id;
      return tensor_id;
    }

    if (const auto* var_node = expr.as<VarNode>()) {
      Var var = GetRef<Var>(var_node);

      auto bind_it = bindings_.find(var);
      if (bind_it != bindings_.end()) {
        Expr bound_expr = (*bind_it).second;

        if (!bound_expr.as<FunctionNode>()) {
          int tensor_id = GetTensorForExpr(bound_expr);
          tensor_ids_[static_cast<const void*>(expr.get())] = tensor_id;
          return tensor_id;
        }
      }
    }

    LiteRTTensorMeta meta = GetTensorMetaFromExpr(expr);

    std::ostringstream os;
    os << "unknown_tensor_" << tensors_.size();

    int tensor_id = CreateTensor(os.str(), meta.shape, meta.dtype);
    tensor_ids_[static_cast<const void*>(expr.get())] = tensor_id;
    return tensor_id;
  }

  static void DumpTensorList(const std::vector<int>& tensor_ids) {
    std::cerr << "[";
    for (size_t i = 0; i < tensor_ids.size(); ++i) {
      if (i != 0) {
        std::cerr << ", ";
      }

      std::cerr << tensor_ids[i];
    }

    std::cerr << "]";
  }

  ffi::Map<Var, Expr> bindings_;

  std::vector<LiteRTTensorInfo> tensors_;
  std::vector<LiteRTBufferInfo> buffers_;
  std::vector<LiteRTOperatorCodeInfo> operator_codes_;
  std::vector<LiteRTOperatorInfo> operators_;
  std::vector<int> model_inputs_;
  std::vector<int> model_outputs_;

  std::unordered_map<std::string, int> operator_code_index_;
  std::unordered_map<const void*, int> tensor_ids_;
};

int64_t GetTensorNumElements(const runtime::Tensor& tensor) {
  int64_t n = 1;

  for (int i = 0; i < tensor->ndim; ++i) {
    n *= tensor->shape[i];
  }

  return n;
}

void CheckCPUFloat32Tensor(const runtime::Tensor& tensor, const std::string& name) {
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

const float* GetConstFloatData(const runtime::Tensor& tensor) {
  const char* base = static_cast<const char*>(tensor->data);
  return reinterpret_cast<const float*>(base + tensor->byte_offset);
}

float* GetMutableFloatData(const runtime::Tensor& tensor) {
  char* base = static_cast<char*>(tensor->data);
  return reinterpret_cast<float*>(base + tensor->byte_offset);
}

void RunDebugReluAdd(ffi::PackedArgs args) {
  if (args.size() != 3) {
    std::ostringstream os;
    os << "[LiteRTRuntime] expected 3 args, got " << args.size();
    throw std::runtime_error(os.str());
  }

  runtime::Tensor x = args[0].cast<runtime::Tensor>();
  runtime::Tensor y = args[1].cast<runtime::Tensor>();
  runtime::Tensor out = args[2].cast<runtime::Tensor>();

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
    const runtime::Tensor& tvm_tensor) {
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
    const runtime::Tensor& tvm_output) {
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

      CheckLiteRtStatus(
          LiteRtSetOptionsHardwareAccelerators(
              options_,
              kLiteRtHwAcceleratorCpu),
          "LiteRtSetOptionsHardwareAccelerators(CPU)");

      CheckLiteRtStatus(
          LiteRtCreateCompiledModel(
              environment_,
              model_,
              options_,
              &compiled_model_),
          "LiteRtCreateCompiledModel");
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

    std::vector<runtime::Tensor> input_tensors;
    input_tensors.reserve(num_inputs);

    for (int i = 0; i < num_inputs; ++i) {
      runtime::Tensor input = args[i].cast<runtime::Tensor>();

      std::ostringstream name;
      name << "input_" << i;
      CheckCPUFloat32Tensor(input, name.str());

      input_tensors.push_back(input);
    }

    runtime::Tensor out = args[args.size() - 1].cast<runtime::Tensor>();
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

ffi::Array<ffi::Module> LiteRTCompiler(
    ffi::Array<Function> functions,
    ffi::Map<ffi::String, ffi::Any> options,
    ffi::Map<Constant, ffi::String> constant_names) {
  std::cerr << "[LiteRTCompiler] called" << std::endl;
  std::cerr << "[LiteRTCompiler] number of functions: "
            << functions.size() << std::endl;

  std::cerr << "[LiteRTCompiler] constant_names size: "
            << constant_names.size() << std::endl;

  for (const auto& kv : constant_names) {
    Constant constant = kv.first;
    ffi::String name = kv.second;

    runtime::Tensor data = constant->data;

    std::cerr << "[LiteRTCompiler] constant name: "
              << name.operator std::string()
              << ", ndim=" << data->ndim
              << ", dtype_code=" << static_cast<int>(data->dtype.code)
              << ", dtype_bits=" << static_cast<int>(data->dtype.bits)
              << ", dtype_lanes=" << static_cast<int>(data->dtype.lanes)
              << std::endl;
  }

  std::cerr << "[LiteRTCompiler] TFLite schema enum check: "
            << "ADD=" << static_cast<int>(tflite::BuiltinOperator::ADD)
            << ", MUL=" << static_cast<int>(tflite::BuiltinOperator::MUL)
            << ", BATCH_MATMUL=" << static_cast<int>(tflite::BuiltinOperator::BATCH_MATMUL)
            << ", RELU=" << static_cast<int>(tflite::BuiltinOperator::RELU)
            << ", FLOAT32=" << static_cast<int>(tflite::TensorType::FLOAT32)
            << std::endl;

  ffi::Array<ffi::Module> compiled_functions;

  for (size_t i = 0; i < functions.size(); ++i) {
    std::cerr << "[LiteRTCompiler] function index: " << i << std::endl;

    Function func = functions[i];

    std::cerr << "[LiteRTCompiler] function params:" << std::endl;
    for (size_t param_index = 0; param_index < func->params.size(); ++param_index) {
      Var param = func->params[param_index];
      std::cerr << "  param #" << param_index
                << ": " << param->name_hint()
                << std::endl;
    }

    auto bindings = AnalyzeVar2Value(func);

    LiteRTGraphSerializer serializer(bindings);
    serializer.InitFunctionInputs(func);
    serializer.VisitExpr(func->body);
    serializer.FinalizeOutputs(func);
    serializer.DumpPseudoTFLiteGraph();

    std::vector<uint8_t> tflite_bytes = serializer.BuildTFLiteModelBytes();
    std::cerr << "[LiteRTCompiler] generated embedded TFLite bytes: "
              << tflite_bytes.size() << " bytes" << std::endl;

    std::ostringstream debug_tflite_path;
    debug_tflite_path << "/tmp/tvm_litert_debug_model_" << i << ".tflite";
    serializer.WriteDebugTFLiteFile(debug_tflite_path.str(), tflite_bytes);

    std::string symbol_name = "fused_relax_add_relax_nn_relu_litert";

    auto global_symbol = func->GetAttr<ffi::String>("global_symbol");
    if (global_symbol.has_value()) {
      symbol_name = global_symbol.value().operator std::string();
    }

    std::cerr << "[LiteRTCompiler] runtime symbol: "
              << symbol_name << std::endl;

    auto runtime_node = ffi::make_object<LiteRTRuntimeModuleNode>();
    runtime_node->symbol_name_ = symbol_name;
    runtime_node->tflite_path_ = debug_tflite_path.str();
    runtime_node->tflite_bytes_ = std::move(tflite_bytes);

    compiled_functions.push_back(ffi::Module(runtime_node));
  }

  return compiled_functions;
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = tvm::ffi::reflection;

  refl::GlobalDef()
      .def("relax.ext.litert", LiteRTCompiler)
      .def("ffi.Module.load_from_bytes.litert", LiteRTRuntimeModuleLoadFromBytes);
}

}  // namespace contrib
}  // namespace relax
}  // namespace tvm