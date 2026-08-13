#include <tvm/ffi/extra/module.h>
#include <tvm/ffi/function.h>
#include <tvm/ffi/reflection/registry.h>
#include <tvm/relax/analysis.h>
#include <tvm/relax/expr.h>
#include <tvm/relax/expr_functor.h>
#include <tvm/relax/type.h>
#include <tvm/runtime/tensor.h>

#include "../../../../runtime/extra/contrib/litert/litert_runtime.h"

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

  // Extra integer attributes for simple ops.
  // Currently used by RESHAPE to store new_shape.
  std::vector<int32_t> int_options;
};

std::string MapCompositeToTFLiteBuiltin(const std::string& composite_name) {
  if (composite_name == "litert.add" ||
      composite_name == "litert.add_const_rhs" ||
      composite_name == "litert.add_const_lhs") {
    return "ADD";
  }

  if (composite_name == "litert.sub" ||
      composite_name == "litert.sub_const_rhs" ||
      composite_name == "litert.sub_const_lhs") {
    return "SUB";
  }

  if (composite_name == "litert.mul" ||
      composite_name == "litert.mul_const_rhs" ||
      composite_name == "litert.mul_const_lhs") {
    return "MUL";
  }

  if (composite_name == "litert.div" ||
      composite_name == "litert.div_const_rhs" ||
      composite_name == "litert.div_const_lhs") {
    return "DIV";
  }

  if (composite_name == "litert.matmul" ||
      composite_name == "litert.matmul_const_rhs" ||
      composite_name == "litert.matmul_const_lhs") {
    return "BATCH_MATMUL";
  }

  if (composite_name == "litert.conv2d" ||
      composite_name == "litert.conv2d_const_rhs") {
    return "CONV_2D";
  }

  if (composite_name == "litert.max_pool2d") {
    return "MAX_POOL_2D";
  }

  if (composite_name == "litert.avg_pool2d") {
    return "AVERAGE_POOL_2D";
  }

  if (composite_name == "litert.reshape" ||
      composite_name == "litert.squeeze" ||
      composite_name == "litert.expand_dims" ||
      composite_name == "litert.flatten" ||
      composite_name == "litert.batch_flatten") {
    return "RESHAPE";
  }

  if (composite_name == "litert.permute_dims") {
    return "TRANSPOSE";
  }

  if (composite_name == "litert.softmax") {
    return "SOFTMAX";
  }

  if (composite_name == "litert.sigmoid") {
    return "LOGISTIC";
  }

  if (composite_name == "litert.neg") {
    return "NEG";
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
  if (meta.dtype != "FLOAT32" && meta.dtype != "INT32") {
    std::ostringstream os;
    os << "[LiteRTCompiler] unsupported tensor dtype in "
       << context
       << ": expected FLOAT32 or INT32, got "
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

  if (op_name == "SUB") {
    return tflite::BuiltinOperator::SUB;
  }

  if (op_name == "MUL") {
    return tflite::BuiltinOperator::MUL;
  }

  if (op_name == "DIV") {
    return tflite::BuiltinOperator::DIV;
  }

  if (op_name == "BATCH_MATMUL") {
    return tflite::BuiltinOperator::BATCH_MATMUL;
  }

  if (op_name == "CONV_2D") {
    return tflite::BuiltinOperator::CONV_2D;
  }

  if (op_name == "MAX_POOL_2D") {
    return tflite::BuiltinOperator::MAX_POOL_2D;
  }

  if (op_name == "AVERAGE_POOL_2D") {
    return tflite::BuiltinOperator::AVERAGE_POOL_2D;
  }

  if (op_name == "RESHAPE") {
    return tflite::BuiltinOperator::RESHAPE;
  }

  if (op_name == "TRANSPOSE") {
    return tflite::BuiltinOperator::TRANSPOSE;
  }

  if (op_name == "SOFTMAX") {
    return tflite::BuiltinOperator::SOFTMAX;
  }

  if (op_name == "LOGISTIC") {
    return tflite::BuiltinOperator::LOGISTIC;
  }

  if (op_name == "NEG") {
    return tflite::BuiltinOperator::NEG;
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
    const LiteRTOperatorInfo& op) {
  const std::string& op_name = op.tflite_builtin_name;

  if (op_name == "ADD") {
    auto add_options = tflite::CreateAddOptions(
        builder,
        tflite::ActivationFunctionType::NONE);

    return LiteRTBuiltinOptionsInfo{
        tflite::BuiltinOptions::AddOptions,
        add_options.Union(),
    };
  }

  if (op_name == "SUB") {
    auto sub_options = tflite::CreateSubOptions(
        builder,
        tflite::ActivationFunctionType::NONE);

    return LiteRTBuiltinOptionsInfo{
        tflite::BuiltinOptions::SubOptions,
        sub_options.Union(),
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

  if (op_name == "DIV") {
    auto div_options = tflite::CreateDivOptions(
        builder,
        tflite::ActivationFunctionType::NONE);

    return LiteRTBuiltinOptionsInfo{
        tflite::BuiltinOptions::DivOptions,
        div_options.Union(),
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

  if (op_name == "CONV_2D") {
    // MVP restriction: NHWC input, OHWI filter, VALID padding,
    // stride=1, dilation=1, no fused activation.
    auto conv2d_options = tflite::CreateConv2DOptions(
        builder,
        tflite::Padding::VALID,
        1,  // stride_w
        1,  // stride_h
        tflite::ActivationFunctionType::NONE,
        1,  // dilation_w_factor
        1   // dilation_h_factor
    );

    return LiteRTBuiltinOptionsInfo{
        tflite::BuiltinOptions::Conv2DOptions,
        conv2d_options.Union(),
    };
  }

  if (op_name == "MAX_POOL_2D" || op_name == "AVERAGE_POOL_2D") {
    // MVP restriction: pool_size=(2,2), strides=(2,2), VALID padding,
    // no fused activation.
    auto pool2d_options = tflite::CreatePool2DOptions(
        builder,
        tflite::Padding::VALID,
        2,  // stride_w
        2,  // stride_h
        2,  // filter_width
        2,  // filter_height
        tflite::ActivationFunctionType::NONE);

    return LiteRTBuiltinOptionsInfo{
        tflite::BuiltinOptions::Pool2DOptions,
        pool2d_options.Union(),
    };
  }

  if (op_name == "RESHAPE") {
    flatbuffers::Offset<flatbuffers::Vector<int32_t>> new_shape;
    if (!op.int_options.empty()) {
      new_shape = builder.CreateVector(op.int_options);
    }

    auto reshape_options = tflite::CreateReshapeOptions(
        builder,
        new_shape);

    return LiteRTBuiltinOptionsInfo{
        tflite::BuiltinOptions::ReshapeOptions,
        reshape_options.Union(),
    };
  }

  if (op_name == "SOFTMAX") {
    auto softmax_options = tflite::CreateSoftmaxOptions(
        builder,
        1.0f  // beta
    );

    return LiteRTBuiltinOptionsInfo{
        tflite::BuiltinOptions::SoftmaxOptions,
        softmax_options.Union(),
    };
  }

  // RELU, LOGISTIC, NEG, TRANSPOSE currently use BuiltinOptions::NONE.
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

            std::vector<Expr> primitive_args =
                GetCompositePrimitiveCallArgs(fn, call_node);

            Expr call_expr = GetRef<Expr>(call_node);
            LiteRTTensorMeta output_meta = GetTensorMetaFromExpr(call_expr);

            std::ostringstream output_name;
            output_name << "tensor_" << tensors_.size() << "_"
                        << builtin_name << "_out";

            int output_tensor_id =
                CreateTensor(output_name.str(), output_meta.shape, output_meta.dtype);

            tensor_ids_[static_cast<const void*>(call_expr.get())] = output_tensor_id;

            std::vector<int32_t> int_options;
            std::vector<int> input_tensor_ids =
                BuildOperatorInputTensors(
                    builtin_name,
                    composite_name,
                    primitive_args,
                    output_meta,
                    &int_options);

            LiteRTOperatorInfo op{
                composite_name,
                builtin_name,
                operator_code_index,
                input_tensor_ids,
                {output_tensor_id},
                int_options,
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
          CreateBuiltinOptions(builder, op);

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

  int CreateBufferFromBytes(std::vector<uint8_t> data) {
    LiteRTBufferInfo buffer;
    buffer.data = std::move(data);

    int buffer_index = static_cast<int>(buffers_.size());
    buffers_.push_back(std::move(buffer));
    return buffer_index;
  }

  int CreateConstantTensorFromInt32Vector(
      const std::string& name,
      const std::vector<int32_t>& values) {
    std::vector<uint8_t> bytes(values.size() * sizeof(int32_t));
    if (!values.empty()) {
      std::memcpy(bytes.data(), values.data(), bytes.size());
    }

    int buffer_index = CreateBufferFromBytes(std::move(bytes));

    std::ostringstream shape;
    shape << "[" << values.size() << "]";

    int tensor_id = CreateTensor(name, shape.str(), "INT32", buffer_index);

    std::cerr << "[LiteRTCompiler] created INT32 constant tensor #"
              << tensor_id
              << ", buffer=" << buffer_index
              << ", shape=" << shape.str()
              << ", values=";
    for (size_t i = 0; i < values.size(); ++i) {
      std::cerr << (i == 0 ? "[" : ", ") << values[i];
    }
    std::cerr << "]" << std::endl;

    return tensor_id;
  }

  int CreateConstantTensorFromFloatVector(
      const std::string& name,
      const std::vector<float>& values) {
    std::vector<uint8_t> bytes(values.size() * sizeof(float));
    if (!values.empty()) {
      std::memcpy(bytes.data(), values.data(), bytes.size());
    }

    int buffer_index = CreateBufferFromBytes(std::move(bytes));

    std::ostringstream shape;
    shape << "[" << values.size() << "]";

    int tensor_id = CreateTensor(name, shape.str(), "FLOAT32", buffer_index);

    std::cerr << "[LiteRTCompiler] created FLOAT32 constant tensor #"
              << tensor_id
              << ", buffer=" << buffer_index
              << ", shape=" << shape.str()
              << ", values.size=" << values.size()
              << std::endl;

    return tensor_id;
  }

  int CreateZeroBiasTensorForConv2D(const Expr& filter_expr) {
    LiteRTTensorMeta filter_meta = GetTensorMetaFromExpr(filter_expr);
    std::vector<int32_t> filter_shape = ParseStaticShapeString(filter_meta.shape);

    // TFLite CONV_2D filter layout is OHWI. Therefore dim[0] is output channels.
    int32_t output_channels = 1;
    if (filter_shape.size() == 4 && filter_shape[0] > 0) {
      output_channels = filter_shape[0];
    } else {
      std::cerr << "[LiteRTCompiler] warning: cannot infer CONV_2D output channels"
                << " from filter shape=" << filter_meta.shape
                << ", using bias shape [1]" << std::endl;
    }

    std::vector<float> bias(static_cast<size_t>(output_channels), 0.0f);

    std::ostringstream name;
    name << "conv2d_zero_bias_" << buffers_.size();

    return CreateConstantTensorFromFloatVector(name.str(), bias);
  }

  std::vector<int32_t> GetDimsFromMetaOrThrow(
      const LiteRTTensorMeta& meta,
      const std::string& context) {
    std::vector<int32_t> dims = ParseStaticShapeString(meta.shape);
    if (dims.empty()) {
      std::ostringstream os;
      os << "[LiteRTCompiler] cannot get static dims for "
         << context
         << ", shape=" << meta.shape;
      throw std::runtime_error(os.str());
    }
    return dims;
  }

  std::vector<int> BuildOperatorInputTensors(
      const std::string& builtin_name,
      const std::string& composite_name,
      const std::vector<Expr>& primitive_args,
      const LiteRTTensorMeta& output_meta,
      std::vector<int32_t>* int_options) {
    std::vector<int> input_tensor_ids;

    if (builtin_name == "RESHAPE") {
      if (primitive_args.empty()) {
        throw std::runtime_error("[LiteRTCompiler] RESHAPE needs at least one input");
      }

      input_tensor_ids.push_back(GetTensorForExpr(primitive_args[0]));

      std::vector<int32_t> new_shape =
          GetDimsFromMetaOrThrow(output_meta, "RESHAPE output");

      int shape_tensor_id = CreateConstantTensorFromInt32Vector(
          "reshape_new_shape_" + std::to_string(buffers_.size()),
          new_shape);

      input_tensor_ids.push_back(shape_tensor_id);
      if (int_options != nullptr) {
        *int_options = new_shape;
      }

      std::cerr << "[LiteRTCompiler] RESHAPE new_shape=";
      for (size_t i = 0; i < new_shape.size(); ++i) {
        std::cerr << (i == 0 ? "[" : ", ") << new_shape[i];
      }
      std::cerr << "]" << std::endl;

      return input_tensor_ids;
    }

    if (builtin_name == "TRANSPOSE") {
      if (primitive_args.empty()) {
        throw std::runtime_error("[LiteRTCompiler] TRANSPOSE needs one input");
      }

      input_tensor_ids.push_back(GetTensorForExpr(primitive_args[0]));

      LiteRTTensorMeta input_meta = GetTensorMetaFromExpr(primitive_args[0]);
      std::vector<int32_t> input_shape =
          GetDimsFromMetaOrThrow(input_meta, "TRANSPOSE input");

      // MVP: only support default Relax permute_dims behavior,
      // which reverses axes when axes is not explicitly provided.
      std::vector<int32_t> perm;
      for (int i = static_cast<int>(input_shape.size()) - 1; i >= 0; --i) {
        perm.push_back(static_cast<int32_t>(i));
      }

      int perm_tensor_id = CreateConstantTensorFromInt32Vector(
          "transpose_perm_" + std::to_string(buffers_.size()),
          perm);

      input_tensor_ids.push_back(perm_tensor_id);
      return input_tensor_ids;
    }

    if (builtin_name == "CONV_2D") {
      if (primitive_args.size() < 2) {
        throw std::runtime_error("[LiteRTCompiler] CONV_2D needs input and filter");
      }

      input_tensor_ids.push_back(GetTensorForExpr(primitive_args[0]));
      input_tensor_ids.push_back(GetTensorForExpr(primitive_args[1]));

      // TFLite CONV_2D expects optional bias as the third input.
      // This MVP creates a zero bias tensor automatically.
      input_tensor_ids.push_back(CreateZeroBiasTensorForConv2D(primitive_args[1]));

      std::cerr << "[LiteRTCompiler] CONV_2D MVP assumes NHWC input, OHWI filter,"
                << " VALID padding, stride=1, dilation=1" << std::endl;
      return input_tensor_ids;
    }

    if (builtin_name == "MAX_POOL_2D" ||
        builtin_name == "AVERAGE_POOL_2D" ||
        builtin_name == "SOFTMAX" ||
        builtin_name == "LOGISTIC" ||
        builtin_name == "NEG" ||
        builtin_name == "RELU") {
      if (primitive_args.empty()) {
        throw std::runtime_error("[LiteRTCompiler] unary op has no input: " +
                                 builtin_name);
      }

      input_tensor_ids.push_back(GetTensorForExpr(primitive_args[0]));
      return input_tensor_ids;
    }

    // Default path for binary and matmul-like ops.
    for (const Expr& arg : primitive_args) {
      input_tensor_ids.push_back(GetTensorForExpr(arg));
    }

    if (builtin_name == "UNSUPPORTED") {
      std::cerr << "[LiteRTCompiler] warning: unsupported LiteRT composite op: "
                << composite_name << std::endl;
    }

    return input_tensor_ids;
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
            << ", CONV_2D=" << static_cast<int>(tflite::BuiltinOperator::CONV_2D)
            << ", MAX_POOL_2D=" << static_cast<int>(tflite::BuiltinOperator::MAX_POOL_2D)
            << ", AVERAGE_POOL_2D=" << static_cast<int>(tflite::BuiltinOperator::AVERAGE_POOL_2D)
            << ", RESHAPE=" << static_cast<int>(tflite::BuiltinOperator::RESHAPE)
            << ", TRANSPOSE=" << static_cast<int>(tflite::BuiltinOperator::TRANSPOSE)
            << ", SOFTMAX=" << static_cast<int>(tflite::BuiltinOperator::SOFTMAX)
            << ", LOGISTIC=" << static_cast<int>(tflite::BuiltinOperator::LOGISTIC)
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

    compiled_functions.push_back(
        ::tvm::runtime::contrib::CreateLiteRTRuntimeModule(
            symbol_name,
            debug_tflite_path.str(),
            std::move(tflite_bytes)));
  }

  return compiled_functions;
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = tvm::ffi::reflection;

  refl::GlobalDef()
      .def("relax.ext.litert", LiteRTCompiler);
}

}  // namespace contrib
}  // namespace relax
}  // namespace tvm