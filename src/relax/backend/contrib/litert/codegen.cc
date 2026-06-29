#include <tvm/ffi/extra/module.h>
#include <tvm/ffi/function.h>
#include <tvm/ffi/reflection/registry.h>
#include <tvm/relax/analysis.h>
#include <tvm/relax/expr.h>
#include <tvm/relax/expr_functor.h>
#include <tvm/relax/type.h>

#include "schema_generated.h"

#include <cstdint>
#include <fstream>
#include <iostream>
#include <sstream>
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
  if (composite_name == "litert.add") {
    return "ADD";
  }

  if (composite_name == "litert.mul") {
    return "MUL";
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

  std::cerr << "[LiteRTCompiler] warning: unsupported tensor dtype: "
            << dtype << ", fallback to FLOAT32" << std::endl;

  return tflite::TensorType::FLOAT32;
}

tflite::BuiltinOperator StringToTFLiteBuiltinOperator(const std::string& op_name) {
  if (op_name == "ADD") {
    return tflite::BuiltinOperator::ADD;
  }

  if (op_name == "MUL") {
    return tflite::BuiltinOperator::MUL;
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

  // RELU does not need builtin options.
  return LiteRTBuiltinOptionsInfo{
      tflite::BuiltinOptions::NONE,
      flatbuffers::Offset<void>(),
  };
}

class LiteRTGraphSerializer : public ExprVisitor {
 public:
  explicit LiteRTGraphSerializer(const ffi::Map<Var, Expr>& bindings)
      : bindings_(bindings) {}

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
            for (const Expr& arg : call_node->args) {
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
                << std::endl;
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

  void WriteDebugTFLiteFile(const std::string& file_path) const {
    flatbuffers::FlatBufferBuilder builder(1024);

    std::vector<flatbuffers::Offset<tflite::Buffer>> buffer_offsets;

    // Buffer #0 is the empty buffer used by normal non-constant tensors.
    buffer_offsets.push_back(tflite::CreateBuffer(builder));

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
          0,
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
        builder.CreateString("TVM LiteRT BYOC debug model");

    auto model = tflite::CreateModel(
        builder,
        3,
        operator_codes,
        subgraphs,
        description,
        buffers);

    tflite::FinishModelBuffer(builder, model);

    std::ofstream ofs(file_path, std::ios::binary);
    if (!ofs) {
      std::cerr << "[LiteRTCompiler] failed to open file for writing: "
                << file_path << std::endl;
      return;
    }

    ofs.write(
        reinterpret_cast<const char*>(builder.GetBufferPointer()),
        builder.GetSize());

    ofs.close();

    std::cerr << "[LiteRTCompiler] wrote debug TFLite model: "
              << file_path
              << " (" << builder.GetSize() << " bytes)"
              << std::endl;
  }

 private:
  int CreateTensor(
      const std::string& name,
      const std::string& shape = "?",
      const std::string& dtype = "UNKNOWN") {
    int id = static_cast<int>(tensors_.size());
    tensors_.push_back(LiteRTTensorInfo{id, name, shape, dtype});
    return id;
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
  std::vector<LiteRTOperatorCodeInfo> operator_codes_;
  std::vector<LiteRTOperatorInfo> operators_;
  std::vector<int> model_inputs_;
  std::vector<int> model_outputs_;

  std::unordered_map<std::string, int> operator_code_index_;
  std::unordered_map<const void*, int> tensor_ids_;
};

class LiteRTRuntimeModuleNode final : public ffi::ModuleObj {
 public:
  LiteRTRuntimeModuleNode() = default;

  const char* kind() const final { return "litert"; }

  int GetPropertyMask() const final {
    return ffi::Module::kRunnable | ffi::Module::kBinarySerializable;
  }

  ffi::Bytes SaveToBytes() const final {
    std::ostringstream os;
    os << symbol_name_ << "\n";
    os << tflite_path_ << "\n";

    std::string data = os.str();

    std::cerr << "[LiteRTRuntime] SaveToBytes"
              << ", symbol=" << symbol_name_
              << ", tflite_path=" << tflite_path_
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
        [func_name, tflite_path = tflite_path_](
            ffi::PackedArgs args,
            ffi::Any* rv) {
          std::cerr << "[LiteRTRuntime] called function: "
                    << func_name << std::endl;

          std::cerr << "[LiteRTRuntime] tflite path: "
                    << tflite_path << std::endl;

          std::cerr << "[LiteRTRuntime] number of args: "
                    << args.size() << std::endl;

          // Current dummy runtime:
          // args[0] = input x
          // args[1] = input y
          // args[2] = output tensor
        });
  }

  std::string symbol_name_;
  std::string tflite_path_;
};

ffi::Module LiteRTRuntimeModuleLoadFromBytes(const ffi::Bytes& bytes) {
  std::string data = bytes.operator std::string();

  std::stringstream ss(data);
  std::string symbol_name;
  std::string tflite_path;

  std::getline(ss, symbol_name);
  std::getline(ss, tflite_path);

  std::cerr << "[LiteRTRuntime] LoadFromBytes"
            << ", symbol=" << symbol_name
            << ", tflite_path=" << tflite_path
            << std::endl;

  auto runtime_node = ffi::make_object<LiteRTRuntimeModuleNode>();
  runtime_node->symbol_name_ = symbol_name;
  runtime_node->tflite_path_ = tflite_path;

  return ffi::Module(runtime_node);
}

ffi::Array<ffi::Module> LiteRTCompiler(
    ffi::Array<Function> functions,
    ffi::Map<ffi::String, ffi::Any> options,
    ffi::Map<Constant, ffi::String> constant_names) {
  std::cerr << "[LiteRTCompiler] called" << std::endl;
  std::cerr << "[LiteRTCompiler] number of functions: "
            << functions.size() << std::endl;

  std::cerr << "[LiteRTCompiler] TFLite schema enum check: "
            << "ADD=" << static_cast<int>(tflite::BuiltinOperator::ADD)
            << ", RELU=" << static_cast<int>(tflite::BuiltinOperator::RELU)
            << ", FLOAT32=" << static_cast<int>(tflite::TensorType::FLOAT32)
            << std::endl;

  ffi::Array<ffi::Module> compiled_functions;

  for (size_t i = 0; i < functions.size(); ++i) {
    std::cerr << "[LiteRTCompiler] function index: " << i << std::endl;

    Function func = functions[i];

    auto bindings = AnalyzeVar2Value(func);

    LiteRTGraphSerializer serializer(bindings);
    serializer.InitFunctionInputs(func);
    serializer.VisitExpr(func->body);
    serializer.FinalizeOutputs(func);
    serializer.DumpPseudoTFLiteGraph();

    std::ostringstream debug_tflite_path;
    debug_tflite_path << "/tmp/tvm_litert_debug_model_" << i << ".tflite";
    serializer.WriteDebugTFLiteFile(debug_tflite_path.str());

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