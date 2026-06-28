#include <tvm/ffi/extra/module.h>
#include <tvm/ffi/function.h>
#include <tvm/ffi/reflection/registry.h>
#include <tvm/relax/analysis.h>
#include <tvm/relax/expr.h>
#include <tvm/relax/expr_functor.h>
#include <tvm/relax/type.h>

#include "schema_generated.h"

#include <iostream>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>
#include <cstdint>
#include <fstream>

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
  // TVM may print static integer shape dims as:
  //
  //   T.int64(1)
  //   T.int32(4)
  //
  // For pseudo TFLite graph, we want:
  //
  //   1
  //   4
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
    // In a Codegen="litert" region, calls to composite functions look like:
    //
    //   lv = gv(x, y)
    //   out = gv1(lv)
    //
    // Here, call_node->op is a VarNode.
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
    // If this exact Expr already has a tensor id, return it.
    auto it = tensor_ids_.find(static_cast<const void*>(expr.get()));
    if (it != tensor_ids_.end()) {
      return it->second;
    }

    // If expr is a SeqExpr, the actual returned value is seq->body.
    //
    // Example:
    //   with R.dataflow():
    //     lv = ...
    //     gv = ...
    //     R.output(gv)
    //   return gv
    if (const auto* seq_node = expr.as<SeqExprNode>()) {
      int tensor_id = GetTensorForExpr(seq_node->body);
      tensor_ids_[static_cast<const void*>(expr.get())] = tensor_id;
      return tensor_id;
    }

    // If expr is a Var, check whether it is bound to another Expr.
    //
    // Example:
    //   lv = gv(x, y)
    //   gv_1 = gv1(lv)
    //
    // Then lv should map to the output tensor of gv(x, y).
    if (const auto* var_node = expr.as<VarNode>()) {
      Var var = GetRef<Var>(var_node);

      auto bind_it = bindings_.find(var);
      if (bind_it != bindings_.end()) {
        Expr bound_expr = (*bind_it).second;

        // Skip local function bindings:
        //
        //   gv = @R.function ...
        //
        // Those are functions, not tensors.
        if (!bound_expr.as<FunctionNode>()) {
          int tensor_id = GetTensorForExpr(bound_expr);
          tensor_ids_[static_cast<const void*>(expr.get())] = tensor_id;
          return tensor_id;
        }
      }
    }

    // Fallback. Ideally we should not hit this for simple add+relu case.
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

  for (size_t i = 0; i < functions.size(); ++i) {
    std::cerr << "[LiteRTCompiler] function index: " << i << std::endl;

    Function func = functions[i];

    auto bindings = AnalyzeVar2Value(func);

    LiteRTGraphSerializer serializer(bindings);
    serializer.InitFunctionInputs(func);
    serializer.VisitExpr(func->body);
    serializer.FinalizeOutputs(func);
    serializer.DumpPseudoTFLiteGraph();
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