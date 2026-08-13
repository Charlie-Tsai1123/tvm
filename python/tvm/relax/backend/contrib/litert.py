# Licensed to the Apache Software Foundation (ASF) under one
# or more contributor license agreements.

"""LiteRT BYOC integration for Relax.

This file defines Relax graph patterns that can be offloaded to LiteRT.

Current MVP operator coverage:
- relax.add / relax.subtract / relax.multiply / relax.divide
- relax.matmul
- relax.nn.relu
- relax.nn.conv2d
- relax.nn.max_pool2d / relax.nn.avg_pool2d
- relax.reshape / relax.squeeze / relax.expand_dims / relax.flatten
- relax.permute_dims
- relax.nn.softmax
- relax.sigmoid
- relax.negative

Important MVP restrictions are enforced in the C++ codegen:
- float32 tensors only, except internal int32 shape tensors for reshape/transpose.
- static shapes only.
- conv2d assumes NHWC input + OHWI filter + VALID padding + stride=1.
- pool2d assumes VALID padding + 2x2 filter + stride=2.
- permute_dims currently supports default axis reversal only.
"""

import tvm

from tvm.ir import IRModule
from tvm import relax
from tvm.relax.dpl.pattern import (
    is_op,
    is_const,
    wildcard,
)
from tvm.relax.transform import FuseOpsByPattern, MergeCompositeFunctions

from ..pattern_registry import get_patterns_with_prefix, register_patterns


def _binary_const_rhs_pattern(pattern_name: str, relax_op_name: str):
    """Create pattern for binary op with constant RHS.

    Example:
        relax.add(x, const)
    """
    x = wildcard()
    c = is_const()
    pattern = is_op(relax_op_name)(x, c)
    return (pattern_name, pattern, {})


def _binary_const_lhs_pattern(pattern_name: str, relax_op_name: str):
    """Create pattern for binary op with constant LHS.

    Example:
        relax.add(const, x)
    """
    c = is_const()
    x = wildcard()
    pattern = is_op(relax_op_name)(c, x)
    return (pattern_name, pattern, {})


def _binary_pattern(pattern_name: str, relax_op_name: str):
    """Create a binary Relax op pattern.

    Example:
        relax.add(x, y)
    """
    x = wildcard()
    y = wildcard()
    pattern = is_op(relax_op_name)(x, y)
    return (pattern_name, pattern, {})


def _unary_pattern(pattern_name: str, relax_op_name: str):
    """Create a unary Relax op pattern.

    Example:
        relax.nn.relu(x)
    """
    x = wildcard()
    pattern = is_op(relax_op_name)(x)
    return (pattern_name, pattern, {})


def _conv2d_const_rhs_pattern():
    """Create pattern for conv2d with constant weight.

    The C++ LiteRT codegen MVP assumes:
        data_layout="NHWC", kernel_layout="OHWI", out_layout="NHWC",
        padding=VALID, stride=1, dilation=1.
    """
    x = wildcard()
    w = is_const()
    pattern = is_op("relax.nn.conv2d")(x, w)
    return ("litert.conv2d_const_rhs", pattern, {})


def _conv2d_pattern():
    """Create generic conv2d pattern.

    This is useful for early partition testing. In practice, the C++ MVP path
    is intended for constant weights first.
    """
    x = wildcard()
    w = wildcard()
    pattern = is_op("relax.nn.conv2d")(x, w)
    return ("litert.conv2d", pattern, {})


def _reshape_like_pattern(pattern_name: str, relax_op_name: str):
    """Create pattern for reshape-like ops.

    Some reshape-like Relax ops have only one data argument and keep shape/axis
    info in attrs. Some have shape as an expression argument. For the MVP
    pattern matcher, wildcarding one input is enough for the common attr-based
    cases; relax.reshape itself is registered separately as a two-arg pattern.
    """
    x = wildcard()
    pattern = is_op(relax_op_name)(x)
    return (pattern_name, pattern, {})


def _reshape_pattern():
    x = wildcard()
    shape = wildcard()
    pattern = is_op("relax.reshape")(x, shape)
    return ("litert.reshape", pattern, {})


def _append_pattern(patterns, make_pattern):
    """Append one pattern if the current TVM build knows the op name.

    Different TVM snapshots sometimes rename or remove Relax ops. This keeps
    the LiteRT contrib module importable while still enabling all known patterns
    in builds that provide those ops.
    """
    try:
        patterns.append(make_pattern())
    except Exception as err:  # pragma: no cover - defensive against API drift.
        print("[LiteRT BYOC] skip pattern:", make_pattern, "reason:", err)


_litert_patterns = []

for _make_pattern in [
    # Put constant-specific patterns before generic patterns.
    lambda: _binary_const_rhs_pattern("litert.add_const_rhs", "relax.add"),
    lambda: _binary_const_lhs_pattern("litert.add_const_lhs", "relax.add"),
    lambda: _binary_const_rhs_pattern("litert.sub_const_rhs", "relax.subtract"),
    lambda: _binary_const_lhs_pattern("litert.sub_const_lhs", "relax.subtract"),
    lambda: _binary_const_rhs_pattern("litert.mul_const_rhs", "relax.multiply"),
    lambda: _binary_const_lhs_pattern("litert.mul_const_lhs", "relax.multiply"),
    lambda: _binary_const_rhs_pattern("litert.div_const_rhs", "relax.divide"),
    lambda: _binary_const_lhs_pattern("litert.div_const_lhs", "relax.divide"),
    lambda: _binary_const_rhs_pattern("litert.matmul_const_rhs", "relax.matmul"),
    lambda: _binary_const_lhs_pattern("litert.matmul_const_lhs", "relax.matmul"),
    _conv2d_const_rhs_pattern,

    lambda: _binary_pattern("litert.add", "relax.add"),
    lambda: _binary_pattern("litert.sub", "relax.subtract"),
    lambda: _binary_pattern("litert.mul", "relax.multiply"),
    lambda: _binary_pattern("litert.div", "relax.divide"),
    lambda: _binary_pattern("litert.matmul", "relax.matmul"),
    _conv2d_pattern,

    lambda: _unary_pattern("litert.relu", "relax.nn.relu"),
    lambda: _unary_pattern("litert.max_pool2d", "relax.nn.max_pool2d"),
    lambda: _unary_pattern("litert.avg_pool2d", "relax.nn.avg_pool2d"),
    _reshape_pattern,
    lambda: _reshape_like_pattern("litert.squeeze", "relax.squeeze"),
    lambda: _reshape_like_pattern("litert.expand_dims", "relax.expand_dims"),
    lambda: _reshape_like_pattern("litert.flatten", "relax.flatten"),
    lambda: _reshape_like_pattern("litert.batch_flatten", "relax.nn.batch_flatten"),
    lambda: _unary_pattern("litert.permute_dims", "relax.permute_dims"),
    lambda: _unary_pattern("litert.softmax", "relax.nn.softmax"),
    lambda: _unary_pattern("litert.sigmoid", "relax.sigmoid"),
    lambda: _unary_pattern("litert.neg", "relax.negative"),
]:
    _append_pattern(_litert_patterns, _make_pattern)

register_patterns(_litert_patterns)


def _substitute_local_constants(expr, subst_map):
    """Substitute local constant-bound Vars inside a small Relax expression.

    This intentionally handles only the expression forms needed by the LiteRT
    MVP tests: Var/DataflowVar, Call, Tuple, and TupleGetItem.
    """
    if not subst_map:
        return expr

    if isinstance(expr, relax.Var):
        return subst_map.get(expr, expr)

    if isinstance(expr, relax.Constant):
        return expr

    if isinstance(expr, relax.Call):
        new_args = [_substitute_local_constants(arg, subst_map) for arg in expr.args]

        struct_info_args = getattr(expr, "struct_info_args", None)
        if struct_info_args is None:
            struct_info_args = getattr(expr, "sinfo_args", None)
        if struct_info_args is None:
            struct_info_args = getattr(expr, "ty_args", None)

        return relax.Call(
            expr.op,
            new_args,
            expr.attrs,
            struct_info_args,
            expr.span,
        )

    if isinstance(expr, relax.Tuple):
        new_fields = [_substitute_local_constants(field, subst_map) for field in expr.fields]
        return relax.Tuple(new_fields, expr.span)

    if isinstance(expr, relax.TupleGetItem):
        new_tuple_value = _substitute_local_constants(expr.tuple_value, subst_map)
        return relax.TupleGetItem(new_tuple_value, expr.index, expr.span)

    # Keep other expression forms unchanged for now.
    return expr


def _make_function_like(func: relax.Function, new_body):
    """Create a new Relax Function while preserving the original function metadata."""
    return relax.Function(
        list(func.params),
        new_body,
        func.ret_ty,
        func.is_pure,
        func.attrs,
        func.span,
    )


def _inline_local_constants_in_function(func: relax.Function) -> relax.Function:
    """Inline local Constant bindings inside one Relax function.

    Converts:

        c = R.const(...)
        lv0 = R.add(x, c)

    into an equivalent form where uses of c are replaced by the Constant node:

        lv0 = R.add(x, R.const(...))

    This makes constants visible to FuseOpsByPattern and later to LiteRT codegen,
    so they can be embedded into the generated .tflite buffer instead of being
    passed as runtime inputs.
    """
    body = func.body

    if not isinstance(body, relax.SeqExpr):
        return func

    const_map = {}
    new_blocks = []

    for block in body.blocks:
        new_bindings = []

        for binding in block.bindings:
            if isinstance(binding, relax.VarBinding):
                new_value = _substitute_local_constants(binding.value, const_map)

                # If this binding only assigns a Constant to a Var, inline it
                # into later expressions and remove the binding.
                if isinstance(new_value, relax.Constant):
                    const_map[binding.var] = new_value
                    continue

                new_bindings.append(relax.VarBinding(binding.var, new_value))
            else:
                # This MVP pass focuses on local Constant VarBinding.
                new_bindings.append(binding)

        # Skip empty blocks created by removing constant-only bindings.
        if not new_bindings:
            continue

        if isinstance(block, relax.DataflowBlock):
            new_blocks.append(relax.DataflowBlock(new_bindings))
        else:
            new_blocks.append(relax.BindingBlock(new_bindings))

    new_body_expr = _substitute_local_constants(body.body, const_map)
    new_body = relax.SeqExpr(new_blocks, new_body_expr)

    return _make_function_like(func, new_body)


@tvm.ir.transform.module_pass(opt_level=0, name="InlineLocalConstantsForLiteRT")
class InlineLocalConstantsForLiteRT:
    """Inline local Relax Constant bindings before LiteRT pattern fusion."""

    def transform_module(self, mod: IRModule, ctx: tvm.transform.PassContext) -> IRModule:
        updated_funcs = {}

        for global_var, base_func in mod.functions.items():
            if isinstance(base_func, relax.Function):
                updated_funcs[global_var] = _inline_local_constants_in_function(base_func)
            else:
                updated_funcs[global_var] = base_func

        return IRModule(updated_funcs, attrs=mod.attrs)


def partition_for_litert(mod: IRModule) -> IRModule:
    """Partition Relax IRModule for LiteRT codegen.

    This pass:
    1. Inlines local Constant bindings so constants can be embedded into .tflite.
    2. Finds Relax subgraphs that match LiteRT-supported patterns.
    3. Wraps them into Composite functions.
    4. Merges adjacent Composite functions into Codegen="litert" regions.
    """
    patterns = get_patterns_with_prefix("litert")

    mod = InlineLocalConstantsForLiteRT()(mod)

    mod = FuseOpsByPattern(
        patterns,
        bind_constants=True,
        annotate_codegen=False,
    )(mod)

    mod = MergeCompositeFunctions()(mod)

    return mod