# Licensed to the Apache Software Foundation (ASF) under one
# or more contributor license agreements.

"""LiteRT BYOC integration for Relax.

This file defines Relax graph patterns that can be offloaded to LiteRT.

Initial MVP:
- relax.add       -> litert.add
- relax.multiply  -> litert.mul
- relax.nn.relu   -> litert.relu
"""

from tvm.ir import IRModule
from tvm.relax.dpl.pattern import (
    DFPattern,
    is_op,
    wildcard,
)
from tvm.relax.transform import FuseOpsByPattern, MergeCompositeFunctions

from ..pattern_registry import get_patterns_with_prefix, register_patterns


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


register_patterns(
    [
        _binary_pattern("litert.add", "relax.add"),
        _binary_pattern("litert.mul", "relax.multiply"),
        _unary_pattern("litert.relu", "relax.nn.relu"),
    ]
)


def partition_for_litert(mod: IRModule) -> IRModule:
    """Partition Relax IRModule for LiteRT codegen.

    This pass:
    1. Finds Relax subgraphs that match LiteRT-supported patterns.
    2. Wraps them into Composite functions.
    3. Merges adjacent Composite functions into Codegen="litert" regions.

    Parameters
    ----------
    mod : IRModule
        Input Relax IRModule.

    Returns
    -------
    mod : IRModule
        Partitioned IRModule.
    """
    patterns = get_patterns_with_prefix("litert")

    mod = FuseOpsByPattern(
        patterns,
        bind_constants=False,
        annotate_codegen=False,
    )(mod)

    mod = MergeCompositeFunctions()(mod)

    return mod