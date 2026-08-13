import os
import numpy as np

import tvm
from tvm import relax
from tvm.script import ir as I
from tvm.script import relax as R

from tvm.relax.backend.contrib.litert import partition_for_litert


@I.ir_module
class ReshapeOnly:
    @R.function
    def main(x: R.Tensor((1, 1, 2, 2), dtype="float32")) -> R.Tensor((1, 4), dtype="float32"):
        with R.dataflow():
            y: R.Tensor((1, 4), dtype="float32") = R.reshape(x, (1, 4))
            R.output(y)
        return y


def main():
    mod = ReshapeOnly

    x_np = np.array([[[[1.0, 2.0], [3.0, 4.0]]]], dtype="float32")
    expected = np.array([[1.0, 2.0, 3.0, 4.0]], dtype="float32")

    print("========== Original Relax IR ==========")
    print(mod)

    print("========== Partition for LiteRT ==========")
    mod = partition_for_litert(mod)
    print(mod)

    print("========== RunCodegen ==========")
    mod = relax.transform.RunCodegen()(mod)
    print(mod)

    print("========== Export Android VM executable ==========")
    target = tvm.target.Target({
        "kind": "llvm",
        "mtriple": "aarch64-none-linux-android29",
    })

    ex = relax.build(mod, target=target)

    from tvm.support import ndk

    android_export_path = "/tmp/reshape_only_litert_android.so"

    print("TVM_NDK_CC =", os.environ.get("TVM_NDK_CC"))
    ex.export_library(
        android_export_path,
        fcompile=ndk.create_shared,
        options=[
            "-shared",
            "-fPIC",
            "-lm",
            "-ldl",
            "-latomic",
        ],
    )

    print("exported:", android_export_path)
    print("input =", x_np.reshape(-1))
    print("expected =", expected.reshape(-1))


if __name__ == "__main__":
    main()
