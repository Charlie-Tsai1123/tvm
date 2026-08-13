import os
import numpy as np

import tvm
from tvm import relax
from tvm.script import ir as I
from tvm.script import relax as R

from tvm.relax.backend.contrib.litert import partition_for_litert


@I.ir_module
class Conv2DOnly:
    @R.function
    def main(x: R.Tensor((1, 4, 4, 1), dtype="float32")) -> R.Tensor((1, 2, 2, 1), dtype="float32"):
        W = R.const(
            np.ones((1, 3, 3, 1), dtype="float32"),
            dtype="float32",
        )

        with R.dataflow():
            y: R.Tensor((1, 2, 2, 1), dtype="float32") = R.nn.conv2d(
                x,
                W,
                strides=(1, 1),
                padding=(0, 0, 0, 0),
                dilation=(1, 1),
                groups=1,
                data_layout="NHWC",
                kernel_layout="OHWI",
                out_layout="NHWC",
                out_dtype="float32",
            )
            R.output(y)

        return y


def main():
    mod = Conv2DOnly

    x_np = np.arange(1, 17, dtype="float32").reshape(1, 4, 4, 1)
    expected = np.array(
        [[[[54.0], [63.0]], [[90.0], [99.0]]]],
        dtype="float32",
    )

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

    android_export_path = "/tmp/conv2d_only_litert_android.so"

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
