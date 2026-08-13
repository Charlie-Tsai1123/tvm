import os
import numpy as np

import tvm
from tvm import relax
from tvm.script import ir as I
from tvm.script import relax as R

from tvm.relax.backend.contrib.litert import partition_for_litert


@I.ir_module
class SmallCNNSoftmax:
    @R.function
    def main(x: R.Tensor((1, 4, 4, 1), dtype="float32")) -> R.Tensor((1, 2), dtype="float32"):
        W_conv = R.const(
            np.ones((1, 3, 3, 1), dtype="float32"),
            dtype="float32",
        )

        W_fc = R.const(
            np.array([[2.0, -1.0]], dtype="float32"),
            dtype="float32",
        )

        b_fc = R.const(
            np.array([[1.0, 3.0]], dtype="float32"),
            dtype="float32",
        )

        with R.dataflow():
            y0: R.Tensor((1, 2, 2, 1), dtype="float32") = R.nn.conv2d(
                x,
                W_conv,
                strides=(1, 1),
                padding=(0, 0, 0, 0),
                dilation=(1, 1),
                groups=1,
                data_layout="NHWC",
                kernel_layout="OHWI",
                out_layout="NHWC",
                out_dtype="float32",
            )

            y1: R.Tensor((1, 2, 2, 1), dtype="float32") = R.nn.relu(y0)

            y2: R.Tensor((1, 1, 1, 1), dtype="float32") = R.nn.max_pool2d(
                y1,
                pool_size=(2, 2),
                strides=(2, 2),
                dilation=(1, 1),
                padding=(0, 0, 0, 0),
                ceil_mode=False,
                layout="NHWC",
                out_layout="NHWC",
            )

            y3: R.Tensor((1, 1), dtype="float32") = R.reshape(y2, (1, 1))
            y4: R.Tensor((1, 2), dtype="float32") = R.matmul(y3, W_fc)
            y5: R.Tensor((1, 2), dtype="float32") = R.add(y4, b_fc)
            y6: R.Tensor((1, 2), dtype="float32") = R.nn.softmax(y5, axis=-1)

            R.output(y6)

        return y6


def main():
    mod = SmallCNNSoftmax

    x_np = np.arange(1, 17, dtype="float32").reshape(1, 4, 4, 1)

    # logits = [199, -96]
    # softmax difference is 295, so float32 result is effectively [1, 0].
    expected = np.array([[1.0, 0.0]], dtype="float32")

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

    android_export_path = "/tmp/small_cnn_softmax_litert_android.so"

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
