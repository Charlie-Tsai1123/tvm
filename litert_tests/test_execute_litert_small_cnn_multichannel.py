import os
import numpy as np

import tvm
from tvm import relax
from tvm.script import ir as I
from tvm.script import relax as R

from tvm.relax.backend.contrib.litert import partition_for_litert


@I.ir_module
class SmallCNNMultiChannel:
    @R.function
    def main(x: R.Tensor((1, 4, 4, 1), dtype="float32")) -> R.Tensor((1, 3), dtype="float32"):
        # Two output filters:
        # filter 0 = all +1
        # filter 1 = all -1
        W_conv = R.const(
            np.stack(
                [
                    np.ones((3, 3, 1), dtype="float32"),
                    -np.ones((3, 3, 1), dtype="float32"),
                ],
                axis=0,
            ),
            dtype="float32",
        )

        # After conv+relu+pool:
        # channel 0 -> 99
        # channel 1 -> 0
        # flatten -> [99, 0]
        W_fc = R.const(
            np.array(
                [
                    [1.0, 0.0, -1.0],
                    [0.0, 2.0, 1.0],
                ],
                dtype="float32",
            ),
            dtype="float32",
        )

        b_fc = R.const(
            np.array([[0.0, 1.0, 2.0]], dtype="float32"),
            dtype="float32",
        )

        with R.dataflow():
            y0: R.Tensor((1, 2, 2, 2), dtype="float32") = R.nn.conv2d(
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

            y1: R.Tensor((1, 2, 2, 2), dtype="float32") = R.nn.relu(y0)

            y2: R.Tensor((1, 1, 1, 2), dtype="float32") = R.nn.max_pool2d(
                y1,
                pool_size=(2, 2),
                strides=(2, 2),
                dilation=(1, 1),
                padding=(0, 0, 0, 0),
                ceil_mode=False,
                layout="NHWC",
                out_layout="NHWC",
            )

            y3: R.Tensor((1, 2), dtype="float32") = R.reshape(y2, (1, 2))
            y4: R.Tensor((1, 3), dtype="float32") = R.matmul(y3, W_fc)
            y5: R.Tensor((1, 3), dtype="float32") = R.add(y4, b_fc)
            y6: R.Tensor((1, 3), dtype="float32") = R.nn.softmax(y5, axis=-1)

            R.output(y6)

        return y6


def main():
    mod = SmallCNNMultiChannel

    x_np = np.arange(1, 17, dtype="float32").reshape(1, 4, 4, 1)

    # conv filter 0 gives [54, 63, 90, 99] -> pool = 99
    # conv filter 1 gives negative values -> relu = 0 -> pool = 0
    # flatten = [99, 0]
    # logits = [99, 1, -97]
    # softmax is effectively [1, 0, 0]
    expected = np.array([[1.0, 0.0, 0.0]], dtype="float32")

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

    android_export_path = "/tmp/small_cnn_multichannel_litert_android.so"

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
