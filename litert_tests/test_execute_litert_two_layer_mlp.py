import numpy as np
import tvm
from tvm import relax
from tvm.script import ir as I
from tvm.script import relax as R

from tvm.relax.backend.contrib.litert import partition_for_litert


w1_np = np.array(
    [
        [1.0, -2.0, 3.0, -4.0],
        [5.0, -6.0, 7.0, -8.0],
        [9.0, -10.0, 11.0, -12.0],
    ],
    dtype="float32",
)

b1_np = np.array([[1.0, 2.0, -10.0, 20.0]], dtype="float32")

w2_np = np.array(
    [
        [1.0, 2.0],
        [3.0, 4.0],
        [5.0, 6.0],
        [7.0, 8.0],
    ],
    dtype="float32",
)

b2_np = np.array([[10.0, -10.0]], dtype="float32")


@I.ir_module
class Module:
    @R.function
    def main(x: R.Tensor((1, 3), dtype="float32")) -> R.Tensor((1, 2), dtype="float32"):
        with R.dataflow():
            w1: R.Tensor((3, 4), dtype="float32") = R.const(w1_np, "float32")
            b1: R.Tensor((1, 4), dtype="float32") = R.const(b1_np, "float32")
            w2: R.Tensor((4, 2), dtype="float32") = R.const(w2_np, "float32")
            b2: R.Tensor((1, 2), dtype="float32") = R.const(b2_np, "float32")

            lv0: R.Tensor((1, 4), dtype="float32") = R.matmul(x, w1)
            lv1: R.Tensor((1, 4), dtype="float32") = R.add(lv0, b1)
            lv2: R.Tensor((1, 4), dtype="float32") = R.nn.relu(lv1)

            lv3: R.Tensor((1, 2), dtype="float32") = R.matmul(lv2, w2)
            lv4: R.Tensor((1, 2), dtype="float32") = R.add(lv3, b2)
            lv5: R.Tensor((1, 2), dtype="float32") = R.nn.relu(lv4)

            R.output(lv5)
        return lv5


def main():
    dev = tvm.cpu()

    x_np = np.array([[1.0, 2.0, -1.0]], dtype="float32")

    h = np.maximum(x_np @ w1_np + b1_np, 0.0)
    expected = np.maximum(h @ w2_np + b2_np, 0.0)

    print("========== Original Module ==========")
    print(Module.script())

    print("========== Partition ==========")
    mod = partition_for_litert(Module)
    print(mod.script())

    print("========== RunCodegen ==========")
    mod = relax.transform.RunCodegen()(mod)
    print(mod.script())

    print("========== relax.build ==========")
    # ex = relax.build(mod, target="llvm")
    target = tvm.target.Target({
        "kind": "llvm",
        "mtriple": "aarch64-none-linux-android29",
    })
    ex = relax.build(mod, target=target)

    import os
    from tvm.support import ndk

    target = tvm.target.Target({
        "kind": "llvm",
        "mtriple": "aarch64-none-linux-android29",
    })

    ex = relax.build(mod, target=target)

    android_export_path = "/tmp/two_layer_mlp_litert_android.so"

    print("========== Export Android VM executable ==========")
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

    return

    print("========== VM executable type ==========")

    print(type(ex))

    print("========== VM executable dir ==========")
    for name in dir(ex):
        if (
            "save" in name.lower()
            or "export" in name.lower()
            or "byte" in name.lower()
            or "file" in name.lower()
            or "module" in name.lower()
        ):
            print(name)

    print("========== Create VM ==========")
    vm = relax.VirtualMachine(ex, dev)

    print("========== Run VM main ==========")
    x = tvm.runtime.tensor(x_np, device=dev)
    result = vm["main"](x)
    result_np = result.numpy()

    print("========== Result ==========")
    print(result_np)

    print("========== Expected ==========")
    print(expected)

    np.testing.assert_allclose(result_np, expected, rtol=1e-5, atol=1e-5)

    print("========== PASS ==========")
    print("TVM -> LiteRT two-layer MLP execution succeeded.")


if __name__ == "__main__":
    main()
