import numpy as np
import tvm
from tvm import relax
from tvm.script import ir as I
from tvm.script import relax as R

from tvm.relax.backend.contrib.litert import partition_for_litert


@I.ir_module
class Module:
    @R.function
    def main(x: R.Tensor((1, 4), dtype="float32")) -> R.Tensor((1, 4), dtype="float32"):
        with R.dataflow():
            lv0: R.Tensor((1, 4), dtype="float32") = R.nn.relu(x)
            R.output(lv0)
        return lv0


def main():
    dev = tvm.cpu()

    x_np = np.array([[1.0, 20.0, -3.0, -4.0]], dtype="float32")
    expected = np.maximum(x_np, 0.0)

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
    import os
    from tvm.support import ndk

    target = tvm.target.Target({
        "kind": "llvm",
        "mtriple": "aarch64-none-linux-android29",
    })

    ex = relax.build(mod, target=target)

    android_export_path = "/tmp/relu_only_litert_android.so"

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
    print("TVM -> LiteRT relu-only execution succeeded.")


if __name__ == "__main__":
    main()
