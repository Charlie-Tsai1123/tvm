import numpy as np
import tvm
from tvm import relax
from tvm.script import ir as I
from tvm.script import relax as R

from tvm.relax.backend.contrib.litert import partition_for_litert


weight_np = np.array(
    [
        [1.0, -2.0, 3.0, -4.0],
        [5.0, -6.0, 7.0, -8.0],
        [9.0, -10.0, 11.0, -12.0],
    ],
    dtype="float32",
)

bias_np = np.array([[1.0, 2.0, -10.0, 20.0]], dtype="float32")


@I.ir_module
class Module:
    @R.function
    def main(x: R.Tensor((1, 3), dtype="float32")) -> R.Tensor((1, 4), dtype="float32"):
        with R.dataflow():
            w: R.Tensor((3, 4), dtype="float32") = R.const(weight_np, "float32")
            b: R.Tensor((1, 4), dtype="float32") = R.const(bias_np, "float32")
            lv0: R.Tensor((1, 4), dtype="float32") = R.matmul(x, w)
            lv1: R.Tensor((1, 4), dtype="float32") = R.add(lv0, b)
            lv2: R.Tensor((1, 4), dtype="float32") = R.nn.relu(lv1)
            R.output(lv2)
        return lv2


def main():
    dev = tvm.cpu()

    x_np = np.array([[1.0, 2.0, -1.0]], dtype="float32")
    expected = np.maximum(x_np @ weight_np + bias_np, 0.0)

    print("========== Original Module ==========")
    print(Module.script())

    print("========== Partition ==========")
    mod = partition_for_litert(Module)
    print(mod.script())

    print("========== RunCodegen ==========")
    mod = relax.transform.RunCodegen()(mod)
    print(mod.script())

    print("========== relax.build ==========")
    ex = relax.build(mod, target="llvm")

    print("========== Create VM ==========")
    vm = relax.VirtualMachine(ex, dev)

    print("========== Run VM main ==========")
    x = tvm.runtime.tensor(x_np, device=dev)
    # result = vm["main"](x)
    # result_np = result.numpy()
    result_np = None

    for i in range(3):
        print(f"========== Run {i} ==========")
        result = vm["main"](x)
        result_np = result.numpy()
        print(result_np)

    print("========== Result ==========")
    print(result_np)

    print("========== Expected ==========")
    print(expected)

    np.testing.assert_allclose(result_np, expected, rtol=1e-5, atol=1e-5)

    print("========== PASS ==========")
    print("TVM -> LiteRT matmul+bias+relu execution succeeded.")


if __name__ == "__main__":
    main()
