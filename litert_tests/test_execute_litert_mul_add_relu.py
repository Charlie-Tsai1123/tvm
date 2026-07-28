import numpy as np
import tvm
from tvm import relax
from tvm.script import ir as I
from tvm.script import relax as R

from tvm.relax.backend.contrib.litert import partition_for_litert


@I.ir_module
class Module:
    @R.function
    def main(
        x: R.Tensor((1, 4), dtype="float32"),
        y: R.Tensor((1, 4), dtype="float32"),
        z: R.Tensor((1, 4), dtype="float32"),
    ) -> R.Tensor((1, 4), dtype="float32"):
        with R.dataflow():
            lv0: R.Tensor((1, 4), dtype="float32") = R.multiply(x, y)
            lv1: R.Tensor((1, 4), dtype="float32") = R.add(lv0, z)
            lv2: R.Tensor((1, 4), dtype="float32") = R.nn.relu(lv1)
            R.output(lv2)
        return lv2


def main():
    dev = tvm.cpu()

    x_np = np.array([[1.0, 20.0, -3.0, -4.0]], dtype="float32")
    y_np = np.array([[10.0, -2.0, -5.0, 6.0]], dtype="float32")
    z_np = np.array([[1.0, 50.0, -20.0, 100.0]], dtype="float32")

    expected = np.maximum(x_np * y_np + z_np, 0.0)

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
    y = tvm.runtime.tensor(y_np, device=dev)
    z = tvm.runtime.tensor(z_np, device=dev)

    result = vm["main"](x, y, z)
    result_np = result.numpy()

    print("========== Result ==========")
    print(result_np)

    print("========== Expected ==========")
    print(expected)

    np.testing.assert_allclose(result_np, expected, rtol=1e-5, atol=1e-5)

    print("========== PASS ==========")
    print("TVM -> LiteRT mul-add-relu execution succeeded.")


if __name__ == "__main__":
    main()
