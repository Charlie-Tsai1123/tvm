import numpy as np
import tvm
from tvm import relax
from tvm.script import ir as I
from tvm.script import relax as R

from tvm.relax.backend.contrib.litert import partition_for_litert


const_np = np.array([[10.0, 20.0, -30.0, -40.0]], dtype="float32")


@I.ir_module
class Module:
    @R.function
    def main(x: R.Tensor((1, 4), dtype="float32")) -> R.Tensor((1, 4), dtype="float32"):
        with R.dataflow():
            c: R.Tensor((1, 4), dtype="float32") = R.const(const_np, "float32")
            lv0: R.Tensor((1, 4), dtype="float32") = R.add(x, c)
            lv1: R.Tensor((1, 4), dtype="float32") = R.nn.relu(lv0)
            R.output(lv1)
        return lv1


def main():
    dev = tvm.cpu()

    x_np = np.array([[1.0, -2.0, 3.0, -4.0]], dtype="float32")
    expected = np.maximum(x_np + const_np, 0.0)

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
    result = vm["main"](x)
    result_np = result.numpy()

    print("========== Result ==========")
    print(result_np)

    print("========== Expected ==========")
    print(expected)

    np.testing.assert_allclose(result_np, expected, rtol=1e-5, atol=1e-5)

    print("========== PASS ==========")
    print("TVM -> LiteRT bound-constant-relu execution succeeded.")


if __name__ == "__main__":
    main()
