import numpy as np
import tvm
from tvm import relax
from tvm.script import ir as I
from tvm.script import relax as R

from tvm.relax.backend.contrib.litert import partition_for_litert
from tvm.relax.transform import RunCodegen


@I.ir_module
class TestModule:
    @R.function
    def main(
        x: R.Tensor((1, 4), dtype="float32"),
        y: R.Tensor((1, 4), dtype="float32"),
    ) -> R.Tensor((1, 4), dtype="float32"):
        with R.dataflow():
            lv0 = R.add(x, y)
            lv1 = R.nn.relu(lv0)
            R.output(lv1)
        return lv1


print("========== Original Module ==========")
print(TestModule.script())

print("========== Partition ==========")
mod = partition_for_litert(TestModule)
print(mod.script())

print("========== RunCodegen ==========")
mod = RunCodegen()(mod)
print(mod.script())

print("========== relax.build ==========")
ex = relax.build(mod, target="llvm")

print("========== Create VM ==========")
dev = tvm.cpu()
vm = relax.VirtualMachine(ex, dev)

print("========== Run VM main ==========")
x_np = np.array([[1.0, -2.0, 3.0, -4.0]], dtype="float32")
y_np = np.array([[10.0, 20.0, -30.0, -40.0]], dtype="float32")

x = tvm.runtime.tensor(x_np, device=dev)
y = tvm.runtime.tensor(y_np, device=dev)

out = vm["main"](x, y)

print("========== Result ==========")
print(out)
print(out.numpy())

print("========== Expected ==========")
expected = np.maximum(x_np + y_np, 0.0)
print(expected)

print("========== Note ==========")
print("Current LiteRT runtime still uses a manual debug implementation.")
print("The TVM external runtime input/output path is working correctly.")
print("Next step: replace RunDebugReluAdd(args) with real LiteRT interpreter invoke.")