import tvm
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


mod = partition_for_litert(TestModule)

print("========== Partitioned Module ==========")
print(mod.script())

print("========== RunCodegen ==========")
mod = RunCodegen()(mod)

print("========== After RunCodegen ==========")
print(mod.script())