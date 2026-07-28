import numpy as np
import tvm
from tvm import relax
from tvm.script import ir as I
from tvm.script import relax as R

from tvm.relax.backend.contrib.litert import partition_for_litert


@I.ir_module
class Module:
    @R.function
    def main(x: R.Tensor((1, 4), dtype="float16")) -> R.Tensor((1, 4), dtype="float16"):
        with R.dataflow():
            lv0: R.Tensor((1, 4), dtype="float16") = R.nn.relu(x)
            R.output(lv0)
        return lv0


def main():
    print("========== Partition ==========")
    mod = partition_for_litert(Module)
    print(mod.script())

    print("========== RunCodegen ==========")
    try:
        mod = relax.transform.RunCodegen()(mod)
    except Exception as e:
        print("========== Expected failure ==========")
        print(type(e).__name__)
        print(e)
        return

    raise RuntimeError("Expected LiteRT codegen to reject float16, but RunCodegen succeeded.")


if __name__ == "__main__":
    main()
