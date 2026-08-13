import os
import sys
import numpy as np

import tvm
from tvm import rpc
from tvm import relax


def get_case(model_name):
    if "small_cnn_multichannel" in model_name:
        x_np = np.arange(1, 17, dtype="float32").reshape(1, 4, 4, 1)
        expected = np.array([[1.0, 0.0, 0.0]], dtype="float32")
        return x_np, expected

    if "small_cnn_softmax" in model_name:
        x_np = np.arange(1, 17, dtype="float32").reshape(1, 4, 4, 1)
        expected = np.array([[1.0, 0.0]], dtype="float32")
        return x_np, expected

    if "small_cnn_logits" in model_name:
        x_np = np.arange(1, 17, dtype="float32").reshape(1, 4, 4, 1)
        expected = np.array([[199.0, -96.0]], dtype="float32")
        return x_np, expected

    if "reshape_only" in model_name:
        x_np = np.array([[[[1.0, 2.0], [3.0, 4.0]]]], dtype="float32")
        expected = np.array([[1.0, 2.0, 3.0, 4.0]], dtype="float32")
        return x_np, expected

    if "max_pool2d_only" in model_name:
        x_np = np.arange(1, 17, dtype="float32").reshape(1, 4, 4, 1)
        expected = np.array(
            [[[[6.0], [8.0]], [[14.0], [16.0]]]],
            dtype="float32",
        )
        return x_np, expected

    if "conv2d_relu_max_pool2d_reshape" in model_name:
        x_np = np.arange(1, 17, dtype="float32").reshape(1, 4, 4, 1)
        expected = np.array([[99.0]], dtype="float32")
        return x_np, expected

    if "conv2d_relu_max_pool2d" in model_name:
        x_np = np.arange(1, 17, dtype="float32").reshape(1, 4, 4, 1)
        expected = np.array([[[[99.0]]]], dtype="float32")
        return x_np, expected

    if "conv2d_relu" in model_name:
        x_np = np.arange(1, 17, dtype="float32").reshape(1, 4, 4, 1)
        expected = np.zeros((1, 2, 2, 1), dtype="float32")
        return x_np, expected

    if "conv2d_only" in model_name:
        x_np = np.arange(1, 17, dtype="float32").reshape(1, 4, 4, 1)
        expected = np.array(
            [[[[54.0], [63.0]], [[90.0], [99.0]]]],
            dtype="float32",
        )
        return x_np, expected

    if "two_layer_mlp" in model_name:
        x_np = np.array([[1.0, 2.0, -1.0]], dtype="float32")
        expected = np.array([[97.0, 92.0]], dtype="float32")
        return x_np, expected

    if "relu_only" in model_name:
        x_np = np.array([[1.0, -2.0, 3.0, -4.0]], dtype="float32")
        expected = np.array([[1.0, 0.0, 3.0, 0.0]], dtype="float32")
        return x_np, expected

    raise RuntimeError(f"unknown model case: {model_name}")


def run_vm(vm, x):
    print("========== VM methods ==========")
    methods = [m for m in dir(vm) if "input" in m or "invoke" in m or "output" in m]
    for m in methods:
        print(m)

    print("========== Run main by stateful API ==========")

    # Preferred path for Relax VM.
    if hasattr(vm, "set_input") and hasattr(vm, "invoke_stateful"):
        vm.set_input("main", x)
        vm.invoke_stateful("main")

        if hasattr(vm, "get_output"):
            try:
                return vm.get_output("main", 0)
            except TypeError:
                return vm.get_output("main")

        if hasattr(vm, "get_outputs"):
            return vm.get_outputs("main")

    # Fallback to direct call.
    print("stateful API not available, fallback to vm['main'](x)")
    return vm["main"](x)


def main():
    if len(sys.argv) != 2:
        print("usage: python litert_tests/rpc_run_litert_vm.py /tmp/model_android.so")
        sys.exit(1)

    local_model_path = sys.argv[1]
    model_name = os.path.basename(local_model_path)

    print("========== Connect RPC ==========")
    remote = rpc.connect("127.0.0.1", 9090)
    dev = remote.cpu(0)

    print("remote =", remote)
    print("dev =", dev)

    print("========== Upload model ==========")
    remote.upload(local_model_path)
    print("uploaded:", model_name)

    print("========== Load remote module ==========")
    mod = remote.load_module(model_name)
    print("loaded:", mod)

    print("========== Create VM ==========")
    vm = relax.VirtualMachine(mod, dev)

    x_np, expected = get_case(model_name)
    x = tvm.runtime.tensor(x_np, device=dev)

    print("x type =", type(x))
    print("x =", x)

    print("input =", x_np.reshape(-1))
    print("expected =", expected.reshape(-1))

    out = run_vm(vm, x)

    print("out type =", type(out))
    out_np = out.numpy()

    print("========== Result ==========")
    print("output =", out_np.reshape(-1))

    if not np.allclose(out_np, expected, rtol=1e-5, atol=1e-5):
        print("FAIL")
        print("expected =", expected.reshape(-1))
        print("actual   =", out_np.reshape(-1))
        sys.exit(2)

    print("PASS")


if __name__ == "__main__":
    main()
