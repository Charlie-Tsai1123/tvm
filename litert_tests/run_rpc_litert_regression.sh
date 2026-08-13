#!/usr/bin/env bash
set -e

cd ~/tvm
source setup_tvm.sh

MODELS=(
  /tmp/two_layer_mlp_litert_android.so
  /tmp/conv2d_only_litert_android.so
  /tmp/conv2d_relu_litert_android.so
  /tmp/max_pool2d_only_litert_android.so
  /tmp/reshape_only_litert_android.so
  /tmp/conv2d_relu_max_pool2d_litert_android.so
  /tmp/conv2d_relu_max_pool2d_reshape_litert_android.so
  /tmp/small_cnn_logits_litert_android.so
  /tmp/small_cnn_softmax_litert_android.so
  /tmp/small_cnn_multichannel_litert_android.so
)

echo "========== LiteRT Android RPC Regression =========="
date
echo

for model in "${MODELS[@]}"; do
  echo
  echo "=================================================="
  echo "Running: $model"
  echo "=================================================="

  if [ ! -f "$model" ]; then
    echo "SKIP: model file not found: $model"
    continue
  fi

  python litert_tests/rpc_run_litert_vm.py "$model"
done

echo
echo "========== ALL AVAILABLE TESTS PASSED =========="
