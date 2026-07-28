#!/usr/bin/env bash
set -e

DEVICE_DIR=/data/local/tmp/tvm_litert_test
LITERT_DIR=/tmp/litert_2_1_6

adb shell "mkdir -p ${DEVICE_DIR}"

adb push "${LITERT_DIR}/libLiteRt.so" \
  "${DEVICE_DIR}/libLiteRt.so"

adb push "${LITERT_DIR}/libLiteRtClGlAccelerator.so" \
  "${DEVICE_DIR}/libLiteRtClGlAccelerator.so"

adb shell "cd ${DEVICE_DIR} && ls -lh libLiteRt.so libLiteRtClGlAccelerator.so"