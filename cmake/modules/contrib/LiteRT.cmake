# Licensed to the Apache Software Foundation (ASF) under one
# or more contributor license agreements.

if(USE_LITERT_CODEGEN)
  message(STATUS "Build with contrib.litert codegen")

  set(LITERT_ROOT ${CMAKE_SOURCE_DIR}/3rdparty/LiteRT)
  set(LITERT_BUILD_DIR ${LITERT_ROOT}/litert/cmake_build_cpu)
  set(LITERT_LIB ${LITERT_BUILD_DIR}/c/libLiteRt.so)

  include_directories(SYSTEM ${CMAKE_SOURCE_DIR}/3rdparty/litert/tflite_schema)
  include_directories(SYSTEM ${LITERT_ROOT})
  include_directories(SYSTEM ${LITERT_BUILD_DIR}/include)

  tvm_file_glob(GLOB COMPILER_LITERT_SRCS
    src/relax/backend/contrib/litert/*.cc
  )
  list(APPEND COMPILER_SRCS ${COMPILER_LITERT_SRCS})

  set(RUNTIME_LITERT_SRCS
    src/runtime/extra/contrib/litert/litert_runtime.cc
  )
  list(APPEND RUNTIME_SRCS ${RUNTIME_LITERT_SRCS})

  list(APPEND TVM_LINKER_LIBS ${LITERT_LIB})
  list(APPEND TVM_RUNTIME_LINKER_LIBS ${LITERT_LIB})
endif()