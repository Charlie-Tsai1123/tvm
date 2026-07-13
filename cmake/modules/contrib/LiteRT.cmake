# Licensed to the Apache Software Foundation (ASF) under one
# or more contributor license agreements.

if(USE_LITERT_CODEGEN OR USE_LITERT_RUNTIME)
  message(STATUS "Build with contrib.litert")

  set(LITERT_ROOT ${CMAKE_SOURCE_DIR}/3rdparty/LiteRT)

  if(ANDROID)
    set(LITERT_BUILD_DIR
        ${LITERT_ROOT}/litert/cmake_build_android_arm64_cpu
        CACHE PATH "LiteRT Android build directory")
  else()
    set(LITERT_BUILD_DIR
        ${LITERT_ROOT}/litert/cmake_build_cpu
        CACHE PATH "LiteRT host build directory")
  endif()

  set(LITERT_LIB ${LITERT_BUILD_DIR}/c/libLiteRt.so)

  include_directories(SYSTEM ${LITERT_ROOT})
  include_directories(SYSTEM ${LITERT_BUILD_DIR}/include)

  list(APPEND TVM_RUNTIME_LINKER_LIBS ${LITERT_LIB})
endif()

if(USE_LITERT_CODEGEN)
  message(STATUS "Build with contrib.litert codegen")

  include_directories(SYSTEM ${CMAKE_SOURCE_DIR}/3rdparty/litert/tflite_schema)

  tvm_file_glob(GLOB COMPILER_LITERT_SRCS
    src/relax/backend/contrib/litert/*.cc
  )
  list(APPEND COMPILER_SRCS ${COMPILER_LITERT_SRCS})
endif()

if(USE_LITERT_RUNTIME)
  message(STATUS "Build with contrib.litert runtime")

  set(RUNTIME_LITERT_SRCS
    src/runtime/extra/contrib/litert/litert_runtime.cc
  )
  list(APPEND RUNTIME_SRCS ${RUNTIME_LITERT_SRCS})
endif()