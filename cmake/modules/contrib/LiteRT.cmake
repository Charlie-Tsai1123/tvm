# Licensed to the Apache Software Foundation (ASF) under one
# or more contributor license agreements.

if(USE_LITERT_CODEGEN)
  message(STATUS "Build with contrib.litert codegen")
  tvm_file_glob(GLOB COMPILER_LITERT_SRCS src/relax/backend/contrib/litert/*.cc)
  list(APPEND COMPILER_SRCS ${COMPILER_LITERT_SRCS})
endif()