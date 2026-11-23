add_library(pam_infer_core STATIC
  src/common.cpp src/tensor.cu src/safetensors.cpp src/trt.cpp src/kernels.cu src/parity.cpp src/abi.cpp)
target_include_directories(pam_infer_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(pam_infer_core PUBLIC CUDA::cudart CUDA::cublas CUDA::nvjpeg nvinfer)
target_compile_options(pam_infer_core PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--use_fast_math -O3> $<$<COMPILE_LANGUAGE:CXX>:-O2 -Wall>)
add_executable(core_test tests/core_test.cpp)
target_link_libraries(core_test pam_infer_core)
