add_library(pam_infer_core STATIC
  src/common.cpp src/tensor.cu src/safetensors.cpp src/ops.cu src/kernels.cu src/parity.cpp src/abi.cpp)
target_include_directories(pam_infer_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
# 의존성: CUDA 런타임 + nvJPEG(프레임 디코드, 직접 구현으로 바꿀 때까지)
target_link_libraries(pam_infer_core PUBLIC CUDA::cudart CUDA::nvjpeg)
target_compile_options(pam_infer_core PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-O3 -lineinfo> $<$<COMPILE_LANGUAGE:CXX>:-O2 -Wall>)
add_executable(core_test tests/core_test.cpp)
target_link_libraries(core_test pam_infer_core)
