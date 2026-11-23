# DA3 여러 시점(DA3-LARGE · DA3-GIANT) C++/CUDA 추론. infer/CMakeLists.txt 의 하위 폴더로도, 혼자서도 빌드된다:
#   cmake -S infer/da3mv -B infer/da3mv/build -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.8/bin/nvcc && cmake --build infer/da3mv/build -j
cmake_minimum_required(VERSION 3.22)
if(NOT DEFINED PROJECT_NAME)
  project(pam_da3mv LANGUAGES CXX CUDA)
  set(CMAKE_CXX_STANDARD 17)
  set(CMAKE_CUDA_STANDARD 17)
  set(CMAKE_CUDA_ARCHITECTURES 120)
  set(CMAKE_POSITION_INDEPENDENT_CODE ON)
  if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
  endif()
  find_package(CUDAToolkit REQUIRED)
endif()

# 엔진(core 와 무관): 신경망 · 커널 · 자세 정규화 · C ABI(da3mv.h)
add_library(da3mv_engine STATIC src/net.cu src/kernels.cu src/gemm.cu src/engine.cpp src/abi.cpp)
target_include_directories(da3mv_engine PUBLIC include src)
target_link_libraries(da3mv_engine PUBLIC CUDA::cudart)
target_compile_options(da3mv_engine PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-O3 --expt-relaxed-constexpr> $<$<COMPILE_LANGUAGE:CXX>:-O2 -Wall>)

# pam-infer core 에 "da3mv" 로 등록(core 가 같은 빌드에 있을 때). Rust pam-infer-sys 가 whole-archive 로 링크
if(TARGET pam_infer_core)
  add_library(pam_da3mv STATIC src/register.cpp $<TARGET_OBJECTS:da3mv_engine>)
  target_include_directories(pam_da3mv PRIVATE include src)
  target_link_libraries(pam_da3mv PUBLIC pam_infer_core CUDA::cudart)
endif()

foreach(t da3mv_parity da3mv_bench da3mv_run da3mv_kbench)
  if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/tools/${t}.cpp)
    add_executable(${t} tools/${t}.cpp)
    target_link_libraries(${t} PRIVATE da3mv_engine)
  endif()
endforeach()
