cmake_minimum_required(VERSION 3.22)
# 기본은 Release (윈도우 CMake 는 비워 두면 Debug 로 잡는다)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "빌드 종류")
endif()
project(pamphys LANGUAGES CXX CUDA)

# 빌드 결과는 작업 공간 target/ 아래 (pam 규칙): cmake -B ../target/physics -S .
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES 120)
endif()

# MuJoCo 4.0.1 (skillarm 과 같은 라이브러리). 윈도우: 공식 배포 zip 을 푼 폴더
if(WIN32)
  set(MUJOCO_DIR "$ENV{USERPROFILE}/mujoco-4.0.1" CACHE PATH "MuJoCo 4.0.1 (공식 윈도우 배포)")
  set(MUJOCO_LIB "${MUJOCO_DIR}/lib/mujoco.lib")
  set(MUJOCO_DLL "${MUJOCO_DIR}/bin/mujoco.dll")
else()
  set(MUJOCO_DIR "$ENV{HOME}/skillarm/third_party/mujoco" CACHE PATH "MuJoCo 4.0.1 (skillarm 과 같은 라이브러리)")
  set(MUJOCO_LIB "${MUJOCO_DIR}/lib/libmujoco.so")
endif()

# 부동소수 순서를 MuJoCo 와 같게: FMA 합치기 금지, 빠른 수학 금지
if(MSVC)
  set(CMAKE_CXX_FLAGS_RELEASE "/O2 /Ob2 /DNDEBUG /fp:precise")
  set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -fmad=false --expt-relaxed-constexpr -Xcompiler=/fp:precise -Xcompiler=/utf-8")
  add_compile_options($<$<COMPILE_LANGUAGE:CXX>:/utf-8>)
  add_compile_definitions(_USE_MATH_DEFINES)
else()
  set(CMAKE_CXX_FLAGS_RELEASE "-O2")
  set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -fmad=false --expt-relaxed-constexpr -Xcompiler=-fno-fast-math")
endif()
set(CMAKE_CUDA_FLAGS_RELEASE "-O3")

# CPU 코드 (MuJoCo 모델 옮기기 · 계획 C ABI · 세계 C ABI · 볼록 분해 C ABI): 정적 · 공유 라이브러리가 같이 쓴다
add_library(pamcpu_obj OBJECT src/host.cpp src/plan.cpp src/sim.cpp src/liquid.cpp src/decomp.cpp)
target_include_directories(pamcpu_obj PUBLIC include ${MUJOCO_DIR}/include PRIVATE src)
set_target_properties(pamcpu_obj PROPERTIES POSITION_INDEPENDENT_CODE ON)

add_library(pamphys STATIC src/batch.cu $<TARGET_OBJECTS:pamcpu_obj>)

# CPU 만 (CUDA 없이) 정적 라이브러리: Rust 등이 링크한다 (MuJoCo 공유 라이브러리는 따로)
add_library(pamcpu STATIC $<TARGET_OBJECTS:pamcpu_obj>)
target_include_directories(pamcpu PUBLIC include ${MUJOCO_DIR}/include)
if(WIN32)
  target_link_libraries(pamcpu PUBLIC ${MUJOCO_LIB})
else()
  target_link_libraries(pamcpu PUBLIC ${MUJOCO_LIB} pthread)
endif()

# 계획 · 세계 C ABI (CUDA 없이): PAM 서버가 링크하는 공유 라이브러리 libpamplan.so
add_library(pamplan SHARED $<TARGET_OBJECTS:pamcpu_obj>)
target_include_directories(pamplan PUBLIC include ${MUJOCO_DIR}/include PRIVATE src)
if(WIN32)
  target_link_libraries(pamplan PUBLIC ${MUJOCO_LIB})
  set_target_properties(pamplan PROPERTIES WINDOWS_EXPORT_ALL_SYMBOLS ON)
else()
  target_link_libraries(pamplan PUBLIC ${MUJOCO_LIB} pthread)
  set_target_properties(pamplan PROPERTIES BUILD_RPATH "${MUJOCO_DIR}/lib" INSTALL_RPATH "${MUJOCO_DIR}/lib")
endif()
target_include_directories(pamphys PUBLIC include ${MUJOCO_DIR}/include PRIVATE src)
target_link_libraries(pamphys PUBLIC ${MUJOCO_LIB})
set_target_properties(pamphys PROPERTIES CUDA_SEPARABLE_COMPILATION OFF POSITION_INDEPENDENT_CODE ON)
set(CMAKE_BUILD_RPATH "${MUJOCO_DIR}/lib")

add_executable(pp_check tools/check.cpp)
target_link_libraries(pp_check pamphys)

# 시험 전용 기준 덤프 (MuJoCo C)
add_executable(refdump refdump/refdump.cc)
target_include_directories(refdump PRIVATE ${MUJOCO_DIR}/include)
target_link_libraries(refdump ${MUJOCO_LIB})

add_executable(pp_sincos_test tools/sincos_test.cpp)
add_executable(pp_bench tools/bench.cpp)
target_link_libraries(pp_bench pamphys)
add_executable(pp_plan_bench tools/plan_bench.cpp)
target_link_libraries(pp_plan_bench pamplan)
add_executable(pp_plan_repro tools/plan_repro.cpp)
target_link_libraries(pp_plan_repro pamplan)
add_executable(pp_plan_scene tools/plan_scene.cpp)
target_link_libraries(pp_plan_scene pamplan)
add_executable(pp_push_test tools/push_test.cpp)
target_link_libraries(pp_push_test pamplan)
add_executable(pp_world_check tools/world_check.cpp)
target_link_libraries(pp_world_check pamcpu)

# 윈도우: mujoco.dll 을 실행 파일 옆에 둔다
if(WIN32)
  add_custom_command(TARGET pamplan POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different ${MUJOCO_DLL} $<TARGET_FILE_DIR:pamplan>)
endif()
