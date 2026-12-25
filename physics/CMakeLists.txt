cmake_minimum_required(VERSION 3.22)
# pam-arm 은 arm/build.rs 가 같은 소스를 바로 묶는다. 여기서는 다른 프로그램이 쓸 라이브러리와 검사 도구를 만든다.
# 기본은 Release (윈도우 CMake 는 비워 두면 Debug 로 잡는다)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "빌드 종류")
endif()
project(pamphys LANGUAGES CXX)

# 빌드 결과는 작업 공간 target/ 아래 (pam 규칙): cmake -B ../target/physics -S .
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# MuJoCo 4.0.1: 공식 배포를 푼 폴더 (arm/build.rs 와 같은 자리)
if(WIN32)
  set(MUJOCO_DIR "$ENV{USERPROFILE}/mujoco-4.0.1" CACHE PATH "MuJoCo 4.0.1")
  set(MUJOCO_LIB "${MUJOCO_DIR}/lib/mujoco.lib")
  set(MUJOCO_DLL "${MUJOCO_DIR}/bin/mujoco.dll")
else()
  set(MUJOCO_DIR "$ENV{HOME}/mujoco-4.0.1" CACHE PATH "MuJoCo 4.0.1")
  set(MUJOCO_LIB "${MUJOCO_DIR}/lib/libmujoco.so")
endif()
find_package(Threads REQUIRED)

if(MSVC)
  set(CMAKE_CXX_FLAGS_RELEASE "/O2 /Ob2 /DNDEBUG /fp:precise")
  add_compile_options(/utf-8)
  add_compile_definitions(_USE_MATH_DEFINES)
else()
  set(CMAKE_CXX_FLAGS_RELEASE "-O3 -DNDEBUG -ffp-contract=off")
endif()

add_library(pamcpu_obj OBJECT src/sim.cpp src/sweep.cpp src/liquid.cpp src/decomp.cpp)
target_include_directories(pamcpu_obj PUBLIC include ${MUJOCO_DIR}/include)
set_target_properties(pamcpu_obj PROPERTIES POSITION_INDEPENDENT_CODE ON)

# 정적(pamcpu)과 공유(libpamphys.so · pamphys.dll). MuJoCo 는 공유 라이브러리로 따로
add_library(pamcpu STATIC $<TARGET_OBJECTS:pamcpu_obj>)
add_library(pamphys SHARED $<TARGET_OBJECTS:pamcpu_obj>)
foreach(t pamcpu pamphys)
  target_include_directories(${t} PUBLIC include ${MUJOCO_DIR}/include)
  target_link_libraries(${t} PUBLIC ${MUJOCO_LIB} Threads::Threads)
endforeach()
set(CMAKE_BUILD_RPATH "${MUJOCO_DIR}/lib")
if(WIN32)
  set_target_properties(pamphys PROPERTIES WINDOWS_EXPORT_ALL_SYMBOLS ON)
else()
  set_target_properties(pamphys PROPERTIES BUILD_RPATH "${MUJOCO_DIR}/lib" INSTALL_RPATH "${MUJOCO_DIR}/lib")
endif()

add_executable(pp_world_guard tools/world_guard.cpp)
target_link_libraries(pp_world_guard pamcpu)

# 윈도우: mujoco.dll 을 실행 파일 옆에 둔다
if(WIN32)
  add_custom_command(TARGET pp_world_guard POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different ${MUJOCO_DLL} $<TARGET_FILE_DIR:pp_world_guard>)
endif()
