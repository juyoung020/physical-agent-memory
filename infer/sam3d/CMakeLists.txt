# pam-sam3d: SAM 3D Objects(닫힌 물체 메쉬) + 기하 단계. 산출물 libpam_sam3d.a(정적 초기화 등록 → whole-archive)
add_library(pam_sam3d STATIC
  src/mesh.cpp src/simplify.cpp src/convex.cpp src/fit.cpp src/capi.cpp src/model.cpp)
target_include_directories(pam_sam3d PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(pam_sam3d PUBLIC pam_infer_core)
target_compile_options(pam_sam3d PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-O2 -Wall> $<$<COMPILE_LANGUAGE:CUDA>:-O3 --use_fast_math>)
add_executable(sam3d_geom_test tests/geom_test.cpp)
target_link_libraries(sam3d_geom_test pam_sam3d)
