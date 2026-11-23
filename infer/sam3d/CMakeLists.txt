# pam-sam3d: SAM 3D Objects(닫힌 물체 메쉬) + 기하 단계. 산출물 libpam_sam3d.a(정적 초기화 등록 → whole-archive)
add_library(pam_sam3d STATIC
  src/mesh.cpp src/simplify.cpp src/convex.cpp src/fit.cpp src/capi.cpp src/model.cpp
  src/nn/k.cu src/nn/dinov2.cu src/nn/cond.cu src/nn/conv.cu src/nn/ssflow.cu src/nn/ssdec.cu src/nn/slatflow.cu src/nn/meshdec.cu src/nn/attn.cu src/flexicubes.cpp src/pipeline.cpp)
target_include_directories(pam_sam3d PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(pam_sam3d PUBLIC pam_infer_core)
target_compile_options(pam_sam3d PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-O2 -Wall> $<$<COMPILE_LANGUAGE:CUDA>:-O3 --use_fast_math>)
add_executable(sam3d_geom_test tests/geom_test.cpp)
target_link_libraries(sam3d_geom_test pam_sam3d)

add_executable(sam3d_ckpt2st tools/ckpt2st.cpp)
add_executable(sam3d_pack tools/pack.cpp)
target_link_libraries(sam3d_pack pam_infer_core)
add_executable(sam3d_parity tools/parity.cpp)
target_link_libraries(sam3d_parity pam_sam3d)
add_executable(sam3d_run tools/run.cpp)
target_link_libraries(sam3d_run pam_sam3d)
add_executable(sam3d_oom_test tests/oom_test.cpp)
target_link_libraries(sam3d_oom_test pam_sam3d)
