# DINOv3 ViT-B/16(재식별 특징), kind "dinov3"
add_library(pam_dino STATIC src/dino.cu)
target_link_libraries(pam_dino PUBLIC pam_infer_core)
target_compile_options(pam_dino PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-O3 -lineinfo>)
add_executable(dino_test tests/dino_test.cpp)
target_link_libraries(dino_test -Wl,--whole-archive pam_dino -Wl,--no-whole-archive pam_infer_core)
