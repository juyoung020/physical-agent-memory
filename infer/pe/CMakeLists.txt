# PE-Core L14-336(사진 · 글 인코더), kind "pe-core"
add_library(pam_pe STATIC src/pe.cu)
target_link_libraries(pam_pe PUBLIC pam_infer_core)
target_compile_options(pam_pe PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-O3 -lineinfo>)
add_executable(pe_test tests/pe_test.cpp)
target_link_libraries(pe_test -Wl,--whole-archive pam_pe -Wl,--no-whole-archive pam_infer_core)
