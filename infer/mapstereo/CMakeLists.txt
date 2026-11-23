# mapstereo: 지도용 여러 시점 스테레오(직접 짠 CUDA 커널, core 풀 · 스트림). infer/CMakeLists.txt 의 하위 폴더로 빌드:
#   cmake -S infer -B <빌드> -DPAM_MODELS=mapstereo ... && cmake --build <빌드> --target pam_mapstereo mst_run
add_library(pam_mapstereo STATIC src/mapstereo.cu)
target_include_directories(pam_mapstereo PUBLIC include)
target_link_libraries(pam_mapstereo PUBLIC pam_infer_core CUDA::cudart)
target_compile_options(pam_mapstereo PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-O3 -lineinfo --use_fast_math>)
add_executable(mst_run tools/mst_run.cpp)
target_link_libraries(mst_run PRIVATE pam_mapstereo)
add_executable(mst_synth tools/mst_synth.cpp)
target_link_libraries(mst_synth PRIVATE pam_mapstereo)
