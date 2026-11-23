// safetensors 목록: st_ls <파일|폴더> [접두사] — 이름 · 자료형 · 모양
#include <cstdio>

#include "pam/safetensors.hpp"

int main(int argc, char** argv) {
  if (argc < 2) return 2;
  auto st = pam::SafeTensors::open(argv[1]);
  for (auto& n : st.names(argc > 2 ? argv[2] : "")) {
    auto& e = st.at(n);
    printf("%s %s %s\n", n.c_str(), pam::dtype_name(e.dtype), e.shape.str().c_str());
  }
}
