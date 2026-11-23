// glibc sin/cos 를 옮긴 것(GPU 용 gsincos.h)이 이 기계의 glibc 와 비트 단위로 같은지 본다.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include "../src/gsincos.h"
int main(int argc, char** argv) {
  long n = argc > 1 ? atol(argv[1]) : 10000000;
  std::mt19937_64 rng(1);
  for (double range : {0.13, 0.9, 2.5, 6.0, 1000.0}) {
    std::uniform_real_distribution<double> u(-range, range);
    long ds = 0, dc = 0;
    for (long i = 0; i < n; i++) {
      double x = u(rng);
      if (pp::gl::sin(x) != std::sin(x)) { if (ds < 2) printf("  sin x=%.17g\n", x); ds++; }
      if (pp::gl::cos(x) != std::cos(x)) { if (dc < 2) printf("  cos x=%.17g\n", x); dc++; }
    }
    printf("|x|<%g: %ld 개 중 sin 다름 %ld, cos 다름 %ld\n", range, n, ds, dc);
  }
}
