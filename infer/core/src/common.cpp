#include "pam/common.hpp"

namespace pam {

void log(Level l, const char* f, ...) {
  char b[2048];
  va_list a;
  va_start(a, f);
  vsnprintf(b, sizeof b, f, a);
  va_end(a);
  fprintf(stderr, "[pam-infer%s] %s\n", l == Level::Info ? "" : l == Level::Warn ? " warn" : " error", b);
}

}  // namespace pam
