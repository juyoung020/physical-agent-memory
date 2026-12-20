// safetensors: 8 바이트 머리 길이 + JSON 머리 + 자료. 파일을 메모리에 사상해 빌려 씀(리눅스 mmap · 윈도 MapViewOfFile). model.safetensors.index.json 이면 조각 파일 전부
#include "pam/safetensors.hpp"

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#include <cstring>
#include <filesystem>
#include <fstream>
#include <set>

namespace pam {

struct SafeTensors::Map {
  void* p = nullptr;
  size_t n = 0;
  ~Map() {
#ifdef _WIN32
    if (p) UnmapViewOfFile(p);
#else
    if (p) munmap(p, n);
#endif
  }
  // 파일 하나를 읽기 전용으로 사상. 돌려주는 값 = 수정 시각(지문용)
  long long open(const std::string& fn) {
#ifdef _WIN32
    HANDLE f = CreateFileA(fn.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    PAM_CHECK(f != INVALID_HANDLE_VALUE, "open %s", fn.c_str());
    LARGE_INTEGER sz;
    FILETIME mt;
    GetFileSizeEx(f, &sz);
    GetFileTime(f, nullptr, nullptr, &mt);
    n = size_t(sz.QuadPart);
    HANDLE mp = CreateFileMappingA(f, nullptr, PAGE_READONLY, 0, 0, nullptr);
    CloseHandle(f);
    PAM_CHECK(mp != nullptr, "map %s", fn.c_str());
    p = MapViewOfFile(mp, FILE_MAP_READ, 0, 0, 0);
    CloseHandle(mp);
    PAM_CHECK(p != nullptr, "map view %s", fn.c_str());
    return (long long)((uint64_t(mt.dwHighDateTime) << 32) | mt.dwLowDateTime);
#else
    int fd = ::open(fn.c_str(), O_RDONLY);
    PAM_CHECK(fd >= 0, "open %s", fn.c_str());
    struct stat sb;
    fstat(fd, &sb);
    n = size_t(sb.st_size);
    p = mmap(nullptr, n, PROT_READ, MAP_PRIVATE, fd, 0);
    ::close(fd);
    if (p == MAP_FAILED) p = nullptr;
    PAM_CHECK(p != nullptr, "mmap %s", fn.c_str());
    return (long long)sb.st_mtime;
#endif
  }
};

uint16_t f32_to_f16(float f) {
  uint32_t x;
  memcpy(&x, &f, 4);
  const uint32_t s = (x >> 16) & 0x8000, e = (x >> 23) & 0xff, m = x & 0x7fffff;
  if (e == 0xff) return uint16_t(s | 0x7c00 | (m ? 0x200 : 0));
  int ne = int(e) - 127 + 15;
  if (ne >= 31) return uint16_t(s | 0x7c00);
  if (ne <= 0) {
    if (ne < -10) return uint16_t(s);
    uint32_t mm = (m | 0x800000) >> (1 - ne);
    if (mm & 0x1000) mm += 0x2000;  // 반올림
    return uint16_t(s | (mm >> 13));
  }
  uint32_t r = s | (uint32_t(ne) << 10) | (m >> 13);
  if ((m & 0x1fff) > 0x1000 || ((m & 0x1fff) == 0x1000 && (r & 1))) r++;  // 짝수로 반올림
  return uint16_t(r);
}
float f16_to_f32(uint16_t h) {
  const uint32_t s = (h & 0x8000u) << 16, e = (h >> 10) & 0x1f, m = h & 0x3ff;
  uint32_t x;
  if (e == 0) {
    if (m == 0) x = s;
    else {
      int ee = -1;
      uint32_t mm = m;
      while (!(mm & 0x400)) {
        mm <<= 1;
        ee--;
      }
      x = s | (uint32_t(ee + 1 + 127 - 15) << 23) | ((mm & 0x3ff) << 13);
    }
  } else if (e == 31) x = s | 0x7f800000 | (m << 13);
  else x = s | ((e + 127 - 15) << 23) | (m << 13);
  float f;
  memcpy(&f, &x, 4);
  return f;
}
float bf16_to_f32(uint16_t h) {
  uint32_t x = uint32_t(h) << 16;
  float f;
  memcpy(&f, &x, 4);
  return f;
}

// JSON 머리에서 {"name": {"dtype": "...", "shape": [...], "data_offsets": [a, b]}, ...} 만 읽는 작은 해석기
namespace {
struct P {
  const std::string& s;
  size_t i = 0;
  void ws() {
    while (i < s.size() && isspace((unsigned char)s[i])) ++i;
  }
  bool eat(char c) {
    ws();
    if (i < s.size() && s[i] == c) {
      ++i;
      return true;
    }
    return false;
  }
  std::string str() {
    ws();
    PAM_CHECK(s[i] == '"', "safetensors header: string expected at %zu", i);
    std::string o;
    for (++i; s[i] != '"'; ++i) {
      if (s[i] == '\\') ++i;
      o += s[i];
    }
    ++i;
    return o;
  }
  int64_t num() {
    ws();
    size_t j = i;
    while (j < s.size() && (isdigit((unsigned char)s[j]) || s[j] == '-')) ++j;
    int64_t v = std::stoll(s.substr(i, j - i));
    i = j;
    return v;
  }
  void skip() {  // 값 하나 건너뜀(__metadata__ 등)
    ws();
    if (s[i] == '"') {
      str();
      return;
    }
    if (s[i] == '{' || s[i] == '[') {
      int d = 0;
      bool q = false;
      for (; i < s.size(); ++i) {
        char c = s[i];
        if (q) {
          if (c == '\\') ++i;
          else if (c == '"') q = false;
          continue;
        }
        if (c == '"') q = true;
        else if (c == '{' || c == '[') d++;
        else if (c == '}' || c == ']') {
          if (--d == 0) {
            ++i;
            return;
          }
        }
      }
      return;
    }
    while (i < s.size() && s[i] != ',' && s[i] != '}' && s[i] != ']') ++i;
  }
};
DType parse_dtype(const std::string& t) {
  if (t == "F32") return DType::F32;
  if (t == "F16") return DType::F16;
  if (t == "BF16") return DType::BF16;
  if (t == "I64") return DType::I64;
  if (t == "I32") return DType::I32;
  if (t == "U8" || t == "BOOL") return DType::U8;
  throw Error("safetensors: unsupported dtype " + t);
}
}  // namespace

SafeTensors SafeTensors::open(const std::string& path_or_dir) {
  namespace fs = std::filesystem;
  std::vector<std::string> files;
  fs::path p(path_or_dir);
  if (fs::is_directory(p)) {
    if (fs::exists(p / "model.safetensors.index.json")) {
      std::ifstream f(p / "model.safetensors.index.json");
      std::string t((std::istreambuf_iterator<char>(f)), {});
      std::set<std::string> uniq;
      for (size_t k = 0; (k = t.find(".safetensors\"", k)) != std::string::npos; ++k) {
        size_t a = t.rfind('"', k - 1);
        uniq.insert(t.substr(a + 1, k + 12 - a - 1));
      }
      for (auto& u : uniq) files.push_back((p / u).string());
    } else {
      for (auto& e : fs::directory_iterator(p))
        if (e.path().extension() == ".safetensors") files.push_back(e.path().string());
    }
  } else files.push_back(path_or_dir);
  PAM_CHECK(!files.empty(), "no safetensors in %s", path_or_dir.c_str());
  SafeTensors st;
  for (auto& fn : files) {
    auto m = std::make_shared<Map>();
    const long long mtime = m->open(fn);
    st.fp_ += fn + ":" + std::to_string(m->n) + ":" + std::to_string(mtime) + ";";
    uint64_t hl;
    memcpy(&hl, m->p, 8);
    std::string h(static_cast<const char*>(m->p) + 8, hl);
    const char* base = static_cast<const char*>(m->p) + 8 + hl;
    P ps{h};
    PAM_CHECK(ps.eat('{'), "safetensors header");
    while (!ps.eat('}')) {
      std::string name = ps.str();
      PAM_CHECK(ps.eat(':'), "header ':'");
      if (name == "__metadata__") {
        ps.skip();
      } else {
        PAM_CHECK(ps.eat('{'), "entry '{'");
        Entry e{};
        int64_t a = 0, b = 0;
        while (!ps.eat('}')) {
          std::string k = ps.str();
          ps.eat(':');
          if (k == "dtype") e.dtype = parse_dtype(ps.str());
          else if (k == "shape") {
            ps.eat('[');
            while (!ps.eat(']')) {
              e.shape.d.push_back(ps.num());
              ps.eat(',');
            }
          } else if (k == "data_offsets") {
            ps.eat('[');
            a = ps.num();
            ps.eat(',');
            b = ps.num();
            ps.eat(']');
          } else ps.skip();
          ps.eat(',');
        }
        e.host = base + a;
        e.bytes = size_t(b - a);
        PAM_CHECK(e.bytes == size_t(e.shape.numel()) * dtype_size(e.dtype), "%s: size mismatch", name.c_str());
        st.e_[name] = e;
      }
      ps.eat(',');
    }
    st.maps_.push_back(m);
  }
  return st;
}

std::vector<std::string> SafeTensors::names(const std::string& prefix) const {
  std::vector<std::string> o;
  for (auto& [k, v] : e_)
    if (k.compare(0, prefix.size(), prefix) == 0) o.push_back(k);
  return o;
}
const SafeTensors::Entry& SafeTensors::at(const std::string& name) const {
  auto it = e_.find(name);
  PAM_CHECK(it != e_.end(), "tensor not in safetensors: %s", name.c_str());
  return it->second;
}
std::vector<float> SafeTensors::to_f32(const std::string& name) const {
  const Entry& e = at(name);
  const int64_t n = e.shape.numel();
  std::vector<float> o(n);
  switch (e.dtype) {
    case DType::F32: memcpy(o.data(), e.host, n * 4); break;
    case DType::F16: {
      auto p = static_cast<const uint16_t*>(e.host);
      for (int64_t i = 0; i < n; ++i) o[i] = f16_to_f32(p[i]);
      break;
    }
    case DType::BF16: {
      auto p = static_cast<const uint16_t*>(e.host);
      for (int64_t i = 0; i < n; ++i) o[i] = bf16_to_f32(p[i]);
      break;
    }
    case DType::I64: {
      auto p = static_cast<const int64_t*>(e.host);
      for (int64_t i = 0; i < n; ++i) o[i] = float(p[i]);
      break;
    }
    case DType::I32: {
      auto p = static_cast<const int32_t*>(e.host);
      for (int64_t i = 0; i < n; ++i) o[i] = float(p[i]);
      break;
    }
    case DType::U8: {
      auto p = static_cast<const uint8_t*>(e.host);
      for (int64_t i = 0; i < n; ++i) o[i] = float(p[i]);
      break;
    }
  }
  return o;
}
Tensor SafeTensors::to_device(const std::string& name, DType as, Stream& s) const {
  const Entry& e = at(name);
  if (e.dtype == as) {
    Tensor t = Tensor::empty(e.shape, as, s);
    t.upload(e.host, s);
    return t;
  }
  Tensor raw = Tensor::empty(e.shape, e.dtype, s);
  raw.upload(e.host, s);
  return raw.to(as, s);
}

}  // namespace pam
