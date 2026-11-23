// safetensors 읽기(mmap). F32 · F16 · BF16 텐서를 호스트 f32 로 꺼낸다.
#pragma once
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cstring>
#include <map>
#include <string>
#include <vector>

#include "common.h"

namespace d3 {

class SafeTensors {
 public:
  struct Entry {
    std::string dtype;
    std::vector<int64_t> shape;
    size_t off = 0, bytes = 0;
    int64_t numel() const {
      int64_t n = 1;
      for (auto d : shape) n *= d;
      return n;
    }
  };
  explicit SafeTensors(const std::string& path) {
    fd_ = open(path.c_str(), O_RDONLY);
    D3_CHECK(fd_ >= 0, "open %s", path.c_str());
    struct stat sb;
    fstat(fd_, &sb);
    size_ = size_t(sb.st_size);
    base_ = static_cast<const uint8_t*>(mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fd_, 0));
    D3_CHECK(base_ != MAP_FAILED, "mmap %s", path.c_str());
    uint64_t hl = 0;
    std::memcpy(&hl, base_, 8);
    const std::string h(reinterpret_cast<const char*>(base_) + 8, hl);
    data_ = 8 + hl;
    parse(h);
  }
  ~SafeTensors() {
    if (base_ && base_ != MAP_FAILED) munmap(const_cast<uint8_t*>(base_), size_);
    if (fd_ >= 0) close(fd_);
  }
  SafeTensors(const SafeTensors&) = delete;
  bool has(const std::string& k) const { return e_.count(k) > 0; }
  const Entry& at(const std::string& k) const {
    auto it = e_.find(k);
    D3_CHECK(it != e_.end(), "missing tensor %s", k.c_str());
    return it->second;
  }
  std::vector<float> f32(const std::string& k) const {
    const Entry& e = at(k);
    const int64_t n = e.numel();
    std::vector<float> v(n);
    const uint8_t* p = base_ + data_ + e.off;
    if (e.dtype == "F32") {
      std::memcpy(v.data(), p, n * 4);
    } else if (e.dtype == "F16") {
      const __half_raw* h = reinterpret_cast<const __half_raw*>(p);
      for (int64_t i = 0; i < n; ++i) v[i] = __half2float(__half(h[i]));
    } else if (e.dtype == "BF16") {
      const uint16_t* h = reinterpret_cast<const uint16_t*>(p);
      for (int64_t i = 0; i < n; ++i) {
        uint32_t b = uint32_t(h[i]) << 16;
        std::memcpy(&v[i], &b, 4);
      }
    } else {
      D3_CHECK(false, "%s: dtype %s", k.c_str(), e.dtype.c_str());
    }
    return v;
  }
  std::vector<std::string> names() const {
    std::vector<std::string> r;
    for (auto& kv : e_) r.push_back(kv.first);
    return r;
  }

 private:
  void parse(const std::string& h) {
    // {"name":{"dtype":"F32","shape":[..],"data_offsets":[a,b]}, ...}
    size_t pos = 0;
    while ((pos = h.find("\"dtype\"", pos)) != std::string::npos) {
      const size_t ob = h.rfind('{', pos);
      const size_t colon = h.rfind(':', ob);
      const size_t kq2 = h.rfind('"', colon), kq1 = h.rfind('"', kq2 - 1);
      const std::string key = h.substr(kq1 + 1, kq2 - kq1 - 1);
      const size_t eb = h.find('}', pos);
      const std::string e = h.substr(pos, eb - pos);
      Entry t;
      const size_t d0 = e.find('"', e.find(':')) + 1;
      t.dtype = e.substr(d0, e.find('"', d0) - d0);
      const size_t s0 = e.find('[', e.find("\"shape\"")), s1 = e.find(']', s0);
      for (size_t i = s0 + 1; i < s1;) {
        size_t j = e.find_first_of(",]", i);
        if (j > i) t.shape.push_back(std::stoll(e.substr(i, j - i)));
        i = j + 1;
      }
      const size_t o0 = e.find('[', e.find("\"data_offsets\"")), oc = e.find(',', o0), o1 = e.find(']', oc);
      t.off = std::stoull(e.substr(o0 + 1, oc - o0 - 1));
      t.bytes = std::stoull(e.substr(oc + 1, o1 - oc - 1)) - t.off;
      e_[key] = t;
      pos = eb;
    }
  }
  int fd_ = -1;
  const uint8_t* base_ = nullptr;
  size_t size_ = 0, data_ = 0;
  std::map<std::string, Entry> e_;
};

}  // namespace d3
