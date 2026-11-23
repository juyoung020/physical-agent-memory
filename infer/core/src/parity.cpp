// PAMT0001: "PAMT0001" u32 개수, 텐서마다 u32 이름 길이 · 이름 · u8 dtype · u8 rank · i64[rank] 모양 · 자료
#include "pam/parity.hpp"

#include <cmath>
#include <cstring>
#include <fstream>

#include "pam/safetensors.hpp"

namespace pam {

std::vector<float> HostTensor::f32() const {
  const int64_t n = shape.numel();
  std::vector<float> o(n);
  for (int64_t i = 0; i < n; ++i) {
    switch (dtype) {
      case DType::F32: memcpy(&o[i], &data[i * 4], 4); break;
      case DType::F16: { uint16_t h; memcpy(&h, &data[i * 2], 2); o[i] = f16_to_f32(h); break; }
      case DType::BF16: { uint16_t h; memcpy(&h, &data[i * 2], 2); o[i] = bf16_to_f32(h); break; }
      case DType::I64: { int64_t v; memcpy(&v, &data[i * 8], 8); o[i] = float(v); break; }
      case DType::I32: { int32_t v; memcpy(&v, &data[i * 4], 4); o[i] = float(v); break; }
      case DType::U8: o[i] = data[i]; break;
    }
  }
  return o;
}

std::map<std::string, HostTensor> read_pamt(const std::string& p) {
  std::ifstream f(p, std::ios::binary);
  PAM_CHECK(f, "open %s", p.c_str());
  char mg[8];
  f.read(mg, 8);
  PAM_CHECK(!memcmp(mg, "PAMT0001", 8), "%s: not PAMT0001", p.c_str());
  uint32_t n;
  f.read(reinterpret_cast<char*>(&n), 4);
  std::map<std::string, HostTensor> o;
  for (uint32_t k = 0; k < n; ++k) {
    uint32_t nl;
    f.read(reinterpret_cast<char*>(&nl), 4);
    std::string name(nl, '\0');
    f.read(name.data(), nl);
    uint8_t dt, r;
    f.read(reinterpret_cast<char*>(&dt), 1);
    f.read(reinterpret_cast<char*>(&r), 1);
    HostTensor t;
    t.dtype = DType(dt);
    t.shape.d.resize(r);
    f.read(reinterpret_cast<char*>(t.shape.d.data()), 8 * r);
    t.data.resize(size_t(t.shape.numel()) * dtype_size(t.dtype));
    f.read(reinterpret_cast<char*>(t.data.data()), std::streamsize(t.data.size()));
    o[name] = std::move(t);
  }
  return o;
}
void write_pamt(const std::string& p, const std::map<std::string, HostTensor>& ts) {
  std::ofstream f(p, std::ios::binary);
  f.write("PAMT0001", 8);
  uint32_t n = uint32_t(ts.size());
  f.write(reinterpret_cast<const char*>(&n), 4);
  for (auto& [name, t] : ts) {
    uint32_t nl = uint32_t(name.size());
    f.write(reinterpret_cast<const char*>(&nl), 4);
    f.write(name.data(), nl);
    uint8_t dt = uint8_t(t.dtype), r = uint8_t(t.shape.rank());
    f.write(reinterpret_cast<const char*>(&dt), 1);
    f.write(reinterpret_cast<const char*>(&r), 1);
    f.write(reinterpret_cast<const char*>(t.shape.d.data()), 8 * r);
    f.write(reinterpret_cast<const char*>(t.data.data()), std::streamsize(t.data.size()));
  }
}
Diff compare(const std::vector<float>& g, const std::vector<float>& r) {
  PAM_CHECK(g.size() == r.size(), "compare: size %zu vs %zu", g.size(), r.size());
  double mx = 0, sm = 0, gg = 0, rr = 0, gr = 0;
  for (size_t i = 0; i < g.size(); ++i) {
    const double d = std::fabs(double(g[i]) - r[i]);
    mx = std::max(mx, d);
    sm += d;
    gg += double(g[i]) * g[i];
    rr += double(r[i]) * r[i];
    gr += double(g[i]) * r[i];
  }
  return {mx, sm / std::max<size_t>(g.size(), 1), gr / std::sqrt(std::max(gg * rr, 1e-30))};
}
Diff compare(const Tensor& got, const HostTensor& ref, Stream& s) {
  Tensor f = got.to(DType::F32, s);
  std::vector<float> g(f.shape().numel());
  f.download(g.data(), s);
  s.sync();
  return compare(g, ref.f32());
}

}  // namespace pam
