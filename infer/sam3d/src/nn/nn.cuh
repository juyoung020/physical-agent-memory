// sam3d 신경망 공통: 장치 버퍼 · 가중치 읽기 · 직접 짠 커널 선언(모두 스트림 인자, 할당 없음)
#pragma once
#include <cuda_fp16.h>

#include <map>
#include <string>
#include <vector>

#include "pam/common.hpp"
#include "pam/ops.hpp"
#include "pam/safetensors.hpp"
#include "pam/tensor.hpp"
#include "attn.cuh"

namespace s3dnn {

using pam::DType;
using pam::Shape;
using pam::Stream;
using pam::Tensor;
namespace ops = pam::ops;

inline __half* H(const Tensor& t) { return static_cast<__half*>(t.data()); }
inline float* F(const Tensor& t) { return static_cast<float*>(t.data()); }
inline int* I(const Tensor& t) { return static_cast<int*>(t.data()); }
inline int nblk(int64_t n, int t = 256) { return int((n + t - 1) / t); }

// 가중치: 실행용 safetensors(행렬 F16 · 벡터 F32). 이름 = prefix + 이름
struct W {
  const pam::SafeTensors* st;
  Stream* s;
  std::string prefix;
  W sub(const std::string& p) const { return W{st, s, prefix + p}; }
  bool has(const std::string& n) const { return st->has(prefix + n); }
  Tensor h(const std::string& n) const;   // F16 장치
  Tensor f(const std::string& n) const;   // F32 장치
  std::vector<float> host(const std::string& n) const { return st->to_f32(prefix + n); }
  Shape shape(const std::string& n) const { return st->at(prefix + n).shape; }
};

// 블록 묶음 가중치: 호스트 핀 메모리에 블록마다 이어 두고, 장치에는 전부(상주) 또는 두 칸(흘려 보냄)만.
// 흘려 보낼 때 블록 l 을 계산하는 동안 l+1 을 복사 흐름으로 올림(계산 흐름과 사건으로 맞춤)
struct Linear;
class Packed {
 public:
  ~Packed();
  void add(int block, Linear* l, std::vector<uint16_t>&& w);   // 블록 순서대로 부름
  void finish(bool resident, Stream& s);                        // 핀 메모리 · 장치 버퍼 잡기
  void begin(cudaStream_t s);                                   // 흘려 보낼 때 블록 0 올리기 시작
  void use(int block, cudaStream_t s);                          // 블록 가중치 준비 기다림 + 선형층 묶기 + 다음 블록 미리 올림
  void done(int block, cudaStream_t s);                         // 블록 계산 끝(칸 다시 써도 됨)
  size_t device_bytes() const { return dev_bytes_; }
  size_t host_bytes() const { return total_; }
  bool resident() const { return resident_; }

 private:
  struct Item { Linear* l; size_t off; };
  std::vector<std::vector<Item>> items_;
  std::vector<std::vector<uint16_t>> tmp_;
  std::vector<size_t> boff_, bsize_;
  size_t total_ = 0, dev_bytes_ = 0, slot_ = 0;
  uint16_t* pinned_ = nullptr;
  Tensor dev_;
  bool resident_ = true;
  cudaStream_t cs_ = nullptr;
  cudaEvent_t ev_copy_[2] = {nullptr, nullptr}, ev_used_[2] = {nullptr, nullptr};
  void copy(int block, cudaStream_t s);
};

// 선형층: y = x·Wᵀ + b. K 가 8 의 배수가 아니면 W 를 0 으로 채워 둠(입력도 같은 폭으로 채워야 함)
struct Linear {
  Tensor w, b;
  const __half* wp = nullptr;   // 실제 쓰는 가중치(상주 w 또는 묶음 칸)
  int in = 0, out = 0, kpad = 0;
  void load(const W& w_, const std::string& name, bool bias = true);
  void load_packed(const W& w_, const std::string& name, Packed& p, int block, bool bias = true);
  void operator()(const __half* x, int ldx, void* y, int ldy, int rows, cudaStream_t s, ops::Act a = ops::Act::None, const __half* res = nullptr,
                  bool out_f32 = false, const float* colscale = nullptr) const;
};

// 디버그: 환경 변수 S3D_DUMPDIR 가 있으면 장치 F16 버퍼를 <dir>/<name>.bin 으로(동기)
void dbg_dump(const char* name, const void* p, int64_t n_half, cudaStream_t s);

// 주의: 머리 64 · 바이어스 없음은 FA2(attn.cu), 그 밖은 core
inline void attn(const __half* q, ops::Strides sq, const __half* k, ops::Strides sk, const __half* v, ops::Strides sv, __half* o, ops::Strides so,
                 int B, int Hh, int Nq, int Nk, int D, float scale, const float* bias, cudaStream_t s) {
  if (D == 64 && !bias)
    flash_attn64(q, {sq.b, sq.h, sq.n}, k, {sk.b, sk.h, sk.n}, v, {sv.b, sv.h, sv.n}, o, {so.b, so.h, so.n}, B, Hh, Nq, Nk, scale, s);
  else
    ops::attention_strided(q, sq, k, sk, v, sv, o, so, B, Hh, Nq, Nk, D, scale, bias, s);
}

// ---------- 커널(k.cu) ----------
// y = LN(x)·g + b (g·b 없으면 아핀 없음), 그 뒤 y = y·(1 + scale[bt]) + shift[bt] (mod 가 있으면; bt = row / rows_per_b)
// mod: [B, 6·C] F32 adaLN 출력에서 shift 는 mod + sh_off, scale 은 mod + sc_off 열
void modln(const __half* x, int ldx, __half* y, int ldy, int rows, int C, const float* g, const float* b, const float* mod, int mod_ld, int sh_off,
           int sc_off, int rows_per_b, float eps, cudaStream_t s);
// q · k 머리마다 RMS: v ← v/‖v‖ · gamma[h, d] · √D. x 원소 (row, h, d) = x[row·ld + h·D + d]
void head_rms(__half* x, int64_t ld, int rows, int H, int D, const float* gamma, cudaStream_t s);
// x[row, c] += gate[bt, c] · h[row, c]  (gate F32, 행 간격 gate_ld)
void gate_add(__half* x, int ldx, const __half* h, int ldh, const float* gate, int gate_ld, int rows, int C, int rows_per_b, cudaStream_t s);
// y = silu(a) · b (원소, SwiGLU)
void swiglu(const __half* a, int lda, const __half* b, int ldb, __half* y, int ldy, int rows, int C, cudaStream_t s);
// y[r, c] = x[r, c] + v[c] (행마다 같은 벡터, F32)
void add_row(__half* x, int ld, const float* v, int rows, int C, cudaStream_t s);
// y[r, c] = x[r, c] + t[r % period, c] (F32 표)
void add_table(__half* x, int ld, const float* t, int rows, int C, int period, cudaStream_t s);
// F32 벡터에 silu
void silu_f32(const float* x, float* y, int n, cudaStream_t s);
// F32 → F16 행렬(작은 것)
void f32_to_f16(const float* x, __half* y, int64_t n, cudaStream_t s);
void f16_to_f32(const __half* x, float* y, int64_t n, cudaStream_t s);
// 값 복사(행 간격 다른 2D)
void copy_rows(const __half* x, int ldx, __half* y, int ldy, int rows, int C, cudaStream_t s);
// y = a·x + b·y (F32 원소, 흐름 적분 · CFG 섞기)
void axpby_f32(const float* x, float a, float* y, float b, int64_t n, cudaStream_t s);
// x = x·(1+a) - a·u  (CFG: (1+s)·cond − s·uncond), F32
void cfg_mix(float* cond, const float* uncond, float s, int64_t n, cudaStream_t s_);

}  // namespace s3dnn
