// MoGe-2(DINOv2 ViT + 합성곱 목 · 점 머리 · 배율 MLP) 깊이 추론. 가중치는 ONNX 파일의 initializer 를 Rust 가 읽어 넘긴다(gpu/src/onnx.rs).
//
// - 활성값 fp16 NHWC, 잔차 흐름 · LayerNorm 통계 · softmax · 출력은 fp32(원본 추론의 fp16 autocast 와 같은 정밀도 배치).
// - 쓰는 출력은 깊이(z)와 배율뿐: 법선 · 마스크 머리는 싣지 않고, 점 머리 마지막 1×1 도 z 한 줄만 계산한다.
// - 위치 임베딩(쌍삼차 보간)과 UV 입력 블록(사진 크기마다 상수)은 시작할 때 한 번 계산해 둔다.
// - 한 장 = CUDA 그래프 하나(RGB 올리기 → 커널 → 깊이 내리기). 사진 크기 · 토큰 수는 만들 때 고정.
#include <cmath>
#include <cstring>
#include <map>
#include <string>
#include <vector>

#include "gemm.cuh"

using namespace pam;

namespace {

constexpr int C0 = 768, HEADS = 12, MLP = 3072, PK = 592;  // PK: 14×14×3 = 588 → 8 의 배수
constexpr int L5 = 5, L11 = 11;                               // 목으로 가는 중간 층
constexpr int kT = 256;
inline unsigned nb(int64_t n) { return unsigned((n + kT - 1) / kT); }
const int CH[5] = {768, 256, 128, 64, 32};

__device__ __forceinline__ float h2f(half x) { return __half2float(x); }

__device__ __forceinline__ float block_sum(float v, float* sh) {
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    const int w = threadIdx.x >> 5, l = threadIdx.x & 31;
    __syncthreads();
    if (l == 0) sh[w] = v;
    __syncthreads();
    float t = 0.f;
    for (int i = 0; i < int(blockDim.x >> 5); ++i) t += sh[i];
    return t;
}

// 사진(u8 HWC, w × h) → 양선형(half_pixel) (pw·14) × (ph·14) → ImageNet 정규화 → 14×14 패치 행 [ph·pw][592]
__global__ void k_patches(const uint8_t* rgb, int w, int h, int pw, int ph, half* y) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= int64_t(ph) * pw * PK) return;
    const int col = int(i % PK);
    const int p = int(i / PK);
    if (col >= 588) {
        y[i] = __float2half_rn(0.f);
        return;
    }
    const int c = col % 3, kk = col / 3, ky = kk / 14, kx = kk % 14;
    const int Y = (p / pw) * 14 + ky, X = (p % pw) * 14 + kx;
    const float sy = float(h) / float(ph * 14), sx = float(w) / float(pw * 14);
    const float fy = fmaxf((Y + 0.5f) * sy - 0.5f, 0.f), fx = fmaxf((X + 0.5f) * sx - 0.5f, 0.f);
    const int y0 = int(fy), x0 = int(fx);
    const int y1 = min(y0 + 1, h - 1), x1 = min(x0 + 1, w - 1);
    const float ty = fy - y0, tx = fx - x0;
    auto px = [&](int yy, int xx) { return float(rgb[(yy * w + xx) * 3 + c]) * (1.f / 255.f); };
    const float v = (px(y0, x0) * (1.f - tx) + px(y0, x1) * tx) * (1.f - ty) + (px(y1, x0) * (1.f - tx) + px(y1, x1) * tx) * ty;
    const float mean[3] = {0.485f, 0.456f, 0.406f}, stdv[3] = {0.229f, 0.224f, 0.225f};
    y[i] = __float2half_rn((v - mean[c]) / stdv[c]);
}

// 토큰 0 = cls + cls 위치, 나머지 행(패치 GEMM 결과)에 위치 임베딩을 더한다
__global__ void k_pos(float* x, const float* cls, const float* pos, int T) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= int64_t(T) * C0) return;
    x[i] = (i < C0 ? cls[i] : x[i]) + pos[i];
}

// LayerNorm(행마다 블록 하나): fp32 → fp16(ldy 간격)
__global__ void k_ln(const float* x, half* y, int ldy, const float* g, const float* b) {
    __shared__ float sh[32];
    const float* a = x + int64_t(blockIdx.x) * C0;
    float s = 0.f;
    for (int i = threadIdx.x; i < C0; i += blockDim.x) s += a[i];
    const float mean = block_sum(s, sh) / C0;
    float v = 0.f;
    for (int i = threadIdx.x; i < C0; i += blockDim.x) {
        const float d = a[i] - mean;
        v += d * d;
    }
    const float rstd = rsqrtf(block_sum(v, sh) / C0 + 1e-6f);
    half* o = y + int64_t(blockIdx.x) * ldy;
    for (int i = threadIdx.x; i < C0; i += blockDim.x) o[i] = __float2half_rn((a[i] - mean) * rstd * g[i] + b[i]);
}

// qkv [T][3·768](bias 포함) → Q, K, V [머리][T][64]. 한 워프 = (토큰, 머리, q|k|v)
__global__ void k_qkv(const half* qkv, int T, half* Q, half* K, half* V) {
    const int64_t wid = (int64_t(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (wid >= int64_t(T) * HEADS * 3) return;
    const int which = int(wid % 3), h = int((wid / 3) % HEADS);
    const int64_t t = wid / 3 / HEADS;
    const half* s = qkv + t * 3 * C0 + which * C0 + h * 64;
    half* d = (which == 0 ? Q : which == 1 ? K : V) + (int64_t(h) * T + t) * 64;
    reinterpret_cast<half2*>(d)[lane] = reinterpret_cast<const half2*>(s)[lane];
}

// ---- 융합 주의(FA2 식, mma.sync, 머리 차원 64): 블록 = 128 질의 × 머리 하나
constexpr int FQ = 128, FKV = 64, FLD = 72, FW = 8;
__device__ __forceinline__ uint32_t s_u32(const void* p) { return uint32_t(__cvta_generic_to_shared(p)); }
__device__ __forceinline__ void cpa16(void* s, const void* g, bool pred) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(s_u32(s)), "l"(g), "r"(pred ? 16 : 0));
}
__device__ __forceinline__ void ldsm4(uint32_t* r, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(s_u32(p)));
}
__device__ __forceinline__ void ldsm4t(uint32_t* r, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(s_u32(p)));
}
__device__ __forceinline__ void mma(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t pack2(float a, float b) {
    half2 h = __floats2half2_rn(a, b);
    return *reinterpret_cast<uint32_t*>(&h);
}

__global__ void __launch_bounds__(FW * 32) k_flash(const half* __restrict__ Q, const half* __restrict__ K, const half* __restrict__ V,
                                                   half* __restrict__ O, int N, float sl2) {
    extern __shared__ __align__(16) unsigned char smraw[];
    half* sQ = reinterpret_cast<half*>(smraw);
    half* sK = sQ + FQ * FLD;
    half* sV = sK + 2 * FKV * FLD;
    const int h = blockIdx.y, q0 = blockIdx.x * FQ;
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
    const half* Qb = Q + int64_t(h) * N * 64;
    const half* Kb = K + int64_t(h) * N * 64;
    const half* Vb = V + int64_t(h) * N * 64;
    for (int i = tid; i < FQ * 8; i += FW * 32) {
        const int r = i >> 3, c = (i & 7) * 8;
        const bool ok = q0 + r < N;
        cpa16(sQ + r * FLD + c, ok ? Qb + int64_t(q0 + r) * 64 + c : Qb, ok);
    }
    auto load_kv = [&](int buf, int k0) {
        for (int i = tid; i < FKV * 8; i += FW * 32) {
            const int r = i >> 3, c = (i & 7) * 8;
            const bool ok = k0 + r < N;
            cpa16(sK + (buf * FKV + r) * FLD + c, ok ? Kb + int64_t(k0 + r) * 64 + c : Kb, ok);
            cpa16(sV + (buf * FKV + r) * FLD + c, ok ? Vb + int64_t(k0 + r) * 64 + c : Vb, ok);
        }
    };
    load_kv(0, 0);
    asm volatile("cp.async.commit_group;\n" ::);
    asm volatile("cp.async.wait_group 0;\n" ::);
    __syncthreads();
    uint32_t qf[4][4];
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) ldsm4(qf[kk], sQ + (w * 16 + (lane & 15)) * FLD + kk * 16 + (lane >> 4) * 8);
    float o[8][4];
#pragma unroll
    for (int j = 0; j < 8; ++j) o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0.f;
    float mrow[2] = {-INFINITY, -INFINITY}, lrow[2] = {0.f, 0.f};
    const int nt = (N + FKV - 1) / FKV;
    for (int t = 0; t < nt; ++t) {
        const int buf = t & 1;
        if (t + 1 < nt) load_kv(buf ^ 1, (t + 1) * FKV);
        asm volatile("cp.async.commit_group;\n" ::);
        const half* k = sK + buf * FKV * FLD;
        const half* v = sV + buf * FKV * FLD;
        float s[8][4];
#pragma unroll
        for (int j = 0; j < 8; ++j) s[j][0] = s[j][1] = s[j][2] = s[j][3] = 0.f;
#pragma unroll
        for (int kk = 0; kk < 4; ++kk)
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                uint32_t b[4];
                ldsm4(b, k + (j * 16 + (lane & 7) + ((lane >> 4) << 3)) * FLD + kk * 16 + ((lane >> 3) & 1) * 8);
                mma(s[2 * j], qf[kk], b[0], b[1]);
                mma(s[2 * j + 1], qf[kk], b[2], b[3]);
            }
        const int kbase = t * FKV + (lane & 3) * 2;
        float mx[2] = {-INFINITY, -INFINITY};
#pragma unroll
        for (int j = 0; j < 8; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const bool ok = kbase + j * 8 + (e & 1) < N;
                s[j][e] = ok ? s[j][e] * sl2 : -INFINITY;
                mx[e >> 1] = fmaxf(mx[e >> 1], s[j][e]);
            }
        float alpha[2];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            mx[r] = fmaxf(mx[r], __shfl_xor_sync(0xffffffffu, mx[r], 1));
            mx[r] = fmaxf(mx[r], __shfl_xor_sync(0xffffffffu, mx[r], 2));
            const float mn = fmaxf(mrow[r], mx[r]);
            alpha[r] = exp2f(mrow[r] - mn);
            mrow[r] = mn;
            lrow[r] *= alpha[r];
        }
#pragma unroll
        for (int j = 0; j < 8; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const float p = exp2f(s[j][e] - mrow[e >> 1]);
                s[j][e] = p;
                lrow[e >> 1] += p;
                o[j][e] *= alpha[e >> 1];
            }
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            uint32_t a[4] = {pack2(s[2 * kk][0], s[2 * kk][1]), pack2(s[2 * kk][2], s[2 * kk][3]), pack2(s[2 * kk + 1][0], s[2 * kk + 1][1]),
                             pack2(s[2 * kk + 1][2], s[2 * kk + 1][3])};
#pragma unroll
            for (int jn = 0; jn < 4; ++jn) {
                uint32_t b[4];
                ldsm4t(b, v + (kk * 16 + (lane & 7) + ((lane >> 3) & 1) * 8) * FLD + jn * 16 + (lane >> 4) * 8);
                mma(o[2 * jn], a, b[0], b[1]);
                mma(o[2 * jn + 1], a, b[2], b[3]);
            }
        }
        asm volatile("cp.async.wait_group 0;\n" ::);
        __syncthreads();
    }
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        lrow[r] += __shfl_xor_sync(0xffffffffu, lrow[r], 1);
        lrow[r] += __shfl_xor_sync(0xffffffffu, lrow[r], 2);
    }
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        const int qi = q0 + w * 16 + (lane >> 2) + r * 8;
        if (qi >= N) continue;
        const float inv = 1.f / lrow[r];
        half* op = O + int64_t(qi) * C0 + h * 64 + (lane & 3) * 2;
#pragma unroll
        for (int j = 0; j < 8; ++j) *reinterpret_cast<half2*>(op + j * 8) = __floats2half2_rn(o[j][r * 2] * inv, o[j][r * 2 + 1] * inv);
    }
}

// 겹치지 않는 ConvTranspose2d(k = 2): in [ph·pw][4·C] → out [2ph][2pw][C] + bias
__global__ void k_shuffle(const half* in, const float* bias, half* out, int ph, int pw, int C) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const int W = pw * 2;
    if (i >= int64_t(ph) * 2 * W * C) return;
    const int c = int(i % C);
    const int64_t pix = i / C;
    const int y = int(pix / W), x = int(pix % W);
    const float v = h2f(in[(int64_t(y >> 1) * pw + (x >> 1)) * 4 * C + ((y & 1) * 2 + (x & 1)) * C + c]) + bias[c];
    out[i] = __float2half_rn(v);
}

// 양선형 2 배(half_pixel): x [H][W][C] → y [2H][2W][C]
__global__ void k_up2(const half* x, int H, int W, int C, half* y) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= int64_t(H) * W * 4 * C) return;
    const int c = int(i % C);
    const int64_t pix = i / C;
    const int oy = int(pix / (2 * W)), ox = int(pix % (2 * W));
    const float fy = fmaxf((oy + 0.5f) * 0.5f - 0.5f, 0.f), fx = fmaxf((ox + 0.5f) * 0.5f - 0.5f, 0.f);
    const int y0 = int(fy), x0 = int(fx), y1 = min(y0 + 1, H - 1), x1 = min(x0 + 1, W - 1);
    const float ty = fy - y0, tx = fx - x0;
    auto g = [&](int yy, int xx) { return h2f(x[(int64_t(yy) * W + xx) * C + c]); };
    y[i] = __float2half_rn((g(y0, x0) * (1.f - tx) + g(y0, x1) * tx) * (1.f - ty) + (g(y1, x0) * (1.f - tx) + g(y1, x1) * tx) * ty);
}

// UV 입력 블록(1×1, 2 → C) + bias: 사진 크기마다 상수. uv = normalized_view_plane_uv(W, H, 사진 가로세로비)
__global__ void k_uv(const float* w2, const float* bias, int H, int W, int C, float sx, float sy, half* y) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= int64_t(H) * W * C) return;
    const int c = int(i % C);
    const int64_t pix = i / C;
    const int yy = int(pix / W), xx = int(pix % W);
    const float u = -sx * (W - 1) / W + (W > 1 ? xx * (2.f * sx * (W - 1) / W) / (W - 1) : 0.f);
    const float v = -sy * (H - 1) / H + (H > 1 ? yy * (2.f * sy * (H - 1) / H) / (H - 1) : 0.f);
    y[i] = __float2half_rn(w2[c * 2] * u + w2[c * 2 + 1] * v + bias[c]);
}

// 출력: z(hi × wi, fp32) → 양선형(half_pixel) w × h → exp(z) · exp(배율)
__global__ void k_out(const float* z, int hi, int wi, const float* sc, float* d, int h, int w) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= h * w) return;
    const int oy = i / w, ox = i % w;
    const float fy = fmaxf((oy + 0.5f) * float(hi) / h - 0.5f, 0.f), fx = fmaxf((ox + 0.5f) * float(wi) / w - 0.5f, 0.f);
    const int y0 = int(fy), x0 = int(fx), y1 = min(y0 + 1, hi - 1), x1 = min(x0 + 1, wi - 1);
    const float ty = fy - y0, tx = fx - x0;
    const float v = (z[y0 * wi + x0] * (1.f - tx) + z[y0 * wi + x1] * tx) * (1.f - ty) + (z[y1 * wi + x0] * (1.f - tx) + z[y1 * wi + x1] * tx) * ty;
    d[i] = expf(v) * expf(sc[0]);
}

// PyTorch upsample_bicubic2d(align_corners=False, A = -0.75): pos [M][M][C] → [h0][w0][C] (호스트, 시작할 때 한 번)
std::vector<float> bicubic(const float* src, int M, int C, int h0, int w0) {
    auto cub = [](float t, float* c) {
        const float A = -0.75f;
        auto c1 = [&](float x) { return ((A + 2) * x - (A + 3)) * x * x + 1; };
        auto c2 = [&](float x) { return ((A * x - 5 * A) * x + 8 * A) * x - 4 * A; };
        c[0] = c2(t + 1), c[1] = c1(t), c[2] = c1(1 - t), c[3] = c2(2 - t);
    };
    std::vector<float> out(size_t(h0) * w0 * C);
    const float sy = float(M) / h0, sx = float(M) / w0;
    for (int oy = 0; oy < h0; ++oy) {
        const float ry = (oy + 0.5f) * sy - 0.5f;
        const int iy = int(std::floor(ry));
        float cy[4];
        cub(ry - iy, cy);
        for (int ox = 0; ox < w0; ++ox) {
            const float rx = (ox + 0.5f) * sx - 0.5f;
            const int ix = int(std::floor(rx));
            float cx[4];
            cub(rx - ix, cx);
            float* o = &out[(size_t(oy) * w0 + ox) * C];
            for (int a = 0; a < 4; ++a) {
                const int yy = std::min(std::max(iy - 1 + a, 0), M - 1);
                for (int b = 0; b < 4; ++b) {
                    const int xx = std::min(std::max(ix - 1 + b, 0), M - 1);
                    const float wgt = cy[a] * cx[b];
                    const float* s = src + (size_t(yy) * M + xx) * C;
                    for (int c = 0; c < C; ++c) o[c] += wgt * s[c];
                }
            }
        }
    }
    return out;
}

struct HostT {
    std::vector<int64_t> dims;
    std::vector<float> v;
};

struct Block {
    float *n1g, *n1b, *qkvb, *projb, *ls1, *n2g, *n2b, *fc1b, *fc2b, *ls2;
    half *qkv, *proj, *fc1, *fc2;
};

// 합성곱 쌓기(목 · 머리) 한 단계 l(0–3): l → l+1 올리기, l+1 단의 잔차 블록
struct Stage {
    half* wt = nullptr;  // ConvTranspose [4·Co][Ci](l < 3)
    float* bt = nullptr;
    half* wc;            // 3×3 [Co][3][3][Ci]
    float* bc;
    half *ra = nullptr, *rb = nullptr;  // 잔차 블록 3×3 두 개(l+1 = 1–3)
    float *rab = nullptr, *rbb = nullptr;
};

}  // namespace

struct PamMoge {
    int w, h, th, tw, T, P[5], Hs[5], Ws[5];
    cudaStream_t st;
    cudaGraphExec_t graph = nullptr;
    std::map<std::string, HostT> host;
    std::vector<void*> allocs;
    // 가중치
    half* patch_w;
    float *patch_b, *cls, *pos;
    Block blk[12];
    float *norm_g, *norm_b;
    half* proj_w;  // [768][1536] = 두 출력 투영
    float* proj_b;
    half* neck_in0;
    float* neck_in0_b;
    half* neck_uv[5];  // 목 단계별 UV 상수(0 단은 bias 포함, 1–4 단은 1×1(2 → C) + bias)
    Stage neck[4], head[4];
    half* head_in[5];
    float* head_in_b[5];
    half* out_w;  // z 한 줄 [1][32]
    float* out_b;
    half *sh0, *sh2;
    float *sh0b, *sh2b;
    half* sh4;
    float* sh4b;
    // 작업 버퍼
    uint8_t* rgb;
    uint8_t* h_rgb;
    float* h_d;
    float* d;
    half *patches, *ln, *qkv, *Q, *K, *V, *att, *hid, *feats, *enc, *clsn, *s1, *s2;
    float *x, *zraw, *sc;
    half *nout[5], *tmp, *up, *pre, *rel, *hb, *hout[5];
    const char* err = "";

    template <class T>
    T* dev(size_t n) {
        void* p = nullptr;
        if (cudaMalloc(&p, n * sizeof(T)) != cudaSuccess) throw std::string("cudaMalloc");
        allocs.push_back(p);
        return static_cast<T*>(p);
    }
    const HostT& get(const std::string& k) {
        auto it = host.find(k);
        if (it == host.end()) throw "가중치 없음: " + k;
        return it->second;
    }
    float* upf(const std::vector<float>& v) {
        float* p = dev<float>(v.size());
        cudaMemcpy(p, v.data(), v.size() * 4, cudaMemcpyHostToDevice);
        return p;
    }
    half* uph(const std::vector<float>& v) {
        std::vector<half> t(v.size());
        for (size_t i = 0; i < v.size(); ++i) t[i] = __float2half_rn(v[i]);
        half* p = dev<half>(v.size());
        cudaMemcpy(p, t.data(), t.size() * 2, cudaMemcpyHostToDevice);
        return p;
    }
    float* f(const std::string& k) { return upf(get(k).v); }
    // MatMul 가중치 [K][N] → [N][K]
    half* mt(const std::string& k) {
        const HostT& t = get(k);
        const int K = int(t.dims[0]), N = int(t.dims[1]);
        std::vector<float> o(size_t(N) * K);
        for (int i = 0; i < K; ++i)
            for (int j = 0; j < N; ++j) o[size_t(j) * K + i] = t.v[size_t(i) * N + j];
        return uph(o);
    }
    // 1×1 conv / Linear [N][K](…) 그대로
    half* lin(const std::string& k) { return uph(get(k).v); }
    // 3×3 conv [Co][Ci][3][3] → [Co][3][3][Ci]
    half* c3(const std::string& k) {
        const HostT& t = get(k);
        const int Co = int(t.dims[0]), Ci = int(t.dims[1]);
        std::vector<float> o(t.v.size());
        for (int a = 0; a < Co; ++a)
            for (int c = 0; c < Ci; ++c)
                for (int r = 0; r < 9; ++r) o[(size_t(a) * 9 + r) * Ci + c] = t.v[(size_t(a) * Ci + c) * 9 + r];
        return uph(o);
    }
    // ConvTranspose 2×2 [Ci][Co][2][2] → [(ky·2 + kx)·Co + co][Ci]
    half* ct(const std::string& k) {
        const HostT& t = get(k);
        const int Ci = int(t.dims[0]), Co = int(t.dims[1]);
        std::vector<float> o(t.v.size());
        for (int c = 0; c < Ci; ++c)
            for (int a = 0; a < Co; ++a)
                for (int r = 0; r < 4; ++r) o[(size_t(r) * Co + a) * Ci + c] = t.v[(size_t(c) * Co + a) * 4 + r];
        return uph(o);
    }
    Stage stage(const std::string& p, int l) {
        Stage s;
        const std::string r = p + ".resamplers." + std::to_string(l);
        if (l < 3) {
            s.wt = ct(r + ".0.weight");
            s.bt = f(r + ".0.bias");
        }
        s.wc = c3(r + ".1.weight");
        s.bc = f(r + ".1.bias");
        if (l + 1 <= 3) {
            const std::string b = p + ".res_blocks." + std::to_string(l + 1) + ".0.layers.";
            s.ra = c3(b + "2.weight");
            s.rab = f(b + "2.bias");
            s.rb = c3(b + "5.weight");
            s.rbb = f(b + "5.bias");
        }
        return s;
    }

    void load() {
        // 패치 임베딩 [768][3][14][14] → [768][592]: (ky·14 + kx)·3 + c
        {
            const HostT& t = get("encoder.backbone.patch_embed.proj.weight");
            if (t.dims[0] != C0 || host.count("encoder.backbone.blocks.12.norm1.weight") || !host.count("encoder.backbone.blocks.11.norm1.weight"))
                throw std::string("MoGe-2 ViT-B(768 채널 · 12 층) 가중치만 돈다");
            std::vector<float> o(size_t(C0) * PK, 0.f);
            for (int a = 0; a < C0; ++a)
                for (int c = 0; c < 3; ++c)
                    for (int r = 0; r < 196; ++r) o[size_t(a) * PK + r * 3 + c] = t.v[(size_t(a) * 3 + c) * 196 + r];
            patch_w = uph(o);
        }
        patch_b = f("encoder.backbone.patch_embed.proj.bias");
        cls = f("encoder.backbone.cls_token");
        // 위치: [cls 위치 | 쌍삼차 보간한 패치 위치] [T][768]
        {
            const HostT& pc = get("pos_cls");
            const HostT& pp = get("pos_patch");
            const int M = int(std::lround(std::sqrt(double(pp.dims[1]))));
            std::vector<float> ip = bicubic(pp.v.data(), M, C0, th, tw);
            std::vector<float> all(pc.v);
            all.insert(all.end(), ip.begin(), ip.end());
            pos = upf(all);
        }
        for (int i = 0; i < 12; ++i) {
            const std::string b = "encoder.backbone.blocks." + std::to_string(i) + ".";
            Block& k = blk[i];
            k.n1g = f(b + "norm1.weight"), k.n1b = f(b + "norm1.bias");
            k.qkv = mt(b + "attn.qkv.weightT"), k.qkvb = f(b + "attn.qkv.bias");
            k.proj = mt(b + "attn.proj.weightT"), k.projb = f(b + "attn.proj.bias");
            k.ls1 = f(b + "ls1.gamma");
            k.n2g = f(b + "norm2.weight"), k.n2b = f(b + "norm2.bias");
            k.fc1 = mt(b + "mlp.fc1.weightT"), k.fc1b = f(b + "mlp.fc1.bias");
            k.fc2 = mt(b + "mlp.fc2.weightT"), k.fc2b = f(b + "mlp.fc2.bias");
            k.ls2 = f(b + "ls2.gamma");
        }
        norm_g = f("encoder.backbone.norm.weight"), norm_b = f("encoder.backbone.norm.bias");
        {
            const HostT& a = get("encoder.output_projections.0.weight");
            const HostT& b = get("encoder.output_projections.1.weight");
            std::vector<float> o(size_t(C0) * 2 * C0);
            for (int r = 0; r < C0; ++r)
                for (int c = 0; c < C0; ++c) o[size_t(r) * 2 * C0 + c] = a.v[size_t(r) * C0 + c], o[size_t(r) * 2 * C0 + C0 + c] = b.v[size_t(r) * C0 + c];
            proj_w = uph(o);
            std::vector<float> bb(get("encoder.output_projections.0.bias").v);
            const auto& b1 = get("encoder.output_projections.1.bias").v;
            for (int c = 0; c < C0; ++c) bb[c] += b1[c];
            proj_b = upf(bb);
        }
        // 목 입력 0 단 [768][770]: 앞 768 = 특징, 뒤 2 = UV(상수로)
        const float ar = float(w) / float(h);
        const float sx = ar / std::sqrt(1 + ar * ar), sy = 1 / std::sqrt(1 + ar * ar);
        {
            const HostT& t = get("neck.input_blocks.0.weight");
            std::vector<float> wf(size_t(C0) * C0), w2(size_t(C0) * 2);
            for (int r = 0; r < C0; ++r) {
                for (int c = 0; c < C0; ++c) wf[size_t(r) * C0 + c] = t.v[size_t(r) * 770 + c];
                w2[r * 2] = t.v[size_t(r) * 770 + 768], w2[r * 2 + 1] = t.v[size_t(r) * 770 + 769];
            }
            neck_in0 = uph(wf);
            float* w2d = upf(w2);
            float* bd = f("neck.input_blocks.0.bias");
            neck_uv[0] = dev<half>(size_t(P[0]) * C0);
            k_uv<<<nb(int64_t(P[0]) * C0), kT, 0, st>>>(w2d, bd, Hs[0], Ws[0], C0, sx, sy, neck_uv[0]);
        }
        for (int l = 1; l < 5; ++l) {
            const std::string b = "neck.input_blocks." + std::to_string(l);
            float* w2d = f(b + ".weight");
            float* bd = f(b + ".bias");
            neck_uv[l] = dev<half>(size_t(P[l]) * CH[l]);
            k_uv<<<nb(int64_t(P[l]) * CH[l]), kT, 0, st>>>(w2d, bd, Hs[l], Ws[l], CH[l], sx, sy, neck_uv[l]);
        }
        for (int l = 0; l < 4; ++l) neck[l] = stage("neck", l), head[l] = stage("points_head", l);
        for (int l = 0; l < 5; ++l) {
            const std::string b = "points_head.input_blocks." + std::to_string(l);
            head_in[l] = lin(b + ".weight");
            head_in_b[l] = f(b + ".bias");
        }
        {
            const HostT& t = get("points_head.output_blocks.4.weight");  // [3][32]: z = 2 번 줄
            std::vector<float> z(t.v.begin() + 64, t.v.begin() + 96);
            out_w = uph(z);
            out_b = upf({get("points_head.output_blocks.4.bias").v[2]});
        }
        sh0 = lin("scale_head.0.weight"), sh0b = f("scale_head.0.bias");
        sh2 = lin("scale_head.2.weight"), sh2b = f("scale_head.2.bias");
        sh4 = lin("scale_head.4.weight"), sh4b = f("scale_head.4.bias");
        host.clear();
    }

    void buffers() {
        rgb = dev<uint8_t>(size_t(w) * h * 3);
        d = dev<float>(size_t(w) * h);
        cudaHostAlloc(&h_rgb, size_t(w) * h * 3, cudaHostAllocDefault);
        cudaHostAlloc(&h_d, size_t(w) * h * 4, cudaHostAllocDefault);
        patches = dev<half>(size_t(P[0]) * PK);
        x = dev<float>(size_t(T) * C0);
        ln = dev<half>(size_t(T) * C0);
        qkv = dev<half>(size_t(T) * 3 * C0);
        Q = dev<half>(size_t(T) * C0), K = dev<half>(size_t(T) * C0), V = dev<half>(size_t(T) * C0);
        att = dev<half>(size_t(T) * C0);
        hid = dev<half>(size_t(T) * MLP);
        feats = dev<half>(size_t(P[0]) * 2 * C0);
        enc = dev<half>(size_t(P[0]) * C0);
        clsn = dev<half>(C0), s1 = dev<half>(C0), s2 = dev<half>(C0);
        sc = dev<float>(1);
        size_t mx = 0;
        for (int l = 0; l < 5; ++l) {
            nout[l] = dev<half>(size_t(P[l]) * CH[l]);
            hout[l] = dev<half>(size_t(P[l]) * CH[l]);
            mx = std::max(mx, size_t(P[l]) * CH[l]);
        }
        mx = std::max(mx, size_t(P[4]) * 64);      // 4 단 올리기(64 채널)
        mx = std::max(mx, size_t(P[3]) * 4 * 64);  // ConvTranspose 중간
        tmp = dev<half>(mx), up = dev<half>(mx), pre = dev<half>(mx), rel = dev<half>(mx), hb = dev<half>(mx);
        zraw = dev<float>(P[4]);
    }

    // 합성곱 쌓기 한 단계: src(l 단, Ci) → dst(l+1 단). add = l+1 단 입력 블록. 3×3 은 가장자리 복제
    void step(const Stage& s, int l, const half* src, const half* add, half* dst) {
        const int Ci = CH[l], Co = CH[l + 1], H = Hs[l + 1], W = Ws[l + 1];
        if (l < 3) {
            Epi e;
            e.yh = tmp, e.ldy = 4 * Co;
            gemm(src, Ci, s.wt, Ci, P[l], 4 * Co, Ci, e, st);
            k_shuffle<<<nb(int64_t(P[l + 1]) * Co), kT, 0, st>>>(tmp, s.bt, up, Hs[l], Ws[l], Co);
        } else {
            k_up2<<<nb(int64_t(P[l]) * 4 * Ci), kT, 0, st>>>(src, Hs[l], Ws[l], Ci, up);
        }
        const int Cu = l < 3 ? Co : Ci;  // 3×3 입력 채널(4 단은 올린 64 채널)
        Epi e;
        e.bias = s.bc, e.add = add, e.ldy = Co;
        if (s.ra) {
            e.yh = pre, e.yr = rel;
            conv3x3({H, W, Cu, Co, true}, up, s.wc, e, st);
            Epi a;
            a.bias = s.rab, a.act = kRelu, a.yh = hb, a.ldy = Co;
            conv3x3({H, W, Co, Co, true}, rel, s.ra, a, st);
            Epi b;
            b.bias = s.rbb, b.add = pre, b.yh = dst, b.ldy = Co;
            conv3x3({H, W, Co, Co, true}, hb, s.rb, b, st);
        } else {
            e.yh = dst;
            conv3x3({H, W, Cu, Co, true}, up, s.wc, e, st);
        }
    }

    void forward() {
        cudaMemcpyAsync(rgb, h_rgb, size_t(w) * h * 3, cudaMemcpyHostToDevice, st);
        // 인코더
        k_patches<<<nb(int64_t(P[0]) * PK), kT, 0, st>>>(rgb, w, h, tw, th, patches);
        {
            Epi e;
            e.bias = patch_b, e.yf = x + C0, e.ldy = C0;
            gemm(patches, PK, patch_w, PK, P[0], C0, PK, e, st);
        }
        k_pos<<<nb(int64_t(T) * C0), kT, 0, st>>>(x, cls, pos, T);
        const int fsm = (FQ + 4 * FKV) * FLD * int(sizeof(half));
        for (int i = 0; i < 12; ++i) {
            const Block& k = blk[i];
            k_ln<<<T, 256, 0, st>>>(x, ln, C0, k.n1g, k.n1b);
            Epi e1;
            e1.bias = k.qkvb, e1.yh = qkv, e1.ldy = 3 * C0;
            gemm(ln, C0, k.qkv, C0, T, 3 * C0, C0, e1, st);
            k_qkv<<<nb(int64_t(T) * HEADS * 3 * 32), kT, 0, st>>>(qkv, T, Q, K, V);
            k_flash<<<dim3(cdiv(T, FQ), HEADS), FW * 32, fsm, st>>>(Q, K, V, att, T, 0.125f * 1.4426950408889634f);
            Epi e2;
            e2.bias = k.projb, e2.gamma = k.ls1, e2.yf = x, e2.ldy = C0;
            gemm(att, C0, k.proj, C0, T, C0, C0, e2, st);
            k_ln<<<T, 256, 0, st>>>(x, ln, C0, k.n2g, k.n2b);
            Epi e3;
            e3.bias = k.fc1b, e3.act = kGelu, e3.yh = hid, e3.ldy = MLP;
            gemm(ln, C0, k.fc1, C0, T, MLP, C0, e3, st);
            Epi e4;
            e4.bias = k.fc2b, e4.gamma = k.ls2, e4.yf = x, e4.ldy = C0;
            gemm(hid, MLP, k.fc2, MLP, T, C0, MLP, e4, st);
            if (i == L5) k_ln<<<P[0], 256, 0, st>>>(x + C0, feats, 2 * C0, norm_g, norm_b);
            if (i == L11) {
                k_ln<<<P[0], 256, 0, st>>>(x + C0, feats + C0, 2 * C0, norm_g, norm_b);
                k_ln<<<1, 256, 0, st>>>(x, clsn, C0, norm_g, norm_b);
            }
        }
        {
            Epi e;
            e.bias = proj_b, e.yh = enc, e.ldy = C0;
            gemm(feats, 2 * C0, proj_w, 2 * C0, P[0], C0, 2 * C0, e, st);
        }
        // 배율 MLP(cls)
        {
            Epi a;
            a.bias = sh0b, a.act = kRelu, a.yh = s1, a.ldy = C0;
            gemm(clsn, C0, sh0, C0, 1, C0, C0, a, st);
            Epi b;
            b.bias = sh2b, b.act = kRelu, b.yh = s2, b.ldy = C0;
            gemm(s1, C0, sh2, C0, 1, C0, C0, b, st);
            Epi c;
            c.bias = sh4b, c.yf = sc, c.ldy = 1;
            gemm(s2, C0, sh4, C0, 1, 1, C0, c, st);
        }
        // 목: 0 단 = 입력 블록(특징 + UV 상수)
        {
            Epi e;
            e.add = neck_uv[0], e.yh = nout[0], e.ldy = C0;
            gemm(enc, C0, neck_in0, C0, P[0], C0, C0, e, st);
        }
        for (int l = 0; l < 4; ++l) step(neck[l], l, nout[l], neck_uv[l + 1], nout[l + 1]);
        // 점 머리: 단마다 입력 블록(1×1)을 목 출력에 걸어 더한다
        {
            Epi e;
            e.bias = head_in_b[0], e.yh = hout[0], e.ldy = C0;
            gemm(nout[0], C0, head_in[0], C0, P[0], C0, C0, e, st);
        }
        for (int l = 0; l < 4; ++l) {
            // l+1 단 입력 블록 결과를 hout[l+1] 에 먼저 두고, 올린 값에 더해 같은 자리에 쓴다(add 와 dst 가 같은 칸)
            Epi e;
            e.bias = head_in_b[l + 1], e.yh = hout[l + 1], e.ldy = CH[l + 1];
            gemm(nout[l + 1], CH[l + 1], head_in[l + 1], CH[l + 1], P[l + 1], CH[l + 1], CH[l + 1], e, st);
            step(head[l], l, hout[l], hout[l + 1], hout[l + 1]);
        }
        {
            Epi e;
            e.bias = out_b, e.yf = zraw, e.ldy = 1;
            gemm(hout[4], CH[4], out_w, CH[4], P[4], 1, CH[4], e, st);
        }
        k_out<<<nb(int64_t(w) * h), kT, 0, st>>>(zraw, Hs[4], Ws[4], sc, d, h, w);
        cudaMemcpyAsync(h_d, d, size_t(w) * h * 4, cudaMemcpyDeviceToHost, st);
    }
};

extern "C" {

// 사진 w × h, 기본 토큰 수(MoGe 의 num_tokens)로 만든다. 그 뒤 pam_moge_weight 로 가중치를 다 넣고 pam_moge_ready
PamMoge* pam_moge_create(int w, int h, int tokens) {
    PamMoge* m = new PamMoge();
    m->w = w, m->h = h;
    const double ar = double(w) / h;
    m->th = int(std::nearbyint(std::sqrt(tokens / ar)));
    m->tw = int(std::nearbyint(std::sqrt(tokens * ar)));
    m->T = m->th * m->tw + 1;
    for (int l = 0; l < 5; ++l) m->Hs[l] = m->th << l, m->Ws[l] = m->tw << l, m->P[l] = m->Hs[l] * m->Ws[l];
    if (cudaStreamCreateWithFlags(&m->st, cudaStreamNonBlocking) != cudaSuccess) {
        delete m;
        return nullptr;
    }
    return m;
}

void pam_moge_weight(PamMoge* m, const char* name, int nd, const int64_t* dims, const float* data) {
    HostT t;
    t.dims.assign(dims, dims + nd);
    size_t n = 1;
    for (int i = 0; i < nd; ++i) n *= size_t(dims[i]);
    t.v.assign(data, data + n);
    m->host[name] = std::move(t);
}

// 가중치를 GPU 로 옮기고 한 번 돌려 본 뒤 CUDA 그래프를 잡는다. 0 = 성공
int pam_moge_ready(PamMoge* m) {
    try {
        m->load();
        m->buffers();
        cudaFuncSetAttribute(k_flash, cudaFuncAttributeMaxDynamicSharedMemorySize, (FQ + 4 * FKV) * FLD * int(sizeof(half)));
        std::memset(m->h_rgb, 128, size_t(m->w) * m->h * 3);
        m->forward();
        if (cudaStreamSynchronize(m->st) != cudaSuccess) throw std::string(cudaGetErrorString(cudaGetLastError()));
        cudaGraph_t g;
        cudaStreamBeginCapture(m->st, cudaStreamCaptureModeThreadLocal);
        m->forward();
        cudaStreamEndCapture(m->st, &g);
        if (cudaGraphInstantiate(&m->graph, g, 0) != cudaSuccess) throw std::string("그래프 만들기 실패");
        cudaGraphDestroy(g);
    } catch (const std::string& e) {
        static std::string keep;
        keep = e;
        m->err = keep.c_str();
        return -1;
    }
    return 0;
}

const char* pam_moge_error(PamMoge* m) { return m->err; }
uint8_t* pam_moge_rgb(PamMoge* m) { return m->h_rgb; }
float* pam_moge_depth(PamMoge* m) { return m->h_d; }

// 고정 버퍼의 RGB → 깊이(m, 모델 미터 = exp(z) · 배율, w × h)
int pam_moge_run(PamMoge* m) {
    if (cudaGraphLaunch(m->graph, m->st) != cudaSuccess) return -1;
    return cudaStreamSynchronize(m->st) == cudaSuccess ? 0 : -1;
}

void pam_moge_destroy(PamMoge* m) {
    if (!m) return;
    cudaStreamSynchronize(m->st);
    if (m->graph) cudaGraphExecDestroy(m->graph);
    for (void* p : m->allocs) cudaFree(p);
    if (m->h_rgb) cudaFreeHost(m->h_rgb);
    if (m->h_d) cudaFreeHost(m->h_d);
    cudaStreamDestroy(m->st);
    delete m;
}

}  // extern "C"
