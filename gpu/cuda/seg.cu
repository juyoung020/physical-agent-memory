// 분할 모델(ObjectSAM · YOLO26-seg · FastSAM = YOLOv8-seg 꼴) 추론. 그래프는 Rust(gpu/src/seg.rs · fastsam.rs)가 연산 목록으로 풀어 넘기고, 여기서는 연산마다 커널을 올린다.
//
// - 값은 모두 fp32 NCHW(배치 1): ONNX Runtime 과 같은 정밀도라 마스크 · 점수가 거의 그대로다.
// - 메모리는 판 셋: 활성값(장치), 가중치(장치), 입력 u8 · 출력 f32(고정 호스트 메모리, 커널이 바로 읽고 씀 = 복사 엔진 전환 없음).
// - 한 장 = CUDA 그래프 하나(처음 한 번 그대로 돌려 확인한 뒤 잡는다).
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <algorithm>
#include <cstring>
#include <string>
#include <vector>

namespace {

// 연산 종류(Rust seg.rs 의 Op 와 같은 번호)
enum Kind { kPrep = 0, kConv = 1, kDw = 2, kConvT = 3, kMaxPool = 4, kResize = 5, kBin = 6, kSigmoid = 7, kCopy = 8, kMatMul = 9, kSoftmax = 10 };

struct Op {
    int32_t kind;
    int32_t a[15];
    int64_t p[6];  // 포인터 = (판 << 40) | 원소 위치, 없으면 -1
};

constexpr int kT = 256;
inline unsigned nb(int64_t n) { return unsigned((n + kT - 1) / kT); }

__device__ __forceinline__ float silu(float v) { return v * (1.f / (1.f + expf(-v))); }

// 사진 u8 NHWC(sw×sh) → 모델 입력 f32 NCHW(dw×dh, 값 / 255): 사진을 nw×nh 로 쌍선형(OpenCV INTER_LINEAR 과 비트까지 같음,
// 아래 설명)으로 줄이거나 늘려 (px, py) 에 두고 나머지는 회색 114. nw×nh == sw×sh 이면 그대로 옮김
__global__ void k_prep(const uint8_t* in, float* y, int sw, int sh, int dw, int dh, int nw, int nh, int px, int py) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= dw * dh) return;
    const int64_t n = int64_t(dw) * dh;
    const int x = i % dw - px, yy = i / dw - py;
    if (x < 0 || yy < 0 || x >= nw || yy >= nh) {
        for (int c = 0; c < 3; ++c) y[c * n + i] = 114.f / 255.f;
        return;
    }
    if (nw == sw && nh == sh) {
        const int o = (yy * sw + x) * 3;
        for (int c = 0; c < 3; ++c) y[c * n + i] = float(in[o + c]) / 255.f;
        return;
    }
    // OpenCV cv::resize(INTER_LINEAR, u8) 와 비트까지 같게: 좌표 f = (d + 0.5) / (새 / 원본) − 0.5(배정밀도 → 단정밀도), 앞 칸 = 내림.
    // 가로는 범위 밖이면 끝 칸에 가중 0, 세로는 그대로 두고 줄만 범위 안으로. 가중 = 반올림(가중 × 2048) 정수,
    // 가로 합(정수) 뒤 세로는 SIMD 경로 그대로 ((b0·(r0 >> 4)) >> 16 + (b1·(r1 >> 4)) >> 16 + 2) >> 2
    float fx = float((x + 0.5) * (1.0 / (double(nw) / sw)) - 0.5), fy = float((yy + 0.5) * (1.0 / (double(nh) / sh)) - 0.5);
    int x0 = int(floorf(fx)), y0 = int(floorf(fy));
    fx -= x0, fy -= y0;
    if (x0 < 0) x0 = 0, fx = 0.f;
    if (x0 >= sw - 1) x0 = sw - 1, fx = 0.f;
    const int x1 = min(x0 + 1, sw - 1);
    const int ya = min(max(y0, 0), sh - 1), yb = min(max(y0 + 1, 0), sh - 1);
    const int a0 = int(rintf((1.f - fx) * 2048.f)), a1 = int(rintf(fx * 2048.f));
    const int b0 = int(rintf((1.f - fy) * 2048.f)), b1 = int(rintf(fy * 2048.f));
    for (int c = 0; c < 3; ++c) {
        const int r0 = in[(ya * sw + x0) * 3 + c] * a0 + in[(ya * sw + x1) * 3 + c] * a1;
        const int r1 = in[(yb * sw + x0) * 3 + c] * a0 + in[(yb * sw + x1) * 3 + c] * a1;
        const int v = (((b0 * (r0 >> 4)) >> 16) + ((b1 * (r1 >> 4)) >> 16) + 2) >> 2;
        y[c * n + i] = float(min(max(v, 0), 255)) / 255.f;
    }
}

// 합성곱(groups = 1): 암묵 GEMM. 출력 [Co][OH·OW] = W[Co][Ci·K·K] · col[Ci·K·K][OH·OW]
// 블록 = 출력 채널 BM × 화소 BN, 스레드마다 TM × TN 칸. k 는 16 씩: 다음 조각을 레지스터로 미리 읽고 공유 메모리는 두 벌.
// 칸마다 k 를 차례로 더한다(FMA). KS = 커널 크기(1 · 3, 0 = 실행 때 값 K)
// part 가 있으면 k 를 kchunk 씩 나눠(blockIdx.z) 부분합만 part[z][Co][NP] 에 쓰고, k_reduce 가 더해 마무리한다(블록이 적은 작은 층)
template <int BM, int BN, int TM, int TN, int KS>
__global__ void __launch_bounds__((BM / TM) * (BN / TN)) k_conv(const float* __restrict__ x, const float* __restrict__ w, const float* __restrict__ bias, float* __restrict__ y,
                                                                const float* __restrict__ add, int Ci, int H, int W, int Co, int OH, int OW, int Kr, int S, int P, int act,
                                                                int kchunk, float* __restrict__ part) {
    constexpr int BK = 16, NT = (BM / TM) * (BN / TN);
    constexpr int NA = (BM * BK + NT - 1) / NT, NB = BK * BN / NT, RS = NT / BN;  // 스레드마다 A · B 적재 수, B 한 번에 도는 k 줄 수
    static_assert(NA >= 1 && NB >= 1 && RS >= 1 && NT % BN == 0, "tile");
    const int K = KS ? KS : Kr, KK2 = K * K;
    __shared__ float As[2][BK][BM];
    __shared__ float Bs[2][BK][BN + 4];
    const int KK = Ci * KK2, NP = OH * OW;
    const int kb = blockIdx.z * kchunk, ke = min(KK, kb + kchunk);
    const int co0 = blockIdx.y * BM, p0 = blockIdx.x * BN;
    const int tid = threadIdx.x, tx = tid % (BN / TN), ty = tid / (BN / TN);
    // B: 스레드마다 화소 하나(bp), k 줄 bk0 + RS·r
    const int bp = p0 + tid % BN, bk0 = tid / BN;
    const bool bvalid = bp < NP;
    const int iy0 = (bp / OW) * S - P, ix0 = (bp % OW) * S - P;
    const bool plain = KS == 1 && S == 1 && P == 0;  // 1×1: 입력 화소 = 출력 화소
    float ra[NA], rb[NB];
    auto load = [&](int k0) {
#pragma unroll
        for (int r = 0; r < NA; ++r) {
            const int e = tid + r * NT, m = e / BK, k = k0 + e % BK, co = co0 + m;
            ra[r] = (e < BM * BK && co < Co && k < ke) ? w[int64_t(co) * KK + k] : 0.f;
        }
#pragma unroll
        for (int r = 0; r < NB; ++r) {
            const int k = k0 + bk0 + r * RS;
            float v = 0.f;
            if (bvalid && k < ke) {
                if (plain) {
                    v = x[int64_t(k) * NP + bp];
                } else {
                    const int ci = k / KK2, t = k - ci * KK2, ky = t / K, kx = t - ky * K;
                    const int iy = iy0 + ky, ix = ix0 + kx;
                    if (iy >= 0 && iy < H && ix >= 0 && ix < W) v = x[(int64_t(ci) * H + iy) * W + ix];
                }
            }
            rb[r] = v;
        }
    };
    auto store = [&](int buf) {
#pragma unroll
        for (int r = 0; r < NA; ++r) {
            const int e = tid + r * NT;
            if (e < BM * BK) As[buf][e % BK][e / BK] = ra[r];
        }
#pragma unroll
        for (int r = 0; r < NB; ++r) Bs[buf][bk0 + r * RS][tid % BN] = rb[r];
    };
    float acc[TM][TN];
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) acc[i][j] = 0.f;
    load(kb);
    store(0);
    __syncthreads();
    int buf = 0;
    for (int k0 = kb; k0 < ke; k0 += BK) {
        const bool more = k0 + BK < ke;
        if (more) load(k0 + BK);
#pragma unroll
        for (int kk = 0; kk < BK; ++kk) {
            float a[TM], b[TN];
#pragma unroll
            for (int i = 0; i < TM; ++i) a[i] = As[buf][kk][ty + (BM / TM) * i];
#pragma unroll
            for (int j = 0; j < TN; ++j) b[j] = Bs[buf][kk][tx + (BN / TN) * j];
#pragma unroll
            for (int i = 0; i < TM; ++i)
#pragma unroll
                for (int j = 0; j < TN; ++j) acc[i][j] = __fmaf_rn(a[i], b[j], acc[i][j]);
        }
        if (more) {
            store(buf ^ 1);
            __syncthreads();
            buf ^= 1;
        }
    }
#pragma unroll
    for (int i = 0; i < TM; ++i) {
        const int co = co0 + ty + (BM / TM) * i;
        if (co >= Co) continue;
        const float bv = bias ? bias[co] : 0.f;
#pragma unroll
        for (int j = 0; j < TN; ++j) {
            const int p = p0 + tx + (BN / TN) * j;
            if (p >= NP) continue;
            if (part) {
                part[(int64_t(blockIdx.z) * Co + co) * NP + p] = acc[i][j];
                continue;
            }
            float v = acc[i][j] + bv;
            if (act) v = silu(v);
            const int64_t o = int64_t(co) * NP + p;
            if (add) v += add[o];
            y[o] = v;
        }
    }
}

// 부분합 더하기(나눈 차례대로) + bias, SiLU, + add
__global__ void k_reduce(const float* __restrict__ part, int ns, int Co, int NP, const float* __restrict__ bias, float* __restrict__ y, const float* __restrict__ add, int act) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x, n = int64_t(Co) * NP;
    if (i >= n) return;
    float v = part[i];
    for (int z = 1; z < ns; ++z) v += part[z * n + i];
    v += bias ? bias[i / NP] : 0.f;
    if (act) v = silu(v);
    if (add) v += add[i];
    y[i] = v;
}

int g_sms = 0;  // SM 수

// k 나누기 수: 블록이 SM 의 두 배에 못 미치면 k 를 나눠 채운다(조각마다 k 128 이상)
template <int BM, int BN>
int splits(const int* a) {
    const int64_t blocks = int64_t((a[4] * a[5] + BN - 1) / BN) * ((a[3] + BM - 1) / BM);
    const int KK = a[0] * a[6] * a[6];
    if (blocks >= 2 * g_sms) return 1;
    return int(std::max<int64_t>(1, std::min<int64_t>((2 * g_sms + blocks - 1) / blocks, KK / 128)));
}

template <int BM, int BN, int TM, int TN>
int64_t conv_go(const float* x, const float* w, const float* b, float* y, const float* add, const int* a, float* ws, cudaStream_t st) {
    // a: Ci H W Co OH OW K S P groups act
    const int ns = splits<BM, BN>(a);
    const int64_t NP = int64_t(a[4]) * a[5];
    if (!st) return ns > 1 ? ns * a[3] * NP : 0;  // 부분합 버퍼 크기만
    const int KK = a[0] * a[6] * a[6], kchunk = ns > 1 ? (KK / ns + 15) / 16 * 16 : KK;
    const int nz = (KK + kchunk - 1) / kchunk;
    float* part = nz > 1 ? ws : nullptr;
    dim3 gr(unsigned((NP + BN - 1) / BN), unsigned((a[3] + BM - 1) / BM), unsigned(nz));
    constexpr int NT = (BM / TM) * (BN / TN);
    if (a[6] == 1)
        k_conv<BM, BN, TM, TN, 1><<<gr, NT, 0, st>>>(x, w, b, y, add, a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7], a[8], a[10], kchunk, part);
    else if (a[6] == 3)
        k_conv<BM, BN, TM, TN, 3><<<gr, NT, 0, st>>>(x, w, b, y, add, a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7], a[8], a[10], kchunk, part);
    else
        k_conv<BM, BN, TM, TN, 0><<<gr, NT, 0, st>>>(x, w, b, y, add, a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7], a[8], a[10], kchunk, part);
    if (part) k_reduce<<<nb(a[3] * NP), kT, 0, st>>>(part, nz, a[3], int(NP), b, y, add, a[10]);
    return 0;
}

// 출력 채널 수에 맞는 타일. st 가 없으면 부분합 버퍼 크기(원소)만 돌려준다
int64_t conv(const float* x, const float* w, const float* b, float* y, const float* add, const int* a, float* ws, cudaStream_t st) {
    const int co = a[3];
    if (co >= 128) return conv_go<64, 128, 8, 4>(x, w, b, y, add, a, ws, st);
    if (co >= 64) return conv_go<64, 128, 8, 4>(x, w, b, y, add, a, ws, st);
    if (co >= 32) return conv_go<32, 128, 4, 4>(x, w, b, y, add, a, ws, st);
    if (co >= 16) return conv_go<16, 256, 2, 8>(x, w, b, y, add, a, ws, st);
    return conv_go<8, 256, 1, 8>(x, w, b, y, add, a, ws, st);
}

// 채널별 합성곱(groups = Ci = Co)
__global__ void k_dw(const float* __restrict__ x, const float* __restrict__ w, const float* __restrict__ bias, float* __restrict__ y, const float* __restrict__ add,
                     int C, int H, int W, int OH, int OW, int K, int S, int P, int act) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= int64_t(C) * OH * OW) return;
    const int c = int(i / (OH * OW)), p = int(i % (OH * OW)), oy = p / OW, ox = p % OW;
    float acc = 0.f;
    for (int ky = 0; ky < K; ++ky) {
        const int iy = oy * S - P + ky;
        if (iy < 0 || iy >= H) continue;
        for (int kx = 0; kx < K; ++kx) {
            const int ix = ox * S - P + kx;
            if (ix < 0 || ix >= W) continue;
            acc = __fmaf_rn(w[(c * K + ky) * K + kx], x[(int64_t(c) * H + iy) * W + ix], acc);
        }
    }
    float v = acc + (bias ? bias[c] : 0.f);
    if (act) v = silu(v);
    if (add) v += add[i];
    y[i] = v;
}

// 전치 합성곱 2×2, 보폭 2: y[co][oy][ox] = b[co] + Σ x[ci][oy/2][ox/2] · w[ci][co][oy%2][ox%2]
__global__ void k_convt2(const float* __restrict__ x, const float* __restrict__ w, const float* __restrict__ bias, float* __restrict__ y, int Ci, int H, int W, int Co, int act) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const int OH = H * 2, OW = W * 2;
    if (i >= int64_t(Co) * OH * OW) return;
    const int co = int(i / (OH * OW)), p = int(i % (OH * OW)), oy = p / OW, ox = p % OW;
    const int t = (oy & 1) * 2 + (ox & 1);
    const int64_t xi = int64_t(oy >> 1) * W + (ox >> 1);
    float acc = 0.f;
    for (int ci = 0; ci < Ci; ++ci) acc = __fmaf_rn(x[int64_t(ci) * H * W + xi], w[(int64_t(ci) * Co + co) * 4 + t], acc);
    float v = acc + (bias ? bias[co] : 0.f);
    if (act) v = silu(v);
    y[i] = v;
}

// 최대 풀링(보폭 1, 크기 유지)
__global__ void k_maxpool(const float* __restrict__ x, float* __restrict__ y, int C, int H, int W, int K, int P) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= int64_t(C) * H * W) return;
    const int c = int(i / (H * W)), p = int(i % (H * W)), oy = p / W, ox = p % W;
    float m = -INFINITY;
    for (int ky = 0; ky < K; ++ky) {
        const int iy = oy - P + ky;
        if (iy < 0 || iy >= H) continue;
        for (int kx = 0; kx < K; ++kx) {
            const int ix = ox - P + kx;
            if (ix < 0 || ix >= W) continue;
            m = fmaxf(m, x[(int64_t(c) * H + iy) * W + ix]);
        }
    }
    y[i] = m;
}

// 가까운 화소 키우기(정수 배, asymmetric · floor)
__global__ void k_resize(const float* __restrict__ x, float* __restrict__ y, int C, int H, int W, int s) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const int OH = H * s, OW = W * s;
    if (i >= int64_t(C) * OH * OW) return;
    const int c = int(i / (OH * OW)), p = int(i % (OH * OW));
    y[i] = x[(int64_t(c) * H + (p / OW) / s) * W + (p % OW) / s];
}

// 두 값 연산: b 는 a 와 같은 크기거나 값 하나. op 0 = 더하기, 1 = 곱하기, 2 = 빼기
__global__ void k_bin(const float* __restrict__ a, const float* __restrict__ b, float* __restrict__ y, int64_t n, int64_t nb_, int op) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float u = a[i], v = b[nb_ == 1 ? 0 : i];
    y[i] = op == 0 ? u + v : op == 1 ? u * v : u - v;
}

__global__ void k_sigmoid(const float* __restrict__ x, float* __restrict__ y, int64_t n) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) y[i] = 1.f / (1.f + expf(-x[i]));
}

// 4 차원 띄엄 복사(Split · Concat · Transpose): 칸 (i0..i3) 를 원본 간격 s · 대상 간격 d 로
struct Copy4 {
    int d[4];
    int64_t s[4], t[4];
};
__global__ void k_copy(const float* __restrict__ x, float* __restrict__ y, Copy4 g) {
    const int64_t n = int64_t(g.d[0]) * g.d[1] * g.d[2] * g.d[3];
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int64_t r = i, so = 0, to = 0;
    for (int k = 3; k >= 0; --k) {
        const int64_t c = r % g.d[k];
        r /= g.d[k];
        so += c * g.s[k];
        to += c * g.t[k];
    }
    y[to] = x[so];
}

// 묶음 행렬곱 C[b] = A[b](M×K) · B[b](K×N)
__global__ void k_matmul(const float* __restrict__ A, const float* __restrict__ B, float* __restrict__ C, int bt, int M, int K, int N) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= int64_t(bt) * M * N) return;
    const int b = int(i / (int64_t(M) * N)), r = int(i % (int64_t(M) * N));
    const int m = r / N, n = r % N;
    const float* a = A + (int64_t(b) * M + m) * K;
    const float* bb = B + int64_t(b) * K * N + n;
    float acc = 0.f;
    for (int k = 0; k < K; ++k) acc = __fmaf_rn(a[k], bb[int64_t(k) * N], acc);
    C[i] = acc;
}

// 마지막 축 소프트맥스: 줄마다 워프 하나
__global__ void k_softmax(const float* __restrict__ x, float* __restrict__ y, int rows, int cols) {
    const int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, l = threadIdx.x & 31;
    if (row >= rows) return;
    const float* r = x + int64_t(row) * cols;
    float m = -INFINITY;
    for (int c = l; c < cols; c += 32) m = fmaxf(m, r[c]);
    for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    float s = 0.f;
    for (int c = l; c < cols; c += 32) s += expf(r[c] - m);
    for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    float* q = y + int64_t(row) * cols;
    for (int c = l; c < cols; c += 32) q[c] = expf(r[c] - m) / s;
}

}  // namespace

struct PamSeg {
    cudaStream_t st = nullptr;
    float* act = nullptr;
    float* wts = nullptr;
    float* ws = nullptr;     // 합성곱 부분합(k 나누기)
    float* out = nullptr;    // 고정 호스트(장치에서 바로 씀)
    uint8_t* in = nullptr;   // 고정 호스트(장치에서 바로 읽음)
    int64_t n_act = 0, n_w = 0, n_out = 0, n_in = 0;
    std::vector<Op> ops;
    cudaGraphExec_t g = nullptr;
    std::string err;
};

namespace {

template <class T>
T* ptr(PamSeg* s, int64_t e) {
    if (e < 0) return nullptr;
    const int64_t b = e >> 40, o = e & ((int64_t(1) << 40) - 1);
    switch (b) {
        case 0: return reinterpret_cast<T*>(s->act + o);
        case 1: return reinterpret_cast<T*>(s->wts + o);
        case 2: return reinterpret_cast<T*>(s->out + o);
        default: return reinterpret_cast<T*>(s->in + o);
    }
}

// check 이면 연산마다 기다려 오류 난 연산 번호를 남긴다(시작할 때 한 번)
bool enqueue(PamSeg* s, cudaStream_t st, bool check = false) {
    for (size_t i = 0; i < s->ops.size(); ++i) {
        const Op& o = s->ops[i];
        if (check && (cudaStreamSynchronize(st) != cudaSuccess || cudaGetLastError() != cudaSuccess)) {
            s->err = std::string(cudaGetErrorString(cudaGetLastError())) + " (연산 " + std::to_string(int(i) - 1) + ")";
            return false;
        }
        const int* a = o.a;
        const float* x = ptr<float>(s, o.p[0]);
        switch (o.kind) {
            case kPrep: k_prep<<<nb(int64_t(a[2]) * a[3]), kT, 0, st>>>(ptr<uint8_t>(s, o.p[0]), ptr<float>(s, o.p[1]), a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7]); break;
            case kConv: conv(x, ptr<float>(s, o.p[1]), ptr<float>(s, o.p[2]), ptr<float>(s, o.p[3]), ptr<float>(s, o.p[4]), a, s->ws, st); break;
            case kDw:
                k_dw<<<nb(int64_t(a[3]) * a[4] * a[5]), kT, 0, st>>>(x, ptr<float>(s, o.p[1]), ptr<float>(s, o.p[2]), ptr<float>(s, o.p[3]), ptr<float>(s, o.p[4]), a[0], a[1], a[2], a[4], a[5], a[6], a[7], a[8], a[10]);
                break;
            case kConvT:
                k_convt2<<<nb(int64_t(a[3]) * a[1] * a[2] * 4), kT, 0, st>>>(x, ptr<float>(s, o.p[1]), ptr<float>(s, o.p[2]), ptr<float>(s, o.p[3]), a[0], a[1], a[2], a[3], a[10]);
                break;
            case kMaxPool: k_maxpool<<<nb(int64_t(a[0]) * a[1] * a[2]), kT, 0, st>>>(x, ptr<float>(s, o.p[1]), a[0], a[1], a[2], a[3], a[4]); break;
            case kResize: k_resize<<<nb(int64_t(a[0]) * a[1] * a[2] * a[3] * a[3]), kT, 0, st>>>(x, ptr<float>(s, o.p[1]), a[0], a[1], a[2], a[3]); break;
            case kBin: {
                const int64_t n = int64_t(a[0]) * a[1], nbv = int64_t(a[2]) * a[3];
                k_bin<<<nb(n), kT, 0, st>>>(x, ptr<float>(s, o.p[1]), ptr<float>(s, o.p[2]), n, nbv, a[4]);
                break;
            }
            case kSigmoid: k_sigmoid<<<nb(int64_t(a[0]) * a[1]), kT, 0, st>>>(x, ptr<float>(s, o.p[1]), int64_t(a[0]) * a[1]); break;
            case kCopy: {
                Copy4 c;
                for (int k = 0; k < 4; ++k) {
                    c.d[k] = a[k];
                    c.s[k] = a[4 + k];
                    c.t[k] = a[8 + k];
                }
                k_copy<<<nb(int64_t(a[0]) * a[1] * a[2] * a[3]), kT, 0, st>>>(x, ptr<float>(s, o.p[1]), c);
                break;
            }
            case kMatMul: k_matmul<<<nb(int64_t(a[0]) * a[1] * a[3]), kT, 0, st>>>(x, ptr<float>(s, o.p[1]), ptr<float>(s, o.p[2]), a[0], a[1], a[2], a[3]); break;
            case kSoftmax: k_softmax<<<(a[0] + 7) / 8, kT, 0, st>>>(x, ptr<float>(s, o.p[1]), a[0], a[1]); break;
        }
    }
    return true;
}

}  // namespace

extern "C" {

// 판 크기(원소 수)로 만든다. 실패하면 null
PamSeg* pam_seg_create(int64_t n_act, int64_t n_w, int64_t n_out, int64_t n_in) {
    auto* s = new PamSeg;
    s->n_act = n_act, s->n_w = n_w, s->n_out = n_out, s->n_in = n_in;
    if (cudaStreamCreateWithFlags(&s->st, cudaStreamNonBlocking) != cudaSuccess || cudaMalloc(&s->act, size_t(n_act) * 4) != cudaSuccess ||
        cudaMalloc(&s->wts, size_t(n_w) * 4) != cudaSuccess || cudaHostAlloc(&s->out, size_t(n_out) * 4, cudaHostAllocMapped) != cudaSuccess ||
        cudaHostAlloc(&s->in, size_t(n_in), cudaHostAllocMapped) != cudaSuccess) {
        cudaGetLastError();
        if (s->st) cudaStreamDestroy(s->st);
        if (s->act) cudaFree(s->act);
        if (s->wts) cudaFree(s->wts);
        if (s->out) cudaFreeHost(s->out);
        delete s;
        return nullptr;
    }
    return s;
}

// 가중치 판 전체(원소 n_w 개)를 올린다
int pam_seg_weights(PamSeg* s, const float* w) { return cudaMemcpy(s->wts, w, size_t(s->n_w) * 4, cudaMemcpyHostToDevice) == cudaSuccess ? 0 : -1; }

// 연산 목록을 받고 한 번 그대로 돌린 뒤 그래프로 잡는다
int pam_seg_ready(PamSeg* s, const void* ops, int n) {
    s->ops.assign(static_cast<const Op*>(ops), static_cast<const Op*>(ops) + n);
    int dev = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&g_sms, cudaDevAttrMultiProcessorCount, dev);
    int64_t nws = 0;
    for (const Op& o : s->ops)
        if (o.kind == kConv) nws = std::max(nws, conv(nullptr, nullptr, nullptr, nullptr, nullptr, o.a, nullptr, nullptr));
    if (nws && cudaMalloc(&s->ws, size_t(nws) * 4) != cudaSuccess) {
        s->err = "cudaMalloc 부분합";
        return -1;
    }
    if (!enqueue(s, s->st, true)) return -1;
    if (cudaStreamSynchronize(s->st) != cudaSuccess) {
        s->err = std::string(cudaGetErrorString(cudaGetLastError())) + " (마지막 연산)";
        return -1;
    }
    cudaGraph_t g;
    cudaStreamBeginCapture(s->st, cudaStreamCaptureModeThreadLocal);
    enqueue(s, s->st);
    if (cudaStreamEndCapture(s->st, &g) != cudaSuccess || cudaGraphInstantiate(&s->g, g, 0) != cudaSuccess) {
        s->err = cudaGetErrorString(cudaGetLastError());
        return -1;
    }
    cudaGraphDestroy(g);
    return 0;
}

uint8_t* pam_seg_in(PamSeg* s) { return s->in; }
const float* pam_seg_out(PamSeg* s) { return s->out; }

// 한 장: 입력(pam_seg_in 에 써 둔 것) → 출력(pam_seg_out), 끝날 때까지 기다림
int pam_seg_run(PamSeg* s) {
    if (cudaGraphLaunch(s->g, s->st) != cudaSuccess || cudaStreamSynchronize(s->st) != cudaSuccess) {
        s->err = cudaGetErrorString(cudaGetLastError());
        return -1;
    }
    return 0;
}

const char* pam_seg_error(PamSeg* s) { return s->err.c_str(); }

void pam_seg_destroy(PamSeg* s) {
    if (!s) return;
    cudaStreamSynchronize(s->st);
    if (s->g) cudaGraphExecDestroy(s->g);
    cudaFree(s->act);
    cudaFree(s->wts);
    cudaFree(s->ws);
    cudaFreeHost(s->out);
    cudaFreeHost(s->in);
    cudaStreamDestroy(s->st);
    delete s;
}

}  // extern "C"
