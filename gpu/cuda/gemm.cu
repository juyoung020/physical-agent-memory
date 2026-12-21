// 텐서 코어 GEMM · 3×3 conv(암묵 GEMM). 블록 타일 BM × BN × 32, 8 워프, cp.async 4 단 파이프라인, ldmatrix + mma.sync.
#include "gemm.cuh"

namespace pam {
namespace {

constexpr int BK = 32, LDS = BK + 8, STAGES = 4, NT = 256;

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return uint32_t(__cvta_generic_to_shared(p)); }
__device__ __forceinline__ void cp_async16(void* s, const void* g, bool pred) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(smem_u32(s)), "l"(g), "r"(pred ? 16 : 0));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
__device__ __forceinline__ void cp_wait() {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
}
__device__ __forceinline__ void ldm_x4(uint32_t* r, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(smem_u32(p)));
}
__device__ __forceinline__ void mma16816(float* c, const uint32_t* a, const uint32_t* b) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
// f16 누적 mma(GeForce 텐서 코어에서 f32 누적의 두 배 속도): c 두 칸 = half2 (행 g 의 두 열, 행 g + 8 의 두 열)
__device__ __forceinline__ void mma16816h(uint32_t* c, const uint32_t* a, const uint32_t* b) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
                 : "+r"(c[0]), "+r"(c[1])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
__device__ __forceinline__ float gelu(float x) { return 0.5f * x * (1.f + erff(x * 0.70710678118654752f)); }

struct LoadA {
    const half* A;
    int lda;
    int64_t M;
    int K;
    Conv3 g;
};

template <int BM, int BN, bool CONV, bool A16>
__global__ void __launch_bounds__(NT) k_gemm(LoadA la, const half* __restrict__ W, int ldw, int N, Epi e) {
    constexpr int WN = BN / 32, WM = 8 / WN;
    constexpr int WR = BM / WM;
    constexpr int MT = WR / 16;
    constexpr int AL = (BM * 4) / NT;
    constexpr int BL = (BN * 4 + NT - 1) / NT;
    extern __shared__ __align__(16) unsigned char sm[];
    half* sA = reinterpret_cast<half*>(sm);
    half* sB = sA + STAGES * BM * LDS;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int wm = warp / WN, wn = warp % WN;
    const int64_t m0 = int64_t(blockIdx.y) * BM;
    const int n0 = blockIdx.x * BN;
    const int K = la.K;
    const int nk = (K + BK - 1) / BK;
    const int kc = (tid & 3) * 8;
    const half* arow[AL];
    int ay[AL], ax[AL];
    bool aok[AL];
#pragma unroll
    for (int i = 0; i < AL; ++i) {
        const int64_t m = m0 + ((tid + i * NT) >> 2);
        aok[i] = m < la.M;
        if constexpr (!CONV) {
            arow[i] = la.A + (aok[i] ? m : 0) * la.lda;
            ay[i] = ax[i] = 0;
        } else {
            const int r = int(aok[i] ? m : 0);
            ay[i] = r / la.g.W - 1;
            ax[i] = r % la.g.W - 1;
            arow[i] = la.A;
        }
    }
    const half* brow[BL];
    bool bok[BL];
#pragma unroll
    for (int i = 0; i < BL; ++i) {
        const int n = n0 + ((tid + i * NT) >> 2);
        bok[i] = n < N && tid + i * NT < BN * 4;
        brow[i] = W + int64_t(bok[i] ? n : 0) * ldw;
    }

    auto load = [&](int stage, int kt) {
        const int k = kt * BK + kc;
        const bool kok = k < K;
        half* a = sA + stage * BM * LDS;
        half* b = sB + stage * BN * LDS;
        int dy = 0, dx = 0, c = k;
        if constexpr (CONV) {
            const int kk = k / la.g.C;
            c = k - kk * la.g.C;
            dy = kk / 3, dx = kk - (kk / 3) * 3;
        }
#pragma unroll
        for (int i = 0; i < AL; ++i) {
            const int r = (tid + i * NT) >> 2;
            const half* p = la.A;
            bool ok = aok[i] && kok;
            if constexpr (!CONV) {
                p = arow[i] + k;
            } else {
                int iy = ay[i] + dy, ix = ax[i] + dx;
                if (la.g.edge) {
                    iy = min(max(iy, 0), la.g.H - 1);
                    ix = min(max(ix, 0), la.g.W - 1);
                } else {
                    ok = ok && iy >= 0 && iy < la.g.H && ix >= 0 && ix < la.g.W;
                }
                p = arow[i] + (int64_t(iy) * la.g.W + ix) * la.g.C + c;
            }
            cp_async16(a + r * LDS + kc, ok ? p : la.A, ok);
        }
#pragma unroll
        for (int i = 0; i < BL; ++i) {
            if (tid + i * NT >= BN * 4) break;
            const int r = (tid + i * NT) >> 2;
            const bool ok = bok[i] && kok;
            cp_async16(b + r * LDS + kc, ok ? brow[i] + k : W, ok);
        }
    };

    float acc[MT][4][4];
#pragma unroll
    for (int i = 0; i < MT; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int k = 0; k < 4; ++k) acc[i][j][k] = 0.f;

#pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        if (s < nk) load(s, s);
        cp_commit();
    }
    for (int kt = 0; kt < nk; ++kt) {
        cp_wait<STAGES - 2>();
        __syncthreads();
        const int nx = kt + STAGES - 1;
        if (nx < nk) load(nx % STAGES, nx);
        cp_commit();
        const half* a = sA + (kt % STAGES) * BM * LDS + (wm * WR) * LDS;
        const half* b = sB + (kt % STAGES) * BN * LDS + (wn * 32) * LDS;
        // A16: 타일 하나(k 32)는 f16 으로 누적한 뒤 f32 누적에 더함
        uint32_t ah[MT][4][2];
        if constexpr (A16) {
#pragma unroll
            for (int i = 0; i < MT; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) ah[i][j][0] = ah[i][j][1] = 0u;
        }
#pragma unroll
        for (int ks = 0; ks < BK; ks += 16) {
            uint32_t af[MT][4], bf[4][2];
#pragma unroll
            for (int i = 0; i < MT; ++i) ldm_x4(af[i], a + (i * 16 + (lane & 15)) * LDS + ks + (lane >> 4) * 8);
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                uint32_t r[4];
                ldm_x4(r, b + (j * 16 + (lane & 7) + ((lane >> 4) << 3)) * LDS + ks + ((lane >> 3) & 1) * 8);
                bf[2 * j][0] = r[0], bf[2 * j][1] = r[1], bf[2 * j + 1][0] = r[2], bf[2 * j + 1][1] = r[3];
            }
#pragma unroll
            for (int i = 0; i < MT; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    if constexpr (A16)
                        mma16816h(ah[i][j], af[i], bf[j]);
                    else
                        mma16816(acc[i][j], af[i], bf[j]);
                }
        }
        if constexpr (A16) {
#pragma unroll
            for (int i = 0; i < MT; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j)
#pragma unroll
                    for (int r = 0; r < 2; ++r) {
                        const float2 f = __half22float2(*reinterpret_cast<const half2*>(&ah[i][j][r]));
                        acc[i][j][2 * r] += f.x, acc[i][j][2 * r + 1] += f.y;
                    }
        }
    }
    cp_wait<0>();
    const int g = lane >> 2, t = lane & 3;
#pragma unroll
    for (int i = 0; i < MT; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int hr = 0; hr < 2; ++hr) {
                const int64_t m = m0 + wm * WR + i * 16 + g + hr * 8;
                if (m >= la.M) continue;
#pragma unroll
                for (int q = 0; q < 2; ++q) {
                    const int n = n0 + wn * 32 + j * 8 + t * 2 + q;
                    if (n >= N) continue;
                    float v = acc[i][j][hr * 2 + q] + (e.bias ? e.bias[n] : 0.f);
                    if (e.act == kRelu)
                        v = fmaxf(v, 0.f);
                    else if (e.act == kGelu)
                        v = gelu(v);
                    const int64_t o = m * e.ldy + n;
                    if (e.add) v += __half2float(e.add[o]);
                    if (e.gamma)
                        e.yf[o] += e.gamma[n] * v;
                    else if (e.yf)
                        e.yf[o] = v;
                    else
                        e.yh[o] = __float2half_rn(v);
                    if (e.yr) e.yr[o] = __float2half_rn(fmaxf(v, 0.f));
                }
            }
}

int g_sms = 0;
template <int BM, int BN, bool CONV, bool A16>
void launch2(const LoadA& la, const half* W, int ldw, int N, const Epi& e, cudaStream_t st) {
    static bool attr = false;
    const int smem = STAGES * (BM + BN) * LDS * int(sizeof(half));
    if (!attr) {
        cudaFuncSetAttribute(k_gemm<BM, BN, CONV, A16>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
        attr = true;
    }
    dim3 grid(cdiv(N, BN), unsigned(cdiv(la.M, BM)));
    k_gemm<BM, BN, CONV, A16><<<grid, NT, smem, st>>>(la, W, ldw, N, e);
}
template <int BM, int BN, bool CONV>
void launch(const LoadA& la, const half* W, int ldw, int N, const Epi& e, cudaStream_t st) {
    if (e.acc16)
        launch2<BM, BN, CONV, true>(la, W, ldw, N, e, st);
    else
        launch2<BM, BN, CONV, false>(la, W, ldw, N, e, st);
}
template <bool CONV>
void dispatch(const LoadA& la, const half* W, int ldw, int N, const Epi& e, cudaStream_t st) {
    if (!g_sms) {
        int dev = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&g_sms, cudaDevAttrMultiProcessorCount, dev);
    }
    if (N <= 32) return launch<128, 32, CONV>(la, W, ldw, N, e, st);
    if (N <= 64) return launch<128, 64, CONV>(la, W, ldw, N, e, st);
    const int64_t blocks128 = int64_t(cdiv(N, 128)) * cdiv(la.M, 128);
    if (blocks128 >= 2 * g_sms)
        launch<128, 128, CONV>(la, W, ldw, N, e, st);
    else
        launch<64, 128, CONV>(la, W, ldw, N, e, st);
}

}  // namespace

void gemm(const half* A, int lda, const half* W, int ldw, int64_t M, int N, int K, const Epi& e, cudaStream_t st) {
    if (M == 0 || N == 0) return;
    LoadA la{A, lda, M, K, Conv3{}};
    dispatch<false>(la, W, ldw, N, e, st);
}

void conv3x3(const Conv3& g, const half* x, const half* w, const Epi& e, cudaStream_t st) {
    LoadA la{x, 0, int64_t(g.H) * g.W, 9 * g.C, g};
    dispatch<true>(la, w, 9 * g.C, g.Co, e, st);
}

}  // namespace pam
