// pam-infer 공용 커널(FP32). 수치는 PyTorch FP32 와 같은 식(합 순서만 다름)
#include "core.cuh"
#include <cfloat>

namespace pi {
namespace {

__device__ __forceinline__ float act_f(float v, int act) {
    switch (act) {
        case kGelu: return 0.5f * v * (1.f + erff(v * 0.70710678118654752f));
        case kLeaky: return v > 0.f ? v : 0.2f * v;
        case kRelu: return v > 0.f ? v : 0.f;
        case kSigmoid: return 1.f / (1.f + expf(-v));
        default: return v;
    }
}

// ------------------------------------------------------------------ GEMM
// 블록 128 × 64 출력, k 8 씩, 스레드 256 개(16 × 16), 스레드마다 8 × 4 (행 tr + 16 i, 열 tc + 16 j: 공유 메모리 읽기 충돌 없음 · 쓰기 이어짐)
constexpr int GBM = 128, GBN = 64, GBK = 8;

__global__ void __launch_bounds__(256) k_gemm(const float* __restrict__ A, int lda, const float* __restrict__ W, int ldw,
                                              const float* __restrict__ bias, float* __restrict__ Y, int ldy, int M, int N, int K, int act,
                                              int acc) {
    __shared__ float As[GBK][GBM + 4];
    __shared__ float Ws[GBK][GBN + 4];
    const int tid = threadIdx.x, tr = tid >> 4, tc = tid & 15;
    const int m0 = blockIdx.y * GBM, n0 = blockIdx.x * GBN;
    // 읽기 자리: A 는 행 tid/2 의 k 4 개, W 는 행 tid/4 의 k 2 개
    const int ar = tid >> 1, ak = (tid & 1) * 4;
    const int wr = tid >> 2, wk = (tid & 3) * 2;
    const bool arow = m0 + ar < M, wrow = n0 + wr < N;
    const float* ap = A + (int64_t)(m0 + ar) * lda;
    const float* wp = W + (int64_t)(n0 + wr) * ldw;
    float acc_[8][4];
#pragma unroll
    for (int i = 0; i < 8; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc_[i][j] = 0.f;
    float ra[4], rw[2];
    auto load = [&](int k0) {
#pragma unroll
        for (int q = 0; q < 4; ++q) ra[q] = (arow && k0 + ak + q < K) ? ap[k0 + ak + q] : 0.f;
#pragma unroll
        for (int q = 0; q < 2; ++q) rw[q] = (wrow && k0 + wk + q < K) ? wp[k0 + wk + q] : 0.f;
    };
    load(0);
    for (int k0 = 0; k0 < K; k0 += GBK) {
#pragma unroll
        for (int q = 0; q < 4; ++q) As[ak + q][ar] = ra[q];
#pragma unroll
        for (int q = 0; q < 2; ++q) Ws[wk + q][wr] = rw[q];
        __syncthreads();
        if (k0 + GBK < K) load(k0 + GBK);  // 다음 조각을 레지스터로 미리
#pragma unroll
        for (int kk = 0; kk < GBK; ++kk) {
            float a[8], w[4];
#pragma unroll
            for (int i = 0; i < 8; ++i) a[i] = As[kk][tr + 16 * i];
#pragma unroll
            for (int j = 0; j < 4; ++j) w[j] = Ws[kk][tc + 16 * j];
#pragma unroll
            for (int i = 0; i < 8; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) acc_[i][j] = fmaf(a[i], w[j], acc_[i][j]);
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int m = m0 + tr + 16 * i;
        if (m >= M) continue;
        float* yp = Y + (int64_t)m * ldy;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int n = n0 + tc + 16 * j;
            if (n >= N) continue;
            float v = act_f(acc_[i][j] + (bias ? bias[n] : 0.f), act);
            yp[n] = acc ? yp[n] + v : v;
        }
    }
}

// ------------------------------------------------------------------ LayerNorm: 워프 하나가 한 행(C ≤ 1024)
__global__ void k_layernorm(const float* __restrict__ x, int ldx, float* __restrict__ y, int ldy, const float* __restrict__ g,
                            const float* __restrict__ b, int rows, int C, float eps) {
    const int row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (row >= rows) return;
    const float* xp = x + (int64_t)row * ldx;
    float v[32];
    float s = 0.f;
    const int n = (C + 31) / 32;
#pragma unroll
    for (int i = 0; i < 32; ++i) {
        if (i < n) {
            const int c = lane + 32 * i;
            v[i] = c < C ? xp[c] : 0.f;
            s += v[i];
        }
    }
    for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffff, s, o);
    const float mean = s / C;
    float q = 0.f;
#pragma unroll
    for (int i = 0; i < 32; ++i) {
        if (i < n) {
            const int c = lane + 32 * i;
            const float d = c < C ? v[i] - mean : 0.f;
            q += d * d;
        }
    }
    for (int o = 16; o; o >>= 1) q += __shfl_xor_sync(0xffffffff, q, o);
    const float inv = rsqrtf(q / C + eps);
    float* yp = y + (int64_t)row * ldy;
#pragma unroll
    for (int i = 0; i < 32; ++i) {
        if (i < n) {
            const int c = lane + 32 * i;
            if (c < C) yp[c] = (v[i] - mean) * inv * g[c] + b[c];
        }
    }
}

// ------------------------------------------------------------------ 어텐션(머리 차원 64)
// 블록 = 질의 64 개(스레드마다 하나) × 머리 하나 × 배치 하나. 키 32 개씩 공유 메모리에 올려 점수를 한 번에 재고(최댓값 갱신은 조각마다 한 번) 값에 더함
constexpr int AD = 64, AQ = 64, AK = 32;

__global__ void __launch_bounds__(AQ) k_attention(const float* __restrict__ Q, int ldq, const float* __restrict__ K, int ldk,
                                                 const float* __restrict__ V, int ldv, float* __restrict__ O, int ldo, int Tq, int Tk,
                                                 float scale) {
    __shared__ float Ks[AK][AD + 1];
    __shared__ float Vs[AK][AD];
    __shared__ float S[AQ][AK + 1];
    const int b = blockIdx.z, h = blockIdx.y, t = threadIdx.x;
    const int i = blockIdx.x * AQ + t;
    const bool ok = i < Tq;
    float q[AD], o[AD];
    const float* qp = Q + ((int64_t)b * Tq + (ok ? i : 0)) * ldq + h * AD;
#pragma unroll
    for (int d = 0; d < AD; ++d) {
        q[d] = ok ? qp[d] : 0.f;
        o[d] = 0.f;
    }
    float m = -FLT_MAX, l = 0.f;
    for (int j0 = 0; j0 < Tk; j0 += AK) {
        const int nk = min(AK, Tk - j0);
        __syncthreads();
        for (int e = t; e < AK * AD; e += AQ) {
            const int jj = e / AD, d = e % AD;
            const bool in = jj < nk;
            const int64_t row = (int64_t)b * Tk + j0 + (in ? jj : 0);
            Ks[jj][d] = in ? K[row * ldk + h * AD + d] : 0.f;
            Vs[jj][d] = in ? V[row * ldv + h * AD + d] : 0.f;
        }
        __syncthreads();
        float mt = m;
        for (int jj = 0; jj < nk; ++jj) {
            float s = 0.f;
#pragma unroll
            for (int d = 0; d < AD; ++d) s = fmaf(q[d], Ks[jj][d], s);
            s *= scale;
            S[t][jj] = s;
            mt = fmaxf(mt, s);
        }
        const float corr = expf(m - mt);
        l *= corr;
#pragma unroll
        for (int d = 0; d < AD; ++d) o[d] *= corr;
        for (int jj = 0; jj < nk; ++jj) {
            const float p = expf(S[t][jj] - mt);
            l += p;
#pragma unroll
            for (int d = 0; d < AD; ++d) o[d] = fmaf(p, Vs[jj][d], o[d]);
        }
        m = mt;
    }
    if (!ok) return;
    float* op = O + ((int64_t)b * Tq + i) * ldo + h * AD;
    const float il = 1.f / l;
#pragma unroll
    for (int d = 0; d < AD; ++d) op[d] = o[d] * il;
}

__global__ void k_max_tokens(const float* __restrict__ x, int ldx, float* __restrict__ y, int ldy, int T, int C) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x, b = blockIdx.y;
    if (c >= C) return;
    const float* xp = x + (int64_t)b * T * ldx + c;
    float m = -FLT_MAX;
    for (int t = 0; t < T; ++t) m = fmaxf(m, xp[(int64_t)t * ldx]);
    y[(int64_t)b * ldy + c] = m;
}

// ------------------------------------------------------------------ FPS: 블록 하나가 배치 하나, 스레드마다 점 PT 개(레지스터)
template <int PT>
__global__ void __launch_bounds__(512) k_fps(const float* __restrict__ xyz, int N, int M, int* __restrict__ idx) {
    __shared__ float cur[3];
    __shared__ float bv[16];
    __shared__ int bi[16];
    __shared__ int far_s;
    const int b = blockIdx.x, t = threadIdx.x, nt = blockDim.x;
    const float* p = xyz + (int64_t)b * N * 3;
    float px[PT], py[PT], pz[PT], dist[PT];
#pragma unroll
    for (int r = 0; r < PT; ++r) {
        const int n = t + r * nt;
        const bool in = n < N;
        px[r] = in ? p[n * 3] : 0.f;
        py[r] = in ? p[n * 3 + 1] : 0.f;
        pz[r] = in ? p[n * 3 + 2] : 0.f;
        dist[r] = in ? 1e10f : -1.f;
    }
    int far = 0;
    for (int it = 0; it < M; ++it) {
        if (t == 0) {
            idx[(int64_t)b * M + it] = far;
            cur[0] = p[far * 3];
            cur[1] = p[far * 3 + 1];
            cur[2] = p[far * 3 + 2];
        }
        __syncthreads();
        const float cx = cur[0], cy = cur[1], cz = cur[2];
        float best = -2.f;
        int bidx = 0x7fffffff;
#pragma unroll
        for (int r = 0; r < PT; ++r) {
            const int n = t + r * nt;
            if (n < N) {
                // PyTorch 와 같은 반올림: 제곱을 따로 반올림한 뒤 x, y, z 차례로 더함(FMA 로 묶지 않음)
                const float dx = px[r] - cx, dy = py[r] - cy, dz = pz[r] - cz;
                const float d = __fadd_rn(__fadd_rn(__fmul_rn(dx, dx), __fmul_rn(dy, dy)), __fmul_rn(dz, dz));
                dist[r] = fminf(dist[r], d);
                if (dist[r] > best) {  // 같은 값이면 앞 번호(n 이 커지므로 > 만)
                    best = dist[r];
                    bidx = n;
                }
            }
        }
        for (int o = 16; o; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffff, best, o);
            const int oi = __shfl_xor_sync(0xffffffff, bidx, o);
            if (ov > best || (ov == best && oi < bidx)) {
                best = ov;
                bidx = oi;
            }
        }
        if ((t & 31) == 0) {
            bv[t >> 5] = best;
            bi[t >> 5] = bidx;
        }
        __syncthreads();
        if (t < 32) {
            const int nw = nt >> 5;
            best = t < nw ? bv[t] : -3.f;
            bidx = t < nw ? bi[t] : 0x7fffffff;
            for (int o = 16; o; o >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffff, best, o);
                const int oi = __shfl_xor_sync(0xffffffff, bidx, o);
                if (ov > best || (ov == best && oi < bidx)) {
                    best = ov;
                    bidx = oi;
                }
            }
            if (t == 0) far_s = bidx;
        }
        __syncthreads();
        far = far_s;
    }
}

// ------------------------------------------------------------------ kNN: 스레드 하나가 질의 하나, 키는 256 개씩 공유 메모리로. 가장 가까운 KK 개를 정렬해 레지스터에
template <int KK>
__global__ void __launch_bounds__(128) k_knn(const float* __restrict__ q, int Nq, const float* __restrict__ k, int Nk, int* __restrict__ idx) {
    __shared__ float ks[256][4];
    const int b = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x;
    const bool ok = i < Nq;
    float qx = 0.f, qy = 0.f, qz = 0.f;
    if (ok) {
        const float* qp = q + ((int64_t)b * Nq + i) * 3;
        qx = qp[0];
        qy = qp[1];
        qz = qp[2];
    }
    const float qs = __fadd_rn(__fadd_rn(__fmul_rn(qx, qx), __fmul_rn(qy, qy)), __fmul_rn(qz, qz));
    float bd[KK];
    int bix[KK];
#pragma unroll
    for (int r = 0; r < KK; ++r) {
        bd[r] = FLT_MAX;
        bix[r] = 0;
    }
    const float* kb = k + (int64_t)b * Nk * 3;
    for (int j0 = 0; j0 < Nk; j0 += 256) {
        __syncthreads();
        for (int e = threadIdx.x; e < 256; e += blockDim.x) {
            const int j = j0 + e;
            if (j < Nk) {
                const float x = kb[j * 3], y = kb[j * 3 + 1], z = kb[j * 3 + 2];
                ks[e][0] = x;
                ks[e][1] = y;
                ks[e][2] = z;
                ks[e][3] = __fadd_rn(__fadd_rn(__fmul_rn(x, x), __fmul_rn(y, y)), __fmul_rn(z, z));
            }
        }
        __syncthreads();
        const int nj = min(256, Nk - j0);
        for (int e = 0; e < nj; ++e) {
            // cuBLAS 의 K = 3 내적(FMA 사슬)과 같은 반올림, 그 뒤 |q|² · |k|² 를 따로 더함
            const float dot = fmaf(qz, ks[e][2], fmaf(qy, ks[e][1], __fmul_rn(qx, ks[e][0])));
            const float d = __fadd_rn(__fadd_rn(-2.f * dot, qs), ks[e][3]);
            if (d < bd[KK - 1]) {
                // 정렬된 자리에 끼움(펼친 고리: 레지스터에 남게)
                float cd = d;
                int ci = j0 + e;
#pragma unroll
                for (int r = 0; r < KK; ++r) {
                    if (cd < bd[r]) {
                        const float td = bd[r];
                        const int ti = bix[r];
                        bd[r] = cd;
                        bix[r] = ci;
                        cd = td;
                        ci = ti;
                    }
                }
            }
        }
    }
    if (!ok) return;
    int* op = idx + ((int64_t)b * Nq + i) * KK;
#pragma unroll
    for (int r = 0; r < KK; ++r) op[r] = bix[r];
}

__global__ void k_gather(const float* __restrict__ x, int ldx, int N, const int* __restrict__ idx, int M, float* __restrict__ y, int ldy, int C) {
    const int row = blockIdx.x, b = blockIdx.y;
    const int src = idx[(int64_t)b * M + row];
    const float* xp = x + ((int64_t)b * N + src) * ldx;
    float* yp = y + ((int64_t)b * M + row) * ldy;
    for (int c = threadIdx.x; c < C; c += blockDim.x) yp[c] = xp[c];
}

__global__ void k_graph_max(const float* __restrict__ P, int ldp, int Nk, const float* __restrict__ Q, int ldq, const int* __restrict__ idx,
                            int Nq, int K, float* __restrict__ out, int ldo, int C) {
    const int i = blockIdx.x, b = blockIdx.y;
    const int* ip = idx + ((int64_t)b * Nq + i) * K;
    const float* qp = Q + ((int64_t)b * Nq + i) * ldq;
    float* op = out + ((int64_t)b * Nq + i) * ldo;
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        float m = -FLT_MAX;
        for (int r = 0; r < K; ++r) m = fmaxf(m, P[((int64_t)b * Nk + ip[r]) * ldp + c]);
        const float v = m + qp[c];
        op[c] = v > 0.f ? v : 0.2f * v;
    }
}

// DGCNN 1 단계: 질의 i · 채널 c 마다 이웃 값의 최댓값 · 최솟값과 그룹 합 · 제곱합(double, 블록에서 모아 원자 더하기)
__global__ void k_graph_gn_stats(const float* __restrict__ P, int Nk, const float* __restrict__ Q, const int* __restrict__ idx, int Nq, int K, int C,
                                 int G, double* __restrict__ stats, float* __restrict__ work) {
    extern __shared__ double red[];  // [블록 스레드][2]
    const int b = blockIdx.y, c = threadIdx.x % C, sub = threadIdx.x / C, nsub = blockDim.x / C;
    double s = 0.0, s2 = 0.0;
    const int qpb = 8;  // 블록마다 질의 8 × nsub
    const int i0 = blockIdx.x * qpb * nsub;
    for (int r = 0; r < qpb; ++r) {
        const int i = i0 + sub * qpb + r;
        if (i >= Nq) break;
        const int* ip = idx + ((int64_t)b * Nq + i) * K;
        const float qv = Q[((int64_t)b * Nq + i) * C + c];
        float mx = -FLT_MAX, mn = FLT_MAX;
        for (int kk = 0; kk < K; ++kk) {
            const float v = P[((int64_t)b * Nk + ip[kk]) * C + c] + qv;
            mx = fmaxf(mx, v);
            mn = fminf(mn, v);
            s += v;
            s2 += (double)v * v;
        }
        float* wp = work + (((int64_t)b * Nq + i) * C + c) * 2;
        wp[0] = mx;
        wp[1] = mn;
    }
    // 그룹(채널 C/G 개)마다 블록 합
    red[threadIdx.x * 2] = s;
    red[threadIdx.x * 2 + 1] = s2;
    __syncthreads();
    if (threadIdx.x < G) {
        const int g = threadIdx.x, cg = C / G;
        double a = 0.0, a2 = 0.0;
        for (int t = 0; t < (int)blockDim.x; ++t) {
            if ((t % C) / cg == g) {
                a += red[t * 2];
                a2 += red[t * 2 + 1];
            }
        }
        atomicAdd(&stats[(b * G + g) * 2], a);
        atomicAdd(&stats[(b * G + g) * 2 + 1], a2);
    }
}

__global__ void k_graph_gn_apply(const float* __restrict__ work, int Nq, int K, int C, int G, const float* __restrict__ gamma,
                                 const float* __restrict__ beta, float eps, const double* __restrict__ stats, float* __restrict__ out) {
    const int64_t e = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int b = blockIdx.y;
    if (e >= (int64_t)Nq * C) return;
    const int c = int(e % C), g = c / (C / G);
    const double n = (double)Nq * K * (C / G);
    const double mean = stats[(b * G + g) * 2] / n;
    const double var = stats[(b * G + g) * 2 + 1] / n - mean * mean;
    const float inv = (float)(1.0 / sqrt(var + (double)eps));
    const float a = inv * gamma[c];
    const float bb = beta[c] - (float)mean * a;
    const float* wp = work + ((int64_t)b * Nq * C + e) * 2;
    const float v = a * (a >= 0.f ? wp[0] : wp[1]) + bb;
    out[(int64_t)b * Nq * C + e] = v > 0.f ? v : 0.2f * v;
}

}  // namespace

void gemm(const float* A, int lda, const float* W, int ldw, const float* bias, float* Y, int ldy, int M, int N, int K, Act act, bool acc,
          cudaStream_t st) {
    dim3 g((N + GBN - 1) / GBN, (M + GBM - 1) / GBM);
    k_gemm<<<g, 256, 0, st>>>(A, lda, W, ldw, bias, Y, ldy, M, N, K, int(act), int(acc));
}

void layernorm(const float* x, int ldx, float* y, int ldy, const float* g, const float* b, int rows, int C, float eps, cudaStream_t st) {
    k_layernorm<<<(rows + 7) / 8, 256, 0, st>>>(x, ldx, y, ldy, g, b, rows, C, eps);
}

void attention(const float* Q, int ldq, const float* K, int ldk, const float* V, int ldv, float* O, int ldo, int B, int Tq, int Tk, int H,
               float scale, cudaStream_t st) {
    dim3 g((Tq + AQ - 1) / AQ, H, B);
    k_attention<<<g, AQ, 0, st>>>(Q, ldq, K, ldk, V, ldv, O, ldo, Tq, Tk, scale);
}

void max_tokens(const float* x, int ldx, float* y, int ldy, int B, int T, int C, cudaStream_t st) {
    dim3 g((C + 127) / 128, B);
    k_max_tokens<<<g, 128, 0, st>>>(x, ldx, y, ldy, T, C);
}

void fps(const float* xyz, int N, int M, int B, int* idx, cudaStream_t st) {
    if (N <= 512)
        k_fps<1><<<B, 512, 0, st>>>(xyz, N, M, idx);
    else if (N <= 1024)
        k_fps<2><<<B, 512, 0, st>>>(xyz, N, M, idx);
    else if (N <= 2048)
        k_fps<4><<<B, 512, 0, st>>>(xyz, N, M, idx);
    else
        k_fps<8><<<B, 512, 0, st>>>(xyz, N, M, idx);
}

void knn(const float* q, int Nq, const float* k, int Nk, int K, int B, int* idx, cudaStream_t st) {
    dim3 g((Nq + 127) / 128, B);
    if (K == 8)
        k_knn<8><<<g, 128, 0, st>>>(q, Nq, k, Nk, idx);
    else
        k_knn<16><<<g, 128, 0, st>>>(q, Nq, k, Nk, idx);
}

void gather(const float* x, int ldx, int N, const int* idx, int M, float* y, int ldy, int C, int B, cudaStream_t st) {
    dim3 g(M, B);
    k_gather<<<g, C < 128 ? 32 : 128, 0, st>>>(x, ldx, N, idx, M, y, ldy, C);
}

void graph_max(const float* P, int ldp, int Nk, const float* Q, int ldq, const int* idx, int Nq, int K, float* out, int ldo, int C, int B,
               cudaStream_t st) {
    dim3 g(Nq, B);
    k_graph_max<<<g, 128, 0, st>>>(P, ldp, Nk, Q, ldq, idx, Nq, K, out, ldo, C);
}

void graph_gn(const float* P, int Nk, const float* Q, const int* idx, int Nq, int K, int C, int G, const float* gamma, const float* beta,
              float eps, float* out, int B, double* stats, float* work, cudaStream_t st) {
    cudaMemsetAsync(stats, 0, sizeof(double) * 2 * G * B, st);
    const int nsub = 256 / C;  // C ∈ {32, 64, 128}
    const int threads = nsub * C;
    dim3 g((Nq + 8 * nsub - 1) / (8 * nsub), B);
    k_graph_gn_stats<<<g, threads, threads * 2 * sizeof(double), st>>>(P, Nk, Q, idx, Nq, K, C, G, stats, work);
    dim3 g2(int(((int64_t)Nq * C + 255) / 256), B);
    k_graph_gn_apply<<<g2, 256, 0, st>>>(work, Nq, K, C, G, gamma, beta, eps, stats, out);
}

}  // namespace pi
