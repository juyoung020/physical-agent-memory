// AdaPoinTr(PCN, cfgs/PCN_models/AdaPoinTr.yaml) 추론: 부분 점 2,048 개 → 완성 점 16,384 개. FP32 가중치 · 연산(PyTorch 출력과 맞춤).
// 구조: DGCNN 묶기(2048 → 512 → 256 중심) → 인코더 6 층(0 층만 그래프 어텐션 덧붙임) → 전역 특징 → 거친 점 512 + 입력 FPS 256 중
// 순위 상위 512 질의 → 디코더 8 층(0 층 자기 · 교차 그래프) → 질의마다 점 32 개.
// 이웃 최댓값 층(그래프 어텐션 · DGCNN)은 W·[v_j − q; q] = W₁ v_j + (W₂ − W₁) q 로 나눠 GEMM 두 번 + 이웃 최댓값으로 돈다(활성 함수가 단조라 같은 값).
// 버퍼는 최대 배치로 한 번 잡고, 배치 크기마다 CUDA 그래프 하나를 잡아 다시 쓴다.
#include "../core/core.cuh"
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <memory>
#include <string>
#include <vector>

using namespace pi;

namespace {

constexpr int NIN = 2048, N1 = 512, N2 = 256, NQ = 512, NC = 768, NOUT = 16384, STEP = 32;
constexpr int D = 384, H = 6, HID = 768, GF = 1024, KG = 16, KT = 8;

thread_local std::string g_err;

#define CK(x)                                                                                    \
    do {                                                                                         \
        cudaError_t e_ = (x);                                                                    \
        if (e_ != cudaSuccess) {                                                                 \
            g_err = std::string(#x) + ": " + cudaGetErrorString(e_);                             \
            return false;                                                                        \
        }                                                                                        \
    } while (0)

__global__ void k_concat_bcast(const float* __restrict__ g, int Cg, const float* __restrict__ x, int ldx, int Cx, const float* __restrict__ c3,
                               int Cc, int T, float* __restrict__ y) {
    // y[b·T + t] = [g[b] (Cg), x[b·T + t] (Cx), c3[b·T + t] (Cc)]
    const int row = blockIdx.x, b = row / T;
    const int ld = Cg + Cx + Cc;
    float* yp = y + (int64_t)row * ld;
    for (int c = threadIdx.x; c < ld; c += blockDim.x) {
        float v;
        if (c < Cg)
            v = g[(int64_t)b * Cg + c];
        else if (c < Cg + Cx)
            v = x[(int64_t)row * ldx + c - Cg];
        else
            v = c3[(int64_t)row * Cc + c - Cg - Cx];
        yp[c] = v;
    }
}

// 순위: 768 점수(내림차순, 같으면 앞 번호)로 위 512 개를 골라 거친 점을 모음(배치마다 블록 하나, 1024 칸 바이토닉 정렬)
__global__ void __launch_bounds__(512) k_rank(const float* __restrict__ score, const float* __restrict__ coarse, float* __restrict__ sel) {
    __shared__ float v[1024];
    __shared__ int ix[1024];
    const int b = blockIdx.x, t = threadIdx.x;
    for (int e = t; e < 1024; e += 512) {
        v[e] = e < NC ? score[(int64_t)b * NC + e] : -INFINITY;
        ix[e] = e;
    }
    __syncthreads();
    // 앞이 "더 큰" 순서: (값 큼) 또는 (같으면 번호 작음)
    for (int k = 2; k <= 1024; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int e = t; e < 1024; e += 512) {
                const int p = e ^ j;
                if (p > e) {
                    const bool up = (e & k) == 0;
                    const bool e_first = v[e] > v[p] || (v[e] == v[p] && ix[e] < ix[p]);
                    if (up != e_first) {
                        const float tv = v[e];
                        v[e] = v[p];
                        v[p] = tv;
                        const int ti = ix[e];
                        ix[e] = ix[p];
                        ix[p] = ti;
                    }
                }
            }
            __syncthreads();
        }
    }
    for (int e = t; e < NQ; e += 512) {
        const float* s = coarse + ((int64_t)b * NC + ix[e]) * 3;
        float* d = sel + ((int64_t)b * NQ + e) * 3;
        d[0] = s[0];
        d[1] = s[1];
        d[2] = s[2];
    }
}

// 확인용: 정해 준 순위(idx [B][512])로 거친 점을 모음(PyTorch 와 같은 질의로 뒤 단계를 견줄 때)
__global__ void k_rank_given(const int* __restrict__ idx, const float* __restrict__ coarse, float* __restrict__ sel, int B) {
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= B * NQ) return;
    const int b = e / NQ;
    const float* s = coarse + ((int64_t)b * NC + idx[e]) * 3;
    sel[e * 3] = s[0];
    sel[e * 3 + 1] = s[1];
    sel[e * 3 + 2] = s[2];
}

// 출력: out[b, q·32 + s] = rel[b·512 + q][s·3 ..] + coarse[b·512 + q]
__global__ void k_rebuild(const float* __restrict__ rel, const float* __restrict__ coarse, float* __restrict__ out, int B) {
    const int64_t e = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= (int64_t)B * NOUT * 3) return;
    const int d = int(e % 3);
    const int64_t p = e / 3;  // b·16384 + q·32 + s
    const int64_t q = p / STEP;
    out[e] = rel[e] + coarse[q * 3 + d];
}

// 두 줄 사이 점 이어 붙이기: dst[b·Nd + off + i] = src[b·Ns + i] (점 3 개 값)
__global__ void k_copy_pts(const float* __restrict__ src, int Ns, float* __restrict__ dst, int Nd, int off, int B) {
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= B * Ns * 3) return;
    const int b = e / (Ns * 3), r = e % (Ns * 3);
    dst[((int64_t)b * Nd + off) * 3 + r] = src[e];
}

struct Graph {  // 그래프 어텐션(이웃 최댓값): W₁ [D][D], W₂₁ = W₂ − W₁ [D][D], b
    const float *w1, *w21, *b;
};

}  // namespace

struct PiAda {
    int maxb = 0;
    cudaStream_t st = nullptr;
    std::map<std::string, std::vector<float>> host;  // 올리기 전 가중치(준비 때 파생 가중치를 만들고 비움)
    std::map<std::string, float*> dev;
    std::vector<void*> allocs;
    std::map<int, cudaGraphExec_t> graphs;
    // 입출력(장치)
    float *x = nullptr, *y = nullptr;
    // 작업 칸
    float *f0, *P, *Q, *gwork, *f1, *f1q, *f2, *f3, *f3q, *f4, *coor1, *coor2, *xe, *ne, *qkv, *cat, *hid, *gP, *gQ, *h1, *h2, *gf, *chid, *coarse,
        *score, *rh, *csel, *qcat, *q, *nq, *nv, *kv, *qq, *gf2, *r, *g, *patch, *rel;
    int* given = nullptr;  // 확인용 강제 순위(장치, 없으면 점수로)
    int *fidx1, *fidx2, *fidx3, *kidx1, *kidx2, *kidx3, *kidx4, *eidx, *sidx, *cidx;
    double* stats;
    std::string err;

    float* W(const std::string& n) {
        auto it = dev.find(n);
        if (it == dev.end()) {
            fprintf(stderr, "AdaPoinTr: 가중치 없음 %s\n", n.c_str());
            return nullptr;
        }
        return it->second;
    }
    template <class T>
    T* alloc(size_t n) {
        void* p = nullptr;
        if (cudaMalloc(&p, n * sizeof(T)) != cudaSuccess) return nullptr;
        allocs.push_back(p);
        return (T*)p;
    }
    float* up(const std::string& n, const std::vector<float>& v) {
        float* p = alloc<float>(v.size());
        if (p) cudaMemcpy(p, v.data(), v.size() * sizeof(float), cudaMemcpyHostToDevice);
        dev[n] = p;
        return p;
    }
    // 이웃 최댓값 층의 [Co][2C] 가중치를 W₁ · W₂ − W₁ 로 나눠 올림
    void split(const std::string& n, int Co, int C) {
        const auto& w = host[n];
        std::vector<float> w1(Co * C), w21(Co * C);
        for (int o = 0; o < Co; ++o)
            for (int c = 0; c < C; ++c) {
                w1[o * C + c] = w[o * 2 * C + c];
                w21[o * C + c] = w[o * 2 * C + C + c] - w[o * 2 * C + c];
            }
        up(n + ".w1", w1);
        up(n + ".w21", w21);
    }
    Graph graph(const std::string& p) { return Graph{W(p + ".knn_map.0.weight.w1"), W(p + ".knn_map.0.weight.w21"), W(p + ".knn_map.0.bias")}; }
};

namespace {

bool prepare(PiAda* m) {
    auto& h = m->host;
    for (auto& [n, v] : h) m->up(n, v);
    // 파생 가중치
    m->split("base_model.grouper.layer1.0.weight", 32, 8);
    m->split("base_model.grouper.layer2.0.weight", 64, 32);
    m->split("base_model.grouper.layer3.0.weight", 64, 64);
    m->split("base_model.grouper.layer4.0.weight", 128, 64);
    m->split("base_model.encoder.blocks.blocks.0.local_attn.knn_map.0.weight", D, D);
    m->split("base_model.decoder.blocks.blocks.0.local_self_attn.knn_map.0.weight", D, D);
    m->split("base_model.decoder.blocks.blocks.0.local_cross_attn.knn_map.0.weight", D, D);
    {  // increase_dim: Conv1d + BatchNorm(eps 1e-5) 를 하나로
        const auto &w = h["increase_dim.0.weight"], &b = h["increase_dim.0.bias"], &g = h["increase_dim.1.weight"], &be = h["increase_dim.1.bias"],
                   &mu = h["increase_dim.1.running_mean"], &var = h["increase_dim.1.running_var"];
        std::vector<float> wf(w.size()), bf(GF);
        for (int o = 0; o < GF; ++o) {
            const double s = g[o] / std::sqrt((double)var[o] + 1e-5);
            for (int c = 0; c < D; ++c) wf[o * D + c] = float(w[o * D + c] * s);
            bf[o] = float((b[o] - mu[o]) * s + be[o]);
        }
        m->up("increase_dim.fold.w", wf);
        m->up("increase_dim.fold.b", bf);
    }
    h.clear();
    const int B = m->maxb;
    auto F = [&](size_t n) { return m->alloc<float>(n * B); };
    auto I = [&](size_t n) { return m->alloc<int>(n * B); };
    m->x = F(NIN * 3);
    m->y = F(NOUT * 3);
    m->f0 = F(NIN * 8);
    m->P = F(NIN * 128);
    m->Q = F(NIN * 128);
    m->gwork = F(NIN * 32 * 2);
    m->f1 = F(NIN * 32);
    m->f1q = F(N1 * 32);
    m->f2 = F(N1 * 64);
    m->f3 = F(N1 * 64);
    m->f3q = F(N2 * 64);
    m->f4 = F(N2 * 128);
    m->coor1 = F(N1 * 3);
    m->coor2 = F(N2 * 3);
    m->xe = F(N2 * D);
    m->ne = F(NQ * D);
    m->qkv = F(NQ * 3 * D);
    m->cat = F(NQ * 2 * D);
    m->hid = F(NQ * GF);
    m->gP = F(NQ * D);
    m->gQ = F(NQ * D);
    m->h1 = F(NQ * GF);
    m->h2 = F(NQ * GF);
    m->gf = F(GF);
    m->chid = F(GF);
    m->coarse = F(NC * 3);
    m->score = F(NC);
    m->rh = F(NC * 256 * 2);
    m->csel = F(NQ * 3);
    m->qcat = F(NQ * (GF + D + 3));
    m->q = F(NQ * D);
    m->nq = F(NQ * D);
    m->qq = F(NQ * D);
    m->nv = F(N2 * D);
    m->kv = F(N2 * 2 * D);
    m->gf2 = F(GF);
    m->r = F(NQ * D);
    m->g = F(D);
    m->patch = F(NQ * 2 * D);
    m->rel = F(NOUT * 3);
    m->fidx1 = I(N1);
    m->fidx2 = I(N2);
    m->fidx3 = I(N2);
    m->kidx1 = I(NIN * KG);
    m->kidx2 = I(N1 * KG);
    m->kidx3 = I(N1 * KG);
    m->kidx4 = I(N2 * KG);
    m->eidx = I(N2 * KT);
    m->sidx = I(NQ * KT);
    m->cidx = I(NQ * KT);
    m->stats = m->alloc<double>(2 * 4 * B);
    for (void* p : m->allocs)
        if (!p) {
            m->err = "cudaMalloc 실패";
            return false;
        }
    return m->W("base_model.grouper.layer1.0.weight.w1") != nullptr;
}

void lin(PiAda* m, const float* A, int lda, const std::string& n, float* Y, int ldy, int M, int N, int K, Act act, bool acc = false) {
    gemm(A, lda, m->W(n + ".weight"), K, m->W(n + ".bias"), Y, ldy, M, N, K, act, acc, m->st);
}

// DGCNN 층: 질의 fq [B·Nq][C], 키 fk [B·Nk][C], idx [B·Nq][16] → out [B·Nq][Co]
void dgcnn(PiAda* m, int B, const std::string& layer, const float* fk, int Nk, const float* fq, int Nq, const int* idx, int C, int Co, float* out) {
    const std::string w = "base_model.grouper." + layer;
    gemm(fk, C, m->W(w + ".0.weight.w1"), C, nullptr, m->P, Co, B * Nk, Co, C, kNone, false, m->st);
    gemm(fq, C, m->W(w + ".0.weight.w21"), C, nullptr, m->Q, Co, B * Nq, Co, C, kNone, false, m->st);
    graph_gn(m->P, Nk, m->Q, idx, Nq, KG, Co, 4, m->W(w + ".1.weight"), m->W(w + ".1.bias"), 1e-5f, out, B, m->stats, m->gwork, m->st);
}

// 그래프 어텐션: 질의 nq [B·Nq][D], 값 nk [B·Nk][D], idx [B·Nq][8] → out(ld)
void gattn(PiAda* m, int B, Graph gr, const float* nk, int Nk, const float* nq, int Nq, const int* idx, float* out, int ldo) {
    gemm(nk, D, gr.w1, D, nullptr, m->gP, D, B * Nk, D, D, kNone, false, m->st);
    gemm(nq, D, gr.w21, D, gr.b, m->gQ, D, B * Nq, D, D, kNone, false, m->st);
    graph_max(m->gP, D, Nk, m->gQ, D, idx, Nq, KT, out, ldo, D, B, m->st);
}

void mlp_res(PiAda* m, int B, int T, float* x, const std::string& p) {
    layernorm(x, D, m->ne, D, m->W(p + ".norm2.weight"), m->W(p + ".norm2.bias"), B * T, D, 1e-6f, m->st);
    lin(m, m->ne, D, p + ".mlp.fc1", m->hid, HID, B * T, HID, D, kGelu);
    lin(m, m->hid, HID, p + ".mlp.fc2", x, D, B * T, D, HID, kNone, true);
}

// 자기 어텐션(+그래프): x += merge([attn(n), graph(n)]) 또는 x += attn(n)
void self_block(PiAda* m, int B, int T, float* x, const std::string& p, const char* attn, const char* norm, const char* local, const char* merge,
                const int* idx) {
    const float scale = 1.f / 8.f;  // 64^-0.5
    layernorm(x, D, m->ne, D, m->W(p + "." + norm + ".weight"), m->W(p + "." + norm + ".bias"), B * T, D, 1e-6f, m->st);
    lin(m, m->ne, D, p + "." + attn + ".qkv", m->qkv, 3 * D, B * T, 3 * D, D, kNone);
    if (local) {
        attention(m->qkv, 3 * D, m->qkv + D, 3 * D, m->qkv + 2 * D, 3 * D, m->qq, D, B, T, T, H, scale, m->st);
        lin(m, m->qq, D, p + "." + attn + ".proj", m->cat, 2 * D, B * T, D, D, kNone);
        gattn(m, B, m->graph(p + "." + local), m->ne, T, m->ne, T, idx, m->cat + D, 2 * D);
        lin(m, m->cat, 2 * D, p + "." + merge, x, D, B * T, D, 2 * D, kNone, true);
    } else {
        attention(m->qkv, 3 * D, m->qkv + D, 3 * D, m->qkv + 2 * D, 3 * D, m->qq, D, B, T, T, H, scale, m->st);
        lin(m, m->qq, D, p + "." + attn + ".proj", x, D, B * T, D, D, kNone, true);
    }
}

void forward(PiAda* m, int B) {
    cudaStream_t st = m->st;
    // ---- DGCNN 묶기
    gemm(m->x, 3, m->W("base_model.grouper.input_trans.weight"), 3, m->W("base_model.grouper.input_trans.bias"), m->f0, 8, B * NIN, 8, 3, kNone,
         false, st);
    knn(m->x, NIN, m->x, NIN, KG, B, m->kidx1, st);
    dgcnn(m, B, "layer1", m->f0, NIN, m->f0, NIN, m->kidx1, 8, 32, m->f1);
    fps(m->x, NIN, N1, B, m->fidx1, st);
    gather(m->x, 3, NIN, m->fidx1, N1, m->coor1, 3, 3, B, st);
    gather(m->f1, 32, NIN, m->fidx1, N1, m->f1q, 32, 32, B, st);
    knn(m->coor1, N1, m->x, NIN, KG, B, m->kidx2, st);
    dgcnn(m, B, "layer2", m->f1, NIN, m->f1q, N1, m->kidx2, 32, 64, m->f2);
    knn(m->coor1, N1, m->coor1, N1, KG, B, m->kidx3, st);
    dgcnn(m, B, "layer3", m->f2, N1, m->f2, N1, m->kidx3, 64, 64, m->f3);
    fps(m->coor1, N1, N2, B, m->fidx2, st);
    gather(m->coor1, 3, N1, m->fidx2, N2, m->coor2, 3, 3, B, st);
    gather(m->f3, 64, N1, m->fidx2, N2, m->f3q, 64, 64, B, st);
    knn(m->coor2, N2, m->coor1, N1, KG, B, m->kidx4, st);
    dgcnn(m, B, "layer4", m->f3, N1, m->f3q, N2, m->kidx4, 64, 128, m->f4);
    // ---- 위치 임베딩 + 입력 투영
    lin(m, m->coor2, 3, "base_model.pos_embed.0", m->hid, 128, B * N2, 128, 3, kGelu);
    lin(m, m->hid, 128, "base_model.pos_embed.2", m->xe, D, B * N2, D, 128, kNone);
    lin(m, m->f4, 128, "base_model.input_proj.0", m->hid, 512, B * N2, 512, 128, kGelu);
    lin(m, m->hid, 512, "base_model.input_proj.2", m->xe, D, B * N2, D, 512, kNone, true);
    // ---- 인코더
    knn(m->coor2, N2, m->coor2, N2, KT, B, m->eidx, st);
    for (int l = 0; l < 6; ++l) {
        const std::string p = "base_model.encoder.blocks.blocks." + std::to_string(l);
        self_block(m, B, N2, m->xe, p, "attn", "norm1", l == 0 ? "local_attn" : nullptr, "merge_map", m->eidx);
        mlp_res(m, B, N2, m->xe, p);
    }
    // ---- 전역 특징 · 거친 점
    lin(m, m->xe, D, "base_model.increase_dim.0", m->h1, GF, B * N2, GF, D, kGelu);
    lin(m, m->h1, GF, "base_model.increase_dim.2", m->h2, GF, B * N2, GF, GF, kNone);
    max_tokens(m->h2, GF, m->gf, GF, B, N2, GF, st);
    lin(m, m->gf, GF, "base_model.coarse_pred.0", m->chid, GF, B, GF, GF, kGelu);
    // coarse [B][768][3]: 앞 512 = 예측(같은 배치 안에서 이어짐), 뒤 256 = 입력 FPS
    lin(m, m->chid, GF, "base_model.coarse_pred.2", m->rel, 3 * NQ, B, 3 * NQ, GF, kNone);
    k_copy_pts<<<(B * NQ * 3 + 255) / 256, 256, 0, st>>>(m->rel, NQ, m->coarse, NC, 0, B);
    fps(m->x, NIN, N2, B, m->fidx3, st);
    gather(m->x, 3, NIN, m->fidx3, N2, m->rel, 3, 3, B, st);
    k_copy_pts<<<(B * N2 * 3 + 255) / 256, 256, 0, st>>>(m->rel, N2, m->coarse, NC, NQ, B);
    // ---- 질의 순위
    lin(m, m->coarse, 3, "base_model.query_ranking.0", m->rh, 256, B * NC, 256, 3, kGelu);
    lin(m, m->rh, 256, "base_model.query_ranking.2", m->rh + (size_t)B * NC * 256, 256, B * NC, 256, 256, kGelu);
    lin(m, m->rh + (size_t)B * NC * 256, 256, "base_model.query_ranking.4", m->score, 1, B * NC, 1, 256, kSigmoid);
    if (m->given)
        k_rank_given<<<(B * NQ + 255) / 256, 256, 0, st>>>(m->given, m->coarse, m->csel, B);
    else
        k_rank<<<B, 512, 0, st>>>(m->score, m->coarse, m->csel);
    // ---- 질의 만들기: mlp_query([전역, 점])
    k_concat_bcast<<<B * NQ, 256, 0, st>>>(m->gf, GF, nullptr, 0, 0, m->csel, 3, NQ, m->qcat);
    lin(m, m->qcat, GF + 3, "base_model.mlp_query.0", m->h1, GF, B * NQ, GF, GF + 3, kGelu);
    lin(m, m->h1, GF, "base_model.mlp_query.2", m->h2, GF, B * NQ, GF, GF, kGelu);
    lin(m, m->h2, GF, "base_model.mlp_query.4", m->q, D, B * NQ, D, GF, kNone);
    // ---- 디코더(값 = 인코더 출력)
    knn(m->csel, NQ, m->csel, NQ, KT, B, m->sidx, st);
    knn(m->csel, NQ, m->coor2, N2, KT, B, m->cidx, st);
    for (int l = 0; l < 8; ++l) {
        const std::string p = "base_model.decoder.blocks.blocks." + std::to_string(l);
        self_block(m, B, NQ, m->q, p, "self_attn", "norm1", l == 0 ? "local_self_attn" : nullptr, "self_attn_merge_map", m->sidx);
        // 교차 어텐션
        layernorm(m->q, D, m->nq, D, m->W(p + ".norm_q.weight"), m->W(p + ".norm_q.bias"), B * NQ, D, 1e-6f, st);
        layernorm(m->xe, D, m->nv, D, m->W(p + ".norm_v.weight"), m->W(p + ".norm_v.bias"), B * N2, D, 1e-6f, st);
        lin(m, m->nq, D, p + ".cross_attn.q_map", m->qq, D, B * NQ, D, D, kNone);
        lin(m, m->nv, D, p + ".cross_attn.k_map", m->kv, 2 * D, B * N2, D, D, kNone);
        lin(m, m->nv, D, p + ".cross_attn.v_map", m->kv + D, 2 * D, B * N2, D, D, kNone);
        attention(m->qq, D, m->kv, 2 * D, m->kv + D, 2 * D, m->ne, D, B, NQ, N2, H, 1.f / 8.f, st);
        if (l == 0) {
            lin(m, m->ne, D, p + ".cross_attn.proj", m->cat, 2 * D, B * NQ, D, D, kNone);
            gattn(m, B, m->graph(p + ".local_cross_attn"), m->nv, N2, m->nq, NQ, m->cidx, m->cat + D, 2 * D);
            lin(m, m->cat, 2 * D, p + ".cross_attn_merge_map", m->q, D, B * NQ, D, 2 * D, kNone, true);
        } else {
            lin(m, m->ne, D, p + ".cross_attn.proj", m->q, D, B * NQ, D, D, kNone, true);
        }
        mlp_res(m, B, NQ, m->q, p);
    }
    // ---- 점 만들기
    gemm(m->q, D, m->W("increase_dim.fold.w"), D, m->W("increase_dim.fold.b"), m->h1, GF, B * NQ, GF, D, kLeaky, false, st);
    gemm(m->h1, GF, m->W("increase_dim.3.weight"), GF, m->W("increase_dim.3.bias"), m->h2, GF, B * NQ, GF, GF, kNone, false, st);
    max_tokens(m->h2, GF, m->gf2, GF, B, NQ, GF, st);
    k_concat_bcast<<<B * NQ, 256, 0, st>>>(m->gf2, GF, m->q, D, D, m->csel, 3, NQ, m->qcat);
    lin(m, m->qcat, GF + D + 3, "reduce_map", m->r, D, B * NQ, D, GF + D + 3, kNone);
    max_tokens(m->r, D, m->g, D, B, NQ, D, st);
    k_concat_bcast<<<B * NQ, 256, 0, st>>>(m->g, D, m->r, D, D, nullptr, 0, NQ, m->patch);
    lin(m, m->patch, 2 * D, "decode_head.layer.fc1", m->h1, 512, B * NQ, 512, 2 * D, kGelu);
    lin(m, m->h1, 512, "decode_head.layer.fc2", m->rel, STEP * 3, B * NQ, STEP * 3, 512, kNone);
    k_rebuild<<<int(((int64_t)B * NOUT * 3 + 255) / 256), 256, 0, st>>>(m->rel, m->csel, m->y, B);
}

}  // namespace

extern "C" {

PiAda* pi_ada_create(int maxb) {
    auto* m = new PiAda();
    m->maxb = maxb;
    if (cudaStreamCreateWithFlags(&m->st, cudaStreamNonBlocking) != cudaSuccess) {
        g_err = "스트림 만들기 실패";
        delete m;
        return nullptr;
    }
    return m;
}

void pi_ada_weight(PiAda* m, const char* name, int64_t n, const float* data) { m->host[name] = std::vector<float>(data, data + n); }

int pi_ada_ready(PiAda* m) { return prepare(m) ? 1 : 0; }

const char* pi_ada_error(PiAda* m) { return m && !m->err.empty() ? m->err.c_str() : g_err.c_str(); }

float* pi_ada_input(PiAda* m) { return m->x; }
float* pi_ada_output(PiAda* m) { return m->y; }
void* pi_ada_stream(PiAda* m) { return m->st; }

// 배치 b(≤ maxb): 장치 입력 x 를 돌려 장치 출력 y 에. 배치 크기마다 처음 한 번 CUDA 그래프로 잡고 그 뒤로는 다시 띄우기만. 기다리지 않음
int pi_ada_forward(PiAda* m, int b) {
    if (b < 1 || b > m->maxb) return 0;
    auto it = m->graphs.find(b);
    if (it == m->graphs.end()) {
        cudaGraph_t g;
        if (cudaStreamBeginCapture(m->st, cudaStreamCaptureModeThreadLocal) != cudaSuccess) return 0;
        forward(m, b);
        if (cudaStreamEndCapture(m->st, &g) != cudaSuccess) {
            m->err = "그래프 잡기 실패";
            return 0;
        }
        cudaGraphExec_t ge;
        if (cudaGraphInstantiate(&ge, g, 0) != cudaSuccess) {
            m->err = "그래프 만들기 실패";
            return 0;
        }
        cudaGraphDestroy(g);
        it = m->graphs.emplace(b, ge).first;
    }
    if (cudaGraphLaunch(it->second, m->st) != cudaSuccess) {
        m->err = cudaGetErrorString(cudaGetLastError());
        return 0;
    }
    return 1;
}

// 그래프 없이 한 번(재기 · 확인용)
int pi_ada_forward_eager(PiAda* m, int b) {
    if (b < 1 || b > m->maxb) return 0;
    forward(m, b);
    return cudaGetLastError() == cudaSuccess ? 1 : 0;
}

// 확인용: 순위를 정해 줌(idx_host [b][512], nullptr 이면 풂). 그래프 없이 돌릴 때만
void pi_ada_debug_rank(PiAda* m, const int* idx_host, int b) {
    if (!idx_host) {
        m->given = nullptr;
        return;
    }
    if (!m->given) m->given = m->alloc<int>((size_t)NQ * m->maxb);
    cudaMemcpy(m->given, idx_host, sizeof(int) * NQ * b, cudaMemcpyHostToDevice);
}
// 확인용: 중간 값 내리기(동기). which 0 = 거친 점 [b][768][3], 1 = 순위 점수 [b][768], 2 = 전역 특징 [b][1024]
void pi_ada_debug_get(PiAda* m, int which, int b, float* dst) {
    cudaStreamSynchronize(m->st);
    // 3 = 첫 FPS 번호 [b][512], 4 = 첫 kNN 번호 [b][2048][16](정수 비트 그대로)
    const float* src = which == 0 ? m->coarse : which == 1 ? m->score : which == 2 ? m->gf : which == 3 ? (const float*)m->fidx1 : (const float*)m->kidx1;
    const size_t n = which == 0 ? (size_t)NC * 3 : which == 1 ? (size_t)NC : which == 2 ? (size_t)GF : which == 3 ? (size_t)N1 : (size_t)NIN * KG;
    cudaMemcpy(dst, src, sizeof(float) * n * b, cudaMemcpyDeviceToHost);
}

void pi_ada_destroy(PiAda* m) {
    if (!m) return;
    cudaStreamSynchronize(m->st);
    for (auto& [_, g] : m->graphs) cudaGraphExecDestroy(g);
    for (void* p : m->allocs) cudaFree(p);
    cudaStreamDestroy(m->st);
    delete m;
}

}  // extern "C"
