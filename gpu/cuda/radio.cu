// C-RADIOv4(SO400M: ViT 1152 채널 · 27 층 · 머리 16 × 72, GELU MLP 4304) 등뼈 패치 특징: 물체 마스크 생김새와 장면 사이 마스크 번호 잇기.
// 가중치는 HF safetensors(radio_model.* 이름)를 Rust 가 읽어 넘긴다(gpu/src/radio.rs). 구조는 참고 코드(vit_patch_generator · timm Block) 그대로:
//
// - 입력: RGB / 255 → (x − norm_mean) / norm_std(input_conditioner)
// - 패치: 16 × 16 패치 행(채널 · y · x) × embedder [1152][768](bias 없음) + 위치(128 × 128 격자를 max(행, 열) 정사각으로 양선형(align_corners
//   = False) 줄인 뒤 왼쪽 위 행 × 열만, 호스트가 만든다). 앞에 cls · 레지스터 토큰 10 개
// - 층: x += proj(주의(LN1(x))), x += fc2(GELU(fc1(LN2(x)))), LN eps 1e-6. 머리 차원 72 는 주의 커널에서 80 으로 0 채움
// - 출력: 마지막 층 패치 토큰(raw, 그리고 길이 1 로 한 것 = 번호 잇기 · 생김새 특징)
// - 적응 머리(선택, adaptor.<선생>.*: 체크포인트의 _feature_projections · _heads 를 옮긴 것, 선생 차례 = cls 토큰 번호):
//   패치 머리(feat) = [attn 판: timm Block 2 개(층 비율 · qkv bias 없음 · LN eps 1e-5)] → MLP2, 요약 머리(head) = 그 선생 cls 토큰 → MLP2.
//   MLP2 = fc1 → (LN → GELU → Linear, 잔차) × n → LN → GELU → Linear. 한 번 돌리면 모든 선생의 패치 · 요약 출력이 나온다(raw fp32).
//   번호 잇기 특징은 등뼈 또는 고른 선생 패치 출력(길이 1)
// 사진은 크기 그대로(640 × 480 → 패치 40 × 30) 또는 처리 크기를 따로 주면 그 크기로 바꿈(SAM3 공식 처리기의 torchvision v2.Resize(u8,
// antialias)와 비트까지 같게: 가로 → 세로 두 번, 무게는 14 비트 정수, 사이 결과도 u8 로 반올림; 1152 × 1152 → 72 × 72). 활성값 fp16, 잔차 · LN 통계 · softmax 는 fp32. 텐서 코어 곱 누적은 fp16(GEMM 은 k 32 칸마다, 주의는 Q·Kᵀ · 키 64 개 묶음마다 fp32 에 더함).
#include <cmath>
#include <cstdio>
#include <cstring>
#include <algorithm>
#include <map>
#include <string>
#include <vector>

#include "gemm.cuh"
#include "vit.cuh"

using namespace pam;
using namespace pam::vit;

namespace {

constexpr int C = 1152, HEADS = 16, HD = 72, DP = 80, MLP = 4304, DEPTH = 27, PRE = 10, PS = 16, PK = 3 * PS * PS;
constexpr int REF = 2;

constexpr int kT = 256;
inline unsigned nb(int64_t n) { return unsigned((n + kT - 1) / kT); }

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

// 사진(u8 HWC) → (x / 255 − mean) / std → 패치 행 [NP][768]: 열 = 채널 · 256 + ky · 16 + kx
// u8 사진 크기 바꾸기 한 축(torchvision u8 antialias 양선형): 출력 칸 o 마다 시작 칸 x0[o] · 탭 n[o] · 정수 무게 wt[o · K + k](prec 비트),
// (합 + 2^(prec−1)) >> prec 를 0–255 로. 가로: src [h][sw][3] → dst [h][dw][3](w = dw, s = sw), 세로: src [sh][w][3] → dst [dh][w][3]
__global__ void k_rs_h(const uint8_t* src, int sw, uint8_t* dst, int dw, int h, const int* x0, const int* n, const int* wt, int K, int prec) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= int64_t(dw) * h * 3) return;
    const int c = int(i % 3);
    const int64_t px = i / 3;
    const int ox = int(px % dw), y = int(px / dw);
    int64_t acc = int64_t(1) << (prec - 1);
    for (int k = 0; k < n[ox]; ++k) acc += int64_t(wt[ox * K + k]) * src[(int64_t(y) * sw + x0[ox] + k) * 3 + c];
    acc >>= prec;
    dst[i] = uint8_t(acc < 0 ? 0 : acc > 255 ? 255 : acc);
}
__global__ void k_rs_v(const uint8_t* src, int w, uint8_t* dst, int dh, const int* y0, const int* n, const int* wt, int K, int prec) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= int64_t(w) * dh * 3) return;
    const int c = int(i % 3);
    const int64_t px = i / 3;
    const int x = int(px % w), oy = int(px / w);
    int64_t acc = int64_t(1) << (prec - 1);
    for (int k = 0; k < n[oy]; ++k) acc += int64_t(wt[oy * K + k]) * src[(int64_t(y0[oy] + k) * w + x) * 3 + c];
    acc >>= prec;
    dst[i] = uint8_t(acc < 0 ? 0 : acc > 255 ? 255 : acc);
}

__global__ void k_patches(const uint8_t* rgb, int w, int pw, int np, const float* mean, const float* stdv, half* y) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= int64_t(np) * PK) return;
    const int col = int(i % PK), p = int(i / PK);
    const int c = col / 256, kk = col % 256, ky = kk / PS, kx = kk % PS;
    const int Y = (p / pw) * PS + ky, X = (p % pw) * PS + kx;
    const float v = float(rgb[(int64_t(Y) * w + X) * 3 + c]) * (1.f / 255.f);
    y[i] = __float2half_rn((v - mean[c]) / stdv[c]);
}

// 앞 10 토큰 = cls · 레지스터, 패치 행(embedder 결과, x 의 PRE 행부터)에 위치를 더한다
__global__ void k_tok(float* x, const float* cls, const float* pos, int np) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= int64_t(PRE + np) * C) return;
    x[i] = i < int64_t(PRE) * C ? cls[i] : x[i] + pos[i - int64_t(PRE) * C];
}

// LayerNorm(길이 n) → GELU → fp16: 적응 머리
__global__ void k_ln_gelu(const float* x, int n, half* y, const float* g, const float* b, float eps) {
    __shared__ float sh[32];
    const float* a = x + int64_t(blockIdx.x) * n;
    float s = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) s += a[i];
    const float mean = block_sum(s, sh) / n;
    float v = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float d = a[i] - mean;
        v += d * d;
    }
    const float rstd = rsqrtf(block_sum(v, sh) / n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float o = (a[i] - mean) * rstd * g[i] + b[i];
        y[int64_t(blockIdx.x) * n + i] = __float2half_rn(0.5f * o * (1.f + erff(o * 0.70710678118654752f)));
    }
}

// 패치 출력(raw)을 저마다 길이 1 로 해 2 × 2 로 모아 길이 1 로: x [ph·pw][n] → y [ph/2 · pw/2][n]. 블록 하나 = 모은 칸 하나
__global__ void k_pool2(const float* x, int pw, int n, float* y) {
    __shared__ float sh[32];
    const int p = blockIdx.x, w2 = pw / 2;
    const float* a = x + (int64_t(p / w2) * 2 * pw + p % w2 * 2) * n;
    const float* q[4] = {a, a + n, a + int64_t(pw) * n, a + int64_t(pw + 1) * n};
    float* o = y + int64_t(p) * n;
    float g[4];
    for (int k = 0; k < 4; ++k) {
        float s = 0.f;
        for (int i = threadIdx.x; i < n; i += blockDim.x) s += q[k][i] * q[k][i];
        g[k] = 1.f / fmaxf(sqrtf(block_sum(s, sh)), 1e-12f);
        __syncthreads();
    }
    float s = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float v = q[0][i] * g[0] + q[1][i] * g[1] + q[2][i] * g[2] + q[3][i] * g[3];
        o[i] = v, s += v * v;
    }
    const float inv = 1.f / fmaxf(sqrtf(block_sum(s, sh)), 1e-12f);
    for (int i = threadIdx.x; i < n; i += blockDim.x) o[i] *= inv;
}

__global__ void k_f2h(const float* a, int64_t n, half* b) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) b[i] = __float2half_rn(a[i]);
}

__global__ void k_ln(const float* x, half* y, const float* g, const float* b, float eps) {
    __shared__ float sh[32];
    const float* a = x + int64_t(blockIdx.x) * C;
    float s = 0.f;
    for (int i = threadIdx.x; i < C; i += blockDim.x) s += a[i];
    const float mean = block_sum(s, sh) / C;
    float v = 0.f;
    for (int i = threadIdx.x; i < C; i += blockDim.x) {
        const float d = a[i] - mean;
        v += d * d;
    }
    const float rstd = rsqrtf(block_sum(v, sh) / C + eps);
    for (int i = threadIdx.x; i < C; i += blockDim.x) y[int64_t(blockIdx.x) * C + i] = __float2half_rn((a[i] - mean) * rstd * g[i] + b[i]);
}

struct HostT {
    std::vector<int64_t> dims;
    std::vector<float> v;
};

// MLP2: fc1 [H][I], 잔차 블록 n 개(LN · Linear [H][H]), 끝 LN · Linear [O][H]
struct Mlp2 {
    int I = 0, H = 0, O = 0, n = 0;
    half *w1 = nullptr, *wf = nullptr;
    float *b1 = nullptr, *fg = nullptr, *fb = nullptr, *fb2 = nullptr;
    std::vector<half*> wb;
    std::vector<float*> lg, lb, bb;
};

struct Blk {
    float *n1g, *n1b, *qkvb = nullptr, *pb, *n2g, *n2b, *f1b, *f2b, *ls1 = nullptr, *ls2 = nullptr;
    half *qkv, *p, *f1, *f2;
    int mlp = MLP;
    float eps = 1e-6f;
};

// 선생 하나의 적응 머리
struct Ada {
    std::string name;
    int idx = 0;           // cls 토큰 번호(선생 차례)
    std::vector<Blk> pre;  // attn 판 패치 머리의 앞 블록
    Mlp2 feat, head;
    float *fo = nullptr, *so = nullptr;      // 장치 출력 [np][feat.O] · [head.O]
    float *h_fo = nullptr, *h_so = nullptr;  // 호스트(고정)
    bool got = false;                        // h_fo 가 마지막 run 의 것
};

// torchvision u8 antialias 양선형 한 축의 표(ATen _compute_indices_weights_aa + u8 정수 무게): 출력마다 시작 · 탭 수, 무게 [d][K], 정밀 비트
struct RsTab {
    std::vector<int> x0, n, wt;
    int K = 0, prec = 0;
};
RsTab rs_tab(int s, int d) {
    RsTab t;
    const double sc = double(s) / d, sup = sc >= 1.0 ? sc : 1.0, inv = sc >= 1.0 ? 1.0 / sc : 1.0;
    std::vector<std::vector<double>> ws(d);
    t.x0.resize(d), t.n.resize(d);
    double mx = 0;
    for (int i = 0; i < d; ++i) {
        const double c = sc * (i + 0.5);
        const int a = std::max(int(c - sup + 0.5), 0), b = std::min(int(c + sup + 0.5), s);
        double tot = 0;
        for (int j = a; j < b; ++j) {
            const double w = std::max(0.0, 1.0 - std::fabs((j - c + 0.5) * inv));
            ws[i].push_back(w), tot += w;
        }
        for (double& w : ws[i]) w = tot != 0 ? w / tot : w, mx = std::max(mx, w);
        t.x0[i] = a, t.n[i] = b - a, t.K = std::max(t.K, b - a);
    }
    while (t.prec < 22 && int(0.5 + mx * double(1 << (t.prec + 1))) < (1 << 15)) ++t.prec;
    t.wt.assign(size_t(d) * t.K, 0);
    for (int i = 0; i < d; ++i)
        for (size_t k = 0; k < ws[i].size(); ++k) {
            const double v = ws[i][k] * double(1 << t.prec);
            t.wt[size_t(i) * t.K + k] = int(v >= 0 ? v + 0.5 : v - 0.5);
        }
    return t;
}

// torch F.interpolate(양선형, align_corners = False, 줄일 때 antialias 없음) 한 축의 (아래, 위, 무게)
void lin_tab(int in, int out, std::vector<int>& i0, std::vector<int>& i1, std::vector<float>& t) {
    const double sc = double(in) / out;
    i0.resize(out), i1.resize(out), t.resize(out);
    for (int o = 0; o < out; ++o) {
        double s = (o + 0.5) * sc - 0.5;
        if (s < 0) s = 0;
        int a = int(s);
        if (a > in - 1) a = in - 1;
        i0[o] = a, i1[o] = a + 1 < in ? a + 1 : in - 1, t[o] = float(s - a);
    }
}

}  // namespace

struct PamRadio {
    int w, h, pw, ph, np, T;
    int nw, nh;               // 처리 크기(사진 크기와 다르면 k_rs_h · k_rs_v)
    uint8_t* rgbn = nullptr;  // 처리 크기 사진
    uint8_t* rgbm = nullptr;  // 가로만 바꾼 사이 사진 [h][nw][3]
    RsTab th, tv;             // 가로 · 세로 표
    int *hx0 = nullptr, *hn = nullptr, *hwt = nullptr, *vy0 = nullptr, *vn = nullptr, *vwt = nullptr;
    cudaStream_t st;
    std::map<std::string, HostT> host;
    std::vector<void*> allocs;
    half* emb_w;
    float *cls, *pos, *mean, *stdv;
    Blk blk[DEPTH];
    std::vector<Ada> ada;
    int sel = -1;   // 번호 잇기 · 생김새 특징: −1 = 등뼈, 아니면 ada 번호
    int dim = C;    // 그 특징 차원
    float *xa = nullptr, *aa = nullptr, *ones_h = nullptr, *h_raw = nullptr;  // 적응 머리 입력 사본 · MLP 가운데 · 1 · 등뼈 패치(raw, 호스트)
    half *ah = nullptr, *xh = nullptr, *hidA = nullptr;
    int amaxH = 0, amaxM = 0;
    char sel_name[64] = "";  // pam_radio_select 로 고른 선생 이름(빈 = 등뼈)
    uint8_t* rgb;
    half *prow, *ln, *qkv, *att, *hid;
    float *x, *feat = nullptr, *ps;
    half *feath = nullptr, *ring = nullptr;  // 번호 잇기 특징 · 기준 칸(fp16)
    int* pi;
    float* h_feat = nullptr;
    float *pool = nullptr, *h_pool = nullptr;             // 2 × 2 로 모은 특징
    bool got_feat = false, got_pool = false, got_h = false, got_unit = false;  // 마지막 run 의 h_feat · h_pool · feath · feat 를 만들었는지(부를 때만)
    float* h_ps = nullptr;
    int* h_pi = nullptr;
    const char* err = "";
    HostT pe;  // 위치 격자(원본, 호스트)
    cudaEvent_t ev[3] = {};    // 단계 시간: 시작 · 등뼈 끝 · 적응 머리 끝
    cudaEvent_t pace[2] = {};  // 층 묶음 끝(멈출 수 있는 run: GPU 앞에 묶음 둘까지만 올려 둠)
    float ms_bb = 0, ms_ada = 0;  // 마지막 run 의 등뼈 · 적응 머리 GPU 시간

    template <class U>
    U* dev(size_t n) {
        void* p = nullptr;
        if (cudaMalloc(&p, n * sizeof(U)) != cudaSuccess) throw std::string("cudaMalloc");
        allocs.push_back(p);
        return static_cast<U*>(p);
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

    // 위치: [1][G·G][C] 격자 → max(행, 열) 정사각 양선형 → 왼쪽 위 ph × pw
    void position() {
        const int G = int(std::lround(std::sqrt(double(pe.dims[1])))), S = pw > ph ? pw : ph;
        std::vector<int> a0, a1;
        std::vector<float> at;
        lin_tab(G, S, a0, a1, at);
        std::vector<float> o(size_t(np) * C);
        for (int y = 0; y < ph; ++y)
            for (int xx = 0; xx < pw; ++xx) {
                float* d = &o[(size_t(y) * pw + xx) * C];
                const float ty = at[y], tx = at[xx];
                const float* p00 = &pe.v[(size_t(a0[y]) * G + a0[xx]) * C];
                const float* p01 = &pe.v[(size_t(a0[y]) * G + a1[xx]) * C];
                const float* p10 = &pe.v[(size_t(a1[y]) * G + a0[xx]) * C];
                const float* p11 = &pe.v[(size_t(a1[y]) * G + a1[xx]) * C];
                for (int c = 0; c < C; ++c) d[c] = (p00[c] * (1 - tx) + p01[c] * tx) * (1 - ty) + (p10[c] * (1 - tx) + p11[c] * tx) * ty;
            }
        pos = upf(o);
    }

    void load() {
        const std::string M = "radio_model.model.";
        const HostT& ew = get(M + "patch_generator.embedder.weight");
        if (ew.dims.size() != 2 || ew.dims[0] != C || ew.dims[1] != PK || !host.count(M + "blocks.26.norm1.weight") || host.count(M + "blocks.27.norm1.weight"))
            throw std::string("C-RADIOv4-SO400M(1152 채널 · 27 층) 가중치만 돈다");
        emb_w = uph(ew.v);
        cls = f(M + "patch_generator.cls_token.token");
        if (get(M + "patch_generator.cls_token.token").dims[0] != PRE) throw std::string("cls · 레지스터 토큰 수가 10 이 아님");
        mean = f("radio_model.input_conditioner.norm_mean");
        stdv = f("radio_model.input_conditioner.norm_std");
        pe = get(M + "patch_generator.pos_embed");
        position();
        for (int i = 0; i < DEPTH; ++i) {
            const std::string b = M + "blocks." + std::to_string(i) + ".";
            Blk& k = blk[i];
            k.n1g = f(b + "norm1.weight"), k.n1b = f(b + "norm1.bias");
            k.qkv = uph(get(b + "attn.qkv.weight").v), k.qkvb = f(b + "attn.qkv.bias");
            k.p = uph(get(b + "attn.proj.weight").v), k.pb = f(b + "attn.proj.bias");
            k.n2g = f(b + "norm2.weight"), k.n2b = f(b + "norm2.bias");
            k.f1 = uph(get(b + "mlp.fc1.weight").v), k.f1b = f(b + "mlp.fc1.bias");
            k.f2 = uph(get(b + "mlp.fc2.weight").v), k.f2b = f(b + "mlp.fc2.bias");
        }
        // 적응 머리: 선생 이름은 adaptor.<이름>.feat. 의 이름(체크포인트 선생 차례 = cls 토큰 번호)
        const char* order[3] = {"siglip2-g", "dino_v3_7b", "sam3"};
        for (int t = 0; t < 3; ++t) {
            const std::string p = std::string("adaptor.") + order[t] + ".";
            if (!host.count(p + "head.fc1.weight") && !host.count(p + "feat.fc1.weight") && !host.count(p + "feat.mlp.fc1.weight")) continue;
            Ada a;
            a.name = order[t], a.idx = t;
            std::string fp = p + "feat.";
            for (int i = 0; host.count(fp + "blocks." + std::to_string(i) + ".norm1.weight"); ++i) {
                const std::string b = fp + "blocks." + std::to_string(i) + ".";
                Blk k;
                k.n1g = f(b + "norm1.weight"), k.n1b = f(b + "norm1.bias");
                k.qkv = uph(get(b + "attn.qkv.weight").v);
                if (host.count(b + "attn.qkv.bias")) k.qkvb = f(b + "attn.qkv.bias");
                k.p = uph(get(b + "attn.proj.weight").v), k.pb = f(b + "attn.proj.bias");
                k.n2g = f(b + "norm2.weight"), k.n2b = f(b + "norm2.bias");
                k.f1 = uph(get(b + "mlp.fc1.weight").v), k.f1b = f(b + "mlp.fc1.bias");
                k.f2 = uph(get(b + "mlp.fc2.weight").v), k.f2b = f(b + "mlp.fc2.bias");
                k.ls1 = f(b + "ls1.gamma"), k.ls2 = f(b + "ls2.gamma");
                k.mlp = int(get(b + "mlp.fc1.weight").dims[0]), k.eps = 1e-5f;
                amaxM = std::max(amaxM, k.mlp);
                a.pre.push_back(k);
            }
            if (!a.pre.empty()) fp += "mlp.";
            if (host.count(fp + "fc1.weight")) a.feat = mlp2(fp);
            if (host.count(p + "head.fc1.weight")) a.head = mlp2(p + "head.");
            amaxH = std::max({amaxH, a.feat.H, a.head.H});
            ada.push_back(std::move(a));
        }
        host.clear();
    }

    Mlp2 mlp2(const std::string& p) {
        Mlp2 m;
        const HostT& f1 = get(p + "fc1.weight");
        m.H = int(f1.dims[0]), m.I = int(f1.dims[1]);
        if (m.I != C) throw "적응 머리 입력이 1152 가 아님: " + p;
        m.w1 = uph(f1.v), m.b1 = f(p + "fc1.bias");
        for (int i = 0; host.count(p + "blocks." + std::to_string(i) + ".0.weight"); ++i) {
            const std::string b = p + "blocks." + std::to_string(i) + ".";
            m.lg.push_back(f(b + "0.weight")), m.lb.push_back(f(b + "0.bias"));
            m.wb.push_back(uph(get(b + "2.weight").v)), m.bb.push_back(f(b + "2.bias"));
        }
        m.n = int(m.wb.size());
        m.fg = f(p + "final.0.weight"), m.fb = f(p + "final.0.bias");
        const HostT& fw = get(p + "final.2.weight");
        m.O = int(fw.dims[0]);
        m.wf = uph(fw.v), m.fb2 = f(p + "final.2.bias");
        return m;
    }

    void buffers() {
        rgb = dev<uint8_t>(size_t(w) * h * 3);
        rgbn = (nw == w && nh == h) ? rgb : dev<uint8_t>(size_t(nw) * nh * 3);
        auto upi = [&](const std::vector<int>& v) {
            int* p = dev<int>(v.size());
            cudaMemcpy(p, v.data(), v.size() * 4, cudaMemcpyHostToDevice);
            return p;
        };
        if (nw != w) {
            th = rs_tab(w, nw);
            hx0 = upi(th.x0), hn = upi(th.n), hwt = upi(th.wt);
            rgbm = dev<uint8_t>(size_t(nw) * h * 3);
        }
        if (nh != h) tv = rs_tab(h, nh), vy0 = upi(tv.x0), vn = upi(tv.n), vwt = upi(tv.wt);
        prow = dev<half>(size_t(np) * PK);
        x = dev<float>(size_t(T) * C);
        ln = dev<half>(size_t(T) * C);
        qkv = dev<half>(size_t(T) * 3 * C);
        att = dev<half>(size_t(T) * C);
        hid = dev<half>(size_t(T) * MLP);
        pool = dev<float>(size_t(np / 4) * dim);
        pi = dev<int>(size_t(np) * TOPK);
        ps = dev<float>(size_t(np) * TOPK);
        if (!ada.empty()) {
            xh = dev<half>(size_t(np) * C);
            xa = dev<float>(size_t(np) * C);
            aa = dev<float>(size_t(np) * amaxH);
            ah = dev<half>(size_t(np) * amaxH);
            if (amaxM) hidA = dev<half>(size_t(np) * amaxM);
            ones_h = upf(std::vector<float>(std::max(amaxH, C), 1.f));
            for (Ada& a : ada) {
                if (a.feat.O) {
                    a.fo = dev<float>(size_t(np) * a.feat.O);
                    if (cudaHostAlloc(&a.h_fo, size_t(np) * a.feat.O * 4, 0) != cudaSuccess) throw std::string("고정 메모리 할당 실패");
                }
                if (a.head.O) {
                    a.so = dev<float>(a.head.O);
                    if (cudaHostAlloc(&a.h_so, size_t(a.head.O) * 4, 0) != cudaSuccess) throw std::string("고정 메모리 할당 실패");
                }
            }
        }
        if (cudaHostAlloc(&h_raw, size_t(np) * C * 4, 0) != cudaSuccess) throw std::string("고정 메모리 할당 실패");
        if (cudaHostAlloc(&h_feat, size_t(np) * dim * 4, 0) != cudaSuccess || cudaHostAlloc(&h_pool, size_t(np / 4) * dim * 4, 0) != cudaSuccess || cudaHostAlloc(&h_ps, size_t(np) * TOPK * 4, 0) != cudaSuccess ||
            cudaHostAlloc(&h_pi, size_t(np) * TOPK * 4, 0) != cudaSuccess)
            throw std::string("고정 메모리 할당 실패");
    }

    // 트랜스포머 블록 하나: xx [n][C](fp32 잔차), 토큰 n 개가 서로 다 봄. hid = MLP 가운데(k.mlp 폭)
    void layer(const Blk& k, float* xx, int n, half* hd) {
        k_ln<<<n, 256, 0, st>>>(xx, ln, k.n1g, k.n1b, k.eps);
        Epi e1;
        e1.bias = k.qkvb, e1.yh = qkv, e1.ldy = 3 * C, e1.acc16 = true;
        gemm(ln, C, k.qkv, C, n, 3 * C, C, e1, st);
        const float sl2 = float(1.0 / std::sqrt(double(HD)) * 1.4426950408889634);
        // 곱 누적은 f16(GeForce 텐서 코어 두 배 속도): 주의 Q·Kᵀ · P·V(키 64 개 묶음마다 f32 에 더함), 층 GEMM(k 32 칸마다 f32 에 더함)
        k_flash<DP, HD><<<dim3(cdiv(n, FQ), HEADS, 1), FW * 32, fsm<DP>(), st>>>(qkv, att, n, C, sl2);
        Epi e2;
        e2.bias = k.pb, e2.yf = xx, e2.ldy = C;
        e2.gamma = k.ls1 ? k.ls1 : ones, e2.acc16 = true;
        gemm(att, C, k.p, C, n, C, C, e2, st);
        k_ln<<<n, 256, 0, st>>>(xx, ln, k.n2g, k.n2b, k.eps);
        Epi e3;
        e3.bias = k.f1b, e3.act = kGelu, e3.yh = hd, e3.ldy = k.mlp, e3.acc16 = true;
        gemm(ln, C, k.f1, C, n, k.mlp, C, e3, st);
        Epi e4;
        e4.bias = k.f2b, e4.gamma = k.ls2 ? k.ls2 : ones, e4.yf = xx, e4.ldy = C, e4.acc16 = true;
        gemm(hd, k.mlp, k.f2, k.mlp, n, C, k.mlp, e4, st);
    }

    // MLP2: 입력 in(fp16 [n][C]) → out(fp32 [n][O])
    void run_mlp2(const Mlp2& m, const half* in, int n, float* out) {
        Epi e1;
        e1.bias = m.b1, e1.yf = aa, e1.ldy = m.H, e1.acc16 = true;
        gemm(in, C, m.w1, C, n, m.H, C, e1, st);
        for (int i = 0; i < m.n; ++i) {
            k_ln_gelu<<<n, 256, 0, st>>>(aa, m.H, ah, m.lg[i], m.lb[i], 1e-5f);
            Epi e2;
            e2.bias = m.bb[i], e2.gamma = ones_h, e2.yf = aa, e2.ldy = m.H, e2.acc16 = true;
            gemm(ah, m.H, m.wb[i], m.H, n, m.H, m.H, e2, st);
        }
        k_ln_gelu<<<n, 256, 0, st>>>(aa, m.H, ah, m.fg, m.fb, 1e-5f);
        Epi e3;
        e3.bias = m.fb2, e3.yf = out, e3.ldy = m.O, e3.acc16 = true;
        gemm(ah, m.H, m.wf, m.H, n, m.O, m.H, e3, st);
    }
    float* ones = nullptr;  // 잔차 더하기(gamma = 1)

    // stop(없으면 null)이 1 이 되면 층 묶음 사이에서 멈추고 false
    bool forward(const volatile uint8_t* stop = nullptr) {
        if (!ev[0])
            for (auto& e : ev) cudaEventCreate(&e);
        cudaEventRecord(ev[0], st);
        if (rgbn != rgb) {
            // 가로 → 세로(torchvision 차례). 한 축만 바뀌면 그 축만
            const uint8_t* a = rgb;
            if (nw != w) {
                uint8_t* out = nh != h ? rgbm : rgbn;
                k_rs_h<<<nb(int64_t(nw) * h * 3), kT, 0, st>>>(rgb, w, out, nw, h, hx0, hn, hwt, th.K, th.prec);
                a = out;
            }
            if (nh != h) k_rs_v<<<nb(int64_t(nw) * nh * 3), kT, 0, st>>>(a, nw, rgbn, nh, vy0, vn, vwt, tv.K, tv.prec);
        }
        k_patches<<<nb(int64_t(np) * PK), kT, 0, st>>>(rgbn, nw, pw, np, mean, stdv, prow);
        Epi e;
        e.yf = x + int64_t(PRE) * C, e.ldy = C;
        gemm(prow, PK, emb_w, PK, np, C, PK, e, st);
        k_tok<<<nb(int64_t(T) * C), kT, 0, st>>>(x, cls, pos, np);
        constexpr int GROUP = 3;
        for (int i = 0; i < DEPTH; ++i) {
            layer(blk[i], x, T, hid);
            if (!stop || i % GROUP != GROUP - 1) continue;
            const int g = i / GROUP;
            cudaEvent_t& e = pace[g & 1];
            if (!e) cudaEventCreateWithFlags(&e, cudaEventDisableTiming | cudaEventBlockingSync);
            cudaEventRecord(e, st);
            if (g > 0) cudaEventSynchronize(pace[(g - 1) & 1]);
            if (*stop) return false;
        }
        cudaEventRecord(ev[1], st);
        for (Ada& a : ada) {
            // 요약 머리: 그 선생 cls 토큰 한 행
            if (a.head.O) {
                k_f2h<<<nb(C), kT, 0, st>>>(x + int64_t(a.idx) * C, C, xh);
                run_mlp2(a.head, xh, 1, a.so);
                cudaMemcpyAsync(a.h_so, a.so, size_t(a.head.O) * 4, cudaMemcpyDeviceToHost, st);
            }
            // 패치 머리: 패치 행(attn 판은 사본에 앞 블록을 돌림)
            if (a.feat.O) {
                const float* src = x + int64_t(PRE) * C;
                if (!a.pre.empty()) {
                    cudaMemcpyAsync(xa, src, size_t(np) * C * 4, cudaMemcpyDeviceToDevice, st);
                    for (const Blk& k : a.pre) layer(k, xa, np, hidA);
                    src = xa;
                }
                k_f2h<<<nb(int64_t(np) * C), kT, 0, st>>>(src, int64_t(np) * C, xh);
                run_mlp2(a.feat, xh, np, a.fo);
            }
        }
        cudaEventRecord(ev[2], st);
        got_feat = got_pool = got_h = got_unit = false;
        for (Ada& a : ada) a.got = false;
        return true;
    }
    // 장치 값을 호스트로(run 마다 처음 부를 때만): 패치 출력은 수십 MB 라 쓰는 쪽이 있을 때만 옮김
    const float* fetch(bool& got, float* h, const float* d, size_t n) {
        if (!got) {
            cudaMemcpyAsync(h, d, n * 4, cudaMemcpyDeviceToHost, st);
            got = cudaStreamSynchronize(st) == cudaSuccess;
        }
        return h;
    }
    // 번호 잇기 · 생김새 특징의 바탕(raw)
    const float* src() const { return sel < 0 ? x + int64_t(PRE) * C : ada[sel].fo; }
    // 길이 1 로 한 것과 그 fp16 판 · 기준 칸: 처음 쓸 때 자리를 잡음(분할기는 모은 특징만 써서 필요 없음)
    void unit_feat() {
        if (!feat) feat = dev<float>(size_t(np) * dim);
        if (!got_unit) k_unit<<<np, 256, 0, st>>>(src(), dim, feat);
        got_unit = true;
    }
    void half_feat() {
        if (!feath) {
            feath = dev<half>(size_t(np) * dim);
            ring = dev<half>(size_t(REF) * np * dim);
            cudaMemsetAsync(ring, 0, size_t(REF) * np * dim * 2, st);
        }
        unit_feat();
        if (!got_h) k_f2h<<<nb(int64_t(np) * dim), kT, 0, st>>>(feat, int64_t(np) * dim, feath);
        got_h = true;
    }
};

extern "C" {

// 사진 w × h 를 처리 크기 nw × nh 로(같으면 그대로) 돌린다
PamRadio* pam_radio_create2(int w, int h, int nw, int nh) {
    if (nw < PS || nh < PS || w < 1 || h < 1) return nullptr;
    PamRadio* m = new PamRadio();
    m->w = w, m->h = h, m->nw = nw, m->nh = nh, m->pw = nw / PS, m->ph = nh / PS, m->np = m->pw * m->ph, m->T = PRE + m->np;
    if (cudaStreamCreateWithFlags(&m->st, cudaStreamNonBlocking) != cudaSuccess) {
        delete m;
        return nullptr;
    }
    return m;
}

PamRadio* pam_radio_create(int w, int h) { return pam_radio_create2(w, h, w, h); }

void pam_radio_weight(PamRadio* m, const char* name, int nd, const int64_t* dims, const float* data) {
    HostT t;
    t.dims.assign(dims, dims + nd);
    size_t n = 1;
    for (int i = 0; i < nd; ++i) n *= size_t(dims[i]);
    t.v.assign(data, data + n);
    m->host[name] = std::move(t);
}

static int fail(PamRadio* m, const std::string& e) {
    static thread_local std::string keep;
    keep = e;
    m->err = keep.c_str();
    return -1;
}

int pam_radio_ready(PamRadio* m) {
    try {
        m->load();
        m->ones = m->upf(std::vector<float>(C, 1.f));
        if (m->sel_name[0]) {
            for (size_t i = 0; i < m->ada.size(); ++i)
                if (m->ada[i].name == m->sel_name && m->ada[i].feat.O) m->sel = int(i), m->dim = m->ada[i].feat.O;
            if (m->sel < 0) throw "번호 잇기 특징으로 고른 선생 패치 머리가 없음: " + std::string(m->sel_name);
        }
        if (m->dim > PMAXC) throw std::string("번호 잇기 특징 차원이 4096 을 넘음");
        m->buffers();
        cudaFuncSetAttribute(k_flash<DP, HD>, cudaFuncAttributeMaxDynamicSharedMemorySize, fsm<DP>());
        cudaMemsetAsync(m->rgb, 0, size_t(m->w) * m->h * 3, m->st);
        m->forward();
        if (cudaStreamSynchronize(m->st) != cudaSuccess) throw std::string(cudaGetErrorString(cudaGetLastError()));
    } catch (const std::string& e) {
        return fail(m, e);
    } catch (const char* e) {
        return fail(m, e);
    }
    return 0;
}

const char* pam_radio_error(PamRadio* m) { return m->err; }

// stop: 도는 동안 다른 스레드가 1 로 바꾸면 도중에 멈춤(돌려줌 1, 결과는 쓸 수 없음). null 이면 끝까지
int pam_radio_run(PamRadio* m, const uint8_t* rgb, const uint8_t* stop) {
    cudaMemcpyAsync(m->rgb, rgb, size_t(m->w) * m->h * 3, cudaMemcpyHostToDevice, m->st);
    const bool done = m->forward(stop);
    if (cudaStreamSynchronize(m->st) != cudaSuccess) return fail(m, cudaGetErrorString(cudaGetLastError()));
    if (!done) return 1;
    cudaEventElapsedTime(&m->ms_bb, m->ev[0], m->ev[1]);
    cudaEventElapsedTime(&m->ms_ada, m->ev[1], m->ev[2]);
    return 0;
}

// 마지막 run 의 단계 GPU 시간(ms): [0] 사진 늘리기 · 패치 · 등뼈 27 층, [1] 적응 머리
void pam_radio_timing(PamRadio* m, float* ms2) { ms2[0] = m->ms_bb, ms2[1] = m->ms_ada; }

const float* pam_radio_feat(PamRadio* m) {
    m->unit_feat();
    return m->fetch(m->got_feat, m->h_feat, m->feat, size_t(m->np) * m->dim);
}

// 번호 잇기 · 생김새 특징을 2 × 2 로 모아 길이 1 로 한 것 [ph/2 · pw/2][dim](격자 한 변이 짝수일 때만)
const float* pam_radio_feat_pool(PamRadio* m) {
    if (m->pw % 2 || m->ph % 2) return nullptr;
    if (!m->got_pool) k_pool2<<<m->np / 4, 256, 0, m->st>>>(m->src(), m->pw, m->dim, m->pool);
    return m->fetch(m->got_pool, m->h_pool, m->pool, size_t(m->np / 4) * m->dim);
}

// 번호 잇기 · 생김새 특징 차원(등뼈 1152 또는 고른 선생 패치 머리 출력)
int pam_radio_dim(PamRadio* m) { return m->dim; }

// ready 전에: 번호 잇기 · 생김새 특징을 선생 name 의 패치 머리 출력으로(없으면 ready 가 실패)
void pam_radio_select(PamRadio* m, const char* name) {
    std::strncpy(m->sel_name, name, sizeof(m->sel_name) - 1);
}

// 마지막 run 의 등뼈 패치 토큰(raw) [np][1152]
// 등뼈 패치 토큰은 부를 때만 내려받는다(장치의 x 는 다음 run 까지 그대로, 장면마다 24 MB 복사를 아낌)
float* pam_radio_raw(PamRadio* m) {
    cudaMemcpyAsync(m->h_raw, m->x + int64_t(PRE) * C, size_t(m->np) * C * 4, cudaMemcpyDeviceToHost, m->st);
    cudaStreamSynchronize(m->st);
    return m->h_raw;
}

// 실린 적응 머리(선생) 수 · 이름 · 패치 출력(raw [np][fdim], 없으면 null) · 요약 출력(raw [sdim], 없으면 null)
int pam_radio_adaptors(PamRadio* m) { return int(m->ada.size()); }
const char* pam_radio_adaptor_name(PamRadio* m, int i) { return m->ada[i].name.c_str(); }
int pam_radio_adaptor_fdim(PamRadio* m, int i) { return m->ada[i].feat.O; }
int pam_radio_adaptor_sdim(PamRadio* m, int i) { return m->ada[i].head.O; }
const float* pam_radio_adaptor_feat(PamRadio* m, int i) {
    Ada& a = m->ada[i];
    return a.fo ? m->fetch(a.got, a.h_fo, a.fo, size_t(m->np) * a.feat.O) : nullptr;
}
// 같은 패치 출력의 장치 주소(마지막 run 뒤 다음 run 까지 유효, 장치 연산이 그대로 읽음)
float* pam_radio_adaptor_feat_dev(PamRadio* m, int i) { return m->ada[i].fo; }
float* pam_radio_adaptor_summary(PamRadio* m, int i) { return m->ada[i].h_so; }

int pam_radio_keep(PamRadio* m, int slot) {
    if (slot < 0 || slot >= REF) return fail(m, "기준 칸 번호");
    m->half_feat();
    cudaMemcpyAsync(m->ring + size_t(slot) * m->np * m->dim, m->feath, size_t(m->np) * m->dim * 2, cudaMemcpyDeviceToDevice, m->st);
    return 0;
}

int pam_radio_prop(PamRadio* m, int nref, int r) {
    if (nref < 1 || nref > REF) return fail(m, "기준 칸 개수(1-2)");
    m->half_feat();
    k_prop<<<m->np, PT, 0, m->st>>>(m->feath, m->ring, m->dim, nref, m->pw, m->ph, r, m->pi, m->ps);
    cudaMemcpyAsync(m->h_pi, m->pi, size_t(m->np) * TOPK * 4, cudaMemcpyDeviceToHost, m->st);
    cudaMemcpyAsync(m->h_ps, m->ps, size_t(m->np) * TOPK * 4, cudaMemcpyDeviceToHost, m->st);
    if (cudaStreamSynchronize(m->st) != cudaSuccess) return fail(m, cudaGetErrorString(cudaGetLastError()));
    return 0;
}

int* pam_radio_top_i(PamRadio* m) { return m->h_pi; }
float* pam_radio_top_s(PamRadio* m) { return m->h_ps; }

void pam_radio_destroy(PamRadio* m) {
    if (!m) return;
    cudaStreamSynchronize(m->st);
    for (void* p : m->allocs) cudaFree(p);
    for (auto e : m->ev)
        if (e) cudaEventDestroy(e);
    for (auto e : m->pace)
        if (e) cudaEventDestroy(e);
    if (m->h_feat) cudaFreeHost(m->h_feat);
    if (m->h_pool) cudaFreeHost(m->h_pool);
    if (m->h_ps) cudaFreeHost(m->h_ps);
    if (m->h_pi) cudaFreeHost(m->h_pi);
    if (m->h_raw) cudaFreeHost(m->h_raw);
    for (Ada& a : m->ada) {
        if (a.h_fo) cudaFreeHost(a.h_fo);
        if (a.h_so) cudaFreeHost(a.h_so);
    }
    cudaStreamDestroy(m->st);
    delete m;
}

}  // extern "C"
