// 번호 잇기만 따로(호스트가 준 패치 특징으로): 분할기 RADIO(1152² → 72 × 72)의 특징을 2 × 2 로 모은 36 × 36 격자에서 이웃 위 5 개.
// 특징은 fp16 으로 올려 두고 기준 칸 2 개(마지막 키프레임 · 앞 장면)와 견준다(vit.cuh k_prop).
#include <cstring>
#include <string>
#include <vector>

#include "vit.cuh"

using namespace pam::vit;

namespace {
constexpr int kT = 256;
inline unsigned nb(int64_t n) { return unsigned((n + kT - 1) / kT); }
__global__ void k_f2h_p(const float* a, int64_t n, half* b) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) b[i] = __float2half_rn(a[i]);
}
}  // namespace

struct PamProp {
    int pw, ph, np, dim;
    cudaStream_t st;
    float* fin = nullptr;
    half *cur = nullptr, *ring = nullptr;
    int* pi = nullptr;
    float* ps = nullptr;
    int* h_pi = nullptr;
    float* h_ps = nullptr;
};

extern "C" {

// 패치 격자 pw × ph, 특징 차원 dim(4096 이하)
PamProp* pam_prop_create(int pw, int ph, int dim) {
    if (pw < 1 || ph < 1 || dim < 2 || dim > PMAXC || dim % 2) return nullptr;
    PamProp* m = new PamProp();
    m->pw = pw, m->ph = ph, m->np = pw * ph, m->dim = dim;
    const size_t n = size_t(m->np) * dim;
    bool ok = cudaStreamCreateWithFlags(&m->st, cudaStreamNonBlocking) == cudaSuccess && cudaMalloc(&m->fin, n * 4) == cudaSuccess &&
              cudaMalloc(&m->cur, n * 2) == cudaSuccess && cudaMalloc(&m->ring, 2 * n * 2) == cudaSuccess && cudaMalloc(&m->pi, size_t(m->np) * TOPK * 4) == cudaSuccess &&
              cudaMalloc(&m->ps, size_t(m->np) * TOPK * 4) == cudaSuccess && cudaHostAlloc(&m->h_pi, size_t(m->np) * TOPK * 4, 0) == cudaSuccess &&
              cudaHostAlloc(&m->h_ps, size_t(m->np) * TOPK * 4, 0) == cudaSuccess;
    if (!ok) return nullptr;
    cudaMemset(m->ring, 0, 2 * n * 2);
    return m;
}

// 지금 장면 특징(호스트, 길이 1, [np][dim]) 올리기 → 기준 칸 0 ..< nref 와 반경 r 안 위 5(nref = 0 이면 견주지 않음) → 기준 칸 갱신(key 면 두 칸, 아니면 칸 1)
int pam_prop_step(PamProp* m, const float* feat, int nref, int r, int key) {
    const size_t n = size_t(m->np) * m->dim;
    cudaMemcpyAsync(m->fin, feat, n * 4, cudaMemcpyHostToDevice, m->st);
    k_f2h_p<<<nb(int64_t(n)), kT, 0, m->st>>>(m->fin, int64_t(n), m->cur);
    if (nref > 0) {
        k_prop<<<m->np, PT, 0, m->st>>>(m->cur, m->ring, m->dim, nref, m->pw, m->ph, r, m->pi, m->ps);
        cudaMemcpyAsync(m->h_pi, m->pi, size_t(m->np) * TOPK * 4, cudaMemcpyDeviceToHost, m->st);
        cudaMemcpyAsync(m->h_ps, m->ps, size_t(m->np) * TOPK * 4, cudaMemcpyDeviceToHost, m->st);
    }
    if (key) cudaMemcpyAsync(m->ring, m->cur, n * 2, cudaMemcpyDeviceToDevice, m->st);
    cudaMemcpyAsync(m->ring + n, m->cur, n * 2, cudaMemcpyDeviceToDevice, m->st);
    return cudaStreamSynchronize(m->st) == cudaSuccess ? 0 : -1;
}

int* pam_prop_top_i(PamProp* m) { return m->h_pi; }
float* pam_prop_top_s(PamProp* m) { return m->h_ps; }

void pam_prop_destroy(PamProp* m) {
    if (!m) return;
    cudaStreamSynchronize(m->st);
    cudaFree(m->fin), cudaFree(m->cur), cudaFree(m->ring), cudaFree(m->pi), cudaFree(m->ps);
    if (m->h_pi) cudaFreeHost(m->h_pi);
    if (m->h_ps) cudaFreeHost(m->h_ps);
    cudaStreamDestroy(m->st);
    delete m;
}

}  // extern "C"
