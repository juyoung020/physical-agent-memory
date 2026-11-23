#include "engine.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>

namespace d3 {

namespace {
// 4x4 행 우선 강체 변환 역
void inv_rigid(const double* A, double* B) {
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) B[i * 4 + j] = A[j * 4 + i];
  for (int i = 0; i < 3; ++i) B[i * 4 + 3] = -(B[i * 4 + 0] * A[3] + B[i * 4 + 1] * A[7] + B[i * 4 + 2] * A[11]);
  B[12] = B[13] = B[14] = 0, B[15] = 1;
}
void mul44(const double* A, const double* B, double* C) {
  for (int i = 0; i < 4; ++i)
    for (int j = 0; j < 4; ++j) {
      double s = 0;
      for (int k = 0; k < 4; ++k) s += A[i * 4 + k] * B[k * 4 + j];
      C[i * 4 + j] = s;
    }
}
// 대칭 3x3 고윳값(Jacobi)
void sym_eig3(double a[9], double ev[3]) {
  for (int it = 0; it < 50; ++it) {
    double off = a[1] * a[1] + a[2] * a[2] + a[5] * a[5];
    if (off < 1e-30) break;
    for (int p = 0; p < 2; ++p)
      for (int q = p + 1; q < 3; ++q) {
        const double apq = a[p * 3 + q];
        if (std::fabs(apq) < 1e-300) continue;
        const double th = (a[q * 3 + q] - a[p * 3 + p]) / (2 * apq);
        const double t = (th >= 0 ? 1 : -1) / (std::fabs(th) + std::sqrt(th * th + 1));
        const double c = 1 / std::sqrt(t * t + 1), s = t * c;
        for (int k = 0; k < 3; ++k) {  // A = Jᵀ A J
          const double akp = a[k * 3 + p], akq = a[k * 3 + q];
          a[k * 3 + p] = c * akp - s * akq;
          a[k * 3 + q] = s * akp + c * akq;
        }
        for (int k = 0; k < 3; ++k) {
          const double apk = a[p * 3 + k], aqk = a[q * 3 + k];
          a[p * 3 + k] = c * apk - s * aqk;
          a[q * 3 + k] = s * apk + c * aqk;
        }
      }
  }
  ev[0] = a[0], ev[1] = a[4], ev[2] = a[8];
}
}  // namespace

void quat_to_mat(const double q[4], double R[9]) {
  const double i = q[0], j = q[1], k = q[2], r = q[3];
  const double s = 2.0 / (i * i + j * j + k * k + r * r);
  R[0] = 1 - s * (j * j + k * k), R[1] = s * (i * j - k * r), R[2] = s * (i * k + j * r);
  R[3] = s * (i * j + k * r), R[4] = 1 - s * (i * i + k * k), R[5] = s * (j * k - i * r);
  R[6] = s * (i * k - j * r), R[7] = s * (j * k + i * r), R[8] = 1 - s * (i * i + j * j);
}

void mat_to_quat(const double R[9], double q[4]) {
  const double m00 = R[0], m01 = R[1], m02 = R[2], m10 = R[3], m11 = R[4], m12 = R[5], m20 = R[6], m21 = R[7], m22 = R[8];
  const double t[4] = {1 + m00 + m11 + m22, 1 + m00 - m11 - m22, 1 - m00 + m11 - m22, 1 - m00 - m11 + m22};
  double qa[4];
  for (int i = 0; i < 4; ++i) qa[i] = t[i] > 0 ? std::sqrt(t[i]) : 0;
  const double cand[4][4] = {{qa[0] * qa[0], m21 - m12, m02 - m20, m10 - m01},
                             {m21 - m12, qa[1] * qa[1], m10 + m01, m02 + m20},
                             {m02 - m20, m10 + m01, qa[2] * qa[2], m12 + m21},
                             {m10 - m01, m20 + m02, m21 + m12, qa[3] * qa[3]}};
  int b = 0;
  for (int i = 1; i < 4; ++i)
    if (qa[i] > qa[b]) b = i;
  const double den = 2.0 * std::max(qa[b], 0.1);
  const double rijk[4] = {cand[b][0] / den, cand[b][1] / den, cand[b][2] / den, cand[b][3] / den};
  q[0] = rijk[1], q[1] = rijk[2], q[2] = rijk[3], q[3] = rijk[0];
  if (q[3] < 0)
    for (int i = 0; i < 4; ++i) q[i] = -q[i];
}

PoseNorm normalize_poses(int n, const float* K, const float* Twc, int w, int h, int W, int H) {
  PoseNorm out;
  std::vector<double> ext(size_t(n) * 16), c2w0(16), en(size_t(n) * 16), c2w(size_t(n) * 16);
  for (int i = 0; i < n; ++i) {
    double T[16];
    for (int k = 0; k < 16; ++k) T[k] = Twc[i * 16 + k];
    inv_rigid(T, &ext[i * 16]);  // w2c
  }
  inv_rigid(&ext[0], c2w0.data());
  std::vector<double> dist(n);
  for (int i = 0; i < n; ++i) {
    mul44(&ext[i * 16], c2w0.data(), &en[i * 16]);
    inv_rigid(&en[i * 16], &c2w[i * 16]);
    const double* t = &c2w[i * 16];
    dist[i] = std::sqrt(t[3] * t[3] + t[7] * t[7] + t[11] * t[11]);
  }
  std::vector<double> sd = dist;
  std::sort(sd.begin(), sd.end());
  out.median = std::max(sd[(n - 1) / 2], 0.1);  // torch.median: 아래쪽 중앙값
  out.enc.resize(size_t(n) * 9);
  for (int i = 0; i < n; ++i) {
    double* e = &en[i * 16];
    e[3] /= out.median, e[7] /= out.median, e[11] /= out.median;
    double cw[16];
    inv_rigid(e, cw);
    const double R[9] = {cw[0], cw[1], cw[2], cw[4], cw[5], cw[6], cw[8], cw[9], cw[10]};
    double q[4];
    mat_to_quat(R, q);
    const double fx = K[i * 9 + 0] * double(W) / w, fy = K[i * 9 + 4] * double(H) / h;
    float* o = &out.enc[size_t(i) * 9];
    o[0] = float(cw[3]), o[1] = float(cw[7]), o[2] = float(cw[11]);
    for (int k = 0; k < 4; ++k) o[3 + k] = float(q[k]);
    o[7] = float(2 * std::atan((H / 2.0) / fy));
    o[8] = float(2 * std::atan((W / 2.0) / fx));
  }
  return out;
}

int select_views(int n, const float* T, const float* speed, int target, int k, const SelectOpts& o, int* out) {
  D3_CHECK(target >= 0 && target < n && k >= 1, "select_views: target %d / %d, k %d", target, n, k);
  auto c = [&](int i, int a) { return double(T[i * 16 + a * 4 + 3]); };
  auto dist = [&](int i, int j) {
    double s = 0;
    for (int a = 0; a < 3; ++a) s += (c(i, a) - c(j, a)) * (c(i, a) - c(j, a));
    return std::sqrt(s);
  };
  const double cmin = std::cos(double(o.max_angle_deg) * M_PI / 180.0);
  std::vector<int> cand;
  for (int i = 0; i < n; ++i) {
    if (i == target || (speed && speed[i] > o.max_speed) || dist(i, target) > o.max_dist) continue;
    double cs = 0;  // 광축(OpenCV z = 회전 행렬 셋째 열) 사이 cos
    for (int a = 0; a < 3; ++a) cs += double(T[i * 16 + a * 4 + 2]) * T[target * 16 + a * 4 + 2];
    if (cs >= cmin) cand.push_back(i);
  }
  int m = 0;
  out[m++] = target;
  while (m < k && !cand.empty()) {
    int bi = -1;
    double bd = -1;
    for (size_t j = 0; j < cand.size(); ++j) {
      double d = 1e30;
      for (int q = 0; q < m; ++q) d = std::min(d, dist(cand[j], out[q]));
      if (d > bd) bd = d, bi = int(j);
    }
    if (bd < o.min_baseline) break;
    out[m++] = cand[bi];
    cand.erase(cand.begin() + bi);
  }
  return m;
}

double umeyama_scale(int n, const double* x, const double* y) {
  if (n < 2) return -1;
  double mx[3] = {0, 0, 0}, my[3] = {0, 0, 0};
  for (int i = 0; i < n; ++i)
    for (int k = 0; k < 3; ++k) mx[k] += x[i * 3 + k] / n, my[k] += y[i * 3 + k] / n;
  double sx = 0, S[9] = {0};
  for (int i = 0; i < n; ++i) {
    double dx[3], dy[3];
    for (int k = 0; k < 3; ++k) dx[k] = x[i * 3 + k] - mx[k], dy[k] = y[i * 3 + k] - my[k];
    for (int a = 0; a < 3; ++a) {
      sx += dx[a] * dx[a] / n;
      for (int b = 0; b < 3; ++b) S[a * 3 + b] += dy[a] * dx[b] / n;
    }
  }
  if (sx < 1e-12) return -1;
  // 특잇값 = sqrt(eig(SᵀS)), det(S) < 0 이면 가장 작은 값의 부호를 뒤집음(Umeyama)
  double M[9];
  for (int a = 0; a < 3; ++a)
    for (int b = 0; b < 3; ++b) {
      double s = 0;
      for (int k = 0; k < 3; ++k) s += S[k * 3 + a] * S[k * 3 + b];
      M[a * 3 + b] = s;
    }
  double ev[3];
  sym_eig3(M, ev);
  double sv[3];
  for (int k = 0; k < 3; ++k) sv[k] = std::sqrt(std::max(ev[k], 0.0));
  std::sort(sv, sv + 3);
  const double det = S[0] * (S[4] * S[8] - S[5] * S[7]) - S[1] * (S[3] * S[8] - S[5] * S[6]) + S[2] * (S[3] * S[7] - S[4] * S[6]);
  const double tr = sv[2] + sv[1] + (det < 0 ? -sv[0] : sv[0]);
  return tr / sx;
}

Engine::Engine(const std::string& dir, int in_w, int in_h, int max_views, int slots, bool graphs, int proc_res,
               const Allocator& al)
    : in_w_(in_w), in_h_(in_h), slots_(slots), maxB_(max_views), graphs_(graphs) {
  D3_CUDA(cudaStreamCreateWithFlags(&st_, cudaStreamNonBlocking));
  mem_.al = al;
  mem_.st = st_;
  // 공식 upper_bound_resize(긴 변 proc_res, 기본 504) + 각 변을 가까운 14 의 배수로
  const double s = double(proc_res) / std::max(in_w, in_h);
  int w = std::max(1, int(std::lround(in_w * s))), h = std::max(1, int(std::lround(in_h * s)));
  auto near14 = [](int x) {
    const int d = x / 14 * 14, u = d + 14;
    return std::abs(u - x) <= std::abs(x - d) ? u : d;
  };
  net_.init(dir, near14(h), near14(w), max_views, st_, al);
  const int H = net_.H(), W = net_.W();
  ring_ = mem_.get<half>(size_t(slots) * H * W * 3);
  stage_ = mem_.get<uint8_t>(size_t(in_w) * in_h * 3);
  D3_CUDA(cudaMallocHost(&pinned_, size_t(in_w) * in_h * 3));
  D3_CUDA(cudaMallocHost(&pin_pose_, size_t(max_views) * 9 * sizeof(float)));
  out_depth_ = mem_.get<float>(size_t(max_views) * in_w * in_h);
  out_conf_ = mem_.get<float>(size_t(max_views) * in_w * in_h);
  dK_ = mem_.get<float>(size_t(max_views) * 9);
  dT_ = mem_.get<float>(size_t(max_views) * 16);
  D3_CUDA(cudaEventCreate(&e0_));
  D3_CUDA(cudaEventCreate(&e1_));
}

Engine::~Engine() {
  for (auto& g : graphs_by_)
    if (g.second) cudaGraphExecDestroy(g.second);
  if (g_enc_) cudaGraphExecDestroy(g_enc_);
  if (pinned_) cudaFreeHost(pinned_);
  if (pin_pose_) cudaFreeHost(pin_pose_);
  mem_.free_all();
  net_.release();
  cudaEventDestroy(e0_);
  cudaEventDestroy(e1_);
  if (st_) cudaStreamDestroy(st_);
}

size_t Engine::device_bytes() const { return mem_.bytes + net_.bytes(); }

void Engine::put(int slot, const uint8_t* rgb) {
  D3_CHECK(slot >= 0 && slot < slots_, "slot %d", slot);
  const size_t n = size_t(in_w_) * in_h_ * 3;
  std::memcpy(pinned_, rgb, n);
  D3_CUDA(cudaMemcpyAsync(stage_, pinned_, n, cudaMemcpyHostToDevice, st_));
  preprocess(stage_, in_w_, in_h_, ring_ + size_t(slot) * net_.H() * net_.W() * 3, net_.W(), net_.H(), st_);
  D3_CUDA(cudaStreamSynchronize(st_));  // pinned_ 재사용
}

void Engine::put_device(int slot, const uint8_t* rgb, size_t pitch) {
  D3_CHECK(slot >= 0 && slot < slots_, "slot %d", slot);
  const uint8_t* src = rgb;
  if (pitch != size_t(in_w_) * 3) {
    D3_CUDA(cudaMemcpy2DAsync(stage_, size_t(in_w_) * 3, rgb, pitch, size_t(in_w_) * 3, in_h_, cudaMemcpyDeviceToDevice, st_));
    src = stage_;
  }
  preprocess(src, in_w_, in_h_, ring_ + size_t(slot) * net_.H() * net_.W() * 3, net_.W(), net_.H(), st_);
}

RunInfo Engine::run(int n, const int* slots, const float* K, const float* Twc, bool cam) {
  D3_CHECK(n >= 1 && n <= maxB_, "n=%d", n);
  RunInfo info;
  const auto t0 = std::chrono::steady_clock::now();
  const int H = net_.H(), W = net_.W();
  const size_t img = size_t(H) * W * 3;
  PoseNorm pn = normalize_poses(n, K, Twc, in_w_, in_h_, W, H);
  info.scale_median = pn.median;
  std::memcpy(pin_pose_, pn.enc.data(), pn.enc.size() * 4);
  D3_CUDA(cudaEventRecord(e0_, st_));
  D3_CUDA(cudaMemcpyAsync(net_.pose_in_, pin_pose_, pn.enc.size() * 4, cudaMemcpyHostToDevice, st_));
  for (int i = 0; i < n; ++i) {
    D3_CHECK(slots[i] >= 0 && slots[i] < slots_, "slot %d", slots[i]);
    D3_CUDA(cudaMemcpyAsync(net_.img_ + i * img, ring_ + size_t(slots[i]) * img, img * sizeof(half), cudaMemcpyDeviceToDevice, st_));
  }
  int launches = 2 + n;
  if (graphs_) {
    auto key = std::make_tuple(n, cam, n);
    auto it = graphs_by_.find(key);
    if (it == graphs_by_.end()) it = graphs_by_.emplace(key, nullptr).first;
    launch(it->second, [&] { net_.forward(n, cam); });
    launches += 1;
  } else {
    net_.forward(n, cam);
  }
  finish_scale(n, Twc, info);
  resize_out(net_.depth_, n, H, W, out_depth_, in_h_, in_w_, float(info.scale), st_);
  resize_out(net_.conf_, n, H, W, out_conf_, in_h_, in_w_, 1.f, st_);
  launches += 3;
  D3_CUDA(cudaEventRecord(e1_, st_));
  D3_CUDA(cudaEventSynchronize(e1_));
  D3_CUDA(cudaEventElapsedTime(&info.gpu_ms, e0_, e1_));
  info.wall_ms = float(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
  info.launches = launches;
  lastK_.assign(K, K + n * 9);
  lastT_.assign(Twc, Twc + n * 16);
  return info;
}

void Engine::launch(cudaGraphExec_t& ge, const std::function<void()>& work) {
  if (!ge) {
    cudaGraph_t g;
    D3_CUDA(cudaStreamBeginCapture(st_, cudaStreamCaptureModeThreadLocal));
    work();
    D3_CUDA(cudaStreamEndCapture(st_, &g));
    size_t nodes = 0;
    D3_CUDA(cudaGraphGetNodes(g, nullptr, &nodes));
    graph_nodes_ = int(nodes);
    D3_CUDA(cudaGraphInstantiate(&ge, g, 0));
    cudaGraphDestroy(g);
  }
  D3_CUDA(cudaGraphLaunch(ge, st_));
}

// 신경망 카메라 → 크기(작은 D2H 하나). 시점 2 장 이상 Umeyama, 아니면 마지막 크기(없으면 입력 중앙 거리)
void Engine::finish_scale(int n, const float* Twc, RunInfo& info) {
  net_.decode_pose(n, info.pose_enc);
  std::vector<double> est(size_t(n) * 3), ref(size_t(n) * 3);
  for (int i = 0; i < n; ++i) {
    for (int k = 0; k < 3; ++k) est[i * 3 + k] = info.pose_enc[i * 9 + k];
    ref[i * 3 + 0] = Twc[i * 16 + 3], ref[i * 3 + 1] = Twc[i * 16 + 7], ref[i * 3 + 2] = Twc[i * 16 + 11];
  }
  info.scale_umeyama = n >= 2 ? umeyama_scale(n, est.data(), ref.data()) : -1;
  if (scale_mode == kUmeyama && info.scale_umeyama > 0) info.scale = last_scale_ = info.scale_umeyama;
  else if (scale_mode == kUmeyama && last_scale_ > 0) info.scale = last_scale_;
  else info.scale = info.scale_median;
}

void Engine::stream_reset() {
  kage_.assign(slots_, -1);
  last_scale_ = -1;
}

StepInfo Engine::step(const uint8_t* rgb_host, const uint8_t* rgb_dev, size_t pitch, const float* Kc, const float* Tc, int k) {
  StepInfo si;
  const auto t0 = std::chrono::steady_clock::now();
  const int H = net_.H(), W = net_.W(), T = net_.tokens(), C = net_.cfg().C;
  k = std::max(1, std::min(k, std::min(maxB_, 16)));
  if (!kc_) {
    kc_ = mem_.get<float>(size_t(slots_) * T * C);
    xcur_ = mem_.get<float>(size_t(T) * C);
    kK_.resize(slots_), kT_.resize(slots_);
    stream_reset();
  }
  D3_CUDA(cudaEventRecord(e0_, st_));
  // 1) 현재 사진 → stage_
  const size_t n8 = size_t(in_w_) * in_h_ * 3;
  if (rgb_host) {
    D3_CUDA(cudaStreamSynchronize(st_));
    std::memcpy(pinned_, rgb_host, n8);
    D3_CUDA(cudaMemcpyAsync(stage_, pinned_, n8, cudaMemcpyHostToDevice, st_));
  } else {
    D3_CUDA(cudaMemcpy2DAsync(stage_, size_t(in_w_) * 3, rgb_dev, pitch, size_t(in_w_) * 3, in_h_, cudaMemcpyDeviceToDevice, st_));
  }
  int launches = 1;
  // 2) 현재 사진만 인코딩(전처리 + 시점별 블록) → x_ 첫 장, xcur_ 에 사본
  auto enc = [&] {
    preprocess(stage_, in_w_, in_h_, net_.img_, W, H, st_);
    net_.forward_pre(1);
    D3_CUDA(cudaMemcpyAsync(xcur_, net_.x_, size_t(T) * C * 4, cudaMemcpyDeviceToDevice, st_));
  };
  if (graphs_) launch(g_enc_, enc);
  else enc();
  ++launches;
  // 3) 링에서 키프레임 고르기(현재 = 후보 0)
  std::vector<int> cand_slot{-1};
  std::vector<float> Tall(Tc, Tc + 16);
  for (int s = 0; s < slots_; ++s)
    if (kage_[s] >= 0) {
      cand_slot.push_back(s);
      Tall.insert(Tall.end(), kT_[s].begin(), kT_[s].end());
    }
  si.ring = int(cand_slot.size()) - 1;
  std::vector<int> pick(k);
  const int n = select_views(int(cand_slot.size()), Tall.data(), nullptr, 0, k, stream_opts.sel, pick.data());
  std::vector<float> Kn(size_t(n) * 9), Tn(size_t(n) * 16);
  std::copy(Kc, Kc + 9, Kn.begin());
  std::copy(Tc, Tc + 16, Tn.begin());
  for (int i = 1; i < n; ++i) {
    const int s = cand_slot[pick[i]];
    si.used[i - 1] = s;
    std::copy(kK_[s].begin(), kK_[s].end(), Kn.begin() + i * 9);
    std::copy(kT_[s].begin(), kT_[s].end(), Tn.begin() + i * 16);
    D3_CUDA(cudaMemcpyAsync(net_.x_ + size_t(i) * T * C, kc_ + size_t(s) * T * C, size_t(T) * C * 4, cudaMemcpyDeviceToDevice, st_));
    ++launches;
  }
  si.views = n;
  // 4) 교차 시점 단계 + 현재 사진의 머리
  PoseNorm pn = normalize_poses(n, Kn.data(), Tn.data(), in_w_, in_h_, W, H);
  si.run.scale_median = pn.median;
  std::memcpy(pin_pose_, pn.enc.data(), pn.enc.size() * 4);
  D3_CUDA(cudaMemcpyAsync(net_.pose_in_, pin_pose_, pn.enc.size() * 4, cudaMemcpyHostToDevice, st_));
  ++launches;
  if (graphs_) {
    auto key = std::make_tuple(n, true, 1);
    auto it = graphs_by_.find(key);
    if (it == graphs_by_.end()) it = graphs_by_.emplace(key, nullptr).first;
    launch(it->second, [&] { net_.forward_from(n, true, 1); });
  } else {
    net_.forward_from(n, true, 1);
  }
  ++launches;
  finish_scale(n, Tn.data(), si.run);
  resize_out(net_.depth_, 1, H, W, out_depth_, in_h_, in_w_, float(si.run.scale), st_);
  resize_out(net_.conf_, 1, H, W, out_conf_, in_h_, in_w_, 1.f, st_);
  launches += 2;
  // 5) 새 키프레임인가: 링의 모든 키프레임과 거리 ≥ kf_min_dist 이거나 광축 각 ≥ kf_min_angle
  bool novel = true;
  const double cmin = std::cos(double(stream_opts.kf_min_angle_deg) * M_PI / 180.0);
  for (int s = 0; s < slots_ && novel; ++s) {
    if (kage_[s] < 0) continue;
    double d = 0, cs = 0;
    for (int a = 0; a < 3; ++a) {
      const double dd = double(Tc[a * 4 + 3]) - kT_[s][a * 4 + 3];
      d += dd * dd;
      cs += double(Tc[a * 4 + 2]) * kT_[s][a * 4 + 2];
    }
    if (std::sqrt(d) < stream_opts.kf_min_dist && cs > cmin) novel = false;
  }
  if (novel) {
    int s = 0;
    for (int i = 1; i < slots_; ++i)
      if (kage_[i] < kage_[s]) s = i;  // 빈 칸(-1) 먼저, 아니면 가장 오래된 칸
    D3_CUDA(cudaMemcpyAsync(kc_ + size_t(s) * T * C, xcur_, size_t(T) * C * 4, cudaMemcpyDeviceToDevice, st_));
    ++launches;
    std::copy(Kc, Kc + 9, kK_[s].begin());
    std::copy(Tc, Tc + 16, kT_[s].begin());
    kage_[s] = tick_;
    si.keyframe = s;
  }
  ++tick_;
  D3_CUDA(cudaEventRecord(e1_, st_));
  D3_CUDA(cudaEventSynchronize(e1_));
  D3_CUDA(cudaEventElapsedTime(&si.run.gpu_ms, e0_, e1_));
  si.run.wall_ms = float(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
  si.run.launches = launches;
  lastK_.assign(Kc, Kc + 9);
  lastT_.assign(Tc, Tc + 16);
  return si;
}

float* Engine::points(int n) {
  D3_CHECK(int(lastK_.size()) >= n * 9, "points before run");
  if (!out_pts_) out_pts_ = mem_.get<float>(size_t(maxB_) * in_w_ * in_h_ * 3);
  D3_CUDA(cudaMemcpyAsync(dK_, lastK_.data(), n * 9 * 4, cudaMemcpyHostToDevice, st_));
  D3_CUDA(cudaMemcpyAsync(dT_, lastT_.data(), n * 16 * 4, cudaMemcpyHostToDevice, st_));
  unproject(out_depth_, n, in_h_, in_w_, dK_, dT_, out_pts_, st_);
  D3_CUDA(cudaStreamSynchronize(st_));
  return out_pts_;
}

}  // namespace d3
