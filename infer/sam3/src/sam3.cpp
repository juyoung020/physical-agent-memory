#include "sam3.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>

#include "pam/ops.hpp"

namespace sam3 {

static float sig(float x) { return 1.f / (1.f + std::exp(-x)); }
static double now_ms() {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

Sam3::Sam3(const std::string& dir, const Options& o) : o_(o) {
  g_acc16 = o.f16_accum;
  if (o_.img != 1008) o_.tracker = false;  // 작은 입력은 검출 전용
  NetOpts no;
  no.max_prompts = o.max_prompts;
  no.max_objs = o.max_objs;
  no.work_mb = o.work_mb;
  no.img = o.img;
  net_ = std::make_unique<Net>(dir, no, st_);
  tok_ = std::make_unique<Tokenizer>(dir);
  const int OB = o.max_objs, NP = o.max_prompts;
  // 추적기 버퍼는 추적기를 켰을 때만(검출 · 점 격자만 쓰면 max_objs 만큼 마스크 디코더 묶음만 키움)
  const int TB = o_.tracker ? OB : 0;
  const size_t slot = size_t(kTok) * 64;
  const int nslots = o_.tracker ? o.max_tracks * (4 + o.num_maskmem) : 0;
  const int nk_max = 80 + 10 * kTok;
  size_t need = size_t(text_cap_) * kT * 256 * 2 + nslots * slot * 2 + (o_.tracker ? 7 * slot * 2 : 0) + (size_t(8) << 20) +
                size_t(NP) * kP * 256 * 2 + NP * kP * 6 + 512 + size_t(std::max(max_out_, OB)) * 82944 * 4 +
                size_t(TB) * 1008 * 1008 * 4 + size_t(TB) * 1152 * 1152 * 4 + size_t(16) * 1280 * 720 + kQ * 4 + kQ * 256 * 2 +
                size_t(TB) * nk_max * 64 * 2 * 2 + size_t(TB) * kTok * 256 * 2 * 2 + size_t(TB) * kTok * 64 * 2 + size_t(TB) * 82944 * 4 + TB * 4 +
                size_t(kTok) * 1024 * 4 + size_t(kAmgPts) * 8 * 256 * 2 + size_t(kTok) * 256 * 2 + size_t(OB) * 8 * 256 * 2 +
                size_t(OB) * 100 + size_t(kAmgPts) * 112 +
                (size_t(16) << 20);
  arena_.init(need, st_);
  text_pool_ = arena_.get<__half>(size_t(text_cap_) * kT * 256);
  slots_ = arena_.get<__half>(nslots * slot);
  for (int i = nslots - 1; i >= 0; --i) free_slots_.push_back(i);
  if (o_.tracker) {
    auto sp = sine_pos(72, 72, 32);
    std::vector<uint16_t> h(7 * slot);
    for (int t = 0; t < 7; ++t)
      for (size_t i = 0; i < slot; ++i) h[t * slot + i] = f2h(sp[i] + net_->mem_tpos[t * 64 + i % 64]);
    posT_ = arena_.get<__half>(7 * slot);
    S3_CUDA(cudaMemcpyAsync(posT_, h.data(), h.size() * 2, cudaMemcpyHostToDevice, st_.get()));
  }
  rgb_cap_ = size_t(8) << 20;
  rgb_ = arena_.get<uint8_t>(rgb_cap_);
  tbuf_ = arena_.get<__half>(size_t(NP) * kP * 256);
  geo_ = arena_.get<__half>(256);
  tbias_ = arena_.get<__half>(NP * kP);
  tvalid_ = arena_.get<float>(NP * kP);
  lr_ = arena_.get<float>(size_t(std::max(max_out_, OB)) * 82944);
  m1008_ = arena_.get<float>(size_t(TB) * 1008 * 1008);
  m1152_ = arena_.get<float>(size_t(TB) * 1152 * 1152);
  mout_ = arena_.get<uint8_t>(size_t(16) * 1280 * 720);
  idx_ = arena_.get<int>(kQ);
  rows_ = arena_.get<__half>(kQ * 256);
  mem_in_ = arena_.get<__half>(size_t(TB) * nk_max * 64);
  mpos_in_ = arena_.get<__half>(size_t(TB) * nk_max * 64);
  pix_ = arena_.get<__half>(size_t(TB) * kTok * 256);
  dense_ = arena_.get<__half>(size_t(TB) * kTok * 256);
  mem_out_ = arena_.get<__half>(size_t(TB) * kTok * 64);
  bin_ = arena_.get<float>(size_t(TB) * 82944);
  noobj_d_ = arena_.get<int>(TB);
  feat_ = arena_.get<float>(size_t(kTok) * 1024);
  grid_tok_ = arena_.get<__half>(size_t(kAmgPts) * 8 * 256);
  amg_emb_ = arena_.get<__half>(size_t(kTok) * 256);
  ptok_ = arena_.get<__half>(size_t(OB) * 8 * 256);
  pt_sel_ = arena_.get<int>(OB + 1);
  pt_st_ = arena_.get<int>(size_t(OB) * 4 * 6);
  amg_st_ = arena_.get<int>(size_t(kAmgPts) * 4 * 6);
  amg_iou_ = arena_.get<float>(size_t(kAmgPts) * 4);
  S3_CUDA(cudaStreamSynchronize(st_.get()));
  // 글 프롬프트가 없으면(max_prompts 0: 등뼈 특징 → 점 격자만) SAM 3 비전 등뼈 · 글 인코더 · 검출기 가중치를 올리지 않음(처음 쓸 때 올림)
  if (o.max_prompts > 0) warmup();
}

// 시작할 때 한 번: 빈 사진으로 모든 단계를 돌려 가중치를 다 올리고(이후 프레임 중 할당 없음) 커널 설정을 마침
void Sam3::warmup() {
  const int w = 640, h = 480;
  S3_CUDA(cudaMemsetAsync(rgb_, 127, size_t(w) * h * 3, st_.get()));
  run_vision(rgb_, w, h, true, net_->grid() == 72);
  ensure_text({"object"});
  net_->geo_token(geo_);
  fill_prompts({&text_["object"]});
  net_->detect(1, tbuf_, tbias_, tvalid_);
  net_->detect_masks(0, tbuf_, tbias_);
  if (net_->grid() != 72 || !o_.tracker) {
    S3_CUDA(cudaStreamSynchronize(st_.get()));
    return;
  }
  std::vector<std::vector<float>> m(1, std::vector<float>(82944, 0.f));
  for (int y = 100; y < 180; ++y)
    for (int x = 100; x < 180; ++x) m[0][y * 288 + x] = 1.f;
  std::vector<int> ids;
  track_seed(rgb_, w, h, m, ids);
  std::vector<std::vector<float>> lg;
  std::vector<float> ob;
  track_step(rgb_, w, h, lg, ob);
  reset_tracks();
  frame_ = 0;
  next_id_ = 1;
  S3_CUDA(cudaStreamSynchronize(st_.get()));
}
Sam3::~Sam3() {
  for (auto e : pace_)
    if (e) cudaEventDestroy(e);
}

size_t Sam3::gpu_bytes() const { return net_->weight_bytes() + net_->work().cap() + arena_.cap(); }

int Sam3::alloc_slot() {
  S3_CHECK(!free_slots_.empty(), "tracker memory slots exhausted");
  const int s = free_slots_.back();
  free_slots_.pop_back();
  return s;
}
void Sam3::free_slot(int s) {
  if (s >= 0) free_slots_.push_back(s);
}
void Sam3::reset_tracks() {
  for (auto& t : tracks_) {
    for (auto& m : t.cond) free_slot(m.slot);
    for (auto& m : t.noncond) free_slot(m.slot);
  }
  tracks_.clear();
}

void Sam3::ensure_text(const std::vector<const char*>& prompts) {
  std::vector<std::string> need;
  for (auto* p : prompts)
    if (!text_.count(p) && std::find(need.begin(), need.end(), p) == need.end()) need.push_back(p);
  for (size_t i = 0; i < need.size(); i += 16) {
    const int n = int(std::min<size_t>(16, need.size() - i));
    S3_CHECK(text_used_ + n <= text_cap_, "text cache full (%d prompts)", text_cap_);
    std::vector<int> ids(size_t(n) * kT);
    std::vector<int> nv(n);
    for (int k = 0; k < n; ++k) nv[k] = tok_->encode(need[i + k], &ids[size_t(k) * kT]);
    __half* dst = text_pool_ + size_t(text_used_) * kT * 256;
    net_->text(n, ids.data(), dst);
    for (int k = 0; k < n; ++k) text_[need[i + k]] = {dst + size_t(k) * kT * 256, nv[k]};
    text_used_ += n;
  }
}

void Sam3::finish_instances(int W, int H, std::vector<Instance>& out, const float* lr, int n, int side) {
  const size_t first = out.size() - n;
  const size_t px = size_t(W) * H;
  const int per = int(std::max<size_t>(1, (size_t(16) * 1280 * 720) / px));
  std::vector<uint8_t> host;
  for (int i = 0; i < n; i += per) {
    const int b = std::min(per, n - i);
    mask_out(st_.get(), lr + size_t(i) * side * side, b, side, side, mout_, H, W);
    host.resize(b * px);
    S3_CUDA(cudaMemcpyAsync(host.data(), mout_, b * px, cudaMemcpyDeviceToHost, st_.get()));
    pam::prof().d2h(b * px);
    S3_CUDA(cudaStreamSynchronize(st_.get()));
    for (int k = 0; k < b; ++k) {
      Instance& in = out[first + i + k];
      in.full_mask.assign(host.begin() + k * px, host.begin() + (k + 1) * px);
      int x0 = W, y0 = H, x1 = 0, y1 = 0;
      for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x)
          if (in.full_mask[size_t(y) * W + x]) x0 = std::min(x0, x), x1 = std::max(x1, x + 1), y0 = std::min(y0, y), y1 = std::max(y1, y + 1);
      if (x1 <= x0) x0 = y0 = x1 = y1 = 0;
      in.x0 = x0, in.y0 = y0, in.x1 = x1, in.y1 = y1;
    }
  }
}

// 프롬프트 n 개 = 글 토큰 32(뒤쪽은 채움 토큰, 가림) + 기하 토큰 1(geo_) → tbuf_ [n,kP,256] · tbias_ · tvalid_
void Sam3::fill_prompts(const std::vector<const TextE*>& te) {
  const int n = int(te.size());
  std::vector<uint16_t> hb(size_t(n) * kP);
  std::vector<float> hv(size_t(n) * kP);
  for (int p = 0; p < n; ++p) {
    __half* dst = tbuf_ + size_t(p) * kP * 256;
    S3_CUDA(cudaMemcpyAsync(dst, te[p]->feat, size_t(kT) * 256 * 2, cudaMemcpyDeviceToDevice, st_.get()));
    S3_CUDA(cudaMemcpyAsync(dst + size_t(kT) * 256, geo_, 256 * 2, cudaMemcpyDeviceToDevice, st_.get()));
    for (int k = 0; k < kP; ++k) {
      const bool ok = k < te[p]->nvalid || k == kT;
      hb[size_t(p) * kP + k] = f2h(ok ? 0.f : -INFINITY), hv[size_t(p) * kP + k] = ok ? 1.f : 0.f;
    }
  }
  S3_CUDA(cudaMemcpyAsync(tbias_, hb.data(), hb.size() * 2, cudaMemcpyHostToDevice, st_.get()));
  S3_CUDA(cudaMemcpyAsync(tvalid_, hv.data(), hv.size() * 4, cudaMemcpyHostToDevice, st_.get()));
  pam::prof().h2d(hb.size() * 6);
}

void Sam3::detect(const std::vector<const char*>& prompts, float thr, int W, int H, std::vector<Instance>& out, std::vector<uint8_t>& lrh) {
  const double t0 = now_ms();
  ensure_text(prompts);
  tm_.text_ms = float(now_ms() - t0);
  const double t1 = now_ms();
  const int NP = o_.max_prompts;
  int nout = 0;
  // 기하 토큰은 사진에만 달림: 장면마다 한 번
  G("geo", [&] { net_->geo_token(geo_); });
  for (size_t c0 = 0; c0 < prompts.size(); c0 += NP) {
    const int n = int(std::min<size_t>(NP, prompts.size() - c0));
    std::vector<const TextE*> te(n);
    for (int p = 0; p < n; ++p) te[p] = &text_[prompts[c0 + p]];
    fill_prompts(te);
    G("det:" + std::to_string(n), [&] { net_->detect(n, tbuf_, tbias_, tvalid_); });
    const DetOut d = net_->det_buffers();
    std::vector<float> lg(size_t(n) * kQ), pr(n), bx(size_t(n) * kQ * 4);
    S3_CUDA(cudaMemcpyAsync(lg.data(), d.logits, lg.size() * 4, cudaMemcpyDeviceToHost, st_.get()));
    S3_CUDA(cudaMemcpyAsync(pr.data(), d.presence, pr.size() * 4, cudaMemcpyDeviceToHost, st_.get()));
    S3_CUDA(cudaMemcpyAsync(bx.data(), d.boxes, bx.size() * 4, cudaMemcpyDeviceToHost, st_.get()));
    pam::prof().d2h((lg.size() + pr.size() + bx.size()) * 4);
    S3_CUDA(cudaStreamSynchronize(st_.get()));
    for (int p = 0; p < n; ++p) {
      const float ps = sig(std::min(std::max(pr[p], -10.f), 10.f));
      std::vector<int> sel;
      for (int q = 0; q < kQ; ++q) {
        const float s = sig(std::min(std::max(lg[p * kQ + q], -12.f), 12.f)) * ps;
        if (s > thr && nout + int(sel.size()) < max_out_) {
          sel.push_back(p * kQ + q);
          Instance in;
          in.prompt = int(c0) + p;
          in.score = s;
          const float* b = &bx[(size_t(p) * kQ + q) * 4];
          in.box[0] = (b[0] - 0.5f * b[2]) * W, in.box[1] = (b[1] - 0.5f * b[3]) * H;
          in.box[2] = (b[0] + 0.5f * b[2]) * W, in.box[3] = (b[1] + 0.5f * b[3]) * H;
          out.push_back(std::move(in));
        }
      }
      if (sel.empty()) continue;
      G("mask:" + std::to_string(p), [&] { net_->detect_masks(p, tbuf_, tbias_); });
      S3_CUDA(cudaMemcpyAsync(idx_, sel.data(), sel.size() * 4, cudaMemcpyHostToDevice, st_.get()));
      pam::ops::gather_rows(d.membed, idx_, rows_, int(sel.size()), 256, st_.get());
      count_launch();
      net_->mask_logits(rows_, int(sel.size()), d.inst, lr_ + size_t(nout) * net_->mask_side() * net_->mask_side());
      nout += int(sel.size());
    }
  }
  tm_.detect_ms = float(now_ms() - t1);
  finish_instances(W, H, out, lr_, nout, net_->mask_side());
  if (o_.tracker && nout) {
    lrh.resize(size_t(nout) * 82944);
    to_mask_u8(st_.get(), lr_, mout_, int64_t(nout) * 82944);
    S3_CUDA(cudaMemcpyAsync(lrh.data(), mout_, lrh.size(), cudaMemcpyDeviceToHost, st_.get()));
    pam::prof().d2h(lrh.size());
    S3_CUDA(cudaStreamSynchronize(st_.get()));
  }
}

// 조건 메모리: 이진 288 마스크(장치 bin_ 의 앞 B 개) → 포인터 · 메모리
void Sam3::seed(const std::vector<int>& tidx, const float* m288) {
  const int OB = o_.max_objs;
  for (size_t i0 = 0; i0 < tidx.size(); i0 += OB) {
    const int B = int(std::min<size_t>(OB, tidx.size() - i0));
    S3_CUDA(cudaMemcpyAsync(bin_, m288 + i0 * 82944, size_t(B) * 82944 * 4, cudaMemcpyDeviceToDevice, st_.get()));
    G("seed:" + std::to_string(B), [&] {
      resize_bilinear(st_.get(), bin_, B, 288, 288, m1008_, 1008, 1008);
      net_->mask_prompt(B, m1008_, dense_);
      net_->sam_decode(B, nullptr, dense_);
    });
    const DecOut d = net_->dec_buffers();
    std::vector<float> iou(B * 4), ptr(size_t(B) * 4 * 256);
    S3_CUDA(cudaMemcpyAsync(iou.data(), d.iou, iou.size() * 4, cudaMemcpyDeviceToHost, st_.get()));
    S3_CUDA(cudaMemcpyAsync(ptr.data(), d.ptr, ptr.size() * 4, cudaMemcpyDeviceToHost, st_.get()));
    pam::prof().d2h((iou.size() + ptr.size()) * 4);
    std::vector<int> noobj(B);
    for (int b = 0; b < B; ++b) {
      const auto& l = tracks_[tidx[i0 + b]].last288;
      noobj[b] = std::find(l.begin(), l.end(), 1) == l.end();
    }
    S3_CUDA(cudaMemcpyAsync(noobj_d_, noobj.data(), B * 4, cudaMemcpyHostToDevice, st_.get()));
    G("memc:" + std::to_string(B), [&] {
      resize_bilinear(st_.get(), m1008_, B, 1008, 1008, m1152_, 1152, 1152);
      mem_mask_prep(st_.get(), m1152_, int64_t(B) * 1152 * 1152, 2);
      net_->mem_encode(B, m1152_, noobj_d_, mem_out_);
    });
    S3_CUDA(cudaStreamSynchronize(st_.get()));
    for (int b = 0; b < B; ++b) {
      Track& t = tracks_[tidx[i0 + b]];
      int best = 1;
      for (int k = 2; k < 4; ++k)
        if (iou[b * 4 + k] > iou[b * 4 + best]) best = k;
      Mem m;
      m.frame = frame_;
      m.slot = alloc_slot();
      if (noobj[b])
        m.ptr = net_->no_obj_ptr;
      else
        m.ptr.assign(ptr.begin() + (size_t(b) * 4 + best) * 256, ptr.begin() + (size_t(b) * 4 + best + 1) * 256);
      S3_CUDA(cudaMemcpyAsync(slots_ + size_t(m.slot) * kTok * 64, mem_out_ + size_t(b) * kTok * 64, size_t(kTok) * 64 * 2,
                              cudaMemcpyDeviceToDevice, st_.get()));
      t.cond.push_back(std::move(m));
      if (t.cond.size() > 4) {
        free_slot(t.cond.front().slot);
        t.cond.erase(t.cond.begin());
      }
    }
  }
}

void Sam3::propagate(int W, int H, std::vector<Instance>* out, std::vector<std::vector<float>>* logits, std::vector<float>* objs) {
  const int cur = frame_, OB = o_.max_objs, NM = o_.num_maskmem;
  struct Lay {
    std::vector<std::pair<int, int>> frames;  // (slot, 시간 위치 번호)
    std::vector<std::pair<const std::vector<float>*, int>> ptrs;  // (포인터, 시간 차)
  };
  std::vector<Lay> lay(tracks_.size());
  std::map<std::pair<int, int>, std::vector<int>> groups;
  for (size_t ti = 0; ti < tracks_.size(); ++ti) {
    Track& t = tracks_[ti];
    Lay& L = lay[ti];
    for (auto& m : t.cond) L.frames.push_back({m.slot, 6});  // 시간 위치 [-1](조건 프레임)
    for (int o = 1; o < NM; ++o)
      for (auto& m : t.noncond)
        if (m.frame == cur - o && m.slot >= 0) L.frames.push_back({m.slot, o - 1});
    for (auto& m : t.cond)
      if (m.frame <= cur) L.ptrs.push_back({&m.ptr, cur - m.frame});
    for (int d = 1; d < o_.max_ptrs; ++d)
      for (auto& m : t.noncond)
        if (m.frame == cur - d) L.ptrs.push_back({&m.ptr, d});
    S3_CHECK(L.frames.size() <= 10 && L.ptrs.size() * 4 <= 80, "tracker memory layout too large");
    groups[{int(L.frames.size()), int(L.ptrs.size())}].push_back(int(ti));
  }
  const float maxd = float(o_.max_ptrs - 1);
  for (auto& [key, members] : groups) {
    const int F = key.first, P4 = key.second * 4, Nk = P4 + F * kTok;
    for (size_t i0 = 0; i0 < members.size(); i0 += OB) {
      const int B = int(std::min<size_t>(OB, members.size() - i0));
      std::vector<uint16_t> pm(size_t(P4) * 64), pp(size_t(P4) * 64);
      for (int b = 0; b < B; ++b) {
        const Lay& L = lay[members[i0 + b]];
        __half* mi = mem_in_ + size_t(b) * Nk * 64;
        __half* pi = mpos_in_ + size_t(b) * Nk * 64;
        for (int j = 0; j < key.second; ++j) {
          const auto& ptr = *L.ptrs[j].first;
          const float tdiff = L.ptrs[j].second / maxd;
          float pe[256], proj[64];
          for (int k = 0; k < 128; ++k) {
            const double dt = std::pow(10000.0, 2.0 * (k / 2) / 128.0);
            pe[k] = float(std::sin(tdiff / dt));
            pe[128 + k] = float(std::cos(tdiff / dt));
          }
          for (int o = 0; o < 64; ++o) {
            double a = net_->tpos_proj_b[o];
            for (int k = 0; k < 256; ++k) a += double(net_->tpos_proj_w[o * 256 + k]) * pe[k];
            proj[o] = float(a);
          }
          for (int sp = 0; sp < 4; ++sp)
            for (int o = 0; o < 64; ++o) {
              pm[(j * 4 + sp) * 64 + o] = f2h(ptr[sp * 64 + o]);
              pp[(j * 4 + sp) * 64 + o] = f2h(proj[o]);
            }
        }
        if (P4) {
          S3_CUDA(cudaMemcpyAsync(mi + size_t(F) * kTok * 64, pm.data(), pm.size() * 2, cudaMemcpyHostToDevice, st_.get()));
          S3_CUDA(cudaMemcpyAsync(pi + size_t(F) * kTok * 64, pp.data(), pp.size() * 2, cudaMemcpyHostToDevice, st_.get()));
          S3_CUDA(cudaStreamSynchronize(st_.get()));  // pm/pp 재사용
          pam::prof().h2d(pm.size() * 4);
        }
        for (int f = 0; f < F; ++f) {
          S3_CUDA(cudaMemcpyAsync(mi + size_t(f) * kTok * 64, slots_ + size_t(L.frames[f].first) * kTok * 64,
                                  size_t(kTok) * 64 * 2, cudaMemcpyDeviceToDevice, st_.get()));
          S3_CUDA(cudaMemcpyAsync(pi + size_t(f) * kTok * 64, posT_ + size_t(L.frames[f].second) * kTok * 64,
                                  size_t(kTok) * 64 * 2, cudaMemcpyDeviceToDevice, st_.get()));
        }
      }
      cudaEvent_t e0, e1, e2, e3;
      cudaEventCreate(&e0), cudaEventCreate(&e1), cudaEventCreate(&e2), cudaEventCreate(&e3);
      cudaEventRecord(e0, st_.get());
      G("trk:" + std::to_string(B) + ":" + std::to_string(F) + ":" + std::to_string(P4), [&] {
        net_->mem_attention(B, Nk, F, mem_in_, mpos_in_, pix_);
        net_->sam_decode(B, pix_, nullptr);
      });
      cudaEventRecord(e1, st_.get());
      const DecOut d = net_->dec_buffers();
      std::vector<float> iou(B * 4), ob(B), ptr(size_t(B) * 4 * 256);
      S3_CUDA(cudaMemcpyAsync(iou.data(), d.iou, iou.size() * 4, cudaMemcpyDeviceToHost, st_.get()));
      S3_CUDA(cudaMemcpyAsync(ob.data(), d.obj, ob.size() * 4, cudaMemcpyDeviceToHost, st_.get()));
      S3_CUDA(cudaMemcpyAsync(ptr.data(), d.ptr, ptr.size() * 4, cudaMemcpyDeviceToHost, st_.get()));
      pam::prof().d2h((iou.size() + ob.size() + ptr.size()) * 4);
      S3_CUDA(cudaStreamSynchronize(st_.get()));
      std::vector<int> best(B), noobj(B);
      for (int b = 0; b < B; ++b) {
        best[b] = 1;
        for (int k = 2; k < 4; ++k)
          if (iou[b * 4 + k] > iou[b * 4 + best[b]]) best[b] = k;
        noobj[b] = !(ob[b] > 0.f);
        if (noobj[b])
          fill_f32(st_.get(), lr_ + size_t(b) * 82944, -1024.f, 82944);
        else
          S3_CUDA(cudaMemcpyAsync(lr_ + size_t(b) * 82944, d.masks + (size_t(b) * 4 + best[b]) * 82944, 82944 * 4, cudaMemcpyDeviceToDevice,
                                  st_.get()));
      }
      S3_CUDA(cudaMemcpyAsync(noobj_d_, noobj.data(), B * 4, cudaMemcpyHostToDevice, st_.get()));
      cudaEventRecord(e2, st_.get());
      G("memt:" + std::to_string(B), [&] {
        resize_bilinear(st_.get(), lr_, B, 288, 288, m1008_, 1008, 1008);
        resize_bilinear(st_.get(), m1008_, B, 1008, 1008, m1152_, 1152, 1152);
        mem_mask_prep(st_.get(), m1152_, int64_t(B) * 1152 * 1152, 0);
        net_->mem_encode(B, m1152_, noobj_d_, mem_out_);
      });
      cudaEventRecord(e3, st_.get());
      std::vector<float> lrh;
      std::vector<uint8_t> lr8(size_t(B) * 82944);
      if (logits) {
        lrh.resize(size_t(B) * 82944);
        S3_CUDA(cudaMemcpyAsync(lrh.data(), lr_, lrh.size() * 4, cudaMemcpyDeviceToHost, st_.get()));
        pam::prof().d2h(lrh.size() * 4);
      }
      to_mask_u8(st_.get(), lr_, mout_, int64_t(B) * 82944);
      S3_CUDA(cudaMemcpyAsync(lr8.data(), mout_, lr8.size(), cudaMemcpyDeviceToHost, st_.get()));
      pam::prof().d2h(lr8.size());
      for (int b = 0; b < B; ++b) {
        Track& t = tracks_[members[i0 + b]];
        Mem m;
        m.frame = cur;
        m.slot = alloc_slot();
        if (noobj[b])
          m.ptr = net_->no_obj_ptr;
        else
          m.ptr.assign(ptr.begin() + (size_t(b) * 4 + best[b]) * 256, ptr.begin() + (size_t(b) * 4 + best[b] + 1) * 256);
        S3_CUDA(cudaMemcpyAsync(slots_ + size_t(m.slot) * kTok * 64, mem_out_ + size_t(b) * kTok * 64, size_t(kTok) * 64 * 2,
                                cudaMemcpyDeviceToDevice, st_.get()));
        t.noncond.push_back(std::move(m));
        for (auto& x : t.noncond)
          if (x.frame < cur - (NM - 2) && x.slot >= 0) free_slot(x.slot), x.slot = -1;  // 다음 프레임에 쓸 최근 NM-1 개만
        while (!t.noncond.empty() && t.noncond.front().frame <= cur - (o_.max_ptrs - 1)) {
          free_slot(t.noncond.front().slot);
          t.noncond.pop_front();
        }
      }
      S3_CUDA(cudaStreamSynchronize(st_.get()));
      {
        float a = 0, c = 0;
        cudaEventElapsedTime(&a, e0, e1), cudaEventElapsedTime(&c, e2, e3);
        tm_.memattn_ms += a, tm_.memenc_ms += c;
        cudaEventDestroy(e0), cudaEventDestroy(e1), cudaEventDestroy(e2), cudaEventDestroy(e3);
      }
      for (int b = 0; b < B; ++b) {
        Track& t = tracks_[members[i0 + b]];
        t.last288.assign(lr8.begin() + size_t(b) * 82944, lr8.begin() + size_t(b + 1) * 82944);
        if (logits) (*logits)[members[i0 + b]].assign(lrh.begin() + size_t(b) * 82944, lrh.begin() + size_t(b + 1) * 82944);
        if (objs) (*objs)[members[i0 + b]] = ob[b];
      }
      if (out) {
        const size_t first = out->size();
        int keep = 0;
        for (int b = 0; b < B; ++b) {
          Track& t = tracks_[members[i0 + b]];
          Instance in;
          in.prompt = t.prompt;
          in.score = t.score;
          in.track_id = t.id;
          in.obj_logit = ob[b];
          out->push_back(std::move(in));
          ++keep;
        }
        finish_instances(W, H, *out, lr_, keep);
        (void)first;
      }
    }
  }
}

void Sam3::segment_rgb(const uint8_t* rgb, int w, int h, const std::vector<const char*>& prompts, float thr, bool track,
                       std::vector<Instance>& out) {
  out.clear();
  const double t0 = now_ms();
  run_vision(rgb, w, h, !track, track || o_.tracker);
  S3_CUDA(cudaStreamSynchronize(st_.get()));
  tm_ = Timing{};
  tm_.vision_ms = float(now_ms() - t0);
  if (track) {
    S3_CHECK(net_->grid() == 72, "tracking needs the 1008 input");
    const double t1 = now_ms();
    if (!tracks_.empty()) propagate(w, h, &out, nullptr, nullptr);
    // 보이지 않는 물체는 결과에서 뺌(추적은 이어감)
    out.erase(std::remove_if(out.begin(), out.end(), [](const Instance& i) { return !(i.obj_logit > 0.f); }), out.end());
    tm_.track_ms = float(now_ms() - t1);
  } else {
    std::vector<uint8_t> lrh;
    detect(prompts, thr, w, h, out, lrh);
    if (o_.tracker) {
      const double t1 = now_ms();
      // 검출 ↔ 추적 짝(같은 프롬프트, 288 마스크 IoU, 점수 높은 것부터)
      std::vector<int> order(out.size());
      for (size_t i = 0; i < order.size(); ++i) order[i] = int(i);
      std::sort(order.begin(), order.end(), [&](int a, int b) { return out[a].score > out[b].score; });
      std::vector<char> used(tracks_.size(), 0);
      std::vector<int> seed_t, seed_d;
      for (int di : order) {
        const uint8_t* lm = &lrh[size_t(di) * 82944];
        int bt = -1;
        double bi = o_.assoc_iou;
        for (size_t ti = 0; ti < tracks_.size(); ++ti) {
          if (used[ti] || tracks_[ti].prompt_name != prompts[out[di].prompt] || tracks_[ti].last288.empty()) continue;
          size_t in = 0, un = 0;
          for (int k = 0; k < 82944; ++k) {
            const bool a = lm[k], b = tracks_[ti].last288[k];
            in += a && b, un += a || b;
          }
          const double v = un ? double(in) / un : 0.0;
          if (v > bi) bi = v, bt = int(ti);
        }
        if (bt < 0) {
          if (int(tracks_.size()) >= o_.max_tracks) continue;
          Track t;
          t.id = next_id_++;
          tracks_.push_back(std::move(t));
          used.push_back(0);
          bt = int(tracks_.size()) - 1;
        }
        used[bt] = 1;
        Track& t = tracks_[bt];
        t.prompt = out[di].prompt;
        t.prompt_name = prompts[out[di].prompt];
        t.score = out[di].score;
        t.miss = 0;
        t.last288.assign(lm, lm + 82944);
        out[di].track_id = t.id;
        seed_t.push_back(bt);
        seed_d.push_back(di);
      }
      // 짝 없는 추적은 버팀 횟수를 넘으면 지움
      std::vector<Track> keep;
      std::vector<int> remap(tracks_.size(), -1);
      for (size_t ti = 0; ti < tracks_.size(); ++ti) {
        if (!used[ti] && ++tracks_[ti].miss > o_.keep_alive) {
          for (auto& m : tracks_[ti].cond) free_slot(m.slot);
          for (auto& m : tracks_[ti].noncond) free_slot(m.slot);
          continue;
        }
        remap[ti] = int(keep.size());
        keep.push_back(std::move(tracks_[ti]));
      }
      tracks_.swap(keep);
      for (auto& t : seed_t) t = remap[t];
      if (!seed_t.empty()) {
        // 씨앗 마스크(이진)를 검출 순서대로 이어 붙여 장치로
        std::vector<float> bin(seed_d.size() * 82944);
        for (size_t i = 0; i < seed_d.size(); ++i)
          for (int k = 0; k < 82944; ++k) bin[i * 82944 + k] = lrh[size_t(seed_d[i]) * 82944 + k] ? 1.f : 0.f;
        float* dst = lr_;  // 검출 로짓은 이미 내림: 자리 재사용
        S3_CUDA(cudaMemcpyAsync(dst, bin.data(), bin.size() * 4, cudaMemcpyHostToDevice, st_.get()));
        pam::prof().h2d(bin.size() * 4);
        seed(seed_t, dst);
        S3_CUDA(cudaStreamSynchronize(st_.get()));
      }
      tm_.seed_ms = float(now_ms() - t1);
    }
  }
  ++frame_;
  tm_.total_ms = float(now_ms() - t0);
}

void Sam3::segment(pam::Frame& f, const std::vector<const char*>& prompts, float thr, bool track, std::vector<Instance>& out) {
  f.wait_on(st_.get());
  segment_rgb(static_cast<const uint8_t*>(f.rgb.data()), f.w, f.h, prompts, thr, track, out);
}

void Sam3::segment_feat(const float* feat, int w, int h, const std::vector<const char*>& prompts, float thr, std::vector<Instance>& out) {
  out.clear();
  S3_CHECK(net_->grid() == 72, "segment_feat needs the 72 x 72 grid (1008 input)");
  const double t0 = now_ms();
  S3_CUDA(cudaMemcpyAsync(feat_, feat, size_t(kTok) * 1024 * 4, cudaMemcpyHostToDevice, st_.get()));
  pam::prof().h2d(size_t(kTok) * 1024 * 4);
  G("feat", [&] { net_->neck_from_f32(feat_, true, false); });
  S3_CUDA(cudaStreamSynchronize(st_.get()));
  tm_ = Timing{};
  tm_.vision_ms = float(now_ms() - t0);
  std::vector<uint8_t> lrh;
  const bool trk = o_.tracker;
  o_.tracker = false;  // 특징 입력은 검출만(추적 목이 없음)
  detect(prompts, thr, w, h, out, lrh);
  o_.tracker = trk;
  ++frame_;
  tm_.total_ms = float(now_ms() - t0);
}

// SAM2AutomaticMaskGenerator(자르기 0 층, 점 묶음 단위만 다름)와 같은 순서: 점 격자 → 점마다 다중 마스크 3 개(예측 IoU 는 시그모이드 뒤) →
// IoU > 문턱 → 사진 크기로 키운 로짓에서 안정성 ≥ 문턱 → 마스크(로짓 > 0) 상자 → 상자 NMS(점수 = 예측 IoU)
bool Sam3::everything(const float* feat, int w, int h, const AmgOpts& a, std::vector<Instance>& out, const volatile uint8_t* stop) {
  out.clear();
  S3_CHECK(net_->grid() == 72, "everything needs the 72 x 72 grid (1008 input)");
  const double t0 = now_ms();
  S3_CUDA(cudaMemcpyAsync(feat_, feat, size_t(kTok) * 1024 * 4, cudaMemcpyDefault, st_.get()));  // 호스트 또는 장치 주소
  const int B = o_.max_objs;
  G("amg-neck", [&] {
    net_->neck_from_f32(feat_, false, true);
    net_->sam1_embed(amg_emb_);
    net_->points_image(amg_emb_);
  });
  S3_CUDA(cudaStreamSynchronize(st_.get()));
  tm_ = Timing{};
  tm_.vision_ms = float(now_ms() - t0);
  const double t1 = now_ms();
  constexpr int A = 82944;  // 288²
  struct Cand {
    float score;
    int p, k;    // 격자 점 번호 · 마스크 토큰(1–3)
    int box[4];  // 사진 화소 x0 y0 x1 y1(끝 화소 포함 = SAM batched_mask_to_box)
  };
  std::vector<Cand> cand;
  const int n_pts = a.points_per_side * a.points_per_side;
  S3_CHECK(n_pts <= kAmgPts, "everything: points_per_side %d > %d", a.points_per_side, kAmgSide);
  if (grid_side_ != a.points_per_side) {
    // 격자 점(사진 좌표 (i + 0.5) / n · 크기 → 1008 판 좌표)의 디코더 토큰은 사진과 무관: 격자가 바뀔 때만 만듦
    std::vector<float> xy(size_t(n_pts) * 2);
    for (int p = 0; p < n_pts; ++p) {
      xy[2 * p] = (p % a.points_per_side + 0.5f) / a.points_per_side * kImg;
      xy[2 * p + 1] = (p / a.points_per_side + 0.5f) / a.points_per_side * kImg;
    }
    net_->point_tokens(n_pts, xy.data(), grid_tok_);
    grid_side_ = a.points_per_side;
  }
  // 안정성 판정은 예측 IoU 문턱을 넘을 수 있는 마스크만(GPU 쪽 문턱은 조금 낮게, 최종 판정은 아래 호스트에서).
  // 묶음마다 GPU 가 스스로 고르므로 모든 점을 올려 두고 끝에 한 번만 기다림
  const float iou_logit = std::log(a.pred_iou_thresh / (1.f - a.pred_iou_thresh)) - 0.01f;
  for (int p0 = 0; p0 < n_pts; p0 += B) {
    const int b = std::min(B, n_pts - p0);
    S3_CUDA(cudaMemcpyAsync(ptok_, grid_tok_ + size_t(p0) * 8 * 256, size_t(b) * 8 * 256 * 2, cudaMemcpyDeviceToDevice, st_.get()));
    G("amg:" + std::to_string(b) + ":" + std::to_string(w) + "x" + std::to_string(h) + ":" + std::to_string(iou_logit) + ":" +
          std::to_string(a.stability_offset),
      [&] {
        const DecOut d = net_->points_decode(b, ptok_, iou_logit, pt_sel_);
        pt_stats(st_.get(), d.masks, d.iou, pt_sel_, iou_logit, b, h, w, a.stability_offset, pt_st_);
      });
    S3_CUDA(cudaMemcpyAsync(amg_iou_ + size_t(p0) * 4, net_->dec_buffers().iou, size_t(b) * 4 * 4, cudaMemcpyDeviceToDevice, st_.get()));
    S3_CUDA(cudaMemcpyAsync(amg_st_ + size_t(p0) * 24, pt_st_, size_t(b) * 24 * 4, cudaMemcpyDeviceToDevice, st_.get()));
    if (stop) {
      const int g = p0 / B;
      cudaEvent_t& e = pace_[g & 1];
      if (!e) S3_CUDA(cudaEventCreateWithFlags(&e, cudaEventDisableTiming | cudaEventBlockingSync));
      S3_CUDA(cudaEventRecord(e, st_.get()));
      if (g > 0) S3_CUDA(cudaEventSynchronize(pace_[(g - 1) & 1]));
      if (*stop) {
        S3_CUDA(cudaStreamSynchronize(st_.get()));
        return false;
      }
    }
  }
  std::vector<float> iou(size_t(n_pts) * 4);
  std::vector<int> st(size_t(n_pts) * 24);
  S3_CUDA(cudaMemcpyAsync(iou.data(), amg_iou_, iou.size() * 4, cudaMemcpyDeviceToHost, st_.get()));
  S3_CUDA(cudaMemcpyAsync(st.data(), amg_st_, st.size() * 4, cudaMemcpyDeviceToHost, st_.get()));
  S3_CUDA(cudaStreamSynchronize(st_.get()));
  for (int p = 0; p < n_pts; ++p)
    for (int k = 1; k < 4; ++k) {  // 다중 마스크 = 마스크 토큰 1–3
      const float s = sig(iou[p * 4 + k]);
      const int* q = &st[(size_t(p) * 4 + k) * 6];
      if (!(s > a.pred_iou_thresh) || q[1] == 0 || double(q[0]) / q[1] < a.stability_thresh || q[4] <= q[2]) continue;
      cand.push_back(Cand{s, p, k, {q[2], q[3], q[4] - 1, q[5] - 1}});
    }
  tm_.decode_ms = float(now_ms() - t1);
  // 상자 NMS(torchvision: 점수 큰 순, IoU > 문턱이면 뺌, 넓이 = (x1 − x0)(y1 − y0))
  std::stable_sort(cand.begin(), cand.end(), [](const Cand& x, const Cand& y) { return x.score > y.score; });
  auto area = [](const int* r) { return double(r[2] - r[0]) * (r[3] - r[1]); };
  std::vector<const Cand*> keep;
  for (const Cand& c : cand) {
    bool dup = false;
    for (const Cand* k : keep) {
      const double iw = std::max(0, std::min(c.box[2], k->box[2]) - std::max(c.box[0], k->box[0]));
      const double ih = std::max(0, std::min(c.box[3], k->box[3]) - std::max(c.box[1], k->box[1]));
      const double in = iw * ih;
      if (in / (area(c.box) + area(k->box) - in) > a.box_nms_thresh) {
        dup = true;
        break;
      }
    }
    if (!dup) keep.push_back(&c);
  }
  // 점수 큰 순이니 자리(lr_)를 넘는 것은 점수가 가장 낮은 것들
  if (int(keep.size()) > max_out_) {
    fprintf(stderr, "sam3: %d masks in one photo, the best %d are used\n", int(keep.size()), max_out_);
    keep.resize(max_out_);
  }
  // 남은 마스크의 로짓: 남은 점만 다시 디코드(점마다 디코더는 다른 점과 따로 = 같은 값). 후보 로짓을 다 들고 있지 않아도 됨
  for (size_t i0 = 0; i0 < keep.size(); i0 += B) {
    const int b = int(std::min<size_t>(B, keep.size() - i0));
    for (int j = 0; j < b; ++j)
      S3_CUDA(cudaMemcpyAsync(ptok_ + size_t(j) * 8 * 256, grid_tok_ + size_t(keep[i0 + j]->p) * 8 * 256, 8 * 256 * 2, cudaMemcpyDeviceToDevice, st_.get()));
    // 남은 점은 모두 IoU 문턱을 넘음: 칸 = 묶음 안 차례
    G("amg-keep:" + std::to_string(b) + ":" + std::to_string(iou_logit), [&] { net_->points_decode(b, ptok_, iou_logit, pt_sel_); });
    const DecOut d = net_->dec_buffers();
    for (int j = 0; j < b; ++j)
      S3_CUDA(cudaMemcpyAsync(lr_ + (i0 + j) * A, d.masks + (size_t(j) * 4 + keep[i0 + j]->k) * A, A * 4, cudaMemcpyDeviceToDevice, st_.get()));
  }
  for (const Cand* k : keep) {
    Instance in;
    in.prompt = 0;
    in.score = k->score;
    for (int j = 0; j < 4; ++j) in.box[j] = float(k->box[j] + (j >= 2));
    out.push_back(std::move(in));
  }
  finish_instances(w, h, out, lr_, int(keep.size()), 288);
  tm_.detect_ms = float(now_ms() - t1);
  tm_.nms_ms = tm_.detect_ms - tm_.decode_ms;
  ++frame_;
  tm_.total_ms = float(now_ms() - t0);
  return true;
}

void Sam3::trunk(const uint8_t* rgb, int w, int h, float* feat) {
  const size_t n = size_t(w) * h * 3;
  S3_CHECK(n <= rgb_cap_, "image too large (%dx%d)", w, h);
  if (rgb != rgb_) S3_CUDA(cudaMemcpyAsync(rgb_, rgb, n, cudaMemcpyDeviceToDevice, st_.get()));
  net_->prepare_resize(w, h);
  net_->vision(rgb_, w, h, nullptr, feat_, false, false);
  S3_CUDA(cudaMemcpyAsync(feat, feat_, size_t(kTok) * 1024 * 4, cudaMemcpyDeviceToHost, st_.get()));
  S3_CUDA(cudaStreamSynchronize(st_.get()));
}

// 사진을 고정 자리(rgb_)로 옮긴 뒤 그래프로(주소가 같아야 다시 띄움)
void Sam3::run_vision(const uint8_t* rgb, int w, int h, bool det, bool trk) {
  const size_t n = size_t(w) * h * 3;
  S3_CHECK(n <= rgb_cap_, "image too large (%dx%d)", w, h);
  if (rgb != rgb_) S3_CUDA(cudaMemcpyAsync(rgb_, rgb, n, cudaMemcpyDeviceToDevice, st_.get()));
  net_->prepare_resize(w, h);
  G("vis:" + std::to_string(w) + "x" + std::to_string(h) + (det ? "d" : "") + (trk ? "t" : ""),
    [&] { net_->vision(rgb_, w, h, nullptr, nullptr, det, trk); });
}

void Sam3::track_seed(const uint8_t* rgb, int w, int h, const std::vector<std::vector<float>>& masks, std::vector<int>& ids) {
  run_vision(rgb, w, h, false, true);
  std::vector<int> tidx;
  std::vector<float> bin;
  for (auto& m : masks) {
    Track t;
    t.id = next_id_++;
    t.last288.resize(82944);
    for (int k = 0; k < 82944; ++k) t.last288[k] = m[k] > 0.5f;
    bin.insert(bin.end(), m.begin(), m.end());
    ids.push_back(t.id);
    tidx.push_back(int(tracks_.size()));
    tracks_.push_back(std::move(t));
  }
  S3_CUDA(cudaMemcpyAsync(lr_, bin.data(), bin.size() * 4, cudaMemcpyHostToDevice, st_.get()));
  seed(tidx, lr_);
  S3_CUDA(cudaStreamSynchronize(st_.get()));
  ++frame_;
}

void Sam3::track_step(const uint8_t* rgb, int w, int h, std::vector<std::vector<float>>& logits, std::vector<float>& obj) {
  const double t0 = now_ms();
  run_vision(rgb, w, h, false, true);
  logits.assign(tracks_.size(), {});
  obj.assign(tracks_.size(), 0.f);
  propagate(w, h, nullptr, &logits, &obj);
  ++frame_;
  tm_.track_ms = float(now_ms() - t0);
}

}  // namespace sam3
