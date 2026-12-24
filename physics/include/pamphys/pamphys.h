// pam-physics: MuJoCo 4.0.1 의 일부(SO-101 + 책상 + 볼록 물체)를 손으로 짠 CUDA C++ 로 옮긴 배치 엔진.
// 모델은 호스트에서 MuJoCo C(mj_loadXML)로 컴파일한 mjModel 을 그대로 옮긴다.
// 세계 하나 = CUDA 블록 하나, N 단계를 커널 한 번에 돌린다.
#pragma once
#include <mujoco/mujoco.h>
#include <memory>
#include <string>
#include <vector>
#include "pamphys/model.h"

namespace pp {

// 호스트 쪽 모델: mjModel 배열 사본 + GModel(호스트 포인터)
class HostModel {
 public:
  explicit HostModel(const mjModel* m);
  const GModelT<double>& g() const { return g_; }
  const mjModel* mj() const { return m_; }
  // 자유도 정지 마찰을 mjModel 대신 v (nv 칸)에서 읽는다: 모델을 함께 쓰는 세계마다 다른 값
  void use_frictionloss(const double* v) { g_.dof_frictionloss = v; }
  void use_forcerange(const double* v) { g_.actuator_forcerange = v; }

 private:
  const mjModel* m_;
  GModelT<double> g_{};
  std::vector<int> exclude_;
};

struct BatchOptions {
  int nworld = 1;
  int nefc = 0;  // 0: 자동 (nv + 2*njnt + 6*ncon)
  int ncon = 64;
  int threads = 32;  // 블록당 스레드
};

// GPU 배치: nworld 개 세계의 상태를 장치에 둔다
class Batch {
 public:
  Batch(const HostModel& hm, const BatchOptions& opt);
  ~Batch();
  int nworld() const { return opt_.nworld; }
  // 모든 세계를 qpos0 · 0 으로
  void reset();
  // 세계 w 의 qpos/qvel/ctrl 쓰기 (호스트 → 장치)
  void set_state(int w, const double* qpos, const double* qvel, const double* ctrl);
  // 모든 세계를 nstep 단계 (커널 한 번)
  void step(int nstep);
  void profile(int nstep);  // 단계별 GPU 시간 (세계 0)
  void forward();
  // 세계 w 의 배열 읽기 (이름: qpos qvel qacc xpos xquat efc_force ... )
  std::vector<double> get(int w, const std::string& name) const;
  std::vector<int> counts(int w) const;  // [ncon ne nf nl nefc nisland niter warn overflow]
  void sync() const;

 private:
  const HostModel& hm_;
  BatchOptions opt_;
  GModelT<float> dm_{};     // 장치 포인터 (FP32)
  std::vector<void*> dbufs_;  // 해제용
  char* arena_ = nullptr;
  size_t stride_ = 0;
  int nefc_ = 0, ncon_ = 0;
};

// CPU 경로 (같은 엔진 코드를 호스트에서): 검증 · 기준용
class CpuWorld {
 public:
  explicit CpuWorld(const HostModel& hm, int nefc = 0, int ncon = 64);
  void reset();
  void step(int n = 1);
  void forward();
  double* qpos();
  double* qvel();
  double* ctrl();
  std::vector<double> get(const std::string& name) const;
  std::vector<int> counts() const;

 private:
  const HostModel& hm_;
  std::vector<double> buf_;
  struct Impl;
  std::shared_ptr<Impl> impl_;
};

}  // namespace pp
