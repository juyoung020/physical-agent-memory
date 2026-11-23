// DA3 여러 시점 추론기: 키프레임 링버퍼(장치) + 자세 정규화 · 카메라 부호화 + 신경망(CUDA 그래프) + 미터 크기 맞춤.
#pragma once
#include <array>
#include <functional>
#include <map>
#include <tuple>
#include <memory>
#include <string>
#include <vector>

#include "net.h"

namespace d3 {

// 자세 · 내부 파라미터 → DA3 입력(공식 api.py 와 같은 정규화): 첫 시점 기준, 카메라 중심 거리 중앙값(≥ 0.1)으로 나눔
struct PoseNorm {
  std::vector<float> enc;  // [n][9] cam_enc 입력(t, q xyzw, fov_h, fov_w)
  double median = 1.0;     // 나눈 거리(m)
};
PoseNorm normalize_poses(int n, const float* K, const float* Twc, int w, int h, int W, int H);
// 4x4 행 우선
void quat_to_mat(const double q[4], double R[9]);
void mat_to_quat(const double R[9], double q[4]);
// 키프레임 고르기: 후보 n 개(T_wc), 대상 target 을 넣고 최대 k 장. 카메라 중심 최원점 표집으로, 고른 것끼리 기선 ≥ min_baseline,
// 대상과 거리 ≤ max_dist, 시선 각 ≤ max_angle_deg, speed(없으면 nullptr) ≤ max_speed. 돌려주는 값 = 고른 수(첫째 = target)
struct SelectOpts {
  float min_baseline = 0.05f, max_dist = 0.25f, max_angle_deg = 40.f, max_speed = 1e9f;
};
int select_views(int n, const float* Twc, const float* speed, int target, int k, const SelectOpts& o, int* out);
// 예측 카메라 중심(est) → 입력 카메라 중심(ref) Sim(3) 의 크기(Umeyama). 실패하면 -1
double umeyama_scale(int n, const double* est, const double* ref);

struct RunInfo {
  double scale = 0;       // 깊이에 곱한 값(원시 → 미터)
  double scale_umeyama = -1, scale_median = 0;
  float gpu_ms = 0, wall_ms = 0;
  int launches = 0;
  std::vector<float> pose_enc;  // 신경망이 낸 [n][9]
};

// 스트리밍(da3mv_step): 매 프레임 = 현재 사진 + 키프레임 링버퍼에서 고른 K-1 장. 키프레임은 시점별 앞 블록 출력을 캐시해
// 다시 인코딩하지 않는다. 현재 사진이 링의 키프레임들과 충분히 다르면(거리 · 광축 각) 새 키프레임으로 넣는다(가장 오래된 칸 교체).
struct StreamOpts {
  float kf_min_dist = 0.02f, kf_min_angle_deg = 8.f;
  SelectOpts sel{0.01f, 0.25f, 40.f, 1e9f};
};
struct StepInfo {
  RunInfo run;
  int views = 0;        // 쓴 시점 수(현재 포함)
  int keyframe = -1;    // 새 키프레임으로 넣은 칸(-1 = 아님)
  int ring = 0;         // 링에 있는 키프레임 수
  int used[16] = {};    // 쓴 링 칸(views - 1 개)
};

class Engine {
 public:
  enum ScaleMode { kUmeyama = 0, kMedian = 1 };
  // in_w × in_h: 입력 사진 크기(모두 같음). slots: 링버퍼 칸 수. max_views: 한 번에 넣을 최대 장 수
  // proc_res: 처리 긴 변(공식 기본 504; 640 이면 640×480 → 644×490)
  // al: 장치 메모리 할당기(기본 = 기본 풀 cudaMallocAsync)
  Engine(const std::string& dir, int in_w, int in_h, int max_views, int slots, bool graphs = true, int proc_res = 504,
         const Allocator& al = default_allocator());
  ~Engine();
  // 사진(호스트 u8 RGB in_h × in_w × 3) → 칸 slot 에 전처리해 둠
  void put(int slot, const uint8_t* rgb_host);
  // 장치 u8 RGB(같은 크기, 행 간격 pitch 바이트) → 칸 slot
  void put_device(int slot, const uint8_t* rgb_dev, size_t pitch);
  // n 시점 추론: K[n][9](입력 화소), Twc[n][16](OpenCV 카메라 → 세계, 미터). 결과는 장치 depth()/conf() [n][in_h][in_w]
  RunInfo run(int n, const int* slots, const float* K, const float* Twc, bool cam = true);
  // 스트리밍 한 걸음: 사진(호스트 rgb 또는 장치 rgb_dev + pitch) + 내부 파라미터 + T_wc → 현재 사진의 깊이 · 신뢰도(depth()/conf() 의
  // 첫 장). k = 쓸 최대 시점 수(현재 포함, ≤ max_views). 미터 크기 = Umeyama(시점 2 장 이상), 1 장이면 마지막 크기.
  StepInfo step(const uint8_t* rgb_host, const uint8_t* rgb_dev, size_t pitch, const float* K, const float* Twc, int k);
  void stream_reset();
  StreamOpts stream_opts;
  // 결과 점 지도(세계 좌표) [n][in_h][in_w][3] 를 장치에 만든다
  float* points(int n);
  float* depth() { return out_depth_; }
  float* conf() { return out_conf_; }
  Net& net() { return net_; }
  cudaStream_t stream() const { return st_; }
  ScaleMode scale_mode = kUmeyama;
  size_t device_bytes() const;
  size_t weight_bytes() const { return net_.weight_bytes(); }
  int graph_nodes() const { return graph_nodes_; }  // 마지막으로 잡은 그래프의 노드(커널 · 복사) 수

 private:
  Net net_;
  cudaStream_t st_ = nullptr;
  int in_w_, in_h_, slots_, maxB_;
  bool graphs_;
  Arena mem_;
  half* ring_ = nullptr;     // [slots][H][W][3]
  uint8_t* stage_ = nullptr;  // u8 입력 한 장
  uint8_t* pinned_ = nullptr;
  float *out_depth_ = nullptr, *out_conf_ = nullptr, *out_pts_ = nullptr, *dK_ = nullptr, *dT_ = nullptr;
  float* pin_pose_ = nullptr;
  std::vector<float> lastK_, lastT_;
  std::map<std::tuple<int, bool, int>, cudaGraphExec_t> graphs_by_;
  cudaGraphExec_t g_enc_ = nullptr;
  // 스트리밍 링: 칸마다 시점별 블록 출력 [T][C] fp32, K, T_wc, 넣은 순서
  float* kc_ = nullptr;
  float* xcur_ = nullptr;
  std::vector<std::array<float, 9>> kK_;
  std::vector<std::array<float, 16>> kT_;
  std::vector<int64_t> kage_;
  int64_t tick_ = 0;
  double last_scale_ = -1;
  void launch(cudaGraphExec_t& g, const std::function<void()>& work);
  void finish_scale(int n, const float* Twc, RunInfo& info);
  cudaEvent_t e0_, e1_;
  int graph_nodes_ = 0;
};

}  // namespace d3
