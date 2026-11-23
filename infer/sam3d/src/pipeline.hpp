// SAM 3D Objects 추론 흐름: 사진 + 마스크 + 점 지도 → 닫힌 메쉬(물체 틀) + 카메라 틀 자세 · 크기
#pragma once
#include <memory>
#include <string>
#include <vector>

#include "nn/cond.cuh"
#include "nn/meshdec.cuh"
#include "nn/slatflow.cuh"
#include "nn/ssdec.cuh"
#include "nn/ssflow.cuh"

namespace s3dnn {

struct PipeOpts {
  int ss_steps = 4;          // 희소 구조(shortcut) 단계
  int slat_steps = 12;       // 구조 잠재 단계
  float ss_cfg = 0.f;        // 0 = CFG 없음(shortcut 증류 방식)
  float slat_cfg = 0.f;
  bool resident = false;     // 가중치를 장치에 두기(아니면 블록마다 흘려 보냄)
  bool cache_kv = true;      // 교차 주의 KV 를 단계 사이 캐시(SS 740 MB, SLAT 540 MB, 단계마다 하나씩)
  int max_voxels = 10000;    // 64³ 겉 칸 최대(이 수로 버퍼를 미리 잡음, 넘으면 그 물체는 오류)
  uint64_t seed = 42;
};

// 전처리 결과(호스트): 사진 4 장(정규화) · 점 지도 2 장 · 점 지도 정규화(scale, shift: PyTorch3D 카메라 틀)
struct Prep {
  std::vector<uint16_t> img4;   // [4,3,518,518] F16
  std::vector<float> pm2;       // [2,3,518,518]
  float scale[3], shift[3];
};
// rgb [h,w,3] u8, mask [h,w] (0/1), pts [h,w,3] PyTorch3D 카메라 틀(무효 NaN)
Prep preprocess(const uint8_t* rgb, const uint8_t* mask, const float* pts, int w, int h);

struct Result {
  std::vector<float> v;   // [nv·3] 물체 틀([-0.5, 0.5] 정도)
  std::vector<int> f;     // [nf·3]
  float R[9];             // OpenCV 카메라 ← 물체: x_cam = R·(s·x) + t
  float t[3];
  float s;
  int n_voxels = 0;
  float ms[6] = {0, 0, 0, 0, 0, 0};   // 조건 · SS · SS 복호 · SLAT · 메쉬 복호 · FlexiCubes
};

// SS 자세 출력 13(6D 정규화 · 이동 · log 크기 · log 이동 크기) + 점 지도 정규화 → OpenCV 카메라 틀 R · t · s
void decode_pose(const float* pose13, const float scale[3], const float shift[3], Result& r);

class Pipeline {
 public:
  Pipeline(const std::string& weights, const PipeOpts& o);
  // K: [fx 0 cx; 0 fy cy; 0 0 1], depth 미터(0 = 무효), mask 0/1
  Result run(const uint8_t* rgb, const uint8_t* mask, const float* depth, const float* K, int w, int h);
  size_t device_bytes() const;
  PipeOpts& opts() { return o_; }

 private:
  PipeOpts o_;
  pam::SafeTensors st_;
  Stream s_;
  std::unique_ptr<Cond> cond_;
  std::unique_ptr<SSFlow> ssf_;
  std::unique_ptr<SSDec> ssd_;
  std::unique_ptr<SlatFlow> slf_;
  std::unique_ptr<MeshDec> md_;
  SlatGeom geom_;
  Tensor kv_, img_, pm_, ssc_, slc_, xs_, xp_, vs_, vp_, vs2_, vp2_, logit_, sx_, sv_, sv2_, sfe_;
};

}  // namespace s3dnn
