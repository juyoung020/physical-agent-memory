// pam-infer core: 장치에 머무는 프레임(API.md §0-2, §7). 모든 모델이 같은 rgb 를 읽음
#pragma once
#include <memory>

#include "pam/tensor.hpp"

namespace pam {

struct Frame {
  Stream stream;         // 디코드 스트림(텐서보다 먼저 선언: 텐서가 먼저 풀림)
  Tensor rgb;            // [h, w, 3] u8
  int w = 0, h = 0;
  cudaEvent_t ready = nullptr;   // 디코드 끝(모델 스트림이 cudaStreamWaitEvent 로 기다림)
  Tensor instances;      // [h, w] u8: 0 = 배경, k = k 번째 인스턴스(pam_segment_frame 이 채움, pam_embed_boxes 가 마스크로 씀)
  ~Frame();
  void wait_on(cudaStream_t s) const { PAM_CUDA(cudaStreamWaitEvent(s, ready, 0)); }
};
// JPEG 을 핀드 메모리로 한 번 올리고 nvJPEG 로 풂(기다리지 않음)
std::unique_ptr<Frame> frame_from_jpeg(const uint8_t* jpg, size_t n);

}  // namespace pam
