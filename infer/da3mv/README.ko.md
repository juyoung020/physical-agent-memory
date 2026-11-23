# pam-da3mv — 여러 시점 · 자세 조건 미터 깊이(Depth Anything 3)

Depth Anything 3 any-view 모델(`DA3-LARGE`, `DA3-GIANT`)에 손목 키프레임 K = 2–8 장과 팔 FK 로 아는 카메라 자세 · 내부 파라미터를 함께 넣어, 시점끼리 맞는 미터 깊이 · 신뢰도 · 세계 점 지도를 낸다. 순수 C++17 / CUDA 12.8(sm_120): safetensors 를 직접 읽고, 모든 연산이 직접 짠 커널(에필로그 퓨즈 텐서코어 GEMM · 암묵 GEMM 3×3 conv, FA2 식 flash 주의, QK-norm + 2D RoPE 퓨즈, LayerNorm, SwiGLU, DPT 머리 연산)이며, 신경망 전체가 K 마다 CUDA 그래프 하나다. 실행 의존성은 CUDA 런타임뿐. 영어: [README.md](README.md).

## 흐름

1. **키프레임**은 장치 링버퍼에 한 번 들어간다(`da3mv_put` 호스트 RGB, `da3mv_put_device` 장치 프레임): OpenCV 와 같은 INTER_AREA 로 504 × 378(640 × 480 입력) + ImageNet 정규화, fp16. 같은 키프레임을 다시 올리지 않는다.
2. **자세**(OpenCV 카메라 → 세계, m)는 공식 `api.py` 와 똑같이 정규화: 첫 시점 기준, 카메라 중심 거리 중앙값(≥ 0.1)으로 나눔. 카메라 부호기가 (t, 사원수, 시야각)을 시점마다 카메라 토큰 하나로 바꾼다.
3. **등뼈**: `alt_start` 블록부터 시점별 / 전체 시점 주의를 번갈아 하는 DINOv2(QK-norm, 2D RoPE), 카메라 토큰이 CLS 자리에 들어간다. 출력 층 = [마지막 시점별 블록, 정규화한 전체 시점 블록] 이어 붙임.
4. 시점마다 **DualDPT 깊이 가지**(깊이 = exp, 신뢰도 = exp + 1)와 **카메라 복호기**(t, q, 시야각).
5. **미터 크기**: 신경망이 낸 카메라 중심 → 입력(FK) 카메라 중심 Umeyama Sim(3) 크기(시점 2 장 이상)를 깊이에 곱한다(공식 `api.py` 는 나누지만 공식 벤치 코드와 책상 확인은 곱하기 — 결과 참고). 깊이는 장치에서 입력 크기로 되돌린다.

## API

C ABI `include/da3mv.h`, Rust 크레이트 `rust/`(`pam-da3mv`, `build.rs` 가 CMake 로 엔진을 빌드해 정적 링크). pam-infer 안에서는 `libpam_da3mv.a` 로 `pam_open("da3mv")`(`pam_depth_mv`, 장치 프레임을 복사 없이 읽는 `pam_depth_frames`)에도 등록된다.

```text
da3mv_open(dir, w, h, opts)          DA3-LARGE / DA3-GIANT 폴더, 입력 크기. opts: max_views, slots, scale_mode, proc_res, no_pose
da3mv_put / da3mv_put_device         키프레임 → 링버퍼 칸(한 번 전처리, GPU 에 남음)
da3mv_run(n, slots, K, T_wc, ...)    깊이 · 신뢰도 [n][h][w] 는 장치에 남음(da3mv_depth_dev, da3mv_conf_dev). 호스트 복사는 선택.
                                     info = 크기, GPU ms, 호스트 호출 수
da3mv_points(n)                      세계 점 [n][h][w][3](장치, 호스트 복사 선택)
da3mv_infer(...)                     put + run 한 번에
da3mv_select_views(n, T_wc, speed, target, k, opts)
                                     키프레임 고르기(호스트, 모델 없이): 대상 먼저, 그다음 카메라 중심 최원점 표집. 고른 것끼리
                                     기선 ≥ min_baseline(기본 5 cm), 대상과 거리 ≤ max_dist, 광축 각 ≤ max_angle_deg, 관절 속도 ≤ max_speed
da3mv_device_bytes / da3mv_weight_bytes   쓰는 메모리 / 상주 가중치
da3mv_step(rgb | rgb_dev, K, T_wc, k)      스트리밍: 현재 사진 + 내부 링 키프레임 k-1 장(아래). 현재 사진의 깊이 · 신뢰도는 장치에 남음
da3mv_stream_config / da3mv_stream_reset   키프레임 정책(kf_min_dist 2 cm, kf_min_angle 8°, 고르기 설정) / 링 비우기
```

**스트리밍**(`da3mv_step`, 실시간 지도용): 매 프레임 = 현재 사진 + `slots` 칸 키프레임 링에서 고른 최대 k − 1 장(`da3mv_select_views` 규칙, 현재 사진이 첫째). 첫 교차 시점 블록 전의 시점별 블록은 다른 시점 · 자세와 무관해서, 키프레임마다 블록 `alt_start − 1` 뒤 토큰을 한 번 캐시하고(LARGE 키프레임당 4 MB) 현재 사진만 인코딩한다. 교차 시점 블록, 전 시점 카메라 복호기, 현재 사진의 DPT 머리는 매 프레임 돈다. 현재 사진이 링의 모든 키프레임과 2 cm 이상 또는 8° 이상 다르면 새 키프레임(가장 오래된 칸 교체). 미터 크기는 같은 FK 자세 Umeyama(한 장이면 마지막 크기). 캐시 경로 깊이는 같은 시점의 묶음 경로와 비트까지 같다(`rust/examples/mvstream`).

메모리: 장치 메모리는 열 때 한 번 `cudaMallocAsync` 로 잡고(묶음마다 할당 없음), pam-infer 안에서는 core 프로세스 풀(`Tensor::empty`, `set_memory_limit` 상한에 셈)에서 받는다. 가중치는 fp16(행렬) · fp32(bias, 정규화)로 상주: LARGE 758 MB, K = 4 에서 엔진 전체 1.42 GB.

약속: `K` 행 우선 3×3(입력 화소, 화소 중심 = 칸 번호 + 0.5, PAM `kin::Intr` 과 같음), `T_wc` 행 우선 4×4(OpenCV 카메라: x 오른쪽 · y 아래 · z 앞 → 세계, m), 깊이 = 광축 거리.

따로 빌드: `cmake -S infer/da3mv -B infer/da3mv/build -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.8/bin/nvcc && cmake --build infer/da3mv/build -j`. 가중치: `~/pam/models/da3/DA3-LARGE`, `~/pam/models/da3/DA3-GIANT`(Hugging Face `depth-anything/DA3-LARGE` · `DA3-GIANT` 의 `config.json` + `model.safetensors`).

## 도구

| 도구 | 하는 일 |
|---|---|
| `da3mv_parity <모델> <기준 폴더> <views.json>` | 공식 PyTorch fp32 덤프(저장소 밖에서 한 번 만듦)와 층별 비교 |
| `da3mv_bench <모델> [K] [반복] [w] [h] [stream]` | K 시점 한 묶음 또는 스트리밍 한 걸음 지연(CUDA 그래프) · 메모리 |
| `da3mv_kbench` | 커널 처리량(GEMM, conv, 주의) |
| `rust/examples/mvdump` | 데모 녹화의 평가 장면마다 키프레임 K 장을 골라(FK 자세, 카메라 지연 0.23 s) 깊이를 PAM `Da3File`(`DA3L0001`)로 씀 |
| `da3mv_core_test <모델> [K]` | pam-infer core 로 `pam_open("da3mv")` + `pam_depth_mv`, core 풀 사용량 |
| `rust/examples/mvstream <모델> <에피소드> [K]` | 데모 에피소드를 `da3mv_step` 으로 흘림: 프레임당 GPU 시간, 키프레임, 스트리밍 ↔ 묶음 깊이 |
| `rust/examples/mveval` · `mvpeek` · `mvpose` | 깊이 파일의 책상 · 지우개 지표(정답 상자 투영) · 한 장면 높이 지도 · 시점 + 자세 JSON |

## 결과(RTX 5070 Ti, PAM 실시간 · 재생 서버와 함께 씀)

**수치 일치**(공식 PyTorch fp32, 자세 조건, `eraser_1123/ep_000005` 실물 손목 키프레임 5 장 + FK 자세) — 우리 fp16 엔진:

| | DA3-LARGE | DA3-GIANT |
|---|---|---|
| 깊이 상대 L2 · 화소 p99 | 2.2e-4 · 1.3e-3 | 1.8e-4 · 6.0e-4 |
| 신뢰도 상대 L2 | 1.6e-3 | 2.0e-3 |
| 카메라 복호 최대 차 | 1.9e-4 | 4.7e-4 |
| 출력 특징(4 층) cos | ≥ 0.99999 | ≥ 0.99998 |
| 자세 정규화(C++ ↔ `api.py`) | 3e-7 | 3e-7 |
| Umeyama 크기 | 0.21923 ↔ 0.21918 | 0.20126 ↔ 0.20125 |

**정확도**: PAM `depthcmp` 장면(데모 455 장, 지우개 72 × 27 × 12 mm, 책상 z = −0.015, 지우개 마스크는 분할기, 책상 AbsRel 은 맞춤에 안 쓴 0.10–0.35 m 책상 화소). MV = 같은 에피소드에서 고른 키프레임 8 장(카메라 중심 최원점 표집, 20 cm · 35° 안), FK 자세 + 지연 0.23 s, 504 × 378.

| 방법 | 책상 AbsRel | 윗면 높이 오차 mm(장면 · 에피소드 중앙) | 크기 mm(중앙) |
|---|---|---|---|
| DA-V2 base + 책상 선형 맞춤(PAM 기존) | 0.033 | 11.3 · 9.0 | 54 × 23 × 13 |
| DA-V2 base, FK 평면 × 비 | 0.033 | 8.7 · 5.3 | 58 × 24 × 15 |
| DA3 Metric-L 한 장(`da3.dl`) 그대로 | 0.943 | 178 · 183 | — |
| DA3 Metric-L 한 장 + 책상 맞춤 | 0.046 | 23.7 · 20.5 | 30 × 23 × 13 |
| **MV DA3-LARGE 미터(Umeyama 크기, 맞춤 없음)** | 0.090 | 13.6 · 16.6 | 55 × 24 × 15 |
| **MV DA3-LARGE + 책상 선형 맞춤** | **0.027** | 9.8 · 8.6 | 54 × 23 × 12 |
| MV DA3-LARGE, 흔들림 적은 키프레임만(< 0.3 rad/s) + 맞춤 | 0.029 | 10.6 · 9.3 | 50 × 23 × 12 |
| MV DA3-LARGE 644 × 490 + 맞춤 | 0.029 | 10.0 · 9.6 | 53 × 24 × 12 |
| MV DA3-LARGE 자세 조건 없이 + 맞춤 | 0.029 | 9.2 · 8.3 | 53 × 23 × 12 |
| MV DA3-GIANT, 흔들림 적은 키프레임 + 맞춤 | 0.035 | 11.9 · 9.9 | 55 × 23 × 14 |

- 책상 맞춤 없는 미터 크기는 치우침이 없지만(786 장 책상 깊이 비 중앙 1.005) 묶음마다 ±10–20 % 흔들린다(p10 0.88, p90 1.20): 키프레임 기선이 몇 cm 뿐. FK 책상 맞춤을 하면 MV 깊이의 책상 오차가 모든 방법 중 가장 작다(0.027).
- 12 mm 지우개는 해 본 모든 설정(흔들림 적은 시점, 높은 해상도, Giant, 자세 조건 없음)에서 납작하게 나온다(맞춤 뒤 윗면 중앙 책상 위 3–4 mm). 높이 · 크기는 DA-V2 FK 평면 × 비보다 낫지 않다.
- 공식 `api.py` 는 Umeyama 크기를 `depth /= scale` 로 적용해 여기서 책상이 4–5 m 로 나온다. 공식 벤치 코드처럼 곱하면 위의 치우침 없는 책상 비가 된다.
- 고른 것끼리 기선 ≥ 5 cm 인 키프레임(`da3mv_select_views`, 20 cm · 35° 안)은 데모 녹화에서 드물다(장면당 8 장 대신 중앙 3 장). 책상 맞춤을 하면 책상 오차 0.031, 지우개 높이 오차 10.6 mm 로 같다. 기선을 키우려면 보기 전용 움직임이 필요하다.
- GIANT 는 이 자료에서 더 정확하지 않고 1.5–3 배 느리다. 기본은 LARGE.

**속도**(한 묶음, CUDA 그래프. 입력 640 × 480, 신경망 504 × 378. GPU 를 PAM 실시간 · 재생과 함께 써서 p50 / 30 번 중 최소. 최소값은 단독 커널 시간 합과 맞음):

| K | DA3-LARGE | DA3-GIANT |
|---|---|---|
| 2 | 53 / 41 ms | 155 / 146 ms |
| 4 | 123 / 83 ms | 315 / 296 ms |
| 8 | 243 / 169 ms | 655 / 488 ms |
| 스트리밍 K = 4(현재 + 캐시 키프레임 3) | 최소 53 ms(묶음 83), PAM 서버가 돌 때 데모 에피소드 p50 55–90 ms | — |
| 스트리밍 K = 8(현재 + 캐시 키프레임 7) | 최소 129 ms(묶음 170) | — |

장치 메모리(가중치 + 버퍼): LARGE K = 4 1.42 GB(가중치 758 MB), K = 8 1.66 GB, GIANT 3.31 / 3.69 GB. 묶음마다 호스트 호출은 3 + K 번(자세 올림, 링버퍼 칸 복사 K, 그래프 띄우기 하나(LARGE K = 8 은 노드 704), 출력 크기 되돌림), 오가는 복사는 36 B × K 씩, 깊이는 장치에 남는다. 커널 처리량(`da3mv_kbench`, 20 번 중 최소): GEMM 57–74 TFLOPS, 3×3 conv 26–62 TFLOPS, flash 주의 75 TFLOPS(7,784 토큰) / 66 TFLOPS(8 × 973 토큰). 자세히: [BENCH.md](BENCH.md).

## 라이선스

이 폴더의 코드는 PAM 저장소 라이선스(`LICENSE.md`)를 따른다. Depth Anything 3 구조(ByteDance, 코드 Apache-2.0)를 C++/CUDA 로 따로 구현한 것이다. `DA3-LARGE` · `DA3-GIANT` 가중치는 **CC BY-NC 4.0**(비상업 용도만)이며 `~/pam/models/da3/` 에 받아 두고 커밋하지 않는다.
