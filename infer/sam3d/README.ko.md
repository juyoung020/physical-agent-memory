# pam-sam3d — 닫힌 물체 메쉬

손목 카메라가 처음 본 물체에 뒷면 · 바닥까지 닫힌 3D 메쉬를 주고, 여러 시점 깊이와 집게 접촉으로 다듬어 물리 엔진 · 잡기 계산에 넘기는 모듈. 언어는 C++17 · CUDA 12.8, 의존성은 pam-infer core.

## 지금 상태

| 단계 | 상태 |
|---|---|
| 생성(사진 + SAM 3 마스크 → 메쉬, Meta SAM 3D Objects) | `pam_open("sam3d")` 로 등록. 가중치(`facebook/sam-3d-objects`) 접근 승인을 기다리는 중이라 열면 오류를 돌려줌 |
| 미터 맞춤(보이는 부분 ↔ DA3 + FK 점, 강체 + 크기) | 됨 |
| 여러 시점 다듬기(관측 TSDF + 생성 거리장 섞기, 꼭짓점 MEASURED/INFERRED) | 됨 |
| 집게 접촉(두 턱 점 + 폭 → 닫는 축 두께) | 됨 |
| 닫기 · 간소화(≤ 2k 면) · 볼록 분해 | 됨 |

## 흐름

```text
사진 + 마스크 + K ──(pam_object_mesh)──▶ 모델 단위 메쉬 + T_cam_obj + scale
     DA3 깊이 + 마스크 ──(pam_s3d_depth_points)──▶ 카메라 틀 점
메쉬 + 점 ──(pam_s3d_align)──▶ 미터 T_cam_obj · scale · 잔차(rms · 중앙값)
pam_s3d_bake_scale → 물체 틀 미터 메쉬
pam_s3d_watertight(64) → pam_s3d_simplify(2000) → 물리 · 잡기용 메쉬
새 시점들 ──(pam_s3d_refine_views)──▶ 다시 짠 닫힌 메쉬(관측 닿은 꼭짓점 MEASURED)
집게 닫힘 ──(pam_s3d_refine_contact)──▶ 닫는 축 두께 = 잰 폭(접촉 꼭짓점 CONTACT)
pam_s3d_convex_decomp(48, 16 껍질, 껍질당 64 꼭짓점) → ~/pam/physics 볼록 껍질
```

- C ABI: `include/pam/sam3d.h`. Rust: `rust/`(`pam-sam3d` 크레이트, 링크는 `pam-infer-sys` 가 `libpam_sam3d.a` 를 whole-archive 로).
- 좌표: 물체 틀(미터), 카메라 틀 OpenCV, 행렬 4×4 행 우선, `x_cam = R·(scale·x_obj) + t`.

## 방법

- **닫기**: 표면을 res³ 마디 격자에 찍고 한 칸 불려 작은 구멍을 막은 뒤 바깥을 6-이웃으로 채움 → 안 = 바깥 아님 → 한 칸 깎음 → 3×3×3 흐림 → 사면체 행진(정육면체마다 같은 대각선의 6 사면체, 모서리 공유로 닫힌 다양체) → 꼭짓점을 원래 면의 가장 가까운 점에 붙임.
- **간소화**: QEM 모서리 접기, 링크 조건(공통 이웃 2) · 면 뒤집힘 검사로 닫힘 유지.
- **볼록 분해**: 닫힌 메쉬를 복셀로, 오목도 = (껍질 부피 − 복셀 부피) / 전체 부피. 가장 오목한 조각을 축 평면 후보(축마다 12)에서 두 쪽 껍질 부피 합이 가장 작게 자르고 연결 성분으로 나눔. 내보낼 껍질 = 칸 가운데 + 메쉬 꼭짓점의 볼록 껍질, 꼭짓점이 많으면 가장 먼 점 표본으로 줄임.
- **미터 맞춤**: 깊이 버퍼로 보이는 꼭짓점을 고르고 보이는 면에서 표본. 관측 → 모델, 보이는 모델 → 관측 양방향 짝(각각 가까운 80%)으로 Horn 사원수 + 크기(Umeyama) 를 되풀이(4 × 15 회, 바깥 고리마다 보임 다시 계산).
- **여러 시점 다듬기**: 생성 메쉬 부호 거리장 위에 시점별 관측 TSDF 를 섞음. 표면 앞은 trunc(기본 3 칸)까지, 표면 뒤는 얕게(1.5 칸)만, 깊이 경계 화소의 뒤쪽은 버림(옆면 부풂 방지), 마스크 밖에서 뒤에 다른 것이 보이면 빈 공간으로 깎음. 관측 무게가 있는 마디는 관측, 없는 마디는 생성 → 사면체 행진 → 가장 큰 덩어리.
- **집게 접촉**: 두 접촉점을 잇는 축 a, 가운데 c. 직선이 메쉬를 지나는 구간 [tmin, tmax](없으면 축 둘레 원기둥 안 꼭짓점 투영)을 폭 w 로: `t' = (t − (tmin+tmax)/2) · w/(tmax−tmin)`, 축 방향만 바꿈. 접촉점 둘레 꼭짓점은 CONTACT. (arXiv 2512.05079 의 접촉 제약을 축 크기 하나로 줄인 꼴.)

## 시험(`sam3d_geom_test`)

합성 지우개(72 × 27 × 12 mm, 흰 상자)를 생성 메쉬 흉내(두께를 16 mm 비율로 틀리게, 잡음 0.3%)로 두고 640 × 480, f = 600 카메라 깊이를 광선 추적해 씀. CPU 한 코어(Ryzen) 시간.

| 단계 | 결과 | 시간 |
|---|---|---|
| 닫기(res 64) | 47k 면, 닫힘, 부피 +1.3% | 54 ms |
| 간소화 → 2000 면 | 닫힘, 부피 차 < 0.1% | 415 ms |
| 미터 맞춤(크기 30% · 회전 8° · 위치 1 cm 틀린 초기값) | rms 0.27 mm, 크기 0.0716(참 0.072) | 330 ms |
| 네 시점 다듬기 + 간소화 | 71.5 × 28.7 × 12.5 mm(참 72 × 27 × 12), 꼭짓점 95% MEASURED | 124 ms |
| 접촉(폭 12 mm) | 축 두께 16.2 → 12.0 mm | < 1 ms |
| 볼록 분해 | 지우개 2 껍질(부피 +6%), L 자 2 껍질(+3%) | 30–60 ms |

```bash
cmake -S infer -B infer/build -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.8/bin/nvcc -DPAM_MODELS="sam3d" && cmake --build infer/build -j
infer/build/sam3d/sam3d_geom_test data/sam3d     # OBJ 를 data/sam3d 에(MEASURED 초록, CONTACT 빨강)
```

## 가중치 · 라이선스

- SAM 3D Objects 가중치: Meta `facebook/sam-3d-objects`(Hugging Face, 승인 필요), **SAM License**(Meta). 받은 체크포인트(`.ckpt` · `.pt`)를 C++ 변환 도구로 한 번 safetensors 로 바꿔 `~/pam/models/sam3d/` 에 둠. 라이선스 원문은 `~/pam/models/sam3d/LICENSE`.
- 이 폴더의 코드는 PAM 저장소 라이선스(`LICENSE.md`).
