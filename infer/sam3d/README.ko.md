# pam-sam3d — 닫힌 물체 메쉬(SAM 3D Objects 직접 CUDA)

손목 카메라가 처음 본 물체에 뒷면 · 바닥까지 닫힌 3D 메쉬를 주고, 여러 시점 깊이와 집게 접촉으로 다듬어 물리 엔진 · 잡기 계산에
넘긴다. Meta SAM 3D Objects 를 pam-infer core 위 직접 짠 CUDA 로 돌린다(실행 중 TensorRT · PyTorch 없음).

## 흐름

```text
RGB + SAM 3 마스크 + DA3 깊이 + K
  → 전처리(1.2 배 자르기, antialias 518, 물체 중심 SSI 점 지도 정규화)               공식과 같음(F16 반올림만)
  → 조건 토큰: DINOv2-L/14-reg ×4(사진 · 마스크 × 잘림 · 전체) + 점 지도 조각 묻기   SS 7528 · SLAT 5496 토큰
  → 희소 구조 흐름(MoT DiT 24 블록, shortcut 표본)  → 16³×8 잠재 + 자세(6D 회전 · 이동 · log 크기)
  → 희소 구조 복호(조밀 3D 합성곱) → 64³ 점유 → 겉 칸
  → 구조 잠재 흐름(희소 합성곱 U-Net + 32³ DiT 24 블록) → 칸마다 SLAT 8
  → SLAT 메쉬 복호(창 주의 12 + 나누기 희소 합성곱 2) → 256³ 특징 → FlexiCubes
  → 닫힌 메쉬(물체 틀, 긴 변 약 1) + OpenCV 카메라 틀 T_cam_obj · 크기
```

커널: core `pam::ops` 의 텐서 코어 GEMM · 주의, FA2 식 주의(머리 64, `mma.sync`), 모아 곱하는 3D 합성곱(조밀 · 부분다양체 희소),
퓨즈드 adaLN · LayerNorm, GroupNorm, 창별 가변 길이 주의. 가중치는 핀 호스트 메모리에 두고 블록마다 흘려 보내거나(신경망마다 장치
약 150 MB) 장치에 상주(`resident`, 4.2 GB). 교차 주의 K · V 는 표본 단계 사이 캐시(SS 740 MB, SLAT 540 MB, 한 번에 하나).

## API

- core v2.3: `pam_open("sam3d", models/sam3d)` → `pam_object_mesh(rgb, w, h, mask, depth, K, out)`. `face_label` 1 = 입력 시점에서
  보인 면, 0 = 추정한 면. `vert_conf` 1 / 0.3. 단계 수 `SAM3D_STEPS=ss,slat`(기본 4,12).
- `include/pam/sam3d.h`(Rust: `rust/`, 크레이트 `pam-sam3d`):

```text
pam_s3d_open / pam_s3d_generate     사진 + 마스크 + 깊이 + K → 메쉬 · T_cam_obj · 크기 · 단계 시간
pam_s3d_depth_points                깊이 + 마스크 + K → 카메라 틀 점
pam_s3d_align                       보이는 부분 ICP + Umeyama → 미터 T_cam_obj · 크기 · 잔차
pam_s3d_bake_scale                  메쉬 → 미터 물체 틀
pam_s3d_refine_views                다른 시점 깊이 TSDF + 생성 거리장 섞기 → 닫힌 메쉬, MEASURED/INFERRED 표지
pam_s3d_refine_contact              턱 축 두께 := 잰 벌림(arXiv 2512.05079 의 접촉 제약을 축 크기 하나로)
pam_s3d_watertight / _simplify      복셀 채움 + 사면체 행진 / QEM(닫힘 유지, 물리용 ≤ 2k 면)
pam_s3d_convex_decomp               복셀 재귀 자르기(V-HACD 식 오목도) → 꼭짓점 64 이하 볼록 껍질
```

## 공식 구현과 일치

참고: 공식 코드를 저장소 밖에서 한 번 돌림(CPU, F32), 손목 사진 `eraser_1123/ep_000000/rgb_0000`, 같은 가중치 · 같은 잡음.
도구 `sam3d_parity`.

| 단계 | 결과 |
|---|---|
| 전처리(자르기 · 크기 바꿈 · 점 지도 정규화) | 최대 차 1e-3(F16 반올림), NaN 자리 같음 |
| 조건 토큰(DINOv2 ×4 + 점 지도 + 투영) | cos 0.99993(SS) · 0.99995(SLAT) |
| 희소 구조 흐름, shortcut 4 단계 | 잠재 cos 0.999999, 자세 차 2e-3 이내 |
| 희소 구조 복호 | 64³ 점유 IoU 1.000 |
| SLAT 흐름, 12 단계 | cos 1.000000 |
| 메쉬 복호(256³, 101 채널) | cos 1.000000 |
| FlexiCubes | 꼭짓점 · 면 수 같음(135 938 / 271 868) |
| 자세 풀기 | 회전 7e-8, 이동 · 크기 같음 |

## 속도 · 메모리(RTX 5070 Ti, 다른 프로세스가 70–100 % 쓰는 중)

| 단계(SS, SLAT) | 물체 하나 | 내역(조건 · SS · SLAT · 메쉬 복호 · FlexiCubes) |
|---|---|---|
| 2, 8 | 1.8–2.3 s | 0.14 · 0.31 · 0.62 · 0.18 · 0.19 s |
| 4, 12 | 2.2–3.0 s | |

장치 버퍼는 생성기를 열 때 모두 잡고 생성 중에는 할당하지 않음: 가중치 흘려 보냄 · `max_voxels` 10 000 · K/V 캐시에서 3.5 GB(`SAM3D_MAX_VOXELS`, `SAM3D_KV_CACHE=0` 이면 0.74 GB 줄어듦). 겉 칸이 더 많은 물체는 그 물체만 오류. 가중치 상주면 +4.2 GB. `sam3d_oom_test` 가 메모리 모자란 열기 → 오류 · 전부 풀림 · GPU 컨텍스트 정상을 확인.

## 실측 평가

`eval/`(Rust, 자기 작업 공간): 손목 에피소드의 FK 카메라 자세 · DA3 여러 시점 깊이 · SAM 3 마스크로 돌리고, 잰 상자(지우개
72 × 27 × 12 mm)와 견줌. 단계: A 한 시점 생성 · A′ + 보이는 깊이에 미터 맞춤 · B + 여러 시점 다듬기 · C + 집게 접촉. 정답 상자를
맞춘 뒤 축별 치수 오차 · 대칭 Chamfer · IoU · 보인/추정 꼭짓점 평균 거리. 결과 `data/sam3d/eval/eval.md` 와 에피소드마다 그림
(사진 · 메쉬 겹침 · 물체 틀 렌더).

```bash
cd infer/sam3d/eval && CARGO_TARGET_DIR=../../../target cargo run --release -- --object eraser:72x27x12 --eps 0,1,2 --views 6
```

## 가중치 · 라이선스

SAM 3D Objects 가중치: Meta `facebook/sam-3d-objects`(Hugging Face, 승인 필요), **SAM License**. `sam3d_ckpt2st` 가 PyTorch
체크포인트를 pickle 실행 없이 safetensors 로 바꾸고, `sam3d_pack` 이 실행용 `models/sam3d/sam3d.safetensors`(F16 행렬, 4.2 GB)를
만든다. FlexiCubes 표: NVIDIA FlexiCubes(Apache-2.0). 이 폴더의 코드는 PAM 저장소 라이선스.
