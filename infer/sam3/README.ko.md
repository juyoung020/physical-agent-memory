# pam-sam3 — SAM 3 글 프롬프트 분할 + 추적기(직접 짠 CUDA)

PAM 용 Meta SAM 3(`facebook/sam3`, 8.48 억 매개변수): 손목 카메라 프레임에서 글 프롬프트("eraser", "plastic bag" …)로
물체 인스턴스를 나누고(마스크 · 상자 · 점수), SAM 3 추적기(메모리 주의)로 검출 키프레임 사이에 마스크를 이어 간다.
C++17 · CUDA 12.8(sm_120)만: `model.safetensors` 를 직접 읽고 모든 연산이 직접 짠 커널이다 — 텐서 코어 GEMM(`mma.sync`,
cp.async 파이프라인, 편향 · 활성 · 잔차 · 픽셀 섞기 · 암묵 im2col 합성곱 퓨즈), FA2 식 flash 주의(임의 간격, 가산 bias, 인과,
머리 차원 16/32/64/256, 값 차원 따로), RoPE · LayerNorm · GroupNorm, 검출기 · 추적기 도우미. 프레임 단계마다 CUDA 그래프.
런타임 의존성은 CUDA 런타임(+ core 의 nvJPEG). 영어: [README.md](README.md). 속도 · 정확도: [BENCH.md](BENCH.md).

## 하는 일

1. **비전** — PE ViT-L+ 백본(32 층, 1008² 입력, 창 24 주의 + 전역 4 층, 2D RoPE)과 목 둘(검출 · 추적). 입력 크기 바꿈은 공식
   전처리와 비트 단위로 같다(torchvision uint8 분리 크기 바꿈, int16 가중치). 추적만 하는 프레임은 추적 목만 돈다.
2. **글** — CLIP BPE 토큰화(C++) + 24 층 글 인코더. 프롬프트 문자열마다 특징을 저장해 두므로 고정된 책상 어휘는 첫 프레임 뒤엔 비용이 없다.
3. **검출**(키프레임) — 사진 · 글을 섞는 DETR 인코더 6 층, 디코더 6 층(질의 200, 존재 토큰, 상자 상대 위치 bias 로 상자 다듬기),
   내적 점수, 픽셀 디코더. 마스크는 점수 문턱을 넘은 질의만 계산. 점수 = sigmoid(로짓)·sigmoid(존재).
   프롬프트는 `max_prompts` 개씩 한 묶음으로 돈다.
4. **추적기**(키프레임 사이) — 남은 검출마다 추적을 심는다(마스크 → SAM 프롬프트 인코더 + 마스크 디코더로 물체 포인터,
   메모리 인코더로 공간 메모리). 추적 단계 = 그 추적의 메모리(조건 프레임 + 최근 `mem_frames − 1` 프레임 + 물체 포인터)에
   메모리 주의 → SAM 마스크 디코더(마스크 3 개 중 IoU 예측이 가장 높은 것) → 새 메모리 인코딩.
   다음 키프레임에서 검출과 추적을 짝짓는다(같은 프롬프트, 288² 마스크 IoU > 0.5): 짝지은 추적은 번호를 그대로 두고 검출을
   새 조건 프레임으로 받으며(최대 4), 짝 없는 검출은 새 추적, `keep_alive` 번 넘게 짝이 없는 추적은 지운다.

"전부 나누기"는 일반 프롬프트("object" 등)를 넣어 쓴다(SAM 3 은 개념 단위로 나눔).

## 쓰는 법

C ABI `include/sam3.h`, Rust 크레이트 `rust/`(`pam-sam3`, `pam-infer-sys` 를 통해 링크). pam-infer 안에서는
`pam_open("sam3")` 로도 붙는다(`pam_segment` · `pam_segment_frame`, `track` = 0 키프레임 / 1 추적 단계).

```text
sam3_open(dir, opts)                    models/sam3 폴더; opts: max_prompts(4), max_objs(6), tracker(1), max_tracks(16), mem_frames(7),
                                        img(1008; 672 = 빠른 검출 전용), f16_accum(0), work_mb(0 = 자동)
sam3_segment(rgb, w, h, prompts, thr)   키프레임: 검출(+ 추적 짝 · 씨앗) → 인스턴스
sam3_track(rgb, w, h)                   추적 단계 → 보이는 추적 인스턴스
sam3_segment_dev(rgb_dev, …, track)     장치 RGB 버퍼에서 바로(호스트 복사 없음)
sam3_free · sam3_reset_tracks · sam3_timing · sam3_gpu_bytes
```

`sam3_instance`: `prompt`(프롬프트 목록 번호), `score`, 모델 상자 `box[4]`(xyxy 화소), 마스크 감싸는 상자 `x0,y0,x1,y1`(반열림),
`track_id`, `mask` = 그 상자로 자른 (x1−x0)·(y1−y0) 바이트(0/1, 행 우선). 마스크는 공식 후처리와 같다: sigmoid → 프레임 크기로
쌍선형 → > 0.5.

```rust
let mut m = pam_sam3::Sam3::open("models/sam3", &pam_sam3::Opts::default())?;
let dets = m.segment(&rgb, 640, 480, &["eraser", "pen", "cable"], 0.5)?;   // 키프레임(2–5 Hz)
let trk = m.track(&rgb, 640, 480)?;                                         // 그 사이
```

PAM 연결 메모:
- 책상 어휘 전체를 한 번에 넘기면 된다(4 개씩 나눠 돎, 글 특징은 저장). 문턱 0.5 가 공식 기본.
- 키프레임에서 돌려준 `track_id` 가 추적 단계 결과와 같은 물체 번호다. 추적 단계는 보이는(물체 로짓 > 0) 것만 돌려준다.
- 추적 단계 시간은 백본 한 번 + 물체당 메모리 주의(물체 수에 비례). `mem_frames = 3` 이면 메모리 주의가 약 2 배 빠르다.
- GPU 메모리는 기본 설정에서 약 2.6 GB(가중치 1.54 GB + 판 0.95 GB, core 프로세스 풀). `sam3_gpu_bytes` 로 본다.

빌드(혼자): `cmake -S infer -B target/sam3-build -DPAM_MODELS=sam3 -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.8/bin/nvcc -DCUDAToolkit_ROOT=/usr/local/cuda-12.8 && cmake --build target/sam3-build -j`.
Rust: `pam-infer-sys` 를 `PAM_MODELS` 에 `sam3` 를 넣어 빌드(예: `PAM_MODELS="pe;dino;sam3"`)하고 `pam-sam3` 에 의존.
가중치: `~/pam/models/sam3/`(Hugging Face `facebook/sam3` 의 `model.safetensors` · `vocab.json` · `merges.txt`, 승인 필요).

## 도구

| 도구 | 하는 일 |
|---|---|
| `sam3_parity <models/sam3> <기준 폴더> <사진 뿌리> [layers]` | 저장소 밖에서 HF transformers 로 한 번 만든 기준(PAMT0001)과 견줌: 층별, 끝까지(마스크 · 점수), 추적 전파 |
| `sam3_bench <models/sam3> <사진.jpg> [반복] [mem_frames]` | 단계별 시간, 커널 launch 수, H2D/D2H 바이트, 메모리 |
| `sam3_kern_test` | GEMM · 주의 커널을 CPU 기준과 견주고 처리량을 잼 |

## 파일

`src/gemm.cuh, gemm.cu` 텐서 코어 GEMM + 합성곱 · 역합성곱 출력 처리 · `src/attn.cu` flash 주의 · `src/ops.cu` 나머지 커널 ·
`src/model.cpp` 신경망(비전 · 글 · 검출기 · 추적기) · `src/sam3.cpp` 검출 + 추적 실행기 · `src/tokenizer.cpp` CLIP BPE ·
`src/abi.cpp` C ABI + pam-infer 등록.

## 사용 허가(라이선스)

SAM 3 가중치와 코드는 **SAM License**(Meta, 2025-11-19 판, `models/sam3/LICENSE`)를 따른다:
SAM 자료를 쓰고 · 복제하고 · 배포하고 · 파생물을 만들고 · 고칠 수 있는 비독점 · 전 세계 · 무상 허가.
자료나 파생물을 배포할 때는 같은 계약으로, 계약서 사본을 함께 준다. 이를 써서 낸 연구 발표에는 SAM 을 썼다고 밝힌다.
관련 법과 무역 통제를 따른다(ITAR · 군사 · 무기 · 핵 · 첩보 용도 금지). 다른 이의 역공학을 끌어들이거나 부추기는 쓰임은 계약 위반이다.
"있는 그대로" 제공(보증 · 책임 없음). 위반 시 Meta 가 계약을 끝낼 수 있고, 조건은 Meta 가 고칠 수 있다.
이 폴더는 추론 코드를 다시 구현한 파생물로 위 조건으로 배포하며, 가중치는 `models/`(git 밖)에 둔다.
