# Physical Agent Memory (PAM)

**손목 웹캠 하나로 만드는 로봇팔의 장기 3D 물체 기억과 실시간 디지털 트윈.**

[English](README.md)

PAM 은 SO-101 팔([skillarm](https://github.com/juyoung020/skillarm))이 책상을 며칠이 지나도 기억하게 합니다: 무엇이 어디에 어느 방향으로
놓여 있는지, 어떻게 잡는지, 언제 마지막으로 봤는지, 보통 어디에 있는지, 가려졌는지 없어졌는지. 에이전트(LLM)와 VLA 는 글로 묻고
("eraser", "지우개") 잡을 자리와 확인할 팔 자세를 받습니다. 입력은 손목 Logitech C270 한 대와 관절값이고, 계산은 PC GPU 하나에서
Rust 와 직접 짠 CUDA 로 돕니다.

![뷰어: 실시간 FK 자세의 SO-101(손목 카메라 고정대 포함), 책상 3D 지도, 물체 이름표, 팔 상태 줄](docs/results/step4_8092_side.png)

## 되는 것

- **기구학으로 자세:** 받침이 고정이라 카메라 자세 = FK(관절값) × 보정된 손목 카메라(MuJoCo 와 2,995 자세에서 1e-15 일치). 카메라는 관절보다 0.23 s 늦어 그 순간의 관절값을 씁니다.
- **책상 3D 지도:** 보정한 단안 깊이와 여러 자세 스테레오(정확한 FK 자세)를 2 mm surfel 로 합칩니다. 광선이 지나간 공간은 비워 옮겨진 물체의 잔상이 남지 않고, 뷰어로 조각 스트림(100 ms 안)으로 갑니다.
- **오래가는 물체:** 물체마다 이름(PE-Core 로 책상 어휘 투표), 생김새 벡터, 색, 크기, 외곽선, 머문 자리 기록, 마지막 본 시각, 확신도(반감기 3 일, 알려진 물체는 지우지 않음).
- **같은 물체 잇기:** 다음 날 다른 곳에 둔 지우개도 같은 번호(생김새 · 색 · 크기), 함께 보인 적 없는 닮은 둘은 옮겨진 한 물체로 합칩니다.
- **바뀜:** 안 보임 증거(그 자리가 보이는데 없음 → 옮겨짐), 가림은 따로, 집게가 쥠 · 놓음(집게 메쉬로 그린 자기 마스크).
- **모양에서 잡기:** 물체 자신의 점에서 두 턱 접촉점 · 접근 방향 · 폭 · 점수.
- **질의 API:** `/api/query?q=…` → 자리 후보(마지막 본 곳 · 가려졌을 수 있음 · 자주 있던 곳)와 잡기 · 확인 자세. `desk.md` · `/api/brief?budget=N` 은 LLM 에 수백 토큰 글만(이미지 없음).
- **뷰어:** 원본 [sgview](https://github.com/juyoung020/ondevice-scene-memory) 3D 페이지 + 서버 FK 로 자세를 잡은 SO-101 모델, 점 지도, 이름표, 그리퍼 경로, 팔 상태 줄, 눌러서 집기 · 옮기기 요청.
- **pam-infer:** 자체 추론 라이브러리 — safetensors 를 직접 읽고 텐서 코어 GEMM, flash 주의, 퓨즈드 커널, CUDA 그래프, 장치에 머무는 프레임. 새 모델(PE-Core · DINOv3 · SAM 3 · DA3 · SAM 3D)에 TensorRT · cuBLAS · ONNX 없음.

## 빠른 시작

```bash
cargo build --release                       # target/release/pam (infer/ 를 CMake 로 함께 빌드, CUDA 12.8, sm_120)
# CUDA 12.8 자리 · GPU 가 다르면: PAM_CUDA=<툴킷 폴더> PAM_CUDA_ARCH=89 cargo build --release

# 실시간 읽기 전용(7755 관절 상태 · 7756 사진) + 뷰어 · 질의 API
target/release/pam run --live --depth da3mv --mem ~/pam/memory_store/desk --serve 100.127.251.5:8092

# 기록을 시간 순으로 재생(검증, 또는 --realtime 시연)
target/release/pam run --replay ~/skillarm/vla/data/real_depth/sweep_1123 \
    --replay ~/skillarm/vla/data/real_demo/eraser_1123 --mem data/m --eval data/eval.json

# 실시간 8092 와 재생 데모 8093 을 한 프로세스로(GPU 에 모델 한 벌)
target/release/pam run --live --depth da3mv --mem ~/pam/memory_store/desk --serve 100.127.251.5:8092 \
    --and --depth da3file --realtime --repeat 50 --replay <기록> --mem data/demo_mem --serve 100.127.251.5:8093

curl -s 'http://100.127.251.5:8092/api/query?q=%EC%A7%80%EC%9A%B0%EA%B0%9C&k=3'
```

모델은 `models/`(git 밖): `pe-core-l14-336/`(timm/PE-Core-L-14-336), `dinov3-vitb16/`(timm/vit_base_patch16_dinov3.lvd1689m), `sam3/`(facebook/sam3). [docs/api.md](docs/api.md).

## 벤치

실제 팔 기록으로 기억 있음 대 없음([bench/README.ko.md](bench/README.ko.md)): 시야 밖에서 시작한 지우개를 3.4 배 빨리, 카메라 보기 2.7 배
적게 찾음(중앙값 4.0 s · 3 장 대 13.6 s · 8 장). PAM 도구를 쓰는 LLM 에이전트는 과제당 사진 1.4–1.7 장(없이 3.2–3.5 장), 성공당 비용 3–4 배 낮음.

## 결과(녹화한 집기 44 회 재생, 팔은 움직이지 않음)

| 항목 | 값 |
|---|---|
| 지우개 위치 오차(중앙값) | 1.08 cm, 44 회 중 37 회가 2 cm 안 |
| "eraser" · "지우개" 질의 1 위 오차 | 1.36 cm |
| 메타데이터만으로 집기: 중심 · 닫는 축 · 폭(실제 27 mm) | 1.28 cm · 4.3° · 26 mm |
| 재시작 + 다음 날 같은 번호 | 17 / 19 |
| 사진 → 지도 갱신(실시간) | p50 62 ms · p95 85 ms |

자세히: [docs/validation.md](docs/validation.md) · 구조 [docs/architecture.md](docs/architecture.md) · skillarm 연결 [docs/skillarm.md](docs/skillarm.md) · 디지털 트윈 [docs/twin.md](docs/twin.md).

## 라이선스

[PolyForm Noncommercial License 1.0.0](LICENSE.md). 모델 가중치는 각자의 라이선스를 따릅니다(PE-Core: Apache-2.0, DINOv3: DINOv3 License, SAM 3: SAM License, Depth Anything 3: 모델 카드 참고).
