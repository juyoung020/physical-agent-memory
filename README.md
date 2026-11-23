# PAM — Physical Agent Memory

**Long-term spatial memory for Physical AI agents on a SO-101 arm (skillarm)**

`physical-ai` · `agent-memory` · `embodied-ai` · `vla` · `lerobot` · `so101` · `rag` · `robotics`

SO-101 팔의 손목 카메라(C270 RGB 한 장)와 관절값만으로 책상 위 물체를 며칠이 지나도 기억합니다. 무엇이 어디에 어느 방향으로 놓여 있는지, 언제 마지막으로 봤는지, 보통 어디에 있는지, 가려졌는지 옮겨졌는지를 기억하고, 에이전트(LLM)와 VLA 가 글로 물으면 잡을 자리와 확인할 팔 자세를 돌려줍니다. 계산은 PC GPU(RTX 5070 Ti, CUDA) 한 프로세스에서 돕니다.

[작업 공간 `~/ondevice-scene-memory`](https://github.com/juyoung020/ondevice-scene-memory)(손에 든 D435 + 보드 NPU 장면 기억)를 팔에 맞게 옮긴 것입니다. 바뀐 것과 재사용한 것: [docs/architecture.md](docs/architecture.md).

![뷰어: 원본 sgview 3D 화면에 SO-101(FK 자세, 손목 카메라 고정대 포함) · 책상 3D 점 지도 · 물체 이름표 · 팔 상태 줄](docs/results/viewer_8093_pc.png)

## 되는 것

- **자세:** 팔 받침이 고정이라 카메라 자세 = FK(관절값) × 보정된 손목 카메라. MuJoCo 와 2,995 자세에서 1e-15 까지 같습니다. 카메라는 관절보다 0.23 s 늦어 그만큼 앞 관절값을 씁니다.
- **3D:** 물체 마스크(ObjectSAM) 화소를 책상 평면(z = −0.015) 에 내려 발자국(중심 · 긴 축 yaw · 긴 변 · 짧은 변). 깊이 공급자는 바꿔 끼울 수 있습니다(`--depth da2-small` 등, 비교표는 [docs/validation.md](docs/validation.md)).
- **자기 마스크:** 손목 카메라에 보이는 집게(고정 턱 · 움직이는 턱)를 MJCF 메쉬로 지금 집게 열림에 그려 물체에서 뺍니다. 집게가 닫혀 턱 사이에 있는 것은 "쥠"으로 따로 둡니다.
- **장기 기억:** 물체마다 이름(SigLIP2 이름 투표), 사진 벡터(평균 + 대표 사진 8 장), 색 분포, 크기, 머문 자리 기록, 마지막 본 시각, 확신도. 재시작하면 기억 폴더를 읽어 이어 갑니다.
- **같은 물체 잇기:** 다음 날 다른 자리에 둔 지우개도 생김새 · 색 · 크기로 같은 번호. 함께 보인 적 없는 닮은 두 물체는 한 물체가 옮겨진 것으로 합칩니다.
- **바뀜:** 그 자리가 화면 안에 있고 가려지지 않았는데 안 보이면 확신도를 낮추고 세 번이면 "옮겨짐". 다른 물체 마스크가 그 자리를 덮으면 "가려짐 추정"으로 자리를 그대로 둡니다. 확신도는 반감기 3 일로 천천히 줄고 알려진 물체는 남습니다.
- **자주 있던 곳:** 머문 자리를 4 cm 로 묶어 머문 시간 비율로.
- **질의 API:** "eraser" · "지우개" → 후보(책상 x · y · z, yaw, 크기, 잡기 폭 · 닫는 축, 확신도, 마지막 본 시각, 이유: 마지막 본 곳 · 자주 있던 곳 · 가려졌을 수 있음, 확인용 팔 자세 틱). [docs/api.md](docs/api.md)
- **LLM 용 출력:** `desk.md`(물체당 한 줄), `/api/brief?budget=N`(토큰 예산 요약). 이미지는 LLM 에 가지 않습니다.
- **3D 점 지도:** 보정한 단안 깊이 × FK 자세로 화소를 4 mm 3D 칸에 쌓고(광선이 지나간 칸은 비워 옮겨진 물체의 잔상이 지워짐), 물체마다 마스크 점구름.
- **모양에서 잡기:** 물체 외곽선에서 닫는 방향을 10° 씩 돌려 폭 · 단면을 재어 잡기 후보 상위 3 개(지우개: 폭 30 mm, 짧은 축).
- **뷰어:** 원본 sgview(three.js) 그대로 + SO-101 모델(MJCF 메쉬 + 손목 카메라 고정대, FK 자세 15 Hz) + 위 한 줄 팔 상태(정지 · 이동 · 내려감 · 집는 중 · 쥠 · 들어 올림 · 지금 스킬) + 그리퍼 경로 + 누르기(상세 · 집기 · 여기로 옮기기 요청). 폰은 3D 화면 전체.

## 빌드 · 실행

```bash
cargo build --release                      # target/release/pam (ONNX Runtime 공유 라이브러리를 실행 때 읽음, CUDA 실행기 포함)
```

모델(`models/`, git 밖):

| 파일 | 하는 일 | 받는 곳 |
|---|---|---|
| `ObjectSAM-v21L.onnx` | 이름 없는 물체 분할(YOLOv8s-seg 1 클래스) | `~/ObjectSAM` v21L 내보내기 |
| `siglip2-base-patch32-256/{vision_model.onnx, text_model_fp16.onnx, tokenizer.json}` | 사진 · 글 벡터 | Hugging Face `onnx-community/siglip2-base-patch32-256-ONNX` |
| `ort/libonnxruntime.so` | ONNX Runtime 1.32(CUDA 실행기 포함) | `~/fastsam_venv` onnxruntime-gpu 의 `capi/` 를 가리키는 링크(또는 `ORT_DYLIB_PATH`) |
| `depth/*.onnx`(선택) | 단안 깊이 비교 | `onnx-community/depth-anything-v2-{small,base}`, `metric3d-vit-small` |

이름 표 `vocab/desk.voc` 는 처음 실행 때 `vocab/desk.txt` 에서 만들어집니다(`pam encode-vocab vocab/desk.txt vocab/desk.voc`).

```bash
# 실시간(읽기 전용: 7755 state · 7756 frame) + 뷰어 · 질의 API
target/release/pam run --live --ep cuda --depth da2-small --mem ~/pam/memory_store/desk --serve 100.127.251.5:8092

# 시연: 기록을 실제 속도로 흘려 넣음(시각은 지금으로, 50 번 반복)
target/release/pam run --ep cuda --depth da2-small --realtime --repeat 50 --hold \
    --replay ~/skillarm/vla/data/real_demo/eraser_1123 --eps 36-43 --replay ~/skillarm/vla/runs/real/eraser_b_exec1 \
    --mem ~/pam/data/demo_mem --serve 100.127.251.5:8093

# 기록 재생(시간 순): 데모 묶음 · 쓸기 · 실행 기록 폴더를 섞어 줌, 검증 표
target/release/pam run --ep cuda --replay ~/skillarm/vla/data/real_depth/sweep_1123 \
    --replay ~/skillarm/vla/data/real_demo/eraser_1123 --mem data/m --eval data/eval.json [--serve 127.0.0.1:8093 --hold]

# 질의 한 번
target/release/pam query --mem ~/pam/memory_store/desk 지우개
curl -s 'http://100.127.251.5:8092/api/query?q=%EC%A7%80%EC%9A%B0%EA%B0%9C&k=3'

# 검증 전부(재시작 포함), 지연 훑기, 깊이 비교
tools/validate.sh
target/release/pam lagscan ~/skillarm/vla/data/real_demo/eraser_1123 --ep cuda
target/release/pam depthcmp ~/skillarm/vla/data/real_demo/eraser_1123 --ep cuda
```

주요 옵션: `--ep cpu|cuda`(기본 cpu), `--lag 0.23`(카메라 지연 s), `--speed-gate 0.6`(이 관절 속도 rad/s 를 넘으면 자리 고치기 · 안 보임 증거 보류), `--depth plane|da2-small|da2-base|metric3d-vit-small`, `--eps A-B`(데모 에피소드 범위), `--time-offset S`(재생 시각 옮기기, 다음 날 시험), `--conf 0.35`(분할 문턱).

## 검증 요약 (오프라인 재생, 팔은 움직이지 않음)

| 항목 | 값 |
|---|---|
| 지우개 위치 오차(중앙값, 44 에피소드) | 1.08 cm, 37 / 44 가 2 cm 안 |
| "eraser" · "지우개" 질의 1 위 오차 | 1.36 cm |
| objects.json 만으로 계산한 집기 목표 | 중심 1.36 cm, 닫는 축 6.7°, 폭 30 mm(정답 27) |
| 재시작 + 다음 날 같은 번호 | 재시작 전 18/18, 뒤 17/19 |
| 장면 처리(CUDA) | 21 ms(p50), 30 ms(p95), + 단안 깊이 · 점 지도 40 ms |
| 질의 응답 | 6–28 ms |

전체 표 · 방법: [docs/validation.md](docs/validation.md). skillarm 연결: [docs/skillarm.md](docs/skillarm.md). 디지털 트윈 연결부: [docs/twin.md](docs/twin.md).

## 라이선스

[PolyForm Noncommercial License 1.0.0](LICENSE.md). 원본 뷰어 sgview · 공통 조각(`viewer/sgview`, `common`)은 `ondevice-scene-memory` 에서 가져왔습니다. ObjectSAM 가중치는 선생 모델(CropFormer, CC BY-NC 4.0) 때문에 비상업 연구용입니다.
