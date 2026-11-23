# 동작 원리

## 처리 흐름

```
pam — 한 프로세스(모델 한 벌: SAM 3 · PE-Core · DINOv3. `pam run <입력 A> --and <입력 B>` 로 서버 여럿이 함께 씀,
      입력마다 일꾼 · 지도 · 기억 · 뷰어 포트는 따로)

입력: 실시간(7755 관절 상태 ~30 Hz 고리, 7756 사진 ~15 Hz, 읽기만) 또는 기록 재생(시각 순, --realtime 이면 기록 속도로)
        ▼ 가장 새 사진 한 장(밀리면 건너뜀)
  자세: 사진 도착 시각 − 0.23 s 의 관절값(보간) → FK → 손목 카메라 자세 · 집게 끝(kin)
  움직임 문: 팔 관절이 0.6 rad/s 넘게 움직이면 자리 고치기 · 새 물체 · 안 보임 증거 · 점 지도 보류
        ▼
  SAM 3(pam-infer "sam3", 직접 CUDA) → 물체 마스크: 키 사진(최대 4 Hz, 일꾼이 바쁘면 건너뜀)만 장면 고리 밖 일꾼에서,
    글 프롬프트 8 개(vocab/sam3_prompts.txt) + 질의된 이름(최대 4 개, /api/prompts), 프롬프트 사이 겹침은 마스크 IoU 로 하나만.
    결과가 오면 그 키 사진의 자세 · 시각으로 물체 단계를 돎. 사이 장면은 지도만(물체 기억은 안 건드림 → 안 보임 증거 없음).
    디코드는 한 경로(image 크레이트)로 고정(실시간 · 재생 · 도구 모두). 재생 검증은 키 사진 결과를 기다림(벽시계와 무관)
  자기 마스크: 집게 몸체 + 움직이는 턱 메쉬를 지금 집게 열림으로 그림 → 30 % 넘게 겹친 마스크는 집게, 닫힌 집게 둘레에 닿은 마스크는 쥔 물체
  깊이 공급자: 책상 평면(z = −0.015) 또는 단안 깊이(Depth Anything V2, 장면마다 책상 화소로 축척 · 이동 맞춤)
  마스크 → 책상 발자국(중심 · yaw · 긴 변 · 짧은 변) · 위에서 본 외곽선(볼록, 16 꼭짓점) · 색 분포
  물체 사진(마스크 밖 회색) → PE-Core 사진 벡터 · DINOv3 특징(비동기 일꾼, 배치 8) → 이름 표(vocab/desk.voc) 투표
        ▼ 물체 기억(memory)
  짝짓기: 같은 자리(3.5 cm · 생김새 ≥ 0.62) 또는 옮겨짐(그 자리에 없음 확인 · 놓음 · 30 초 넘게 못 봄 + 평균 벡터 ≥ 0.86 + 색 + 크기)
  새 물체: 잠정 → 3 번 · 서로 다른 카메라 자리 2 곳에서 보이면 굳음(잠정은 20 초 안 보이면 지움, 굳은 물체는 남김)
  안 보임 증거 · 가림 · 쥠/놓음 · 확신도(반감기 3 일) · 방문 기록 → 자주 있던 곳
  중복 합치기(15 장마다): 같은 자리 닮은 둘, 함께 보인 적 없는 닮은 둘(옮겨짐)
  3D 지도: 깊이 지도 → 2 mm surfel(범위 · 깊이 경계 거르기, 책상 맞춤, 여러 시점 확인 · 지움, 노출 맞춤 색, 법선), 물체마다 마스크 점(docs/map.md)
        ▼
  기억 폴더: objects.json · desk.md · history.jsonl · emb/ · crops/ (바뀔 때만, 원자적 교체, 2 초에 한 번까지)
            view.json · scene_points.ply · objects/O<id>_points.ply (원본 뷰어 형식, 바뀔 때만, 점은 1 초에 한 번까지)
        ▼ 뷰어 · 질의 서버(원본 sgview + 더한 끝점)
```

## 원본에서 가져온 것 · 바꾼 것

| 원본 ondevice-scene-memory | PAM |
|---|---|
| `viewer/sgview`(Rust 서버 + three.js 페이지, bstream · 검색 · 물체 정보) | 통째로 가져옴. 바꾼 곳: 더한 끝점 걸이(`set_extra`), ORT 를 작업 공간 설정으로, 페이지에 팔 상태 줄 · 그리퍼 경로 · 누르기(상세 · 집기/옮기기 요청) · 따라가기 · 책상 시점 · 폰 툴바, 로봇 모델은 MJCF 에서 만든 SO-101(`pam robot-assets`) |
| `common`(ORT 환경 · PLY · 명령줄 등) | 통째로 가져옴. ORT 환경을 공유 라이브러리(`ORT_DYLIB_PATH`)에서 |
| `pipeline/src/embed.rs` 전처리 · 이름 고르기, `search.rs` 점수 | `vision::embed` · `vision::text`, `memory::query`(같은 점수 + 자리 후보 확률) |
| `pipeline/src/seg.rs`(YOLO26 끝단) | `vision::seg`: ObjectSAM v21L(YOLOv8-seg) 해독 + NMS |
| `pipeline/src/maps.rs` 트래커 · 병합 | `memory`: 장기 기억용으로 새로(재식별 · 안 보임 증거 · 가림 · 쥠 · 감쇠 · 자주 있던 곳 · 외곽선 · 잡기 후보) |
| `slam/`(RTAB-Map 이식), 수평 · 바닥 추정 | `kin`: MJCF FK + 보정된 손목 카메라, 책상 z = −0.015 고정 |
| `rsdriver/`, `tools/`(D435 · 깊이 정렬), 점유 격자 · 방 나누기 · 옥트리 · kfstore | 입력이 RGB 한 장이라 빼고, 점 지도는 책상 높이 지도 PLY 로 |

## 모양에서 잡기

물체 외곽선(위에서 본 볼록 다각형)에서 닫는 방향을 10° 씩 돌려 그 방향 폭과 턱 방향 길이 · 단면 고르기를 재고, 폭이 7.5 cm(집게 9 cm − 여유) 안인 것을 점수로 고릅니다(`memory::geom::grasp_candidates`). 상위 3 개가 `grasp_candidates`, 1 위가 `grasp`(추천 개도 = 폭 + 1.5 cm). 지우개처럼 길쭉하면 짧은 축이 1 위가 됩니다.

## 스레드

| 스레드 | 하는 일 |
|---|---|
| main | 장면 처리(풀기 → FK → 분할 → 발자국 → 사진 벡터 → 기억 → 점 지도), 저장 |
| live-state · live-camera | 7755 상태 고리(33 ms), 7756 가장 새 사진(66 ms) |
| sgview-http ×8 · sgview-stream | 원본 뷰어 서버(view.json 이 바뀌면 바뀐 몫을 밀어 줌) |

## 폴더

| 폴더 | 내용 |
|---|---|
| `kin/` | MJCF 몸체 사슬, FK, 투영 · 역투영, 깊이 공급자(trait), 자기 마스크(STL 그리기), 확인 자세 IK, 뷰어 로봇 모델 내보내기 |
| `vision/` | ObjectSAM, SigLIP2 사진 · 글, 이름 표(.voc) |
| `memory/` | 물체 기억 본체, 발자국 · 외곽선 · 잡기 후보(`geom`), 저장(`store`), 질의(`query`) |
| `pam/` | 실행 파일: 입력(`source`), 장면 처리(`pipe`), 점 지도(`pointmap`), 단안 깊이(`depth`), 뷰어 파일(`viewer`), 끝점(`srv`), 검증(`eval`) |
| `viewer/sgview/`, `common/` | 원본에서 가져온 뷰어 · 공통 조각 |
| `integration/` | skillarm 연결(C++ 클라이언트 헤더, api 패치 제안, 스킬 md) |
| `tools/` | `validate.sh`. FK 확인은 `kin` 예제 `fk`(MuJoCo 와 2,995 자세에서 1e-15 일치, 2026-11-24) |
