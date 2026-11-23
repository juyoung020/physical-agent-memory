# pam-physics

SO-101 디지털 트윈용 배치 물리 엔진: MuJoCo 4.0.1 중 팔 · 책상 · 볼록 물체에 필요한 부분을 손으로 짠 C++/CUDA 로 옮기고, C ABI 로 부르는 잡기 계획기를 더했다.

- 모델: 호스트에서 MuJoCo C(`mj_loadXML`, skillarm 과 같은 `~/skillarm/third_party/mujoco`)로 컴파일한 `mjModel` 배열을 그대로 읽는다.
- 엔진: 같은 코드(`src/engine*.h`)를 두 정밀도로 쓴다. CPU 기준 구현(`CpuWorld`, FP64, MuJoCo 와 비트 단위로 같음), GPU 배치(`Batch`, FP32, 커널 한 번에 N 단계).
- 충돌 · 접촉(C2)은 진행 중.

## 잡기 계획기 (C ABI)

헤더 `include/pamphys/plan.h`, 공유 라이브러리 `../target/physics/libpamplan.so`(CPU 만, `libmujoco.so` 링크). 사용법 · 입출력 · 단계는 영어 README 의 "Grasp planner" 와 같다.

- 입력: 정적 물체(볼록 조각 점들 또는 상자 + 자세), 잡기 후보(집게 끝 위치 · 접근 방향 · 벌림 축 · 폭), 놓을 자리, 시작 관절값.
- 출력: 후보마다 판정(`PP_OK` · `PP_IK_FAIL` · `PP_COLLISION` · `PP_TRACKING`), 이유 글, 관절 경로(경유점 8), 최소 간격, 추종 오차, 단계별 시간. `pp_plan` 은 간격이 가장 큰 통과 후보를 돌려준다.
- 롤아웃은 C2 전까지 접촉 없는 동역학이고 충돌은 스윕이 판정한다.

물체 30 개: IK 247 µs · 스윕 1059 µs · 롤아웃 619 µs, 합계 p50 5.3 ms / p99 12.3 ms (다른 작업으로 부하 45/32 코어인 상태).

## 빌드 · 검증

```
cmake -B ../target/physics -S . -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc
cmake --build ../target/physics -j
../target/physics/pp_check <xml> tests/scen/c1_air.txt
../target/physics/pp_plan_bench 1 10 30
```
