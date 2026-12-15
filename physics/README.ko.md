# pam-physics

SO-101 디지털 트윈용 배치 물리 엔진: MuJoCo 4.0.1 중 팔 · 책상 · 볼록 물체에 필요한 부분을 손으로 짠 C++/CUDA 로 옮기고, C ABI 로 부르는 잡기 계획기를 더했다.

- 모델: 호스트에서 MuJoCo C(`mj_loadXML`, skillarm 과 같은 `~/skillarm/third_party/mujoco`)로 컴파일한 `mjModel` 배열을 그대로 읽는다.
- 엔진: 같은 코드(`src/engine*.h`)를 두 정밀도로 쓴다. CPU 기준 구현(`CpuWorld`, FP64, MuJoCo 와 비트 단위로 같음), GPU 배치(`Batch`, FP32, 커널 한 번에 N 단계).
- 충돌 · 접촉(C2, `src/engine_collision.h`): 넓은 단계(SAP), 몸체 · geom 거르기, 접촉 매개변수, 평면 · 구 · 캡슐 · 타원체 · 원기둥 · 상자 · 볼록 메시 모든 쌍의 좁은 단계 — 원시 도형 · 상자는 `src/collide_prim.h`, 볼록 쌍은 GJK · EPA · 면 자르기 다점 접촉(`src/collide_convex.h` · `src/collide_gjk.h`). CPU 에서 접촉 시나리오 `tests/scen/c2_*.txt`(떨어지는 · 구르는 정육면체, 책상을 누르는 팔, 정육면체 · 캔을 미는 팔, 500–1600 단계)가 MuJoCo 와 비트 단위로 같다. 정육면체가 책상에 놓인 장면의 CPU 한 단계 6.5 µs(MuJoCo C 7.1 µs, `pp_bench`). GPU 배치는 같은 코드를 FP32 로 돌리고 이 시나리오들에서 접촉 수가 같다.
- GPU 대상은 `sm_120` 이고, 다른 카드는 `-DCMAKE_CUDA_ARCHITECTURES=89` 처럼 넘긴다.

## 잡기 계획기 (C ABI)

헤더 `include/pamphys/plan.h`, 공유 라이브러리 `../target/physics/libpamplan.so`(CPU 만, `libmujoco.so` 링크). 사용법 · 입출력 · 단계는 영어 README 의 "Grasp planner" 와 같다.

- 입력: 정적 물체(볼록 조각 점들 또는 상자 + 자세), 잡기 후보(집게 끝 위치 · 접근 방향 · 벌림 축 · 폭), 놓을 자리, 시작 관절값.
- 출력: 후보마다 판정(`PP_OK` · `PP_IK_FAIL` · `PP_COLLISION` · `PP_TRACKING`), 이유 글, 관절 경로(경유점 8), 최소 간격, 추종 오차, 단계별 시간. `pp_plan` 은 간격이 가장 큰 통과 후보를 돌려준다.
- 롤아웃은 C2 전까지 접촉 없는 동역학이고 충돌은 스윕이 판정한다.

- 후보의 기준점: `pos` 는 `tcp` 가 갈 곳. 기본 `PP_TCP_CONTACT_CENTER` = 두 턱 끝(패드의 접근 쪽 면 중심) 가운데, `PP_TCP_GRIPPERFRAME` = gripperframe 사이트(고정 턱 끝). `approach` 는 집게가 다가가는 방향(위에서 집으면 (0,0,-1)), 표면 바깥 법선이 아니다. 책상 z = 0 기준 (PAM 의 −0.015 는 +0.015 로 옮긴다).
- 얇은 물체: 내리기 · 닫기 · 놓기에서 가장 낮은 턱이 책상 위 1 mm 아래면 접근 반대로 올린다 (`grasp_raise`).

물체 30 개: IK 533 µs · 스윕 764 µs · 롤아웃 385 µs, 합계 p50 1.68 ms / p99 2.19 ms.

## 빌드 · 검증

```
cmake -B ../target/physics -S . -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc
cmake --build ../target/physics -j
../target/physics/pp_check <xml> tests/scen/c1_air.txt
../target/physics/pp_plan_bench 1 10 30
```

리눅스: MuJoCo 는 `~/skillarm/third_party/mujoco` (`libmujoco.so`).
윈도우(MSVC 2022 + CUDA, `vcvars64.bat` 뒤): MuJoCo 공식 배포 `mujoco-4.0.1-windows-x86_64.zip` 을 `%USERPROFILE%\mujoco-4.0.1` 에 풀어 둔다(다른 곳이면 `-DMUJOCO_DIR=...`). `mujoco.dll` 은 실행 파일 옆으로 복사된다. 호스트 코드는 `/fp:precise` 로 빌드하고, CPU 경로는 윈도우에서도 MuJoCo 와 비트 단위로 같다(`pp_check` 7 시나리오). 윈도우는 `cmake -G Ninja -B ../target/physics -S .` 로 설정한다.

