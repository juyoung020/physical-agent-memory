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

## 세계 시뮬레이션 (C ABI)

헤더 `include/pamphys/sim.h`: MJCF 장면 하나를 CPU 경로(FP64)로 돌리며 MuJoCo `mj_step` 과 비트 단위로 같다.

- 열기: `pp_world_load(경로)` 또는 `pp_world_load_string(xml, dir)` (`dir` = `include` · `meshdir` 상대 경로의 기준 폴더, so101 모델 폴더). 지원 밖 기능은 `err` 로 알린다.
- 장면 MJCF: `<include file="so101_task_robot.xml"/>`, `task_pick_*.xml` 의 옵션(`timestep 0.002`, `implicitfast`, `elliptic`, `impratio 10`), z = −0.015 책상 평면, 훑은 물체마다 `freejoint` 몸체 + `mesh` geom (`<mesh vertex="..."/>` 또는 OBJ, MuJoCo 가 볼록 껍질로 만든다).
- 단계 · 상태: `pp_world_step(ctrl, n)` (반환 = 새 경고 수), `pp_world_set_state` · `pp_world_set_applied`(바깥 일반화 힘 nv 칸, 바꾸거나 reset 할 때까지 단계마다 더함) · `pp_world_reset` · `pp_world_qpos/qvel/ctrl` · `pp_world_body_pose` · `pp_world_ncon` · `pp_world_contact`. step 뒤 자세 · 접촉은 마지막 forward 값(MuJoCo 와 같음), 현재 상태가 필요하면 `pp_world_forward`.
- 접촉 용량 256, 넘치면 `pp_world_step` 반환의 경고로 센다.
- 검사: `pp_world_check <so101 폴더> [출력 폴더]` — 팔 + 책상 + 손잡이 달린 컵 볼록 메시를 문자열 MJCF 로 만들고 `pp_plan` 의 경유점으로 내려가 쥐고 든다. 10 단계마다 `mj_step` 과 qpos · qvel · 모든 몸체 자세 · 접촉을 비트 비교한다. 출력 폴더를 주면 `pp_check` 용 `mug.xml` / `mug.txt` 를 쓴다. 결과: 2050 단계, 머그 47.9 mm 들림, 205 구간 모두 비트 단위로 같음, `pp_check` CPU 오차 전부 0, GPU FP32 qpos 오차 최대 3.5e-7.
- Rust 링크: 정적 라이브러리 `pamcpu`(CPU 코드만: 계획 · 세계 · 볼록 분해 C ABI) + MuJoCo 공유 라이브러리. build.rs 에서 `static=pamcpu`, `dylib=mujoco`, 리눅스는 `dylib=stdc++` 와 `-Wl,-rpath,<mujoco>/lib` 를 더한다. 윈도우는 `mujoco.dll` 을 실행 파일 옆에 두고, `pamcpu` 는 Release(/MD) 로 빌드한다. 예시는 README.md.

## 볼록 분해 (C ABI)

헤더 `include/pamphys/decomp.h` (`src/decomp.cpp`, `pamcpu` 에 들어 있음): 오목한 삼각형 메시(컵 · 그릇 · 손잡이)를 볼록 조각으로 나눈다. 장면은 조각마다 `mesh` geom 하나를 한 몸체에 붙인다 — MuJoCo 가 오목한 물체를 다루는 방식(MuJoCo Menagerie · robosuite 의 머그와 같음). 접촉은 엔진의 볼록 메시 경로 그대로(CPU · GPU 배치).

- 재료: 삼각형이 닿는 칸 = 겉, 두 칸 여백에서 채운 곳 = 바깥, 나머지 = 재료(열린 위 · 손잡이 구멍은 바깥).
- 오목함: 조각 칸 가운데의 볼록 껍질(방향 66 개)이 덮는 빈 칸 가운데 재료에서 가장 먼 거리(1.5 칸까지는 칸 계단).
- 나누기: 가장 오목한 조각을 축 평면(축마다 15 자리)으로 두 쪽 오목함 큰 값이 가장 작게 자르고 이어진 덩어리로 나눈다(상한의 4 배까지). 합치기: 맞닿은 두 조각을 합친 오목함이 작은 쌍부터, 허용 안이거나 상한보다 많으면 합친다.
- 조각 점: 겉 칸으로 자른 삼각형 꼭짓점 + 속 칸 모서리 → 방향 102 개 지지점. 껍질은 MuJoCo 가 만든다.
- PAM(`arm/src/phys.rs`): 칸 2 mm(또는 긴 변 / 128), 허용 4 mm, 64 조각까지, 놓기 전 메시 틀에서 한 번 계산해 `data/hull/<hash>.bin` 에 둔다. `pick.txt`: 크레용 상자 2 · 시리얼 상자 9 · 트리케라톱스 11 · 테이프 8 · 파란 머그 43 조각, 처음 2.4 s.
- 검사(같은 장면, 머그 테 쥐고 들기 3700 단계, `pp_check`): CPU 는 `mj_step` 과 모든 배열이 같고, GPU FP32 는 접촉 수가 8 구간 중 7 구간에서 같으며 qpos 오차 구간 최대 1.6e-4(턱을 벌릴 때 접촉이 하나 더 생긴 구간 3.3e-3). 속도(`pp_bench`, GPU 는 다른 작업과 함께 씀): MuJoCo C 40.4 · 엔진 CPU 47.0 µs/단계, GPU 배치 1 · 64 · 2048 세계 2.88 · 9.07 · 9.94 ms/단계(2048 세계면 세계당 4.9 µs).

## 물 알갱이 (C ABI)

헤더 `include/pamphys/liquid.h`, 소스 `src/liquid.cpp`(`pamcpu` 에 들어 있음): 작은 공 수백 개를 세계 시뮬레이션 옆에서 위치 기반(PBD)으로 돌린다. 한 단계 = 중력 → 예상 위치 → 겹친 공끼리 밀어내기와 물체 · 책상 밖으로 밀어내기 세 번 → 속도 = 위치 차 / dt, 이웃 속도 평균(점성)을 조금 섞어 부을 때 물줄기가 이어진다.

- `pp_liquid_new(r, desk_z, desk[4], floor_z)`, 물체마다 `pp_liquid_add_body(tris, ntri)`(물체 틀의 진짜 삼각형 메쉬: 컵 속 · 벽 · 입구 그대로), `pp_liquid_step(n, st, tf, dt)`(공마다 위치 · 속도 상태 `st`, 물체마다 자세 `tf` = 회전 행 우선 + 이동), `pp_liquid_destroy`.
- 물체 충돌: 물체 틀 4 mm 칸 격자에서 가장 가까운 삼각형을 찾고, 지난 단계에 있던 면 쪽으로 반지름만큼 떨어뜨린다. 한 단계에 면을 넘어도 얇은 벽(3–5 mm)을 뚫지 않는다. 책상 사각형 밖이면 `floor_z` 까지 떨어진다.
- 한 방향: 물체가 물을 밀고, 물은 물체를 밀지 않는다. 모델은 만든 뒤 읽기만 하므로 병렬 실행이 함께 쓰고 상태만 따로 둔다.

## 빌드 · 검증

```
cmake -B ../target/physics -S . -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc
cmake --build ../target/physics -j
../target/physics/pp_check <xml> tests/scen/c1_air.txt
../target/physics/pp_plan_bench 1 10 30
```

`pp_check` 는 CPU 배열이 전부 MuJoCo 와 비트 단위로 같고, GPU 세계가 모두 0 번과 같고, GPU qpos 오차가 1e-5 이하이면 PASS 를 찍고 0 으로, 아니면 FAIL 을 찍고 1 로 끝난다.

리눅스: MuJoCo 는 `~/skillarm/third_party/mujoco` (`libmujoco.so`).
윈도우(MSVC 2022 + CUDA, `vcvars64.bat` 뒤): MuJoCo 공식 배포 `mujoco-4.0.1-windows-x86_64.zip` 을 `%USERPROFILE%\mujoco-4.0.1` 에 풀어 둔다(다른 곳이면 `-DMUJOCO_DIR=...`). `mujoco.dll` 은 실행 파일 옆으로 복사된다. 호스트 코드는 `/fp:precise` 로 빌드하고, CPU 경로는 윈도우에서도 MuJoCo 와 비트 단위로 같다(`pp_check` 7 시나리오). 윈도우는 `cmake -G Ninja -B ../target/physics -S .` 로 설정한다.

GPU 배치 속도 (`pp_bench task_pick_cube.xml 1500`, RTX 5070 Ti, 스레드 하나 = 세계 하나):

| 세계 | 단계당 µs | M step/s |
|---|---|---|
| 1 | 319 | 0.003 |
| 64 | 431 | 0.15 |
| 2048 | 423 | 4.84 |
| 8192 | 793 | 10.32 |

16 세계부터는 스레드마다 세계를 작은 용량(구속 행 48, 접촉 8)으로 지역 메모리에 두고 돌려 워프의 읽기가 한 번에 모인다. 이 용량을 넘친 단계는 전역 메모리의 큰 세계로 다시 돌아 결과가 같다. 그보다 적으면 전역 메모리에서 바로 돈다.
