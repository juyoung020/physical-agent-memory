# pam-physics

MuJoCo 4.0.1 의 일부(SO-101 팔 + 책상 + 자유 물체)를 손으로 짠 C++/CUDA 로 옮긴 배치 물리 엔진.

- 모델: 호스트에서 MuJoCo C(`mj_loadXML`, skillarm 과 같은 `~/skillarm/third_party/mujoco`)로 컴파일한 `mjModel` 배열을 그대로 쓴다 (`src/host.cpp`).
- 엔진: `src/engine*.h` 하나의 코드를 정밀도만 바꿔 두 번 쓴다. CPU 기준 구현(`CpuWorld`, FP64, MuJoCo 와 비트 단위로 같음)과 GPU 배치(`Batch`, FP32, 커널 한 번에 N 단계).
- GPU 는 FP32 라 MuJoCo(FP64) 와 허용 오차로 비교한다.
- 지원: 운동학 · CRB · RNE · 관절 감쇠/스프링 · 위치 구동기(kp/kv/ctrlrange/forcerange) · dof 마찰 손실 · 관절 한계 · 섬 · Newton(조밀 Jacobian, 피라미드/타원 원뿔) · Euler · implicitfast.
- 충돌(C2): 아직 없음 (`src/engine_collision.h`).

## 빌드

```
cmake -B ../target/physics -S . -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc
cmake --build ../target/physics -j
```

부동소수 순서를 MuJoCo 와 같게 둔다: FMA 합치기 금지(`-fmad=false`), MuJoCo 의 AVX 덧셈 순서, GPU 의 sin/cos 는 glibc 2.35 `__sin_fma/__cos_fma` 를 옮긴 `src/gsincos.h`(표 `src/sincostab.h`, LGPL-2.1).

## 검증

```
../target/physics/pp_check <xml> tests/scen/c1_air.txt [drift.csv] [nworld]
../target/physics/pp_sincos_test        # gsincos 가 이 기계의 glibc 와 같은지
../target/physics/pp_bench <xml> [nstep] [nworld...]
```

`pp_check` 는 같은 시나리오를 MuJoCo C(`mj_step`), 엔진 CPU, 엔진 GPU 로 돌려 mjData 이름 그대로 모든 배열을 비교한다.

| 시나리오 | 모델 | 단계 | CPU FP64 | GPU FP32 (qpos 최대 오차) |
|---|---|---|---|---|
| 공중 팔 + 목표 관절값 (마찰 손실 6행) | real_desk.xml (implicitfast) | 2000 | 비트 단위 같음 | 2.9e-7 rad, 몸체 위치 4e-8 m |
| 같은 시나리오 | scene.xml (Euler) | 2000 | 같음 | 5.3e-7 rad, 8e-8 m |
| 관절 한계 밖에서 시작 (한계 3행) | real_desk.xml | 100 | 같음 | 2.3e-7 rad |


## 디렉터리

- `include/pamphys/` 공개 헤더, `src/` 엔진 · 호스트 · 커널, `tools/` 검증 · 측정, `refdump/` MuJoCo C 덤프(시험 전용), `tests/scen/` 시나리오.
- `archive/rust/` 처음 만든 Rust 판(모델 컴파일러 · Newton 이 MuJoCo 와 비트 단위로 같음, 옮길 때 참고).

## 계획 벤치 (CPU FP64)

`../target/physics/pp_plan_bench 0 10 30` — 물체 자세 + 잡기 후보 3개를 상주 스레드 3개로 나눠 ① IK(경유점 7) ② 충돌 스윕(200점, 경계 구 · 보수적 전진 + GJK 거리) ③ 접촉 구간만 롤아웃(닫기 0.2 s · 들기 0.2 s · 놓기 0.3 s, dt 4 ms) ④ 판정. ③ 은 접촉 없는 동역학 + ② 의 충돌 검사로 대신한다.

| 물체 | ① IK | ② 스윕 | ③ 롤아웃 175 단계 | MuJoCo C 같은 롤아웃 (접촉 끔 / 켬) | 합계 p50 | 합계 p99 |
|---|---|---|---|---|---|---|
| 0 | 405 µs | 172 µs | 688 µs | 723 / 1300 µs | 1.27 ms | 1.34 ms |
| 10 | 526 µs | 299 µs | 807 µs | 849 / 1618 µs | 1.62 ms | 1.70 ms |
| 30 | 400 µs | 537 µs | 1029 µs | 1038 / 1994 µs | 1.62 ms | 2.80 ms |
