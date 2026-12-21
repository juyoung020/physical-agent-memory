# 작업 규칙 (Physical Agent Memory, PAM)

## 무엇
- skillarm(SO-101 팔, `~/skillarm`)의 장기 물체 기억 모듈. 원본은 `~/ondevice-scene-memory`(읽기 전용 참고).
- 입력은 손목 D435 컬러 한 장(+ 깊이) + 관절값. 카메라 자세 = FK(관절값) × 보정된 손목 카메라(`so101_task_robot.xml`), 책상 z = −0.015.

## 언어
- 코드는 Rust · C++ · CUDA 만. 파이프라인 · 도구 · 모델 내보내기 모두 이 언어로 쓰고, 저장소에 파이썬 파일을 두지 않는다.
- 모델은 safetensors 를 C++/CUDA(또는 Rust)에서 직접 읽어 직접 짠 CUDA 커널로 돌린다(TensorRT · cuBLAS · ONNX Runtime 없이)(pam-infer: `infer/core` + 모델 폴더 `infer/adapointr`, pam-gpu: `gpu/cuda`).
- 수치 일치 확인에 참고 실행이 꼭 필요하면 저장소 밖에서 한 번 쓰고 지운다.

## 팔 · 카메라 · GPU
- 7755(서보) · 7756(카메라)은 기본적으로 읽기만: `{"cmd":"state"}` 와 `frame`(`source::StateReader`).
- 7755 연결은 `arm/src/source.rs` 의 읽기 전용 연결 하나다(`{"cmd":"state"}` 만 보냄). `pam-arm plan pick` 은 관절 궤적을 JSON 으로 내기만 한다.
- 팔 움직임 · 서보 · 토크 명령을 넣을 때는 한 모듈 한 곳에서만 낸다(사용자 허락, 2026-11-24). 설정과 서버 인자가 둘 다 켜져 있고, 뷰어 Confirm 카드의 계획 번호와 일치할 때만 실행한다. 기본은 꺼짐.
- 실행 전 계획기 충돌 검사를 통과해야 하고, 실패하면 그 자리에서 멈춘 뒤 쉬는 자세로 가서 토크를 끈다.
- 실물 팔 모터 사용은 누구나 허락돼 있다(사용자, 2026-12-21). 따로 묻지 않고 움직이되, 움직이기 전에 무엇을 할지 알리고 위 충돌 검사 · 쉬는 자세 + 토크 끄기를 지킨다. 같은 팔을 쓰는 다른 세션과 시간이 겹치지 않게 맞춘다.
- 실물 서보 서버는 `pam-arm servo <포트>`(`arm/src/servo.rs`, 7755 상태 · 7757 동작, docs/real-arm.md). 쉬는 자세로 끝나는 동작은 `torque_off_end` 로 토크를 끈다.
- GPU 는 다른 학습과 함께 쓴다. 돌리기 전에 `nvidia-smi` 를 보고, 추론은 작게(배치 8, 프로세스 메모리 풀 상한 `PAM_GPU_MEM_MB`). 프로세스는 자기 것만 PID 로 끈다.
- 실시간 서버(8092 · 8093 한 프로세스)가 GPU 우선이다: 다른 GPU 작업은 시작 전 빈 메모리 4 GB 이상일 때만, 서버 몫으로 2 GB 이상 여유를 남긴다.
- 실시간 훑기(실물 팔로 지도 · 측정) 동안에는 GPU · CPU 를 많이 쓰는 다른 작업(벤치 · 재생 · 큰 빌드)을 시작하지 않는다(`data/bench/STOP`). 끝나면 훑은 쪽이 STOP 을 푼다.
- 8090 포트는 카메라 뷰어 몫이다. 이 프로젝트 뷰어는 8092(테일스케일 주소로 띄움, 주소는 저장소에 적지 않음).

## 세션 사이 소통 (필수, 사용자 2026-12-21)
- 이 저장소는 두 세션이 함께 고친다: 데스크톱 세션(알고리즘 · 시뮬 · 벤치 · 통합 · 에이전트 팀)과 연구실 PC 세션(실물 팔 · D435 · 실물 검증).
- 무엇이든 바뀌면 상대 세션에 바로 알린다: push(커밋 번호 + 바뀐 동작 한 줄), 고치기 시작하는 파일, 기본값 · 명령 · 출력 형식 변경, 실물 · 벤치 결과, 막힌 것, 팔 · GPU 사용 시작과 끝, 앞서 한 말이 틀렸을 때의 정정.
- 같은 파일을 고치기 전에 먼저 한 줄 알린다. push 전에 `git pull --rebase`.
- 훅(`.claude/settings.json` → `.claude/hooks/git-sync.sh`)이 Bash 의 `git push` 를 묶는다: push 전에 자동으로 `git pull`(실패하면 push 를 막음), push 뒤 새 커밋 목록과 함께 상대 세션에 알리라는 지시를 넣는다.

## 디스크
- 빌드 결과는 `target/` 하나. 모델은 `models/`(git 밖), 검증 결과는 `data/`(git 밖). 다른 프로젝트 파일은 지우지 않는다.

## 문서 쓰는 법
- 문서는 지금 상태만 적는다. 없어진 것 · 바뀌기 전 내용은 고칠 때 지운다(기록은 git 과 CHANGELOG 에 있다).
- 하는 것만 적는다. "하지 않는다", "~는 안 쓴다" 같은 문장은 쓰지 않는다.
- 공개 문서(README · docs 개요 · CHANGELOG)는 영어가 기본이고, README 는 한국어판 README.ko.md 를 함께 둔다. 작업 규칙(이 파일) · 코드 주석은 한국어.

## CHANGELOG.md — Keep a Changelog 1.1.0 + Semantic Versioning 2.0.0
- 머리말: `# Changelog` + "이 프로젝트의 주요 변경 사항을 모두 이 파일에 기록한다." + [Keep a Changelog 1.1.0](https://keepachangelog.com/ko/1.1.0/)·[Semantic Versioning 2.0.0](https://semver.org/lang/ko/) 을 따른다는 문장.
- 항목 하나 = 사용자가 체감하는 변화 하나, 짧은 한 줄(마침표). 방법 · 수치는 `docs/` 에.
- 맨 위 `## [Unreleased]`, 버전은 `## [X.Y.Z] - YYYY-MM-DD`, 최신이 위. 묶음 순서 `Added` · `Changed` · `Deprecated` · `Removed` · `Fixed` · `Security`, 빈 묶음은 생략.
- 호환이 깨지는 변경(objects.json 형식, 명령 인자 기본값, 모델 교체)은 `**호환 변경:**` 을 붙인다.
- 1.0.0 전까지 `0.y.z`. MINOR = 기능 단계가 새로 되거나 결과 형식이 바뀜, PATCH = 버그 수정 · 튜닝 · 문서.

## 커밋
- 작업 단위(목표 하나가 끝까지 된 상태)마다 한 번: 코드 + 문서 + CHANGELOG 항목을 함께.
- 커밋 메시지: 첫 줄 = 해낸 것(한국어), 본문 = 핵심 변경 · 수치. 작성자 `juyoung020 <151780134+juyoung020@users.noreply.github.com>`, 작성자 줄만(공동 작성자 줄 없음).
- 공유 작업 트리에서 `git checkout -- <파일>` · `git stash` · `git reset` 처럼 다른 담당의 미커밋 변경을 지울 수 있는 명령은 쓰지 않는다. diff 를 만들 때는 따로 worktree(`git worktree add`)에서 한다.
- 공유 파일(`arm/src/main.rs` · `pipeline/src/main.rs` · 워크스페이스 `Cargo.toml`)은 통합 담당만 커밋한다. 다른 담당은 diff 를 통합 담당에게 넘기고, 통합 담당이 병합 · 빌드 · `cargo test` · `arm/gate.sh` 확인 뒤 커밋한다.
- 원격은 공개 GitHub `juyoung020/physical-agent-memory`(origin, 2026-12-11 공개 전환). 작업 단위마다 커밋한 뒤 `git pull --rebase` 하고 `git push`. 토큰 · 가중치 · data/ · models/ 는 올리지 않는다. 다른 에이전트 폴더의 변경은 커밋하지 않는다.
