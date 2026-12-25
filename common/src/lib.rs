//! ondevice 크레이트(slam · pipeline · sgview · tools · rsdriver)가 함께 쓰는 작은 조각.
//! - [`cli`]: 명령줄 읽기(`--키 값`, `--표시`), 묶음 인자 나누기
//! - [`control`]: 한 프로그램 안의 조종 신호(뷰어 리셋 · 수평 · 저장 버튼)
//! - [`slot`]: 단계 사이 "가장 새 장면" 칸(실시간 덮어씀, 재생은 하나도 버리지 않음)
//! - [`threads`]: 쓸 수 있는 코어, 스레드 우선순위·코어 묶기, 이름 붙은 rayon 풀
//! - [`tum`]: TUM RGB-D 목록·위치 파일 읽기, 시퀀스별 카메라 보정값
//! - [`quat`]: 사원수 → 회전 행렬(f64)
//! - [`img`]: PNG · PLY 바이트 짜기(기억 폴더와 녹화 도구가 같은 인코더)
//! - [`horn`]: 두 경로 맞추기(TUM 읽기 · 시각 짝 · Horn 회전 · 이동)
//! - [`prof`]: 장면 길 계측(복사 · 기다림 · 스레드별 CPU · 깨어남)
//! - [`models`]: 모델 폴더 규칙($ONDEVICE_MODELS · models/)
//! - [`memdir`]: 기억 폴더의 자물쇠
//! - [`port`]: 포트를 듣는 다른 프로그램 찾기(뷰어 포트가 이미 쓰일 때)
//! - [`sig`]: 끝내기 신호(Ctrl-C · SIGINT · SIGTERM) 받기
//! - [`rt`]: 처리 루프 하나 + 작업 풀의 뼈대(깨우개 · epoll · 완료 줄 · 줄 · 돌려받는 버퍼)
//! - `ort`(`onnx` 기능): 프로세스에 하나인 ONNX Runtime 환경
pub mod cli;
pub mod control;
pub mod horn;
pub mod slot;
pub mod img;
pub mod log;
pub mod models;
pub mod memdir;
pub mod port;
pub mod prof;
pub mod quat;
pub mod rt;
pub mod sig;
pub mod threads;
pub mod tum;


#[cfg(feature = "onnx")]
pub mod ort;
