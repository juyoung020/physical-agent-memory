# Changelog

이 프로젝트의 주요 변경 사항을 모두 이 파일에 기록한다.
형식은 [Keep a Changelog 1.1.0](https://keepachangelog.com/ko/1.1.0/) 을, 버전은 [Semantic Versioning 2.0.0](https://semver.org/lang/ko/) 을 따른다.

## [Unreleased]

### Added
- SO-101 손목 카메라와 관절값만으로 책상 물체를 오래 기억한다(FK 카메라 자세, 책상 평면 3D, 0.23 s 카메라 지연 보정).
- 물체를 다음 날 다른 자리에서도 같은 번호로 알아본다(사진 벡터 · 색 · 크기, 함께 보인 적 없는 닮은 물체 합치기).
- 안 보임 증거 · 가림 · 쥠 · 놓음 · 확신도 감쇠 · 자주 있던 곳을 기억한다.
- 집게 메쉬로 그린 자기 마스크로 집게와 쥔 물체를 책상 물체에서 뺀다.
- 물체 외곽선에서 위에서 잡는 후보(닫는 각 · 폭 · 점수)를 낸다.
- 글 질의 API(`/api/query` · `/api/brief` · `/api/object`)와 LLM 용 `desk.md`, 기계용 `objects.json`(schema pam/objects v1), `history.jsonl` 을 낸다.
- 원본 sgview 뷰어로 책상 점 지도 · 물체 점 · SO-101 팔(FK 자세) · 팔 상태 줄 · 그리퍼 경로를 보이고, 물체 · 책상을 눌러 집기/옮기기 요청을 남긴다.
- 실시간 읽기 전용 입력(7755 상태 · 7756 사진)과 기록 재생(`--realtime` 시연), 재생 검증 표(`tools/validate.sh`)가 생겼다.
- 단안 깊이(Depth Anything V2 · Metric3D · 미리 계산한 DA3)를 책상에 맞춰 쓰는 깊이 공급자와 비교 명령(`pam depthcmp`)이 생겼다.
- 여러 자세 스테레오(FK 자세 + 높이 평면 훑기)로 실제 높이를 얻고, 2 mm surfel 3D 점 지도(잔상 지우기 · 튀는 점 거르기)를 저장 · 이어 쓴다.
- 물체 점에서 두 턱 접촉점 · 접근 · 폭 · 점수로 잡는 부분을 내고 뷰어에 유령 집게로 보인다.
- 뷰어 팔은 서버 FK 의 몸체별 자세를 그대로 그리고, 손목 카메라 고정대가 붙었다.
