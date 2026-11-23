# skillarm 연결

PAM 은 skillarm 의 한 구성 요소로 같은 PC 에서 서버로 돕니다(`pam run --live … --serve 127.0.0.1:8092` 또는 테일스케일 주소). skillarm 쪽은 읽기만 합니다.

| 쓰는 쪽 | 길 | 받는 것 |
|---|---|---|
| 코딩 에이전트(LLM, ASPIRE 루프) | `desk.md` 읽기, `GET /api/brief?budget=300` | 물체당 한 줄 글(이미지 없음, 물체 20 개 ≈ 1 천 토큰) |
| 에이전트 프로그램(`program.cpp`) | `api.recall_object(query, k)`(제안: [integration/skillarm_api.patch](../integration/skillarm_api.patch)) | 후보: 자리 · yaw · 크기 · 잡기 개도 · 닫는 각 · 확신도 · 이유 · 확인 자세 틱 |
| 하네스 · VLA 실행기(C++) | [integration/cpp/skillarm_memory_client.hpp](../integration/cpp/skillarm_memory_client.hpp) 로 `/api/query` | 같은 JSON |
| 스크립트 집기(`demo_collect.py` 방식) | `objects.json` 의 `grasp.center` · `grasp.closing_axis` → `plan_off(ctr, short, z, q0)` | 바로 IK 목표 |
| 스킬 실행 중 알림 | `GET /api/skill?name=pick eraser` | 뷰어 상태 줄에 "스킬: pick eraser" |
| 뷰어에서 누른 요청 | `GET /api/intent`(목록) | `intents.jsonl`: `{"kind":"pick","id":35}` · `{"kind":"place","id":35,"x":…,"y":…}` — 스킬이 읽어 실행 |

스킬 문서: [integration/skills/memory.md](../integration/skills/memory.md)(기억 → 확인 자세로 보기 → `localize_object` 로 다시 재기). skillarm 의 `skills/iterative-debugging/skills/` 에 넣고 README 표에 한 줄을 더하면 에이전트가 읽습니다.

skillarm 원본에 필요한 변경(사용자 확인 뒤 적용): `include/skillarm/api.hpp` 에 `MemoryCandidate` · `MemoryRecall` · `recall_object` 를 더하고, `src/api/api_impl.cpp` 에 HTTP 로 묻는 구현(위 헤더), 시뮬 어댑터는 `PROVIDER_UNAVAILABLE`.
