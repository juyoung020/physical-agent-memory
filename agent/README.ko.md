# pam-agent

[English](README.md)

PAM 의 LLM 에이전트 층. 사람이 휴대폰 뷰어에 명령을 쓰면 — "지우개 어디 있어?", "지우개를 자 옆으로 옮겨",
"how many batteries are there?" — 에이전트가 서버 쪽 도구로 물체 기억에서 답하고, 집기 · 옮기기를 계획하고,
사람이 **확인**을 누르면 그 계획을 의도로 기록한다. 이 크레이트는 팔을 움직이지 않는다.

## 명령 처리

1. **로컬 라우터(모델 없음, $0, 약 1–15 ms).** 낱말 표(`lexicon.toml`)와 별칭 사전(`vocab/desk.txt`, `vocab/ko_en.txt`)으로
   의도 · 물체 · 관계 · 따옴표 글 · 크기를 채운다. 물체는 `/api/query` 와 같은 PE-Core 글 검색으로 정한다. 위치 · 개수 · 요약 ·
   집기 가능 · 옮기기 계획 · 대명사("그거" → 마지막 물체) · 닮은 물체 사이 되묻기 · 확인/취소 · 거절은 여기서 틀 답으로 끝난다.
   다 읽히지 않는 글은 모델로 보낸다.
2. **모델 계단.** 먼저 `claude-haiku-5-5`(effort `low`). 실패 신호(API 오류, 거절, `max_tokens`, 도구 오류 3 번, 한 번 고친 뒤에도
   확인 실패, 왕복 초과)가 나오면 그 차례를 버리고 `claude-sonnet-5-5`(`medium`)로 다시. ReAct 고리, 엄격 도구 스키마,
   병렬 도구 호출을 한 메시지로 답함, 실패는 `is_error`, 프롬프트 캐시(도구 → system 끝 `cache_control` + 대화 요청 단위 캐시),
   Sonnet/Opus 는 서버 쪽 거절 대체 모델.
3. **확인.** 최종 답의 개수("12개", "3 objects")와 물체 번호(`O35`)를 이번 차례 도구 결과와 맞춰 본다. 틀리면 한 번 고치게 하고,
   그래도 틀리면 위 모델로.

세션 상태는 구조체(목표 · 최근 물체 · 확인 기다리는 계획 · 되물음)이고 모델에는 `[state]` 한 줄로만 보인다. 기억 내용은 도구로만
모델에 간다. 대화 기록은 덧붙이기만 한다(생각 블록은 받은 그대로 돌려줌).

## 도구

| 도구 | 서버 쪽 계산 |
|---|---|
| `find_objects(query, graspable?, max_grip_width_mm?, state?, near_object_id?, near_name?, within_cm?, min_conf?, limit?)` | 글 일치 · 거르기 · 거리, `total` / `graspable_total` / `count_by_name`, `name_known`, 이름 투표 2 위로만 걸린 후보는 따로 |
| `object_detail(id)` | 자리 · 크기 · 집게 폭 · 이름 후보 · 확신도 · 자주 있던 곳 |
| `look(id? \| x_cm, y_cm, r_cm?)` | 그 영역의 지금 물체(시뮬 반영)와 확인 보기 자세 |
| `pick(id, check_only)` | 폭 대 개도 45 mm, 위에서 IK, 물리 계획기(`twin_check`, 3 초 제한), 닮은 물체 가리기, `risk_real`(집게 기준 오차 11 mm 대 턱 여유) → 실행(시뮬)하면 쥠 |
| `place(relation, ref_object_id?, x_cm?, y_cm?, direction?, dist_mm?, id?, check_only)` | 관계(기준 발자국 가장자리 + 반폭 + 15 mm), 방향 옮기기 shift(방향 유지: 더 가거나 옆으로 5 cm 까지, 뒤로는 없음, 막히면 `blocked_by`) 또는 점(막히면 요청 방향을 지키는 6 cm 안 가장 가까운 빈 자리), 모든 발자국과 틈, IK, 물리 계획기(롤아웃 끝 자세가 오면 그것) → 놓음(시뮬), 사후 검증 놓인 자리 대 목표 ≤ 15 mm |
| `push(id, direction \| angle_deg, dist_mm)` | 길 위 틈, 시작 · 끝 IK, 끝 자리 불확실 → 밀어 옮김(시뮬) |
| `move_to(x_cm, y_cm, z_cm? \| named=home)` · `gripper(open \| close, width_mm?)` | IK · 집게 상태(쥔 채 열면 떨어뜨림) |
| `write_text(text, size_mm, paper_id, pen_id)` | 기본 꺼짐(`[write] enabled`). 기억에서 연필 · 종이, 글이 종이에 맞는지, 그다음 쓰기 스킬 계획 API(`PAM_WRITE_SKILL`) |
| `scene_summary(max_objects)` | 상태별 · 이름별 수, 집을 수 있는 수, 위쪽 물체 |
| `ask_user(question, options)` | 차례를 끝냄. 답은 이 도구의 결과로 돌아옴 |

기본 동작은 숫자와 결과 코드를 돌려준다: `ok` · `hand_full` · `hand_empty` · `too_wide` · `unreachable`(`reach_mm` · `move_closer_cm`) ·
`collision` · `blocked_by` · `no_place` · `placed_off` · `dropped` · `needs_confirmation`, 또는 시간 초과 오류. 실행은 시뮬이다: 세션의 시뮬 장면
(쥔 물체 · 옮긴 물체)이 바뀌고 뒤 도구가 그것을 본다. 실팔 실행이 켜져 있으면 단계마다 확인 카드(`real_card`)도 남기고(놓기 카드 = 집기 + 놓기,
없어진 물체의 `look` = 책상 훑기 survey 카드) Confirm 뒤 `pam/src/arm.rs` 가 실행한다. 저장소 기본은 꺼짐(`[execute] enabled = false`), 켜기는
기계마다 `PAM_AGENT_EXECUTE=1`(예 `data/serve.env`) 또는 `agent/config.local.toml`(git 밖, `config.toml` 위에 합침). 로컬 라우터의 옮기기 · 집기 미리보기도 같은 검사를 쓴다.

결과는 짧은 JSON, 단위는 이름에(`x_cm`, `grip_width_mm`). 좌표는 로봇 베이스(x 앞, y 왼쪽).
왼쪽 · 오른쪽 · 앞 · 뒤는 로봇 받침에서 본 쪽(앞 = 로봇 쪽).

## 다시 빌드하지 않고 바로 반영되는 파일

| 파일 | 내용 |
|---|---|
| `config.toml` | 모드, 모델 · effort, 계단, 라우터 문턱, 집게 · 틈 한계, 쓰기 설정, 값 |
| `prompts/system.md` | 시스템 프롬프트 |
| `prompts/tools.toml` | 도구 설명(스키마는 `src/tools.rs`) |
| `lexicon.toml` | 라우터 낱말: 의도 · 관계 · 위험 낱말 · 대명사 · 예/아니오 · 지워도 되는 낱말 |
| `web/chat.js` | 뷰어 채팅 패널 |

모드: `cascade`(기본) · `local` · `haiku` / `sonnet` / `opus`(모델만) · `router+sonnet`(라우터 다음 모델 하나).

## API (PAM 프로세스 안)

```rust
use agent::{Agent, world::Host, http};

// 세계는 닫힘 함수로: 에이전트가 도구 호출마다 기억을 잠깐 빌림
let host = Host {
    mem: Box::new(move |f| { let g = app.lock().unwrap(); f(&g.mem, now(&g)) }),
    text: text.clone(),                 // Option<Arc<vision::text::TextEnc>>
    qv: qv.clone(),                     // 이름 표 벡터
    grasp: Box::new(move |id| /* id 의 집게 기준 잡기 JSON */ None),
    dir: mem_dir.clone(),               // intents.jsonl 자리
    robot: load_robot(),
};
let agent = Arc::new(Agent::new(&home("~/pam/agent"), &home("~/pam/vocab"), Arc::new(host))?);
let extra = http::extra(agent, Some(existing_extra));   // 채팅 끝점 먼저, 나머지는 원래 것
// 선택: 지금 사진의 같은 이름 검출(plan_grasp 의 닮은 물체 가리기)
agent::world::set_live_hook(Box::new(move |name| /* [{"pos_m":[x,y],"size_m":[l,w],"dino_cos":c,"mem_id":id}] */ vec![]));
// 물리 계획기, /api/twin/plan 과 같은 계산(또는 PAM_TWIN_URL): (물체 번호, 놓을 자리 x,y m | None) → {"best","summary","unreachable","reach_mm","candidates":[{"approach_used","tilt_deg",…}]}
agent::world::set_twin_hook(Box::new(move |id, to| /* pam-physics 로 계획 */ serde_json::json!({"error": "not linked"})));
// 마지막 실팔 실행(arm.rs last()): look 이 last_real_run.code 로 보임
agent::world::set_exec_hook(Box::new(|| serde_json::Value::Null));
```

`Agent::turn(&mut Session, text, mode, emit)` 은 명령 하나를 끝까지 처리하고 `TurnReport`(경로 · 답 · 도구 호출 · 지연 · 토큰 · 값)를
돌려준다. `emit` 은 아래 화면 사건을 받는다. `Agent::post / poll / confirm / reset` 은 웹 세션, `Agent::tool_defs()` 는 도구 정의.

### 끝점(GET, sgview 더한 끝점 꼴)

| 끝점 | 답 |
|---|---|
| `/api/chat?sid=&msg=[&mode=]` | 뒤에서 처리 시작 → `{"ok","since"}` |
| `/api/chat/poll?sid=&since=N` | `{"events","next","busy"}`. 사건: `user` · `route` · `tool` · `tool_error` · `text`(글 조각) · `text_reset` · `highlight`(물체 번호) · `plan`(카드) · `ask` · `escalate` · `done` |
| `/api/chat/confirm?sid=&plan=P3` | 확인한 의도(`pick` / `place` / `write`)를 `intents.jsonl` 에. `[execute] enabled = false` 인 동안 상태는 `confirmed_dry_run` |
| `/api/chat/reset?sid=` · `/api/chat/state?sid=` · `/api/chat/tools` | 세션 지움 · 상태 · 도구 정의 |
| `/agent/chat.js` | 채팅 패널. 뷰어 쪽에 `<script src="/agent/chat.js"></script>` 한 줄 |

패널은 오른쪽 아래 버튼: 이어 보이는 답, 도구 칩(초록 = 로컬), **확인** 버튼이 있는 계획 카드, 되물음 선택 버튼,
말한 물체를 3D 화면에 테두리로(뷰어 검색 강조).

## 명령줄

```bash
cargo build --release -p pam-agent
pam-agent ask --mem ~/pam/memory_store/desk "지우개 어디 있어?"
pam-agent chat --mem ~/pam/memory_store/desk --mode cascade
pam-agent serve --mem <기억 폴더> --bind <tailscale-ip> --port 8096   # 기억 사본으로 뷰어 + 채팅 패널
pam-agent eval --modes local,cascade,haiku,sonnet --judge claude-sonnet-5-5
pam-agent embed-cache                      # GPU 한 번(약 2 GB): 이름들의 PE-Core 글 벡터 → data/agent_eval/text_emb.bin
```

API 키는 `ANTHROPIC_API_KEY` 또는 `~/pam/.env` 에서 읽는다.

## 평가

`eval/cases.toml`: 한국어 · 영어 명령과 기대 결과(물체 번호, 수, 계획 종류, 가능 여부, 되물음 · 거절), 정확 검사가 맞지 않는 곳은
LLM 판정 기준. 종류: 조회 · 세기/거르기 · 집기 · 옮기기 · 모호/대명사 · 거절 · 다단계 · 쓰기. 기억 스냅샷은 `~/pam/data/agent_eval/`
(`mem_desk` · `mem_demo` 는 `memory_store/desk` · `data/demo_mem` 사본, `mem_staged` = `mem_desk` + 사람이 붙인 이름 2 개(O129 ruler,
O23 pencil) + 지우개 O35 를 보임으로, `mem_bare` = `mem_staged` 에서 종이 · 펜 없앰). 실행기는 GPU 없이 돈다(`pam-agent embed-cache` 가 GPU 로 한 번 채운 글 벡터 캐시, 없으면 이름 글자 일치). 시각은 스냅샷 저장 시각으로 고정하고
모드 · 종류별 정확도, 로컬 비율, p50/p90 지연, 명령당 값, 캐시 적중률을 낸다.

방법과 결과: [docs/agent.md](../docs/agent.md).
