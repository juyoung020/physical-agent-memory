# pam-agent

[한국어](README.ko.md)

The LLM agent layer of PAM. A person types a command on the phone viewer — "지우개 어디 있어?", "지우개를 자 옆으로 옮겨",
"how many batteries are there?" — and the agent answers from the object memory with server-side tools, plans grasps and moves,
and records a plan as an intent once the person presses **Confirm**. The arm is never moved by this crate.

## How a command is handled

1. **Local router (no model, $0, ~1–15 ms).** A word table (`lexicon.toml`) plus the alias dictionaries (`vocab/desk.txt`,
   `vocab/ko_en.txt`) fill intent, objects, relation, quoted text and size. Objects are resolved by the same PE-Core text search as
   `/api/query`. Locate, count, summary, grasp check, move plan, pronouns ("그거" → last object), clarification between
   look-alikes, confirm / cancel and refusals are answered here with templates. Anything not fully parsed goes to the model.
2. **Model cascade.** `claude-haiku-5-5` at effort `low` first; on a failure signal (API error, refusal, `max_tokens`, three tool
   errors, a verification failure after one retry, too many rounds) the turn is discarded and re-run on `claude-sonnet-5-5` at `medium`.
   ReAct loop with strict tool schemas, parallel tool calls answered in one message, `is_error` results, prompt caching
   (tools → system with `cache_control`, plus request-level caching of the conversation), server-side refusal fallback on Sonnet/Opus.
3. **Verification.** Counts ("12개", "3 objects") and object ids (`O35`) in the final answer are checked against this turn's tool
   results; a mismatch gets one correction round, then escalation.

The session state is a struct — goal, recent objects, plan awaiting confirmation, pending question — shown to the model as one
`[state]` line. Memory contents reach the model only through tools. The history is append-only (thinking blocks passed back unchanged).

## Tools

| Tool | Server-side computation |
|---|---|
| `find_objects(query, graspable?, max_grip_width_mm?, state?, near_object_id?, near_name?, within_cm?, min_conf?, limit?)` | text match, filters, distances, `total` / `graspable_total` / `count_by_name`, `name_known`, uncertain second-vote matches listed apart |
| `object_detail(id)` | position, size, grip width, name candidates, confidence, usual places |
| `look(id? \| x_cm, y_cm, r_cm?)` | objects in that area now (with simulated changes) and a view pose |
| `pick(id, check_only)` | width vs the 45 mm opening, top-down IK, physics planner (`twin_check`, 3 s limit), look-alike check, `risk_real` (11 mm gripper-relative error vs jaw clearance) → executes (sim) and holds the object |
| `place(relation, ref_object_id?, x_cm?, y_cm?, direction?, dist_mm?, id?, check_only)` | spot from a relation (reference footprint edge + half-width + 15 mm), a shift in a direction (keeps the direction: slides further or ≤ 5 cm sideways, never backwards; blocked → `blocked_by`) or a point (blocked → nearest free spot within 6 cm that keeps the requested direction), clearance to every footprint, IK, physics planner (rollout end pose when given) → places (sim), post-check placed vs target ≤ 15 mm |
| `push(id, direction \| angle_deg, dist_mm)` | clearance along the path, IK at start and end, end uncertainty → slides the object (sim) |
| `move_to(x_cm, y_cm, z_cm? \| named=home)` · `gripper(open \| close, width_mm?)` | IK · gripper state (opening while holding drops the object) |
| `write_text(text, size_mm, paper_id, pen_id)` | off by default (`[write] enabled`); pencil/paper from memory, text fit, then the writing skill planner (`PAM_WRITE_SKILL`) |
| `scene_summary(max_objects)` | totals by state and name, graspable count, top objects |
| `ask_user(question, options)` | ends the turn; the reply returns as this tool's result |

Every primitive returns numbers and a code: `ok`, `hand_full`, `hand_empty`, `too_wide`, `unreachable` (with `reach_mm`, `move_closer_cm`),
`collision`, `blocked_by`, `no_place`, `placed_off`, `dropped`, `needs_confirmation`, or a timeout error. Execution is simulated: the session's
sim scene (held object, moved objects) changes and later tools see it. With real-arm execution on, each step also leaves a Confirm card
(`real_card`; the place card runs pick + place, `look` on a gone object leaves a survey card) and `pam/src/arm.rs` runs it after Confirm.
Execution is off in the repository (`[execute] enabled = false`); turn it on per machine with `PAM_AGENT_EXECUTE=1` (e.g. `data/serve.env`)
or `agent/config.local.toml` (git-ignored, merged over `config.toml`). The local router's move and pick previews use the same checks.

Results are compact JSON with units in the names (`x_cm`, `grip_width_mm`). Coordinates: robot base, x forward, y left.
Left/right/front/behind are as seen from the robot base (front = toward the robot).

## Files that reload without a rebuild

| File | What |
|---|---|
| `config.toml` | mode, models and effort, cascade, router thresholds, gripper and clearance limits, write settings, prices |
| `prompts/system.md` | system prompt |
| `prompts/tools.toml` | tool descriptions (schemas are in `src/tools.rs`) |
| `lexicon.toml` | router words: intents, relations, danger words, pronouns, yes/no, filler |
| `web/chat.js` | the viewer chat panel |

Modes: `cascade` (default), `local`, `haiku` / `sonnet` / `opus` (model only), `router+sonnet` (router, then one model).

## API (inside the PAM process)

```rust
use agent::{Agent, world::Host, http};

// World access through closures: the agent borrows the memory briefly per tool call
let host = Host {
    mem: Box::new(move |f| { let g = app.lock().unwrap(); f(&g.mem, now(&g)) }),
    text: text.clone(),                 // Option<Arc<vision::text::TextEnc>>
    qv: qv.clone(),                     // name table vectors
    grasp: Box::new(move |id| /* gripper-frame grasp JSON for id */ None),
    dir: mem_dir.clone(),               // intents.jsonl goes here
    robot: load_robot(),
};
let agent = Arc::new(Agent::new(&home("~/pam/agent"), &home("~/pam/vocab"), Arc::new(host))?);
let extra = http::extra(agent, Some(existing_extra));   // chat endpoints first, then the existing ones
// optional: same-name detections in the current frame, for the look-alike check in plan_grasp
agent::world::set_live_hook(Box::new(move |name| /* [{"pos_m":[x,y],"size_m":[l,w],"dino_cos":c,"mem_id":id}] */ vec![]));
// physics planner, same as /api/twin/plan (or set PAM_TWIN_URL): (object id, place x,y m | None) → {"best","summary","unreachable","reach_mm","candidates":[{"approach_used","tilt_deg",…}]}
agent::world::set_twin_hook(Box::new(move |id, to| /* plan with pam-physics */ serde_json::json!({"error": "not linked"})));
// last real-arm run (arm.rs last()), shown by look as last_real_run.code
agent::world::set_exec_hook(Box::new(|| serde_json::Value::Null));
```

`Agent::turn(&mut Session, text, mode, emit)` runs one command synchronously and returns a `TurnReport`
(route, answer, tool calls, latency, tokens, cost); `emit` receives the UI events below.
`Agent::post / poll / confirm / reset` drive web sessions; `Agent::tool_defs()` lists the tool definitions.

### Endpoints (GET, sgview extra-handler form)

| Endpoint | Answer |
|---|---|
| `/api/chat?sid=&msg=[&mode=]` | starts the turn in the background → `{"ok","since"}` |
| `/api/chat/poll?sid=&since=N` | `{"events","next","busy"}`; events: `user`, `route`, `tool`, `tool_error`, `text` (streamed deltas), `text_reset`, `highlight` (object ids), `plan` (card), `ask`, `escalate`, `done` |
| `/api/chat/confirm?sid=&plan=P3` | writes the confirmed intent (`pick` / `place` / `write`) to `intents.jsonl`, status `confirmed_dry_run` while `[execute] enabled = false` |
| `/api/chat/reset?sid=` · `/api/chat/state?sid=` · `/api/chat/tools` | session reset · state · tool definitions |
| `/agent/chat.js` | the chat panel; add `<script src="/agent/chat.js"></script>` to the viewer page |

The panel is a button at the bottom right: streamed answer, tool chips (green = local), plan cards with **Confirm**, option buttons
for questions, and the referenced objects outlined in the 3D view (the viewer's search highlight).

## Command line

```bash
cargo build --release -p pam-agent
pam-agent ask --mem ~/pam/memory_store/desk "지우개 어디 있어?"
pam-agent chat --mem ~/pam/memory_store/desk --mode cascade
pam-agent serve --mem <memory dir> --bind <tailscale-ip> --port 8096   # viewer + chat panel on a copy of a memory
pam-agent eval --modes local,cascade,haiku,sonnet --judge claude-sonnet-5-5
pam-agent embed-cache                      # GPU once (~2 GB): PE-Core text vectors for names → data/agent_eval/text_emb.bin
```

The API key is read from `ANTHROPIC_API_KEY` or `~/pam/.env`.

## Eval

`eval/cases.toml`: commands in Korean and English with expected object ids, numbers, plan kind, feasibility, clarification or
refusal, and an LLM-as-judge criterion where an exact check does not fit. Categories: lookup, count/filter, grasp, move,
ambiguous/pronoun, refuse, multistep, write. Memory snapshots live in `~/pam/data/agent_eval/` (`mem_desk`, `mem_demo` copied from
`memory_store/desk` and `data/demo_mem`; `mem_staged` = `mem_desk` plus two human labels (O129 ruler, O23 pencil) and the eraser O35
marked seen; `mem_bare` = `mem_staged` without paper or pens). The runner needs no GPU (text-embedding cache filled once by `pam-agent embed-cache` on the GPU, else name matching); it fixes the clock to each snapshot's save time and reports
accuracy, local share, p50/p90 latency, cost per command and cache hit rate per mode and category.

Method and results: [docs/agent.md](../docs/agent.md).
