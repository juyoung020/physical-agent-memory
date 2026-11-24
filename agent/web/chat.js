// PAM 채팅 패널(뷰어에 더하는 것): 오른쪽 아래 버튼 → 패널. 글 조각을 이어 보이고, 도구 칩 · 계획 카드(확인 버튼) · 3D 강조.
// 서버: /api/chat · /api/chat/poll · /api/chat/confirm (agent/src/http.rs)
(function () {
  if (window.__pamChat) return; window.__pamChat = true;
  const sid = (() => { try { let s = localStorage.getItem("pam_chat_sid"); if (!s) { s = "w" + Math.random().toString(36).slice(2, 10); localStorage.setItem("pam_chat_sid", s); } return s; } catch (e) { return "w" + Date.now(); } })();
  const css = `
#pc-btn{position:fixed;right:14px;bottom:14px;z-index:1000;width:52px;height:52px;border-radius:26px;border:0;background:#2563eb;color:#fff;box-shadow:0 4px 14px #0006;cursor:pointer;display:flex;align-items:center;justify-content:center}
#pc-btn svg{width:26px;height:26px}
#pc{position:fixed;right:10px;bottom:74px;z-index:1000;width:min(380px,calc(100vw - 20px));height:min(70vh,560px);display:none;flex-direction:column;background:#0f172aee;color:#e2e8f0;border:1px solid #334155;border-radius:14px;box-shadow:0 8px 30px #0008;font:14px/1.45 system-ui,sans-serif;backdrop-filter:blur(6px)}
#pc.open{display:flex}
#pc-h{display:flex;align-items:center;gap:8px;padding:8px 10px;border-bottom:1px solid #334155;font-weight:600}
#pc-h span{flex:1}#pc-h button{background:none;border:0;color:#94a3b8;cursor:pointer;font-size:13px}
#pc-log{flex:1;overflow-y:auto;padding:10px;display:flex;flex-direction:column;gap:8px}
.pc-u{align-self:flex-end;background:#2563eb;color:#fff;padding:6px 10px;border-radius:12px 12px 2px 12px;max-width:85%;white-space:pre-wrap}
.pc-a{align-self:flex-start;background:#1e293b;padding:6px 10px;border-radius:12px 12px 12px 2px;max-width:92%;white-space:pre-wrap}
.pc-chips{display:flex;flex-wrap:wrap;gap:4px;align-self:flex-start}
.pc-chip{font:11px ui-monospace,monospace;background:#334155;color:#cbd5e1;border-radius:9px;padding:1px 7px}
.pc-chip.err{background:#7f1d1d}.pc-chip.loc{background:#14532d}
.pc-meta{font-size:11px;color:#64748b;align-self:flex-start}
.pc-card{align-self:stretch;border:1px solid #475569;border-radius:10px;padding:8px;background:#111827}
.pc-card b{display:block;margin-bottom:4px}.pc-card.no{border-color:#7f1d1d}
.pc-card ol{margin:4px 0 6px 18px;padding:0;font-size:12px;color:#cbd5e1}
.pc-card .why{font-size:12px;color:#fca5a5}
.pc-card img{max-width:100%;border-radius:6px;margin:4px 0}
.pc-card button,.pc-opt{background:#16a34a;color:#fff;border:0;border-radius:8px;padding:6px 12px;cursor:pointer;font-size:13px}
.pc-card button:disabled{background:#334155;cursor:default}
.pc-opt{background:#334155;margin:2px 4px 0 0;padding:4px 9px;font-size:12px}
#pc-f{display:flex;gap:6px;padding:8px;border-top:1px solid #334155}
#pc-in{flex:1;min-width:0;background:#0b1220;color:#e2e8f0;border:1px solid #334155;border-radius:10px;padding:8px 10px;font-size:15px}
#pc-send{background:#2563eb;color:#fff;border:0;border-radius:10px;padding:0 14px;font-size:14px;cursor:pointer}
#pc-send:disabled{background:#334155}`;
  const st = document.createElement("style"); st.textContent = css; document.head.appendChild(st);
  const btn = document.createElement("button"); btn.id = "pc-btn"; btn.title = "PAM agent";
  btn.innerHTML = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M21 12a8 8 0 0 1-11.6 7.1L4 20l1-4.6A8 8 0 1 1 21 12z"/></svg>';
  const pc = document.createElement("div"); pc.id = "pc";
  pc.innerHTML = '<div id="pc-h"><span>PAM agent</span><button id="pc-new">new</button><button id="pc-x">close</button></div><div id="pc-log"></div>' +
    '<form id="pc-f"><input id="pc-in" autocomplete="off" placeholder="지우개 어디 있어? · Move the eraser next to the ruler"><button id="pc-send">Send</button></form>';
  document.body.appendChild(btn); document.body.appendChild(pc);
  const $ = id => document.getElementById(id), log = $("pc-log");
  btn.onclick = () => { pc.classList.toggle("open"); if (pc.classList.contains("open")) $("pc-in").focus(); };
  $("pc-x").onclick = () => pc.classList.remove("open");
  $("pc-new").onclick = async () => { await fetch(`/api/chat/reset?sid=${sid}`); log.innerHTML = ""; next = 0; };
  const esc = t => String(t).replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
  const add = (cls, html) => { const d = document.createElement("div"); d.className = cls; d.innerHTML = html; log.appendChild(d); log.scrollTop = log.scrollHeight; return d; };
  let next = 0, cur = null, chips = null, polling = false;
  function highlight(ids) {
    try {
      if (typeof findShow === "function" && typeof objs !== "undefined") {
        findShow({ results: ids.map((id, i) => ({ id, score: Math.max(0.3, 1 - 0.2 * i), by: "agent", p_name: 0, p_look: 0 })), semantic: true, names: [] });
        const o = objs.get(ids[0]); if (o && typeof flyTo === "function") flyTo(o);
      }
    } catch (e) {}
  }
  function card(c) {
    const d = add("pc-card" + (c.feasible ? "" : " no"), ""); if (c.plan_id) d.dataset.plan = c.plan_id;
    const steps = (c.steps || []).map(s => `<li>${esc(s)}</li>`).join("");
    const why = (c.reasons || []).length ? `<div class="why">${(c.reasons || []).map(esc).join("<br>")}</div>` : "";
    const img = c.preview ? `<img src="${String(c.preview).startsWith("data:") || String(c.preview).startsWith("http") ? esc(c.preview) : "data:image/png;base64," + esc(c.preview)}" alt="">` : "";
    d.innerHTML = `<b>${esc(c.plan_id)} · ${esc(c.title)}</b>${img}${steps ? "<ol>" + steps + "</ol>" : ""}${why}` + (c.feasible && c.confirmable !== false && !c.executed_sim ? `<button>Confirm</button>` : c.feasible ? `<span class="pc-meta">${c.executed_sim ? "simulated" : "check"}</span>` : `<span class="pc-meta">${esc(c.verdict || "not feasible")}</span>`);
    const b = d.querySelector("button");
    if (b) b.onclick = async () => { b.disabled = true; b.textContent = "…"; const r = await (await fetch(`/api/chat/confirm?sid=${sid}&plan=${encodeURIComponent(c.plan_id)}`)).json(); b.textContent = r.ok ? "Recorded (" + (r.intent && r.intent.status) + ")" : "Failed: " + (r.error || ""); };
  }
  function ev(e) {
    switch (e.type) {
      case "user": add("pc-u", esc(e.text)); cur = null; chips = null; break;
      case "route": add("pc-meta", `→ ${esc(e.model)} (${esc(e.effort)})`); break;
      case "escalate": add("pc-meta", `↑ escalate: ${esc(e.reason)}`); break;
      case "tool": case "tool_error": {
        if (!chips) chips = add("pc-chips", "");
        const s = document.createElement("span"); s.className = "pc-chip" + (e.type === "tool_error" || e.ok === false ? " err" : e.local ? " loc" : "");
        const a = e.input ? Object.entries(e.input).filter(([k, v]) => v !== null && v !== "").map(([k, v]) => typeof v === "object" ? k : v).join(", ") : "";
        s.textContent = e.type === "tool_error" ? `${e.name}: ${e.error}` : `${e.name}(${a})`; chips.appendChild(s); cur = null; break; }
      case "text": if (!cur) cur = add("pc-a", ""); cur.textContent += e.delta; log.scrollTop = log.scrollHeight; break;
      case "text_reset": if (cur) cur.remove(); cur = null; break;
      case "highlight": highlight(e.ids || []); break;
      case "plan": card(e.card); cur = null; break;
      case "plan_withdraw": for (const d of log.querySelectorAll(".pc-card")) if (d.dataset.plan === e.plan_id) { const b = d.querySelector("button"); if (b) b.remove(); d.style.opacity = 0.5; } break;
      case "ask": if (e.options && e.options.length) { const d = add("pc-chips", ""); for (const o of e.options) { const b = document.createElement("button"); b.className = "pc-opt"; b.textContent = o; b.onclick = () => send(o.replace(/^\d+\.\s*/, "").split(" ")[0]); d.appendChild(b); } } break;
      case "done": add("pc-meta", `${esc(e.route)} · ${Math.round(e.ms)} ms · $${(e.cost_usd || 0).toFixed(4)}`); cur = null; chips = null; break;
      case "error": add("pc-a", "error: " + esc(e.error)); break;
      case "confirmed": break;
    }
  }
  async function poll() {
    if (polling) return; polling = true;
    try {
      for (let i = 0; i < 600; i++) {
        const r = await (await fetch(`/api/chat/poll?sid=${sid}&since=${next}`)).json();
        for (const e of r.events) ev(e); next = r.next;
        if (!r.busy) break;
        await new Promise(ok => setTimeout(ok, 150));
      }
    } catch (e) {}
    polling = false; $("pc-send").disabled = false;
  }
  async function send(t) {
    t = (t || "").trim(); if (!t) return;
    $("pc-send").disabled = true;
    const r = await (await fetch(`/api/chat?sid=${sid}&msg=${encodeURIComponent(t)}`)).json();
    if (!r.ok) { add("pc-a", "error: " + esc(r.error)); $("pc-send").disabled = false; return; }
    poll();
  }
  $("pc-f").onsubmit = ev2 => { ev2.preventDefault(); const t = $("pc-in").value; $("pc-in").value = ""; send(t); };
  poll();
})();
