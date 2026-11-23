//! 쓰기 스킬 계획 API(skillarm-write-server, HTTP 127.0.0.1:7757). 획 · 압력 · 트윈 검사는 그 스킬이 하고 여기서는 부르기만.
//! POST /plan_write {"text","size_mm","paper":{x,y,z,yaw,w,h},"pencil":{x,y,z,yaw,length,diam},"sim_check":true}
//!   → {ok, plan_id, preview_png, est_duration_s, feasible, issues[], regrasp, precheck_ms}
//! 실행(/execute_plan)은 부르지 않는다: 확인 버튼은 의도만 기록.
use serde_json::{Value, json};
use std::time::Duration;

pub fn url() -> String {
    std::env::var("PAM_WRITE_SKILL").unwrap_or_else(|_| "http://127.0.0.1:7757".into())
}

/// 서버가 없으면 None(연결 안 됨), 있으면 답 또는 오류
pub fn plan_write(req: &Value) -> Option<Result<Value, String>> {
    let a: ureq::Agent = ureq::Agent::config_builder()
        .http_status_as_error(false)
        .timeout_connect(Some(Duration::from_millis(300)))
        .timeout_global(Some(Duration::from_secs(10)))
        .build()
        .into();
    let r = match a.post(format!("{}/plan_write", url())).header("content-type", "application/json").send(req.to_string().as_bytes()) {
        Ok(r) => r,
        Err(ureq::Error::ConnectionFailed) | Err(ureq::Error::Io(_)) | Err(ureq::Error::HostNotFound) => return None,
        Err(e) => return Some(Err(format!("write skill: {e}"))),
    };
    let st = r.status().as_u16();
    let body = r.into_body().read_to_string().unwrap_or_default();
    if st != 200 {
        return Some(Err(format!("write skill {st}: {}", body.chars().take(300).collect::<String>())));
    }
    Some(serde_json::from_str::<Value>(&body).map_err(|e| format!("write skill json: {e}")))
}

/// 기억 물체 → 쓰기 스킬 자세(m · rad)
pub fn paper_pose(o: &memory::Object) -> Value {
    json!({"x": o.pos[0], "y": o.pos[1], "z": o.pos[2], "yaw": o.yaw, "w": o.size[0], "h": o.size[1]})
}
pub fn pencil_pose(o: &memory::Object) -> Value {
    json!({"x": o.pos[0], "y": o.pos[1], "z": o.pos[2], "yaw": o.yaw, "length": o.size[0], "diam": o.size[1].min(o.size[2].max(0.004))})
}
