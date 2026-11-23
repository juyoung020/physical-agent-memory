//! sgview(원본 뷰어 서버)에 더하는 끝점의 요청 · 응답 꼴. `extra()` 가 sgview::set_extra 에 거는 함수로 바꾼다
//! (여기서 404 면 sgview 의 원래 끝점이 답함).
use std::collections::HashMap;
use std::sync::Arc;

pub struct Request {
    pub path: String,
    pub query: HashMap<String, String>,
}
impl Request {
    pub fn arg(&self, k: &str) -> Option<&str> {
        self.query.get(k).map(|s| s.as_str())
    }
}
pub struct Response {
    pub status: u16,
    pub ctype: &'static str,
    pub body: Vec<u8>,
}
impl Response {
    pub fn json(v: &impl ToString) -> Response {
        Response { status: 200, ctype: "application/json; charset=utf-8", body: v.to_string().into_bytes() }
    }
    pub fn bytes(ctype: &'static str, body: Vec<u8>) -> Response {
        Response { status: 200, ctype, body }
    }
    pub fn not_found() -> Response {
        Response { status: 404, ctype: "text/plain", body: b"not found".to_vec() }
    }
}
pub type Handler = Arc<dyn Fn(&Request) -> Response + Send + Sync>;

pub fn extra(h: Handler) -> sgview::Extra {
    Arc::new(move |path: &str, q: &HashMap<String, String>| {
        let r = h(&Request { path: path.to_string(), query: q.clone() });
        (r.status != 404).then_some((r.status, r.ctype, r.body))
    })
}
