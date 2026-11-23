//! wasm32 용 C ABI (feature `wasm-api`). wasm-bindgen 없이 node/브라우저가 직접 부른다.
//! 순서: `pp_alloc` 로 버퍼를 받아 파일을 써 넣고 `pp_vfs_add` → `pp_load(main)` → `pp_step` …
//! 상태는 `pp_qpos` 등이 돌려주는 포인터(f64 배열)로 읽고 쓴다.

use crate::{Data, Model};
use std::collections::HashMap;

struct State {
    vfs: HashMap<String, Vec<u8>>,
    model: Option<Model>,
    data: Option<Data>,
    err: String,
}

static mut STATE: Option<State> = None;

#[allow(static_mut_refs)]
fn st() -> &'static mut State {
    unsafe { STATE.get_or_insert_with(|| State { vfs: HashMap::new(), model: None, data: None, err: String::new() }) }
}

fn s(ptr: *const u8, len: usize) -> String {
    unsafe { String::from_utf8_lossy(std::slice::from_raw_parts(ptr, len)).into_owned() }
}

/// 바이트 버퍼 할당 (해제하지 않는다: 파일 몇 개 용)
#[unsafe(no_mangle)]
pub extern "C" fn pp_alloc(len: usize) -> *mut u8 {
    let mut v = vec![0u8; len];
    let p = v.as_mut_ptr();
    std::mem::forget(v);
    p
}

/// VFS 에 파일 추가
#[unsafe(no_mangle)]
pub extern "C" fn pp_vfs_add(name: *const u8, nlen: usize, data: *const u8, dlen: usize) {
    let bytes = unsafe { std::slice::from_raw_parts(data, dlen) }.to_vec();
    st().vfs.insert(s(name, nlen), bytes);
}

/// 모델 읽기. 성공 0, 실패 -1 (`pp_err` 로 메시지)
#[unsafe(no_mangle)]
pub extern "C" fn pp_load(main: *const u8, len: usize) -> i32 {
    let st = st();
    match Model::from_mjcf_vfs(&s(main, len), &st.vfs) {
        Ok(m) => {
            st.data = Some(Data::new(&m));
            st.model = Some(m);
            0
        }
        Err(e) => {
            st.err = e;
            -1
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn pp_err() -> *const u8 {
    st().err.push('\0');
    st().err.as_ptr()
}

#[unsafe(no_mangle)]
pub extern "C" fn pp_step(n: i32) {
    let st = st();
    let (m, d) = (st.model.as_ref().unwrap(), st.data.as_mut().unwrap());
    for _ in 0..n {
        d.step(m);
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn pp_forward() {
    let st = st();
    st.data.as_mut().unwrap().forward(st.model.as_ref().unwrap());
}

#[unsafe(no_mangle)]
pub extern "C" fn pp_nq() -> i32 {
    st().model.as_ref().map(|m| m.nq as i32).unwrap_or(0)
}
#[unsafe(no_mangle)]
pub extern "C" fn pp_nv() -> i32 {
    st().model.as_ref().map(|m| m.nv as i32).unwrap_or(0)
}
#[unsafe(no_mangle)]
pub extern "C" fn pp_nu() -> i32 {
    st().model.as_ref().map(|m| m.nu as i32).unwrap_or(0)
}
#[unsafe(no_mangle)]
pub extern "C" fn pp_nbody() -> i32 {
    st().model.as_ref().map(|m| m.nbody as i32).unwrap_or(0)
}
#[unsafe(no_mangle)]
pub extern "C" fn pp_qpos() -> *mut f64 {
    st().data.as_mut().unwrap().qpos.as_mut_ptr()
}
#[unsafe(no_mangle)]
pub extern "C" fn pp_qvel() -> *mut f64 {
    st().data.as_mut().unwrap().qvel.as_mut_ptr()
}
#[unsafe(no_mangle)]
pub extern "C" fn pp_ctrl() -> *mut f64 {
    st().data.as_mut().unwrap().ctrl.as_mut_ptr()
}
#[unsafe(no_mangle)]
pub extern "C" fn pp_xpos() -> *const f64 {
    st().data.as_ref().unwrap().xpos.as_ptr()
}
#[unsafe(no_mangle)]
pub extern "C" fn pp_xquat() -> *const f64 {
    st().data.as_ref().unwrap().xquat.as_ptr()
}
#[unsafe(no_mangle)]
pub extern "C" fn pp_ncon() -> i32 {
    st().data.as_ref().map(|d| d.contact.len() as i32).unwrap_or(0)
}
#[unsafe(no_mangle)]
pub extern "C" fn pp_time() -> f64 {
    st().data.as_ref().map(|d| d.time).unwrap_or(0.0)
}
/// 상태를 qpos0 로
#[unsafe(no_mangle)]
pub extern "C" fn pp_reset() {
    let st = st();
    if let (Some(m), Some(d)) = (st.model.as_ref(), st.data.as_mut()) {
        d.reset(m);
    }
}
