//! PyTorch 체크포인트(`torch.save` 의 zip 형식: `<이름>/data.pkl` + 텐서 저장소 `<이름>/data/<키>`)에서 텐서를 꺼낸다.
//! zip 목차 · data.pkl 은 바이트 구간으로만 읽고(받을 때는 필요한 저장소 구간만 내려받음), data.pkl 은 여기 짠 작은 pickle 해석기로 푼다.
//! 파이썬 객체는 만들지 않는다: 사전 · 목록 · 튜플 · 수 · 글은 값으로, 텐서는 (저장소 키, 자료형, 시작, 모양, 보폭)으로,
//! 모르는 클래스의 객체는 BUILD 로 받은 속성 사전만 남긴다(모듈째 저장한 체크포인트: `_modules` · `_parameters` · `_buffers` 를 따라 이름을 만든다).
use super::net::Src;
use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;

// ---------- zip ----------

/// zip 항목: 이름 → (압축 방식, 압축된 크기, 원래 크기, 지역 머리 위치)
struct ZipEntry {
    method: u16,
    csize: u64,
    usize_: u64,
    local: u64,
}

fn u16le(b: &[u8], i: usize) -> u16 {
    u16::from_le_bytes([b[i], b[i + 1]])
}
fn u32le(b: &[u8], i: usize) -> u32 {
    u32::from_le_bytes(b[i..i + 4].try_into().unwrap())
}
fn u64le(b: &[u8], i: usize) -> u64 {
    u64::from_le_bytes(b[i..i + 8].try_into().unwrap())
}

/// 중앙 목록(끝 쪽 64 KB 에서 끝 표시를 찾고, zip64 면 zip64 끝 표시를 따라감)
fn zip_dir(src: &Src) -> Result<HashMap<String, ZipEntry>, String> {
    let len = src.len()?;
    let tail_len = len.min(65536 + 22);
    let tail = src.read_at(len - tail_len, tail_len)?;
    let e = (0..=tail.len().saturating_sub(22)).rev().find(|&i| u32le(&tail, i) == 0x06054b50).ok_or(format!("{}: not a zip file", src.name()))?;
    let mut n = u16le(&tail, e + 10) as u64;
    let mut size = u32le(&tail, e + 12) as u64;
    let mut off = u32le(&tail, e + 16) as u64;
    if n == 0xffff || size == 0xffff_ffff || off == 0xffff_ffff {
        // zip64 끝 표시 위치 알림(끝 표시 바로 앞 20 바이트)
        let l = e.checked_sub(20).ok_or("zip64 locator missing")?;
        if u32le(&tail, l) != 0x07064b50 {
            return Err("zip64 locator missing".into());
        }
        let z = u64le(&tail, l + 8);
        let rec = src.read_at(z, 56)?;
        if u32le(&rec, 0) != 0x06064b50 {
            return Err("zip64 end record missing".into());
        }
        n = u64le(&rec, 32);
        size = u64le(&rec, 40);
        off = u64le(&rec, 48);
    }
    let cd = src.read_at(off, size)?;
    let mut out = HashMap::new();
    let mut p = 0usize;
    for _ in 0..n {
        if u32le(&cd, p) != 0x02014b50 {
            return Err("bad zip central directory".into());
        }
        let method = u16le(&cd, p + 10);
        let mut csize = u32le(&cd, p + 20) as u64;
        let mut usize_ = u32le(&cd, p + 24) as u64;
        let (nl, xl, cl) = (u16le(&cd, p + 28) as usize, u16le(&cd, p + 30) as usize, u16le(&cd, p + 32) as usize);
        let mut local = u32le(&cd, p + 42) as u64;
        let name = String::from_utf8_lossy(&cd[p + 46..p + 46 + nl]).into_owned();
        // zip64 덧붙임(0x0001): 0xffffffff 인 칸만 차례로
        let mut x = p + 46 + nl;
        let xe = x + xl;
        while x + 4 <= xe {
            let (id, sz) = (u16le(&cd, x), u16le(&cd, x + 2) as usize);
            if id == 1 {
                let mut q = x + 4;
                if usize_ == 0xffff_ffff {
                    usize_ = u64le(&cd, q);
                    q += 8;
                }
                if csize == 0xffff_ffff {
                    csize = u64le(&cd, q);
                    q += 8;
                }
                if local == 0xffff_ffff {
                    local = u64le(&cd, q);
                }
            }
            x += 4 + sz;
        }
        out.insert(name, ZipEntry { method, csize, usize_, local });
        p = xe + cl;
    }
    Ok(out)
}

/// 항목 자료의 시작 위치(지역 머리 30 바이트 + 이름 + 덧붙임 뒤)
fn data_off(src: &Src, e: &ZipEntry) -> Result<u64, String> {
    let h = src.read_at(e.local, 30)?;
    if u32le(&h, 0) != 0x04034b50 {
        return Err("bad zip local header".into());
    }
    Ok(e.local + 30 + u16le(&h, 26) as u64 + u16le(&h, 28) as u64)
}

/// zip 파일을 통째로 풀기(작은 파일: 시뮬 물체). 저장(0) · deflate(8)만
pub fn unzip(bytes: &[u8], dest: &std::path::Path) -> Result<usize, String> {
    let tmp = std::env::temp_dir().join(format!("pam_unzip_{}.zip", std::process::id()));
    std::fs::write(&tmp, bytes).map_err(|e| e.to_string())?;
    let src = Src::File(tmp.clone());
    let dir = zip_dir(&src);
    let r = (|| {
        let dir = dir?;
        let mut n = 0;
        for (name, e) in &dir {
            if name.ends_with('/') {
                continue;
            }
            if name.split(['/', '\\']).any(|c| c == ".." || c.contains(':')) || name.starts_with('/') {
                return Err(format!("unsafe path in zip: {name}"));
            }
            let a = data_off(&src, e)? as usize;
            let raw = &bytes[a..a + e.csize as usize];
            let data = match e.method {
                0 => raw.to_vec(),
                8 => {
                    use std::io::Read;
                    let mut v = Vec::with_capacity(e.usize_ as usize);
                    flate2::read::DeflateDecoder::new(raw).read_to_end(&mut v).map_err(|e| format!("{name}: {e}"))?;
                    v
                }
                m => return Err(format!("{name}: zip method {m} not supported")),
            };
            let p = dest.join(name);
            if let Some(d) = p.parent() {
                std::fs::create_dir_all(d).map_err(|e| format!("{}: {e}", d.display()))?;
            }
            std::fs::write(&p, data).map_err(|e| format!("{}: {e}", p.display()))?;
            n += 1;
        }
        Ok(n)
    })();
    std::fs::remove_file(&tmp).ok();
    r
}

// ---------- pickle ----------

/// 텐서 자리: 저장소 키, 자료형(safetensors 이름), 저장소 안 시작(원소), 모양, 보폭(원소)
#[derive(Clone, Debug)]
pub struct TRef {
    pub key: String,
    pub dtype: String,
    pub start: u64,
    pub shape: Vec<usize>,
    pub stride: Vec<usize>,
}

#[derive(Clone, Debug)]
enum V {
    None,
    Bool,
    Int(i64),
    Float,
    Str(String),
    Bytes,
    Tuple(Vec<V>),
    List(Rc<RefCell<Vec<V>>>),
    Dict(Rc<RefCell<Vec<(V, V)>>>),
    Global(String, String),
    /// 모르는 객체: 속성 사전(BUILD 의 상태)
    Obj(Rc<RefCell<Vec<(V, V)>>>),
    /// persistent_load 로 받은 저장소: (키, 자료형)
    Storage(String, String),
    Tensor(TRef),
    Mark,
}

fn storage_dtype(cls: &str) -> Option<&'static str> {
    Some(match cls {
        "HalfStorage" => "F16",
        "FloatStorage" => "F32",
        "BFloat16Storage" => "BF16",
        "DoubleStorage" => "F64",
        "LongStorage" => "I64",
        "IntStorage" => "I32",
        "ShortStorage" => "I16",
        "CharStorage" => "I8",
        "ByteStorage" => "U8",
        "BoolStorage" => "BOOL",
        _ => return None,
    })
}

fn ints(v: &V) -> Result<Vec<usize>, String> {
    match v {
        V::Tuple(t) => t.iter().map(|x| if let V::Int(i) = x { Ok(*i as usize) } else { Err("tensor size is not an int".to_string()) }).collect(),
        _ => Err("tensor size is not a tuple".into()),
    }
}

/// REDUCE: 함수(전역 이름) × 인자 튜플 → 값
fn reduce(f: V, args: V) -> Result<V, String> {
    let V::Global(m, n) = &f else { return Ok(V::Obj(Rc::new(RefCell::new(vec![])))) };
    let a = match args {
        V::Tuple(t) => t,
        _ => vec![],
    };
    Ok(match (m.as_str(), n.as_str()) {
        ("torch._utils", "_rebuild_tensor_v2") | ("torch._utils", "_rebuild_tensor") => {
            let (V::Storage(key, dtype), V::Int(start)) = (&a[0], &a[1]) else { return Err("unexpected _rebuild_tensor arguments".into()) };
            V::Tensor(TRef { key: key.clone(), dtype: dtype.clone(), start: *start as u64, shape: ints(&a[2])?, stride: ints(&a[3])? })
        }
        ("torch._utils", "_rebuild_parameter") | ("torch._utils", "_rebuild_parameter_with_state") => a.into_iter().next().unwrap_or(V::None),
        ("collections", "OrderedDict") | ("builtins", "dict") => V::Dict(Rc::new(RefCell::new(vec![]))),
        ("builtins", "set") | ("builtins", "frozenset") | ("builtins", "list") => V::List(Rc::new(RefCell::new(vec![]))),
        _ => V::Obj(Rc::new(RefCell::new(vec![]))),
    })
}

/// data.pkl → 맨 위 값
fn unpickle(b: &[u8]) -> Result<V, String> {
    let mut st: Vec<V> = vec![];
    let mut memo: HashMap<u64, V> = HashMap::new();
    let mut i = 0usize;
    let pop = |st: &mut Vec<V>| st.pop().ok_or("pickle stack underflow".to_string());
    let pop_mark = |st: &mut Vec<V>| -> Result<Vec<V>, String> {
        let k = st.iter().rposition(|v| matches!(v, V::Mark)).ok_or("pickle mark missing")?;
        let items = st.split_off(k + 1);
        st.pop();
        Ok(items)
    };
    macro_rules! take {
        ($n:expr) => {{
            let n = $n;
            if i + n > b.len() {
                return Err("pickle truncated".into());
            }
            let s = &b[i..i + n];
            i += n;
            s
        }};
    }
    fn line(b: &[u8], i: &mut usize) -> String {
        let e = b[*i..].iter().position(|&c| c == b'\n').map_or(b.len(), |p| *i + p);
        let s = String::from_utf8_lossy(&b[*i..e]).into_owned();
        *i = (e + 1).min(b.len());
        s
    }
    fn setitems(d: &V, kv: Vec<V>) {
        if let V::Dict(d) | V::Obj(d) = d {
            let mut d = d.borrow_mut();
            for p in kv.chunks(2) {
                if p.len() == 2 {
                    d.push((p[0].clone(), p[1].clone()));
                }
            }
        }
    }
    fn appends(l: &V, items: Vec<V>) {
        if let V::List(l) = l {
            l.borrow_mut().extend(items);
        }
    }
    loop {
        let op = *b.get(i).ok_or("pickle ended without STOP")?;
        i += 1;
        match op {
            0x80 => i += 1,                // PROTO
            0x95 => i += 8,                // FRAME
            b'.' => return pop(&mut st),   // STOP
            b'(' => st.push(V::Mark),      // MARK
            b'}' => st.push(V::Dict(Rc::new(RefCell::new(vec![])))),
            b']' => st.push(V::List(Rc::new(RefCell::new(vec![])))),
            0x8f => st.push(V::List(Rc::new(RefCell::new(vec![])))), // EMPTY_SET
            b')' => st.push(V::Tuple(vec![])),
            b't' => {
                let t = pop_mark(&mut st)?;
                st.push(V::Tuple(t));
            }
            0x85 => {
                let a = pop(&mut st)?;
                st.push(V::Tuple(vec![a]));
            }
            0x86 => {
                let b2 = pop(&mut st)?;
                let a = pop(&mut st)?;
                st.push(V::Tuple(vec![a, b2]));
            }
            0x87 => {
                let c = pop(&mut st)?;
                let b2 = pop(&mut st)?;
                let a = pop(&mut st)?;
                st.push(V::Tuple(vec![a, b2, c]));
            }
            b'q' => {
                let k = take!(1)[0] as u64;
                memo.insert(k, st.last().cloned().ok_or("memo of empty stack")?);
            }
            b'r' => {
                let k = u32le(take!(4), 0) as u64;
                memo.insert(k, st.last().cloned().ok_or("memo of empty stack")?);
            }
            0x94 => {
                let k = memo.len() as u64;
                memo.insert(k, st.last().cloned().ok_or("memo of empty stack")?);
            }
            b'h' => {
                let k = take!(1)[0] as u64;
                st.push(memo.get(&k).cloned().ok_or("bad memo get")?);
            }
            b'j' => {
                let k = u32le(take!(4), 0) as u64;
                st.push(memo.get(&k).cloned().ok_or("bad memo get")?);
            }
            b'J' => st.push(V::Int(i32::from_le_bytes(take!(4).try_into().unwrap()) as i64)),
            b'K' => st.push(V::Int(take!(1)[0] as i64)),
            b'M' => st.push(V::Int(u16le(take!(2), 0) as i64)),
            0x8a => {
                // LONG1: n 바이트 2 의 보수 작은 끝
                let n = take!(1)[0] as usize;
                let d = take!(n);
                let mut v: i64 = 0;
                for (k, &x) in d.iter().enumerate().take(8) {
                    v |= (x as i64) << (8 * k);
                }
                if n > 0 && n < 8 && d[n - 1] & 0x80 != 0 {
                    v -= 1i64 << (8 * n);
                }
                st.push(V::Int(v));
            }
            b'G' => {
                take!(8);
                st.push(V::Float);
            }
            b'N' => st.push(V::None),
            0x88 => st.push(V::Bool),
            0x89 => st.push(V::Bool),
            b'X' => {
                let n = u32le(take!(4), 0) as usize;
                st.push(V::Str(String::from_utf8_lossy(take!(n)).into_owned()));
            }
            0x8c => {
                let n = take!(1)[0] as usize;
                st.push(V::Str(String::from_utf8_lossy(take!(n)).into_owned()));
            }
            0x8d => {
                let n = u64le(take!(8), 0) as usize;
                st.push(V::Str(String::from_utf8_lossy(take!(n)).into_owned()));
            }
            b'U' => {
                let n = take!(1)[0] as usize;
                take!(n);
                st.push(V::Bytes);
            }
            b'T' => {
                let n = u32le(take!(4), 0) as usize;
                take!(n);
                st.push(V::Bytes);
            }
            b'C' => {
                let n = take!(1)[0] as usize;
                take!(n);
                st.push(V::Bytes);
            }
            b'B' => {
                let n = u32le(take!(4), 0) as usize;
                take!(n);
                st.push(V::Bytes);
            }
            b'I' => {
                let s = line(b, &mut i);
                st.push(match s.as_str() {
                    "00" => V::Bool,
                    "01" => V::Bool,
                    _ => V::Int(s.parse().map_err(|_| format!("bad INT {s}"))?),
                });
            }
            b'L' => {
                let s = line(b, &mut i);
                st.push(V::Int(s.trim_end_matches('L').parse().map_err(|_| format!("bad LONG {s}"))?));
            }
            b'F' => {
                let s = line(b, &mut i);
                s.parse::<f64>().map_err(|_| format!("bad FLOAT {s}"))?;
                st.push(V::Float);
            }
            b'S' | b'V' => {
                let s = line(b, &mut i);
                st.push(V::Str(s.trim_matches(['\'', '"']).to_string()));
            }
            b'c' => {
                let m = line(b, &mut i);
                let n = line(b, &mut i);
                st.push(V::Global(m, n));
            }
            0x93 => {
                let n = pop(&mut st)?;
                let m = pop(&mut st)?;
                let (V::Str(m), V::Str(n)) = (m, n) else { return Err("STACK_GLOBAL needs two strings".into()) };
                st.push(V::Global(m, n));
            }
            b'R' => {
                let a = pop(&mut st)?;
                let f = pop(&mut st)?;
                st.push(reduce(f, a)?);
            }
            0x81 => {
                // NEWOBJ: cls.__new__(cls, *args)
                let a = pop(&mut st)?;
                let c = pop(&mut st)?;
                st.push(reduce(c, a)?);
            }
            0x92 => {
                // NEWOBJ_EX
                let _kw = pop(&mut st)?;
                let a = pop(&mut st)?;
                let c = pop(&mut st)?;
                st.push(reduce(c, a)?);
            }
            b'b' => {
                // BUILD: 객체면 상태 사전(또는 (사전, 슬롯 사전))을 속성으로, 그 밖은 버림
                let state = pop(&mut st)?;
                if let Some(V::Obj(o)) = st.last() {
                    let d = match state {
                        V::Tuple(t) => t.into_iter().next(),
                        x => Some(x),
                    };
                    if let Some(V::Dict(d)) = d {
                        o.borrow_mut().extend(d.borrow().iter().cloned());
                    }
                }
            }
            b's' => {
                let v = pop(&mut st)?;
                let k = pop(&mut st)?;
                setitems(st.last().ok_or("SETITEM on empty stack")?, vec![k, v]);
            }
            b'u' => {
                let kv = pop_mark(&mut st)?;
                setitems(st.last().ok_or("SETITEMS on empty stack")?, kv);
            }
            b'a' => {
                let v = pop(&mut st)?;
                appends(st.last().ok_or("APPEND on empty stack")?, vec![v]);
            }
            b'e' | 0x90 => {
                let items = pop_mark(&mut st)?;
                appends(st.last().ok_or("APPENDS on empty stack")?, items);
            }
            0x91 => {
                let items = pop_mark(&mut st)?;
                st.push(V::List(Rc::new(RefCell::new(items))));
            }
            b'Q' => {
                // BINPERSID: ('storage', 저장소 클래스, 키, 장치, 원소 수)
                let pid = pop(&mut st)?;
                let V::Tuple(t) = pid else { return Err("persistent id is not a tuple".into()) };
                let cls = match t.get(1) {
                    Some(V::Global(_, n)) => n.clone(),
                    _ => String::new(),
                };
                let key = match t.get(2) {
                    Some(V::Str(k)) => k.clone(),
                    _ => return Err("storage key missing".into()),
                };
                let dtype = storage_dtype(&cls).ok_or(format!("storage type {cls} not supported"))?;
                st.push(V::Storage(key, dtype.into()));
            }
            b'0' => {
                pop(&mut st)?;
            }
            b'1' => {
                pop_mark(&mut st)?;
            }
            b'2' => {
                let v = st.last().cloned().ok_or("DUP on empty stack")?;
                st.push(v);
            }
            _ => return Err(format!("pickle opcode 0x{op:02x} at {} not supported", i - 1)),
        }
    }
}

/// 값 나무를 펴서 (점으로 이은 이름, 텐서)들로. 사전 키가 글인 곳만 따라간다
fn flatten(v: &V, prefix: &str, out: &mut Vec<(String, TRef)>) {
    match v {
        V::Tensor(t) => out.push((prefix.to_string(), t.clone())),
        V::Dict(d) | V::Obj(d) => {
            let obj = matches!(v, V::Obj(_));
            for (k, x) in d.borrow().iter() {
                let k = match k {
                    V::Str(s) => s.clone(),
                    V::Int(i) => i.to_string(),
                    _ => continue,
                };
                // nn.Module 의 속성 사전: _modules · _parameters · _buffers 는 이름에 넣지 않고 그 안으로
                let p = if obj && matches!(k.as_str(), "_modules" | "_parameters" | "_buffers") {
                    prefix.to_string()
                } else if prefix.is_empty() {
                    k
                } else {
                    format!("{prefix}.{k}")
                };
                flatten(x, &p, out);
            }
        }
        V::List(l) => {
            for (i, x) in l.borrow().iter().enumerate() {
                flatten(x, &if prefix.is_empty() { i.to_string() } else { format!("{prefix}.{i}") }, out);
            }
        }
        V::Tuple(t) => {
            for (i, x) in t.iter().enumerate() {
                flatten(x, &if prefix.is_empty() { i.to_string() } else { format!("{prefix}.{i}") }, out);
            }
        }
        _ => {}
    }
}

/// 열어 둔 체크포인트: 펼친 텐서 목록과 저장소 자리
pub struct Ckpt<'a> {
    src: &'a Src<'a>,
    dir: HashMap<String, ZipEntry>,
    root: String,
    len: u64,
    pub tensors: Vec<(String, TRef)>,
}

impl<'a> Ckpt<'a> {
    pub fn open(src: &'a Src<'a>) -> Result<Ckpt<'a>, String> {
        let dir = zip_dir(src)?;
        let len = src.len()?;
        let pkl = dir.keys().find(|k| k.ends_with("/data.pkl") || *k == "data.pkl").cloned().ok_or(format!("{}: no data.pkl (not a torch.save zip checkpoint)", src.name()))?;
        let root = pkl.trim_end_matches("data.pkl").to_string();
        let e = &dir[&pkl];
        if e.method != 0 {
            return Err("compressed data.pkl not supported".into());
        }
        let off = data_off(src, e)?;
        let v = unpickle(&src.read_at(off, e.csize)?)?;
        let mut tensors = vec![];
        flatten(&v, "", &mut tensors);
        Ok(Ckpt { src, dir, root, len, tensors })
    }

    /// 고른 텐서들(새 이름, 텐서 자리)의 바이트를 읽어 safetensors 텐서로. 보폭이 이어진(contiguous) 텐서만.
    /// 항목마다 지역 머리 + 자료를 한 구간으로 읽는다(지역 머리의 덧붙임 길이는 읽어 봐야 알아서 1 KB 여유를 둠)
    pub fn read(&self, pick: &[(String, TRef)]) -> Result<Vec<super::st::Tensor>, String> {
        const SLACK: u64 = 1024;
        let mut ranges = vec![];
        for (name, t) in pick {
            let ename = format!("{}data/{}", self.root, t.key);
            let e = self.dir.get(&ename).ok_or(format!("{name}: storage {} missing", t.key))?;
            if e.method != 0 {
                return Err(format!("{name}: compressed storage not supported"));
            }
            let mut want_stride = vec![0usize; t.shape.len()];
            let mut s = 1usize;
            for k in (0..t.shape.len()).rev() {
                want_stride[k] = s;
                s *= t.shape[k];
            }
            if t.shape.iter().zip(&t.stride).zip(&want_stride).any(|((&n, a), b)| n > 1 && a != b) {
                return Err(format!("{name}: non-contiguous tensor (stride {:?}) not supported", t.stride));
            }
            let es = super::st::dtype_size(&t.dtype) as u64;
            let n = t.shape.iter().product::<usize>() as u64 * es;
            ranges.push((e.local, (30 + ename.len() as u64 + SLACK + t.start * es + n).min(self.len - e.local)));
        }
        let bufs = self.src.read_many(&ranges)?;
        let mut out = vec![];
        for ((name, t), b) in pick.iter().zip(bufs) {
            if u32le(&b, 0) != 0x04034b50 {
                return Err(format!("{name}: bad zip local header"));
            }
            let es = super::st::dtype_size(&t.dtype) as u64;
            let n = t.shape.iter().product::<usize>() as u64 * es;
            let a = (30 + u16le(&b, 26) as u64 + u16le(&b, 28) as u64 + t.start * es) as usize;
            let d = b.get(a..a + n as usize).ok_or(format!("{name}: zip local header extra field longer than expected"))?;
            out.push(super::st::Tensor { name: name.clone(), dtype: t.dtype.clone(), shape: t.shape.clone(), data: d.to_vec() });
        }
        Ok(out)
    }
}
