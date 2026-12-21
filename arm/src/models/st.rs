//! safetensors 머리 읽기(파일 · 주소의 앞부분만)와 쓰기.
//! 쓰기 형식은 Hugging Face `safetensors` 의 save_file 과 같다: 텐서를 이름 순으로, 머리 JSON 은 공백 없이 같은 순서, 8 바이트 맞춤 공백 채움.
use super::net::Src;

/// 텐서 하나: 이름, 자료형(F16 · F32 …), 모양, 바이트
pub struct Tensor {
    pub name: String,
    pub dtype: String,
    pub shape: Vec<usize>,
    pub data: Vec<u8>,
}

/// 머리의 텐서 자리: 이름, 자료형, 모양, 파일 안 절대 바이트 위치, 길이
pub struct Entry {
    pub name: String,
    pub dtype: String,
    pub shape: Vec<usize>,
    pub off: u64,
    pub len: u64,
}

/// 원본의 safetensors 머리(앞 8 바이트 + JSON)만 읽는다
pub fn header(src: &Src) -> Result<Vec<Entry>, String> {
    let n = u64::from_le_bytes(src.read_at(0, 8)?.try_into().unwrap());
    if n > 100 << 20 {
        return Err(format!("{}: not a safetensors file", src.name()));
    }
    let j: serde_json::Value = serde_json::from_slice(&src.read_at(8, n)?).map_err(|e| format!("{}: {e}", src.name()))?;
    let m = j.as_object().ok_or("safetensors header is not an object")?;
    let mut out = vec![];
    for (k, v) in m {
        if k == "__metadata__" {
            continue;
        }
        let dtype = v["dtype"].as_str().unwrap_or("").to_string();
        let shape = v["shape"].as_array().map(|a| a.iter().filter_map(|x| x.as_u64()).map(|x| x as usize).collect()).unwrap_or_default();
        let o = v["data_offsets"].as_array().ok_or(format!("{k}: no data_offsets"))?;
        let (a, b) = (o[0].as_u64().unwrap_or(0), o[1].as_u64().unwrap_or(0));
        out.push(Entry { name: k.clone(), dtype, shape, off: 8 + n + a, len: b - a });
    }
    Ok(out)
}

pub fn dtype_size(d: &str) -> usize {
    match d {
        "F64" | "I64" | "U64" => 8,
        "F32" | "I32" | "U32" => 4,
        "F16" | "BF16" | "I16" | "U16" => 2,
        _ => 1,
    }
}

/// 자료형 바꾸기(F32 ↔ F16, 가장 가까운 짝수 반올림: torch 의 `.half()` · `.float()` 와 같음)
pub fn cast(t: &mut Tensor, to: &str) -> Result<(), String> {
    if t.dtype == to {
        return Ok(());
    }
    t.data = match (t.dtype.as_str(), to) {
        ("F32", "F16") => t.data.chunks_exact(4).flat_map(|c| half::f16::from_f32(f32::from_le_bytes(c.try_into().unwrap())).to_le_bytes()).collect(),
        ("F16", "F32") => t.data.chunks_exact(2).flat_map(|c| half::f16::from_le_bytes([c[0], c[1]]).to_f32().to_le_bytes()).collect(),
        (a, b) => return Err(format!("{}: cast {a} → {b} not supported", t.name)),
    };
    t.dtype = to.into();
    Ok(())
}

/// 텐서들을 safetensors 파일로(임시 파일에 쓰고 옮김). meta = 머리의 `__metadata__`(글 → 글)
pub fn write(path: &std::path::Path, mut ts: Vec<Tensor>, meta: &[(&str, &str)]) -> Result<(), String> {
    ts.sort_by(|a, b| a.name.cmp(&b.name));
    let mut h = String::from("{");
    if !meta.is_empty() {
        let kv: Vec<String> = meta.iter().map(|(k, v)| format!("{}:{}", serde_json::to_string(k).unwrap(), serde_json::to_string(v).unwrap())).collect();
        h += &format!("\"__metadata__\":{{{}}}", kv.join(","));
        if !ts.is_empty() {
            h.push(',');
        }
    }
    let mut off = 0usize;
    for (i, t) in ts.iter().enumerate() {
        let n: usize = t.shape.iter().product::<usize>() * dtype_size(&t.dtype);
        if n != t.data.len() {
            return Err(format!("{}: shape {:?} {} needs {n} bytes, have {}", t.name, t.shape, t.dtype, t.data.len()));
        }
        if i > 0 {
            h.push(',');
        }
        let shape: Vec<String> = t.shape.iter().map(|s| s.to_string()).collect();
        h += &format!("{}:{{\"dtype\":\"{}\",\"shape\":[{}],\"data_offsets\":[{},{}]}}", serde_json::to_string(&t.name).unwrap(), t.dtype, shape.join(","), off, off + n);
        off += n;
    }
    h.push('}');
    while h.len() % 8 != 0 {
        h.push(' ');
    }
    let mut out = Vec::with_capacity(8 + h.len() + off);
    out.extend_from_slice(&(h.len() as u64).to_le_bytes());
    out.extend_from_slice(h.as_bytes());
    for t in &ts {
        out.extend_from_slice(&t.data);
    }
    if let Some(d) = path.parent() {
        std::fs::create_dir_all(d).map_err(|e| format!("{}: {e}", d.display()))?;
    }
    let tmp = std::path::PathBuf::from(format!("{}.part", path.display()));
    std::fs::write(&tmp, &out).map_err(|e| format!("{}: {e}", tmp.display()))?;
    std::fs::rename(&tmp, path).map_err(|e| format!("{}: {e}", path.display()))
}
