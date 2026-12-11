//! ONNX 파일에서 fp32 initializer(가중치)만 읽는 작은 protobuf 읽개. 그래프는 이름 붙이기에만 본다.
//!
//! 읽는 필드: ModelProto.graph(7) → GraphProto.node(1) · initializer(5) → NodeProto.input(1) · name(3) · op_type(4),
//! TensorProto.dims(1) · data_type(2) · float_data(4) · name(8) · raw_data(9).
use std::collections::HashMap;

pub struct Tensor<'a> {
    pub dims: Vec<i64>,
    /// 리틀 엔디언 f32 바이트(raw_data) 또는 float_data 를 푼 값
    pub raw: &'a [u8],
    pub floats: Vec<f32>,
}

impl Tensor<'_> {
    pub fn to_f32(&self) -> Vec<f32> {
        if !self.floats.is_empty() {
            return self.floats.clone();
        }
        self.raw.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect()
    }
}

pub struct Node {
    pub name: String,
    pub op: String,
    pub inputs: Vec<String>,
}

pub struct Model<'a> {
    pub nodes: Vec<Node>,
    pub inits: HashMap<String, Tensor<'a>>,
}

struct Rd<'a> {
    b: &'a [u8],
    i: usize,
}

impl<'a> Rd<'a> {
    fn varint(&mut self) -> Result<u64, String> {
        let mut v = 0u64;
        for s in (0..64).step_by(7) {
            let c = *self.b.get(self.i).ok_or("ONNX: 잘린 varint")?;
            self.i += 1;
            v |= u64::from(c & 0x7f) << s;
            if c & 0x80 == 0 {
                return Ok(v);
            }
        }
        Err("ONNX: varint 너무 김".into())
    }
    /// (필드 번호, 선 형식, 길이 있는 값이면 그 조각)
    fn field(&mut self) -> Result<Option<(u32, u8, &'a [u8], u64)>, String> {
        if self.i >= self.b.len() {
            return Ok(None);
        }
        let k = self.varint()?;
        let (f, wt) = ((k >> 3) as u32, (k & 7) as u8);
        match wt {
            0 => Ok(Some((f, wt, &[], self.varint()?))),
            1 => {
                self.i += 8;
                Ok(Some((f, wt, &[], 0)))
            }
            2 => {
                let n = self.varint()? as usize;
                let s = self.b.get(self.i..self.i + n).ok_or("ONNX: 잘린 필드")?;
                self.i += n;
                Ok(Some((f, wt, s, 0)))
            }
            5 => {
                let s = self.b.get(self.i..self.i + 4).ok_or("ONNX: 잘린 필드")?;
                self.i += 4;
                Ok(Some((f, wt, s, 0)))
            }
            _ => Err(format!("ONNX: 모르는 선 형식 {wt}")),
        }
    }
}

fn s(b: &[u8]) -> String {
    String::from_utf8_lossy(b).into_owned()
}

fn tensor(b: &[u8]) -> Result<Option<(String, Tensor<'_>)>, String> {
    let mut r = Rd { b, i: 0 };
    let (mut name, mut dims, mut dt, mut raw, mut floats) = (String::new(), vec![], 0u64, &b[..0], vec![]);
    while let Some((f, wt, v, n)) = r.field()? {
        match (f, wt) {
            (1, 0) => dims.push(n as i64),
            (1, 2) => {
                let mut p = Rd { b: v, i: 0 };
                while p.i < v.len() {
                    dims.push(p.varint()? as i64);
                }
            }
            (2, 0) => dt = n,
            (4, 2) => floats.extend(v.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))),
            (4, 5) => floats.push(f32::from_le_bytes([v[0], v[1], v[2], v[3]])),
            (8, 2) => name = s(v),
            (9, 2) => raw = v,
            _ => {}
        }
    }
    Ok((dt == 1).then_some((name, Tensor { dims, raw, floats })))
}

fn node(b: &[u8]) -> Result<Node, String> {
    let mut r = Rd { b, i: 0 };
    let mut n = Node { name: String::new(), op: String::new(), inputs: vec![] };
    while let Some((f, wt, v, _)) = r.field()? {
        match (f, wt) {
            (1, 2) => n.inputs.push(s(v)),
            (3, 2) => n.name = s(v),
            (4, 2) => n.op = s(v),
            _ => {}
        }
    }
    Ok(n)
}

pub fn parse(b: &[u8]) -> Result<Model<'_>, String> {
    let mut r = Rd { b, i: 0 };
    let mut g = None;
    while let Some((f, wt, v, _)) = r.field()? {
        if f == 7 && wt == 2 {
            g = Some(v);
        }
    }
    let g = g.ok_or("ONNX: 그래프 없음")?;
    let mut m = Model { nodes: vec![], inits: HashMap::new() };
    let mut r = Rd { b: g, i: 0 };
    while let Some((f, wt, v, _)) = r.field()? {
        match (f, wt) {
            (1, 2) => m.nodes.push(node(v)?),
            (5, 2) => {
                if let Some((k, t)) = tensor(v)? {
                    m.inits.insert(k, t);
                }
            }
            _ => {}
        }
    }
    Ok(m)
}
