//! 루프 · 재위치용 신경망(MegaLoc · XFeat) 실행기 하나: ONNX Runtime(.onnx). 출력은 모든 텐서를 이어 붙인 f32 버퍼 하나 + 이름별 (시작, 길이).
//!
//! 입력: MegaLoc 은 f32 조각(patches), XFeat 은 f32 정규화 회색 또는 u8 판의 u8 회색(모델이 u8 을 받는지 [`Net::wants_u8`]).

/// 올린 추론 하나(결과는 올릴 때 준 버퍼에 바로 쓰임)
pub enum Ticket {
    /// ONNX: 올릴 때 이미 끝남
    Done,
}

enum Kind {
    #[cfg(feature = "onnx")]
    Onnx { sess: ort::session::Session, input: String, shape: Vec<i64>, u8_in: bool },
    /// 실행기 없는 빌드(시험 · 후처리만)
    #[cfg(not(feature = "onnx"))]
    #[allow(dead_code)]
    None,
}

pub struct Net {
    kind: Kind,
    /// 이름, f32 시작, 길이
    outs: Vec<(String, usize, usize)>,
    total: usize,
}

impl Net {
    /// ONNX Runtime 으로 엶(스레드 threads)
    pub fn open(path: &str, threads: usize) -> Result<Net, String> {
        let _ = threads;
        #[cfg(feature = "onnx")]
        {
            use ort::value::ValueType;
            let sess = ort::session::Session::builder(common::ort::env())
                .map_err(|e| format!("{path}: {e}"))?
                .with_intra_threads(threads.max(1))
                .map_err(|e| format!("{path}: {e}"))?
                .commit_from_file(path)
                .map_err(|e| format!("{path}: {e}"))?;
            let inp = &sess.inputs()[0];
            let (shape, u8_in) = match inp.dtype() {
                ValueType::Tensor { ty, shape, .. } => (shape.iter().copied().collect::<Vec<i64>>(), matches!(ty, ort::value::TensorElementType::Uint8)),
                _ => return Err(format!("{path}: 입력이 텐서가 아님")),
            };
            let mut outs = Vec::new();
            let mut off = 0usize;
            for o in sess.outputs() {
                let n = match o.dtype() {
                    ValueType::Tensor { shape, .. } => shape.iter().map(|&d| d.max(1) as usize).product::<usize>(),
                    _ => 0,
                };
                outs.push((o.name().to_string(), off, n));
                off += n;
            }
            let input = inp.name().to_string();
            return Ok(Net { kind: Kind::Onnx { sess, input, shape, u8_in }, outs, total: off });
        }
        #[allow(unreachable_code)]
        Err(format!("{path}: 이 빌드에는 실행기가 없다(--features onnx)"))
    }

    /// 입력을 u8 로 받는 모델인가(XFeat u8 판)
    pub fn wants_u8(&self) -> bool {
        match &self.kind {
            #[cfg(feature = "onnx")]
            Kind::Onnx { u8_in, .. } => *u8_in,
            #[cfg(not(feature = "onnx"))]
            Kind::None => false,
        }
    }

    pub fn has(&self, name: &str) -> bool {
        self.outs.iter().any(|o| o.0 == name)
    }
    /// 출력 이름 → (f32 시작, 길이)
    pub fn span(&self, name: &str) -> (usize, usize) {
        let o = self.outs.iter().find(|o| o.0 == name).unwrap_or_else(|| panic!("모델 출력 {name} 없음: {:?}", self.outs));
        (o.1, o.2)
    }
    pub fn out<'a>(&self, buf: &'a [f32], name: &str) -> &'a [f32] {
        let (s, n) = self.span(name);
        &buf[s..s + n]
    }
    pub fn out_len(&self) -> usize {
        self.total
    }

    /// 입력(바이트: f32 면 f32 의 바이트, u8 이면 그대로) 하나를 올림. 결과는 out(모든 출력 이어 붙임)에 바로 쓰인다
    #[cfg_attr(not(feature = "onnx"), allow(unused_variables))]
    pub fn submit(&mut self, input: &[u8], out: &mut Vec<f32>) -> Ticket {
        match &mut self.kind {
            #[cfg(feature = "onnx")]
            Kind::Onnx { sess, input: name, shape, u8_in } => {
                let shape: Vec<usize> = shape.iter().map(|&d| d.max(1) as usize).collect();
                let outs = if *u8_in {
                    let v = ort::value::TensorRef::from_array_view((shape, input)).expect("입력");
                    sess.run(ort::inputs![name.as_str() => v]).expect("onnx run")
                } else {
                    // SAFETY: f32 입력은 부르는 쪽이 f32 슬라이스의 바이트로 넘긴다(정렬 4)
                    let f = unsafe { std::slice::from_raw_parts(input.as_ptr() as *const f32, input.len() / 4) };
                    let v = ort::value::TensorRef::from_array_view((shape, f)).expect("입력");
                    sess.run(ort::inputs![name.as_str() => v]).expect("onnx run")
                };
                out.resize(self.total, 0.0);
                for (n, s, len) in &self.outs {
                    let (_, d) = outs[n.as_str()].try_extract_tensor::<f32>().expect("출력");
                    out[*s..*s + len].copy_from_slice(&d[..*len]);
                }
                Ticket::Done
            }
            #[cfg(not(feature = "onnx"))]
            Kind::None => panic!("실행기 없음"),
        }
    }

    /// 올린 추론이 끝날 때까지 기다림(결과는 submit 에 준 버퍼에 이미 있음)
    pub fn wait(&mut self, t: Ticket) {
        match (&mut self.kind, t) {
            (_, Ticket::Done) => {}
        }
    }

    /// 올리고 바로 받기
    pub fn run(&mut self, input: &[u8], out: &mut Vec<f32>) {
        let t = self.submit(input, out);
        self.wait(t);
    }
}

/// f32 조각을 바이트로(ONNX 입력)
pub fn f32_bytes(v: &[f32]) -> &[u8] {
    // SAFETY: f32 는 4 바이트, 정렬은 u8 이 더 느슨함
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) }
}
