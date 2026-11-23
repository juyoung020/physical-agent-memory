//! 물체 사진 벡터(PE-Core) · 개체 특징(DINOv3)을 장면 고리 밖에서 비동기로: 새 물체이거나 사진이 더 좋아졌을 때(크기 · 가운데 점수
//! 1.25 배 이상)만, 물체마다 3 초에 한 번까지. 요청이 밀리면 버린다(장면 처리를 막지 않음).

use std::collections::HashMap;
use std::sync::mpsc::{Receiver, SyncSender, TrySendError, sync_channel};

pub struct Req {
    pub id: u32,
    pub quality: f64,
    pub im: (Vec<u8>, usize, usize),
}
pub struct Res {
    pub id: u32,
    pub pe: Vec<f32>,
    pub dino: Vec<f32>,
    pub name: Option<(String, f32)>,
    pub ms: f64,
}

pub struct Worker {
    tx: SyncSender<Req>,
    rx: Receiver<Res>,
    /// 물체마다 (마지막 요청 시각, 그때 사진 점수, 결과 기다리는 중)
    state: HashMap<u32, (f64, f64, bool)>,
    pub sent: u64,
    pub dropped: u64,
    pub done: u64,
    pub last_ms: f64,
}

impl Worker {
    /// 모델은 프로세스에 한 벌(서버 여럿이 함께 잠가 씀), 일꾼 · 대기열은 서버마다
    pub fn start(
        emb: std::sync::Arc<std::sync::Mutex<vision::embed::Embed>>, dino: Option<std::sync::Arc<std::sync::Mutex<vision::dino::Dino>>>,
        vocab: std::sync::Arc<vision::text::Vocab>,
    ) -> Worker {
        let (tx, rx_req) = sync_channel::<Req>(16);
        let (tx_res, rx) = sync_channel::<Res>(64);
        std::thread::Builder::new()
            .name("embed".into())
            .spawn(move || {
                while let Ok(first) = rx_req.recv() {
                    // 쌓인 요청을 8 개까지 한 묶음으로
                    let mut batch = vec![first];
                    while batch.len() < 8 {
                        match rx_req.try_recv() {
                            Ok(r) => batch.push(r),
                            Err(_) => break,
                        }
                    }
                    let t0 = std::time::Instant::now();
                    let ims: Vec<(Vec<u8>, usize, usize)> = batch.iter().map(|r| r.im.clone()).collect();
                    let pe = emb.lock().unwrap().run_images(&ims).unwrap_or_default();
                    let dn = dino.as_ref().map(|d| d.lock().unwrap().run_images(&ims).unwrap_or_default()).unwrap_or_default();
                    let ms = t0.elapsed().as_secs_f64() * 1e3;
                    for (k, r) in batch.iter().enumerate() {
                        let p = pe.get(k).cloned().unwrap_or_default();
                        let name = if p.is_empty() { None } else { vocab.look_name(&p) };
                        let _ = tx_res.try_send(Res { id: r.id, pe: p, dino: dn.get(k).cloned().unwrap_or_default(), name, ms });
                    }
                }
            })
            .unwrap();
        Worker { tx, rx, state: HashMap::new(), sent: 0, dropped: 0, done: 0, last_ms: 0.0 }
    }
    /// 이 물체의 사진을 새로 계산할지(새 물체 · 더 좋은 사진 · 3 초 지남, 기다리는 중이 아님)
    pub fn wants(&self, id: u32, has_emb: bool, quality: f64, t: f64) -> bool {
        match self.state.get(&id) {
            None => true,
            Some(&(t0, q0, pending)) => !pending && (!has_emb || (quality > q0 * 1.25 && t - t0 > 3.0)),
        }
    }
    pub fn submit(&mut self, r: Req, t: f64) {
        let (id, q) = (r.id, r.quality);
        match self.tx.try_send(r) {
            Ok(()) => {
                self.sent += 1;
                self.state.insert(id, (t, q, true));
            }
            Err(TrySendError::Full(_)) | Err(TrySendError::Disconnected(_)) => self.dropped += 1,
        }
    }
    /// 끝난 결과들(장면마다 부름)
    pub fn drain(&mut self) -> Vec<Res> {
        let mut v = vec![];
        while let Ok(r) = self.rx.try_recv() {
            if let Some(s) = self.state.get_mut(&r.id) {
                s.2 = false;
            }
            self.done += 1;
            self.last_ms = r.ms;
            v.push(r);
        }
        v
    }
}
