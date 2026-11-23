//! SAM 3 키 사진 분할을 장면 고리 밖에서: 가장 새 키 사진 하나만 기다림(밀리면 덮어씀), 일꾼이 같은 디코드 경로(image 크레이트)로 풀어
//! 분할하고, 결과는 그 키 사진의 자세 · 시각과 함께 돌려줌(물체 단계는 그 장면 기준으로 돎).
use std::sync::{Arc, Condvar, Mutex};
use vision::seg::Det;

#[derive(Clone)]
pub struct Key {
    pub jpg: Arc<Vec<u8>>,
    pub state: [f64; 6],
    pub t: f64,
    pub moving: bool,
    pub path: Option<std::path::PathBuf>,
}
pub struct Res {
    pub key: Key,
    pub dets: Vec<(Det, usize)>,
    /// 그때 쓴 프롬프트(dets 의 번호가 가리킴)
    pub prompts: Vec<String>,
    pub ms: f64,
}

pub struct Worker {
    slot: Arc<(Mutex<Option<Key>>, Condvar)>,
    out: Arc<Mutex<Vec<Res>>>,
    busy: Arc<std::sync::atomic::AtomicBool>,
    pub last_submit: f64,
    pub done: u64,
    pub last_ms: f64,
}

impl Worker {
    /// 모델은 프로세스에 한 벌(서버 여럿이 함께), 일꾼은 서버마다
    pub fn start(sam: Arc<Mutex<vision::sam3::Sam3>>) -> Worker {
        let slot: Arc<(Mutex<Option<Key>>, Condvar)> = Arc::new((Mutex::new(None), Condvar::new()));
        let out = Arc::new(Mutex::new(vec![]));
        let busy = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let (s2, o2, b2) = (slot.clone(), out.clone(), busy.clone());
        std::thread::Builder::new()
            .name("sam3".into())
            .spawn(move || loop {
                let key = {
                    let (m, cv) = &*s2;
                    let mut g = m.lock().unwrap();
                    while g.is_none() {
                        g = cv.wait(g).unwrap();
                    }
                    b2.store(true, std::sync::atomic::Ordering::SeqCst);
                    g.take().unwrap()
                };
                let t0 = std::time::Instant::now();
                let mut sam = sam.lock().unwrap();
                let dets = match crate::pipe::decode(&key.jpg) {
                    Ok((rgb, w, h)) => sam.run(&rgb, w, h).unwrap_or_else(|e| {
                        eprintln!("sam3: {e}");
                        vec![]
                    }),
                    Err(_) => vec![],
                };
                let ms = t0.elapsed().as_secs_f64() * 1e3;
                if std::env::var_os("PAM_SEG_DEBUG").is_some() {
                    let names: Vec<String> = dets.iter().map(|d| format!("{}:{:.2}", sam.prompts[d.1], d.0.score)).collect();
                    eprintln!("sam3 {:.0} ms {} {:?}", ms, dets.len(), names);
                    if let (Ok(dir), Ok((rgb, w, h))) = (std::env::var("PAM_SEG_DEBUG"), crate::pipe::decode(&key.jpg)) {
                        // 겹침 그림: 프롬프트마다 색, 상자 테두리
                        let mut im = rgb.clone();
                        let pal = [[255, 0, 0], [0, 255, 0], [0, 0, 255], [255, 255, 0], [255, 0, 255], [0, 255, 255], [255, 128, 0], [128, 0, 255], [255, 255, 255]];
                        for (d, p) in &dets {
                            let c = pal[*p % pal.len()];
                            for y in d.y0..d.y1 {
                                for x in d.x0..d.x1 {
                                    let edge = y == d.y0 || y + 1 == d.y1 || x == d.x0 || x + 1 == d.x1;
                                    if d.at(x, y) || edge {
                                        let o = (y * w + x) * 3;
                                        for k in 0..3 {
                                            im[o + k] = if edge { c[k] as u8 } else { ((im[o + k] as u16 + c[k]) / 2) as u8 };
                                        }
                                    }
                                }
                            }
                        }
                        if let Some(j) = crate::pipe::encode_jpg(&im, w, h, [0, 0, w, h]) {
                            let _ = std::fs::write(format!("{dir}/k{:.2}.jpg", key.t), j);
                        }
                    }
                }
                let prompts = sam.prompts.clone();
                drop(sam);
                o2.lock().unwrap().push(Res { key, dets, prompts, ms });
                b2.store(false, std::sync::atomic::Ordering::SeqCst);
            })
            .unwrap();
        Worker { slot, out, busy, last_submit: -1e9, done: 0, last_ms: 0.0 }
    }
    pub fn busy(&self) -> bool {
        let g = self.slot.0.lock().unwrap();
        g.is_some() || self.busy.load(std::sync::atomic::Ordering::SeqCst)
    }
    /// 키 사진을 넘김(기다리는 것이 있으면 덮어씀)
    pub fn submit(&mut self, k: Key) {
        self.last_submit = k.t;
        let (m, cv) = &*self.slot;
        *m.lock().unwrap() = Some(k);
        cv.notify_one();
    }
    /// 넘긴 키 사진의 결과를 기다림(재생 검증 · 도구)
    pub fn wait(&mut self) -> Option<Res> {
        loop {
            let v = self.drain();
            if let Some(r) = v.into_iter().last() {
                return Some(r);
            }
            if !self.busy() {
                let v = self.drain();
                return v.into_iter().last();
            }
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
    }
    pub fn drain(&mut self) -> Vec<Res> {
        let v: Vec<Res> = std::mem::take(&mut *self.out.lock().unwrap());
        self.done += v.len() as u64;
        if let Some(r) = v.last() {
            self.last_ms = r.ms;
        }
        v
    }
}
