//! 물체 모양 완성 작업 스레드(`--complete <safetensors>`, 기본 models/complete/adapointr_pcn.safetensors, `off` 로 끔).
//!
//! 물체의 점 파일을 다시 쓸 때(점이 20 % 넘게 늘었을 때) 그 물체의 관측 점 · 본 시점들을 맡기면, 이 스레드가 AdaPoinTr(pam-infer, 직접 짠
//! CUDA 커널)로 뒷면 · 가려진 면까지 채운 점을 만들어 돌려준다([`infer::complete`]: 방향 가설 채점 + 관측 점과 겹치게 ICP 정합).
//! 이미 채운 모양이 있으면 그 모양을 새 점에 다시 정합해 같은 점수로 견주고, 새 완성이 뚜렷이 나을 때만 바꾼다([`Job::prev`]).
//! 결과는 다음 기록 회차 앞에서 기억에 들어간다(`take`). 결과를 늘 같게 하는 재생(`det`)은 앞 회차에 맡긴 것이 다 끝날 때까지 기다린다.
use crate::maps::{ObjView, Shape};
use std::path::Path;

/// 완성 점 가운데 시점에서 비어 있다고 본 곳 · 책상 아래에 든 몫이 이보다 크면 버리고 관측 점만 모양으로 둔다(병합 판단용 부피는 남김).
/// 둥근 물체(머그 · 그릇)는 회전체가 먼저 견줘져 빈 곳을 덜 채우고, 모델 깊이는 장마다 1–2 cm 어긋나 맞는 모양도 빈 곳에 30–50 % 걸친다
#[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
const VIOL_MAX: f32 = 0.6;

/// 맡기는 일 하나
pub struct Job {
    pub id: u32,
    /// 관측 점(지도 좌표)
    pub pts: Vec<[f32; 3]>,
    pub views: Vec<ObjView>,
    /// 바닥(책상) 높이(지도 좌표)
    pub floor_z: f64,
    /// 지금 기억에 둔 채운 모양(있으면): 새 완성이 이보다 뚜렷이 나을 때만 바꿈([`infer::complete::Completer::complete_keep`])
    pub prev: Option<std::sync::Arc<Vec<[f32; 3]>>>,
}

#[cfg(target_arch = "x86_64")]
mod imp {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::mpsc::{Receiver, Sender, channel};
    use std::sync::{Condvar, Mutex};

    struct St {
        tx: Sender<Job>,
        det: bool,
    }

    static ST: Mutex<Option<St>> = Mutex::new(None);
    /// 맡긴 뒤 아직 결과가 안 나온 일 수 · 나온 결과
    static PENDING: AtomicUsize = AtomicUsize::new(0);
    static DONE: Mutex<Vec<(u32, Option<Shape>)>> = Mutex::new(Vec::new());
    static DONE_CV: Condvar = Condvar::new();
    /// 완성 수 · 걸린 시간 합 · 가장 긴 시간(ms)
    static STATS: Mutex<(usize, f64, f64)> = Mutex::new((0, 0.0, 0.0));

    /// 모델을 올리고 작업 스레드를 띄운다. 실패하면 알리고 끈 채로 둔다
    pub fn start(model: &Path, yaws: usize, det: bool) {
        let (otx, orx) = channel::<Result<(), String>>();
        let (tx, rx) = channel::<Job>();
        let model = model.to_path_buf();
        let mp = model.clone();
        let spawned = std::thread::Builder::new().name("shape".into()).spawn(move || {
            let mut c = match infer::complete::Completer::open(&mp, yaws.clamp(1, 8), crate::maps::SHAPE_DW, crate::maps::SHAPE_DH) {
                Ok(c) => {
                    let _ = otx.send(Ok(()));
                    c
                }
                Err(e) => {
                    let _ = otx.send(Err(e));
                    return;
                }
            };
            c.opts.yaws = yaws.clamp(1, 8);
            run(c, rx);
        });
        if let Err(e) = spawned {
            common::info!("모양 완성 끔: 스레드 실패 {e}");
            return;
        }
        match orx.recv() {
            Ok(Ok(())) => {
                common::info!("모양 완성: {} (방향 가설 {yaws} 개)", model.display());
                *ST.lock().unwrap() = Some(St { tx, det });
            }
            Ok(Err(e)) => common::info!("모양 완성 끔: {e}"),
            Err(_) => common::info!("모양 완성 끔: 작업 스레드가 끝남"),
        }
    }

    /// 작업 스레드: 쌓인 일 가운데 물체마다 가장 새 것만 돌림
    fn run(mut c: infer::complete::Completer, rx: Receiver<Job>) {
        let mut queue: Vec<Job> = vec![];
        loop {
            if queue.is_empty() {
                match rx.recv() {
                    Ok(j) => queue.push(j),
                    Err(_) => return,
                }
            }
            while let Ok(j) = rx.try_recv() {
                if let Some(p) = queue.iter().position(|q| q.id == j.id) {
                    queue[p] = j;
                    PENDING.fetch_sub(1, Ordering::SeqCst);
                } else {
                    queue.push(j);
                }
            }
            let j = queue.remove(0);
            let views: Vec<infer::complete::View> = j.views.iter().map(|v| infer::complete::View { r: v.r, c: v.c, k: v.k, depth: v.depth.clone() }).collect();
            let res = c.complete_keep(&j.pts, &views, j.floor_z as f32, j.prev.as_deref().map(|v| &v[..]));
            let mut d = DONE.lock().unwrap();
            match res {
                Ok(s) if s.viol > VIOL_MAX => {
                    {
                        let mut st = STATS.lock().unwrap();
                        st.0 += 1;
                        st.1 += s.ms;
                        st.2 = st.2.max(s.ms);
                    }
                    common::info!("모양 완성 #{} 버림: 빈 곳 {:.3}(본 빈 곳 · 책상 아래를 채움, 방향 {:.0}° · {:.1} ms) — 관측 점만 둠", j.id, s.viol, s.yaw_deg, s.ms);
                    d.push((j.id, Some(Shape::measured(j.pts.clone(), s.ms as f32))));
                }
                Ok(s) => {
                    {
                        let mut st = STATS.lock().unwrap();
                        st.0 += 1;
                        st.1 += s.ms;
                        st.2 = st.2.max(s.ms);
                    }
                    if s.kept {
                        // 새 완성이 뚜렷이 낫지 않음: 앞 모양을 새 점에 다시 정합한 것(정합이 그대로면 모양도 그대로)
                        common::info!("모양 완성 #{}: 앞 모양 둠(점수 {:.1} ≤ 새 {:.1}) · {:.1} ms · 맞음 {:.1} mm · 빈 곳 {:.3}{}", j.id, s.score, s.new_score, s.ms, s.fit_mm, s.viol, if s.refined { " · 다시 정합" } else { "" });
                        if s.refined {
                            d.push((j.id, Some(Shape::new(s.pts, s.fit_mm, s.ms as f32))));
                        }
                    } else {
                        common::info!("모양 완성 #{}: 점 {} → 16,384 · {:.1} ms · 방향 {:.0}° · 맞음 {:.1} mm · 빈 곳 {:.3}{}", j.id, j.pts.len(), s.ms, s.yaw_deg, s.fit_mm, s.viol, if s.rev { " · 회전체" } else if s.refined { " · ICP" } else { "" });
                        d.push((j.id, Some(Shape::new(s.pts, s.fit_mm, s.ms as f32))));
                    }
                }
                Err(e) => common::info!("모양 완성 #{} 실패: {e}", j.id),
            }
            PENDING.fetch_sub(1, Ordering::SeqCst);
            DONE_CV.notify_all();
        }
    }

    pub fn on() -> bool {
        ST.lock().unwrap().is_some()
    }

    pub fn submit(j: Job) {
        let g = ST.lock().unwrap();
        let Some(st) = g.as_ref() else { return };
        PENDING.fetch_add(1, Ordering::SeqCst);
        if st.tx.send(j).is_err() {
            PENDING.fetch_sub(1, Ordering::SeqCst);
        }
    }

    /// 나온 결과를 가져감. 재생(det)이면 맡긴 일이 다 끝날 때까지 기다린 뒤
    pub fn take() -> Vec<(u32, Option<Shape>)> {
        let det = ST.lock().unwrap().as_ref().is_some_and(|s| s.det);
        if det {
            drain();
        }
        let mut v = std::mem::take(&mut *DONE.lock().unwrap());
        // 같은 물체가 둘이면 나중 것
        let mut seen = std::collections::HashSet::new();
        v.reverse();
        v.retain(|(id, _)| seen.insert(*id));
        v.reverse();
        v
    }

    /// 맡긴 일이 다 끝날 때까지
    pub fn drain() {
        let mut d = DONE.lock().unwrap();
        while PENDING.load(Ordering::SeqCst) > 0 {
            d = DONE_CV.wait(d).unwrap();
        }
    }

    /// (완성 수, 평균 ms, 최대 ms)
    pub fn stats() -> (usize, f64, f64) {
        let s = *STATS.lock().unwrap();
        (s.0, if s.0 > 0 { s.1 / s.0 as f64 } else { 0.0 }, s.2)
    }
}

#[cfg(not(target_arch = "x86_64"))]
mod imp {
    use super::*;
    pub fn start(_model: &Path, _yaws: usize, _det: bool) {
        common::info!("모양 완성 끔: 이 보드에는 CUDA 가 없음");
    }
    pub fn on() -> bool {
        false
    }
    pub fn submit(_j: Job) {}
    pub fn take() -> Vec<(u32, Option<Shape>)> {
        vec![]
    }
    pub fn drain() {}
    pub fn stats() -> (usize, f64, f64) {
        (0, 0.0, 0.0)
    }
}

pub use imp::{drain, on, start, stats, submit, take};
