//! 앞부분이 같은 시퀀스 여럿을 한 번에 재생(`--tum A,B,C --score`): 같은 앞부분은 첫 갈래만 넣고, 그 끝의 상태([`Fork`])를 다른 갈래들이 받아
//! 제 뒷부분만 나란히 잇는다. 갈래마다 결과는 시퀀스 하나를 따로 재생한 것과 같다.
//! 갈래마다 처리 루프 스레드와 작업 풀이 따로이고, 프로세스에 하나인 물체별 표(embed)는 스레드의 갈래 번호로 나눠 쓴다([`Lanes`]).
use crate::tum::Tum;
use rayon::prelude::*;
use std::sync::{Condvar, Mutex};

/// 한 번에 돌리는 시퀀스 수 상한
pub const LANES: usize = 4;

thread_local! { static LANE: std::cell::Cell<usize> = const { std::cell::Cell::new(0) }; }

/// 이 스레드가 맡은 갈래(기본 0)
pub fn enter(lane: usize) {
    LANE.with(|l| l.set(lane));
}

/// 갈래마다 하나씩인 전역 값: 지금 스레드의 갈래 것을 씀
pub struct Lanes<T>(pub [T; LANES]);

impl<T> std::ops::Deref for Lanes<T> {
    type Target = T;
    fn deref(&self) -> &T {
        &self.0[LANE.with(|l| l.get())]
    }
}

/// 갈라지는 자리: 첫 갈래가 장면 시각 `at` 을 마친 상태를 내고 나머지가 하나씩 받음
pub struct Hub<S> {
    /// 모든 시퀀스가 함께 쓰는 마지막 장면의 시각
    pub at: f64,
    /// (상태, 아직 안 받은 갈래 수)
    s: Mutex<(Slot<S>, usize)>,
    cv: Condvar,
}

enum Slot<S> {
    Wait,
    Ready(Box<S>),
    /// 첫 갈래가 상태를 내지 못하고 끝남
    Dead,
}

impl<S: Clone> Hub<S> {
    pub fn new(at: f64, takers: usize) -> Hub<S> {
        Hub { at, s: Mutex::new((Slot::Wait, takers)), cv: Condvar::new() }
    }
    pub fn publish(&self, s: S) {
        self.s.lock().unwrap().0 = Slot::Ready(Box::new(s));
        self.cv.notify_all();
    }
    /// 첫 갈래가 끝남: 상태를 안 냈으면 기다리는 갈래를 깨움
    pub fn close(&self) {
        let mut g = self.s.lock().unwrap();
        if matches!(g.0, Slot::Wait) {
            g.0 = Slot::Dead;
        }
        self.cv.notify_all();
    }
    pub fn take(&self) -> S {
        let mut g = self.cv.wait_while(self.s.lock().unwrap(), |g| matches!(g.0, Slot::Wait)).unwrap();
        g.1 -= 1;
        let last = g.1 == 0;
        match &mut g.0 {
            Slot::Ready(s) if !last => (**s).clone(),
            // 마지막으로 받는 갈래는 베끼지 않고 가져감
            q @ Slot::Ready(_) => match std::mem::replace(q, Slot::Dead) {
                Slot::Ready(s) => *s,
                _ => unreachable!(),
            },
            _ => panic!("첫 시퀀스가 갈라지는 자리 앞에서 끝남"),
        }
    }
}

/// 한 갈래가 든 갈라지는 자리
pub struct Fork<S: Clone> {
    pub hub: std::sync::Arc<Hub<S>>,
    pub first: bool,
}

impl<S: Clone> Drop for Fork<S> {
    fn drop(&mut self) {
        if self.first {
            self.hub.close();
        }
    }
}

/// 시퀀스들이 함께 쓰는 마지막 장면의 시각: every 장마다 시각 · 자세 · 사진과 깊이 파일이 모두 같은 앞부분. 첫 장면부터 다르면 None
pub fn shared(seqs: &[Tum], every: usize) -> Option<f64> {
    let (a, rest) = seqs.split_first()?;
    if rest.iter().any(|b| b.k != a.k || b.depth_div != a.depth_div) {
        return None;
    }
    let same = |i: usize| {
        let t = a.rgb[i].0;
        let files = |s: &Tum| Some((std::fs::read(s.dir.join(&s.rgb[i].1)).ok()?, std::fs::read(s.depth_file(t)).ok()?));
        let f = files(a);
        f.is_some() && rest.iter().all(|b| b.rgb.get(i).is_some_and(|r| r.0 == t) && b.pose(t) == a.pose(t) && files(b) == f)
    };
    let idx: Vec<usize> = (0..a.rgb.len()).step_by(every).collect();
    let mut last = None;
    for c in idx.chunks(64) {
        let ok: Vec<bool> = c.par_iter().map(|&i| same(i)).collect();
        let n = ok.iter().take_while(|b| **b).count();
        if n > 0 {
            last = Some(a.rgb[c[n - 1]].0);
        }
        if n < c.len() {
            break;
        }
    }
    last
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_other_lane_gets_the_state_once() {
        let hub = Hub::new(1.0, 2);
        std::thread::scope(|s| {
            let got: Vec<_> = (0..2).map(|_| s.spawn(|| hub.take())).collect();
            hub.publish(vec![1, 2, 3]);
            hub.close();
            got.into_iter().for_each(|g| assert_eq!(g.join().unwrap(), [1, 2, 3]));
        });
        assert!(matches!(hub.s.lock().unwrap().0, Slot::Dead), "마지막 갈래가 가져감");
    }

    #[test]
    fn lanes_keep_their_own_value() {
        static V: Lanes<Mutex<u32>> = Lanes([const { Mutex::new(0) }; LANES]);
        std::thread::scope(|s| {
            for l in 0..LANES {
                s.spawn(move || {
                    enter(l);
                    *V.lock().unwrap() += l as u32 + 1;
                });
            }
        });
        assert_eq!(V.0.iter().map(|v| *v.lock().unwrap()).collect::<Vec<_>>(), [1, 2, 3, 4]);
    }
}
