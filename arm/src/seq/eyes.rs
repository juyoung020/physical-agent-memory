//! `pam-arm seq` 의 눈: 실시간 지도를 따로 스레드에서 지켜보며, 놓은 물체가 정말 목표에 있는지 본다. 팔은 그동안 다음 일을 한다.
//!
//! 지도가 사진 한 장을 다 볼 때마다 물체들을 새로 읽고, 놓은 뒤에 찍힌 사진으로 그 물체를 본 자리를 목표와 견준다([`Goal::see`]).
//! 도는 지도가 없으면(시뮬 장면 파일, 저장된 폴더) 눈도 없다.
use crate::act::{BY_CAMERA, BY_PHYSICS, Obj};
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::Duration;

/// 목표에서 이 안(m)이면 놓인 것이다(두 세션이 정함)
pub(crate) const NEAR: f64 = 0.03;
/// 지도에서 번호가 바뀐 물체를 같은 이름으로 찾는 거리(m)
const SAME: f64 = 0.10;
/// 이만큼의 사진에서 이어 벗어나 보여야 벗어난 것이다: 놓은 직후 한 장은 손에 들린 때의 자리일 수 있다
const MISSES: usize = 2;
/// 지도의 새 사진을 묻는 간격
const EVERY: Duration = Duration::from_millis(150);

/// 놓은 물체 하나
#[derive(Clone, Debug)]
pub(crate) struct Goal {
    /// 몇째 단계가 놓았나(0 부터)
    pub(crate) step: usize,
    pub(crate) id: u64,
    pub(crate) name: String,
    pub(crate) to: [f64; 2],
    /// 이 시각(Unix s)부터 찍힌 사진만 센다
    pub(crate) since: f64,
    /// 본 사진마다 (찍힌 시각, 본 자리)
    at: Vec<(f64, [f64; 2])>,
    /// 마지막 자리는 지도가 놓은 뒤의 사진에 맞춘 것인가
    shot: bool,
    /// 다시 쥐거나 밀어 옮겼다: 여기 있던 것은 이미 보았고, 이제 다른 데 있어도 틀린 것이 아니다
    past: bool,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Seen {
    NotYet,
    There,
    Off,
}

impl Goal {
    pub(crate) fn new(step: usize, o: &Obj, since: f64) -> Goal {
        Goal { step, id: o.id, name: o.name.clone(), to: o.c, since, at: vec![], shot: false, past: false }
    }
    /// 새로 읽은 지도에서 이 물체를 찾아 적는다. 번호가 없으면 목표 둘레의 같은 이름(지도가 한 물건의 두 기억을 합칠 때)
    pub(crate) fn see(&mut self, objs: &[Obj]) {
        if self.past {
            return;
        }
        let d = |o: &Obj| (o.c[0] - self.to[0]).hypot(o.c[1] - self.to[1]);
        let o = objs.iter().find(|o| o.id == self.id).or_else(|| objs.iter().filter(|o| o.name == self.name && o.last_seen >= self.since && d(o) < SAME).min_by(|a, b| d(a).total_cmp(&d(b))));
        // 물리가 말한 자리는 본 것이 아니다
        let o = o.filter(|o| o.by & BY_CAMERA != 0 || o.by & BY_PHYSICS == 0);
        self.shot |= o.is_some_and(|o| o.by & BY_CAMERA != 0 && o.last_seen >= self.since);
        if let Some(o) = o.filter(|o| o.last_seen >= self.since && self.at.last().is_none_or(|l| o.last_seen > l.0)) {
            self.at.push((o.last_seen, o.c));
        }
    }
    /// 마지막으로 본 자리가 목표에서 벗어난 만큼(m)
    pub(crate) fn off(&self) -> Option<f64> {
        self.at.last().map(|l| self.far(l))
    }
    fn far(&self, l: &(f64, [f64; 2])) -> f64 {
        (l.1[0] - self.to[0]).hypot(l.1[1] - self.to[1])
    }
    pub(crate) fn seen(&self) -> Seen {
        match self.at.last() {
            Some(l) if self.far(l) <= NEAR => Seen::There,
            Some(_) if self.at.len() >= MISSES && self.at.iter().rev().take(MISSES).all(|l| self.far(l) > NEAR) => Seen::Off,
            _ => Seen::NotYet,
        }
    }
    /// 놓은 뒤의 사진에 맞춘 자리가 목표 안인가. 사진에 물체가 있어도 지도가 아직 맞추지 않았으면 집게나 물리가 말한 자리 그대로다
    pub(crate) fn confirmed(&self) -> bool {
        self.shot && self.seen() == Seen::There
    }
    pub(crate) fn why(&self) -> String {
        let l = self.at.last().map_or(self.to, |l| l.1);
        format!("O{} {} is not where step {} put it: the map sees it at ({:.0}, {:.0}) mm, {:.0} mm away", self.id, self.name, self.step + 1, l[0] * 1e3, l[1] * 1e3, self.off().unwrap_or(0.0) * 1e3)
    }
}

#[derive(Default)]
struct State {
    /// 마지막으로 읽은 지도. 가져가면 빈다
    new: Option<Vec<Obj>>,
    goals: Vec<Goal>,
    stop: bool,
}

pub(crate) struct Eyes(Arc<Mutex<State>>);

impl Eyes {
    /// 지도가 돌고 있을 때만
    pub(crate) fn open(mem: &Path) -> Option<Eyes> {
        crate::act::last_photo(mem).filter(|_| mem.is_dir())?;
        let mem = mem.to_path_buf();
        // 사진 시각이 바뀌면 물체들을 새로 읽는다
        let mut last = 0.0;
        Some(Eyes::watch(move || {
            let t = crate::act::last_photo(&mem).filter(|t| *t != last)?;
            let objs = crate::rl::map(&mem).ok()?;
            last = t;
            Some(objs)
        }))
    }
    /// read = 새 지도가 있으면 준다
    fn watch(mut read: impl FnMut() -> Option<Vec<Obj>> + Send + 'static) -> Eyes {
        let st = Arc::new(Mutex::new(State::default()));
        let s = st.clone();
        std::thread::spawn(move || {
            while !s.lock().unwrap().stop {
                if let Some(objs) = read() {
                    let mut s = s.lock().unwrap();
                    s.goals.iter_mut().for_each(|g| g.see(&objs));
                    s.new = Some(objs);
                }
                std::thread::sleep(EVERY);
            }
        });
        Eyes(st)
    }
    pub(crate) fn expect(&self, g: Goal) {
        let mut s = self.0.lock().unwrap();
        // 다시 옮긴 물체는 새 목표만 본다
        s.goals.retain(|x| x.id != g.id);
        s.goals.push(g);
    }
    /// 다시 쥐거나 민 물체는 옛 목표와 견주지 않는다. 이미 본 것은 답에 남긴다
    pub(crate) fn forget(&self, id: u64) {
        let mut s = self.0.lock().unwrap();
        s.goals.retain(|g| g.id != id || g.seen() == Seen::There);
        s.goals.iter_mut().filter(|g| g.id == id).for_each(|g| g.past = true);
    }
    pub(crate) fn goals(&self) -> Vec<Goal> {
        self.0.lock().unwrap().goals.clone()
    }
    /// 목표에서 벗어난 것으로 드러난 물체
    pub(crate) fn off(&self) -> Option<Goal> {
        self.0.lock().unwrap().goals.iter().find(|g| g.seen() == Seen::Off).cloned()
    }
    /// 아직 확인하지 못한 물체인가
    pub(crate) fn unsure(&self, id: u64) -> bool {
        self.0.lock().unwrap().goals.iter().any(|g| g.id == id && g.seen() != Seen::There)
    }
    /// 지난번에 가져간 뒤 새로 읽은 지도
    pub(crate) fn news(&self) -> Option<Vec<Obj>> {
        self.0.lock().unwrap().new.take()
    }
}

impl Drop for Eyes {
    fn drop(&mut self) {
        self.0.lock().unwrap().stop = true;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cup(id: u64, x: f64, y: f64, t: f64) -> Obj {
        Obj { id, name: "cup".into(), c: [x, y], last_seen: t, ..Default::default() }
    }

    /// 지도가 차례로 준 상태들 뒤의 판정
    fn after(states: &[&[Obj]]) -> Goal {
        let mut g = Goal::new(1, &cup(3, 0.20, 0.10, 90.0), 100.0);
        states.iter().for_each(|s| g.see(s));
        g
    }

    #[test]
    fn a_place_is_judged_by_photos_taken_after_it() {
        // 놓기 전에 본 자리, 아직 없음(손에 들림) → 모름
        assert_eq!(after(&[]).seen(), Seen::NotYet);
        assert_eq!(after(&[&[cup(3, 0.30, 0.0, 99.0)], &[]]).seen(), Seen::NotYet);
        // 3 cm 안이면 놓인 것
        assert_eq!(after(&[&[cup(3, 0.22, 0.12, 101.0)]]).seen(), Seen::There);
        // 옆에 기댄 것(5 cm): 한 장으로는 아직, 같은 사진을 두 번 읽어도 아직, 새 사진에서도 그러면 벗어난 것
        let lean = |t| [cup(3, 0.20, 0.15, t)];
        assert_eq!(after(&[&lean(101.0), &lean(101.0)]).seen(), Seen::NotYet);
        let g = after(&[&lean(101.0), &lean(103.0)]);
        assert_eq!(g.seen(), Seen::Off);
        assert!(g.why().contains("step 2") && g.why().contains("50 mm"), "{}", g.why());
        // 첫 장이 틀렸다가 바로잡힘
        assert_eq!(after(&[&lean(101.0), &[cup(3, 0.20, 0.10, 103.0)]]).seen(), Seen::There);
    }

    #[test]
    fn an_object_with_a_new_number_is_found_by_its_name() {
        assert_eq!(after(&[&[cup(8, 0.21, 0.10, 101.0), cup(9, 0.28, 0.02, 101.0)]]).seen(), Seen::There);
        // 옛날부터 거기 있던 같은 이름은 아니다
        assert_eq!(after(&[&[cup(8, 0.21, 0.10, 95.0)]]).seen(), Seen::NotYet);
    }

    /// 놓인 것을 본 물체를 다시 집어 다른 데 둔 뒤에 지도가 거기서 보아도, 앞 단계가 잘못 놓은 것이 되지 않는다
    #[test]
    fn a_place_that_was_seen_is_not_judged_after_the_object_is_taken_again() {
        let mut g = after(&[&[cup(3, 0.20, 0.10, 101.0)]]);
        assert_eq!(g.seen(), Seen::There);
        let e = Eyes(Arc::new(Mutex::new(State { goals: vec![g.clone()], ..Default::default() })));
        e.forget(3);
        let mut s = e.0.lock().unwrap();
        let elsewhere = |t| [cup(3, 0.30, -0.10, t)];
        for t in [105.0, 107.0] {
            s.goals[0].see(&elsewhere(t));
            g.see(&elsewhere(t));
        }
        assert_eq!((s.goals[0].seen(), g.seen()), (Seen::There, Seen::Off));
    }

    /// 지도를 지켜보는 동안 본 것이 팔 쪽에 전해지고, 다시 쥔 물체는 더 보지 않는다
    #[test]
    fn eyes_tell_while_the_arm_goes_on() {
        let mut t = 100.0;
        let e = Eyes::watch(move || {
            t += 1.0;
            Some(vec![cup(3, 0.20, 0.16, t), cup(4, 0.3, 0.0, t)])
        });
        e.expect(Goal::new(1, &cup(3, 0.20, 0.10, 0.0), 0.0));
        e.expect(Goal::new(3, &cup(4, 0.3, 0.0, 0.0), 0.0));
        let t0 = std::time::Instant::now();
        while e.off().is_none() && t0.elapsed().as_secs() < 5 {
            std::thread::sleep(Duration::from_millis(20));
        }
        assert!(e.off().is_some_and(|g| g.id == 3) && e.unsure(3) && !e.unsure(4) && e.news().is_some_and(|o| o.len() == 2));
        e.forget(3);
        assert!(e.off().is_none() && e.goals().len() == 1);
    }
}
