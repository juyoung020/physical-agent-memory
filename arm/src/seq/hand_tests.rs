//! 손 안의 자세([`stand`](super::stand))와 놓는 빠르기의 시험. 여기 것은 고침을 되돌리면 깨진다: 얇은 벽 · 미끄러운 물체로 본 빠른 길.
use super::*;
use std::io::{BufRead, BufReader, Write};
use std::net::TcpListener;
use std::sync::{Arc, Mutex};

/// 책상에 선 30 mm 폭의 덩어리를 물어 6 cm 든 팔의 기록
struct Lifted {
    run: Run,
    trace: String,
    /// 물체의 폭에서 선 집게(틱)
    jaw: f64,
}

/// 길이 long · 높이 tall(m). 실제 집게는 지도의 물체 폭에서 thin 틱 더 닫혀 선다
fn lifted(name: &str, long: f64, tall: f64, thin: f64) -> Lifted {
    let mut robot = kin::load(&crate::calib::real_xml()).unwrap();
    robot.apply_calib(&crate::calib::default_path()).unwrap();
    let (a, b) = (long / 2.0, 0.015);
    let block = Obj {
        id: 1,
        name: name.into(),
        c: [0.22, 0.05],
        len: 2.0 * a,
        wid: 2.0 * b,
        bottom: kin::DESK_Z,
        top: kin::DESK_Z + tall,
        outline: vec![[a, b], [-a, b], [-a, -b], [a, -b]],
        state: "seen".into(),
        ..Default::default()
    };
    let mut run = Run::new(robot.in_model(), vec![block], UP);
    let mut w = run.keys(&Step::Grab(vec!["O1".into()])).unwrap();
    w.extend(run.keys(&Step::By([0.0, 0.0, 0.06])).unwrap());
    let gap = |t: f64| crate::rlgrasp::Hand::of(&run.robot, &model_q(&run.robot, &[2047.0, 2047.0, 2047.0, 2047.0, 2047.0, t])).gap;
    let jaw = (1333..2700).map(f64::from).find(|&t| gap(t) > 2.0 * b).unwrap() - thin;
    let keys = crate::moveto::timed(&UP, &w);
    let shut = keys[w.iter().position(|x| x.0 == "close").unwrap()].0;
    let mut trace = json!({"start": UP}).to_string();
    for i in 0..((keys.last().unwrap().0 + 0.5) / 0.02) as usize {
        let t = i as f64 * 0.02;
        let mut g = crate::motion::goal_at(&UP, &keys, t).map(f64::round);
        if t > shut {
            g[5] = g[5].max(jaw - 61.0);
        }
        trace += &format!("\n{}", json!({"tc": t, "cmd": g, "read": with5(g, g[5].max(jaw)), "grip": if t > shut { "hold" } else { "free" }}));
    }
    Lifted { run, trace, jaw }
}
impl Lifted {
    fn hand(&self) -> Option<Hand> {
        Lab::new(&self.run.robot, &crate::calib::real_xml(), &self.run.objs, 1, &UP).unwrap().replay(std::slice::from_ref(&self.trace))
    }
}

/// 지도가 벽을 두껍게 그려 되풀이한 집게가 실제보다 100 틱 더 벌어져도 손 안의 자세를 안다. 더 닫히거나 훨씬 더 벌어지면 다른 데를 문 것이다
#[test]
fn a_wall_drawn_too_thick_is_still_the_same_grasp() {
    let known = [0.0, 100.0, 250.0, -100.0].map(|thin| lifted("block", 0.05, 0.07, thin).hand().is_some());
    assert_eq!(known, [true, true, false, false]);
}

/// 요청을 받아 적고 마지막 경유점에 가 있다고 답하는 서보 서버
fn servo(at: [f64; 6]) -> (ArmAddr, Arc<Mutex<Vec<Value>>>) {
    let (pos, got) = (Arc::new(Mutex::new(at)), Arc::new(Mutex::new(vec![])));
    let listen = |go: Box<dyn Fn(Value) -> Value + Send>| {
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = l.local_addr().unwrap().to_string();
        std::thread::spawn(move || {
            for c in l.incoming().map_while(Result::ok) {
                let mut line = String::new();
                if BufReader::new(c.try_clone().unwrap()).read_line(&mut line).is_ok() {
                    let _ = writeln!(&c, "{}", go(serde_json::from_str(&line).unwrap()));
                }
            }
        });
        addr
    };
    let p = pos.clone();
    let state = listen(Box::new(move |_| json!({"pos": *p.lock().unwrap(), "hold": false})));
    let g = got.clone();
    let motion = listen(Box::new(move |r| {
        *pos.lock().unwrap() = serde_json::from_value(r["keys"].as_array().unwrap().last().unwrap()[1].clone()).unwrap();
        g.lock().unwrap().push(r);
        json!({"ok": true})
    }));
    (ArmAddr { state, camera: "127.0.0.1:1".into(), motion }, got)
}

/// 문 채 놓으러 가는 길: 무겁고 미끄러운 물체로 보아도 손 안에 남으면 다 빠르게 보내고, 미끄러지면 늦춰 보낸다
#[test]
fn what_would_not_slip_is_carried_at_full_speed() {
    let xml = crate::calib::real_xml();
    let end = |name: &str, long, tall| {
        let l = lifted(name, long, tall, 0.0);
        let hand = l.hand().expect("the block is held");
        let from = with5(ticks(&l.run.robot, &hand.q), l.jaw);
        let mut run = Run { at: from, ..l.run.clone() };
        run.held.as_mut().unwrap().seen(&run.robot, &hand);
        let check = crate::rl::Check::new(&run.robot, &xml, &run.objs).unwrap();
        let (arm, got) = servo(from);
        let mut go = Go { run, arm, xml: &xml, mem: PathBuf::new(), check, kit: None, eyes: None, hand: Some(hand), took: vec![], moved: HashMap::new(), log: vec![], steps: vec![], placed: 0, looked: false };
        go.hand(&[(0, &Step::Place([0.22, -0.10]))], None).unwrap();
        let r = got.lock().unwrap().remove(0);
        (go.log.remove(0)["foreseen"].clone(), r["keys"].as_array().unwrap().last().unwrap()[0].as_f64().unwrap(), r["held"].clone())
    };
    let (light, heavy) = (end("block", 0.05, 0.07), end("crayon", 0.22, 0.05));
    assert!(light.0["brisk"] == true && light.2 == 1.0 && light.0["stands"] == true, "{light:?}");
    // 0.2 kg 막대: 지도의 어림대로면 다 빨라도 남지만, 무겁고 미끄러우면 빠진다
    assert!(heavy.0["brisk"] == false && heavy.0["stands"] == true && heavy.0["slid_mm"][1].is_null() && heavy.2.is_null(), "{heavy:?}");
    assert!(light.1 < 0.9 * heavy.1, "{} {}", light.1, heavy.1);
}
