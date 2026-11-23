//! 저장 → 다시 읽기 왕복: 물체 필드(마지막 본 시각 · 관측 수 · 상태 · 자리)와 질의 순위가 그대로인지.
//! 실제 기억 폴더(PAM_TEST_MEM, 기본 ~/pam/data/e2e/15/mem)가 없으면 건너뜀(data/ 는 git 밖).
use std::path::PathBuf;

fn home(p: &str) -> PathBuf {
    PathBuf::from(p.replacen('~', &std::env::var("HOME").unwrap_or_default(), 1))
}

fn mem() -> Option<memory::Memory> {
    let dir = std::env::var("PAM_TEST_MEM").map(PathBuf::from).unwrap_or_else(|_| home("~/pam/data/e2e/15/mem"));
    let robot = kin::load(&home("~/skillarm/models/so101/so101_task_robot.xml")).ok()?;
    let mut m = memory::Memory::new(robot, memory::Params::default());
    let n = memory::store::load(&mut m, &dir).ok().filter(|n| *n > 0)?;
    eprintln!("roundtrip: {} 물체 ({})", n, dir.display());
    Some(m)
}

fn top(m: &memory::Memory, q: &str, t: f64) -> Vec<(u64, String)> {
    let enc = |_: &str| None;
    let r = memory::query::query(m, q, t, &enc, &[], 3, 0.0, true);
    r["candidates"].as_array().unwrap().iter().map(|c| (c["id"].as_u64().unwrap(), c["reason"].as_str().unwrap_or("").to_string())).collect()
}

#[test]
fn save_load_keeps_fields_and_ranking() {
    let Some(mut m) = mem() else { return };
    let t = m.objects.iter().map(|o| o.last_seen).fold(0.0, f64::max) + 60.0;
    let before: Vec<(u32, f64, u32, String, [f64; 3])> = m.objects.iter().map(|o| (o.id, o.last_seen, o.n_obs, format!("{:?}", o.state), o.pos)).collect();
    let q0 = top(&m, "eraser", t);
    let tmp = std::env::temp_dir().join(format!("pam_roundtrip_{}", std::process::id()));
    m.dirty = true;
    memory::store::save(&mut m, &tmp, t).unwrap();
    let mut m2 = memory::Memory::new(m.robot.clone(), memory::Params::default());
    memory::store::load(&mut m2, &tmp).unwrap();
    for (id, ls, n, st, pos) in &before {
        let o = m2.objects.iter().find(|o| o.id == *id).expect("object kept");
        assert_eq!(o.last_seen, *ls, "O{id} last_seen");
        assert_eq!(o.n_obs, *n, "O{id} n_obs");
        assert_eq!(o.pos, *pos, "O{id} pos");
        // 쥔 물체만 읽을 때 옮겨짐으로 바뀜
        if st != "Held" {
            assert_eq!(format!("{:?}", o.state), *st, "O{id} state");
        }
    }
    // 같은 시각 · 다음 날(+1 일) 모두 1 위가 그대로
    assert_eq!(top(&m2, "eraser", t).first().map(|c| c.0), q0.first().map(|c| c.0), "rank after reload");
    assert_eq!(top(&m2, "eraser", t + 86400.0).first().map(|c| c.0), q0.first().map(|c| c.0), "rank next day");
    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn held_at_shutdown_keeps_last_place() {
    let Some(mut m) = mem() else { return };
    let t = m.objects.iter().map(|o| o.last_seen).fold(0.0, f64::max) + 60.0;
    let Some(o) = m.objects.iter_mut().find(|o| o.confirmed && o.name == "eraser") else { return };
    o.state = memory::State::Held;
    let (id, pos) = (o.id, o.pos);
    let tmp = std::env::temp_dir().join(format!("pam_roundtrip_held_{}", std::process::id()));
    m.dirty = true;
    memory::store::save(&mut m, &tmp, t).unwrap();
    let mut m2 = memory::Memory::new(m.robot.clone(), memory::Params::default());
    memory::store::load(&mut m2, &tmp).unwrap();
    let enc = |_: &str| None;
    let r = memory::query::query(&m2, "eraser", t + 86400.0, &enc, &[], 5, 0.0, true);
    let has = r["candidates"].as_array().unwrap().iter().any(|c| c["id"].as_u64() == Some(id as u64) && (c["x"].as_f64().unwrap() - pos[0]).abs() < 1e-3);
    assert!(has, "held eraser O{id} keeps its last place as a candidate after restart");
    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn moved_then_seen_again_answers_new_place() {
    // 실팔: 옮긴 뒤 바로 위에서 다시 본 물체가 '옮겨짐' 상태로 남아도 질의 1 위는 방금 본 새 자리(자주 있던 옛 자리 아님)
    let Some(mut m) = mem() else { return };
    let t = m.objects.iter().map(|o| o.last_seen).fold(0.0, f64::max) + 60.0;
    let Some(o) = m.objects.iter_mut().find(|o| o.confirmed && o.name == "eraser") else { return };
    let id = o.id;
    let old = o.pos;
    o.pos = [old[0] - 0.07, old[1] - 0.06, old[2]];
    o.state = memory::State::Moved;
    o.last_seen = t - 5.0;
    let enc = |_: &str| None;
    let r = memory::query::query(&m, "eraser", t, &enc, &[], 3, 0.0, true);
    let c = &r["candidates"][0];
    assert_eq!(c["id"].as_u64(), Some(id as u64));
    assert!((c["x"].as_f64().unwrap() - (old[0] - 0.07)).abs() < 1e-3 && (c["y"].as_f64().unwrap() - (old[1] - 0.06)).abs() < 1e-3, "top = new place, got {c}");
    assert_eq!(c["reason"], "last_seen");
}

#[test]
fn moved_and_seen_later_beats_old_habit() {
    // 새 자리에서 본 뒤 오래(17 분) 지나도, 그 관측이 자주 있던 옛 자리의 마지막 방문보다 새로우면 새 자리가 1 위
    let Some(mut m) = mem() else { return };
    let t = m.objects.iter().map(|o| o.last_seen).fold(0.0, f64::max) + 1200.0;
    let Some(o) = m.objects.iter_mut().find(|o| o.confirmed && o.name == "eraser") else { return };
    let id = o.id;
    let old = o.pos;
    o.pos = [old[0] - 0.07, old[1] - 0.06, old[2]];
    o.state = memory::State::Moved;
    o.last_seen = t - 1020.0;
    let enc = |_: &str| None;
    let r = memory::query::query(&m, "eraser", t, &enc, &[], 3, 0.0, true);
    let c = &r["candidates"][0];
    assert_eq!(c["id"].as_u64(), Some(id as u64));
    assert!((c["x"].as_f64().unwrap() - (old[0] - 0.07)).abs() < 1e-3, "top = new place, got {c}");
}
