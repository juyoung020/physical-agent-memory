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

/// 옮겨진 지우개 A(생김새 · 개체 특징 있음)와, 화면 가장자리에 걸쳐 'eraser' 로 글 검출된 12 cm 떨어진 흰 물체.
/// 그 물체의 개체 특징(DINOv3)이 `dino_b` 일 때 기억이 어떻게 되는지 돌려줌(A 번호, A 자리, 새 자리, 합쳐진 뒤 A)
fn edge_case(dino_b: fn(&[f32]) -> Vec<f32>) -> Option<(u32, [f64; 3], [f64; 3], memory::Object, usize)> {
    let mut m = mem()?;
    let t = m.objects.iter().map(|o| o.last_seen).fold(0.0, f64::max) + 3600.0;
    let i = m.objects.iter().position(|o| o.confirmed && o.name == "eraser")?;
    let o = &mut m.objects[i];
    o.state = memory::State::Moved;
    o.name_p = 0.99;
    o.size = [0.066, 0.024, 0.006];
    o.last_seen = t - 3600.0;
    o.emb = vec![1.0, 0.0, 0.0, 0.0];
    o.exemplars = vec![o.emb.clone()];
    o.dino = vec![0.0, 1.0, 0.0, 0.0];
    let (id, old, color, dino_a) = (o.id, o.pos, o.color.clone(), o.dino.clone());
    let new = [old[0] + 0.02, old[1] + 0.12, old[2]];
    m.objects.retain(|o| o.id == id || ((o.pos[0] - new[0]).hypot(o.pos[1] - new[1]) > 0.08));
    let q = [0.0, -1.5, 1.2, 1.1, 0.0];
    let cam = m.robot.camera(&[q[0], q[1], q[2], q[3], q[4], 0.0]);
    let intr = m.robot.intrinsics(640, 480);
    let (cov, ex) = (|_: f64, _: f64| None, |_: f64, _: f64| false);
    let mut nb = None;
    // 보는 자세에서 멈춘 채 키 사진 4 장: 위 가장자리에 걸쳐 긴 변 일부(55 mm), 짧은 변 온전(25 mm)
    for k in 0..4 {
        let ob = memory::Obs {
            bbox: [20, 0, 215, 280], score: 0.7, ctr: new, yaw: 0.0, len: 0.055, wid: 0.025, hull: vec![], partial: true,
            emb: vec![], dino: vec![], color: color.clone(), ray: (new, [0.0, 0.0, -1.0]), off_center: 0.8, crop_jpg: None, label: Some("eraser".into()),
        };
        let f = memory::Frame { t: t + k as f64 * 0.3, cam, intr, joints: q, grip: 0.0, tcp: [0.2, 0.0, 0.1], jaw_axis: [0.0, 1.0, 0.0], moving: false, pose_ok: true, obs: vec![ob], covered: &cov, excluded: &ex };
        let a_moved = m.objects.iter().any(|o| o.id == id && o.state == memory::State::Moved);
        let rep = m.observe(&f, &mut |_| None);
        if a_moved {
            assert_ne!(rep.matched[0], Some(id), "name alone must not re-identify (needs appearance)");
        }
        nb = rep.matched[0].or(nb);
        if k == 0 {
            // 비동기 사진 벡터 · 이름 투표(pipe 가 하는 것)
            let b = nb.expect("edge candidate created");
            m.apply_embedding(b, &[1.0, 0.0, 0.0, 0.0], &dino_b(&dino_a));
            let ob = m.objects.iter_mut().find(|o| o.id == b).unwrap();
            ob.name = "eraser".into();
            ob.name_p = 1.0;
        }
        m.merge_pass(f.t);
    }
    let a = m.objects.iter().find(|o| o.id == id)?.clone();
    Some((id, old, new, a, m.objects.len()))
}

#[test]
fn edge_eraser_moves_only_when_appearance_matches() {
    // 6 차 실팔 교훈: 이름만으로 옮겨짐 짝을 지으면 다른 흰 물체 자리로 튐. 개체 특징까지 맞아야 새 자리
    let Some((_, _, new, a, _)) = edge_case(|d| d.to_vec()) else { return };
    assert!((a.pos[0] - new[0]).hypot(a.pos[1] - new[1]) < 1e-6, "same appearance → new place, got {:?}", a.pos);
    assert!(a.best_view.is_none(), "old view pose dropped");
    assert!((a.size[0] - 0.066).abs() < 1e-9, "edge view keeps the remembered size");
}

#[test]
fn similar_white_object_does_not_steal_moved_eraser() {
    // 닮은 흰 물체(같은 이름 · 비슷한 PE · 크기)지만 개체 특징이 다름 → 지우개는 옛 자리 그대로(옮겨짐)
    let Some((_, old, _, a, _)) = edge_case(|_| vec![1.0, 0.0, 0.0, 0.0]) else { return };
    assert_eq!(a.state, memory::State::Moved);
    assert!((a.pos[0] - old[0]).hypot(a.pos[1] - old[1]) < 1e-9, "eraser must stay at its old place, got {:?}", a.pos);
}

#[test]
fn lookalike_at_old_place_does_not_bring_moved_eraser_back() {
    // 7 차 실팔: 옮겨진 지우개의 옛 자리에 흰 종이 → 같은 자리 · 색 · 크기만으로 '돌아옴'이 되던 것. 개체 특징이 달라야 그대로 옮겨짐
    let Some(mut m) = mem() else { return };
    let t = m.objects.iter().map(|o| o.last_seen).fold(0.0, f64::max) + 3600.0;
    let Some(i) = m.objects.iter().position(|o| o.confirmed && o.name == "eraser") else { return };
    let o = &mut m.objects[i];
    o.state = memory::State::Moved;
    o.name_p = 0.99;
    o.emb = vec![1.0, 0.0, 0.0, 0.0];
    o.exemplars = vec![o.emb.clone()];
    o.dino = vec![0.0, 1.0, 0.0, 0.0];
    let (id, at, size, color) = (o.id, o.pos, o.size, o.color.clone());
    m.objects.retain(|o| o.id == id || ((o.pos[0] - at[0]).hypot(o.pos[1] - at[1]) > 0.08));
    let q = [0.0, -1.5, 1.2, 1.1, 0.0];
    let cam = m.robot.camera(&[q[0], q[1], q[2], q[3], q[4], 0.0]);
    let intr = m.robot.intrinsics(640, 480);
    let (cov, ex) = (|_: f64, _: f64| None, |_: f64, _: f64| false);
    for k in 0..4 {
        let ob = memory::Obs {
            bbox: [200, 150, 400, 300], score: 0.6, ctr: at, yaw: 0.0, len: size[0], wid: size[1], hull: vec![], partial: false,
            emb: vec![], dino: vec![], color: color.clone(), ray: (at, [0.0, 0.0, -1.0]), off_center: 0.1, crop_jpg: None, label: None,
        };
        let f = memory::Frame { t: t + k as f64 * 0.3, cam, intr, joints: q, grip: 0.0, tcp: [0.2, 0.0, 0.1], jaw_axis: [0.0, 1.0, 0.0], moving: false, pose_ok: true, obs: vec![ob], covered: &cov, excluded: &ex };
        let rep = m.observe(&f, &mut |_| None);
        assert_ne!(rep.matched[0], Some(id), "same place alone must not bring a moved object back");
        if k == 0 {
            let b = rep.matched[0].expect("new tentative object");
            m.apply_embedding(b, &[1.0, 0.0, 0.0, 0.0], &[1.0, 0.0, 0.0, 0.0]);
        }
        m.merge_pass(f.t);
    }
    let a = m.objects.iter().find(|o| o.id == id).unwrap();
    assert_eq!(a.state, memory::State::Moved, "look-alike (different DINOv3) must not revive the eraser");
}
