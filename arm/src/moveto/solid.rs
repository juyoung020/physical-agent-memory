//! 물체의 입체 모양: 지도의 메시를 그대로 쓴다. 집을 곳은 면에서, 충돌은 메시를 나눈 볼록 조각에서 본다.
//! 메시가 아직 없는 물체(본 점이 적음)는 본 점과 그 책상 그림자를 감싼 볼록 껍질.
use crate::act::Obj;
use crate::sim::MeshObj;
use kin::V3;

/// 두 조각의 틈을 보는 가로 방향 수(반 바퀴가 아니라 한 바퀴)
const DIRS: usize = 32;
/// 자르거나 부풀린 조각에 남기는 점: 이만큼의 방향에서 가장 먼 점들
pub(crate) const KEEP: usize = 96;

/// 휘는 것(전선): 팔에 밀리면 비키고 놓으면 돌아온다. 단단한 물체처럼 길을 막지 않고, 물리에도 넣지 않는다
pub fn bends(o: &Obj) -> bool {
    o.name.split_whitespace().any(|w| w.eq_ignore_ascii_case("cable"))
}

/// 깔린 종이로 볼 이름과, 책상에서 윗면까지 · 그려진 두께의 한계, 긴 쪽의 하한(m), 두께의 몇 배 넘게 길어야 하나.
/// 지도 폴더들의 납작한 종이 355 개는 윗면 36 · 두께 25 mm 까지 있다(2026-12-25). 구긴 종이는 38 mm 높이에 길이 46 mm
const SHEET: [&str; 4] = ["paper", "envelope", "receipt", "sheet"];
const SHEET_TOP: f64 = 0.037;
const SHEET_THICK: f64 = 0.027;
const SHEET_LEN: f64 = 0.06;
const SHEET_LONG: f64 = 3.0;
/// 이름과 상관없이 종이로 볼 모양: 그려진 두께의 한계(m)와, 짧은 쪽이 두께의 몇 배 넘게 넓어야 하나. 이렇게 납작하지만 단단한 물건의 이름
const THIN: f64 = 0.017;
const THIN_WIDE: f64 = 5.0;
const FLAT: [&str; 17] = ["board", "phone", "smartphone", "tablet", "book", "notebook", "keyboard", "keypad", "calculator", "remote", "wallet", "coaster", "plate", "ruler", "laptop", "card", "bank"];

/// 책상에 깔린 종이: 지도는 두께 10–25 mm 로 그리지만(깊이의 치우침) 실제로는 1 mm 도 안 된다. 손과 든 물체의 길을 막지 않고, 그 위에 놓는 것은 책상에 놓는 것이다.
/// 이름과 모양이 다 맞아야 한다: 종이로 읽힌 상자(높이 93 mm) · 구긴 종이와, 납작해도 이름이 책 · 전화기인 것은 단단한 물체로 남는다
pub fn sheet(o: &Obj) -> bool {
    let (thick, long) = (o.top - o.bottom, o.len.max(o.wid));
    let named = |list: &[&str]| o.name.split_whitespace().any(|w| list.iter().any(|s| w.eq_ignore_ascii_case(s)));
    // 이름은 틀리기도 한다(실물 2026-12-25: 종이를 camera 라 부름). 얇고 넓은데 단단하고 납작한 물건의 이름이 아니면 종이다
    let thin = thick <= THIN && o.len.min(o.wid) >= THIN_WIDE * thick && !named(&FLAT);
    (named(&SHEET) && long >= SHEET_LEN.max(SHEET_LONG * thick) || thin) && o.top - kin::DESK_Z <= SHEET_TOP && thick <= SHEET_THICK
}

/// 종이 위의 물체는 밑면이 종이의 윗면에서 이만큼(m) 안에 그려져 있다
const ON_SHEET: f64 = 0.012;

/// 깔린 종이 위에 그려진 물체를 책상까지 늘인다. 지도는 받침의 윗면까지만 그리는데 종이의 두께는 헛것이라, 그대로 두면 물리에서 시작하자마자 떨어진다
pub fn ground(objs: &mut [Obj]) {
    let sheets: Vec<Obj> = objs.iter().filter(|o| sheet(o)).cloned().collect();
    let on = |o: &Obj, s: &Obj| {
        let ((sn, c), d) = (s.yaw.sin_cos(), [o.c[0] - s.c[0], o.c[1] - s.c[1]]);
        (c * d[0] + sn * d[1]).abs() < 0.5 * s.len && (c * d[1] - sn * d[0]).abs() < 0.5 * s.wid && (o.bottom - s.top).abs() < ON_SHEET
    };
    for o in objs.iter_mut().filter(|o| !matches!(o.state.as_str(), "held" | "carried") && o.bottom > kin::DESK_Z + 0.001 && o.top > o.bottom + 0.001 && !sheet(o)) {
        if !sheets.iter().any(|s| on(o, s)) {
            continue;
        }
        let k = (o.top - kin::DESK_Z) / (o.top - o.bottom);
        let top = o.top;
        o.tris.iter_mut().flatten().for_each(|p| p[2] = if p[2] < top { top - k * (top - p[2]) } else { p[2] });
        o.bottom = kin::DESK_Z;
    }
}

/// 물체의 닫힌 면(팔 틀, m). 책상 아래로 내려간 것은 책상에 맞춘다(지도의 밑면은 몇 mm 낮다)
pub fn faces(o: &Obj) -> Vec<[V3; 3]> {
    if !o.tris.is_empty() {
        return o.tris.iter().map(|t| t.map(|p| [p[0], p[1], p[2].max(kin::DESK_Z)])).collect();
    }
    let mut p: Vec<V3> = o.outline.iter().map(|q| [o.c[0] + q[0], o.c[1] + q[1], o.top]).collect();
    p.extend(p.clone().iter().map(|q| [q[0], q[1], kin::DESK_Z]));
    crate::drive::geom::hull_faces(&far(&p, KEEP)).unwrap_or_default()
}

/// 물체 하나 → 집기 · 충돌 검사에 쓸 것. 메시가 없고 점도 모자라면 None
pub fn solid(o: &Obj, name: &str) -> Option<MeshObj> {
    let t = faces(o);
    if t.len() < 4 {
        return None;
    }
    let parts = if o.tris.is_empty() { vec![t.iter().flatten().copied().collect()] } else { crate::phys::mesh_pieces(&t) };
    (!parts.is_empty()).then(|| MeshObj::solid(name, t, parts))
}

/// 길쭉한 물체를 긴 축을 따라 STEP 마다 자른 토막들(굽은 물체도 토막은 그 자리에서 곧다). 짧은 물체는 그대로 하나.
/// 집기 후보는 물체의 가운데만 보므로, 토막마다 물어야 끝도 집는다(실물 2026-12-23: 옆에 테이프가 있는 면도기의 가운데만 고집)
pub fn slices(o: &Obj, m: &MeshObj) -> Vec<MeshObj> {
    const STEP: f64 = 0.03;
    let n = ((o.len / STEP).round() as usize).max(1);
    if o.len < 2.0 * o.wid || n < 2 {
        return vec![MeshObj::solid("target", m.triangles().copied().collect(), m.parts.clone())];
    }
    let (s, c) = o.yaw.sin_cos();
    let mid = o.c[0] * c + o.c[1] * s;
    (0..n)
        .filter_map(|k| {
            let a = mid + o.len * (k as f64 / n as f64 - 0.5);
            let parts: Vec<Vec<V3>> = m.parts.iter().map(|p| far(&cut(&far(&cut(p, [c, s], a), KEEP), [-c, -s], -(a + o.len / n as f64)), KEEP)).filter(|p| p.len() >= 4).collect();
            let t: Vec<[V3; 3]> = parts.iter().filter_map(|p| crate::drive::geom::hull_faces(p)).flatten().collect();
            (t.len() >= 4).then(|| MeshObj::solid("target", t, parts))
        })
        .collect()
}

/// 여러 방향에서 가장 먼 점만(볼록 껍질은 거의 그대로)
pub(crate) fn far(p: &[V3], n: usize) -> Vec<V3> {
    if p.len() <= n {
        return p.to_vec();
    }
    let mut ix: Vec<usize> = (0..n)
        .filter_map(|k| {
            let z = 1.0 - (2.0 * k as f64 + 1.0) / n as f64;
            let (r, a) = ((1.0 - z * z).sqrt(), 2.399963 * k as f64);
            let d = [r * a.cos(), r * a.sin(), z];
            (0..p.len()).max_by(|&i, &j| kin::dot(p[i], d).total_cmp(&kin::dot(p[j], d)))
        })
        .collect();
    ix.sort_unstable();
    ix.dedup();
    ix.into_iter().map(|i| p[i]).collect()
}

fn dir(k: usize) -> [f64; 2] {
    let a = std::f64::consts::TAU * k as f64 / DIRS as f64;
    [a.cos(), a.sin()]
}

/// 가로 방향마다 가장 먼 거리
fn reach(p: &[V3]) -> [f64; DIRS] {
    std::array::from_fn(|k| {
        let n = dir(k);
        p.iter().map(|q| q[0] * n[0] + q[1] * n[1]).fold(f64::NEG_INFINITY, f64::max)
    })
}

/// 둘레 물체의 조각들을 대상의 조각들에서 가로로 gap(m) 넘게 떨어지게, 겹친 쪽만 잘라 낸 것과 남은 크기의 몫.
/// 지도의 두 물체는 가장자리가 몇 mm 겹칠 수 있다: 통째로 빼면 옮기며 쳐도 모르고(실물 2026-12-22: 튜브가 옆의 면도기 · 테이프를 두 번 밀고 감),
/// 그대로 두면 집으러 갈 길이 없다
pub fn trimmed(of: &[Vec<V3>], from: &[Vec<V3>], gap: f64) -> (Vec<Vec<V3>>, f64) {
    let t: Vec<[f64; DIRS]> = from.iter().map(|p| reach(p)).collect();
    let size = |p: &[V3]| {
        let r = reach(p);
        (0..DIRS / 4).map(|k| (r[k] + r[k + DIRS / 2]).max(1e-4) * (r[k + DIRS / 4] + r[k + 3 * DIRS / 4]).max(1e-4)).fold(f64::INFINITY, f64::min)
    };
    let (mut all, mut kept) = (0.0, 0.0);
    let mut out = vec![];
    for p in of {
        let s0 = size(p);
        all += s0;
        let mut p = p.clone();
        for t in &t {
            if p.is_empty() {
                break;
            }
            // 방향 n 에서의 틈 = p 의 가장 가까운 점 − t 의 가장 먼 점. 가장 넓은 방향으로 자르면 가장 덜 잘린다
            let r = reach(&p);
            let (k, sep) = (0..DIRS).map(|k| (k, -r[(k + DIRS / 2) % DIRS] - t[k])).max_by(|a, b| a.1.total_cmp(&b.1)).unwrap();
            if sep < gap {
                p = far(&cut(&p, dir(k), t[k] + gap), KEEP);
            }
        }
        if p.len() >= 4 {
            kept += size(&p).min(s0);
            out.push(p);
        }
    }
    (out, kept / all.max(1e-12))
}

/// 볼록 조각에서 n·x ≥ h 인 쪽(잘린 면의 점은 안팎 점을 잇는 선에서)
fn cut(p: &[V3], n: [f64; 2], h: f64) -> Vec<V3> {
    let d = |q: &V3| q[0] * n[0] + q[1] * n[1] - h;
    let (inn, out): (Vec<V3>, Vec<V3>) = p.iter().copied().partition(|q| d(q) >= 0.0);
    let mut r = inn.clone();
    for a in &inn {
        for b in &out {
            let s = d(a) / (d(a) - d(b));
            r.push(std::array::from_fn(|k| a[k] + s * (b[k] - a[k])));
        }
    }
    r
}

/// 조각을 가로로 pad(m) 부풀림
pub fn grown(p: &[V3], pad: f64) -> Vec<V3> {
    let q: Vec<V3> = p.iter().flat_map(|q| (0..8).map(move |k| { let n = dir(k * DIRS / 8); [q[0] + pad * n[0], q[1] + pad * n[1], q[2]] })).collect();
    far(&q, KEEP)
}

/// 메시를 PLY 글로(팔 틀, m): 옮기기 기록의 물체 상태
pub fn ply(t: &[[V3; 3]]) -> Vec<u8> {
    let mut b = format!("ply\nformat binary_little_endian 1.0\nelement vertex {}\nproperty float x\nproperty float y\nproperty float z\nelement face {}\nproperty list uchar int vertex_indices\nend_header\n", 3 * t.len(), t.len()).into_bytes();
    t.iter().flatten().flatten().for_each(|x| b.extend((*x as f32).to_le_bytes()));
    (0..t.len() as i32).for_each(|i| {
        b.push(3);
        (0..3).for_each(|k| b.extend((3 * i + k).to_le_bytes()));
    });
    b
}

#[cfg(test)]
mod tests {
    use super::*;

    fn block(c: [f64; 2], l: f64, w: f64) -> Vec<V3> {
        (0..8).map(|k| [c[0] + if k & 1 > 0 { l } else { -l } / 2.0, c[1] + if k & 2 > 0 { w } else { -w } / 2.0, if k & 4 > 0 { 0.03 } else { kin::DESK_Z }]).collect()
    }

    /// 겹친 끝만 잘리고, 떨어진 것은 그대로, 밑에 깔린 것은 거의 다 잘린다
    #[test]
    fn neighbours_lose_only_what_overlaps() {
        let tube = [block([0.21, 0.085], 0.20, 0.022)];
        let (far_, k) = trimmed(&[block([0.21, 0.165], 0.03, 0.08)], &tube, 0.009);
        assert!(k > 0.999 && far_[0].len() == 8);
        let (near, k) = trimmed(&[block([0.21, 0.130], 0.03, 0.08)], &tube, 0.009);
        let y = near[0].iter().map(|p| p[1]).fold(f64::INFINITY, f64::min);
        assert!((y - (0.096 + 0.009)).abs() < 1e-6 && k > 0.7 && k < 1.0, "{y} {k}");
        let (_, k) = trimmed(&[block([0.25, 0.09], 0.05, 0.05)], &tube, 0.009);
        assert!(k < 0.5, "{k}");
        let g = grown(&near[0], 0.01);
        assert!((reach(&g)[0] - reach(&near[0])[0] - 0.01).abs() < 1e-9);
    }

    /// 긴 물체는 토막마다 하나, 짧은 물체는 하나
    #[test]
    fn long_objects_are_offered_piece_by_piece() {
        let o = |l: f64, yaw: f64| {
            let (s, c) = yaw.sin_cos();
            let p: Vec<V3> = block([0.0, 0.0], l, 0.02).iter().map(|q| [0.2 + c * q[0] - s * q[1], 0.1 + s * q[0] + c * q[1], q[2]]).collect();
            Obj { c: [0.2, 0.1], yaw, len: l, wid: 0.02, top: 0.03, tris: crate::drive::geom::hull_faces(&p).unwrap(), ..Default::default() }
        };
        let long = o(0.15, 0.5);
        let cuts = slices(&long, &solid(&long, "x").unwrap());
        assert_eq!(cuts.len(), 5);
        let d: Vec<f64> = cuts.iter().map(|m| (m.center[0] - 0.2) * 0.5f64.cos() + (m.center[1] - 0.1) * 0.5f64.sin()).collect();
        assert!(d.windows(2).all(|w| (w[1] - w[0] - 0.03).abs() < 0.004), "{d:?}");
        let short = o(0.035, 0.0);
        assert_eq!(slices(&short, &solid(&short, "x").unwrap()).len(), 1);
    }

    /// 고리 메시는 속이 빈 채로 조각나고, 점만 있는 물체는 껍질이 된다
    #[test]
    fn a_ring_stays_hollow_and_points_get_a_hull() {
        let (ro, ri, n) = (0.045, 0.034, 48);
        let at = |r: f64, k: usize, z: f64| -> V3 { let a = std::f64::consts::TAU * (k % n) as f64 / n as f64; [0.3 + r * a.cos(), 0.1 + r * a.sin(), z] };
        let (z0, z1) = (kin::DESK_Z, kin::DESK_Z + 0.04);
        let mut t = vec![];
        let mut quad = |a: V3, b: V3, c: V3, d: V3| t.extend([[a, b, c], [a, c, d]]);
        for k in 0..n {
            quad(at(ro, k, z0), at(ro, k + 1, z0), at(ro, k + 1, z1), at(ro, k, z1));
            quad(at(ri, k + 1, z0), at(ri, k, z0), at(ri, k, z1), at(ri, k + 1, z1));
            quad(at(ro, k, z1), at(ro, k + 1, z1), at(ri, k + 1, z1), at(ri, k, z1));
            quad(at(ri, k, z0), at(ri, k + 1, z0), at(ro, k + 1, z0), at(ro, k, z0));
        }
        let ring = Obj { tris: t, ..Default::default() };
        let m = solid(&ring, "O1 thing").unwrap();
        // 가운데 1 cm 는 어느 조각에도 덮이지 않는다
        for p in &m.parts {
            let q: Vec<V3> = p.iter().map(|q| [q[0] - 0.3, q[1] - 0.1, q[2]]).collect();
            assert!(reach(&q).iter().any(|r| *r < -0.01), "{q:?}");
        }
        let pts = Obj { c: [0.2, 0.0], top: 0.0, outline: (0..40).map(|k| [0.02 * (k as f64).cos(), 0.01 * (k as f64).sin()]).collect(), ..Default::default() };
        let s = solid(&pts, "O2 screw").unwrap();
        assert!(s.parts.len() == 1 && s.extent[0] > 0.035 && s.extent[2] > 0.014);
        assert!(solid(&Obj::default(), "nothing").is_none());
    }

    /// 이름이 틀려도 얇고 넓으면 종이다. 휴대폰 · 상자 · 두꺼운 것은 아니다
    #[test]
    fn a_misnamed_thin_sheet_is_still_paper() {
        let o = |name: &str, wid: f64, thick: f64| Obj { name: name.into(), len: 0.106, wid, bottom: kin::DESK_Z, top: kin::DESK_Z + thick, ..Default::default() };
        assert!(sheet(&o("camera", 0.087, 0.0147)) && sheet(&o("paper", 0.03, 0.025)));
        assert!(!sheet(&o("smartphone", 0.087, 0.0147)) && !sheet(&o("camera", 0.087, 0.025)) && !sheet(&o("razor", 0.026, 0.0147)));
    }

    /// 종이 위에 떠 있게 그려진 물체는 책상까지 늘고 윗면은 그대로다. 책 위의 것은 그대로 둔다
    #[test]
    fn what_lies_on_paper_stands_on_the_desk() {
        let z = kin::DESK_Z;
        let base = |name: &str| Obj { id: 1, name: name.into(), c: [0.25, 0.0], len: 0.2, wid: 0.15, top: z + 0.018, bottom: z, ..Default::default() };
        let pen = Obj { id: 2, name: "pen".into(), c: [0.28, 0.02], len: 0.1, wid: 0.01, top: z + 0.028, bottom: z + 0.018, tris: vec![[[0.0, 0.0, z + 0.018], [0.0, 0.0, z + 0.028], [0.0, 0.0, z + 0.023]]], ..Default::default() };
        for (name, want) in [("paper", [0.0, 0.028, 0.014]), ("book", [0.018, 0.028, 0.023])] {
            let mut v = [base(name), pen.clone()];
            ground(&mut v);
            assert!((v[1].bottom - z - want[0]).abs() < 1e-9 && v[1].top == pen.top && (0..3).all(|k| (v[1].tris[0][k][2] - z - want[k]).abs() < 1e-9), "{name} {:?}", v[1]);
        }
    }
}
