//! 팔이 옮긴 물체의 지도를 녹화 하나로 채점한다: `pam-arm carried <녹화.mmf> <기억 폴더>...`
//!
//! 정답은 녹화의 사진과 센서 깊이에서 따로 낸다: 쥐기 전과 놓은 뒤의 모든 장면으로 그 자리를 위에서 본 사진(색 · 높이)을 만들고, 쥐기 전 물체의
//! 모습이 놓은 뒤 사진의 어디에 어느 각으로 맞는지 찾는다. 지도가 쓰는 분할 · 기억 · 맞추기는 보지 않는다. 덜 보였거나 맞지 않으면
//! 그 옮김의 자리는 채점하지 않는다(번호 · 이름 · 유령은 센다).
//! 지도 쪽은 `ondevice --stream <녹화> --no-drop` 이 쓴 `map_timeline.csv` · `frames.csv` 만 읽는다.
mod puts;

use serde_json::{json, Value};
use std::collections::{HashMap, HashSet};
use std::path::Path;

pub const HELP: &str = "pam-arm carried <recording.mmf> <memory folder>... [--json <file>] [--shots <folder>]
pam-arm carried --sum <json>...
pam-arm carried --find <motion traces folder> <saved map folder>...      list of put-downs with the place before and after, one JSON line each
pam-arm carried --puts <list> [--with <name>=<json>]... [--json <file>]   where each way of moving the object along says it stands, against the camera
  scores the map after each object the arm put down in a recording (docs/dynamic_bench.md): place, height, ghosts, split records, id, name
  memory folder: written by  ondevice --stream <recording.mmf> --no-drop --floor-z -0.015 ... --out <folder>
  --shots: pictures of each object before and after, as the reference sees them
  --sum: one table over the --json files, one column per memory folder in their order";

/// 위에서 본 사진 칸(m)과 한 변의 칸 수: 놓은 자리 둘레 30 cm
const CELL: f64 = 0.002;
const SIDE: usize = 150;
/// 책상에서 이만큼(m) 넘게 솟은 것이 물체(얇은 매트 5 mm 는 바닥). 첫 높이에서 못 찾으면 다음 높이(납작하게 눌린 튜브).
/// 높은 물체는 제 높이의 LOWER 몫 위만: 닿아 있는 낮은 물체와 갈림
const ABOVE: [f64; 2] = [0.010, 0.0075];
const LOWER: f64 = 0.4;
/// 덩어리 가장자리 가운데 못 본 칸과 닿은 몫이 이보다 크면 일부만 본 것
const CUT_OFF: f64 = 0.42;
/// 물체로 볼 덩어리의 칸 수(6 cm²: 집게 자국 · 깊이 얼룩은 아님)
const BLOB: usize = 150;
/// 놓은 뒤 이 시간(초)부터, 다음에 쥐기 이만큼(초) 전까지
const AFTER: f64 = 0.5;
const BEFORE: f64 = 2.5;
/// 옛 모습이 새 자리에서 맞은 것으로 보는 평균 어긋남(색 · 높이, 0–1)의 상한 · 새 사진에 보인 몫의 하한
const FIT_MAX: f64 = 0.52;
const FIT_SEEN: f64 = 0.4;
/// 쥔 기록이 쥐기 전 물체 둘레에 있었다고 볼 거리(m)
const REACH: f64 = 0.05;
/// 놓은 자리와 다음에 쥔 자리가 이 안이면(m) 같은 물체를 다시 쥔 것
const SAME_THING: f64 = 0.07;
/// 길쭉한 물체(긴 변 / 짧은 변)와, 그 가운데가 정의에 따라 다를 수 있는 거리(m)
const LONG: f64 = 2.5;
const DEFN: f64 = 0.025;
/// 맞은 자리로 보는 오차(m)
const OK: f64 = 0.01;
/// 놓은 뒤 채점하는 시각(초)
const AT: [f64; 3] = [2.0, 5.0, 10.0];
/// 맞아 있던 시간의 몫을 재는 길이(초)
const SPAN: f64 = 20.0;

type V3 = [f64; 3];

/// 한 번 쥐었다 놓음
struct Hold {
    t0: f64,
    t1: f64,
    /// 쥔 · 놓은 순간 집게 끝(세계)과 그 사이 돈 각(rad)
    from: V3,
    to: V3,
    turn: f64,
    /// 쥐기 전 물체 가운데(위에서 본 자리)와 긴 변의 절반
    old: Option<([f64; 2], f64)>,
    /// 놓인 물체 가운데 · 오른 높이(놓인 뒤 − 쥐기 전)
    new: Option<([f64; 2], f64)>,
    /// 맞춤: 어긋남 · 보인 몫 · 돈 각(도)
    fit: [f64; 3],
    /// 쥐기 전에 일부만 본 몫
    cut: f64,
    /// 쥐기 전 덩어리의 긴 변 / 짧은 변
    long: f64,
    /// 그 긴 변의 방향(도, 위에서 본 x 축에서)
    along: f64,
    /// 자리를 채점하지 않은 까닭. 넘어진 것(tipped)이 여기 숨지 않게 따로 센다
    skip: Option<&'static str>,
}

/// 위에서 본 사진: 칸마다 본 점 수 · 색 합 · 높이 합
struct Top {
    lo: [f64; 2],
    px: Vec<(u32, [f32; 3], f32)>,
}

impl Top {
    fn new(c: &V3) -> Top {
        Top { lo: [0, 1].map(|k| c[k] - 0.5 * SIDE as f64 * CELL), px: vec![Default::default(); SIDE * SIDE] }
    }
    fn at(&self, p: [f64; 2]) -> Option<usize> {
        let c = [0, 1].map(|k| ((p[k] - self.lo[k]) / CELL).floor());
        c.iter().all(|x| *x >= 0.0 && *x < SIDE as f64).then(|| c[1] as usize * SIDE + c[0] as usize)
    }
    fn mid(&self, i: usize) -> [f64; 2] {
        [self.lo[0] + ((i % SIDE) as f64 + 0.5) * CELL, self.lo[1] + ((i / SIDE) as f64 + 0.5) * CELL]
    }
    fn eat(&mut self, p: &V3, rgb: [u8; 3]) {
        if let Some(i) = self.at([p[0], p[1]]) {
            let c = &mut self.px[i];
            c.0 += 1;
            (0..3).for_each(|k| c.1[k] += rgb[k] as f32);
            c.2 += p[2] as f32;
        }
    }
    /// 칸의 (색, 높이)
    fn see(&self, i: usize) -> Option<([f64; 3], f64)> {
        let c = &self.px[i];
        (c.0 >= 3).then(|| (c.1.map(|x| x as f64 / c.0 as f64), c.2 as f64 / c.0 as f64))
    }

    /// at 에서 가장 가까운, 책상에서 솟은 덩어리의 칸
    fn blob(&self, at: &V3, desk: f64) -> Vec<usize> {
        let b = ABOVE.iter().map(|a| self.above(at, desk + a)).find(|b| !b.is_empty()).unwrap_or_default();
        // 집게가 문 자리 둘레 3 cm 의 높이
        let mut z: Vec<f64> = b.iter().filter(|&&i| { let p = self.mid(i); (p[0] - at[0]).hypot(p[1] - at[1]) < 0.03 }).filter_map(|&i| self.see(i)).map(|c| c.1).collect();
        z.sort_by(f64::total_cmp);
        let low = z.get(z.len() * 9 / 10).map_or(0.0, |t| LOWER * (t - desk));
        if low > ABOVE[0] { self.above(at, desk + low) } else { b }
    }

    /// 덩어리의 가장자리가 못 본 자리와 닿은 몫
    fn cut_off(&self, blob: &[usize]) -> f64 {
        let set: HashSet<usize> = blob.iter().copied().collect();
        let (mut edge, mut blind) = (0, 0);
        for i in blob.iter().flat_map(|&i| [i.wrapping_sub(1), i + 1, i.wrapping_sub(SIDE), i + SIDE]).filter(|i| !set.contains(i)) {
            edge += 1;
            blind += self.px.get(i).is_none_or(|c| c.0 < 3) as usize;
        }
        blind as f64 / edge.max(1) as f64
    }

    fn above(&self, at: &V3, z0: f64) -> Vec<usize> {
        let mut left: HashSet<usize> = (0..self.px.len()).filter(|&i| self.see(i).is_some_and(|c| c.1 > z0)).collect();
        let mut best = (f64::MAX, vec![]);
        while let Some(&s) = left.iter().next() {
            left.remove(&s);
            let mut blob = vec![s];
            let mut k = 0;
            while k < blob.len() {
                let (x, y) = ((blob[k] % SIDE) as i64, (blob[k] / SIDE) as i64);
                k += 1;
                for (dx, dy) in [(1, 0), (-1, 0), (0, 1), (0, -1)] {
                    let (u, v) = (x + dx, y + dy);
                    if u >= 0 && v >= 0 && u < SIDE as i64 && v < SIDE as i64 && left.remove(&((v * SIDE as i64 + u) as usize)) {
                        blob.push((v * SIDE as i64 + u) as usize);
                    }
                }
            }
            let d = blob.iter().map(|&i| self.mid(i)).map(|p| (p[0] - at[0]).hypot(p[1] - at[1])).fold(f64::MAX, f64::min);
            if blob.len() >= BLOB && d < best.0 {
                best = (d, blob);
            }
        }
        if best.0 < 0.03 { best.1 } else { vec![] }
    }
}

/// 옛 사진의 덩어리가 새 사진의 어디에 있나: at 을 중심으로 돌고 옮긴 자세를 색과 높이로 찾음. 답: (자세, 어긋남, 보인 몫)
fn find(old: &Top, blob: &[usize], c: [f64; 2], new: &Top, guess: ([f64; 2], f64)) -> (([f64; 2], f64), f64, f64) {
    // 덩어리와 그 둘레 세 칸(가장자리가 자리를 정함)
    let mut near: HashSet<usize> = HashSet::new();
    for &i in blob {
        for dy in -3i64..=3 {
            for dx in -3i64..=3 {
                let (x, y) = ((i % SIDE) as i64 + dx, (i / SIDE) as i64 + dy);
                if x >= 0 && y >= 0 && x < SIDE as i64 && y < SIDE as i64 {
                    near.insert(y as usize * SIDE + x as usize);
                }
            }
        }
    }
    let mut near: Vec<usize> = near.into_iter().collect();
    near.sort_unstable();
    let pts: Vec<([f64; 2], [f64; 3], f64)> = near.iter().step_by(near.len().div_ceil(900).max(1)).filter_map(|&i| old.see(i).map(|s| ([old.mid(i)[0] - c[0], old.mid(i)[1] - c[1]], s.0, s.1))).collect();
    let cost = |d: [f64; 2], yaw: f64| {
        let (s, k) = yaw.sin_cos();
        let got: Vec<_> = pts.iter().filter_map(|(p, rgb, z)| {
            let q = [k * p[0] - s * p[1] + d[0], s * p[0] + k * p[1] + d[1]];
            new.at(q).and_then(|i| new.see(i)).map(|(r2, z2)| (rgb, r2, z - z2))
        }).collect();
        // 자동 노출이 바꾼 밝기는 전체 비로 맞춤
        let gain = got.iter().map(|g| g.0.iter().sum::<f64>()).sum::<f64>() / got.iter().map(|g| g.1.iter().sum::<f64>()).sum::<f64>().max(1.0);
        let gain = gain.clamp(0.7, 1.4);
        let n = got.len();
        let sum: f64 = got.iter().map(|(a, b, dz)| {
            let dc = (0..3).map(|i| (a[i] - gain * b[i]).abs()).sum::<f64>() / 3.0;
            0.5 * (dc / 60.0).min(1.0) + 0.5 * (dz.abs() / 0.010).min(1.0)
        }).sum();
        let seen = n as f64 / pts.len().max(1) as f64;
        // 덜 보인 자리는 맞은 것이 아니라 모르는 것: 반쯤 어긋난 것으로 침
        (if n == 0 { 1.0 } else { (sum + 0.5 * (pts.len() - n) as f64) / pts.len() as f64 }, seen, if n == 0 { 1.0 } else { sum / n as f64 })
    };
    let mut best = (cost(guess.0, guess.1), guess);
    for (r, dr, a, da) in [(10, 0.004, 9, 4.0f64), (3, 0.002, 4, 1.5), (2, 0.001, 3, 0.5)] {
        let from = best.1;
        for ia in -a..=a {
            for ix in -r..=r {
                for iy in -r..=r {
                    let at = ([from.0[0] + ix as f64 * dr, from.0[1] + iy as f64 * dr], from.1 + (ia as f64 * da).to_radians());
                    let v = cost(at.0, at.1);
                    if v.0 < best.0.0 {
                        best = (v, at);
                    }
                }
            }
        }
    }
    (best.1, best.0.2, best.0.1)
}

/// 녹화 → 옮김마다 정답
fn truth(stream: &Path, shots: Option<&Path>) -> Result<Vec<Hold>, String> {
    let open = || std::fs::File::open(stream).map(|f| slam::stream::Reader::new(std::io::BufReader::with_capacity(1 << 20, f))).map_err(|e| format!("{}: {e}", stream.display()));
    // 첫 바퀴: 쥔 때와 책상 높이만
    let mut holds: Vec<Hold> = vec![];
    let mut open_hold = false;
    let mut r = open()?;
    let mut end = 0.0;
    let mut desk: HashMap<i32, u64> = HashMap::new();
    while let Some(f) = r.recv() {
        if f.width == 0 {
            continue;
        }
        end = f.t;
        points(&f, 16, &mut |p, _| if (p[2] - kin::DESK_Z).abs() < 0.01 { *desk.entry((p[2] * 1e3).floor() as i32).or_insert(0) += 1 });
        match &f.grasp {
            Some(g) => {
                let g = g.t.map(|x| x as f64);
                let p = world(&f.pose, &[g[3], g[7], g[11]]);
                if !open_hold {
                    holds.push(Hold { t0: f.t, t1: f.t, from: p, to: p, turn: 0.0, old: None, new: None, fit: [1.0, 0.0, 0.0], cut: 0.0, long: 1.0, along: 0.0, skip: Some("not seen before the grasp") });
                    open_hold = true;
                }
                let h = holds.last_mut().unwrap();
                // 물체 틀의 x 축(쥔 순간 세계 x)이 지금 가리키는 쪽
                let q = world(&f.pose, &[g[3] + g[0], g[7] + g[4], g[11] + g[8]]);
                (h.t1, h.to, h.turn) = (f.t, p, (q[1] - p[1]).atan2(q[0] - p[0]));
            }
            None => open_hold = false,
        }
    }
    let desk = desk.iter().max_by_key(|x| (*x.1, *x.0)).map(|x| (*x.0 as f64 + 0.5) * 1e-3).ok_or("the recording has no depth")?;
    // 옮김 k 앞뒤로 본 때: (앞 놓음 + AFTER, 쥠 − BEFORE) · (놓음 + AFTER, 다음 쥠 − BEFORE)
    let n = holds.len();
    let win: Vec<(f64, f64, V3)> = (0..n)
        .flat_map(|k| {
            // 앞: 마지막으로 이 물체 둘레를 건드린 뒤부터
            let near = |q: &Hold| [q.from, q.to].iter().any(|p| (p[0] - holds[k].from[0]).hypot(p[1] - holds[k].from[1]) < 0.12);
            let (a, b) = (holds[..k].iter().rev().find(|q| near(q)).map_or(f64::MIN, |q| q.t1 + AFTER), if k + 1 < n { holds[k + 1].t0 - BEFORE } else { end });
            [(a, holds[k].t0 - BEFORE, holds[k].from), (holds[k].t1 + AFTER, b, holds[k].to)]
        })
        .collect();
    let mut got: Vec<Top> = win.iter().map(|w| Top::new(&w.2)).collect();
    let mut r = open()?;
    while let Some(f) = r.recv() {
        let on: Vec<usize> = (0..win.len()).filter(|&i| f.width > 0 && f.t >= win[i].0 && f.t <= win[i].1).collect();
        if !on.is_empty() {
            points(&f, 2, &mut |p, rgb| on.iter().for_each(|&i| got[i].eat(&p, rgb)));
        }
    }
    for n in 0..holds.len() {
        let g = &got[2 * n..2 * n + 2];
        // 앞서 이 자리에 놓은 물체를 다시 쥔 것이면 그때 잰 가운데를 이어 씀(옮기는 사이에는 물체의 한쪽만 보일 때가 많다)
        let before = holds[..n].iter().rev().find(|q| (q.to[0] - holds[n].from[0]).hypot(q.to[1] - holds[n].from[1]) < SAME_THING).and_then(|q| q.new).map(|x| x.0);
        let h = &mut holds[n];
        let [old, new] = g else { continue };
        let blob = old.blob(&h.from, desk);
        if blob.is_empty() {
            continue;
        }
        let ps: Vec<[f64; 2]> = blob.iter().map(|&i| old.mid(i)).collect();
        let side = |a: usize, q: f64| { let mut v: Vec<f64> = ps.iter().map(|p| p[a]).collect(); v.sort_by(f64::total_cmp); v[((v.len() - 1) as f64 * q) as usize] };
        let c = [0, 1].map(|a| 0.5 * (side(a, 0.05) + side(a, 0.95)));
        let half = 0.5 * (side(0, 0.95) - side(0, 0.05)).hypot(side(1, 0.95) - side(1, 0.05));
        h.old = Some((c, half));
        // 집게와 함께 갔다면 있을 자리에서 시작
        let (s, k) = h.turn.sin_cos();
        let v = [c[0] - h.from[0], c[1] - h.from[1]];
        let guess = ([h.to[0] + k * v[0] - s * v[1], h.to[1] + s * v[0] + k * v[1]], h.turn);
        let (at, miss, seen) = find(old, &blob, c, new, guess);
        h.cut = old.cut_off(&blob);
        (h.long, h.along) = aspect(&ps);
        let c0 = before.unwrap_or(c);
        h.old = Some((c0, half));
        h.fit = [miss, seen, at.1.to_degrees()];
        if let Some(d) = shots {
            let (s, k) = at.1.sin_cos();
            let there: Vec<usize> = blob.iter().filter_map(|&i| {
                let p = old.mid(i);
                let v = [p[0] - c[0], p[1] - c[1]];
                new.at([k * v[0] - s * v[1] + at.0[0], s * v[0] + k * v[1] + at.0[1]])
            }).collect();
            let name = stream.file_stem().unwrap_or_default().to_string_lossy();
            shot(&d.join(format!("{name}_{n}.png")), &[(old, &blob), (new, &there)], desk)?;
        }
        // 높이: 맞은 자리에서 겹친 칸끼리(가장자리를 뺀 높은 쪽)
        let (s, k) = at.1.sin_cos();
        let mut dz: Vec<f64> = blob.iter().filter_map(|&i| {
            let p = old.mid(i);
            let v = [p[0] - c[0], p[1] - c[1]];
            Some(new.see(new.at([k * v[0] - s * v[1] + at.0[0], s * v[0] + k * v[1] + at.0[1]])?)?.1 - old.see(i)?.1)
        }).collect();
        dz.sort_by(f64::total_cmp);
        // 놓은 자리의 덩어리 높이가 쥐기 전과 다르면 넘어졌거나 섰다
        let tall = |t: &Top, b: &[usize]| { let mut z: Vec<f64> = b.iter().filter_map(|&i| t.see(i)).map(|c| c.1 - desk).collect(); z.sort_by(f64::total_cmp); z.get(z.len() * 9 / 10).copied() };
        let (was, now) = (tall(old, &blob), tall(new, &new.blob(&h.to, desk)));
        let whole = h.cut <= if before.is_some() || h.long < LONG { CUT_OFF } else { 0.5 * CUT_OFF };
        h.skip = match (was, now) {
            _ if !whole => Some("only part of it was seen before"),
            _ if seen < FIT_SEEN => Some("not seen after"),
            (Some(a), Some(b)) if miss > FIT_MAX && (b / a.max(1e-3) - 1.0).abs() > 0.3 => Some("tipped"),
            _ if miss > FIT_MAX => Some("its look before was not found after"),
            _ => None,
        };
        if h.cut <= if before.is_some() || h.long < LONG { CUT_OFF } else { 0.5 * CUT_OFF } && miss <= FIT_MAX && seen >= FIT_SEEN && !dz.is_empty() {
            let v = [c0[0] - c[0], c0[1] - c[1]];
            h.new = Some(([k * v[0] - s * v[1] + at.0[0], s * v[0] + k * v[1] + at.0[1]], dz[dz.len() / 2]));
        }
    }
    Ok(holds)
}

/// 점 퍼짐의 긴 쪽 / 짧은 쪽, 긴 쪽의 방향(도)
fn aspect(p: &[[f64; 2]]) -> (f64, f64) {
    let n = p.len() as f64;
    let m = [0, 1].map(|k| p.iter().map(|q| q[k]).sum::<f64>() / n);
    let v = |i: usize, j: usize| p.iter().map(|q| (q[i] - m[i]) * (q[j] - m[j])).sum::<f64>() / n;
    let (t, d) = (0.5 * (v(0, 0) + v(1, 1)), (0.25 * (v(0, 0) - v(1, 1)).powi(2) + v(0, 1).powi(2)).sqrt());
    (((t + d) / (t - d).max(1e-12)).sqrt(), (0.5 * (2.0 * v(0, 1)).atan2(v(0, 0) - v(1, 1))).to_degrees())
}

/// 확인용 그림: 쥐기 전 · 놓은 뒤마다 위에서 본 색과 높이(책상 ~ +50 mm), 물체로 본 칸의 가장자리는 빨강
fn shot(to: &Path, of: &[(&Top, &[usize])], desk: f64) -> Result<(), String> {
    let mut im = image::RgbImage::new((SIDE * of.len() * 4) as u32, SIDE as u32 * 2);
    for (n, (t, blob)) in of.iter().enumerate() {
        let set: HashSet<usize> = blob.iter().copied().collect();
        for i in 0..SIDE * SIDE {
            let Some((c, z)) = t.see(i) else { continue };
            let edge = set.contains(&i) && [1, SIDE].iter().any(|d| !set.contains(&(i + d)) || !set.contains(&i.wrapping_sub(*d)));
            let g = ((z - desk) / 0.05 * 255.0).clamp(0.0, 255.0) as u8;
            for (k, px) in [c.map(|x| x as u8), [g; 3]].into_iter().enumerate() {
                let (x, y) = (2 * ((2 * n + k) * SIDE + i % SIDE), 2 * (SIDE - 1 - i / SIDE));
                for (dx, dy) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                    im.put_pixel((x + dx) as u32, (y + dy) as u32, image::Rgb(if edge { [255, 0, 0] } else { px }));
                }
            }
        }
    }
    im.save(to).map_err(|e| format!("{}: {e}", to.display()))
}

fn world(t: &[f64; 12], c: &V3) -> V3 {
    [0, 1, 2].map(|i| t[4 * i] * c[0] + t[4 * i + 1] * c[1] + t[4 * i + 2] * c[2] + t[4 * i + 3])
}

/// 장면의 깊이 점(세계)과 색. 로봇 화소와 그 둘레 8 화소는 뺀다
fn points(f: &slam::stream::OutFrame, step: usize, put: &mut dyn FnMut(V3, [u8; 3])) {
    let (w, h) = (f.width as usize, f.height as usize);
    let own = |x: i64, y: i64| x >= 0 && y >= 0 && (x as usize) < w && (y as usize) < h && !f.self_mask.is_empty() && slam::stream::self_px(&f.self_mask, y as usize * w + x as usize);
    for y in (0..h).step_by(step) {
        for x in (0..w).step_by(step) {
            let i = y * w + x;
            let z = f.depth[i] as f64 / f.depth_per_m as f64;
            if !(0.12..0.8).contains(&z) || [(0, 0), (8, 0), (-8, 0), (0, 8), (0, -8)].iter().any(|d| own(x as i64 + d.0, y as i64 + d.1)) {
                continue;
            }
            put(world(&f.pose, &[(x as f64 - f.cx) / f.fx * z, (y as f64 - f.cy) / f.fy * z, z]), [0, 1, 2].map(|k| f.color[3 * i + k]));
        }
    }
}

/// 지도의 한때: 살아 있는 물체들
struct Rec {
    id: u32,
    p: V3,
    name: String,
    moving: bool,
}
type Snap = (f64, Vec<Rec>);

fn timeline(mem: &Path) -> Result<Vec<Snap>, String> {
    let read = |n: &str| std::fs::read_to_string(mem.join(n)).map_err(|e| format!("{}: {e}", mem.join(n).display()));
    let t: HashMap<usize, f64> = read("frames.csv")?.lines().skip(1).filter_map(|l| { let c: Vec<&str> = l.split(',').collect(); Some((c.first()?.parse().ok()?, c.get(2)?.parse().ok()?)) }).collect();
    let mut out: Vec<Snap> = vec![];
    for l in read("map_timeline.csv")?.lines().skip(1) {
        let c: Vec<&str> = l.split(',').collect();
        let Some(&t) = c[0].parse().ok().and_then(|k: usize| t.get(&k)) else { continue };
        if out.last().is_none_or(|s| s.0 != t) {
            out.push((t, vec![]));
        }
        let x = |i: usize| c.get(i).and_then(|v| v.parse::<f64>().ok());
        if let (Some(id), Some(a), Some(b), Some(z)) = (c.get(1).and_then(|v| v.parse().ok()), x(2), x(3), x(4)) {
            // 지도의 z 는 책상(kin::DESK_Z)이 0
            out.last_mut().unwrap().1.push(Rec { id, p: [a, b, z + kin::DESK_Z], name: c.get(5).unwrap_or(&"").to_string(), moving: c.get(6) == Some(&"1") });
        }
    }
    Ok(out)
}

fn xy(a: &V3, b: &V3) -> f64 {
    (a[0] - b[0]).hypot(a[1] - b[1])
}

fn score(holds: &[Hold], tl: &[Snap], end: f64) -> Vec<Value> {
    let at = |t: f64| tl.iter().rev().find(|s| s.0 <= t).map_or(&[][..], |s| &s.1);
    let d1 = |x: f64| (x * 1e4).round() / 10.0;
    let first: HashMap<u32, f64> = tl.iter().rev().flat_map(|s| s.1.iter().map(|r| (r.id, s.0))).collect();
    let mut rows = vec![];
    for (k, h) in holds.iter().enumerate() {
        let stop = holds.get(k + 1).map_or(end, |n| n.t0 - 0.2);
        // 쥔 물체의 번호: 쥔 동안 움직인다고 적힌 것, 없으면(놓은 뒤에야 옮김) 놓은 뒤 새 자리에 있으면서 쥐기 전에도 있던 것
        let held = tl.iter().filter(|s| s.0 >= h.t0 && s.0 <= h.t1 + 0.1).flat_map(|s| &s.1).find(|r| r.moving && r.id < 1 << 30).map(|r| r.id);
        let near = |s: &[Rec], c: &V3| s.iter().filter(|r| xy(&r.p, c) < 0.05).min_by(|a, b| xy(&a.p, c).total_cmp(&xy(&b.p, c))).map(|r| r.id);
        let flat = |p: [f64; 2]| [p[0], p[1], 0.0];
        let old = h.old.map_or(h.from, |p| flat(p.0));
        // 조각이 겹쳐 있으면 가장 가까운 것이 곧 합쳐져 없어질 조각일 수 있다: 쥐었다고 한 것이 그 자리에 있었으면 그것
        let there = held.filter(|i| at(h.t0 - 1e-3).iter().any(|r| r.id == *i && xy(&r.p, &old) < REACH));
        let id = there.or(near(at(h.t0 - 1e-3), &old)).or(held);
        // 높이는 지도의 쥐기 전 높이에서 진짜로 오른 만큼(물체 가운데 높이는 옆면을 얼마나 보았나에 달려 정답을 정할 수 없다)
        let z0 = id.and_then(|id| at(h.t0 - 1e-3).iter().find(|r| r.id == id).map(|r| r.p));
        let new = h.new;
        // 자리 오차. 길쭉한 물체의 납작한 끝은 깊이에 안 잡히고 지도도 그 물체를 한쪽 끝부터 알아 가므로, 긴 변 방향은 DEFN 을 넘은 몫만
        let off = |p: &V3, n: [f64; 2]| {
            let d = [p[0] - n[0], p[1] - n[1]];
            if h.long < LONG {
                return (d[0].hypot(d[1]), None);
            }
            let (s, c) = (h.along + h.fit[2]).to_radians().sin_cos();
            let (a, b) = (d[0] * c + d[1] * s, d[1] * c - d[0] * s);
            ((a.abs() - DEFN).max(0.0).hypot(b), Some([a, b].map(|x| (x * 1e4).round() / 10.0)))
        };
        let err = |t: f64| Some((id?, new?)).and_then(|(id, n)| at(t).iter().find(|r| r.id == id).map(|r| (off(&r.p, n.0).0, z0.map(|z| r.p[2] - z[2] - n.1))));
        // 봐주는 것 없이 가로 거리. 가운데의 정의가 지도와 정답에서 다른 만큼은 쥐기 전의 차이를 함께 돌려 뺀다
        let goal2 = z0.zip(new).map(|(z, n)| { let ((s, c), d) = (h.fit[2].to_radians().sin_cos(), [z[0] - old[0], z[1] - old[1]]); [n.0[0] + c * d[0] - s * d[1], n.0[1] + s * d[0] + c * d[1]] });
        let full = |t: f64| Some((id?, goal2?)).and_then(|(id, g)| at(t).iter().find(|r| r.id == id).map(|r| d1((r.p[0] - g[0]).hypot(r.p[1] - g[1]))));
        // 볼 시간이 있었는데 그 번호가 지도에 없으면 잃은 것
        let gone = |t: f64| id.is_some_and(|id| t <= stop && at(t).iter().all(|r| r.id != id));
        // 튀는 거리: 놓은 직후 지도의 자리 → 마지막 자리. 시간표가 축마다 5 mm 안의 바뀜은 적지 않는다
        let just = tl.iter().filter(|s| s.0 > h.t1 && s.0 < stop).find_map(|s| s.1.iter().find(|r| Some(r.id) == id && !r.moving)).map(|r| r.p);
        let jump = just.and_then(|a| at(stop).iter().find(|r| Some(r.id) == id).map(|r| [d1(xy(&r.p, &a)), d1(r.p[2] - a[2])]));
        let split = |t: f64| Some((id?, new?)).and_then(|(id, n)| at(t).iter().find(|r| r.id == id).and_then(|r| off(&r.p, n.0).1));
        // 놓은 뒤 지도가 바뀐 때마다: (때, 자리 오차, 높이 오차)
        let mut ts: Vec<f64> = vec![h.t1 + 0.1];
        ts.extend(tl.iter().map(|s| s.0).filter(|&t| t > h.t1 + 0.1 && t < stop));
        let hist: Vec<(f64, Option<(f64, Option<f64>)>)> = ts.iter().map(|&t| (t, err(t))).collect();
        let since = |ok: &dyn Fn(&(f64, Option<f64>)) -> bool| {
            let bad = hist.iter().rposition(|x| !x.1.as_ref().is_some_and(ok));
            new.and_then(|_| match bad { None => Some(0.0), Some(i) => hist.get(i + 1).map(|x| x.0 - h.t1) })
        };
        let span = SPAN.min(stop - h.t1);
        let good = hist.iter().enumerate().map(|(i, x)| {
            let b = hist.get(i + 1).map_or(stop, |y| y.0).min(h.t1 + span);
            if x.1.is_some_and(|e| e.0 <= OK && e.1.is_some_and(|z| z.abs() <= OK)) { (b - x.0).max(0.0) } else { 0.0 }
        }).sum::<f64>() / span;
        let last = at(stop);
        let goal = new.map_or(h.to, |p| flat(p.0));
        // 쥔 뒤에 생긴 다른 기록: 옛 자리 것은 유령, 새 자리 것은 갈라진 것
        let extra = |s: &[Rec], c: &V3, not: &V3, r0: f64| s.iter().filter(|r| Some(r.id) != id && first[&r.id] >= h.t0 && r.id < 1 << 30 && xy(&r.p, c) < r0 && xy(&r.p, c) <= xy(&r.p, not)).count();
        let r0 = h.old.map_or(0.05, |p| p.1.clamp(0.03, 0.08));
        let most = |c: &V3, not: &V3, r: f64| hist.iter().map(|x| extra(at(x.0), c, not, r)).max().unwrap_or(0);
        let name = |t: f64| id.and_then(|id| at(t).iter().find(|r| r.id == id).map(|r| r.name.clone())).filter(|n| !n.is_empty());
        let n0 = name(h.t0 - 1e-3);
        let there = id.is_some_and(|id| last.iter().any(|r| r.id == id && xy(&r.p, &goal) < 0.05));
        let parts = [h.t1 + AT[0], h.t1 + AT[1], stop].map(|t| if t <= stop { split(t) } else { None });
        let mm = |e: Option<(f64, Option<f64>)>| e.map(|e| json!([d1(e.0), e.1.map(d1)]));
        rows.push(json!({
            "t0": h.t0, "t1": h.t1, "watched_s": stop - h.t1, "id": id, "held_id": held, "name": n0, "name_end": name(stop),
            "old": h.old.map(|p| p.0), "old_mm": z0.map(|z| (xy(&z, &old) * 1e4).round() / 10.0), "new": new.map(|p| p.0), "rise_mm": new.map(|p| (p.1 * 1e4).round() / 10.0), "fit": h.fit, "cut_off": h.cut, "long": h.long, "along_deg": h.along, "scored": new.is_some() && id.is_some(),
            "put_mm": mm(tl.iter().map(|s| s.0).find(|&t| t > h.t1 + 0.03).filter(|&t| t < stop).and_then(err)), "at_mm": AT.map(|a| mm(if h.t1 + a < stop { err(h.t1 + a) } else { None })), "end_mm": mm(err(stop)),
            "along_across_mm": parts, "skip": h.skip, "jump_mm": jump, "full_mm": {"put": just.zip(goal2).map(|(p, g)| d1((p[0] - g[0]).hypot(p[1] - g[1]))), "at": AT.map(|a| if h.t1 + a < stop { full(h.t1 + a) } else { None }), "end": full(stop)},
            "lost": {"at": AT.map(|a| h.t1 + a < stop && gone(h.t1 + a)), "end": gone(stop)},
            "xy_s": since(&|e| e.0 <= OK), "z_s": since(&|e| e.1.is_some_and(|z| z.abs() <= OK)), "good": good,
            "same_id": there, "ghosts": extra(last, &old, &goal, r0), "ghosts_most": most(&old, &goal, r0),
            "splits": extra(last, &goal, &old, r0), "splits_most": most(&goal, &old, r0),
            "same_name": n0.is_some() && n0 == name(stop)}));
    }
    rows
}

/// 여러 녹화의 줄을 하나로: 자리는 채점한 옮김, 나머지는 번호를 안 옮김 전부
pub fn sum(rows: &[&Value]) -> Value {
    let known: Vec<&&Value> = rows.iter().filter(|r| r["id"].is_u64()).collect();
    let sc: Vec<&&Value> = known.iter().filter(|r| r["scored"] == json!(true)).copied().collect();
    let med = |mut v: Vec<f64>| { v.sort_by(f64::total_cmp); v.get(v.len() / 2).copied() };
    let col = |f: &dyn Fn(&Value) -> Option<f64>| sc.iter().filter_map(|r| f(r)).collect::<Vec<_>>();
    let share = |v: Vec<f64>| (!v.is_empty()).then(|| v.iter().filter(|x| x.abs() <= OK * 1e3).count() as f64 / v.len() as f64);
    let abs = |v: Vec<f64>| v.into_iter().map(f64::abs).collect::<Vec<_>>();
    let yes = |k: &str| known.iter().filter(|r| r[k] == json!(true)).count();
    let tot = |k: &str| known.iter().filter_map(|r| r[k].as_u64()).sum::<u64>();
    // 잃은 물체의 오차는 끝없이 큰 것으로: 잃을수록 수치가 좋아지면 안 된다
    let bad = |lost: &Value, v: &Value| if lost == &json!(true) { Some(f64::INFINITY) } else { v.as_f64() };
    let line = |f: &dyn Fn(&Value) -> [Value; 3]| { let c = |k: usize| col(&|r| { let v = f(r); bad(&v[2], if k == 2 { &v[1] } else { &v[0][k] }) }); json!({"xy_mm": med(c(0)), "z_mm": med(abs(c(1))), "xy_ok": share(c(0)), "z_ok": share(c(1)), "full_mm": med(c(2)), "full_ok": share(c(2)), "n": c(0).len()}) };
    let at = |i: usize| move |r: &Value| [r["at_mm"][i].clone(), r["full_mm"]["at"][i].clone(), r["lost"]["at"][i].clone()];
    let jump = |k: usize| known.iter().filter_map(|r| r["jump_mm"][k].as_f64()).map(f64::abs).collect::<Vec<_>>();
    let mut skipped: std::collections::BTreeMap<String, usize> = Default::default();
    rows.iter().filter(|r| r["scored"] != json!(true)).for_each(|r| *skipped.entry(r["skip"].as_str().unwrap_or("the map did not know it").into()).or_default() += 1);
    let mut out = json!({"moves": rows.len(), "known": known.len(), "scored": sc.len(),
           "put": line(&|r| [r["put_mm"].clone(), r["full_mm"]["put"].clone(), json!(false)]), "s2": line(&at(0)), "s5": line(&at(1)), "s10": line(&at(2)), "end": line(&|r| [r["end_mm"].clone(), r["full_mm"]["end"].clone(), r["lost"]["end"].clone()]),
           "xy_s": med(col(&|r| Some(r["xy_s"].as_f64().unwrap_or(f64::INFINITY)))), "xy_never": sc.iter().filter(|r| r["xy_s"].is_null()).count(),
           "z_s": med(col(&|r| Some(r["z_s"].as_f64().unwrap_or(f64::INFINITY)))), "z_never": sc.iter().filter(|r| r["z_s"].is_null()).count(),
           "good": col(&|r| r["good"].as_f64()).iter().sum::<f64>() / sc.len().max(1) as f64,
           "same_id": yes("same_id"), "same_name": yes("same_name"), "ghosts": tot("ghosts"), "ghosts_most": tot("ghosts_most"), "splits": tot("splits"), "splits_most": tot("splits_most")});
    let mut far = jump(0);
    far.sort_by(f64::total_cmp);
    let lost = known.iter().filter(|r| r["lost"]["end"] == json!(true)).count();
    (out["lost"], out["skipped"], out["jump_n"]) = (json!(lost), json!(skipped), json!(far.len()));
    (out["jump_mm"], out["jump_90_mm"], out["jump_z_mm"]) = (json!(med(jump(0))), json!(far.get((far.len().max(1) - 1) * 9 / 10)), json!(med(jump(1))));
    out
}

fn print(rows: &[Value]) {
    let e = |v: &Value| v.as_array().map_or("     -     ".into(), |a| format!("{:5.1}/{}", a[0].as_f64().unwrap_or(0.0), a[1].as_f64().map_or("    -".into(), |z| format!("{z:+5.1}"))));
    let s = |v: &Value| v.as_f64().map_or("  -".into(), |t| format!("{t:4.1}"));
    for r in rows {
        println!("  {} O{} {} → {} | 쥐기 전 {} mm | 자리/높이 mm 놓음 {} 2초 {} 5초 {} 10초 {} 끝 {} ({:.0} 초 봄) | 1 cm 안 {} · {} 초, 몫 {:.2} | 번호 {} 유령 {}({}) 갈림 {}({}){}{}{}",
            if r["scored"] == json!(true) { " " } else { "?" }, r["id"], r["name"].as_str().unwrap_or("-"), r["name_end"].as_str().unwrap_or("-"), s(&r["old_mm"]), e(&r["put_mm"]), e(&r["at_mm"][0]), e(&r["at_mm"][1]), e(&r["at_mm"][2]), e(&r["end_mm"]),
            r["watched_s"].as_f64().unwrap_or(0.0), s(&r["xy_s"]), s(&r["z_s"]), r["good"].as_f64().unwrap_or(0.0), r["same_id"], r["ghosts"], r["ghosts_most"], r["splits"], r["splits_most"],
            if r["held_id"] != r["id"] { format!(" 쥔 것 {}", r["held_id"]) } else { String::new() },
            format!(" | 튐 {} mm, 봐주지 않은 끝 자리 {} mm{}{}", r["jump_mm"][0], r["full_mm"]["end"], if r["lost"]["end"] == json!(true) { ", 잃음" } else { "" }, r["skip"].as_str().map_or(String::new(), |k| format!(", 채점 안 함: {k}"))),
            if r["along_across_mm"][0].is_array() { format!(" | 길이 · 옆 {}", r["along_across_mm"]) } else { String::new() });
    }
}

/// 여러 녹화의 채점 파일(--json)을 한 표로: 칸마다 같은 차례의 기억 폴더
fn total(files: &[String]) -> Result<(), String> {
    let all: Vec<Value> = files.iter().map(|f| std::fs::read(f).map_err(|e| format!("{f}: {e}")).and_then(|b| serde_json::from_slice(&b).map_err(|e| format!("{f}: {e}")))).collect::<Result<_, _>>()?;
    let n = all.iter().filter_map(|a| a.as_array()).map(|a| a.len()).min().unwrap_or(0);
    let sums: Vec<Value> = (0..n).map(|i| sum(&all.iter().flat_map(|a| a[i]["rows"].as_array().into_iter().flatten()).collect::<Vec<_>>())).collect();
    let one = |v: &Value| v.as_f64().map_or("-".into(), |x| if x.fract() == 0.0 { format!("{x:.0}") } else { format!("{x:.2}") });
    let row = |name: &str, f: &dyn Fn(&Value) -> String| println!("| {name} | {} |", sums.iter().map(f).collect::<Vec<_>>().join(" | "));
    row("moves (known to the map, place scored)", &|s| format!("{} ({}, {})", s["moves"], s["known"], s["scored"]));
    row("not scored, by reason", &|s| s["skipped"].as_object().into_iter().flatten().map(|(k, n)| format!("{n} {k}")).collect::<Vec<_>>().join(", "));
    row("lost after the release (counted as infinitely far off)", &|s| one(&s["lost"]));
    row("jump, first place after the release to the last: moves, median · 90 % xy mm, z mm", &|s| format!("{}, {} · {}, {}", s["jump_n"], one(&s["jump_mm"]), one(&s["jump_90_mm"]), one(&s["jump_z_mm"])));
    for (k, name) in [("put", "first photo after the release"), ("s2", "2 s after"), ("s5", "5 s after"), ("s10", "10 s after"), ("end", "last")] {
        row(&format!("{name}: median xy mm · z mm, share within 1 cm xy · z"), &|s| format!("{} · {}, {} · {}", one(&s[k]["xy_mm"]), one(&s[k]["z_mm"]), one(&s[k]["xy_ok"]), one(&s[k]["z_ok"])));
    }
    for (k, name) in [("put", "first photo"), ("s2", "2 s"), ("s5", "5 s"), ("s10", "10 s"), ("end", "last")] {
        row(&format!("{name}, along a long object too: moves, median xy mm, share within 1 cm"), &|s| format!("{}, {}, {}", s[k]["n"], one(&s[k]["full_mm"]), one(&s[k]["full_ok"])));
    }
    if sums.iter().any(|s| s["known"] != sums[0]["known"] || s["scored"] != sums[0]["scored"]) {
        println!("(the columns are over different moves: compare the counts first)");
    }
    row("never within 1 cm: xy · z", &|s| format!("{} · {}", s["xy_never"], s["z_never"]));
    row("share of the first 20 s within 1 cm (xy and z)", &|s| one(&s["good"]));
    row("same id · same name (of known)", &|s| format!("{} · {}", s["same_id"], s["same_name"]));
    row("ghosts at the old place: last (most)", &|s| format!("{} ({})", s["ghosts"], s["ghosts_most"]));
    row("second records at the new place: last (most)", &|s| format!("{} ({})", s["splits"], s["splits_most"]));
    Ok(())
}

pub fn run(v: &[String]) -> Result<(), String> {
    if v.get(1).map(String::as_str) == Some("--sum") {
        return total(&v[2..]);
    }
    if let Some(r) = puts::run(&v[1..]) {
        return r;
    }
    let opt = |k: &str| v.iter().position(|a| a == k).and_then(|i| v.get(i + 1));
    let (js, shots) = (opt("--json"), opt("--shots"));
    let pos: Vec<&String> = v[1..].iter().zip(&v[..]).filter(|(a, before)| !a.starts_with("--") && !before.starts_with("--")).map(|x| x.0).collect();
    let [stream, mems @ ..] = &pos[..] else { return Err(HELP.into()) };
    if mems.is_empty() {
        return Err(HELP.into());
    }
    let holds = truth(Path::new(stream), shots.map(Path::new))?;
    let mut out = vec![];
    for m in mems {
        let tl = timeline(Path::new(m))?;
        let end = std::fs::read_to_string(Path::new(m).join("frames.csv")).ok().and_then(|t| t.lines().last()?.split(',').nth(2)?.parse().ok()).ok_or("frames.csv")?;
        let rows = score(&holds, &tl, end);
        println!("{m}: 옮김 {} 번", rows.len());
        print(&rows);
        out.push(json!({"memory": m, "stream": stream, "rows": rows, "sum": sum(&rows.iter().collect::<Vec<_>>())}));
    }
    if let Some(f) = js {
        std::fs::write(f, serde_json::to_string_pretty(&out).unwrap()).map_err(|e| format!("{f}: {e}"))?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 회색 책상 위의 막대(120 × 24 mm, 높이 20 mm, 한쪽 끝은 파랑)를 위에서 본 사진
    fn bar(c: [f64; 2], deg: f64) -> Top {
        let mut t = Top::new(&[0.2, 0.0, 0.0]);
        let (s, k) = deg.to_radians().sin_cos();
        for i in 0..SIDE * SIDE {
            let p = t.mid(i);
            let d = [p[0] - c[0], p[1] - c[1]];
            let (a, b) = (k * d[0] + s * d[1], k * d[1] - s * d[0]);
            let (z, rgb) = if a.abs() < 0.06 && b.abs() < 0.012 { (0.005, if a > 0.03 { [30, 60, 200] } else { [220, 220, 220] }) } else { (-0.015, [90, 90, 90]) };
            (0..3).for_each(|_| t.eat(&[p[0], p[1], z], rgb));
        }
        t
    }

    #[test]
    fn a_turned_and_shifted_bar_is_found() {
        let (old, new) = (bar([0.18, 0.02], 10.0), bar([0.21, -0.03], 32.0));
        let blob = old.blob(&[0.18, 0.02, 0.0], -0.015);
        assert!((blob.len() as f64 * CELL * CELL - 0.12 * 0.024).abs() < 0.0003);
        let (at, miss, seen) = find(&old, &blob, [0.18, 0.02], &new, ([0.20, -0.02], 0.3));
        assert!((at.0[0] - 0.21).hypot(at.0[1] + 0.03) < 0.003 && (at.1.to_degrees() - 22.0).abs() < 2.0 && miss < 0.1 && seen > 0.99, "{at:?} {miss} {seen}");
    }

    #[test]
    fn place_id_and_name_are_scored_after_the_release() {
        let rec = |id: u32, x: f64, name: &str, moving: bool| Rec { id, p: [x, 0.0, 0.0], name: name.into(), moving };
        let hold = Hold { t0: 10.0, t1: 12.0, from: [0.2, 0.0, 0.0], to: [0.3, 0.0, 0.0], turn: 0.0, old: Some(([0.2, 0.0], 0.03)), new: Some(([0.3, 0.0], 0.0)), fit: [0.1, 1.0, 0.0], cut: 0.0, long: 1.0, along: 0.0, skip: None };
        let tl: Vec<Snap> = vec![
            (5.0, vec![rec(1, 0.2, "tape", false)]),
            (11.0, vec![rec(1, 0.25, "tape", true)]),
            (12.5, vec![rec(1, 0.33, "tape", false)]),
            (15.0, vec![rec(1, 0.304, "paper", false), rec(2, 0.21, "tape", false)]),
        ];
        let r = &score(&[hold], &tl, 32.0)[0];
        assert_eq!((&r["same_id"], &r["same_name"], &r["ghosts"], &r["splits"]), (&json!(true), &json!(false), &json!(1), &json!(0)));
        assert!((r["xy_s"].as_f64().unwrap() - 3.0).abs() < 1e-9 && (r["good"].as_f64().unwrap() - 0.85).abs() < 1e-6, "{r}");
    }
}
