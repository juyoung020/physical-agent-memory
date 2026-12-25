//! 팔이 멈춘 때부터 그 자세의 사진이 뷰어 판에 나올 때까지의 지연(docs/delay.md).
//!   delaybench <녹화.mmf> <지연 기록(ondevice --delay-log)> [--rate 1] [--still 0.8] [--from 0] [-v]
//! 멈춤: 녹화 관절값이 MOVE(rad/s) 넘게 돌다가 그 아래로 내려가 still 초 넘게 머문 때. 지연 = 그 뒤에 찍은 사진으로 만든 첫 판이 나온 벽시계
//! − 멈춘 순간의 벽시계(재생 시계). 몫: 사진을 기다림(멈춤 → 집은 사진을 찍은 때) · 줄 · 분할 · 지도 앞 · 지도와 판
use std::collections::BTreeMap;

/// 이보다 느리면 멈춘 것(가장 빠른 관절, rad/s)
const MOVE: f64 = 0.05;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 3 {
        eprintln!("usage: delaybench <recording.mmf> <delay log> [--rate 1] [--still 0.8] [--from 0] [-v]");
        std::process::exit(2);
    }
    let opt = |k: &str, d: f64| a.iter().position(|x| x == k).and_then(|i| a.get(i + 1)).and_then(|v| v.parse().ok()).unwrap_or(d);
    let (rate, still, from, verbose) = (opt("--rate", 1.0), opt("--still", 0.8), opt("--from", 0.0), a.iter().any(|x| x == "-v"));
    // 관절값: 장면마다
    let mut js: Vec<(f64, Vec<f32>)> = vec![];
    let mut r = slam::stream::Reader::new(std::io::BufReader::with_capacity(1 << 20, std::fs::File::open(&a[1]).unwrap()));
    while let Some(f) = r.recv() {
        if f.width > 0 && !f.joints.is_empty() {
            js.push((f.t, f.joints.clone()));
        }
    }
    // 멈춤 (시작, 끝): 0.3 초 떨어진 두 장의 관절 빠르기로
    let speed = |i: usize| {
        let j = js[..i].iter().rposition(|p| js[i].0 - p.0 >= 0.3).unwrap_or(0);
        let dt = (js[i].0 - js[j].0).max(1e-3);
        js[i].1.iter().zip(&js[j].1).map(|(a, b)| (a - b).abs() as f64).fold(0.0, f64::max) / dt
    };
    let (mut stops, mut moving, mut t0) = (vec![], false, None);
    for i in 1..js.len() {
        // 앞 0.3 초가 조용하면 그 창의 처음부터 멈춰 있던 것
        if speed(i) < MOVE {
            if moving {
                t0 = Some(js[..i].iter().rposition(|p| js[i].0 - p.0 >= 0.3).map_or(js[0].0, |j| js[j].0));
            }
            moving = false;
        } else {
            if let Some(s) = t0.take() {
                stops.push((s, js[i - 1].0));
            }
            moving = true;
        }
    }
    if let Some(s) = t0 {
        stops.push((s, js.last().unwrap().0));
    }
    // 기록: 단계마다 (장면 시각 → 벽시계)
    let mut log: BTreeMap<String, Vec<(f64, f64)>> = Default::default();
    for l in std::fs::read_to_string(&a[2]).unwrap().lines() {
        let mut w = l.split(' ');
        if let (Some(Ok(c)), Some(s), Some(Ok(t))) = (w.next().map(|x| x.parse::<f64>()), w.next(), w.next().map(|x| x.parse::<f64>())) {
            log.entry(s.into()).or_default().push((t, c));
        }
    }
    let (tp, wp) = log["start"][0];
    let due = |t: f64| wp + (t - tp) / rate;
    let at = |s: &str, t: f64| log.get(s).and_then(|v| v.iter().find(|x| (x.0 - t).abs() < 1e-3)).map(|x| x.1);
    let mut rows: Vec<[f64; 6]> = vec![];
    let mut missed = 0;
    for &(s, e) in stops.iter().filter(|x| x.1 - x.0 >= still && x.0 - js[0].0 >= from) {
        // 멈춘 동안 찍은 사진으로 만든 첫 판
        let v = log.get("view").and_then(|v| v.iter().filter(|x| x.0 >= s - 1e-3 && x.0 <= e + 1e-3).min_by(|a, b| a.1.total_cmp(&b.1)));
        let Some(&(t, c)) = v else {
            missed += 1;
            if verbose {
                println!("  stop {:7.2} s, {:4.1} s long: no map from this pose", s - js[0].0, e - s);
            }
            continue;
        };
        let (i, g, h, m) = (at("in", t).unwrap_or(due(t)), at("seg", t), at("seg_end", t), at("map", t));
        let (g, h, m) = (g.unwrap_or(i), h.unwrap_or(g.unwrap_or(i)), m.unwrap_or(c));
        rows.push([c - due(s), due(t) - due(s), g - due(t), h - g, m - h, c - m]);
        if verbose {
            println!("  stop {:7.2} s, {:4.1} s long: {:.2} s (photo {:.2}, queue {:.2}, segmentation {:.2}, before map {:.2}, map and view {:.2})", s - js[0].0, e - s, rows.last().unwrap()[0], rows.last().unwrap()[1], rows.last().unwrap()[2], rows.last().unwrap()[3], rows.last().unwrap()[4], rows.last().unwrap()[5]);
        }
    }
    let q = |k: usize, p: f64| {
        let mut v: Vec<f64> = rows.iter().map(|r| r[k]).collect();
        v.sort_by(f64::total_cmp);
        v.get(((v.len() as f64 - 1.0) * p).round() as usize).copied().unwrap_or(f64::NAN)
    };
    let mean = |k: usize| rows.iter().map(|r| r[k]).sum::<f64>() / rows.len().max(1) as f64;
    println!("{} stops of {still} s and more, {missed} without a map; stop to viewer: median {:.2} s, 90 % {:.2}, longest {:.2}, mean {:.2}", rows.len() + missed, q(0, 0.5), q(0, 0.9), q(0, 1.0), mean(0));
    println!("mean shares: photo after the stop {:.2} s, queue {:.2}, segmentation {:.2}, before the map {:.2}, map and view {:.2}; photos segmented {}", mean(1), mean(2), mean(3), mean(4), mean(5), log.get("seg").map_or(0, Vec::len));
}
