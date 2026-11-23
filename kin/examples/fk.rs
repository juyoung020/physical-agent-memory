//! 표준입력 한 줄에 관절각 6 개(rad) → 카메라 위치 3 + 회전 9 + 집게 기준점 3 (FK 검증용)
use std::io::BufRead;
fn main() {
    let path = std::env::args().nth(1).expect("mjcf path");
    let r = kin::load(std::path::Path::new(&path)).unwrap();
    for l in std::io::stdin().lock().lines() {
        let v: Vec<f64> = l.unwrap().split_whitespace().map(|x| x.parse().unwrap()).collect();
        let q = [v[0], v[1], v[2], v[3], v[4], v[5]];
        let c = r.camera(&q);
        let t = r.tcp(&q);
        let m = c.r;
        println!("{} {} {} {} {} {} {} {} {} {} {} {} {} {} {}", c.p[0], c.p[1], c.p[2], m[0][0], m[0][1], m[0][2], m[1][0], m[1][1], m[1][2], m[2][0], m[2][1], m[2][2], t.p[0], t.p[1], t.p[2]);
    }
}
