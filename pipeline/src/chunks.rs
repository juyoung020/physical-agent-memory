//! 점 지도(청크): 가까운 키프레임 몇 장을 한 청크에 모아 그 청크 기준 자세 좌표의 TSDF(잘린 부호 거리장, 칸 --scene-vox)에 녹이고,
//! 그 표면(TSDF 0 을 지나는 곳)을 점으로 낸다(청크 TSDF = voxblox · Voxgraph 의 부분 지도, KinectFusion 의 투영 TSDF).
//! 점 = i16 × 3(기준 자세 좌표, mm) + 색 u8 × 3. TSDF 는 쌓는 동안만 들고, 청크를 닫으면 표면 점만 남긴다.
//! 루프 클로저 · 수평 맞춤은 점을 다시 쌓지 않고 청크 기준 자세만 고친다(청크에 든 첫 보관 장면의 고친 위치 × 그 장면에서 본 청크 자세) → 뷰어는 바뀐 자세만 받는다.
//! 누적: 점은 새 지도 · 다시 이어짐 · 다시 쌓기 모두 그대로 두고, 청크 표면 점은 이미 점이 있는 곳(닫은 다른 청크의 점 둘레 세계 칸, 고친 자세 기준)이면 빼고
//! 빈 곳만 채운다(같은 곳을 다시 돌아도 점이 늘지 않음). 닫은 청크 점이 뒤 장면들에서 빈 곳으로 보이면(그 너머가 잰 깊이로 보임) 지운다(손 · 옮긴 물건, CARVE_*).
//! 파일: 청크 하나를 20 cm 조각 칸으로 나눠 조각마다 chunks/<판>/c<청크 id × 256 + 조각 번호>.bin = u32 n + n × i16 xyz(mm, little-endian) + n × u8 rgb.
//! 목록은 view.json scene_points.submap(조각마다 한 줄, 자세는 그 청크 것): 읽는 쪽은 목록의 id 로 파일을 찾는다
use crate::geom::*;
use std::collections::{HashMap, HashSet};
use std::path::Path;

/// 청크를 닫는 거리(m) · 각도(°) · 키프레임 수: 기준 자세에서 이만큼 벗어나면 새 청크.
/// 닫을 때 기준 자세가 이만큼 가까운 앞 청크가 있으면(같은 자리를 다시 봄) 앞 청크와 안 겹친 새 점만 그 청크로 옮기고 새 청크는 없앤다:
/// 오래 훑어도 청크 · 점 수가 다시 본 횟수만큼 늘지 않는다
pub const CHUNK_M: f64 = 0.6;
pub const CHUNK_DEG: f64 = 25.0;
pub const CHUNK_KF: u32 = 30;
/// 이미 점이 있는지 보는 세계 칸(m) = 점 칸 × DUP_RATIO, 적어도 DUP_M. 그 칸에 앞 청크 표면 점이 [`dup_min`] 개 이상이면 겹침:
/// 표면 점은 청크마다 칸에 2 개쯤이라 같은 곳을 세 겹쯤 본 뒤에야 막힌다. 더 세게 막으면(둘레 칸까지 · 한 겹) 루프 보정 전후로
/// 조금 어긋난 뒤 청크의 면이 앞 청크 자리에 막혀, 뷰어에서 그 자리(뒤에 다시 본 벽 · 책상)가 비어 보였다.
/// DUP_M: 겹침은 자세 · 깊이가 몇 mm 어긋난 같은 면이라, 점 칸이 1 mm 로 고와져도 보는 거리는 그대로여야 두 겹이 남지 않는다
pub const DUP_RATIO: f64 = 1.5;
pub const DUP_M: f64 = 0.003;
pub const DUP_MIN: f64 = 6.0;
fn dup_cell(vox: f64) -> f64 {
    (DUP_RATIO * vox).max(DUP_M)
}
/// 겹침으로 보는 점 수: DUP_RATIO 칸에 DUP_MIN 개인 면의 빽빽함을 [`dup_cell`] 칸 넓이로
fn dup_min(vox: f64) -> u16 {
    (DUP_MIN * (dup_cell(vox) / (DUP_RATIO * vox)).powi(2)).round() as u16
}
/// 조각 칸(mm): 청크 점을 이 크기 칸으로 나눠 조각마다 파일 하나(id = 청크 id × 256 + 조각 번호). 쌓는 청크는 장면마다
/// 표면을 다시 뽑지만 바뀌는 곳은 카메라가 본 칸뿐이라, 바뀐 조각만 뷰어로 간다(통째로 보내면 지도 크기의 13 배를 보냈다)
const PIECE_MM: i16 = 200;
/// 청크 하나의 조각 수 상한(넘는 칸은 마지막 조각 하나에 모음)
const PIECE_MAX: usize = 256;
/// 빈 곳으로 보인 점 지우기(손 · 옮긴 물건이 남긴 점): 닫은 청크 점이 지금 장면에서 거르기 전 잰 깊이(그 칸이 잰 깊이일 때 둘레 3×3 칸 중 가장 가까운 것)보다
/// CARVE_M + CARVE_Z × 깊이 넘게 카메라 쪽에 떠 있으면 한 번 셈, CARVE_N 번 세면 지움. 면 위(CARVE_HIT 안)로 다시 보이면 셈을 0 으로.
/// 장면 CARVE_EVERY 장마다 한 번, 카메라에서 depth::NEAR–CARVE_FAR 안이고 화면에 드는 청크의 점만. 문턱은 깊이 잡음에 맞춤(0.3 m 에서 2.4 cm, 2 m 에서 7.5 cm):
/// 손목 카메라로 본 책상 위 물건(높이 3–10 cm)이 지나간 자리의 점도 지운다
const CARVE_M: f64 = 0.015;
const CARVE_Z: f64 = 0.03;
const CARVE_HIT: f64 = 0.015;
/// 센서 깊이로 쌓는 고운 지도(책상 앞 손목 카메라): 0.3 m 에서 5.5 mm(D435 잡음 약 0.5 mm). 위 문턱은 높이 2 cm 남짓한 물건(테이프)이 떠난 자리의 점을 못 지움
pub const CARVE_FINE: [f64; 3] = [0.004, 0.005, 0.004];
const CARVE_N: u8 = 3;
const CARVE_EVERY: usize = 3;
const CARVE_FAR: f64 = 3.5;
/// i16 mm 로 담을 수 있는 거리(기준 자세에서)
const LIM_MM: f64 = 32000.0;
/// TSDF 블록 한 변 칸 수(블록 = BS³ 칸을 한 덩어리로 잡음: voxblox voxels_per_side · Open3D block_resolution). 2 cm 칸이면 16 cm
const BS: usize = 8;
const BV: usize = BS * BS * BS;
/// 잘림 거리 = 칸 × TRUNC_VOX + TRUNC_Z × 잰 깊이(voxblox_ros 기본 truncation_distance = 칸 × 4, VoxelHashing getTruncation = 0.02 + 0.01·z 처럼
/// 깊이 잡음이 커지는 먼 곳은 띠를 넓힘: 2 cm 칸이면 1 m 10 cm, 3 m 14 cm)
const TRUNC_VOX: f32 = 4.0;
const TRUNC_Z: f32 = 0.02;
/// 칸 무게 상한(voxblox max_weight · KinectFusion W_max): 무게 = 1/깊이²(1 m 에서 1)이라 1 m 에서 20 장 몫
const MAX_W: f32 = 20.0;

/// TSDF 칸: 부호 거리(m, ±잘림), 무게, 색, 표면 띠(|거리| < 잘림) 안에서 본 장면 수
#[derive(Clone, Copy, Default)]
struct Vox {
    d: f32,
    w: f32,
    c: [u8; 3],
    n: u8,
}

/// 한 장면의 점 격자(장면 화소 off + step 간격): 깊이 m(0 = 점 없음, 깊이 경계 · 비스듬한 면은 이미 0)와 색, 보정값 fx fy cx cy
pub struct Frame<'a> {
    pub k: [f64; 4],
    pub step: usize,
    pub off: [usize; 2],
    pub gw: usize,
    pub gh: usize,
    pub d: &'a [f32],
    pub rgb: &'a [u8],
    /// 거르기 전 잰 깊이(같은 격자, 0 = 못 잼): 빈 곳 지우기(CARVE_*)가 씀. 비었으면 d
    pub free: &'a [f32],
}

/// 세계 상자 어느 하나가 공(가운데 c, 반지름 far)에 닿나(상자가 없으면 늘 참)
fn near_zone(zone: Option<&[(V3, V3)]>, c: &V3, far: f64) -> bool {
    zone.is_none_or(|z| z.iter().any(|(lo, hi)| (0..3).map(|k| (lo[k] - c[k]).max(c[k] - hi[k]).max(0.0).powi(2)).sum::<f64>() <= far * far))
}
/// TSDF 블록의 가운데(청크 좌표)와, 거기서 가장 먼 표면 점까지(모서리 칸에서 잘림 두께만큼 더)
fn block_mid(b: [i64; 3], vox: f64) -> V3 {
    b.map(|x| (x as f64 + 0.5) * BS as f64 * vox)
}
fn block_far(vox: f64) -> f64 {
    0.5 * 3f64.sqrt() * BS as f64 * vox + (vox * TRUNC_VOX as f64).max(0.35 * TRUNC_Z as f64)
}

/// 청크 하나의 TSDF: 표면 둘레 블록만 잡는 해시(voxblox Layer · Open3D VoxelBlockGrid)
#[derive(Default)]
struct Tsdf {
    blocks: FastMap<u64, Box<[Vox]>>,
}

fn bkey(b: [i64; 3]) -> u64 {
    let f = |v: i64| ((v + (1 << 20)) as u64) & 0x1F_FFFF;
    (f(b[0]) << 42) | (f(b[1]) << 21) | f(b[2])
}

fn unkey(k: u64) -> [i64; 3] {
    let f = |s: u32| ((k >> s) & 0x1F_FFFF) as i64 - (1 << 20);
    [f(42), f(21), f(0)]
}

#[inline]
fn vi(x: usize, y: usize, z: usize) -> usize {
    x + BS * (y + BS * z)
}

impl Tsdf {
    /// 한 장면을 투영 TSDF 로 녹임. rr, tt: 카메라 → 청크(회전, 카메라 중심), vox: 칸(m)
    /// 1) 점마다 시선 위 깊이 ± 잘림 자리의 블록을 잡고(voxblox merged/fast 적분기의 띠 블록),
    /// 2) 잡힌 블록 가운데 이 장면 시야에 드는 블록의 모든 칸을 영상에 투영해 고친다(Open3D VoxelBlockGrid::Integrate · voxblox ProjectiveTsdfIntegrator):
    ///    sdf = 잰 깊이 − 칸 깊이, sdf < −잘림(면 뒤)은 건너뜀, 앞쪽은 잘림으로 눌러 빈 곳으로 고침 → 한 번 잘못 잡힌 점(날린 화소 · 겹친 면)은 다른 장면에서 지나 본 만큼 지워짐.
    ///    무게 = 1/깊이²(voxblox getVoxelWeight), 면 뒤 칸 하나 넘게는 무게를 잘림까지 줄임(voxblox updateTsdfVoxel weight drop-off), 상한 MAX_W
    fn integrate(&mut self, vox: f32, rr: &M3, tt: &V3, f: &Frame) {
        let t0 = vox * TRUNC_VOX;
        let [fx, fy, cx, cy] = f.k;
        let bsz = vox as f64 * BS as f64;
        // 1) 띠 블록 잡기
        let mut dmax = 0f32;
        let mut last = u64::MAX;
        for gy in 0..f.gh {
            let ay = ((f.off[1] + gy * f.step) as f64 - cy) / fy;
            for gx in 0..f.gw {
                let z = f.d[gy * f.gw + gx];
                if z <= 0.0 {
                    continue;
                }
                dmax = dmax.max(z);
                let trunc = t0 + TRUNC_Z * z;
                let ax = ((f.off[0] + gx * f.step) as f64 - cx) / fx;
                let l = (ax * ax + ay * ay + 1.0).sqrt();
                for s in [-trunc as f64, 0.0, trunc as f64] {
                    let zz = z as f64 + s / l;
                    let q = add(&mv(rr, &[ax * zz, ay * zz, zz]), tt);
                    let k = bkey(q.map(|x| (x / bsz).floor() as i64));
                    if k != last {
                        self.blocks.entry(k).or_insert_with(|| vec![Vox::default(); BV].into_boxed_slice());
                        last = k;
                    }
                }
            }
        }
        // 2) 투영해 고치기. 칸 → 카메라: p = rrᵀ (q − tt)
        let rt = [[rr[0][0], rr[1][0], rr[2][0]], [rr[0][1], rr[1][1], rr[2][1]], [rr[0][2], rr[1][2], rr[2][2]]];
        let step = |a: usize| -> [f32; 3] { [(rt[0][a] * vox as f64) as f32, (rt[1][a] * vox as f64) as f32, (rt[2][a] * vox as f64) as f32] };
        let (ex, ey, ez) = (step(0), step(1), step(2));
        let (sx, sy) = ((fx / f.step as f64) as f32, (fy / f.step as f64) as f32);
        let (ox, oy) = (((cx - f.off[0] as f64) / f.step as f64) as f32, ((cy - f.off[1] as f64) / f.step as f64) as f32);
        let (gw, gh) = (f.gw as f32, f.gh as f32);
        let rb = 0.5 * 3f64.sqrt() * bsz; // 블록을 감싸는 구 반지름
        let zmin = 0.05f32;
        for (k, blk) in self.blocks.iter_mut() {
            let b = unkey(*k);
            let corner = b.map(|v| v as f64 * bsz);
            let mid = mv(&rt, &sub(&corner.map(|v| v + 0.5 * bsz), tt));
            // 시야 밖 블록은 통째로 건너뜀(구가 카메라 뒤 · 잰 깊이 + 잘림 너머 · 영상 밖)
            if mid[2] + rb < zmin as f64 || mid[2] - rb > (dmax + t0 + TRUNC_Z * dmax) as f64 {
                continue;
            }
            if mid[2] - rb > zmin as f64 {
                let (z0, z1) = (mid[2] - rb, mid[2] + rb);
                let lo = |c: f64| (c - rb) / if c - rb < 0.0 { z0 } else { z1 };
                let hi = |c: f64| (c + rb) / if c + rb > 0.0 { z0 } else { z1 };
                let (u0, u1) = (lo(mid[0]) * sx as f64 + ox as f64, hi(mid[0]) * sx as f64 + ox as f64);
                let (v0, v1) = (lo(mid[1]) * sy as f64 + oy as f64, hi(mid[1]) * sy as f64 + oy as f64);
                if u1 < -0.5 || v1 < -0.5 || u0 >= gw as f64 - 0.5 || v0 >= gh as f64 - 0.5 {
                    continue;
                }
            }
            let p0 = mv(&rt, &sub(&corner.map(|v| v + 0.5 * vox as f64), tt)).map(|v| v as f32);
            for z in 0..BS {
                for y in 0..BS {
                    let mut p = [0usize, 1, 2].map(|a| p0[a] + ey[a] * y as f32 + ez[a] * z as f32);
                    for x in 0..BS {
                        let pz = p[2];
                        let (px, py) = (p[0], p[1]);
                        p = [p[0] + ex[0], p[1] + ex[1], p[2] + ex[2]];
                        if pz < zmin {
                            continue;
                        }
                        let iz = 1.0 / pz;
                        // 격자 좌표(점 사이 실수). 깊이는 둘레 네 점이 모두 있고 같은 면(차이 10 % 안)이면 쌍선형, 아니면 가장 가까운 점:
                        // 4 화소 간격 격자에서 가장 가까운 점만 쓰면 비스듬한 면은 점 사이 깊이 차(3 m · 72° 에서 약 9 cm)가 띠만큼 커져 면이 지워졌다
                        let (u, v) = (px * iz * sx + ox, py * iz * sy + oy);
                        if !(u >= -0.5 && v >= -0.5 && u < gw - 0.5 && v < gh - 0.5) {
                            continue;
                        }
                        let i = (v + 0.5) as usize * f.gw + (u + 0.5) as usize;
                        let mut d = f.d[i];
                        if u >= 0.0 && v >= 0.0 && u < gw - 1.0 && v < gh - 1.0 {
                            let j = v as usize * f.gw + u as usize;
                            let q = [f.d[j], f.d[j + 1], f.d[j + f.gw], f.d[j + f.gw + 1]];
                            let (lo, hi) = (q[0].min(q[1]).min(q[2]).min(q[3]), q[0].max(q[1]).max(q[2]).max(q[3]));
                            if lo > 0.0 && hi - lo < 0.1 * hi {
                                let (a, b) = (u.fract(), v.fract());
                                d = (q[0] * (1.0 - a) + q[1] * a) * (1.0 - b) + (q[2] * (1.0 - a) + q[3] * a) * b;
                            }
                        }
                        if d <= 0.0 {
                            continue;
                        }
                        let sdf = d - pz;
                        let trunc = t0 + TRUNC_Z * d;
                        if sdf < -trunc {
                            continue;
                        }
                        let mut w = 1.0 / (d * d);
                        if sdf < -vox {
                            w *= (trunc + sdf) / (trunc - vox);
                        }
                        let c = &mut blk[vi(x, y, z)];
                        let nw = c.w + w;
                        if nw < 1e-6 {
                            continue;
                        }
                        c.d = (c.d * c.w + sdf.min(trunc) * w) / nw;
                        if sdf.abs() < trunc {
                            let o = i * 3;
                            for j in 0..3 {
                                c.c[j] = ((c.c[j] as f32 * c.w + f.rgb[o + j] as f32 * w) / nw).round() as u8;
                            }
                            c.n = c.n.saturating_add(1);
                        }
                        c.w = nw.min(MAX_W);
                    }
                }
            }
        }
    }

    /// 표면 칸마다 점 하나: 앞쪽(거리 ≥ 0) 칸이 여섯 이웃 가운데 뒤쪽(거리 < 0) 칸을 가지면, 칸 가운데를 거리 기울기 쪽으로 0 까지 옮긴 자리
    /// (p = c − d·∇d/|∇d|², 기울기는 이웃 중심 차분), 색은 그 칸 색
    fn surface(&self, vox: f32, min_obs: u8, want: &dyn Fn([i64; 3]) -> bool) -> Vec<([f32; 3], [u8; 3])> {
        let mut keys: Vec<u64> = self.blocks.keys().copied().filter(|k| want(unkey(*k))).collect();
        keys.sort_unstable();
        let ok = |v: &Vox| v.n >= min_obs && v.w > 0.0;
        let mut out = Vec::new();
        for k in keys {
            let blk = &self.blocks[&k];
            let b = unkey(k);
            // 이웃 블록: [a][0] = −a 쪽, [a][1] = +a 쪽
            let nb = [0, 1, 2].map(|a| {
                [-1i64, 1].map(|s| {
                    let mut c = b;
                    c[a] += s;
                    self.blocks.get(&bkey(c))
                })
            });
            let at = |p: [i64; 3]| -> Option<&Vox> {
                let out_axis = (0..3).find(|&a| p[a] < 0 || p[a] >= BS as i64);
                let v = match out_axis {
                    None => &blk[vi(p[0] as usize, p[1] as usize, p[2] as usize)],
                    Some(a) => {
                        let mut q = p;
                        let s = if p[a] < 0 { 0 } else { 1 };
                        q[a] -= if s == 0 { -(BS as i64) } else { BS as i64 };
                        &nb[a][s]?[vi(q[0] as usize, q[1] as usize, q[2] as usize)]
                    }
                };
                ok(v).then_some(v)
            };
            for z in 0..BS as i64 {
                for y in 0..BS as i64 {
                    for x in 0..BS as i64 {
                        let v0 = &blk[vi(x as usize, y as usize, z as usize)];
                        if !ok(v0) || v0.d < 0.0 {
                            continue;
                        }
                        let xyz = [x, y, z];
                        let mut g = [0f32; 3];
                        let mut surf = false;
                        for a in 0..3 {
                            let nd = [-1i64, 1].map(|s| {
                                let mut q = xyz;
                                q[a] += s;
                                at(q).map(|v| v.d)
                            });
                            surf |= nd.iter().any(|d| d.is_some_and(|d| d < 0.0));
                            g[a] = match nd {
                                [Some(m), Some(p)] => (p - m) / (2.0 * vox),
                                [None, Some(p)] => (p - v0.d) / vox,
                                [Some(m), None] => (v0.d - m) / vox,
                                [None, None] => 0.0,
                            };
                        }
                        let g2 = g[0] * g[0] + g[1] * g[1] + g[2] * g[2];
                        if !surf || g2 < 1e-6 {
                            continue;
                        }
                        let s = v0.d / g2;
                        // 표면은 이웃 칸 하나 안: 그보다 멀리 옮기는 기울기(잡음)는 칸 한 개로 자름
                        let len = s * g2.sqrt();
                        let s = if len > vox { s * vox / len } else { s };
                        let p = [0, 1, 2].map(|j| ((b[j] * BS as i64 + xyz[j]) as f32 + 0.5) * vox - s * g[j]);
                        out.push((p, v0.c));
                    }
                }
            }
        }
        out
    }

    fn bytes(&self) -> usize {
        self.blocks.capacity() * 16 + self.blocks.len() * BV * std::mem::size_of::<Vox>()
    }
}

struct Chunk {
    id: u32,
    /// 닻 키프레임(청크에 처음 든 보관 장면 순번)과 그 장면 자세에서 본 청크 자세: 고친 위치가 오면 청크 자세 = 고친 위치 × rel.
    /// 보관 장면이 하나도 들지 않은 청크(카메라를 세워 두면 보관이 2 초에 한 장뿐)는 바로 앞 보관 장면을 빌려 닻으로 삼는다(own = false):
    /// 닻이 없으면 루프 클로저로 둘레 청크가 몇 m 옮겨 가도 그 청크만 옛 자리에 남았다. None = 보관 장면을 아직 하나도 받지 않음(자세 고정)
    seq: Option<u64>,
    own: bool,
    rel: (M3, V3),
    r: M3,
    p: V3,
    nkf: u32,
    /// 쌓는 중인 TSDF(닫으면 비움)
    tsdf: Option<Tsdf>,
    /// 표면 점 전부(쌓는 중이면 마지막으로 뽑은 것)
    all: Vec<[i16; 3]>,
    all_col: Vec<[u8; 3]>,
    /// all 가운데 앞 청크 점과 겹친 점을 뺀 것(파일로 쓰는 점)
    pts: Vec<[i16; 3]>,
    col: Vec<[u8; 3]>,
    /// all 점마다 빈 곳으로 보인 수(CARVE_*)
    miss: Vec<u8>,
    /// all 점을 감싸는 구(청크 기준 자세 좌표 중심 m, 반지름 m)
    ball: (V3, f64),
    ver: u32,
    written: u32,
    pose_ver: u32,
    /// 조각(청크 좌표 PIECE_MM 칸): (판, 점 집합 해시, 점 수), 칸 → 조각 번호. 파일 · 목록은 조각 단위라 바뀐 조각만 다시 보낸다
    pieces: Vec<(u32, u64, u32)>,
    piece_of: HashMap<[i16; 3], usize>,
}

impl Chunk {
    fn bytes(&self) -> usize {
        (self.all.capacity() + self.pts.capacity()) * 6 + (self.all_col.capacity() + self.col.capacity()) * 3 + self.tsdf.as_ref().map_or(0, |t| t.bytes())
    }
}

pub struct ChunkMap {
    pub vox: f64,
    pub min_obs: u8,
    pub run: u64,
    chunks: Vec<Chunk>,
    next_id: u32,
    /// 넣은 보관 장면(다시 넣지 않게)
    added: HashSet<u64>,
    /// 마지막으로 넣은 보관 장면(순번, 자세): 보관 장면이 없는 청크의 닻. 자세를 고치면 같이 고침
    last_kf: Option<(u64, M3, V3)>,
    /// 닫은 청크 점이 든 세계 칸(점 칸, 키 → 점 수): 둘레가 찬 새 점은 뺌. 청크 자세가 바뀌면 처음부터 다시 셈
    occ: HashMap<u64, u16>,
    /// 지금까지 자세를 고친 청크 수 · 걸린 시간(초)
    pub n_repose: usize,
    pub t_repose: f64,
    /// 쌓는 청크 TSDF 가 가장 컸을 때(바이트)
    pub tsdf_peak: usize,
    /// 녹인 장면 수 · 녹이기(청크 닫기 포함)에 걸린 시간(초)
    pub n_add: usize,
    pub t_add: f64,
    /// 빈 곳으로 보여 지운 점 수 · 걸린 시간(초)
    /// 빈 곳으로 보인 점의 문턱(CARVE_M · CARVE_Z · CARVE_HIT)
    pub carve_at: [f64; 3],
    pub n_carved: usize,
    pub t_carve: f64,
    /// 앞 청크로 합쳐 없앤 청크(id, 조각 수): 다음 기록 때 그 조각 파일을 지움
    dropped: Vec<(u32, usize)>,
    /// 이 지도 높이(m, 바닥 = 0) 아래 표면 점은 버림: 아는 책상 · 바닥(--floor-z) 아래는 깊이 카메라의 엇맞춤 점뿐(쉬는 자세처럼 너무 가까울 때 책상 아래 수십 cm 에 박힘)
    pub below: f64,
}

impl ChunkMap {
    pub fn new(vox: f64, min_obs: u8) -> ChunkMap {
        ChunkMap { vox, min_obs, run: new_run(), chunks: vec![], next_id: 0, added: HashSet::new(), last_kf: None, occ: HashMap::new(), n_repose: 0, t_repose: 0.0, tsdf_peak: 0, n_add: 0, t_add: 0.0, n_carved: 0, carve_at: [CARVE_M, CARVE_Z, CARVE_HIT], t_carve: 0.0, dropped: vec![], below: f64::NEG_INFINITY }
    }

    /// 지난 실행 기억의 청크 하나(기준 자세 r · p, 그 좌표의 점 mm · 색)를 닫은 청크로 들인다(재시작 뒤 지도 이어받기)
    pub fn restore(&mut self, id: u32, r: M3, p: V3, pts: Vec<[i16; 3]>, col: Vec<[u8; 3]>) {
        let c = Chunk { id, seq: None, own: false, rel: (I3, [0.0; 3]), r, p, nkf: 0, tsdf: None, miss: vec![0; pts.len()], ball: ball(&pts), all: pts.clone(), all_col: col.clone(), pts, col, ver: 1, written: 0, pose_ver: 0, pieces: vec![], piece_of: HashMap::new() };
        occ_add(&mut self.occ, &c, dup_cell(self.vox));
        self.chunks.push(c);
        self.next_id = self.next_id.max(id + 1);
    }

    pub fn has(&self, seq: u64) -> bool {
        self.added.contains(&seq)
    }

    /// 한 장면의 점 격자를 녹인다. r, pwc: 카메라 → 지도, seq: 보관 장면 순번
    pub fn add(&mut self, seq: Option<u64>, r: &M3, pwc: &V3, f: &Frame) {
        if let Some(s) = seq {
            if !self.added.insert(s) {
                return;
            }
        }
        if self.n_add % CARVE_EVERY == 0 {
            self.carve(r, pwc, f);
        }
        let c0 = std::time::Instant::now();
        let open = self.chunks.last().is_some_and(|c| {
            c.tsdf.is_some() && c.nkf < CHUNK_KF && norm(&sub(pwc, &c.p)) < CHUNK_M && rot_angle(r, &c.r) < CHUNK_DEG.to_radians()
        });
        if !open {
            self.close_last();
            self.chunks.push(Chunk { id: self.next_id, seq, own: seq.is_some(), rel: (I3, [0.0; 3]), r: *r, p: *pwc, nkf: 0, tsdf: Some(Tsdf::default()), all: vec![], all_col: vec![], pts: vec![], col: vec![], miss: vec![], ball: ([0.0; 3], 0.0), ver: 0, written: 0, pose_ver: 0, pieces: vec![], piece_of: HashMap::new() });
            self.next_id += 1;
        }
        let c = self.chunks.last_mut().unwrap();
        // 제 보관 장면이 없던 청크에 처음 보관 장면이 들면 그 장면에 묶음(그 장면 자세에서 본 청크 자세), 그때까지는 앞 보관 장면을 빌림
        if let Some(s) = seq
            && !c.own
        {
            (c.seq, c.own) = (Some(s), true);
            c.rel = inv_mul(&(*r, *pwc), &(c.r, c.p));
        } else if c.seq.is_none()
            && let Some((s, kr, kp)) = self.last_kf
        {
            c.seq = Some(s);
            c.rel = inv_mul(&(kr, kp), &(c.r, c.p));
        }
        if let Some(s) = seq {
            self.last_kf = Some((s, *r, *pwc));
        }
        // 카메라 → 청크 기준: q = Rcᵀ (R pc + p − pc0) = (Rcᵀ R) pc + Rcᵀ (p − pc0)
        let rt = transpose(&c.r);
        let t = c.tsdf.as_mut().unwrap();
        t.integrate(self.vox as f32, &mm(&rt, r), &mv(&rt, &sub(pwc, &c.p)), f);
        self.tsdf_peak = self.tsdf_peak.max(t.bytes());
        c.nkf += 1;
        c.ver += 1;
        self.n_add += 1;
        self.t_add += c0.elapsed().as_secs_f64();
    }

    /// 닫은 청크 점 가운데 이 장면에서 빈 곳으로 보인 점을 세고 CARVE_N 번 넘은 점을 지움(CARVE_*): 지운 수
    fn carve(&mut self, r: &M3, pwc: &V3, f: &Frame) -> usize {
        let c0 = std::time::Instant::now();
        let [fx, fy, cx, cy] = f.k;
        let [cm, cz, hit] = self.carve_at;
        let rt = transpose(r);
        let (step, gw, gh) = (f.step as f64, f.gw as i64, f.gh as i64);
        let fd = if f.free.is_empty() { f.d } else { f.free };
        let depth = |gx: i64, gy: i64| -> f64 {
            if gx < 0 || gy < 0 || gx >= gw || gy >= gh || fd[(gy * gw + gx) as usize] <= 0.0 {
                return 0.0;
            }
            let mut m = f64::MAX;
            for y in (gy - 1).max(0)..=(gy + 1).min(gh - 1) {
                for x in (gx - 1).max(0)..=(gx + 1).min(gw - 1) {
                    let z = fd[(y * gw + x) as usize] as f64;
                    if z > 0.0 {
                        m = m.min(z);
                    }
                }
            }
            m
        };
        let mut n = 0;
        for c in &mut self.chunks {
            if c.tsdf.is_some() || c.all.is_empty() {
                continue;
            }
            // 청크 → 카메라: pc = (rᵀ Rc) q + rᵀ (pc0 − p)
            let (a, b) = (mm(&rt, &c.r), mv(&rt, &sub(&c.p, pwc)));
            let m = add(&mv(&a, &c.ball.0), &b);
            if m[2] + c.ball.1 < crate::depth::NEAR || m[2] - c.ball.1 > CARVE_FAR || norm(&m) - c.ball.1 > CARVE_FAR {
                continue;
            }
            // 화면 밖 청크: 구를 화면에 비춘 원이 사진 사각형(0–2cx, 0–2cy)에 닿지 않음(카메라가 구 안이면 봄)
            if m[2] > c.ball.1 {
                let rp = fx.max(fy) * c.ball.1 / (m[2] - c.ball.1);
                let (u, v) = (fx * m[0] / m[2] + cx, fy * m[1] / m[2] + cy);
                if u + rp < 0.0 || u - rp > 2.0 * cx || v + rp < 0.0 || v - rp > 2.0 * cy {
                    continue;
                }
            }
            if c.miss.len() != c.all.len() {
                c.miss = vec![0; c.all.len()];
            }
            let mut gone = 0;
            for (q, k) in c.all.iter().zip(c.miss.iter_mut()) {
                let pc = add(&mv(&a, &[q[0] as f64 * 1e-3, q[1] as f64 * 1e-3, q[2] as f64 * 1e-3]), &b);
                let z = pc[2];
                if !(crate::depth::NEAR..CARVE_FAR).contains(&z) {
                    continue;
                }
                let gx = ((fx * pc[0] / z + cx - f.off[0] as f64) / step).round() as i64;
                let gy = ((fy * pc[1] / z + cy - f.off[1] as f64) / step).round() as i64;
                let dm = depth(gx, gy);
                if dm <= 0.0 {
                    continue;
                }
                if z < dm - (cm + cz * dm) {
                    *k = k.saturating_add(1);
                    gone += (*k == CARVE_N) as usize;
                } else if (z - dm).abs() < hit {
                    *k = 0;
                }
            }
            if gone > 0 {
                let del: HashSet<[i16; 3]> = c.all.iter().zip(&c.miss).filter(|(_, k)| **k >= CARVE_N).map(|(q, _)| *q).collect();
                // 세계 칸 점 수에서 지운 점을 뺀다(지도 전체를 다시 세지 않음)
                for q in c.pts.iter().filter(|q| del.contains(*q)) {
                    if let Some(e) = self.occ.get_mut(&bkey(world_cell(c, q, dup_cell(self.vox)))) {
                        *e = e.saturating_sub(1);
                    }
                }
                // all · all_col · miss 는 차례로 함께 지운다(같은 mm 자리 점이 둘이어도 어긋나지 않게)
                let miss = std::mem::take(&mut c.miss);
                let (mut ia, mut ic) = (miss.iter(), miss.iter());
                c.all.retain(|_| *ia.next().unwrap() < CARVE_N);
                c.all_col.retain(|_| *ic.next().unwrap() < CARVE_N);
                c.miss = miss.into_iter().filter(|&k| k < CARVE_N).collect();
                retain_pts(&mut c.pts, &mut c.col, |q| !del.contains(q));
                c.ver += 1;
                n += gone;
            }
        }
        self.n_carved += n;
        self.t_carve += c0.elapsed().as_secs_f64();
        n
    }

    /// 쌓는 청크의 TSDF 표면을 점으로 뽑아(all) 거름(pts)
    fn extract(c: &mut Chunk, occ: &HashMap<u64, u16>, vox: f64, min_obs: u8, below: f64) {
        let Some(t) = &c.tsdf else { return };
        let (mut all, mut col) = (Vec::new(), Vec::new());
        for (q, cc) in t.surface(vox as f32, min_obs, &|_| true) {
            let q = q.map(|x| x as f64 * 1000.0);
            if q.iter().any(|x| x.abs() > LIM_MM) {
                continue;
            }
            all.push(q.map(|x| x.round() as i16));
            col.push(cc);
        }
        (c.all, c.all_col) = (all, col);
        c.miss = vec![0; c.all.len()];
        c.ball = ball(&c.all);
        Self::filter(c, occ, vox, below);
    }

    /// 표면 점 전부(all)에서 세계 칸에 앞 청크 점(occ)이 이미 찬 점과 below 아래 점을 뺀 것을 pts 로. 바뀌면 판을 올림
    fn filter(c: &mut Chunk, occ: &HashMap<u64, u16>, vox: f64, below: f64) {
        let (mut pts, mut col) = (Vec::new(), Vec::new());
        for (q, cc) in c.all.iter().zip(&c.all_col) {
            let wz = (0..3).map(|k| c.r[2][k] * q[k] as f64 * 1e-3).sum::<f64>() + c.p[2];
            if wz >= below && occ.get(&bkey(world_cell(c, q, dup_cell(vox)))).is_none_or(|&n| n < dup_min(vox)) {
                pts.push(*q);
                col.push(*cc);
            }
        }
        if pts != c.pts {
            pts.shrink_to_fit();
            col.shrink_to_fit();
            (c.pts, c.col) = (pts, col);
            c.ver += 1;
        }
    }

    /// 쌓던 마지막 청크를 닫고(표면 점만 남기고 TSDF 를 버림) 그 점을 세계 칸에 올림
    fn close_last(&mut self) {
        let (min_obs, vox, below) = (self.min_obs, self.vox, self.below);
        if let Some(c) = self.chunks.last_mut()
            && c.tsdf.is_some()
        {
            Self::extract(c, &self.occ, vox, min_obs, below);
            c.tsdf = None;
        } else {
            return;
        }
        // 다시 본 자리: 기준 자세가 가장 가까운 앞 청크(CHUNK_M · CHUNK_DEG 안)에 새 점(pts)만 옮기고 이 청크는 없앰
        let n = self.chunks.len();
        let last = &self.chunks[n - 1];
        let near = (0..n - 1)
            .filter(|&j| self.chunks[j].tsdf.is_none() && rot_angle(&last.r, &self.chunks[j].r) < CHUNK_DEG.to_radians())
            .map(|j| (norm(&sub(&last.p, &self.chunks[j].p)), j))
            .filter(|x| x.0 < CHUNK_M)
            .min_by(|a, b| a.0.total_cmp(&b.0));
        let Some((_, j)) = near else {
            let c = &mut self.chunks[n - 1];
            c.all.shrink_to_fit();
            c.all_col.shrink_to_fit();
            occ_add(&mut self.occ, c, dup_cell(vox));
            return;
        };
        let c = self.chunks.pop().unwrap();
        self.dropped.push((c.id, c.pieces.len()));
        let t = &mut self.chunks[j];
        // 청크 c 좌표 → 세계 → 청크 t 좌표(mm)
        let (a, b) = (mm(&transpose(&t.r), &c.r), mv(&transpose(&t.r), &sub(&c.p, &t.p)));
        let mut added = vec![];
        for (q, cc) in c.pts.iter().zip(&c.col) {
            let w = add(&mv(&a, &[q[0] as f64 * 1e-3, q[1] as f64 * 1e-3, q[2] as f64 * 1e-3]), &b).map(|x| x * 1e3);
            if w.iter().all(|x| x.abs() <= LIM_MM) {
                let qt = w.map(|x| x.round() as i16);
                t.all.push(qt);
                t.all_col.push(*cc);
                t.pts.push(qt);
                t.col.push(*cc);
                added.push(qt);
            }
        }
        if !added.is_empty() {
            t.miss.resize(t.all.len(), 0);
            t.ball = ball(&t.all);
            t.ver += 1;
            for q in &added {
                let e = self.occ.entry(bkey(world_cell(t, q, dup_cell(vox)))).or_insert(0);
                *e = e.saturating_add(1);
            }
        }
    }

    /// 고친 키프레임 위치(순번 → 자세)로 청크 기준 자세를 고침: 바뀐 청크 수. 쌓던 청크는 닫는다(그 안 장면끼리 위치가 바뀌었을 수 있음)
    pub fn repose(&mut self, poses: &HashMap<u64, (M3, V3)>) -> usize {
        let c0 = std::time::Instant::now();
        self.close_last();
        let mut moved = HashSet::new();
        for c in &mut self.chunks {
            if let Some(kp) = c.seq.and_then(|s| poses.get(&s)) {
                let (r, p) = mul(kp, &c.rel);
                // 닻 자세 × rel 의 반올림 차는 움직임으로 보지 않음(0.1 mm · 약 0.0006°)
                if norm(&sub(&p, &c.p)) > 1e-4 || rot_angle(&r, &c.r) > 1e-5 {
                    (c.r, c.p) = (r, p);
                    c.pose_ver += 1;
                    moved.insert(c.id);
                }
            }
        }
        if let Some((s, r, p)) = &mut self.last_kf
            && let Some(kp) = poses.get(s)
        {
            (*r, *p) = *kp;
        }
        let n = moved.len();
        if n > 0 {
            self.dedupe();
        }
        self.n_repose += n;
        self.t_repose += c0.elapsed().as_secs_f64();
        n
    }

    /// 자세를 고친 뒤 세계 칸을 처음부터 다시 셈(청크 id 차례): 청크마다 표면 점 전부를 앞 청크들이 찬 곳에 대어 다시 거른다.
    /// 이어지기 전 새 지도(임시 위치)로 넣은 점이 이어진 뒤 옛 점과 겹치면 한 벌만 남고, 옛 자세로 막혔던 점은 막던 청크가 옮겨 가면 되살아남
    fn dedupe(&mut self) {
        let mut occ: HashMap<u64, u16> = HashMap::with_capacity(self.occ.len());
        let (vox, below) = (self.vox, self.below);
        for c in &mut self.chunks {
            if c.tsdf.is_some() {
                continue;
            }
            Self::filter(c, &occ, vox, below);
            occ_add(&mut occ, c, dup_cell(vox));
        }
        self.occ = occ;
    }

    /// 세계 자리가 inside 인 점 · TSDF 칸을 지운다: 지운 수
    fn cut_where(&mut self, zone: Option<&[(V3, V3)]>, inside: impl Fn(&V3) -> bool) -> usize {
        let vox = self.vox;
        let mut n = 0;
        for c in &mut self.chunks {
            let (r, p0) = (c.r, c.p);
            let world = |q: &[i16; 3]| add(&mv(&r, &[q[0] as f64 * 1e-3, q[1] as f64 * 1e-3, q[2] as f64 * 1e-3]), &p0);
            if let Some(t) = c.tsdf.as_mut() {
                // 면 뒤 잘림 띠의 칸도 그 면의 것: 이 청크의 보는 방향으로 잘림 두께까지 앞을 함께 봄
                let deep = (vox * TRUNC_VOX as f64).max(0.35 * TRUNC_Z as f64);
                let dir = [r[0][2], r[1][2], r[2][2]];
                let owned = |p: &V3| [0.0, 0.5, 1.0].iter().any(|k| inside(&std::array::from_fn(|j| p[j] - k * deep * dir[j])));
                for (k, blk) in t.blocks.iter_mut() {
                    let b = unkey(*k);
                    if !near_zone(zone, &add(&mv(&r, &block_mid(b, vox)), &p0), block_far(vox) + deep) {
                        continue;
                    }
                    for z in 0..BS {
                        for y in 0..BS {
                            for x in 0..BS {
                                let qc = [(b[0] * BS as i64 + x as i64) as f64, (b[1] * BS as i64 + y as i64) as f64, (b[2] * BS as i64 + z as i64) as f64].map(|v| (v + 0.5) * vox);
                                let v = &mut blk[vi(x, y, z)];
                                if v.w > 0.0 && owned(&add(&mv(&r, &qc), &p0)) {
                                    *v = Vox::default();
                                    n += 1;
                                }
                            }
                        }
                    }
                }
            }
            if near_zone(zone, &add(&mv(&r, &c.ball.0), &p0), c.ball.1) && c.all.iter().any(|q| inside(&world(q))) {
                let keep: Vec<bool> = c.all.iter().map(|q| !inside(&world(q))).collect();
                n += keep.iter().filter(|k| !**k).count();
                let mut it = keep.iter();
                c.all_col.retain(|_| *it.next().unwrap());
                if c.miss.len() == keep.len() {
                    let mut it = keep.iter();
                    c.miss.retain(|_| *it.next().unwrap());
                }
                c.all.retain(|q| !inside(&world(q)));
                retain_pts(&mut c.pts, &mut c.col, |q| !inside(&world(q)));
                c.ver += 1;
            }
        }
        if n > 0 {
            self.dedupe();
        }
        n
    }

    /// 지금까지의 표면 점 모두(세계 좌표, 쌓는 청크도)
    pub fn points(&self) -> Vec<(V3, [u8; 3])> {
        self.points_in(None)
    }

    /// zone(세계 상자들)에 닿을 수 있는 청크 · 블록의 표면 점(없으면 모두). 상자 밖의 점도 섞여 나온다
    pub fn points_in(&self, zone: Option<&[(V3, V3)]>) -> Vec<(V3, [u8; 3])> {
        let mut out = vec![];
        for c in &self.chunks {
            if c.tsdf.is_none() && !near_zone(zone, &add(&mv(&c.r, &c.ball.0), &c.p), c.ball.1) {
                continue;
            }
            let world = |q: V3| add(&mv(&c.r, &q), &c.p);
            match &c.tsdf {
                Some(t) => out.extend(t.surface(self.vox as f32, self.min_obs, &|b| near_zone(zone, &world(block_mid(b, self.vox)), block_far(self.vox))).into_iter().map(|(q, cc)| (world(q.map(|x| x as f64)), cc))),
                None => out.extend(c.pts.iter().zip(&c.col).map(|(q, cc)| (world(q.map(|x| x as f64 * 1e-3)), *cc))),
            }
        }
        out
    }

    /// 임자(own)가 있는 점을 떼어 (세계 자리, 색, 임자)로 돌려준다: 쌓는 청크의 TSDF 칸도 함께 비운다
    /// zone: 임자들의 점이 있을 수 있는 세계 상자들(그 밖의 청크 · 블록은 보지 않음)
    pub fn take(&mut self, zone: &[(V3, V3)], own: impl Fn(&V3) -> Option<u32>) -> Vec<(V3, [u8; 3], u32)> {
        let out: Vec<_> = self.points_in(Some(zone)).into_iter().filter_map(|(p, c)| own(&p).map(|id| (p, c, id))).collect();
        if !out.is_empty() {
            self.cut_where(Some(zone), |p| own(p).is_some());
        }
        out
    }

    /// 세계 점들을 닫은 청크 하나로 넣는다(놓은 물체: 카메라가 다시 보기 전에도 지도에 있게). 뒤 장면에서 빈 곳으로 보이면 다른 점처럼 지워진다
    pub fn put(&mut self, pts: &[(V3, [u8; 3])]) {
        let Some((o, _)) = pts.first() else { return };
        self.close_last();
        let q: Vec<[i16; 3]> = pts.iter().map(|(w, _)| sub(w, o).map(|x| (x * 1e3).round().clamp(-LIM_MM, LIM_MM) as i16)).collect();
        self.restore(self.next_id, I3, *o, q, pts.iter().map(|x| x.1).collect());
    }

    /// 앞 청크 점과 겹쳐 뺀 표면 점 수(지금 자세 기준)
    pub fn n_dup(&self) -> usize {
        self.chunks.iter().map(|c| c.all.len() - c.pts.len()).sum()
    }

    pub fn write_count(&self) -> usize {
        self.chunks.len()
    }
    pub fn n_points(&self) -> usize {
        self.chunks.iter().map(|c| c.pts.len()).sum()
    }
    pub fn bytes(&self) -> usize {
        self.chunks.iter().map(|c| c.bytes()).sum::<usize>() + self.added.capacity() * 9 + self.occ.capacity() * 11
    }

    /// 바뀐 청크 파일을 쓰고 목록 JSON 을 돌려줌(list: [id, 판, 점 수, r00..r22, px, py, pz]). 쌓는 중인 청크는 이때 표면을 뽑음
    pub fn write(&mut self, dir: &Path) -> serde_json::Value {
        let sub_dir = format!("chunks/{}", self.run);
        std::fs::create_dir_all(dir.join(&sub_dir)).unwrap();
        for (id, np) in std::mem::take(&mut self.dropped) {
            for k in 0..np {
                crate::out::remove_file(&dir.join(format!("{sub_dir}/c{}.bin", id as usize * PIECE_MAX + k)));
            }
        }
        let (min_obs, vox, below) = (self.min_obs, self.vox, self.below);
        let mut list = Vec::with_capacity(self.chunks.len());
        let mut total = 0usize;
        for c in &mut self.chunks {
            if c.ver != c.written {
                Self::extract(c, &self.occ, vox, min_obs, below);
                // 점을 조각 칸으로 나누고 조각마다 점 집합 해시(점마다 섞은 값의 합: 차례와 무관)
                let mut idx: Vec<Vec<usize>> = vec![vec![]; c.pieces.len()];
                let mut hs = vec![0u64; c.pieces.len()];
                for (i, q) in c.pts.iter().enumerate() {
                    let key = q.map(|x| x.div_euclid(PIECE_MM));
                    let n = c.pieces.len();
                    let k = *c.piece_of.entry(key).or_insert(n.min(PIECE_MAX - 1));
                    if k == n {
                        c.pieces.push((0, 0, 0));
                        idx.push(vec![]);
                        hs.push(0);
                    }
                    idx[k].push(i);
                    let [r, g, b] = c.col[i];
                    let v = (q[0] as u16 as u64) | (q[1] as u16 as u64) << 16 | (q[2] as u16 as u64) << 32 | (r as u64 ^ (g as u64) << 3 ^ (b as u64) << 6) << 48;
                    hs[k] = hs[k].wrapping_add(mix(v));
                }
                for (k, ix) in idx.iter().enumerate() {
                    let pc = &mut c.pieces[k];
                    if pc.0 > 0 && pc.1 == hs[k] && pc.2 as usize == ix.len() {
                        continue;
                    }
                    (pc.0, pc.1, pc.2) = (c.ver + 1, hs[k], ix.len() as u32);
                    let mut b = Vec::with_capacity(4 + ix.len() * 9);
                    b.extend_from_slice(&(ix.len() as u32).to_le_bytes());
                    for &i in ix.iter() {
                        for x in c.pts[i] {
                            b.extend_from_slice(&x.to_le_bytes());
                        }
                    }
                    for &i in ix.iter() {
                        b.extend_from_slice(&c.col[i]);
                    }
                    let dst = dir.join(format!("{sub_dir}/c{}.bin", c.id as usize * PIECE_MAX + k));
                    // 메모리 기억 폴더(실시간): 다 만든 바이트를 바로 서버에 건다. 기록 줄은 물체 사진 JPEG · PNG 압축 · PLY 짜기를 차례로 하는 줄이라
                    // 거기 서면 점 조각이 사진 압축 뒤에서 기다려, 목록은 먼저 나가고 점은 늦게 들어왔다
                    if crate::out::memory_only() {
                        crate::out::write_direct(&dst, b);
                    } else {
                        crate::out::write_owned(&dst, b);
                    }
                }
                c.written = c.ver;
            }
            let r4 = |x: f64| (x * 1e6).round() / 1e6;
            for (k, pc) in c.pieces.iter().enumerate() {
                total += pc.2 as usize;
                let mut e = vec![serde_json::json!(c.id as usize * PIECE_MAX + k), serde_json::json!(pc.0), serde_json::json!(pc.2)];
                for row in &c.r {
                    e.extend(row.iter().map(|x| serde_json::json!(r4(*x))));
                }
                e.extend(c.p.iter().map(|x| serde_json::json!(r4(*x))));
                list.push(serde_json::Value::Array(e));
            }
        }
        serde_json::json!({"run": self.run, "dir": sub_dir, "voxel": self.vox, "n": total, "chunks": self.chunks.len(), "list": list})
    }
}

/// 점 하나를 섞은 64 비트 값(splitmix64 마무리): 조각 점 집합 해시의 한 항
fn mix(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

static RUN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// 새 지도 번호(뷰어가 받은 청크를 비우게): 시각(ms) × 16 + 프로세스 안 순번
pub fn new_run() -> u64 {
    let t = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_millis() as u64);
    t * 16 + RUN.fetch_add(1, std::sync::atomic::Ordering::Relaxed) % 16
}

const I3: M3 = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

/// 닫은 청크 점을 지금 자세로 세계 칸(cell m)에 올림
fn occ_add(occ: &mut HashMap<u64, u16>, c: &Chunk, cell: f64) {
    for q in &c.pts {
        let e = occ.entry(bkey(world_cell(c, q, cell))).or_insert(0);
        *e = e.saturating_add(1);
    }
}

/// 점(mm)을 감싸는 구: 중심(m, 축마다 가운데) · 반지름(m)
fn ball(pts: &[[i16; 3]]) -> (V3, f64) {
    if pts.is_empty() {
        return ([0.0; 3], 0.0);
    }
    let (mut lo, mut hi) = ([i16::MAX; 3], [i16::MIN; 3]);
    for q in pts {
        for i in 0..3 {
            lo[i] = lo[i].min(q[i]);
            hi[i] = hi[i].max(q[i]);
        }
    }
    let c: V3 = std::array::from_fn(|i| (lo[i] as f64 + hi[i] as f64) * 0.5e-3);
    let h: V3 = std::array::from_fn(|i| (hi[i] as f64 - lo[i] as f64) * 0.5e-3);
    (c, norm(&h))
}

/// keep 이 거짓인 점(과 색)을 지움: 지운 수
fn retain_pts(pts: &mut Vec<[i16; 3]>, col: &mut Vec<[u8; 3]>, keep: impl Fn(&[i16; 3]) -> bool) -> usize {
    let k: Vec<bool> = pts.iter().map(&keep).collect();
    let l = pts.len();
    let mut it = k.iter();
    pts.retain(|_| *it.next().unwrap());
    let mut it = k.iter();
    col.retain(|_| *it.next().unwrap());
    l - pts.len()
}

/// 청크 점의 세계 칸(cell m) 번호
fn world_cell(c: &Chunk, q: &[i16; 3], cell: f64) -> [i64; 3] {
    let w = add(&mv(&c.r, &[q[0] as f64 * 1e-3, q[1] as f64 * 1e-3, q[2] as f64 * 1e-3]), &c.p);
    w.map(|v| (v / cell).floor() as i64)
}

/// a⁻¹ · b
fn inv_mul(a: &(M3, V3), b: &(M3, V3)) -> (M3, V3) {
    let rt = transpose(&a.0);
    (mm(&rt, &b.0), mv(&rt, &sub(&b.1, &a.1)))
}

/// a · b
fn mul(a: &(M3, V3), b: &(M3, V3)) -> (M3, V3) {
    (mm(&a.0, &b.0), add(&mv(&a.0, &b.1), &a.1))
}


fn rot_angle(a: &M3, b: &M3) -> f64 {
    let t: f64 = (0..3).map(|i| (0..3).map(|j| a[i][j] * b[i][j]).sum::<f64>()).sum();
    ((t - 1.0) / 2.0).clamp(-1.0, 1.0).acos()
}

#[cfg(test)]
mod tests {
    use super::*;
    const I: M3 = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    const K: [f64; 4] = [100.0, 100.0, 80.0, 60.0];
    const W: usize = 160;
    const H: usize = 120;

    /// 160×120 화소(간격 1) 격자, 깊이는 화소마다 dz(u, v)
    fn grid(mut dz: impl FnMut(usize, usize) -> f32) -> (Vec<f32>, Vec<u8>) {
        let d = (0..W * H).map(|i| dz(i % W, i / W)).collect();
        (d, vec![100; W * H * 3])
    }
    fn frame<'a>(g: &'a (Vec<f32>, Vec<u8>)) -> Frame<'a> {
        Frame { k: K, step: 1, off: [0, 0], gw: W, gh: H, d: &g.0, rgb: &g.1, free: &[] }
    }
    /// 청크 점(세계 좌표 m)
    fn world(m: &ChunkMap, i: usize) -> Vec<V3> {
        let c = &m.chunks[i];
        c.pts.iter().map(|q| add(&mv(&c.r, &q.map(|x| x as f64 * 1e-3)), &c.p)).collect()
    }

    #[test]
    fn plane_surface_at_depth() {
        // 1.503 m 평면을 세 번: 표면 점은 모두 5 mm 안
        let mut m = ChunkMap::new(0.02, 2);
        let g = grid(|_, _| 1.503);
        for s in 0..3 {
            m.add(Some(s), &I, &[0.0; 3], &frame(&g));
        }
        m.close_last();
        let w = world(&m, 0);
        assert!(w.len() > 1000, "{}", w.len());
        assert!(w.iter().all(|p| (p[2] - 1.503).abs() < 0.005));
    }

    #[test]
    fn cut_removes_points_in_box() {
        // 닫힌 청크 평면에서 x < 0 쪽 상자를 떼면 그 안 점은 0, 밖 점은 그대로
        let mut m = ChunkMap::new(0.02, 2);
        let g = grid(|_, _| 1.503);
        for s in 0..3 {
            m.add(Some(s), &I, &[0.0; 3], &frame(&g));
        }
        m.close_last();
        let before = world(&m, 0);
        let (lo, hi) = ([-1.0, -1.0, 1.4], [0.0, 1.0, 1.6]);
        let inn = |p: &V3| (0..3).all(|k| p[k] >= lo[k] && p[k] <= hi[k]);
        let n_in = before.iter().filter(|p| inn(p)).count();
        assert!(n_in > 100);
        assert!(m.cut_where(None, |p| (0..3).all(|k| p[k] >= lo[k] && p[k] <= hi[k])) >= n_in);
        let after = world(&m, 0);
        assert_eq!(after.iter().filter(|p| inn(p)).count(), 0);
        assert_eq!(after.len(), before.len() - n_in);
    }

    #[test]
    fn finer_cells_drop_the_same_misplaced_layer() {
        // 같은 면을 1.2 mm 씩 어긋난 청크 여럿으로 봄: 점 칸 2 mm 든 1 mm 든 겹쳐 남는 면의 몫이 비슷함
        let layers = |vox: f64| {
            let mut m = ChunkMap::new(vox, 1);
            let n = (0.06 / vox) as i32;
            for k in 0..8u32 {
                let pts: Vec<[i16; 3]> = (0..n * n).map(|i| [((i % n) as f64 * vox * 1e3) as i16, ((i / n) as f64 * vox * 1e3) as i16, 0]).collect();
                m.restore(k, I, [0.0, 0.0, 0.0012 * (k % 3) as f64], pts.clone(), vec![[9; 3]; pts.len()]);
            }
            m.dedupe();
            m.n_points() as f64 / (n * n) as f64
        };
        let (a, b) = (layers(0.002), layers(0.001));
        assert_eq!((dup_min(0.01), dup_min(0.002), dup_min(0.001)), (6, 6, 24));
        assert!(b < 8.0 && b <= 1.25 * a, "겹: 2 mm 칸 {a:.1}, 1 mm 칸 {b:.1}");
    }

    #[test]
    fn taken_points_come_back_where_they_are_put() {
        // 쌓는 중인 평면에서 물체 점(y < 0)만 들어 옮겨 놓음: 상자 안 물체 점은 비고 상자 안 다른 점(y ≥ 0)은 남음, 든 점은 새 자리에 그대로,
        // 그 뒤 장면도 계속 들어감(실물 wrong_held_1222: 잘못 쥔 테이프 둘레 상자가 통째로 비어 지도 가운데 구멍)
        let mut m = ChunkMap::new(0.02, 2);
        let g = grid(|_, _| 1.503);
        for s in 0..3 {
            m.add(Some(s), &I, &[0.0; 3], &frame(&g));
        }
        let (lo, hi) = ([-0.3, -0.3, 1.4], [0.0, 0.3, 1.6]);
        let up: Vec<(V3, [u8; 3])> = m.take(&[(lo, hi)], |p| ((0..3).all(|k| p[k] >= lo[k] && p[k] <= hi[k]) && p[1] < 0.0).then_some(7)).into_iter().map(|(p, c, id)| {
            assert_eq!(id, 7);
            (p, c)
        }).collect();
        assert!(up.len() > 50 && up.iter().all(|(p, _)| p[1] < 0.0 && p[0] <= 0.0), "{}", up.len());
        let inn = |p: &V3| (0..3).all(|k| p[k] >= lo[k] && p[k] <= hi[k]);
        assert!(!m.points().iter().any(|(p, _)| inn(p) && p[1] < 0.0));
        assert!(m.points().iter().any(|(p, _)| inn(p) && p[1] > 0.01), "상자 안 물체 아닌 점이 남음");
        m.put(&up.iter().map(|(p, c)| ([p[0] + 2.0, p[1], p[2]], *c)).collect::<Vec<_>>());
        let w = world(&m, 1);
        assert_eq!(w.len(), up.len());
        assert!(w.iter().zip(&up).all(|(a, (b, _))| (a[0] - b[0] - 2.0).abs() < 0.001 && (a[2] - b[2]).abs() < 0.001));
        m.add(Some(3), &I, &[0.0; 3], &frame(&g));
        assert_eq!(m.chunks.len(), 3);
        assert!(m.chunks[2].tsdf.is_some());
    }

    #[test]
    fn noisy_views_get_thinner() {
        // 깊이 잡음(±15 mm 고른 분포)이 낀 평면 두 장: 표면 점의 두께(표준편차)가 날 점보다 얇음
        let mut rng = 12345u64;
        let mut noise = move || {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((rng >> 33) as f32 / (1u64 << 31) as f32 - 0.5) * 0.03
        };
        let views: Vec<_> = (0..2).map(|_| grid(|_, _| 1.5 + noise())).collect();
        let sd = |z: &[f64]| {
            let mu = z.iter().sum::<f64>() / z.len() as f64;
            (z.iter().map(|x| (x - mu).powi(2)).sum::<f64>() / z.len() as f64).sqrt()
        };
        let raw: Vec<f64> = views.iter().flat_map(|g| g.0.iter().map(|&z| z as f64)).collect();
        let mut m = ChunkMap::new(0.02, 2);
        for g in &views {
            m.add(None, &I, &[0.0; 3], &frame(g));
        }
        m.close_last();
        let z: Vec<f64> = world(&m, 0).iter().map(|p| p[2]).collect();
        assert!(z.len() > 1000);
        assert!(sd(&z) < 0.8 * sd(&raw), "{} vs {}", sd(&z), sd(&raw));
        assert!((z.iter().sum::<f64>() / z.len() as f64 - 1.5).abs() < 0.003);
    }

    #[test]
    fn hand_removed_after_seen_through() {
        // 1.0 m 에 손(가운데 조각)이 든 청크를 닫은 뒤, 손 없이 뒤 1.5 m 면이 보이는 장면이 이어지면 손 점이 지워지고 면은 남음
        let mut m = ChunkMap::new(0.02, 1);
        let hand = grid(|u, v| if (60..100).contains(&u) && (40..80).contains(&v) { 1.0 } else { 1.5 });
        let wall = grid(|_, _| 1.5);
        for _ in 0..CHUNK_KF {
            m.add(None, &I, &[0.0; 3], &frame(&hand));
        }
        m.add(None, &I, &[0.0; 3], &frame(&wall));
        assert!(world(&m, 0).iter().any(|p| p[2] < 1.2));
        for _ in 0..CARVE_N as usize * CARVE_EVERY {
            m.add(None, &I, &[0.0; 3], &frame(&wall));
        }
        let w = world(&m, 0);
        assert!(m.n_carved > 100, "{}", m.n_carved);
        assert!(w.iter().all(|p| p[2] > 1.4), "{:?}", w.iter().find(|p| p[2] <= 1.4));
        assert!(w.len() > 1000, "{}", w.len());
    }

    #[test]
    fn low_thing_taken_from_the_desk_leaves_no_points_with_sensor_depth() {
        // 0.28 m 앞 책상에 높이 2 cm 물건이 있다가 떠남: 센서 문턱이면 그 점이 지워지고 책상은 남음
        let mut m = ChunkMap::new(0.002, 1);
        m.carve_at = CARVE_FINE;
        let thing = grid(|u, v| if (60..100).contains(&u) && (40..80).contains(&v) { 0.26 } else { 0.28 });
        let desk = grid(|_, _| 0.28);
        for _ in 0..CHUNK_KF {
            m.add(None, &I, &[0.0; 3], &frame(&thing));
        }
        for _ in 0..CARVE_N as usize * CARVE_EVERY + 1 {
            m.add(None, &I, &[0.0; 3], &frame(&desk));
        }
        let w = world(&m, 0);
        assert!(m.n_carved > 100 && w.len() > 1000, "{} {}", m.n_carved, w.len());
        assert!(w.iter().all(|p| p[2] > 0.274), "{:?}", w.iter().find(|p| p[2] <= 0.274));
    }

    #[test]
    fn once_seen_and_flying_points_dropped() {
        // 한 번만 본 면은 min_obs 2 에서 점이 되지 않음
        let mut m = ChunkMap::new(0.02, 2);
        let g = grid(|_, _| 1.5);
        m.add(None, &I, &[0.0; 3], &frame(&g));
        m.close_last();
        assert!(m.chunks[0].pts.is_empty());
        // 한 장에만 1.0 m 에 뜬 조각(날린 화소): 뒤 평면을 지나 본 두 장이 빈 곳으로 지워 min_obs 1 이어도 남지 않음
        let mut m = ChunkMap::new(0.02, 1);
        let fly = grid(|u, v| if (70..90).contains(&u) && (50..70).contains(&v) { 1.0 } else { 1.5 });
        m.add(None, &I, &[0.0; 3], &frame(&fly));
        for _ in 0..2 {
            m.add(None, &I, &[0.0; 3], &frame(&g));
        }
        m.close_last();
        let w = world(&m, 0);
        assert!(w.len() > 1000);
        assert!(w.iter().all(|p| p[2] > 1.4), "{:?}", w.iter().find(|p| p[2] <= 1.4));
    }

    #[test]
    fn grazing_floor_kept() {
        // 카메라 0.5 m 위에서 수평으로 본 바닥(0.6–1.7 m, 시선과 면 법선 코사인 0.3–0.6): 칸 기둥 70 % 넘게 덮고 1 cm 안
        let mut m = ChunkMap::new(0.02, 2);
        let g = grid(|_, v| {
            let ay = (v as f32 - 60.0) / 100.0;
            let z = if ay > 0.0 { 0.5 / ay } else { 0.0 };
            if z > 0.6 && z < 1.7 { z } else { 0.0 }
        });
        for s in 0..3 {
            m.add(None, &I, &[0.01 * s as f64, 0.0, 0.0], &frame(&g));
        }
        m.close_last();
        let w = world(&m, 0);
        let mut cols: Vec<(i64, i64)> = w.iter().map(|p| ((p[0] / 0.02).floor() as i64, (p[2] / 0.02).floor() as i64)).collect();
        cols.sort_unstable();
        cols.dedup();
        // 기대 기둥 수: 시야 폭(1.6 z) × 깊이 0.6–1.7 m / (2 cm)²
        let want: f64 = (0..110).map(|i| 1.6 * (0.6 + 0.01 * i as f64) * 0.01).sum::<f64>() / 0.0004;
        assert!(cols.len() as f64 > 0.7 * want, "{} / {want:.0}", cols.len());
        assert!(w.iter().all(|p| (p[1] - 0.5).abs() < 0.01));
    }

    #[test]
    fn chunk_points_follow_pose() {
        let mut m = ChunkMap::new(0.02, 1);
        let g = grid(|_, _| 1.0);
        m.add(Some(7), &I, &[1.0, 0.0, 0.0], &frame(&g));
        // 루프 클로저: 기준 키프레임이 2 m 옮겨짐 → 점은 그대로, 자세만
        let mut poses = HashMap::new();
        poses.insert(7u64, (I, [3.0, 0.0, 0.0]));
        assert_eq!(m.repose(&poses), 1);
        assert_eq!(m.chunks[0].p, [3.0, 0.0, 0.0]);
        let n = m.chunks[0].pts.len();
        assert!(n > 1000 && m.chunks[0].tsdf.is_none());
        assert!(m.chunks[0].pts.iter().all(|q| (q[2] - 1000).abs() <= 5));
        // 같은 보관 장면은 다시 넣지 않음
        m.add(Some(7), &I, &[3.0, 0.0, 0.0], &frame(&g));
        assert_eq!(m.chunks.len(), 1);
    }

    #[test]
    fn chunk_without_kf_borrows_previous_anchor() {
        let mut m = ChunkMap::new(0.02, 1);
        let g = grid(|_, _| 1.0);
        // 보관 장면(순번 7) 청크 다음, 1 m 옮겨 보관 장면 없이만 쌓은 청크(카메라를 세워 둔 자리) → 순번 7 을 닻으로 빌림
        m.add(Some(7), &I, &[0.0, 0.0, 0.0], &frame(&g));
        m.add(None, &I, &[1.0, 0.0, 0.0], &frame(&g));
        m.add(None, &I, &[1.0, 0.0, 0.0], &frame(&g));
        assert_eq!((m.chunks[1].seq, m.chunks[1].own), (Some(7), false));
        // 루프 클로저로 순번 7 이 2 m 옮겨지면 두 청크가 같이 옮겨 감
        let mut poses = HashMap::new();
        poses.insert(7u64, (I, [0.0, 2.0, 0.0]));
        assert_eq!(m.repose(&poses), 2);
        assert_eq!(m.chunks[1].p, [1.0, 2.0, 0.0]);
        // 고친 뒤(새 자세로 들어오는) 다음 청크도 고친 닻 자세 기준으로 빌림, 그 청크에 보관 장면(순번 9)이 들면 그 장면으로 바꿈
        m.add(None, &I, &[2.0, 2.0, 0.0], &frame(&g));
        assert!(m.chunks[2].seq == Some(7) && m.chunks[2].rel.1 == [2.0, 0.0, 0.0]);
        m.add(Some(9), &I, &[2.1, 2.0, 0.0], &frame(&g));
        assert_eq!((m.chunks[2].seq, m.chunks[2].own), (Some(9), true));
        assert!((m.chunks[2].rel.1[0] + 0.1).abs() < 1e-9);
    }

    #[test]
    fn revisits_join_the_first_chunk_and_anchor_follows_later_kf() {
        let mut m = ChunkMap::new(0.02, 1);
        let g = grid(|_, _| 1.51);
        // 보관 안 된 장면으로 청크 시작, 같은 청크의 다음 장면이 보관 장면(순번 5) → 닻
        m.add(None, &I, &[0.0, 0.0, 0.0], &frame(&g));
        m.add(Some(5), &I, &[0.1, 0.0, 0.0], &frame(&g));
        assert_eq!(m.chunks[0].seq, Some(5));
        m.close_last();
        let n0 = m.chunks[0].pts.len();
        assert!(n0 > 1000);
        // 같은 자리에서 같은 벽을 여섯 번 더 봄: 새 청크는 닫을 때 첫 청크로 합쳐지고(청크 하나), 3 cm 칸이 DUP_MIN 개로 차면 더 늘지 않음
        for s in 0..6 {
            m.add(Some(10 + s), &I, &[0.0, 0.0, 0.0], &frame(&g));
            m.add(None, &I, &[0.1, 0.0, 0.0], &frame(&g));
            m.close_last();
        }
        assert_eq!(m.chunks.len(), 1);
        let n = m.chunks[0].pts.len();
        assert!(n >= n0 && n <= 4 * n0, "{n0} → {n}");
        assert_eq!(m.dropped.len(), 6);
        // 닻 장면이 옮겨지면 청크도 같은 몫(rel)만큼: 기준 (0,0,0) 이 닻 (0.1,0,0) 에서 −0.1 → 새 닻 (10.1,0,0) 이면 (10,0,0), 세계 칸도 새 자리로
        let mut poses = HashMap::new();
        poses.insert(5u64, (I, [10.1, 0.0, 0.0]));
        assert_eq!(m.repose(&poses), 1);
        assert!((m.chunks[0].p[0] - 10.0).abs() < 1e-9);
        let vk = |x: f64| bkey([x, 0.0, 1.51].map(|v| (v / 0.03).floor() as i64));
        assert!(m.occ.contains_key(&vk(10.01)) && !m.occ.contains_key(&vk(0.01)));
    }
}
