//! MuJoCo `mju_*` / `mji_*` 수학 함수. 덧셈 순서를 C(AVX 빌드)와 같게 둬서 결과가 비트 단위로 같다.

pub const MINVAL: f64 = 1e-15;
pub const MAXVAL: f64 = 1e10;
pub const PI: f64 = std::f64::consts::PI;
pub const MINIMP: f64 = 0.0001;
pub const MAXIMP: f64 = 0.9999;

pub type V3 = [f64; 3];
pub type Q4 = [f64; 4];
pub type M9 = [f64; 9];

#[inline]
pub fn sqrt(x: f64) -> f64 {
    x.sqrt()
}
#[inline]
pub fn sin(x: f64) -> f64 {
    // sin·cos 가 sincos 하나로 합쳐지면 cos 가 1ulp 다르다(glibc). MuJoCo 처럼 따로 부른다.
    std::hint::black_box(x).sin()
}
#[inline]
pub fn cos(x: f64) -> f64 {
    std::hint::black_box(x).cos()
}
#[inline]
pub fn atan2(y: f64, x: f64) -> f64 {
    y.atan2(x)
}
#[inline]
pub fn exp(x: f64) -> f64 {
    x.exp()
}
#[inline]
pub fn pow(x: f64, y: f64) -> f64 {
    x.powf(y)
}

// ------------------------------------------------------------------ 3D
#[inline]
pub fn v3(s: &[f64]) -> V3 {
    [s[0], s[1], s[2]]
}
#[inline]
pub fn q4(s: &[f64]) -> Q4 {
    [s[0], s[1], s[2], s[3]]
}
#[inline]
pub fn m9(s: &[f64]) -> M9 {
    let mut r = [0.0; 9];
    r.copy_from_slice(&s[..9]);
    r
}
#[inline]
pub fn add3(a: &[f64], b: &[f64]) -> V3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}
#[inline]
pub fn sub3(a: &[f64], b: &[f64]) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
#[inline]
pub fn scl3(a: &[f64], s: f64) -> V3 {
    [a[0] * s, a[1] * s, a[2] * s]
}
#[inline]
pub fn add_to3(r: &mut [f64], a: &[f64]) {
    r[0] += a[0];
    r[1] += a[1];
    r[2] += a[2];
}
#[inline]
pub fn sub_from3(r: &mut [f64], a: &[f64]) {
    r[0] -= a[0];
    r[1] -= a[1];
    r[2] -= a[2];
}
/// r += a*s
#[inline]
pub fn add_to_scl3(r: &mut [f64], a: &[f64], s: f64) {
    r[0] += a[0] * s;
    r[1] += a[1] * s;
    r[2] += a[2] * s;
}
/// a + s*b (mju_addScl3: scl*vec2 순서)
#[inline]
pub fn add_scl3(a: &[f64], b: &[f64], s: f64) -> V3 {
    [a[0] + s * b[0], a[1] + s * b[1], a[2] + s * b[2]]
}
#[inline]
pub fn dot3(a: &[f64], b: &[f64]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
#[inline]
pub fn norm3(a: &[f64]) -> f64 {
    sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2])
}
#[inline]
pub fn dist3(a: &[f64], b: &[f64]) -> f64 {
    let d = sub3(a, b);
    sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2])
}
/// mju_normalize3: 길이를 돌려주고 제자리 정규화
#[inline]
pub fn normalize3(v: &mut [f64]) -> f64 {
    let n = sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
    if n < MINVAL {
        v[0] = 1.0;
        v[1] = 0.0;
        v[2] = 0.0;
    } else {
        let inv = 1.0 / n;
        v[0] *= inv;
        v[1] *= inv;
        v[2] *= inv;
    }
    n
}
#[inline]
pub fn cross(a: &[f64], b: &[f64]) -> V3 {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}
#[inline]
pub fn mul_mat_vec3(m: &[f64], v: &[f64]) -> V3 {
    [
        m[0] * v[0] + m[1] * v[1] + m[2] * v[2],
        m[3] * v[0] + m[4] * v[1] + m[5] * v[2],
        m[6] * v[0] + m[7] * v[1] + m[8] * v[2],
    ]
}
#[inline]
pub fn mul_mat_t_vec3(m: &[f64], v: &[f64]) -> V3 {
    [
        m[0] * v[0] + m[3] * v[1] + m[6] * v[2],
        m[1] * v[0] + m[4] * v[1] + m[7] * v[2],
        m[2] * v[0] + m[5] * v[1] + m[8] * v[2],
    ]
}
pub fn mul_mat_mat3(a: &[f64], b: &[f64]) -> M9 {
    [
        a[0] * b[0] + a[1] * b[3] + a[2] * b[6],
        a[0] * b[1] + a[1] * b[4] + a[2] * b[7],
        a[0] * b[2] + a[1] * b[5] + a[2] * b[8],
        a[3] * b[0] + a[4] * b[3] + a[5] * b[6],
        a[3] * b[1] + a[4] * b[4] + a[5] * b[7],
        a[3] * b[2] + a[4] * b[5] + a[5] * b[8],
        a[6] * b[0] + a[7] * b[3] + a[8] * b[6],
        a[6] * b[1] + a[7] * b[4] + a[8] * b[7],
        a[6] * b[2] + a[7] * b[5] + a[8] * b[8],
    ]
}
pub fn mul_mat_t_mat3(a: &[f64], b: &[f64]) -> M9 {
    [
        a[0] * b[0] + a[3] * b[3] + a[6] * b[6],
        a[0] * b[1] + a[3] * b[4] + a[6] * b[7],
        a[0] * b[2] + a[3] * b[5] + a[6] * b[8],
        a[1] * b[0] + a[4] * b[3] + a[7] * b[6],
        a[1] * b[1] + a[4] * b[4] + a[7] * b[7],
        a[1] * b[2] + a[4] * b[5] + a[7] * b[8],
        a[2] * b[0] + a[5] * b[3] + a[8] * b[6],
        a[2] * b[1] + a[5] * b[4] + a[8] * b[7],
        a[2] * b[2] + a[5] * b[5] + a[8] * b[8],
    ]
}
pub fn mul_mat_mat_t3(a: &[f64], b: &[f64]) -> M9 {
    [
        a[0] * b[0] + a[1] * b[1] + a[2] * b[2],
        a[0] * b[3] + a[1] * b[4] + a[2] * b[5],
        a[0] * b[6] + a[1] * b[7] + a[2] * b[8],
        a[3] * b[0] + a[4] * b[1] + a[5] * b[2],
        a[3] * b[3] + a[4] * b[4] + a[5] * b[5],
        a[3] * b[6] + a[4] * b[7] + a[5] * b[8],
        a[6] * b[0] + a[7] * b[1] + a[8] * b[2],
        a[6] * b[3] + a[7] * b[4] + a[8] * b[5],
        a[6] * b[6] + a[7] * b[7] + a[8] * b[8],
    ]
}
pub fn transpose3(m: &[f64]) -> M9 {
    [m[0], m[3], m[6], m[1], m[4], m[7], m[2], m[5], m[8]]
}

// ------------------------------------------------------------------ 쿼터니언
/// mju_normalize4 (AVX 판과 같은 덧셈 순서)
#[inline]
pub fn normalize4(v: &mut [f64]) -> f64 {
    let n = sqrt((v[0] * v[0] + v[1] * v[1]) + (v[2] * v[2] + v[3] * v[3]));
    if n < MINVAL {
        v[0] = 1.0;
        v[1] = 0.0;
        v[2] = 0.0;
        v[3] = 0.0;
    } else if (n - 1.0).abs() > MINVAL {
        let inv = 1.0 / n;
        v[0] *= inv;
        v[1] *= inv;
        v[2] *= inv;
        v[3] *= inv;
    }
    n
}
#[inline]
pub fn mul_quat(a: &[f64], b: &[f64]) -> Q4 {
    [
        (a[0] * b[0] - a[1] * b[1]) + (-a[2] * b[2] - a[3] * b[3]),
        (a[0] * b[1] + a[1] * b[0]) + (a[2] * b[3] - a[3] * b[2]),
        (a[0] * b[2] - a[1] * b[3]) + (a[2] * b[0] + a[3] * b[1]),
        (a[0] * b[3] + a[1] * b[2]) + (-a[2] * b[1] + a[3] * b[0]),
    ]
}
#[inline]
pub fn neg_quat(q: &[f64]) -> Q4 {
    [q[0], -q[1], -q[2], -q[3]]
}
/// mju_mulQuatAxis
#[inline]
pub fn mul_quat_axis(q: &[f64], a: &[f64]) -> Q4 {
    [
        -q[1] * a[0] - q[2] * a[1] - q[3] * a[2],
        q[0] * a[0] - q[3] * a[1] + q[2] * a[2],
        q[3] * a[0] + q[0] * a[1] - q[1] * a[2],
        -q[2] * a[0] + q[1] * a[1] + q[0] * a[2],
    ]
}
/// mji_rotVecQuat (영벡터 검사 없음)
#[inline]
pub fn rot_vec_quat_i(v: &[f64], q: &[f64]) -> V3 {
    if q[0] == 1.0 && q[1] == 0.0 && q[2] == 0.0 && q[3] == 0.0 {
        return v3(v);
    }
    let t = [
        q[0] * v[0] + q[2] * v[2] - q[3] * v[1],
        q[0] * v[1] + q[3] * v[0] - q[1] * v[2],
        q[0] * v[2] + q[1] * v[1] - q[2] * v[0],
    ];
    [
        v[0] + 2.0 * (q[2] * t[2] - q[3] * t[1]),
        v[1] + 2.0 * (q[3] * t[0] - q[1] * t[2]),
        v[2] + 2.0 * (q[1] * t[1] - q[2] * t[0]),
    ]
}
/// mju_rotVecQuat (영벡터면 0)
#[inline]
pub fn rot_vec_quat(v: &[f64], q: &[f64]) -> V3 {
    if v[0] == 0.0 && v[1] == 0.0 && v[2] == 0.0 {
        return [0.0; 3];
    }
    rot_vec_quat_i(v, q)
}
#[inline]
pub fn axis_angle2quat(axis: &[f64], angle: f64) -> Q4 {
    if angle == 0.0 {
        return [1.0, 0.0, 0.0, 0.0];
    }
    let s = sin(angle * 0.5);
    [cos(angle * 0.5), axis[0] * s, axis[1] * s, axis[2] * s]
}
pub fn quat2mat(q: &[f64]) -> M9 {
    if q[0] == 1.0 && q[1] == 0.0 && q[2] == 0.0 && q[3] == 0.0 {
        return [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
    }
    let q00 = q[0] * q[0];
    let q01 = q[0] * q[1];
    let q02 = q[0] * q[2];
    let q03 = q[0] * q[3];
    let q11 = q[1] * q[1];
    let q12 = q[1] * q[2];
    let q13 = q[1] * q[3];
    let q22 = q[2] * q[2];
    let q23 = q[2] * q[3];
    let q33 = q[3] * q[3];
    [
        (q00 - q22) + (q11 - q33),
        2.0 * (q12 - q03),
        2.0 * (q13 + q02),
        2.0 * (q12 + q03),
        (q00 + q22) - (q11 + q33),
        2.0 * (q23 - q01),
        2.0 * (q13 - q02),
        2.0 * (q23 + q01),
        (q00 - q22) - (q11 - q33),
    ]
}
pub fn mat2quat(m: &[f64]) -> Q4 {
    let mut q = [0.0; 4];
    if m[0] + m[4] + m[8] > 0.0 {
        q[0] = 0.5 * sqrt(1.0 + m[0] + m[4] + m[8]);
        q[1] = 0.25 * (m[7] - m[5]) / q[0];
        q[2] = 0.25 * (m[2] - m[6]) / q[0];
        q[3] = 0.25 * (m[3] - m[1]) / q[0];
    } else if m[0] > m[4] && m[0] > m[8] {
        q[1] = 0.5 * sqrt(1.0 + m[0] - m[4] - m[8]);
        q[0] = 0.25 * (m[7] - m[5]) / q[1];
        q[2] = 0.25 * (m[1] + m[3]) / q[1];
        q[3] = 0.25 * (m[2] + m[6]) / q[1];
    } else if m[4] > m[8] {
        q[2] = 0.5 * sqrt(1.0 - m[0] + m[4] - m[8]);
        q[0] = 0.25 * (m[2] - m[6]) / q[2];
        q[1] = 0.25 * (m[1] + m[3]) / q[2];
        q[3] = 0.25 * (m[5] + m[7]) / q[2];
    } else {
        q[3] = 0.5 * sqrt(1.0 - m[0] - m[4] + m[8]);
        q[0] = 0.25 * (m[3] - m[1]) / q[3];
        q[1] = 0.25 * (m[2] + m[6]) / q[3];
        q[2] = 0.25 * (m[5] + m[7]) / q[3];
    }
    normalize4(&mut q);
    q
}
/// mju_quatIntegrate: quat 을 각속도 vel*scale 만큼 돌린다
pub fn quat_integrate(quat: &mut [f64], vel: &[f64], scale: f64) {
    let mut t = v3(vel);
    let angle = scale * normalize3(&mut t);
    let qrot = axis_angle2quat(&t, angle);
    normalize4(quat);
    let r = mul_quat(quat, &qrot);
    quat[..4].copy_from_slice(&r);
}
/// mju_quat2Vel
pub fn quat2vel(q: &[f64], dt: f64) -> V3 {
    let mut axis = [q[1], q[2], q[3]];
    let s = normalize3(&mut axis);
    let mut speed = 2.0 * atan2(s, q[0]);
    if speed > PI {
        speed -= 2.0 * PI;
    }
    speed /= dt;
    scl3(&axis, speed)
}
/// mju_subQuat: qa - qb 를 3D 각속도로
pub fn sub_quat(qa: &[f64], qb: &[f64]) -> V3 {
    let qneg = neg_quat(qb);
    let qdif = mul_quat(&qneg, qa);
    quat2vel(&qdif, 1.0)
}
/// mju_mulPose
pub fn mul_pose(pos1: &[f64], q1: &[f64], pos2: &[f64], q2: &[f64]) -> (V3, Q4) {
    let mut p = rot_vec_quat_i(pos2, q1);
    add_to3(&mut p, pos1);
    let mut q = mul_quat(q1, q2);
    normalize4(&mut q);
    (p, q)
}
pub fn euler2quat(e: &[f64], seq: &[u8; 3]) -> Q4 {
    let mut tmp = [1.0, 0.0, 0.0, 0.0];
    for i in 0..3 {
        let mut rot = [cos(e[i] / 2.0), 0.0, 0.0, 0.0];
        let sa = sin(e[i] / 2.0);
        match seq[i].to_ascii_lowercase() {
            b'x' => rot[1] = sa,
            b'y' => rot[2] = sa,
            _ => rot[3] = sa,
        }
        tmp = if seq[i].is_ascii_lowercase() { mul_quat(&tmp, &rot) } else { mul_quat(&rot, &tmp) };
    }
    tmp
}

// ------------------------------------------------------------------ 공간 대수
pub fn cross_motion(vel: &[f64], v: &[f64]) -> [f64; 6] {
    let mut r = [
        -vel[2] * v[1] + vel[1] * v[2],
        vel[2] * v[0] - vel[0] * v[2],
        -vel[1] * v[0] + vel[0] * v[1],
        -vel[2] * v[4] + vel[1] * v[5],
        vel[2] * v[3] - vel[0] * v[5],
        -vel[1] * v[3] + vel[0] * v[4],
    ];
    r[3] += -vel[5] * v[1] + vel[4] * v[2];
    r[4] += vel[5] * v[0] - vel[3] * v[2];
    r[5] += -vel[4] * v[0] + vel[3] * v[1];
    r
}
pub fn cross_force(vel: &[f64], f: &[f64]) -> [f64; 6] {
    let mut r = [
        -vel[2] * f[1] + vel[1] * f[2],
        vel[2] * f[0] - vel[0] * f[2],
        -vel[1] * f[0] + vel[0] * f[1],
        -vel[2] * f[4] + vel[1] * f[5],
        vel[2] * f[3] - vel[0] * f[5],
        -vel[1] * f[3] + vel[0] * f[4],
    ];
    r[0] += -vel[5] * f[4] + vel[4] * f[5];
    r[1] += vel[5] * f[3] - vel[3] * f[5];
    r[2] += -vel[4] * f[3] + vel[3] * f[4];
    r
}
/// mju_inertCom
pub fn inert_com(res: &mut [f64], inert: &[f64], mat: &[f64], dif: &[f64], mass: f64) {
    let t = [
        mat[0] * inert[0],
        mat[3] * inert[0],
        mat[6] * inert[0],
        mat[1] * inert[1],
        mat[4] * inert[1],
        mat[7] * inert[1],
        mat[2] * inert[2],
        mat[5] * inert[2],
        mat[8] * inert[2],
    ];
    res[0] = mat[0] * t[0] + mat[1] * t[3] + mat[2] * t[6];
    res[1] = mat[3] * t[1] + mat[4] * t[4] + mat[5] * t[7];
    res[2] = mat[6] * t[2] + mat[7] * t[5] + mat[8] * t[8];
    res[3] = mat[0] * t[1] + mat[1] * t[4] + mat[2] * t[7];
    res[4] = mat[0] * t[2] + mat[1] * t[5] + mat[2] * t[8];
    res[5] = mat[3] * t[2] + mat[4] * t[5] + mat[5] * t[8];
    res[0] += mass * (dif[1] * dif[1] + dif[2] * dif[2]);
    res[1] += mass * (dif[0] * dif[0] + dif[2] * dif[2]);
    res[2] += mass * (dif[0] * dif[0] + dif[1] * dif[1]);
    res[3] -= mass * dif[0] * dif[1];
    res[4] -= mass * dif[0] * dif[2];
    res[5] -= mass * dif[1] * dif[2];
    res[6] = mass * dif[0];
    res[7] = mass * dif[1];
    res[8] = mass * dif[2];
    res[9] = mass;
}
/// mju_mulInertVec
pub fn mul_inert_vec(i: &[f64], v: &[f64]) -> [f64; 6] {
    [
        i[0] * v[0] + i[3] * v[1] + i[4] * v[2] - i[8] * v[4] + i[7] * v[5],
        i[3] * v[0] + i[1] * v[1] + i[5] * v[2] + i[8] * v[3] - i[6] * v[5],
        i[4] * v[0] + i[5] * v[1] + i[2] * v[2] - i[7] * v[3] + i[6] * v[4],
        i[8] * v[1] - i[7] * v[2] + i[9] * v[3],
        i[6] * v[2] - i[8] * v[0] + i[9] * v[4],
        i[7] * v[0] - i[6] * v[1] + i[9] * v[5],
    ]
}
/// mju_dofCom: offset 이 있으면 회전(hinge), 없으면 병진(slide)
pub fn dof_com(res: &mut [f64], axis: &[f64], offset: Option<&[f64]>) {
    match offset {
        Some(o) => {
            res[..3].copy_from_slice(&axis[..3]);
            let c = cross(axis, o);
            res[3..6].copy_from_slice(&c);
        }
        None => {
            res[..3].fill(0.0);
            res[3..6].copy_from_slice(&axis[..3]);
        }
    }
}
#[inline]
pub fn dot6(a: &[f64], b: &[f64]) -> f64 {
    ((a[0] * b[0] + a[2] * b[2]) + (a[1] * b[1] + a[3] * b[3])) + (a[4] * b[4] + a[5] * b[5])
}
/// mju_transformSpatial
pub fn transform_spatial(vec: &[f64], flg_force: bool, newpos: &[f64], oldpos: &[f64], rot: Option<&[f64]>) -> [f64; 6] {
    let mut tran = [vec[0], vec[1], vec[2], vec[3], vec[4], vec[5]];
    let dif = sub3(newpos, oldpos);
    if flg_force {
        let c = cross(&dif, &vec[3..6]);
        let s = sub3(vec, &c);
        tran[..3].copy_from_slice(&s);
    } else {
        let c = cross(&dif, vec);
        let s = sub3(&vec[3..6], &c);
        tran[3..6].copy_from_slice(&s);
    }
    match rot {
        Some(r) => {
            let a = mul_mat_t_vec3(r, &tran[..3]);
            let b = mul_mat_t_vec3(r, &tran[3..6]);
            [a[0], a[1], a[2], b[0], b[1], b[2]]
        }
        None => tran,
    }
}
/// mju_makeFrame: frame[0..3] = 법선, frame[3..6] = 접선(없으면 자동)
pub fn make_frame(f: &mut [f64]) {
    normalize3(&mut f[0..3]);
    if dot3(&f[3..6], &f[3..6]) < 0.25 {
        f[3] = 0.0;
        f[4] = 0.0;
        f[5] = 0.0;
        if f[1] < 0.5 && f[1] > -0.5 {
            f[4] = 1.0;
        } else {
            f[5] = 1.0;
        }
    }
    let d = dot3(&f[0..3], &f[3..6]);
    let t = scl3(&f[0..3], d);
    sub_from3(&mut f[3..6], &t);
    normalize3(&mut f[3..6]);
    let z = cross(&f[0..3], &f[3..6]);
    f[6..9].copy_from_slice(&z);
}

/// mju_eig3Tol: 대칭 3x3 의 고윳값(내림차순)과 회전 쿼터니언. 반복 횟수를 돌려준다.
pub fn eig3(eigval: &mut [f64; 3], eigvec: &mut M9, quat: &mut Q4, mat: &[f64], reltol: f64) -> i32 {
    const EIG_TOL: f64 = 4e-15;
    const EIG_EPS: f64 = 1e-12;
    let mut scale = 0.0;
    for &x in &mat[..9] {
        if x.abs() > scale {
            scale = x.abs();
        }
    }
    let eff = if reltol > EIG_TOL { reltol } else { EIG_TOL };
    let tol = scale * eff;
    *quat = [1.0, 0.0, 0.0, 0.0];
    let mut iter = 0;
    while iter < 500 {
        *eigvec = quat2mat(quat);
        let tmp = mul_mat_t_mat3(eigvec, mat);
        let d = mul_mat_mat3(&tmp, eigvec);
        eigval[0] = d[0];
        eigval[1] = d[4];
        eigval[2] = d[8];
        let (rk, ck, rotk) = if d[1].abs() > d[2].abs() && d[1].abs() > d[5].abs() {
            (0, 1, 2)
        } else if d[2].abs() > d[5].abs() {
            (0, 2, 1)
        } else {
            (1, 2, 0)
        };
        if d[3 * rk + ck].abs() <= tol {
            break;
        }
        let tau = (d[4 * ck] - d[4 * rk]) / (2.0 * d[3 * rk + ck]);
        let t = if tau >= 0.0 { 1.0 / (tau + sqrt(1.0 + tau * tau)) } else { -1.0 / (-tau + sqrt(1.0 + tau * tau)) };
        let h = t / (1.0 + sqrt(1.0 + t * t));
        let mut r = [0.0; 4];
        r[0] = 1.0 / sqrt(1.0 + h * h);
        r[rotk + 1] = (if rotk == 1 { h } else { -h }) * r[0];
        *quat = mul_quat(quat, &r);
        normalize4(quat);
        iter += 1;
    }
    let eps = scale * EIG_EPS;
    for j in 0..3 {
        let j1 = j % 2;
        if eigval[j1] + eps < eigval[j1 + 1] {
            eigval.swap(j1, j1 + 1);
            let mut r = [0.0; 4];
            r[0] = 0.707106781186548;
            r[(j1 + 2) % 3 + 1] = r[0];
            *quat = mul_quat(quat, &r);
            normalize4(quat);
        }
    }
    *eigvec = quat2mat(quat);
    iter
}

// ------------------------------------------------------------------ n 차원 (AVX 판과 같은 순서)
pub fn dot(a: &[f64], b: &[f64], n: usize) -> f64 {
    let mut i = 0;
    let (mut r0, mut r1, mut r2, mut r3) = (0.0, 0.0, 0.0, 0.0);
    while i + 4 <= n {
        r0 += a[i] * b[i];
        r1 += a[i + 1] * b[i + 1];
        r2 += a[i + 2] * b[i + 2];
        r3 += a[i + 3] * b[i + 3];
        i += 4;
    }
    let mut r = (r0 + r2) + (r1 + r3);
    match n - i {
        3 => r += a[i] * b[i] + a[i + 1] * b[i + 1] + a[i + 2] * b[i + 2],
        2 => r += a[i] * b[i] + a[i + 1] * b[i + 1],
        1 => r += a[i] * b[i],
        _ => {}
    }
    r
}
pub fn norm(a: &[f64], n: usize) -> f64 {
    sqrt(dot(a, a, n))
}
/// res += vec*scl (n 개)
#[inline]
pub fn add_to_scl(res: &mut [f64], vec: &[f64], scl: f64, n: usize) {
    for i in 0..n {
        res[i] += vec[i] * scl;
    }
}
#[inline]
pub fn add_to(res: &mut [f64], vec: &[f64], n: usize) {
    for i in 0..n {
        res[i] += vec[i];
    }
}
#[inline]
pub fn sub_from(res: &mut [f64], vec: &[f64], n: usize) {
    for i in 0..n {
        res[i] -= vec[i];
    }
}
#[inline]
pub fn scl_inplace(res: &mut [f64], scl: f64, n: usize) {
    for x in &mut res[..n] {
        *x *= scl;
    }
}
/// res = mat(nr x nc) * vec
pub fn mul_mat_vec(res: &mut [f64], mat: &[f64], vec: &[f64], nr: usize, nc: usize) {
    for r in 0..nr {
        res[r] = dot(&mat[r * nc..], vec, nc);
    }
}
/// res = mat' * vec (mat: nr x nc)
pub fn mul_mat_t_vec(res: &mut [f64], mat: &[f64], vec: &[f64], nr: usize, nc: usize) {
    res[..nc].fill(0.0);
    for r in 0..nr {
        let t = vec[r];
        if t != 0.0 {
            add_to_scl(res, &mat[r * nc..], t, nc);
        }
    }
}
#[inline]
pub fn clip(x: f64, lo: f64, hi: f64) -> f64 {
    if x < lo {
        lo
    } else if x > hi {
        hi
    } else {
        x
    }
}
#[inline]
pub fn is_bad(x: f64) -> bool {
    x.is_nan() || x > MAXVAL || x < -MAXVAL
}
#[inline]
pub fn mju_max(a: f64, b: f64) -> f64 {
    if a >= b { a } else { b }
}
#[inline]
pub fn mju_min(a: f64, b: f64) -> f64 {
    if a <= b { a } else { b }
}
