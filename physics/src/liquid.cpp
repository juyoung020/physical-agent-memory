// 물 알갱이(위치 기반, PBD): include/pamphys/liquid.h 참고.
// 한 단계: 중력 → 예상 위치 → (알갱이끼리 겹침 풀기 + 물체 · 책상 밀어내기) 몇 번 → 속도 = 위치 차 / dt → 이웃 속도 평균(점성).
// 물체 충돌: 물체 틀로 옮겨 가장 가까운 삼각형 점을 찾고, 지난 위치가 있던 쪽(면 법선 부호)으로 반지름만큼 떨어뜨린다.
// 지난 쪽을 보므로 얇은 벽(컵 벽 3–5 mm)을 반지름보다 조금 넘게 파고들어도 원래 쪽으로 돌아간다.
#include "pamphys/liquid.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <unordered_map>
#include <vector>

namespace {

struct Body {
    std::vector<double> tri;  // 9 개씩
    std::vector<double> nrm;  // 면 법선 3 개씩
    double lo[3], hi[3];      // 삼각형 상자 + 반지름
    double h;                 // 격자 칸
    int nx, ny, nz;
    std::vector<int> start;   // 칸마다 idx 시작(칸 수 + 1)
    std::vector<int> idx;     // 칸에 걸친 삼각형 번호
};

inline double dot3(const double* a, const double* b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }

// 점 p 에서 삼각형 abc 위 가장 가까운 점 (Ericson, Real-Time Collision Detection 5.1.5)
void closest_tri(const double* p, const double* a, const double* b, const double* c, double* out) {
    double ab[3], ac[3], ap[3];
    for (int k = 0; k < 3; ++k) { ab[k] = b[k] - a[k]; ac[k] = c[k] - a[k]; ap[k] = p[k] - a[k]; }
    double d1 = dot3(ab, ap), d2 = dot3(ac, ap);
    if (d1 <= 0 && d2 <= 0) { for (int k = 0; k < 3; ++k) out[k] = a[k]; return; }
    double bp[3];
    for (int k = 0; k < 3; ++k) bp[k] = p[k] - b[k];
    double d3 = dot3(ab, bp), d4 = dot3(ac, bp);
    if (d3 >= 0 && d4 <= d3) { for (int k = 0; k < 3; ++k) out[k] = b[k]; return; }
    double vc = d1 * d4 - d3 * d2;
    if (vc <= 0 && d1 >= 0 && d3 <= 0) { double v = d1 / (d1 - d3); for (int k = 0; k < 3; ++k) out[k] = a[k] + v * ab[k]; return; }
    double cp[3];
    for (int k = 0; k < 3; ++k) cp[k] = p[k] - c[k];
    double d5 = dot3(ab, cp), d6 = dot3(ac, cp);
    if (d6 >= 0 && d5 <= d6) { for (int k = 0; k < 3; ++k) out[k] = c[k]; return; }
    double vb = d5 * d2 - d1 * d6;
    if (vb <= 0 && d2 >= 0 && d6 <= 0) { double w = d2 / (d2 - d6); for (int k = 0; k < 3; ++k) out[k] = a[k] + w * ac[k]; return; }
    double va = d3 * d6 - d5 * d4;
    if (va <= 0 && (d4 - d3) >= 0 && (d5 - d6) >= 0) {
        double w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        for (int k = 0; k < 3; ++k) out[k] = b[k] + w * (c[k] - b[k]);
        return;
    }
    double den = 1.0 / (va + vb + vc), v = vb * den, w = vc * den;
    for (int k = 0; k < 3; ++k) out[k] = a[k] + ab[k] * v + ac[k] * w;
}

}  // namespace

struct pp_liquid {
    double r, desk_z, floor_z, desk[4];
    std::vector<Body> bodies;
};

extern "C" {

pp_liquid* pp_liquid_new(double r, double desk_z, const double desk[4], double floor_z) {
    auto* l = new pp_liquid();
    l->r = r;
    l->desk_z = desk_z;
    l->floor_z = floor_z;
    for (int k = 0; k < 4; ++k) l->desk[k] = desk[k];
    return l;
}

void pp_liquid_destroy(pp_liquid* l) { delete l; }

int pp_liquid_add_body(pp_liquid* l, const double* tris, int ntri) {
    Body b;
    b.tri.assign(tris, tris + 9 * (size_t)ntri);
    b.nrm.resize(3 * (size_t)ntri);
    const double r = l->r;
    for (int k = 0; k < 3; ++k) { b.lo[k] = 1e9; b.hi[k] = -1e9; }
    for (int t = 0; t < ntri; ++t) {
        const double* v = &b.tri[9 * t];
        double e1[3] = {v[3] - v[0], v[4] - v[1], v[5] - v[2]}, e2[3] = {v[6] - v[0], v[7] - v[1], v[8] - v[2]};
        double n[3] = {e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]};
        double s = std::sqrt(dot3(n, n));
        for (int k = 0; k < 3; ++k) b.nrm[3 * t + k] = s > 0 ? n[k] / s : 0.0;
        for (int j = 0; j < 3; ++j)
            for (int k = 0; k < 3; ++k) { b.lo[k] = std::min(b.lo[k], v[3 * j + k]); b.hi[k] = std::max(b.hi[k], v[3 * j + k]); }
    }
    for (int k = 0; k < 3; ++k) { b.lo[k] -= r; b.hi[k] += r; }
    // 칸 4 mm: 삼각형 상자를 반지름만큼 넓혀 걸친 칸마다 넣는다(칸 안 어느 점이든 반지름 안 삼각형은 다 그 칸에 있다)
    b.h = 0.004;
    b.nx = std::max(1, (int)std::ceil((b.hi[0] - b.lo[0]) / b.h));
    b.ny = std::max(1, (int)std::ceil((b.hi[1] - b.lo[1]) / b.h));
    b.nz = std::max(1, (int)std::ceil((b.hi[2] - b.lo[2]) / b.h));
    const size_t nc = (size_t)b.nx * b.ny * b.nz;
    std::vector<int> cnt(nc + 1, 0);
    auto range = [&](int t, int* i0, int* i1) {
        const double* v = &b.tri[9 * t];
        const int n[3] = {b.nx, b.ny, b.nz};
        for (int k = 0; k < 3; ++k) {
            double mn = std::min({v[k], v[3 + k], v[6 + k]}) - r, mx = std::max({v[k], v[3 + k], v[6 + k]}) + r;
            i0[k] = std::clamp((int)std::floor((mn - b.lo[k]) / b.h), 0, n[k] - 1);
            i1[k] = std::clamp((int)std::floor((mx - b.lo[k]) / b.h), 0, n[k] - 1);
        }
    };
    for (int pass = 0; pass < 2; ++pass) {
        std::vector<int> fill;
        if (pass == 1) {
            b.start.assign(nc + 1, 0);
            for (size_t c = 0; c < nc; ++c) b.start[c + 1] = b.start[c] + cnt[c];
            b.idx.assign(b.start[nc], 0);
            fill.assign(b.start.begin(), b.start.end() - 1);
        }
        for (int t = 0; t < ntri; ++t) {
            int i0[3], i1[3];
            range(t, i0, i1);
            for (int z = i0[2]; z <= i1[2]; ++z)
                for (int y = i0[1]; y <= i1[1]; ++y)
                    for (int x = i0[0]; x <= i1[0]; ++x) {
                        size_t c = ((size_t)z * b.ny + y) * b.nx + x;
                        if (pass == 0) cnt[c]++;
                        else b.idx[fill[c]++] = t;
                    }
        }
    }
    l->bodies.push_back(std::move(b));
    return (int)l->bodies.size() - 1;
}

int pp_liquid_step(const pp_liquid* l, int n, double* st, const double* tf, double dt) {
    const double r = l->r, d0 = 2 * r, g = 9.81, vmax = 3.0;
    std::vector<double> xp(3 * (size_t)n), x0(3 * (size_t)n);
    for (int i = 0; i < n; ++i) {
        double* s = &st[6 * i];
        s[5] -= g * dt;
        double v = std::sqrt(s[3] * s[3] + s[4] * s[4] + s[5] * s[5]);
        if (v > vmax) for (int k = 3; k < 6; ++k) s[k] *= vmax / v;
        for (int k = 0; k < 3; ++k) { x0[3 * i + k] = s[k]; xp[3 * i + k] = s[k] + s[3 + k] * dt; }
    }
    // 이웃 쌍(예상 위치 기준, 칸 = 지름): 이번 단계 동안 그대로 쓴다
    std::unordered_map<int64_t, std::vector<int>> grid;
    grid.reserve(2 * (size_t)n);
    auto key = [](int x, int y, int z) { return ((int64_t)(x + (1 << 20)) << 42) | ((int64_t)(y + (1 << 20)) << 21) | (int64_t)(z + (1 << 20)); };
    std::vector<int> cx(3 * (size_t)n);
    for (int i = 0; i < n; ++i) {
        for (int k = 0; k < 3; ++k) cx[3 * i + k] = (int)std::floor(xp[3 * i + k] / d0);
        grid[key(cx[3 * i], cx[3 * i + 1], cx[3 * i + 2])].push_back(i);
    }
    std::vector<std::pair<int, int>> pairs;
    for (int i = 0; i < n; ++i)
        for (int dz = -1; dz <= 1; ++dz)
            for (int dy = -1; dy <= 1; ++dy)
                for (int dx = -1; dx <= 1; ++dx) {
                    auto it = grid.find(key(cx[3 * i] + dx, cx[3 * i + 1] + dy, cx[3 * i + 2] + dz));
                    if (it == grid.end()) continue;
                    for (int j : it->second) {
                        if (j <= i) continue;
                        double d[3] = {xp[3 * j] - xp[3 * i], xp[3 * j + 1] - xp[3 * i + 1], xp[3 * j + 2] - xp[3 * i + 2]};
                        if (dot3(d, d) < 2.25 * d0 * d0) pairs.emplace_back(i, j);
                    }
                }
    std::vector<char> hit(n, 0);
    auto collide = [&](int i) {
        double* p = &xp[3 * i];
        const double* q0 = &x0[3 * i];
        for (size_t bi = 0; bi < l->bodies.size(); ++bi) {
            const Body& b = l->bodies[bi];
            const double* T = &tf[12 * bi];
            double w[3] = {p[0] - T[9], p[1] - T[10], p[2] - T[11]}, w0[3] = {q0[0] - T[9], q0[1] - T[10], q0[2] - T[11]};
            // 물체 틀 = 회전의 전치 × (세계 − 이동)
            double lp[3], pp[3];
            for (int k = 0; k < 3; ++k) {
                lp[k] = T[k] * w[0] + T[3 + k] * w[1] + T[6 + k] * w[2];
                pp[k] = T[k] * w0[0] + T[3 + k] * w0[1] + T[6 + k] * w0[2];
            }
            if (lp[0] < b.lo[0] || lp[1] < b.lo[1] || lp[2] < b.lo[2] || lp[0] >= b.hi[0] || lp[1] >= b.hi[1] || lp[2] >= b.hi[2]) continue;
            int ix = std::min((int)((lp[0] - b.lo[0]) / b.h), b.nx - 1), iy = std::min((int)((lp[1] - b.lo[1]) / b.h), b.ny - 1), iz = std::min((int)((lp[2] - b.lo[2]) / b.h), b.nz - 1);
            size_t c = ((size_t)iz * b.ny + iy) * b.nx + ix;
            double best = r * r, cp[3] = {0, 0, 0};
            int bt = -1;
            for (int k = b.start[c]; k < b.start[c + 1]; ++k) {
                int t = b.idx[k];
                const double* v = &b.tri[9 * t];
                double q[3];
                closest_tri(lp, v, v + 3, v + 6, q);
                double d[3] = {lp[0] - q[0], lp[1] - q[1], lp[2] - q[2]}, dd = dot3(d, d);
                if (dd < best) { best = dd; bt = t; cp[0] = q[0]; cp[1] = q[1]; cp[2] = q[2]; }
            }
            if (bt < 0) continue;
            // 밀 방향: 면 법선을 지난 위치가 있던 쪽으로
            const double* nf = &b.nrm[3 * bt];
            double e0[3] = {pp[0] - cp[0], pp[1] - cp[1], pp[2] - cp[2]}, e1[3] = {lp[0] - cp[0], lp[1] - cp[1], lp[2] - cp[2]};
            double side = dot3(e0, nf);
            if (std::fabs(side) < 1e-9) side = dot3(e1, nf);
            double s = side >= 0 ? 1.0 : -1.0, h = s * dot3(e1, nf);
            if (h >= r) continue;
            for (int k = 0; k < 3; ++k) lp[k] += s * nf[k] * (r - h);
            for (int k = 0; k < 3; ++k) p[k] = T[3 * k] * lp[0] + T[3 * k + 1] * lp[1] + T[3 * k + 2] * lp[2] + T[9 + k];
            hit[i] = 1;
        }
        // 책상 위면(사각형 안), 밖이면 바닥
        bool on = p[0] >= l->desk[0] && p[0] <= l->desk[1] && p[1] >= l->desk[2] && p[1] <= l->desk[3];
        double z = on && q0[2] >= l->desk_z + r - 0.004 ? l->desk_z : l->floor_z;
        if (p[2] < z + r) { p[2] = z + r; hit[i] = 1; }
    };
    for (int it = 0; it < 3; ++it) {
        for (auto [i, j] : pairs) {
            double* a = &xp[3 * i];
            double* b = &xp[3 * j];
            double d[3] = {b[0] - a[0], b[1] - a[1], b[2] - a[2]}, dd = std::sqrt(dot3(d, d));
            if (dd >= d0 || dd < 1e-12) continue;
            double c = 0.5 * (d0 - dd) / dd;
            for (int k = 0; k < 3; ++k) { a[k] -= c * d[k]; b[k] += c * d[k]; }
        }
        for (int i = 0; i < n; ++i) collide(i);
    }
    int nh = 0;
    for (int i = 0; i < n; ++i) {
        double* s = &st[6 * i];
        // 닿은 알갱이는 조금 끈다(마찰)
        double f = hit[i] ? 0.98 : 1.0;
        for (int k = 0; k < 3; ++k) s[3 + k] = f * (xp[3 * i + k] - x0[3 * i + k]) / dt;
        nh += hit[i];
    }
    // 점성(XSPH): 이웃 속도 쪽으로 조금 → 물줄기가 흩어지지 않고 이어진다
    std::vector<double> dv(3 * (size_t)n, 0.0);
    for (auto [i, j] : pairs) {
        double d[3] = {xp[3 * j] - xp[3 * i], xp[3 * j + 1] - xp[3 * i + 1], xp[3 * j + 2] - xp[3 * i + 2]};
        double q = std::sqrt(dot3(d, d)) / (1.5 * d0);
        if (q >= 1) continue;
        double w = 0.03 * (1 - q);
        for (int k = 0; k < 3; ++k) {
            double e = st[6 * j + 3 + k] - st[6 * i + 3 + k];
            dv[3 * i + k] += w * e;
            dv[3 * j + k] -= w * e;
        }
    }
    for (int i = 0; i < n; ++i)
        for (int k = 0; k < 3; ++k) { st[6 * i + k] = xp[3 * i + k]; st[6 * i + 3 + k] += dv[3 * i + k]; }
    return nh;
}

}  // extern "C"
