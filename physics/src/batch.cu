// GPU 배치: 세계 하나 = 블록 하나. step(n) 은 커널 한 번에 n 단계를 끝까지 돈다 (호스트 왕복 없음).
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <memory>
#include <type_traits>
#define PP_REAL float
#define PP_NS f32
#include "pamphys/pamphys.h"
#include "engine.h"
#include "fields.h"

namespace pp {
using namespace f32;

#define CK(x)                                                                                   \
  do {                                                                                          \
    cudaError_t e_ = (x);                                                                       \
    if (e_ != cudaSuccess) throw std::runtime_error(std::string("CUDA: ") + cudaGetErrorString(e_)); \
  } while (0)

template <class To, class From>
static const To* up(std::vector<void*>& keep, const From* src, size_t n) {
  if (!src || n == 0) return nullptr;
  std::unique_ptr<To[]> tmp(new To[n]);  // FP64 -> FP32 변환
  for (size_t i = 0; i < n; i++) tmp[i] = (To)src[i];
  void* p;
  CK(cudaMalloc(&p, n * sizeof(To)));
  CK(cudaMemcpy(p, tmp.get(), n * sizeof(To), cudaMemcpyHostToDevice));
  keep.push_back(p);
  return (const To*)p;
}

__global__ void k_step(GModel m, char* arena, size_t stride, Caps cap, int nworld, int nstep, int mode) {
  int w = blockIdx.x * blockDim.x + threadIdx.x;
  if (w >= nworld) return;
  W d;
  bind(d, arena + (size_t)w * stride, m, cap);
  if (mode == 0) {
    for (int s = 0; s < nstep; s++) step(m, d, cap);
  } else if (mode == 1) {
    forward(m, d, cap);
  } else {
    reset_state(m, d);
  }
}

// 세계 하나 = 블록 하나: 상태를 공유 메모리에 올려 두고 n 단계를 돈 뒤 내린다
__global__ void k_step_smem(GModel m, char* arena, size_t stride, Caps cap, int nworld, int nstep) {
  extern __shared__ double smem_[];
  char* sm = (char*)smem_;
  int w = blockIdx.x;
  if (w >= nworld) return;
  const double* g = (const double*)(arena + (size_t)w * stride);
  double* s = (double*)sm;
  for (size_t i = threadIdx.x; i < stride / 8; i += blockDim.x) s[i] = g[i];
  __syncthreads();
  if (threadIdx.x == 0) {
    W d;
    bind(d, sm, m, cap);
    for (int k = 0; k < nstep; k++) step(m, d, cap);
  }
  __syncthreads();
  double* go = (double*)(arena + (size_t)w * stride);
  for (size_t i = threadIdx.x; i < stride / 8; i += blockDim.x) go[i] = s[i];
}

// 단계별 시간 (clock64): 세계 하나, 스레드 하나, 공유 메모리
__global__ void k_prof(GModel m, char* arena, size_t stride, Caps cap, int nstep, long long* t) {
  extern __shared__ double smem_[];
  char* sm = (char*)smem_;
  for (size_t i = threadIdx.x; i < stride / 8; i += blockDim.x) ((double*)sm)[i] = ((double*)arena)[i];
  __syncthreads();
  if (threadIdx.x) return;
  W d;
  bind(d, sm, m, cap);
  for (int s = 0; s < nstep; s++) {
    long long c[16];
    int k = 0;
    c[k++] = clock64(); kinematics(m, d);
    c[k++] = clock64(); compos(m, d);
    c[k++] = clock64(); crb(m, d);
    c[k++] = clock64(); factor_m(m, d);
    c[k++] = clock64(); collision(m, d, cap.ncon);
    c[k++] = clock64(); make_constraint(m, d, cap.nefc, d.s_tmp);
    c[k++] = clock64(); island(m, d); transmission(m, d);
    c[k++] = clock64(); fwd_velocity(m, d);
    c[k++] = clock64(); fwd_actuation(m, d); fwd_acceleration(m, d);
    c[k++] = clock64(); fwd_constraint(m, d);
    c[k++] = clock64(); if (m.integrator == 3) step_implicitfast(m, d); else step_euler(m, d);
    c[k++] = clock64();
    for (int i = 0; i + 1 < k; i++) t[i] += c[i + 1] - c[i];
  }
}

void Batch::profile(int nstep) {
  long long* t;
  CK(cudaMalloc(&t, 16 * 8));
  CK(cudaMemset(t, 0, 16 * 8));
  CK(cudaFuncSetAttribute(k_prof, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)stride_));
  k_prof<<<1, 32, stride_>>>(dm_, arena_, stride_, Caps{nefc_, ncon_}, nstep, t);
  long long h[16];
  CK(cudaMemcpy(h, t, 16 * 8, cudaMemcpyDeviceToHost));
  cudaFree(t);
  const char* nm[] = {"kinematics", "compos", "crb", "factor_m", "collision", "make_constraint", "island+trn", "velocity", "act+acc", "constraint", "integrate"};
  long long tot = 0;
  for (int i = 0; i < 11; i++) tot += h[i];
  for (int i = 0; i < 11; i++) printf("  %-16s %7.0f cyc/step  %4.1f%%\n", nm[i], (double)h[i] / nstep, 100.0 * h[i] / tot);
  printf("  합계 %.0f cyc/step\n", (double)tot / nstep);
}

Batch::Batch(const HostModel& hm, const BatchOptions& opt) : hm_(hm), opt_(opt) {
  const mjModel* m = hm.mj();
  const GModelT<double>& h = hm.g();
  dm_.nq = h.nq; dm_.nv = h.nv; dm_.nu = h.nu; dm_.nbody = h.nbody; dm_.njnt = h.njnt; dm_.ngeom = h.ngeom;
  dm_.nsite = h.nsite; dm_.ncam = h.ncam; dm_.nmesh = h.nmesh; dm_.ntree = h.ntree; dm_.nC = h.nC; dm_.nD = h.nD;
  dm_.npolygonmax = h.npolygonmax; dm_.nmeshdegmax = h.nmeshdegmax;
  dm_.timestep = (float)h.timestep; dm_.impratio = (float)h.impratio; dm_.tolerance = (float)h.tolerance;
  dm_.ls_tolerance = (float)h.ls_tolerance; dm_.ccd_tolerance = (float)h.ccd_tolerance;
  for (int i = 0; i < 3; i++) dm_.gravity[i] = (float)h.gravity[i];
  dm_.integrator = h.integrator; dm_.cone = h.cone; dm_.iterations = h.iterations;
  dm_.ls_iterations = h.ls_iterations; dm_.ccd_iterations = h.ccd_iterations;
  dm_.disableflags = h.disableflags; dm_.enableflags = h.enableflags;
  dm_.meaninertia = (float)h.meaninertia; dm_.nexclude = h.nexclude;
  auto& k = dbufs_;
  size_t nb = m->nbody, nj = m->njnt, nv = m->nv, ng = m->ngeom, ns = m->nsite, nu = m->nu, nC = m->nC;
  size_t nmesh = m->nmesh, nmv = m->nmeshvert, nmp = m->nmeshpoly;
#define U(f, n) dm_.f = up<std::remove_const_t<std::remove_pointer_t<decltype(dm_.f)>>>(k, h.f, n);
  U(qpos0, m->nq) U(qpos_spring, m->nq)
  U(body_parentid, nb) U(body_rootid, nb) U(body_weldid, nb) U(body_jntnum, nb) U(body_jntadr, nb)
  U(body_dofnum, nb) U(body_dofadr, nb) U(body_treeid, nb) U(body_geomnum, nb) U(body_geomadr, nb)
  U(body_contype, nb) U(body_conaffinity, nb) U(body_simple, nb) U(body_sameframe, nb) U(body_pos, 3 * nb)
  U(body_quat, 4 * nb) U(body_ipos, 3 * nb) U(body_iquat, 4 * nb) U(body_mass, nb) U(body_subtreemass, nb)
  U(body_inertia, 3 * nb) U(body_invweight0, 2 * nb) U(body_margin, nb)
  U(jnt_type, nj) U(jnt_qposadr, nj) U(jnt_dofadr, nj) U(jnt_bodyid, nj) U(jnt_limited, nj)
  U(jnt_solref, 2 * nj) U(jnt_solimp, 5 * nj) U(jnt_pos, 3 * nj) U(jnt_axis, 3 * nj) U(jnt_stiffness, nj)
  U(jnt_range, 2 * nj) U(jnt_margin, nj)
  U(dof_bodyid, nv) U(dof_jntid, nv) U(dof_parentid, nv) U(dof_treeid, nv) U(dof_simplenum, nv)
  U(dof_solref, 2 * nv) U(dof_solimp, 5 * nv) U(dof_frictionloss, nv) U(dof_armature, nv) U(dof_damping, nv)
  U(dof_invweight0, nv) U(dof_M0, nv)
  U(tree_dofadr, m->ntree) U(tree_dofnum, m->ntree) U(M_rownnz, nv) U(M_rowadr, nv) U(M_colind, nC)
  U(geom_type, ng) U(geom_contype, ng) U(geom_conaffinity, ng) U(geom_condim, ng) U(geom_bodyid, ng)
  U(geom_dataid, ng) U(geom_priority, ng) U(geom_sameframe, ng) U(geom_solmix, ng) U(geom_solref, 2 * ng)
  U(geom_solimp, 5 * ng) U(geom_size, 3 * ng) U(geom_aabb, 6 * ng) U(geom_rbound, ng) U(geom_pos, 3 * ng)
  U(geom_quat, 4 * ng) U(geom_friction, 3 * ng) U(geom_margin, ng) U(geom_gap, ng)
  U(site_bodyid, ns) U(site_sameframe, ns) U(site_pos, 3 * ns) U(site_quat, 4 * ns)
  U(mesh_vertadr, nmesh) U(mesh_vertnum, nmesh) U(mesh_graphadr, nmesh) U(mesh_extrema, 27 * nmesh)
  U(mesh_graph, m->nmeshgraph) U(mesh_polynum, nmesh) U(mesh_polyadr, nmesh) U(mesh_polyvertadr, nmp)
  U(mesh_polyvertnum, nmp) U(mesh_polyvert, m->nmeshpolyvert) U(mesh_polymapadr, nmv) U(mesh_polymapnum, nmv)
  U(mesh_polymap, m->nmeshpolymap) U(mesh_vert, 3 * nmv) U(mesh_polynormal, 3 * nmp)
  U(actuator_trnid, 2 * nu) U(actuator_biastype, nu) U(actuator_gaintype, nu) U(actuator_dyntype, nu)
  U(actuator_trntype, nu) U(actuator_ctrllimited, nu) U(actuator_forcelimited, nu) U(actuator_gainprm, 10 * nu)
  U(actuator_biasprm, 10 * nu) U(actuator_ctrlrange, 2 * nu) U(actuator_forcerange, 2 * nu)
  U(actuator_gear, 6 * nu) U(exclude_signature, m->nexclude)
#undef U
  ncon_ = opt.ncon;
  nefc_ = opt.nefc > 0 ? opt.nefc : (int)(nv + 2 * nj + 6 * ncon_);
  Caps cap{nefc_, ncon_};
  W tmp;
  stride_ = (bind(tmp, nullptr, dm_, cap) + 255) / 256 * 256;
  if (getenv("PP_VERBOSE")) fprintf(stderr, "세계 하나 %zu 바이트 (nefc %d, ncon %d)\n", stride_, nefc_, ncon_);
  CK(cudaMalloc(&arena_, stride_ * opt.nworld));
  CK(cudaMemset(arena_, 0, stride_ * opt.nworld));
  reset();
}

Batch::~Batch() {
  for (void* p : dbufs_) cudaFree(p);
  if (arena_) cudaFree(arena_);
}

void Batch::reset() {
  k_step<<<(opt_.nworld + opt_.threads - 1) / opt_.threads, opt_.threads>>>(dm_, arena_, stride_, Caps{nefc_, ncon_}, opt_.nworld, 0, 2);
  CK(cudaGetLastError());
}
void Batch::step(int nstep) {
  if (stride_ <= 99 * 1024) {
    CK(cudaFuncSetAttribute(k_step_smem, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)stride_));
    k_step_smem<<<opt_.nworld, 32, stride_>>>(dm_, arena_, stride_, Caps{nefc_, ncon_}, opt_.nworld, nstep);
  } else
    k_step<<<(opt_.nworld + opt_.threads - 1) / opt_.threads, opt_.threads>>>(dm_, arena_, stride_, Caps{nefc_, ncon_}, opt_.nworld, nstep, 0);
  CK(cudaGetLastError());
}
void Batch::forward() {
  k_step<<<(opt_.nworld + opt_.threads - 1) / opt_.threads, opt_.threads>>>(dm_, arena_, stride_, Caps{nefc_, ncon_}, opt_.nworld, 0, 1);
  CK(cudaGetLastError());
}
void Batch::sync() const { CK(cudaDeviceSynchronize()); }

void Batch::set_state(int w, const double* qpos, const double* qvel, const double* ctrl) {
  W d;
  bind(d, arena_ + (size_t)w * stride_, dm_, Caps{nefc_, ncon_});
  const GModelT<double>& g = hm_.g();
  auto put = [&](real* dst, const double* src, int n) {
    std::vector<real> t(src, src + n);
    CK(cudaMemcpy(dst, t.data(), sizeof(real) * n, cudaMemcpyHostToDevice));
  };
  if (qpos) put(d.qpos, qpos, g.nq);
  if (qvel) put(d.qvel, qvel, g.nv);
  if (ctrl) put(d.ctrl, ctrl, g.nu);
}

std::vector<double> Batch::get(int w, const std::string& name) const {
  std::vector<double> host(stride_ / 8 + 1);
  CK(cudaMemcpy(host.data(), arena_ + (size_t)w * stride_, stride_, cudaMemcpyDeviceToHost));
  W d;
  bind(d, (char*)host.data(), dm_, Caps{nefc_, ncon_});
  return field(dm_, d, name);
}
std::vector<int> Batch::counts(int w) const {
  auto c = get(w, "time");
  std::vector<double> host(stride_ / 8 + 1);
  CK(cudaMemcpy(host.data(), arena_ + (size_t)w * stride_, stride_, cudaMemcpyDeviceToHost));
  W d;
  bind(d, (char*)host.data(), dm_, Caps{nefc_, ncon_});
  return std::vector<int>(d.cnt, d.cnt + C_SIZE);
}

}  // namespace pp
