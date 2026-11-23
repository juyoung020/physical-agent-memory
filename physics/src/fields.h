// 이름(MuJoCo mjData 와 같은 이름)으로 세계 배열을 읽는다. 검증 도구용.
#pragma once
#include <string>
#include <vector>
#include "world.h"

namespace pp {
namespace PP_NS {

inline std::vector<std::string> field_names() {
  return {"qpos", "qvel", "qacc", "qacc_warmstart", "xpos", "xquat", "xmat", "xipos", "ximat", "xanchor", "xaxis",
          "geom_xpos", "geom_xmat", "site_xpos", "site_xmat", "subtree_com", "cdof", "cinert", "crb", "M", "qLD",
          "qLDiagInv", "actuator_length", "actuator_velocity", "actuator_force", "cvel", "cdof_dot", "qfrc_bias",
          "qfrc_passive", "qfrc_actuator", "qfrc_smooth", "qacc_smooth", "qfrc_constraint", "efc_type", "efc_id",
          "efc_J", "efc_pos", "efc_margin", "efc_diagA", "efc_KBIP", "efc_D", "efc_R", "efc_vel", "efc_aref", "efc_b",
          "efc_state", "efc_force", "contact"};
}

inline std::vector<double> field(const GModel& m, const W& w, const std::string& n) {
  auto D = [](const real* p, size_t k) { return std::vector<double>(p, p + k); };
  auto I = [](const int* p, size_t k) { return std::vector<double>(p, p + k); };
  size_t nv = m.nv, nb = m.nbody, nj = m.njnt, ng = m.ngeom, ns = m.nsite, nu = m.nu, ne = w.cnt[C_NEFC];
  if (n == "time") return {w.time[0]};
  if (n == "qpos") return D(w.qpos, m.nq);
  if (n == "qvel") return D(w.qvel, nv);
  if (n == "qacc") return D(w.qacc, nv);
  if (n == "qacc_warmstart") return D(w.qacc_warmstart, nv);
  if (n == "xpos") return D(w.xpos, 3 * nb);
  if (n == "xquat") return D(w.xquat, 4 * nb);
  if (n == "xmat") return D(w.xmat, 9 * nb);
  if (n == "xipos") return D(w.xipos, 3 * nb);
  if (n == "ximat") return D(w.ximat, 9 * nb);
  if (n == "xanchor") return D(w.xanchor, 3 * nj);
  if (n == "xaxis") return D(w.xaxis, 3 * nj);
  if (n == "geom_xpos") return D(w.geom_xpos, 3 * ng);
  if (n == "geom_xmat") return D(w.geom_xmat, 9 * ng);
  if (n == "site_xpos") return D(w.site_xpos, 3 * ns);
  if (n == "site_xmat") return D(w.site_xmat, 9 * ns);
  if (n == "subtree_com") return D(w.subtree_com, 3 * nb);
  if (n == "cdof") return D(w.cdof, 6 * nv);
  if (n == "cinert") return D(w.cinert, 10 * nb);
  if (n == "crb") return D(w.crb, 10 * nb);
  if (n == "M") return D(w.M, m.nC);
  if (n == "qLD") return D(w.qLD, m.nC);
  if (n == "qLDiagInv") return D(w.qLDiagInv, nv);
  if (n == "actuator_length") return D(w.actuator_length, nu);
  if (n == "actuator_velocity") return D(w.actuator_velocity, nu);
  if (n == "actuator_force") return D(w.actuator_force, nu);
  if (n == "cvel") return D(w.cvel, 6 * nb);
  if (n == "cdof_dot") return D(w.cdof_dot, 6 * nv);
  if (n == "qfrc_bias") return D(w.qfrc_bias, nv);
  if (n == "qfrc_passive") return D(w.qfrc_passive, nv);
  if (n == "qfrc_actuator") return D(w.qfrc_actuator, nv);
  if (n == "qfrc_smooth") return D(w.qfrc_smooth, nv);
  if (n == "qacc_smooth") return D(w.qacc_smooth, nv);
  if (n == "qfrc_constraint") return D(w.qfrc_constraint, nv);
  if (n == "efc_type") return I(w.efc_type, ne);
  if (n == "efc_id") return I(w.efc_id, ne);
  if (n == "efc_J") return D(w.efc_J, ne * nv);
  if (n == "efc_pos") return D(w.efc_pos, ne);
  if (n == "efc_margin") return D(w.efc_margin, ne);
  if (n == "efc_diagA") return D(w.efc_diagA, ne);
  if (n == "efc_KBIP") return D(w.efc_KBIP, 4 * ne);
  if (n == "efc_D") return D(w.efc_D, ne);
  if (n == "efc_R") return D(w.efc_R, ne);
  if (n == "efc_vel") return D(w.efc_vel, ne);
  if (n == "efc_aref") return D(w.efc_aref, ne);
  if (n == "efc_b") return D(w.efc_b, ne);
  if (n == "efc_state") return I(w.efc_state, ne);
  if (n == "efc_force") return D(w.efc_force, ne);
  if (n == "contact") {
    // refdump 와 같은 순서: dist pos frame includemargin friction solref solreffriction solimp mu dim g1 g2 exclude efc_address
    std::vector<double> c;
    for (int i = 0; i < w.cnt[C_NCON]; i++) {
      const Contact& k = w.contact[i];
      c.push_back(k.dist);
      for (int j = 0; j < 3; j++) c.push_back(k.pos[j]);
      for (int j = 0; j < 9; j++) c.push_back(k.frame[j]);
      c.push_back(k.includemargin);
      for (int j = 0; j < 5; j++) c.push_back(k.friction[j]);
      for (int j = 0; j < 2; j++) c.push_back(k.solref[j]);
      for (int j = 0; j < 2; j++) c.push_back(k.solreffriction[j]);
      for (int j = 0; j < 5; j++) c.push_back(k.solimp[j]);
      c.push_back(k.mu);
      c.push_back(k.dim); c.push_back(k.geom[0]); c.push_back(k.geom[1]);
      c.push_back(k.exclude); c.push_back(k.efc_address);
    }
    return c;
  }
  return {};
}

}  // namespace PP_NS
}  // namespace pp
