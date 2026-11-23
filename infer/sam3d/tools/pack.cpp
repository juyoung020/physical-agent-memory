// 변환한 공식 safetensors 네 개(F32 섞임)를 실행용 한 파일로 묶음: 2 차원 이상 가중치는 F16, 1 차원(바이어스 · 감마)은 F32.
// 이름 바꿈: dino.* · ss.cond.* · ss.pm.* · ss.flow.* · ss.dec.* · slat.cond.* · slat.flow.* · mesh.*
// 쓰기: sam3d_pack <models/sam3d> <out.safetensors>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "pam/safetensors.hpp"

using namespace pam;

struct Item { std::string name; const SafeTensors* st; std::string src; };

int main(int argc, char** argv) {
  if (argc < 3) {
    fprintf(stderr, "쓰기: %s <models/sam3d> <out.safetensors>\n", argv[0]);
    return 2;
  }
  try {
    std::string d = argv[1];
    SafeTensors ss = SafeTensors::open(d + "/ss_generator.safetensors");
    SafeTensors sl = SafeTensors::open(d + "/slat_generator.safetensors");
    SafeTensors sd = SafeTensors::open(d + "/ss_decoder.safetensors");
    SafeTensors md = SafeTensors::open(d + "/slat_decoder_mesh.safetensors");
    std::vector<Item> items;
    auto take = [&](const SafeTensors& st, const std::string& from, const std::string& to) {
      for (auto& n : st.names(from)) items.push_back({to + n.substr(from.size()), &st, n});
    };
    const std::string B = "state_dict._base_models.";
    take(ss, B + "condition_embedder.module_list.0.backbone.", "dino.");
    take(ss, B + "condition_embedder.module_list.2.", "ss.pm.");
    take(ss, B + "condition_embedder.idx_emb", "ss.cond.idx_emb");
    take(ss, B + "condition_embedder.projection_nets.", "ss.cond.projection_nets.");
    take(ss, B + "generator.reverse_fn.backbone.", "ss.flow.");
    take(sd, "", "ss.dec.");
    take(sl, B + "condition_embedder.idx_emb", "slat.cond.idx_emb");
    take(sl, B + "condition_embedder.projection_nets.", "slat.cond.projection_nets.");
    take(sl, B + "generator.reverse_fn.backbone.", "slat.flow.");
    take(md, "", "mesh.");
    // 머리
    std::string hdr = "{";
    uint64_t off = 0;
    std::vector<int> half(items.size());
    for (size_t i = 0; i < items.size(); i++) {
      auto& e = items[i].st->at(items[i].src);
      half[i] = e.shape.d.size() >= 2 && items[i].name.find("pos_emb") == std::string::npos;
      uint64_t bytes = e.shape.numel() * (half[i] ? 2 : 4);
      hdr += (i ? "," : "") + std::string("\"") + items[i].name + "\":{\"dtype\":\"" + (half[i] ? "F16" : "F32") + "\",\"shape\":[";
      for (size_t k = 0; k < e.shape.d.size(); k++) hdr += (k ? "," : "") + std::to_string(e.shape.d[k]);
      hdr += "],\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(off + bytes) + "]}";
      off += bytes;
    }
    hdr += ",\"__metadata__\":{\"source\":\"facebook/sam-3d-objects (SAM License)\"}}";
    while (hdr.size() % 8) hdr += ' ';
    FILE* f = fopen(argv[2], "wb");
    if (!f) throw std::runtime_error("쓸 수 없음");
    uint64_t hl = hdr.size();
    fwrite(&hl, 8, 1, f);
    fwrite(hdr.data(), 1, hdr.size(), f);
    for (size_t i = 0; i < items.size(); i++) {
      auto v = items[i].st->to_f32(items[i].src);
      if (half[i]) {
        std::vector<uint16_t> h(v.size());
        for (size_t k = 0; k < v.size(); k++) h[k] = f32_to_f16(v[k]);
        fwrite(h.data(), 2, h.size(), f);
      } else {
        fwrite(v.data(), 4, v.size(), f);
      }
    }
    fclose(f);
    printf("%zu 텐서, %.1f MB → %s\n", items.size(), off / 1e6, argv[2]);
  } catch (const std::exception& e) {
    fprintf(stderr, "실패: %s\n", e.what());
    return 1;
  }
  return 0;
}
